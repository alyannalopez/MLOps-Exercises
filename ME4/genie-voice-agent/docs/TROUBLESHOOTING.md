# Genie Voice Agent - Troubleshooting

## Mac side

### `make mac-start` fails: `onit binary 'onit' not on PATH`

You're running the launcher from `.venv_mac`, but `onit` was installed in a
separate conda env (`/opt/miniconda3/envs/onit`). Fix one of two ways:

**Option A** - point the config at the absolute path:

```yaml
# config/mac.yaml
onit:
  binary: /opt/miniconda3/envs/onit/bin/onit
```

**Option B** - put the conda env on PATH before activating `.venv_mac`. Edit
`mac/start_all.sh` and add a line before `source "$VENV_DIR/bin/activate"`:

```bash
export PATH="/opt/miniconda3/envs/onit/bin:$PATH"
```

### `onit serve a2a` starts but healthcheck times out

The launcher waits up to `onit.startup_wait_s` (default 20 s) for
`/.well-known/agent-card.json`. If OnIt takes longer:

- Increase `onit.startup_wait_s` in `config/mac.yaml`.
- Tail the log: `tail -F mac/logs/a2a.log`.
- Run the healthcheck manually:
  ```bash
  curl -v http://127.0.0.1:9001/.well-known/agent-card.json
  ```
- Common cause: OnIt tries to download a model on first run. Check
  `~/.onit/config.toml` and make sure the model is set to something
  already cached.

### `whisper_server.py` crashes on import: `ImportError: mlx`

You're on an Intel Mac. MLX requires Apple Silicon. Either run on an M-series
Mac or substitute `openai-whisper` (slower) and adjust the import in
`mac/whisper_server.py`:

```python
# replace:
#   import mlx_whisper
#   result = self._mlx.transcribe(audio_f32, path_or_hf_repo=self.model, ...)
# with:
import whisper
model = whisper.load_model("small")
result = model.transcribe(audio_f32, language=self.language, ...)
```

### `kokoro_server.py` hangs on first request

The first TTS call downloads `prince-canuma/Kokoro-82M` from HuggingFace
(~330 MB). Subsequent calls use the HF cache at `~/.cache/huggingface/`. If
your network blocks HF, pre-fetch on a network you trust:

```bash
.venv_mac/bin/python -c "
from mlx_audio.tts.utils import load_model
load_model('prince-canuma/Kokoro-82M')
"
```

### `kokoro_server.py` crashes: `ModuleNotFoundError: No module named 'misaki'`

mlx-audio does not declare `misaki` as a dependency, but `KokoroPipeline`
needs it for text -> phoneme conversion. The shipped `mac/requirements.txt`
already includes `misaki>=0.7` (plain, no extras). If you're upgrading an
old venv:

```bash
cd mac
.venv_mac/bin/pip install 'misaki>=0.7'
```

**Do NOT install `misaki[en]`** — the `[en]` extra pulls in `spacy` →
`thinc` → `blis`, and `blis` fails to compile from source on Python 3.13+
(Cython header incompatibility). The base `misaki` package already includes
`misaki.en` with `trf=False` mode (dictionary + rule-based G2P), which is
what mlx-audio's KokoroPipeline uses.

### `from misaki import en` fails: `ModuleNotFoundError: No module named 'num2words'`

`misaki/en.py` imports `num2words` unconditionally at line 4, but the base
`misaki` package doesn't declare it as a dependency (packaging bug in misaki
— it's listed under the `[en]` extra instead of `install_requires`). Install
it separately:

```bash
cd mac
.venv_mac/bin/pip install num2words
```

The shipped `mac/requirements.txt` already includes `num2words>=0.5.12` so
fresh installs will pick it up automatically.

### `kokoro_server.py` crashes: `ModuleNotFoundError: No module named 'spacy'`

`misaki/en.py` line 10 does `import spacy` unconditionally. Real spaCy
can't be installed on Python 3.13+ because its dependency chain
(`spacy` → `thinc` → `blis`) requires compiling `blis` from source, and
the Cython headers are incompatible.

**Fix**: the shipped `mac/install_spacy_stub.sh` creates a lightweight
`spacy.py` stub module in the venv's site-packages that satisfies the
import without the heavy deps. mlx-audio's KokoroPipeline uses
`G2P(trf=False)` which never calls spaCy functions, so the stub is safe.

```bash
cd mac
./install_spacy_stub.sh
# or: make mac-spacy-stub
```

`venv_setup.sh` runs this automatically after installing requirements.

### `whisper_server.py` crashes: `NotImplementedError: Beam search decoder is not yet implemented`

**Root cause**: mlx-whisper 0.4.x has a different API than openai-whisper.
In mlx-whisper, `DecodingOptions.beam_size` defaults to `None` (greedy).
**ANY non-None value** — even `beam_size=1` — raises `NotImplementedError`
because beam search is not implemented. This differs from openai-whisper
where `beam_size=1` means greedy.

**Fix**: `whisper_server.py` must NOT pass `beam_size` to
`mlx_whisper.transcribe()` at all. The shipped version omits it. If you're
patching an older copy:

```bash
sed -i '' '/"beam_size": self.beam_size,/d' mac/whisper_server.py
```

This removes the line that passes beam_size, letting mlx-whisper default
to `None` (greedy decoding).

### OnIt log shows `ToolsNetMCPServer: Client failed to connect: unsupported operand type(s) for +: 'float' and 'Timeout'`

This is a **non-fatal warning inside OnIt itself**, not in our code. It is a
Python 3.14 compatibility bug in OnIt's MCP client (it tries to add a
`float` to an `httpx.Timeout` object, which 3.14's stricter type handling
rejects). OnIt still discovers its 12 local tools (`bash`, `read_file`,
`local_search`, etc.) and serves A2A normally. A2A `message/send` works.
Ignore the warning.

If it bothers you, run OnIt under Python 3.12 instead of 3.14 — but since
`onit` lives in its own conda env (`/opt/miniconda3/envs/onit`), it uses
whatever Python that env was built with, independent of `.venv_mac`.

### Whisper returns empty text

- Verify the PCM rate: the server expects **16 kHz mono int16**. If you
  send 44.1 kHz or 48 kHz, you'll get garbage or nothing.
- Try `make test-whisper` first; it sends a synthetic chirp and should
  return *some* JSON (the text may be empty since chirps aren't speech,
  but the JSON shape must be correct).
- Raise the model size if the mic is noisy: switch
  `whisper.model` to `mlx-community/whisper-medium-mlx-q4`.

### `mlx-audio` complains about missing `misaki`

Kokoro's tokenizer. Fix:

```bash
.venv_mac/bin/pip install misaki
```

## Raspberry Pi side

### `make pi-setup` fails on torch

The Pi's default pip index serves the right ARM wheel for torch, but on the
Pi Zero or older Pi 3 it may not. `venv_setup.sh` falls back to the CPU
index. If that still fails, install torch first:

```bash
.venv_genie/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv_genie/bin/pip install -r requirements.txt
```

### `sounddevice` cannot find PortAudio

Install the system library:

```bash
sudo apt install -y portaudio19-dev ffmpeg
```

Then rerun `make pi-setup`.

### Mic captures silence

1. Check the device list:
   ```bash
   .venv_genie/bin/python -c "import sounddevice as sd; print(sd.query_devices())"
   ```
2. Find the input device index for your USB mic.
3. Set it in `config/genie.yaml`:
   ```yaml
   mic:
     device: 3   # integer index from query_devices
   ```
4. Test with `arecord`:
   ```bash
   arecord -D plughw:1,0 -f S16_LE -r 16000 -c 1 -d 2 test.wav
   aplay test.wav
   ```

### VAD never fires (or fires constantly)

- **Never fires**: lower `vad.threshold` in `config/genie.yaml` (try 0.40).
  Check the mic isn't muted in ALSA: `alsamixer`, press F6, pick the USB mic,
  raise the capture level with the up arrow, press F4 to see capture controls.
- **Fires constantly**: raise `vad.threshold` (try 0.70). Increase
  `vad.silence_duration_ms` if it splits single sentences into multiple
  utterances (try 800 or 1000).

### Barge-in feels unresponsive

- Verify `vad.run_during_playback: true` in `config/genie.yaml`.
- The check happens once per 8 KB TTS chunk (~80 ms). For lower latency,
  shrink the chunk size in `genie/transport.py`:
  ```python
  chunk = s.recv(4096)   # was 8192
  ```
- Verify the speaker device supports low latency. In `config/genie.yaml`:
  ```yaml
  speaker:
    latency: low
  ```
  If low latency causes underruns (crackling), try `latency: interactive`
  or remove the field entirely.

### `onit serve a2a` is reachable from the Mac but not from the Pi

1. macOS firewall is blocking inbound. System Settings -> Network ->
   Firewall -> Options, allow `python3` (or whichever binary is running
   `onit serve a2a`).
2. The Mac is binding to `127.0.0.1` instead of `0.0.0.0`. Check
   `config/mac.yaml` -> `host: 0.0.0.0`.
3. mDNS is flaky. Set `mac_host: 192.168.x.x` in `config/genie.yaml`.

### OnIt forgets the conversation between turns

- Verify `session_id` in `config/genie.yaml` is stable across Pi restarts
  (either set it to a fixed UUID4 or leave it empty so Genie generates one
  per process - which means a new conversation each restart).
- The OnIt A2A client puts `context_id` in `params.message.context_id`.
  Inspect the actual JSON-RPC body by enabling debug logging:
  ```bash
  make pi-run -- --log-level DEBUG
  ```
  You should see `a2a_client` logging the POST URL and context_id.
- Check OnIt's session file directly:
  ```bash
  ls -la ~/.onit/sessions/ | tail -20
  tail -1 ~/.onit/sessions/<context_id>.jsonl | python3 -m json.tool
  ```

### Kokoro audio is clipped at the start

The Pi's PortAudio output may start slightly before the first chunk arrives,
producing a click. Mitigation: pre-buffer one chunk before starting playback.
Edit `genie/genie_main.py` `_speak_with_bargein`:

```python
# before self.speaker.start(), feed a tiny silence pad:
self.speaker.feed(b'\x00\x00' * 4800)   # 200 ms at 24 kHz
self.speaker.start()
```

## General

### Where are the logs?

- Mac: `mac/logs/{a2a,whisper,kokoro}.log` (truncated each `make mac-start`).
- Pi: stderr by default. Set `log.file: /tmp/genie.log` in
  `config/genie.yaml` to also write there.

### How do I expose the six ME4 demo docs to OnIt's local_search?

Set `documents_path` in `config/mac.yaml`:

```yaml
documents_path: /Users/yannamii/sandbox/ME4/me4 demo docs
```

Then while the A2A server is running, index them from inside the OnIt
conda env (not `.venv_mac`):

```bash
/opt/miniconda3/envs/onit/bin/python -c "
from src.tools.local_search import index_documents
index_documents('/Users/yannamii/sandbox/ME4/me4 demo docs')
"
```

This is idempotent - unchanged files are skipped. To verify:

```bash
/opt/miniconda3/envs/onit/bin/python -c "
from src.tools.local_search import local_search
for r in local_search('Mighty Mart inventory')[:3]:
    print(r)
"
```

### How do I switch the LLM model OnIt uses?

OnIt's model is configured in `~/.onit/config.toml`, not in this project's
config files. Edit that file and restart `make mac-start`.

### How do I run without a Pi (testing on a second Mac)?

The Pi side runs fine on any Linux/macOS box with a mic and speaker:

```bash
cd genie
./venv_setup.sh
./run.sh
```

Just make sure `mac_host` in `config/genie.yaml` resolves to the Mac
running the host services.
