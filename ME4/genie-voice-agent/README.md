# Genie - Full-Duplex Voice Agent

A Raspberry Pi + MacBook voice assistant. The Pi (Genie) captures audio and runs
Silero VAD; the Mac runs **mlx-whisper** for STT, **OnIt A2A** as the agent
brain (LLM + tools + MCP + RAG + web search), and **mlx-audio Kokoro** for TTS.
Audio is shipped over raw TCP. The user can interrupt Genie mid-speech - VAD
stays armed during playback, killing the TTS stream on the next detected
utterance.

> Renamed from the original "Beshie" reference design to **Genie**.

---

## 1. Architecture

```
+--------------------------------------------------------------+
| MacBook (host)                                               |
|                                                              |
|   start_all.sh  spawns three supervised processes:           |
|                                                              |
|   [ onit serve a2a :9001 ]   A2A JSON-RPC agent brain        |
|        ^   |  message/send                                   |
|        |   v  artifacts[*].parts[*].text                      |
|        |  +-------+                                          |
|        |  | OnIt  |  LLM + MCP + RAG + web search             |
|        |  +-------+                                          |
|                                                              |
|   [ mlx-whisper :9002 ]  raw 16 kHz PCM  -->  text           |
|        ^   |                                                |
|        |   v                                                |
|   [ mlx-audio Kokoro :9003 ]  text  -->  24 kHz PCM stream   |
|                                                              |
+--------------------------------------------------------------+
          ^                          |
          | 16 kHz PCM               | 24 kHz PCM
          | (mic)                    | (TTS)
          v                          v
+--------------------------------------------------------------+
| Raspberry Pi - Genie                                         |
|                                                              |
|   [ sounddevice mic ]                                        |
|        |                                                     |
|        v                                                     |
|   [ Silero VAD - always armed, incl. during playback ]       |
|        | speech_start / speech_end events                    |
|        v                                                     |
|   [ Genie orchestrator (asyncio) ]                           |
|        |                                                     |
|        +--> TCP 9002 (Whisper)   -> text                     |
|        +--> HTTP 9001 (OnIt A2A) -> reply text               |
|        +--> TCP 9003 (Kokoro)    -> PCM stream               |
|        |                                                     |
|        v                                                     |
|   [ sounddevice speaker ]  +  [ pretty stdout display ]      |
|                                                              |
|   Barge-in: VAD firing during playback cancels Kokoro socket |
|   and restarts the listen phase immediately.                 |
+--------------------------------------------------------------+
```

### Audio + control flow per turn

1. Pi captures 16 kHz mono int16 frames from the default mic.
2. Silero VAD inspects each 32 ms frame.
3. On `speech_start`, Pi opens a TCP socket to Mac:9002 and starts streaming PCM.
4. On `speech_end` (trailing silence > `silence_duration_ms`), Pi half-closes
   the socket. Mac runs `mlx_whisper.transcribe(...)`, returns UTF-8 JSON
   `{"text": "..."}`.
5. Pi POSTs the transcript as an A2A `message/send` JSON-RPC request to
   `http://<mac>:9001/` with `context_id = <genie session uuid>` so OnIt
   persists the conversation in its `.jsonl` session file.
6. Pi extracts reply text from `result.artifacts[*].parts[*].text`, prints it,
   then opens a TCP socket to Mac:9003, length-prefixes the text, and starts
   playing the streamed 24 kHz int16 PCM.
7. VAD keeps running. If speech is detected during playback, the orchestrator
   closes the Kokoro socket (Mac notices EPIPE and stops generating), aborts
   the PortAudio stream, and returns to step 2.

### Why three TCP services instead of one fat server

- Independent restart: re-quantize Whisper without touching OnIt's session.
- Independent logs and exit codes.
- OnIt already speaks A2A over HTTP; we don't reinvent it.
- Raw PCM over TCP avoids HTTP/base64 framing overhead for low-latency
  full-duplex.

---

## 2. Repository layout

```
genie-voice-agent/
+- config/
|   +- mac.yaml            # ports, mlx model repos, voice
|   +- genie.yaml          # mic, VAD, speaker, OnIt context
+- mac/                    # MacBook host (STT + agent + TTS)
|   +- requirements.txt
|   +- venv_setup.sh       # creates .venv_mac
|   +- start_all.sh        # launches onit a2a + whisper + kokoro
|   +- stop_all.sh
|   +- whisper_server.py   # TCP 9002 - mlx-whisper
|   +- kokoro_server.py    # TCP 9003 - mlx-audio Kokoro
|   +- a2a_healthcheck.py  # curls /.well-known/agent-card.json
+- genie/                  # Raspberry Pi (Genie)
|   +- requirements.txt
|   +- venv_setup.sh       # creates .venv_genie
|   +- run.sh
|   +- genie_main.py       # full-duplex orchestrator
|   +- audio_io.py         # sounddevice mic + speaker
|   +- vad.py              # Silero VAD wrapper
|   +- transport.py        # TCP clients to whisper + kokoro
|   +- a2a_client.py       # HTTP JSON-RPC client to OnIt A2A
|   +- display.py          # colored stdout
+- scripts/
|   +- test_whisper.sh     # send a wav, get text back
|   +- test_kokoro.sh      # send text, get wav back
|   +- test_a2a.sh         # send a task, get reply
|   +- test_pipeline.sh    # full end-to-end without a mic
+- docs/
|   +- ARCHITECTURE.md
|   +- TROUBLESHOOTING.md
+- Makefile
+- README.md               # this file
```

---

## 3. Prerequisites

### Mac (Apple Silicon, macOS 13.5+)

- Python 3.11, 3.12, 3.13, or 3.14. `mlx-whisper` and `mlx-audio` ship
  pure-Python `py3-none-any` wheels, and `mlx` itself has `cp311`-`cp314`
  macOS arm64 wheels. 3.12 is the safest pick if you have a choice.
- `onit` already installed. The chat transcript confirms `onit 0.1.5a0` lives
  at `/opt/miniconda3/envs/onit/bin/onit`. The shipped `config/mac.yaml`
  already points `onit.binary` at that absolute path, so you do **not** need
  to activate the `onit` conda env before running `make mac-start`.
- ~2 GB free for model weights (whisper-small-mlx + Kokoro-82M).
- macOS firewall: allow incoming TCP on 9001/9002/9003 when first prompted.

### Raspberry Pi (4B or 5, Bookworm 64-bit)

- Python 3.11+ (system python on Bookworm is fine).
- A USB microphone or a HAT mic array (ReSpeaker, etc.).
- A speaker (3.5mm, USB, or HAT).
- `avahi-daemon` running (default on Raspberry Pi OS):
  ```bash
  sudo systemctl enable --now avahi-daemon
  ```
- ALSA working: `arecord -l` lists the mic, `aplay -l` lists the speaker.

### Network

- Both boxes on the same LAN / VLAN.
- Pi can resolve `<mac>.local`:
  ```bash
  ping yannamii-mac.local        # from the Pi
  ```
  If mDNS is flaky, set `mac_host:` in `config/genie.yaml` to the Mac's IP.

---

## 4. Setup - Mac

```bash
# 1. Clone / unpack
cd ~/projects/genie-voice-agent

# 2. (optional) point OnIt binary at the conda env if `onit` isn't on PATH
#    Edit config/mac.yaml:
#      onit.binary: /opt/miniconda3/envs/onit/bin/onit

# 3. Create the Mac venv and install mlx-whisper + mlx-audio
make mac-setup
#   equivalently: cd mac && ./venv_setup.sh

# 4. (optional) expose the six ME4 demo docs to OnIt's local_search
#    Edit config/mac.yaml:
#      documents_path: /Users/yannamii/sandbox/ME4/me4 demo docs
#    Then, while the A2A server is running, from inside the onit env:
#      /opt/miniconda3/envs/onit/bin/python -c "
#        from src.tools.local_search import index_documents
#        index_documents('/Users/yannamii/sandbox/ME4/me4 demo docs')
#      "
```

`mac-setup` produces `.venv_mac/` with: `mlx`, `mlx-whisper`, `mlx-audio`,
`soundfile`, `numpy`, `pyyaml`, `requests`.

### Running the Mac side

```bash
make mac-start
#   equivalently: cd mac && ./start_all.sh
#
# This will:
#   1. Activate .venv_mac
#   2. Start  onit serve a2a --port 9001             (subprocess)
#   3. Wait for http://localhost:9001/.well-known/agent-card.json
#   4. Start whisper_server.py  on 0.0.0.0:9002
#   5. Start kokoro_server.py   on 0.0.0.0:9003
#   6. Tail the combined log to the current terminal.
#
# Stop with Ctrl-C, or in another terminal:
make mac-stop
```

Individual smoke tests:

```bash
make test-a2a        # POST a "hello" task to localhost:9001
make test-whisper    # pipe scripts/fixtures/hello.wav to localhost:9002
make test-kokoro     # send "Hello from Genie." to localhost:9003, save wav
make test-pipeline   # full STT -> OnIt -> TTS path, no mic required
```

---

## 5. Setup - Raspberry Pi (Genie)

On the Pi:

```bash
# 1. Get the project onto the Pi (scp / git clone / rsync)
cd ~/genie-voice-agent

# 2. (optional) tune mic/speaker device indices in config/genie.yaml
#    Run `python -m sounddevice` from the venv after setup to list devices.

# 3. Create the Genie venv
make pi-setup
#   equivalently: cd genie && ./venv_setup.sh

# 4. Make sure the Mac side is already running (see section 4).

# 5. Run Genie
make pi-run
#   equivalently: cd genie && ./run.sh
```

`pi-setup` produces `.venv_genie/` with: `sounddevice`, `silero-vad`,
`torch` (CPU), `numpy`, `pyyaml`, `requests`, `colorama`.

You should see, on first speech:

```
[genie] booting... session=7e3f... (OnIt context_id)
[genie] listening (VAD threshold=0.55)
[genie] speech detected, streaming to whisper@yannamii-mac.local:9002
[genie] stt: "Hey Genie, what's on my schedule today?"
[genie] a2a: 1.84s  ->  "You have two meetings: ..."
[genie] tts: streaming kokoro audio...
[genie] speaking... (interruptible)
[genie] done.
```

If you start speaking during the "speaking..." phase, Genie kills the Kokoro
socket, drops the speaker, and the loop returns to `listening`.

---

## 6. OnIt A2A - what the project assumes

Verified against `onit 0.1.5a0` at `/Users/yannamii/onit`:

| Concern                  | Behavior                                                                 |
|--------------------------|--------------------------------------------------------------------------|
| Server command           | `onit serve a2a --port 9001`                                             |
| JSON-RPC endpoint        | `POST http://<mac>:9001/`                                                |
| Agent card               | `GET http://<mac>:9001/.well-known/agent-card.json`                      |
| Send task                | JSON-RPC `message/send` with `params.message.parts = [{kind:text,text}]`|
| Reply extraction         | `result.artifacts[*].parts[*].text` joined with `\n`                     |
| Session persistence      | `params.message.context_id` -> OnIt's `~/.onit/sessions/<uuid>.jsonl`    |
| File upload              | `POST /uploads/<session_id>/` (multipart) - not used in v1              |
| Streaming                | Off by default. Project uses non-streaming `message/send`.               |

The Genie client generates one UUID4 per process and reuses it as
`context_id` for every turn, so OnIt replays the last 10 exchanges into the
prompt (see `chat.py:1704` in OnIt). To get a fresh conversation, restart
Genie or set a new `session_id` in `config/genie.yaml`.

---

## 7. Configuration cheat sheet

### `config/mac.yaml`

| Key                     | Default                                  | Notes                                   |
|-------------------------|------------------------------------------|-----------------------------------------|
| `mdns_name`             | `yannamii-mac`                           | advertise as `<name>.local`             |
| `onit.binary`           | `onit`                                   | set to absolute path if not on PATH     |
| `onit.port`             | `9001`                                   | A2A JSON-RPC                            |
| `whisper.port`          | `9002`                                   | PCM-in -> text-out TCP                  |
| `whisper.model`         | `mlx-community/whisper-small-mlx-q4`     | HF repo id                              |
| `whisper.language`      | `en`                                     | pass to mlx_whisper.transcribe          |
| `kokoro.port`           | `9003`                                   | text-in -> PCM-out TCP                  |
| `kokoro.model_id`       | `prince-canuma/Kokoro-82M`               | HF repo id                              |
| `kokoro.voice`          | `af_heart`                               | American English female                 |
| `documents_path`        | `""`                                     | path to index for OnIt's local_search   |

### `config/genie.yaml`

| Key                     | Default                                  | Notes                                   |
|-------------------------|------------------------------------------|-----------------------------------------|
| `mac_host`              | `yannamii-mac.local`                     | mDNS; replace with IP if avahi is flaky |
| `session_id`            | `""`                                     | empty => fresh UUID4 each run           |
| `vad.threshold`         | `0.55`                                   | raise for noisy rooms                   |
| `vad.silence_duration_ms`| `600`                                   | trailing silence to end utterance       |
| `vad.run_during_playback`| `true`                                  | enables barge-in                        |
| `mic.device`            | `null`                                   | null=system default; int=index          |
| `speaker.device`        | `null`                                   | null=system default; int=index          |
| `display.show_latency`  | `true`                                   | per-turn STT/LLM/TTS timing             |

---

## 8. Common commands

```bash
# Mac
make mac-setup        # one-time install
make mac-start        # start onit + whisper + kokoro
make mac-stop         # kill them
make mac-logs         # tail logs

# Pi
make pi-setup         # one-time install
make pi-run           # start Genie

# Tests
make test-a2a         # onit A2A round-trip
make test-whisper     # STT round-trip
make test-kokoro      # TTS round-trip
make test-pipeline    # end-to-end synthetic

# Packaging
make zip              # produces ../genie-voice-agent.zip
make clean            # remove venvs + logs
```

---

## 9. Troubleshooting

See `docs/TROUBLESHOOTING.md` for the full list. Top three:

1. **Pi can't resolve `yannamii-mac.local`** - make sure `avahi-daemon` runs on
   both boxes, or set `mac_host: 192.168.x.x` in `config/genie.yaml`.
2. **`onit` not found** when running `make mac-start` - set
   `onit.binary: /opt/miniconda3/envs/onit/bin/onit` in `config/mac.yaml`.
3. **No audio devices** on the Pi - run `arecord -l` and `aplay -l`; if the
   device is plugged in but not default, set `mic.device` / `speaker.device`
   in `config/genie.yaml` to the integer index from `python -m sounddevice`.

---

## 10. License

MIT. See headers in each file. The MLX model weights (whisper-small-mlx,
Kokoro-82M) retain their own upstream licenses.
