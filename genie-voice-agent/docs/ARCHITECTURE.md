# Genie Voice Agent - Architecture

This document expands on the README's overview. For setup commands see
`../README.md`; for runtime issues see `TROUBLESHOOTING.md`.

## 1. Component map

```
+------------------------------------------------------------+
| MacBook                                                    |
|                                                            |
|  start_all.sh (supervisor)                                 |
|    |                                                       |
|    +-- onit serve a2a :9001  (subprocess, onit conda env)  |
|    |     JSON-RPC 2.0 over HTTP                            |
|    |     GET /.well-known/agent-card.json                  |
|    |     POST / message/send, tasks/get, tasks/cancel      |
|    |     session store: ~/.onit/sessions/<uuid>.jsonl      |
|    |                                                       |
|    +-- python whisper_server.py :9002                      |
|    |     TCP server, 16 kHz mono int16 PCM in, JSON out    |
|    |     backend: mlx_whisper.transcribe(numpy.float32)    |
|    |                                                       |
|    +-- python kokoro_server.py  :9003                      |
|          TCP server, UTF-8 text in, int16 PCM out          |
|          backend: mlx_audio.tts.models.kokoro.KokoroPipeline
|          yields float32 24 kHz chunks -> int16 streamed    |
|          (stops on BrokenPipeError => barge-in)            |
|                                                            |
+------------------------------------------------------------+
        ^                                 |
        | TCP 9002: PCM                   | TCP 9003: PCM stream
        | HTTP 9001: JSON-RPC             |
        v                                 v
+------------------------------------------------------------+
| Raspberry Pi - Genie                                       |
|                                                            |
|  genie_main.py (orchestrator, single thread + helpers)     |
|    |                                                       |
|    +-- audio_io.MicCapture      (sounddevice RawInputStream)|
|    |     16 kHz int16 mono, 512-sample blocks               |
|    |                                                       |
|    +-- vad.VADController         (Silero v5, 32 ms frames)  |
|    |     state machine: IDLE <-> SPEECH                     |
|    |     emits: ("speech_start", ts)                        |
|    |            ("speech_end",   ts, bytes utterance_pcm)   |
|    |     keeps preroll ring buffer so detected speech       |
|    |     starts with its onset, not mid-phoneme             |
|    |     ALWAYS RUNNING, including during TTS playback      |
|    |     (this is the source of barge-in)                   |
|    |                                                       |
|    +-- transport.transcribe_pcm  -> 9002  (blocking)        |
|    +-- a2a_client.OnItA2AClient  -> 9001  (blocking HTTP)   |
|    +-- transport.stream_tts      -> 9003  (generator)       |
|    +-- audio_io.SpeakerPlayback (sounddevice OutputStream)  |
|    |     24 kHz int16 mono, internal byte buffer            |
|    |     flush() drops buffer for barge-in                  |
|    |                                                       |
|    +-- display.*  colorama pretty stdout + spinner          |
|                                                            |
+------------------------------------------------------------+
```

## 2. Per-turn sequence

```
TIME -->
                                                                  barge-in window
                                                  <--------- TTS streaming --------->
t0: user starts speaking
    VAD: IDLE -> SPEECH, push ("speech_start", t0)
    mic PCM appended to utterance buffer (incl. preroll)
    orchestrator display.speech_detected()

t1: user stops speaking (>= silence_duration_ms)
    VAD: SPEECH -> IDLE, push ("speech_end", t1, utterance_pcm)
    orchestrator _wait_for_utterance() returns pcm

t1 -> t2: STT (TCP 9002)
    sendall(utterance_pcm)
    shutdown(SHUT_WR)              # FIN -> mac transcribes
    recv 4-byte len + JSON body
    display.stt(text, latency)

t2 -> t3: A2A (HTTP POST 9001)
    {"jsonrpc":"2.0","method":"message/send",
     "params":{"message":{"role":"user","context_id":<genie session uuid>,
                          "parts":[{"kind":"text","text":<transcript>}]}}}
    spinner thread running
    parse result.artifacts[*].parts[*].text
    display.a2a_reply(reply, latency)

t3 -> t4: TTS + playback
    speaker.start()
    open TCP 9003, sendall(4-byte len + text)
    for chunk in recv(8192):
        speaker.feed(chunk)
        ev = vad.poll()            # NON-blocking
        if ev == ("speech_start", ...):
            cancel_event.set()     # closes 9003 socket from our side
            speaker.flush()        # drop queued bytes
            break                  # loop back to _wait_for_utterance()
    speaker.wait_drained()         # play out remaining buffered audio
    speaker.stop()

t4: ready for next turn
```

## 3. Barge-in - why it actually works

Full-duplex here is not symmetric audio (you cannot hear Genie while talking
to it - that's a hardware echo-cancellation problem). It means: **Genie's
listening pipeline never stops, so the user can interrupt the reply**.

Three things must all be true for barge-in to work:

1. **VAD thread runs during playback.** `vad.run_during_playback=true` in
   `config/genie.yaml`; the VAD thread is started once at boot and never
   stopped, so it keeps emitting speech_start events even while the speaker
   is busy.

2. **Orchestrator peeks the VAD queue between TTS chunks.**
   `_speak_with_bargein` calls `self.vad_ctrl.poll()` after every
   `stream_tts` yield (~8 KB = ~80 ms). Worst-case barge-in latency: 80 ms
   to detect + ~50 ms VAD detection + ~20 ms speaker flush = ~150 ms.

3. **Closing the Kokoro socket from the Pi side stops generation on the Mac.**
   `mac/kokoro_server.py` writes PCM with `sock.sendall(pcm)`. When the Pi
   closes the socket, the next `sendall` raises `BrokenPipeError`, the
   handler breaks out of the `pipeline(...)` iterator, and the Mac frees
   the MLX compute. There is no need for an explicit cancel RPC.

After barge-in, the VAD is in SPEECH state. The orchestrator loops back to
`_wait_for_utterance`, which simply blocks on `vad.wait_event` for the next
`("speech_end", ts, pcm)` - i.e. the barge-in utterance - and the new turn
runs against the same OnIt `context_id`, so OnIt's `.jsonl` history includes
the interrupted reply as well.

## 4. Session persistence

| Scope                 | Identity                                            | Persistence                                              |
|-----------------------|-----------------------------------------------------|----------------------------------------------------------|
| Genie <-> OnIt        | `params.message.context_id` = `cfg.session_id`     | OnIt's `~/.onit/sessions/<context_id>.jsonl`             |
|                       |   (UUID4 if empty)                                  |   replays last 10 turns into prompt (`chat.py:1704`)     |
| OnIt agent loop       | OnIt's own `session_id` field                       | Run-state in `~/.onit/sessions/<id>.state.json`          |
| Whisper / Kokoro      | none                                                | stateless TCP request/response                           |

To start a fresh conversation without restarting the Pi: change
`session_id:` in `config/genie.yaml` to a new UUID4 and rerun `make pi-run`.

## 5. Wire protocols

### Whisper TCP (port 9002)

```
client -> server : raw little-endian int16 PCM, 16 kHz mono
client -> server : FIN (shutdown SHUT_WR)
server -> client : 4-byte big-endian length + UTF-8 JSON
                    body: {"text": "...", "language": "en"}
                  OR
                    4-byte 0xFFFFFFFF + 4-byte len + UTF-8 error text
server -> client : FIN
```

### Kokoro TCP (port 9003)

```
client -> server : 4-byte big-endian length + UTF-8 text
server -> client : raw little-endian int16 PCM, 24 kHz mono (streamed)
server -> client : FIN when generation done
                  (or EPIPE -> BrokenPipeError on the server side when
                   the Pi closes for barge-in)
```

### OnIt A2A HTTP (port 9001)

```
GET  /.well-known/agent-card.json   -> 200 AgentCard JSON

POST /   Content-Type: application/json
  {
    "jsonrpc": "2.0",
    "id": "<uuid>",
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "context_id": "<genie session uuid>",
        "parts": [{"kind": "text", "text": "<transcript>"}]
      }
    }
  }

Response:
  {
    "jsonrpc": "2.0",
    "id": "<uuid>",
    "result": {
      "id": "<task_id>",
      "context_id": "<genie session uuid>",
      "status": {"state": "completed"},
      "artifacts": [
        {"parts": [{"kind": "text", "text": "<reply>"}]}
      ]
    }
  }
```

## 6. Why three processes and not one

- **Isolation**: re-quantize Whisper without losing OnIt's conversation.
- **Memory**: mlx-whisper and mlx-audio each hold MLX arrays that don't
  share memory well; separate processes let the OS manage RSS.
- **OnIt is already a server**: `onit serve a2a` exists and speaks A2A;
  reimplementing it inside a Python supervisor would just add bugs.
- **Barge-in**: a separate Kokoro process dies cleanly on socket close.

## 7. Latency budget (target, on M1 + Pi 5)

| Stage                  | Budget       | Notes                                           |
|------------------------|--------------|-------------------------------------------------|
| Mic -> VAD             | 32 ms        | one Silero frame                                |
| VAD speech_end         | 600 ms       | configurable trailing silence                   |
| Whisper STT            | ~150 ms      | mlx-whisper-small on M1 for 3 s utterance       |
| OnIt A2A first token   | 800-3000 ms  | depends on agent loop depth; spinner hides it   |
| OnIt full reply        | varies       | non-streaming message/send; we wait for full    |
| Kokoro first PCM       | ~100 ms      | pipeline yields per-sentence chunks             |
| Speaker buffer         | ~40 ms       | PortAudio low-latency                           |
| **End-to-end (spoken)**| **~2-4 s**   | acceptable for a voice agent                    |

Barge-in responsiveness: **~150 ms** from speech onset to speaker silence.
