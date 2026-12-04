#!/usr/bin/env bash
# =============================================================================
# scripts/test_kokoro.sh
# Standalone smoke test for mac/kokoro_server.py.
# Requires: kokoro_server running on the Mac (make mac-start).
#
# Sends a short string to TCP 9003, captures the streamed 24 kHz int16 PCM,
# wraps a WAV header around it, and saves to scripts/test_kokoro_out.wav.
# =============================================================================
set -euo pipefail

HOST="${KOKORO_HOST:-127.0.0.1}"
PORT="${KOKORO_PORT:-9003}"
TEXT="${KOKORO_TEXT:-Hello from Genie. The full-duplex voice agent is now streaming audio from the Mac to the Raspberry Pi.}"
OUT="${KOKORO_OUT:-scripts/test_kokoro_out.wav}"
PY="${PYTHON:-python3}"

echo "[test-kokoro] sending text to $HOST:$PORT:"
echo "  $TEXT"
echo

$PY - "$HOST" "$PORT" "$TEXT" "$OUT" <<'PY'
import socket, struct, wave, sys
host, port, text, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
enc = text.encode('utf-8')
print(f"[test-kokoro] encoded {len(enc)} bytes")
s = socket.create_connection((host, port), timeout=15)
s.sendall(struct.pack('>I', len(enc)) + enc)
pcm = bytearray()
while True:
    chunk = s.recv(8192)
    if not chunk: break
    pcm.extend(chunk)
s.close()
print(f"[test-kokoro] received {len(pcm)} PCM bytes ({len(pcm)/48000:.2f}s @ 24kHz)")
with wave.open(out, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
    w.writeframes(bytes(pcm))
print(f"[test-kokoro] wrote {out}")
PY

echo
echo "[test-kokoro] play it back with:"
echo "  afplay $OUT            # macOS"
echo "  aplay  $OUT            # Linux/Pi"
