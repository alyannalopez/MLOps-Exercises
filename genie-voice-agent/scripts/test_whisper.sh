#!/usr/bin/env bash
# =============================================================================
# scripts/test_whisper.sh
# Standalone smoke test for mac/whisper_server.py.
# Requires: whisper_server running on the Mac (make mac-start).
#
# Sends a synthetic 16 kHz mono int16 WAV (1 second of chirp + silence) to
# TCP 9002, prints the returned JSON.
# =============================================================================
set -euo pipefail

HOST="${WHISPER_HOST:-127.0.0.1}"
PORT="${WHISPER_PORT:-9002}"

# Generate a fixture wav if numpy is available; otherwise fall back to a
# tiny pre-baked one. We try both python3 and the mac venv.
FIXTURE="${TMPDIR:-/tmp}/genie_test_whisper.wav"
PY="${PYTHON:-python3}"

cat > /tmp/genie_mkwav.py <<'PY'
import numpy as np, wave, struct, sys
sr = 16000
duration = 1.5
t = np.linspace(0, duration, int(sr*duration), endpoint=False)
# mix of 220Hz + 440Hz at low volume (won't transcribe to anything meaningful,
# but it exercises the pipeline end-to-end)
sig = 0.2 * (np.sin(2*np.pi*220*t) + 0.5*np.sin(2*np.pi*440*t))
sig = (sig * 32767).astype('<i2')
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes(sig.tobytes())
print(f"wrote {sys.argv[1]} ({len(sig)*2} bytes)")
PY

if $PY -c "import numpy, wave" 2>/dev/null; then
  $PY /tmp/genie_mkwav.py "$FIXTURE"
else
  # no numpy - emit a minimal silent wav with stdlib only
  $PY - <<PY
import wave, struct
sr=16000
with wave.open("$FIXTURE",'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes(b'\x00\x00' * sr * 2)
print("wrote $FIXTURE (silent, stdlib)")
PY
fi

echo "[test-whisper] sending $FIXTURE to $HOST:$PORT ..."

# Strip the 44-byte WAV header and stream raw PCM to the server,
# then read 4 bytes of length prefix + JSON body.
$PY - <<PY
import socket, struct, json, sys
host = "$HOST"; port = $PORT; fix = "$FIXTURE"
with open(fix, 'rb') as f:
    wav = f.read()
pcm = wav[44:]   # strip 44-byte WAV header (PCM bytes follow)
print(f"[test-whisper] pcm bytes={len(pcm)} ({len(pcm)/32000:.2f}s)")
s = socket.create_connection((host, port), timeout=10)
s.sendall(pcm)
s.shutdown(socket.SHUT_WR)
hdr = b''
while len(hdr) < 4:
    c = s.recv(4 - len(hdr))
    if not c: print("server closed early"); sys.exit(1)
    hdr += c
length, = struct.unpack('>I', hdr)
if length == 0xFFFFFFFF:
    err_hdr = b''
    while len(err_hdr) < 4: err_hdr += s.recv(4-len(err_hdr))
    err_len, = struct.unpack('>I', err_hdr)
    err = s.recv(err_len)
    print("ERROR:", err.decode('utf-8', 'replace')); sys.exit(2)
body = b''
while len(body) < length: body += s.recv(length-len(body))
s.close()
obj = json.loads(body.decode('utf-8'))
print("[test-whisper] reply JSON:")
print(json.dumps(obj, indent=2))
print()
print(f"[test-whisper] text: {obj.get('text','')!r}")
PY
