#!/usr/bin/env bash
# =============================================================================
# scripts/test_pipeline.sh
# End-to-end synthetic pipeline test, no microphone required.
#
# Flow:
#   fixture_text -> (skip Whisper, since we have no mic) -> OnIt A2A -> Kokoro
#
# Verifies that OnIt returns a non-empty reply and Kokoro produces non-zero
# PCM bytes. Useful to confirm the three Mac services can talk to each other
# before plugging in the Pi.
# =============================================================================
set -euo pipefail

HOST_MAC="${MAC_HOST:-127.0.0.1}"
A2A_PORT="${A2A_PORT:-9001}"
KOKORO_PORT="${KOKORO_PORT:-9003}"
WHISPER_PORT="${WHISPER_PORT:-9002}"
PY="${PYTHON:-python3}"

PROMPT="${PROMPT:-Say one friendly sentence introducing yourself as Genie, the voice agent.}"

echo "[test-pipeline] step 1: whisper_server healthcheck (TCP connect only)"
$PY - "$HOST_MAC" "$WHISPER_PORT" <<'PY'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
try:
    s = socket.create_connection((host, port), timeout=3)
    s.close()
    print(f"[test-pipeline] whisper OK at {host}:{port}")
except Exception as e:
    print(f"[test-pipeline] whisper FAIL at {host}:{port}: {e}"); sys.exit(1)
PY

echo "[test-pipeline] step 2: OnIt A2A message/send"
REPLY=$($PY - "$HOST_MAC" "$A2A_PORT" "$PROMPT" <<'PY'
import sys, json, urllib.request, uuid
host, port, prompt = sys.argv[1], int(sys.argv[2]), sys.argv[3]
url = f"http://{host}:{port}/"
body = {
  "jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "message/send",
  "params": {"message": {"role": "user",
                         "context_id": "genie-pipeline-test",
                         "parts": [{"kind": "text", "text": prompt}]}}
}
req = urllib.request.Request(url, data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    resp = json.load(r)
if "error" in resp:
    print("A2A error:", resp["error"]); sys.exit(2)
res = resp.get("result", {})
texts = []
for art in res.get("artifacts", []) or []:
    for p in art.get("parts", []) or []:
        if p.get("kind") == "text":
            texts.append(p.get("text",""))
out = "\n".join(t for t in texts if t).strip()
if not out:
    print("A2A returned empty reply"); sys.exit(3)
print(out)
PY
)
echo "[test-pipeline] OnIt reply:"
echo "  $REPLY"
echo

echo "[test-pipeline] step 3: Kokoro TTS for the reply"
$PY - "$HOST_MAC" "$KOKORO_PORT" "$REPLY" <<'PY'
import socket, struct, sys
host, port, text = sys.argv[1], int(sys.argv[2]), sys.argv[3]
enc = text.encode('utf-8')
s = socket.create_connection((host, port), timeout=15)
s.sendall(struct.pack('>I', len(enc)) + enc)
total = 0
while True:
    c = s.recv(8192)
    if not c: break
    total += len(c)
s.close()
print(f"[test-pipeline] kokoro streamed {total} PCM bytes ({total/48000:.2f}s)")
if total == 0:
    print("FAIL: kokoro produced no audio"); sys.exit(4)
print("[test-pipeline] PASS - end-to-end pipeline works.")
PY
