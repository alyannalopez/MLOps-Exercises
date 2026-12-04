#!/usr/bin/env bash
# =============================================================================
# scripts/test_a2a.sh
# Standalone smoke test for the OnIt A2A JSON-RPC endpoint.
# Requires: onit serve a2a running on the Mac (make mac-start).
#
# Sends one message/send with a "hello" task, prints the agent's reply text.
# =============================================================================
set -euo pipefail

HOST="${A2A_HOST:-127.0.0.1}"
PORT="${A2A_PORT:-9001}"
TASK="${A2A_TASK:-Hello, please reply with one short sentence confirming you can hear me.}"
CTX="${A2A_CONTEXT:-genie-test-$(date +%s)}"

echo "[test-a2a] POST http://$HOST:$PORT/  context_id=$CTX"
echo "[test-a2a] task: $TASK"
echo

RESP=$(curl -sS -X POST "http://$HOST:$PORT/" \
  -H "Content-Type: application/json" \
  -d "$(cat <<JSON
{
  "jsonrpc": "2.0",
  "id": "test-001",
  "method": "message/send",
  "params": {
    "message": {
      "role": "user",
      "context_id": "$CTX",
      "parts": [{"kind": "text", "text": "$TASK"}]
    }
  }
}
JSON
)")

echo "[test-a2a] raw JSON-RPC response:"
echo "$RESP" | python3 -m json.tool 2>/dev/null || echo "$RESP"
echo

echo "[test-a2a] extracted reply text:"
echo "$RESP" | python3 -c "
import sys, json
r = json.load(sys.stdin)
if 'error' in r:
    print('ERROR:', r['error']); sys.exit(1)
res = r.get('result', {})
texts = []
for art in res.get('artifacts', []) or []:
    for p in art.get('parts', []) or []:
        if p.get('kind') == 'text':
            texts.append(p.get('text', ''))
out = '\n'.join(t for t in texts if t).strip()
print(out if out else '(no text in artifacts)')
"
