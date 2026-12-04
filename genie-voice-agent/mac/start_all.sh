#!/usr/bin/env bash
# =============================================================================
# mac/start_all.sh
# Supervised launcher for the three Mac-side processes:
#   1. onit serve a2a --port 9001        (subprocess, logs to mac/logs/a2a.log)
#   2. python whisper_server.py          (logs to mac/logs/whisper.log)
#   3. python kokoro_server.py           (logs to mac/logs/kokoro.log)
#
# The launcher:
#   - activates .venv_mac
#   - resolves the onit binary (PATH or config onit.binary)
#   - starts onit a2a first, waits for the agent-card healthcheck
#   - then starts whisper + kokoro
#   - tails the combined log until Ctrl-C, then cleans up all three
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv_mac"
LOG_DIR="$SCRIPT_DIR/logs"
CFG="${CFG:-$SCRIPT_DIR/../config/mac.yaml}"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[mac] ERROR: $VENV_DIR not found. Run 'make mac-setup' first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

mkdir -p "$LOG_DIR"
# Truncate logs so each run starts clean.
: > "$LOG_DIR/a2a.log"
: > "$LOG_DIR/whisper.log"
: > "$LOG_DIR/kokoro.log"

# ---- resolve config values -------------------------------------------------
cfg_get() {
  python - "$1" "$CFG" <<'PY'
import sys, yaml
key, path = sys.argv[1], sys.argv[2]
with open(path) as f:
    cfg = yaml.safe_load(f) or {}
node = cfg
for part in key.split("."):
    if not isinstance(node, dict) or part not in node:
        sys.exit(2)
    node = node[part]
print(node)
PY
}

ONIT_BIN="$(cfg_get onit.binary || true)"
ONIT_BIN="${ONIT_BIN:-onit}"
ONIT_PORT="$(cfg_get onit.port || echo 9001)"
WHISPER_PORT="$(cfg_get whisper.port || echo 9002)"
KOKORO_PORT="$(cfg_get kokoro.port || echo 9003)"
BIND_HOST="$(cfg_get host || echo 0.0.0.0)"
WAIT_S="$(cfg_get onit.startup_wait_s || echo 20)"

if ! command -v "$ONIT_BIN" >/dev/null 2>&1; then
  echo "[mac] ERROR: onit binary '$ONIT_BIN' not on PATH." >&2
  echo "[mac]        Set onit.binary in config/mac.yaml to the absolute path," >&2
  echo "[mac]        e.g. /opt/miniconda3/envs/onit/bin/onit" >&2
  exit 1
fi

# ---- Generate project-specific OnIt runtime configuration -----------------
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

ONIT_PYTHON="${ONIT_PYTHON:-/opt/miniconda3/envs/onit/bin/python}"
ONIT_PROJECT_CONFIG="$PROJECT_DIR/config/onit-genie.yaml"
ONIT_INSTRUCTIONS="$PROJECT_DIR/config/agent_instructions.md"
ONIT_RUNTIME_CONFIG="$PROJECT_DIR/.onit-data/onit-genie.runtime.yaml"

if [[ ! -x "$ONIT_PYTHON" ]]; then
  echo "[mac] ERROR: OnIt Python interpreter not found: $ONIT_PYTHON" >&2
  exit 1
fi

if [[ ! -f "$ONIT_PROJECT_CONFIG" || ! -f "$ONIT_INSTRUCTIONS" ]]; then
  echo "[mac] ERROR: Project OnIt configuration or instructions file is missing." >&2
  exit 1
fi

echo "[mac] generating project-specific OnIt configuration..."

"$ONIT_PYTHON" "$SCRIPT_DIR/build_onit_config.py"

echo "[mac] runtime configuration: $ONIT_RUNTIME_CONFIG"

# ---- 1. start onit serve a2a -----------------------------------------------
echo "[mac] starting onit serve a2a --port $ONIT_PORT (binary: $ONIT_BIN)"
"$ONIT_BIN" --config "$ONIT_RUNTIME_CONFIG" serve a2a --port "$ONIT_PORT" >"$LOG_DIR/a2a.log" 2>&1 &
A2A_PID=$!
echo "[mac] onit a2a pid=$A2A_PID"

# ---- 2. wait for the agent card healthcheck --------------------------------
echo "[mac] waiting for A2A healthcheck (max ${WAIT_S}s) ..."
if ! python a2a_healthcheck.py --host 127.0.0.1 --port "$ONIT_PORT" \
        --timeout-s "$WAIT_S" --interval-s 0.5; then
  echo "[mac] ERROR: onit a2a did not become healthy in ${WAIT_S}s." >&2
  echo "[mac] ----- last 40 lines of a2a.log -----" >&2
  tail -n 40 "$LOG_DIR/a2a.log" >&2 || true
  kill "$A2A_PID" 2>/dev/null || true
  exit 1
fi

# ---- 3. start whisper + kokoro ---------------------------------------------
echo "[mac] starting whisper_server on $BIND_HOST:$WHISPER_PORT"
python whisper_server.py --config "$CFG" --host "$BIND_HOST" --port "$WHISPER_PORT" \
  >"$LOG_DIR/whisper.log" 2>&1 &
WHISPER_PID=$!
echo "[mac] whisper pid=$WHISPER_PID"

echo "[mac] starting kokoro_server on $BIND_HOST:$KOKORO_PORT"
python kokoro_server.py --config "$CFG" --host "$BIND_HOST" --port "$KOKORO_PORT" \
  >"$LOG_DIR/kokoro.log" 2>&1 &
KOKORO_PID=$!
echo "[mac] kokoro pid=$KOKORO_PID"

PIDS=("$A2A_PID" "$WHISPER_PID" "$KOKORO_PID")

cleanup() {
  echo
  echo "[mac] shutting down pids: ${PIDS[*]}"
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  sleep 1
  for pid in "${PIDS[@]}"; do
    kill -9 "$pid" 2>/dev/null || true
  done
  echo "[mac] bye."
}
trap cleanup EXIT INT TERM

echo "[mac] all three services up. Tailing combined log (Ctrl-C to stop) ..."
echo "[mac]   a2a     -> $LOG_DIR/a2a.log"
echo "[mac]   whisper -> $LOG_DIR/whisper.log"
echo "[mac]   kokoro  -> $LOG_DIR/kokoro.log"
echo

tail -F "$LOG_DIR/a2a.log" "$LOG_DIR/whisper.log" "$LOG_DIR/kokoro.log" &
TAIL_PID=$!
trap 'kill $TAIL_PID 2>/dev/null || true; cleanup' INT TERM EXIT

wait
