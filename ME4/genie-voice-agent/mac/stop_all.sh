#!/usr/bin/env bash
# =============================================================================
# mac/stop_all.sh
# Kills any onit a2a / whisper_server / kokoro_server processes started by
# start_all.sh, plus the start_all.sh supervisor itself.
# Safe to run multiple times.
# =============================================================================
set -uo pipefail

echo "[mac] stopping genie voice-agent Mac services ..."

# Match the actual python entrypoints, not just 'python', so we don't nuke
# unrelated interpreters.
patterns=(
  "onit serve a2a"
  "whisper_server.py"
  "kokoro_server.py"
  "start_all.sh"
)

for pat in "${patterns[@]}"; do
  # shellcheck disable=SC2009
  pids="$(ps -ax -o pid=,command= | grep -E "$pat" | grep -v grep | awk '{print $1}')"
  if [[ -n "$pids" ]]; then
    echo "[mac] killing '$pat' pids: $(echo "$pids" | tr '\n' ' ')"
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null || true
  fi
done

sleep 1

# SIGKILL any survivors.
for pat in "${patterns[@]}"; do
  # shellcheck disable=SC2009
  pids="$(ps -ax -o pid=,command= | grep -E "$pat" | grep -v grep | awk '{print $1}')"
  if [[ -n "$pids" ]]; then
    # shellcheck disable=SC2086
    kill -9 $pids 2>/dev/null || true
  fi
done

echo "[mac] done."
