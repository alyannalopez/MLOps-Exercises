#!/usr/bin/env bash
# Beshie clean launcher.
# Runs the voice app and filters the noisy ALSA/JACK C-library lines that
# spam stderr before Python logging starts. Real Python tracebacks are kept.
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python -m app.main 2> >(grep -vE "ALSA lib|jack server|JackShmReadWritePtr|cannot be started|Init not done" >&2 || true)
