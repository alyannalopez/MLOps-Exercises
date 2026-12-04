#!/usr/bin/env bash
# =============================================================================
# mac/venv_setup.sh
# Creates .venv_mac inside this folder and installs the MLX inference stack
# (mlx-whisper + mlx-audio) plus server deps.
#
# Run from project root:   make mac-setup
# Or directly:             cd mac && ./venv_setup.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_NAME=".venv_mac"
PY_BIN="${PYTHON:-python3}"

if ! command -v "$PY_BIN" >/dev/null 2>&1; then
  echo "[mac] ERROR: $PY_BIN not found. Install Python 3.11 or 3.12 first." >&2
  exit 1
fi

PY_VER="$("$PY_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "[mac] using $PY_BIN ($PY_VER)"

# Apple Silicon check (not strictly required for mlx-whisper, but you really want it)
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "[mac] WARNING: arch is $ARCH, not arm64. MLX will be very slow on Intel." >&2
fi

if [[ -d "$VENV_NAME" ]]; then
  echo "[mac] reusing existing $VENV_NAME (delete it to force a fresh install)"
else
  echo "[mac] creating $VENV_NAME ..."
  "$PY_BIN" -m venv "$VENV_NAME"
fi

# shellcheck disable=SC1091
source "$VENV_NAME/bin/activate"

echo "[mac] upgrading pip ..."
pip install --upgrade pip wheel setuptools >/dev/null

echo "[mac] installing requirements.txt ..."
pip install -r requirements.txt

echo "[mac] pre-fetching model weights (one-time, ~2 GB) ..."
python - <<'PY'
import sys
try:
    import mlx_whisper
    # forces download of the default repo if the user has not set one yet
    from mlx_whisper import transcribe
    print("[mac] mlx-whisper OK")
except Exception as e:
    print(f"[mac] mlx-whisper import failed: {e}", file=sys.stderr)
    sys.exit(1)

try:
    from mlx_audio.tts.utils import load_model
    print("[mac] mlx-audio OK")
except Exception as e:
    print(f"[mac] mlx-audio import failed: {e}", file=sys.stderr)
    sys.exit(1)
PY

echo "[mac] installing spacy stub (for misaki trf=False mode)..."
"$SCRIPT_DIR/install_spacy_stub.sh" || {
  echo "[mac] WARN: spacy stub install failed. Kokoro may crash on import." >&2
  echo "[mac]        Run manually: cd mac && ./install_spacy_stub.sh" >&2
}

echo "[mac] venv ready at $SCRIPT_DIR/$VENV_NAME"
echo "[mac] next: make mac-start"
