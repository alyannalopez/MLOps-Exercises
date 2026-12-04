#!/usr/bin/env bash
# =============================================================================
# genie/venv_setup.sh
# Creates .venv_genie on the Raspberry Pi and installs sounddevice, silero-vad,
# colorama, and friends. CPU-only.
#
# Run from project root:   make pi-setup
# Or directly:             cd genie && ./venv_setup.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_NAME=".venv_genie"
PY_BIN="${PYTHON:-python3}"

if ! command -v "$PY_BIN" >/dev/null 2>&1; then
  echo "[genie] ERROR: $PY_BIN not found." >&2
  echo "[genie]        On Raspberry Pi OS Bookworm:" >&2
  echo "[genie]          sudo apt install -y python3 python3-venv python3-dev" >&2
  echo "[genie]          sudo apt install -y ffmpeg portaudio19-dev" >&2
  exit 1
fi

# Make sure system packages needed by sounddevice + silero-vad are present.
echo "[genie] checking system deps ..."
need_pkgs=()
if ! dpkg -s portaudio19-dev >/dev/null 2>&1; then need_pkgs+=(portaudio19-dev); fi
if ! dpkg -s ffmpeg >/dev/null 2>&1; then need_pkgs+=(ffmpeg); fi
if [[ ${#need_pkgs[@]} -gt 0 ]]; then
  echo "[genie] installing apt packages: ${need_pkgs[*]}" >&2
  echo "[genie] (sudo prompt; cancel and install manually if you prefer)" >&2
  sudo apt update -y
  sudo apt install -y "${need_pkgs[@]}"
fi

if [[ -d "$VENV_NAME" ]]; then
  echo "[genie] reusing existing $VENV_NAME"
else
  echo "[genie] creating $VENV_NAME ..."
  "$PY_BIN" -m venv "$VENV_NAME"
fi

# shellcheck disable=SC1091
source "$VENV_NAME/bin/activate"

echo "[genie] upgrading pip ..."
pip install --upgrade pip wheel setuptools >/dev/null

echo "[genie] installing requirements.txt ..."
# On the Pi, prefer pre-built wheels. If torch fails to build, install it first
# from the CPU index before re-running requirements.
pip install -r requirements.txt || {
  echo "[genie] first pass failed; installing torch CPU wheel separately ..." >&2
  pip install --index-url https://download.pytorch.org/whl/cpu torch
  pip install -r requirements.txt
}

echo "[genie] pre-fetching silero-vad weights ..."
python - <<'PY'
try:
    from silero_vad import load_silero_vad
    m = load_silero_vad()
    print("[genie] silero-vad OK:", type(m).__name__)
except Exception as e:
    raise SystemExit(f"[genie] silero-vad import failed: {e}")
PY

echo "[genie] listing audio devices ..."
python - <<'PY'
try:
    import sounddevice as sd
    print(sd.query_devices())
except Exception as e:
    print(f"[genie] sounddevice query failed (continuing anyway): {e}")
PY

echo "[genie] venv ready at $SCRIPT_DIR/$VENV_NAME"
echo "[genie] next: make pi-run"
