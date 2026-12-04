#!/usr/bin/env bash
# =============================================================================
# genie/run.sh
# Activates .venv_genie and starts the full-duplex orchestrator.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv_genie"
CFG="${CFG:-$SCRIPT_DIR/../config/genie.yaml}"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[genie] ERROR: $VENV_DIR not found. Run 'make pi-setup' first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "[genie] config: $CFG"
exec python genie_main.py --config "$CFG" "$@"
