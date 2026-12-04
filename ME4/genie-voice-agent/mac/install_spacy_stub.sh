#!/usr/bin/env bash
# =============================================================================
# mac/install_spacy_stub.sh
# Creates a minimal 'spacy' stub module in the venv's site-packages so that
# misaki.en (which does 'import spacy' unconditionally at line 10) can be
# imported without installing real spaCy.
#
# Real spaCy pulls in thinc -> blis, and blis fails to compile from source
# on Python 3.13+ (Cython header incompatibility). Since mlx-audio's
# KokoroPipeline uses misaki's G2P(trf=False) mode (which never calls spaCy
# functions), a stub that provides empty objects is sufficient.
#
# Run after: make mac-setup
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv_mac"
if [[ ! -d "$VENV_DIR" ]]; then
  echo "[mac] ERROR: $VENV_DIR not found. Run 'make mac-setup' first." >&2
  exit 1
fi

SITE_DIR="$("$VENV_DIR/bin/python" -c 'import site; print(site.getsitepackages()[0])')"

# Check if real spacy is already installed
if "$VENV_DIR/bin/python" -c "import spacy; exit(0)" 2>/dev/null; then
  # Verify it's the real one, not our stub
  SPACY_FILE="$("$VENV_DIR/bin/python" -c 'import spacy; print(spacy.__file__)')"
  if [[ "$SPACY_FILE" != *"spacy.py"* ]]; then
    echo "[mac] real spaCy already installed at $SPACY_FILE, skipping stub."
    exit 0
  fi
fi

echo "[mac] creating spacy stub at $SITE_DIR/spacy.py ..."

cat > "$SITE_DIR/spacy.py" <<'STUB'
"""Stub spacy module for misaki trf=False mode.

Real spaCy is NOT installed because its dependency chain
(spacy -> thinc -> blis) fails to compile on Python 3.13+.

misaki.en does 'import spacy' at module level but only USES it when
trf=True (transformer-based homograph disambiguation). mlx-audio's
KokoroPipeline calls G2P(trf=False), so spaCy functions are never called.

This stub provides dummy objects that satisfy the import and any
incidental attribute access without crashing.
"""


class _Stub:
    """Generic stub: any attribute access or call returns another _Stub."""
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return _Stub()

    def __call__(self, *args, **kwargs):
        return _Stub()

    def __iter__(self):
        return iter([])

    def __bool__(self):
        return False


# Common spaCy top-level names that misaki might reference
blank = lambda *a, **k: _Stub()
load = lambda *a, **k: _Stub()
Language = _Stub
Vocab = _Stub
Doc = _Stub
Span = _Stub
Token = _Stub
Lexer = _Stub
ABOUT = "stub for misaki trf=False mode"
__version__ = "0.0.0-stub"
STUB

echo "[mac] verifying stub..."
"$VENV_DIR/bin/python" -c "import spacy; print('spacy stub OK:', spacy.__file__)"
"$VENV_DIR/bin/python" -c "from misaki import en; print('misaki.en OK')"

echo "[mac] spacy stub installed."
