#!/bin/bash
# Download Damn Vulnerable C Program (hardik05/Damn_Vulnerable_C_Program)
# for fuzz target building. Extracts to $FUZZ_VENDOR_ROOT/dvcp/.
#
# Usage:
#   tools/vendor_dvcp.sh              # Clone at the pinned commit
#   tools/vendor_dvcp.sh --fast       # Skip if already present
#
# Requirements: git
#
# After vendoring, build the fuzz target with:
#   tools/build_targets.sh
# dvcp.c is compiled without the shim (compile_dvcp_object), with fopen,
# printf and main renamed so targets/dvcp_read.c can feed it from memory.

set -e

# VENDOR_ROOT: see vendor_ffmpeg.sh for the layout rationale.
: "${FUZZ_VENDOR_ROOT:=$HOME/fuzzing/vendoring}"
VENDOR_DIR="${IN_TREE_VENDOR:+$(cd "$(dirname "$0")/.." && pwd)/vendor}"
VENDOR_DIR="${VENDOR_ROOT:-$VENDOR_DIR}"
VENDOR_DIR="${VENDOR_DIR:-$FUZZ_VENDOR_ROOT}"
mkdir -p "$VENDOR_DIR"
for arg in "$@"; do
    [ "$arg" = "--in-tree-vendor" ] && VENDOR_DIR="$(cd "$(dirname "$0")/.." && pwd)/vendor"
done

DVCP_DIR="$VENDOR_DIR/dvcp"
REPO_URL="https://github.com/hardik05/Damn_Vulnerable_C_Program.git"
# Upstream has no tags; pin so calibrations stay comparable.
DVCP_COMMIT="8dcbd202887f587783952a320a2301de701be529"

# Parse flags
SKIP_CLONE=0
for arg in "$@"; do
    [ "$arg" = "--fast" ] && SKIP_CLONE=1
done

# Colors
GREEN='\033[0;32m'
NC='\033[0m'
ok() { echo -e "  ${GREEN}OK${NC}: $1"; }

# ── Step 1: Clone repository ──────────────────────────────────────
if [ "$SKIP_CLONE" -eq 1 ] && [ -d "$DVCP_DIR" ]; then
    echo "[1/2] DVCP source already at $DVCP_DIR"
else
    echo "[1/2] Cloning DVCP..."
    rm -rf "$DVCP_DIR"
    git clone --quiet "$REPO_URL" "$DVCP_DIR"
    git -C "$DVCP_DIR" checkout --quiet "$DVCP_COMMIT"
    ok "Source cloned to $DVCP_DIR at ${DVCP_COMMIT:0:7}"
fi

# ── Step 2: Verify ────────────────────────────────────────────────
echo "[2/2] Verifying..."
if [ ! -f "$DVCP_DIR/dvcp.c" ] || ! grep -q "int ProcessImage(char\* filename)" "$DVCP_DIR/dvcp.c"; then
    echo "ERROR: invalid DVCP source tree at $DVCP_DIR (dvcp.c / ProcessImage missing)"
    exit 1
fi
ok "dvcp.c"

echo "=== DVCP vendored successfully ==="
echo "Source: $DVCP_DIR/"
echo ""
echo "Build the fuzz target with:"
echo "  tools/build_targets.sh"
