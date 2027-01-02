#!/bin/bash
# Vendor the Krakken-2048 cryptanalysis challenge for the krakken_diff
# differential fuzz target.
#
# Extracts to vendor/krakken/. Krakken is a plain C11 source drop — no
# configure, no dependencies beyond -pthread (the round constants are built
# behind a pthread_once) — so vendoring is a pinned shallow clone and a
# compile check.
#
# What the target uses from the tree:
#   krakken.c        scalar reference permutation + sponge hash
#   krakken_multi.c  hand-written AVX2 permutation + sponge hash
#   krakken.h        shared prototypes and the Abyssal S-box
#
# Usage:
#   tools/vendor_krakken.sh                 # Clone, build-check, verify
#   tools/vendor_krakken.sh --fast          # Skip the object build-check
#
# Override the pin via the environment:
#   KRAKKEN_REPO   (default: https://github.com/effjy/krakken-cryptanalysis-challenge.git)
#   KRAKKEN_REF    (default: the commit the target was validated against)
#
# Requirements: git, clang (or gcc). An x86-64 host for the AVX2 side; the
# target gates the AVX2 comparison on a runtime CPU check, so a host without
# AVX2 still builds and runs the scalar families.
#
# After vendoring, build the target with:
#   tools/build_targets.sh
#
# krakken.c and krakken_multi.c are compiled WITHOUT the AFL shim and linked
# into the target wrapper, which is the only translation unit that gets
# `-include afl_shim.c` (Hard Rule 8). Passing -include to the library
# sources too would emit __afl_map_shm/__afl_area/__afl_guarded_call into
# every object and the final link fails with multiple-definition errors.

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

# Pin. The challenge repository rewrites its research ledgers often; the C
# sources move rarely, but a silent pin bump would change the oracle under
# the target, so it is explicit here.
KRAKKEN_REPO="${KRAKKEN_REPO:-https://github.com/effjy/krakken-cryptanalysis-challenge.git}"
KRAKKEN_REF="${KRAKKEN_REF:-5d2e42af336e03d63ffafb98ab60420690fd9931}"

KRAKKEN_DIR="$VENDOR_DIR/krakken"
BUILD_CHECK=1
for arg in "$@"; do
    [ "$arg" = "--fast" ] && BUILD_CHECK=0
done

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'
ok() { echo -e "  ${GREEN}OK${NC}: $1"; }
warn() { echo -e "  ${YELLOW}WARN${NC}: $1"; }

# Fetch exactly one commit into a fresh checkout (no full history, works for
# a bare commit SHA the way --branch cannot). Same helper shape as
# vendor_brainflayer.sh.
fetch_commit() {
    local repo="$1" ref="$2" dest="$3"
    rm -rf "$dest"
    mkdir -p "$dest"
    ( cd "$dest"
      git init -q
      git remote add origin "$repo"
      if git fetch -q --depth 1 origin "$ref" 2>/dev/null; then
          git checkout -q FETCH_HEAD
      else
          # Host refuses fetch-by-sha; fall back to a shallow history scan.
          git fetch -q --depth 200 origin
          git checkout -q "$ref"
      fi
      rm -rf .git )
}

# ── Step 1: Clone ────────────────────────────────────────────────
if [ ! -f "$KRAKKEN_DIR/krakken.c" ]; then
    echo "[1/3] Cloning krakken ($KRAKKEN_REF)..."
    fetch_commit "$KRAKKEN_REPO" "$KRAKKEN_REF" "$KRAKKEN_DIR"
    ok "krakken at $KRAKKEN_DIR"
else
    echo "[1/3] krakken already at $KRAKKEN_DIR"
fi

# ── Step 2: Build-check the library objects ──────────────────────
# The only thing worth checking is that the two translation units the target
# links compile in this toolchain. krakken_multi.c needs -mavx2 at compile
# time even though the call is gated on a runtime CPU check.
if [ "$BUILD_CHECK" -eq 1 ]; then
    echo "[2/3] Build-checking krakken objects..."
    cc="clang"
    command -v clang &>/dev/null || {
        warn "clang not found, falling back to gcc (shallower edge coverage — see README)"
        cc="gcc"
    }
    tmpdir="$(mktemp -d)"
    rc=0
    $cc -O2 -g -fPIC -fno-omit-frame-pointer -I"$KRAKKEN_DIR" \
        -c "$KRAKKEN_DIR/krakken.c" -o "$tmpdir/krakken.o" 2>/dev/null || rc=$?
    $cc -O2 -g -fPIC -fno-omit-frame-pointer -mavx2 -Wno-unused-function \
        -I"$KRAKKEN_DIR" \
        -c "$KRAKKEN_DIR/krakken_multi.c" -o "$tmpdir/krakken_multi.o" 2>/dev/null || rc=$?
    rm -rf "$tmpdir"
    if [ $rc -eq 0 ]; then
        ok "krakken objects compile ($cc)"
    else
        warn "krakken objects failed to compile with $cc"
    fi
else
    echo "[2/3] Skipping build-check (--fast)"
fi

# ── Step 3: Verify ──────────────────────────────────────────────
echo "[3/3] Verifying..."
MISSING=0
for f in krakken.c krakken.h krakken_multi.c tests/kat.c docs/TEST_VECTORS.md; do
    if [ -f "$KRAKKEN_DIR/$f" ]; then
        ok "$f"
    else
        warn "MISSING: $KRAKKEN_DIR/$f"
        MISSING=1
    fi
done

if [ "$MISSING" -eq 1 ]; then
    echo "ERROR: Some source files missing"
    exit 1
fi

echo "=== krakken vendored successfully ==="
echo "Source: $KRAKKEN_DIR/"
echo ""
echo "Build the fuzz target with:"
echo "  tools/build_targets.sh"
