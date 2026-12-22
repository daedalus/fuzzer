#!/bin/bash
# Fetch wolfSSL source for fuzz target building.
# Clones to vendor/wolfssl/ — read-only after this script. tools/build_targets.sh
# builds libwolfssl.a out of tree under $FUZZ_BUILD_ROOT/wolfssl/.
#
# Usage:
#   tools/vendor_wolfssl.sh                    # Clone & verify
#   tools/vendor_wolfssl.sh --fast             # Skip the configure check
#   tools/vendor_wolfssl.sh --version=5.9.4    # Specific version (default: 5.9.6)
#
# Requirements: git, autoconf, automake, libtool, make, clang (or gcc)
#
# After vendoring, build the wolfssl fuzz target with:
#   tools/build_targets.sh
#
# The library is built WITHOUT the AFL shim and linked into the target
# wrapper, the only TU that gets `-include afl_shim.c` (Hard Rule 9).

set -e

# VENDOR_ROOT: see vendor_ffmpeg.sh for the layout rationale.
#   default: ~/fuzzing/vendoring/   (canonical home)
#   override: FUZZ_VENDOR_ROOT=...
#   legacy:   --in-tree-vendor restores the in-tree `vendor/` location.
: "${FUZZ_VENDOR_ROOT:=$HOME/fuzzing/vendoring}"
VENDOR_DIR="${IN_TREE_VENDOR:+$(cd "$(dirname "$0")/.." && pwd)/vendor}"
VENDOR_DIR="${VENDOR_ROOT:-$VENDOR_DIR}"
VENDOR_DIR="${VENDOR_DIR:-$FUZZ_VENDOR_ROOT}"
mkdir -p "$VENDOR_DIR"
for arg in "$@"; do
    [ "$arg" = "--in-tree-vendor" ] && VENDOR_DIR="$(cd "$(dirname "$0")/.." && pwd)/vendor"
done

DEFAULT_VERSION="5.9.6"
# Tags can move and upstream publishes no checksum: pin the default's commit.
DEFAULT_COMMIT="e45c9bb894c69176b7c1b8c45aa04fbe258a3370"
WOLFSSL_VERSION="${WOLFSSL_VERSION:-$DEFAULT_VERSION}"
WOLFSSL_DIR="$VENDOR_DIR/wolfssl"
CONFIG_CHECK=1

# Parse flags
for arg in "$@"; do
    [ "$arg" = "--fast" ] && CONFIG_CHECK=0
    case "$arg" in
        --version=*) WOLFSSL_VERSION="${arg#*=}" ;;
    esac
done

REPO_URL="https://github.com/wolfSSL/wolfssl.git"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'
ok() { echo -e "  ${GREEN}OK${NC}: $1"; }
warn() { echo -e "  ${YELLOW}WARN${NC}: $1"; }

# ── Step 1: Clone the release tag, verify the commit ─────────────
if [ ! -d "$WOLFSSL_DIR" ]; then
    echo "[1/3] Cloning wolfSSL $WOLFSSL_VERSION..."
    git -c advice.detachedHead=false clone -q --depth 1 \
        --branch "v${WOLFSSL_VERSION}-stable" "$REPO_URL" "$WOLFSSL_DIR" || {
        echo "ERROR: Clone failed. Try a different version with --version=N"
        exit 1
    }
    ok "v${WOLFSSL_VERSION}-stable at $WOLFSSL_DIR"
else
    echo "[1/3] wolfSSL source already at $WOLFSSL_DIR"
fi

# A tree of another version is never reused silently (see vendor_openssl.sh).
have="$(sed -n 's/^#define LIBWOLFSSL_VERSION_STRING "\(.*\)"/\1/p' "$WOLFSSL_DIR/wolfssl/version.h" 2>/dev/null)" || have=""
if [ "$have" != "$WOLFSSL_VERSION" ]; then
    echo "ERROR: $WOLFSSL_DIR holds wolfSSL ${have:-unknown}, wanted $WOLFSSL_VERSION"
    echo "  mv $WOLFSSL_DIR $WOLFSSL_DIR-${have:-old}   # then re-run"
    exit 1
fi

commit="$(git -C "$WOLFSSL_DIR" rev-parse HEAD)"
if [ "$WOLFSSL_VERSION" != "$DEFAULT_VERSION" ]; then
    warn "commit $commit not pinned (only $DEFAULT_VERSION is)"
elif [ "$commit" != "$DEFAULT_COMMIT" ]; then
    echo "ERROR: v${WOLFSSL_VERSION}-stable is $commit, expected $DEFAULT_COMMIT"
    exit 1
else
    ok "commit $commit"
fi

# ── Step 2: Generate configure, check it (out of tree, discarded) ─
# The git tree ships no configure; the real build is in build_targets.sh.
if [ ! -x "$WOLFSSL_DIR/configure" ]; then
    command -v autoreconf &>/dev/null && command -v libtoolize &>/dev/null || {
        echo "ERROR: autoconf, automake and libtool are required (apt install autoconf automake libtool)"
        exit 1
    }
    (cd "$WOLFSSL_DIR" && ./autogen.sh >/dev/null 2>&1) || {
        echo "ERROR: autogen.sh failed"
        exit 1
    }
    ok "configure generated"
fi
if [ "$CONFIG_CHECK" -eq 1 ]; then
    echo "[2/3] Configure-checking wolfSSL..."
    cc="clang"
    command -v clang &>/dev/null || {
        warn "clang not found, falling back to gcc (shallower edge coverage — see README)"
        cc="gcc"
    }
    tmpdir="$(mktemp -d)"
    if (cd "$tmpdir" && CC="$cc" "$WOLFSSL_DIR/configure" --enable-all --disable-shared \
            --enable-static --disable-examples --disable-crypttests >/dev/null 2>&1); then
        ok "configure accepts $cc"
    else
        warn "configure failed with $cc"
    fi
    rm -rf "$tmpdir"
else
    echo "[2/3] Skipping configure check (--fast)"
fi

# ── Step 3: Verify ──────────────────────────────────────────────
echo "[3/3] Verifying..."
MISSING=0
for f in configure COPYING wolfssl/ssl.h wolfcrypt/src/asn.c wolfcrypt/src/pkcs7.c \
         src/internal.c src/tls13.c; do
    if [ -f "$WOLFSSL_DIR/$f" ]; then
        ok "$f"
    else
        warn "MISSING: $WOLFSSL_DIR/$f"
        MISSING=1
    fi
done

if [ "$MISSING" -eq 1 ]; then
    echo "ERROR: Some source files missing"
    exit 1
fi

echo "=== wolfSSL vendored successfully ==="
echo "Source: $WOLFSSL_DIR/"
echo ""
echo "Build the fuzz target with:"
echo "  tools/build_targets.sh"
