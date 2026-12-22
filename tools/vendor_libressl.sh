#!/bin/bash
# Download LibreSSL (portable) source for fuzz target building.
# Extracts to vendor/libressl/ — read-only here. tools/build_targets.sh
# builds libcrypto.a and libssl.a out of tree under $FUZZ_BUILD_ROOT/libressl/.
#
# Usage:
#   tools/vendor_libressl.sh                    # Download & verify
#   tools/vendor_libressl.sh --fast             # Skip the configure check
#   tools/vendor_libressl.sh --version=4.4.0    # Specific version (default: 4.4.1)
#
# Requirements: curl, tar, make, clang (or gcc)
#
# After vendoring, build the libressl fuzz target with:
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

LIBRESSL_VERSION="${LIBRESSL_VERSION:-4.4.1}"
LIBRESSL_DIR="$VENDOR_DIR/libressl"
CONFIG_CHECK=1

# Parse flags
for arg in "$@"; do
    [ "$arg" = "--fast" ] && CONFIG_CHECK=0
    case "$arg" in
        --version=*) LIBRESSL_VERSION="${arg#*=}" ;;
    esac
done

BASE_URL="https://ftp.openbsd.org/pub/OpenBSD/LibreSSL"
TARBALL_NAME="libressl-${LIBRESSL_VERSION}.tar.gz"
TARBALL="/tmp/$TARBALL_NAME"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'
ok() { echo -e "  ${GREEN}OK${NC}: $1"; }
warn() { echo -e "  ${YELLOW}WARN${NC}: $1"; }

# ── Step 1: Download, verify checksum, extract ───────────────────
if [ ! -d "$LIBRESSL_DIR" ]; then
    echo "[1/3] Downloading LibreSSL $LIBRESSL_VERSION..."
    if [ ! -f "$TARBALL" ]; then
        echo "  Fetching $BASE_URL/$TARBALL_NAME..."
        curl -fSL -o "$TARBALL" "$BASE_URL/$TARBALL_NAME" || {
            rm -f "$TARBALL"
            echo "ERROR: Download failed. Try a different version with --version=N"
            exit 1
        }
    fi
    # Upstream lists every release in one SHA256 file:
    #   SHA256 (libressl-4.4.1.tar.gz) = 290cdf1b...
    expected="$(curl -fsSL "$BASE_URL/SHA256" | awk -v f="($TARBALL_NAME)" '$2 == f {print $4}')" || expected=""
    if [ -n "$expected" ]; then
        actual="$(sha256sum "$TARBALL" | awk '{print $1}')"
        if [ "$expected" != "$actual" ]; then
            rm -f "$TARBALL"
            echo "ERROR: sha256 mismatch (expected $expected, got $actual)"
            exit 1
        fi
        ok "sha256 $actual"
    else
        warn "no upstream SHA256 entry fetched; tarball unverified"
    fi
    echo "  Extracting..."
    tar -xf "$TARBALL" -C "$VENDOR_DIR"
    mv "$VENDOR_DIR/libressl-${LIBRESSL_VERSION}" "$LIBRESSL_DIR"
    ok "Source extracted to $LIBRESSL_DIR"
else
    echo "[1/3] LibreSSL source already at $LIBRESSL_DIR"
fi

# A tree of another version is never reused silently (see vendor_openssl.sh).
have="$(tr -d '[:space:]' < "$LIBRESSL_DIR/VERSION" 2>/dev/null)" || have=""
if [ "$have" != "$LIBRESSL_VERSION" ]; then
    echo "ERROR: $LIBRESSL_DIR holds LibreSSL ${have:-unknown}, wanted $LIBRESSL_VERSION"
    echo "  mv $LIBRESSL_DIR $LIBRESSL_DIR-${have:-old}   # then re-run"
    exit 1
fi

# ── Step 2: configure check (out of tree, discarded) ─────────────
# The real build happens in build_targets.sh.
if [ "$CONFIG_CHECK" -eq 1 ]; then
    echo "[2/3] Configure-checking LibreSSL..."
    cc="clang"
    command -v clang &>/dev/null || {
        warn "clang not found, falling back to gcc (shallower edge coverage — see README)"
        cc="gcc"
    }
    tmpdir="$(mktemp -d)"
    if (cd "$tmpdir" && CC="$cc" "$LIBRESSL_DIR/configure" --disable-shared \
            --disable-asm --disable-tests >/dev/null 2>&1); then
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
for f in configure COPYING include/openssl/x509.h include/openssl/pkcs7.h \
         crypto/asn1/tasn_dec.c crypto/x509/x509_verify.c ssl/tls13_server.c; do
    if [ -f "$LIBRESSL_DIR/$f" ]; then
        ok "$f"
    else
        warn "MISSING: $LIBRESSL_DIR/$f"
        MISSING=1
    fi
done

if [ "$MISSING" -eq 1 ]; then
    echo "ERROR: Some source files missing"
    exit 1
fi

echo "=== LibreSSL vendored successfully ==="
echo "Source: $LIBRESSL_DIR/"
echo ""
echo "Build the fuzz target with:"
echo "  tools/build_targets.sh"
