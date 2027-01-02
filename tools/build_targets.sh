#!/bin/bash
# Build all fuzz targets with AFL edge coverage.
# Compiles both ASAN and no-ASAN variants.
#
# Usage:
#   tools/build_targets.sh                            # Build all targets (default: ASAN + cmplog)
#   tools/build_targets.sh --fast                     # Build no-ASAN only
#   tools/build_targets.sh --cmplog                   # Include cmplog in .so targets (default: on; explicit for clarity)
#   tools/build_targets.sh --asan --cmplog            # Same as default
#   tools/build_targets.sh --clang-scov               # Clang + compiler-inserted edge coverage (sancov)
#   tools/build_targets.sh --gcc-scov                 # gcc >= 12 + trace-pc edge coverage (no trace-pc-guard in gcc)
#   tools/build_targets.sh --sancov=inline-8bit-counters,pc-table  # Other sancov modes (implies --clang-scov)
#   tools/build_targets.sh --indir-cov                # Add indirect-call (site, callee) coverage (implies --clang-scov)
#   tools/build_targets.sh --tracecmp                 # Clang + compiler-IR comparison tracing
#   tools/build_targets.sh --vendor-tracecmp          # Vendored libpng+zlib + trace-cmp targets
#   tools/build_targets.sh --vendor-tracecmp --asan   # Same with ASAN
#   tools/build_targets.sh --distance                 # AFLGo distance .so targets (_dist / _dist_asan)
#   tools/build_targets.sh --ngram                    # png_read k=2/k=3 n-gram flavors (_ng2 / _ng3)
#   tools/build_targets.sh --frontier                 # clang branch-coverage exes (_cov) for tools/frontier.py
#   tools/build_targets.sh --sand                     # ASAN exes without coverage (_sand) for fuzzer-tool fuzz --sand-target
#   tools/build_targets.sh --switch-cases             # add -fno-jump-tables: switch cases keep edges + trace_switch (SWITCH_CASES=1 too)
#   tools/build_targets.sh --sqlite-tracecmp          # trace-cmp inside sqlite3.c: cmplog sees its integer compares, +56% CPU (SQLITE_TRACECMP=1 too)
#   tools/build_targets.sh --no-sibling-calls         # add -fno-optimize-sibling-calls: a wrapper's `return f()` stays a call, so
#                                                     # call-site context (CTX) still tells its callers apart (NO_SIBLING_CALLS=1 too)
#
# Some targets need vendored sources fetched first (all are optional — the
# build warns and skips when the tree is absent):
#   tools/vendor_lz4.sh       -> $FUZZ_VENDOR_ROOT/lz4        (lz4_read / lz4_read.so)
#   tools/vendor_libbase64.sh -> $FUZZ_VENDOR_ROOT/libbase64  (libbase64_read / libbase64_read.so)
#   tools/vendor_dvcp.sh      -> $FUZZ_VENDOR_ROOT/dvcp       (dvcp_read / dvcp_read.so)
#   tools/vendor_grep.sh      -> $FUZZ_VENDOR_ROOT/grep
#   tools/vendor_ffmpeg.sh    -> $FUZZ_VENDOR_ROOT/ffmpeg
#   tools/vendor_ffmpeg.sh --top=3 -> $FUZZ_VENDOR_ROOT/ffmpeg-<ver>  (ffmpeg_read_<ver>_{asan,noasan,ubsan,ng2,ng3}{,.so})
#   tools/vendor_gstreamer.sh -> $FUZZ_VENDOR_ROOT/gstreamer-<ver>     (gstreamer_read_<ver>_{noasan,asan}.so)
#
# ffmpeg_read is built ONLY in this versioned form — ffmpeg_read_<version>_<OPTS>
# and ffmpeg_read_<version>_<OPTS>.so, OPTS in {noasan, asan, ubsan, ng2, ng3}.
# There is no unversioned ffmpeg_read/ffmpeg_read.so target; the old
# tools/build_ffmpeg_ready.sh (single-version nosan/asan build + seed corpus)
# has been folded in here — its seed-corpus step now runs at the end of Main
# against whichever versioned ffmpeg_read_*.so targets got built.
#   tools/vendor_secp256k1.sh -> $FUZZ_VENDOR_ROOT/secp256k1  (secp256k1_read.so)
#   tools/vendor_sqlite.sh    -> $FUZZ_VENDOR_ROOT/sqlite     (sqlite_read.so)
#   tools/vendor_openssl.sh   -> $FUZZ_VENDOR_ROOT/openssl    (openssl_read.so, openssl_b64_diff.so)
#   tools/vendor_openssl.sh --version=master -> $FUZZ_VENDOR_ROOT/openssl-master (openssl_b64_diff_master.so)
#   tools/vendor_libressl.sh  -> $FUZZ_VENDOR_ROOT/libressl   (libressl_read.so)
#   tools/vendor_wolfssl.sh   -> $FUZZ_VENDOR_ROOT/wolfssl    (wolfssl_read.so)
#   tools/vendor_brainflayer.sh -> $FUZZ_VENDOR_ROOT/brainflayer (ec_pubkey_diff.so, hash_simd_diff.so, brainflayer_read.so)
#   tools/vendor_krakken.sh   -> $FUZZ_VENDOR_ROOT/krakken    (krakken_diff.so)
#
# Layout (2026-09-03, see session notes):
#   $FUZZ_VENDOR_ROOT/<lib>/     sources (read-only here, fetched by vendor scripts)
#   $FUZZ_BUILD_ROOT/<lib>/      build trees (configured + compiled output)
#   $FUZZ_BUILD_ROOT/<lib>/<b>.so   shared-object target artifacts
#   $FUZZ_BUILD_ROOT/<lib>/<b>     executable target artifacts
# Default values: ~/fuzzing/vendoring and ~/fuzzing/builds. The legacy
# in-tree `vendor/` and `targets/` paths are still honored via
# `--in-tree-vendor` (or `IN_TREE_VENDOR=1`) and `--in-tree-targets`
# (or `IN_TREE_TARGETS=1`) for back-compat with existing checkouts that
# have patches applied in-place.

set -e

# `set -e` plus a long list of optional, best-effort build steps is a silent
# failure waiting to happen: any command returning non-zero kills the script
# mid-run, the last thing printed is whatever succeeded before it, and piping
# the run through `tee`/`tail` discards the exit code entirely.  That is
# exactly how `compile_fuzzgoat_object`'s `return 1` on an absent optional
# vendor tree came to abort every build on a machine without vendor/fuzzgoat
# -- after grep_read and before ALL of the .so targets, perf_shim and the
# entire verify pass, with a green OK as the final line.  Report aborts loudly
# and locate them.  `set -E` propagates the trap into functions and subshells.
set -E
trap 'rc=$?; printf "\n\033[0;31mFAIL\033[0m: build aborted (exit %d) at %s:%d\n       command: %s\n" \
      "$rc" "${BASH_SOURCE[0]}" "$LINENO" "$BASH_COMMAND" >&2' ERR

if [ -z "${TMPDIR:-}" ]; then
    mkdir -p "$HOME/tmp"
    export TMPDIR="$HOME/tmp"
fi

# ls/sort order follows LC_COLLATE, and `ls *.o` sets link order: pin it so
# two machines link the same objects in the same order.
export LC_ALL=C

GSTREAMER_VERSION="${GSTREAMER_VERSION:-1.28.9}"

# ── Path roots ────────────────────────────────────────────────────────
# FUZZ_VENDOR_ROOT: where vendored **sources** live. Defaults to
#   ~/fuzzing/vendoring/; override with FUZZ_VENDOR_ROOT=...
#   Legacy: pass --in-tree-vendor to fall back to the in-tree `vendor/`.
# FUZZ_BUILD_ROOT: where the **build** artifacts (configured trees and
#   target binaries) are written. Defaults to ~/fuzzing/builds/;
#   override with FUZZ_BUILD_ROOT=... Legacy: --in-tree-targets puts the
#   whole build root in the in-tree `targets/` path -- binaries, the staged
#   and promoted FFmpeg trees, .build_cache and build.log together.
# Behavior on first run with a fresh $FUZZ_VENDOR_ROOT:
#   - source layout is read-only (`<root>/<lib>/` populated by vendor scripts)
#   - build layout is created on demand (`<root>/<lib>/<build-dir>/` per invocation)
for arg in "$@"; do
    case "$arg" in
        --in-tree-vendor)  IN_TREE_VENDOR=1  ;;
        --in-tree-targets) IN_TREE_TARGETS=1 ;;
        --in-tree-targets-src) IN_TREE_TARGETS_SRC=1 ;;
        --no-ccache)       USE_CCACHE=0      ;;
        --gstreamer-version=*) GSTREAMER_VERSION="${arg#*=}" ;;
    esac
done
: "${FUZZ_VENDOR_ROOT:=$HOME/fuzzing/vendoring}"
: "${FUZZ_BUILD_ROOT:=$HOME/fuzzing/builds}"
if [ "${IN_TREE_VENDOR:-0}" = "1" ]; then
    VENDOR="$(cd "$(dirname "$0")/.." && pwd)/vendor"
else
    VENDOR="$FUZZ_VENDOR_ROOT"
fi
if [ "${IN_TREE_TARGETS:-0}" = "1" ]; then
    TARGETS="$(cd "$(dirname "$0")/.." && pwd)/targets"
    # --in-tree-targets moved the target binaries in-tree but not the vendored
    # FFmpeg trees: BUILD_DIR, the ffmpeg_root selection and the tracecmp
    # selection all read $FUZZ_BUILD_ROOT directly, so the stage, the promoted
    # archives and .sancov_stamp stayed under $HOME/fuzzing/builds while the
    # binaries linked from them sat in ./targets. That half-and-half tree is
    # not what the flag says it does, and there was no way to get a wholly
    # in-tree build. Point the build root at the same place; BUILD_LOG and
    # BUILD_CACHE already follow $TARGETS, so everything lands together.
    # The flag is explicit, so it wins over an inherited FUZZ_BUILD_ROOT.
    FUZZ_BUILD_ROOT="$TARGETS"
else
    TARGETS="$FUZZ_BUILD_ROOT"
fi
# Separate the source (.c files) location from the output (.so/.exe) location.
# The target sources are tracked in git and live in ./targets/ -- they are
# never generated and never written to the build root -- so this defaults to
# the in-tree path rather than being set only under --in-tree-targets-src.
# It was conditional, and the 70-odd "${TARGETS_SRC:-$TARGETS}/x.c" references
# then resolved against $FUZZ_BUILD_ROOT, where no .c file has ever existed:
# a bare `tools/build_targets.sh` died on its first target with
# "Source not found: $FUZZ_BUILD_ROOT/asan_target.c", since `set -e` turns
# build_target's `return 1` into an abort. That is the invocation AGENTS.md
# documents. --in-tree-targets-src is kept as an accepted no-op so existing
# scripts and muscle memory keep working.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGETS_SRC="$REPO_ROOT/targets"
# FFmpeg configure flags shared with vendor_ffmpeg.sh (asm off, explicit deps).
. "$REPO_ROOT/tools/lib/ffmpeg_config.sh"
FFMPEG_FEATURE_FLAGS=$(ffmpeg_feature_flags)
if [ "${IN_TREE_TARGETS_SRC:-0}" = "1" ] && [ "${IN_TREE_TARGETS:-0}" = "0" ]; then
    mkdir -p "$TARGETS"
fi
mkdir -p "$VENDOR" "$TARGETS"

GSTREAMER_SRC="$VENDOR/gstreamer-$GSTREAMER_VERSION"
WITH_GSTREAMER=0
[ -f "$GSTREAMER_SRC/meson.build" ] && WITH_GSTREAMER=1

# ── Build log ─────────────────────────────────────────────────────────
# Every compile, link, configure and make in this script sent its
# diagnostics to /dev/null, so a failure surfaced as a bare
# "WARN: failed: <target>" with the cause discarded. That is how the
# `-llzma` hardcode (a link requirement for a feature config.mak did not
# even enable), the `_pick_cc` stdout capture (DEFAULT_CC set to prose),
# and the missing `--disable-x86asm` in build_vendored_ffmpeg_sancov
# (nasm absent -> "configure failed", no reason) each cost a debugging
# session apiece. Keep the console output as terse as it was and send the
# discarded stream to a file instead.
#
# The log is truncated per run, not appended across runs: the question it
# answers is "why did *this* build warn", and an ever-growing file makes
# the answer harder to find, not easier. Pass --log-file= to relocate it
# (BUILD_LOG=... does the same); the default sits beside the artifacts.
BUILD_LOG="${BUILD_LOG:-$TARGETS/build.log}"
for arg in "$@"; do
    case "$arg" in
        --log-file=*) BUILD_LOG="${arg#--log-file=}" ;;
    esac
done
BUILD_FAILURES=0

log_init() {
    mkdir -p "$(dirname "$BUILD_LOG")"
    {
        echo "=== build_targets.sh — $(date -Is) ==="
        echo "argv         : $*"
        echo "vendor root  : $VENDOR"
        echo "build root   : $TARGETS"
        echo "target src   : ${TARGETS_SRC:-$TARGETS}"
        echo "compiler     : $(${DEFAULT_CC:-cc} --version 2>&1 | head -1)"
        echo "cwd          : $(pwd)"
    } > "$BUILD_LOG" 2>/dev/null || true
}

# A banner per build phase, so a diagnostic in the log can be traced back
# to the phase that produced it without echoing every command line. Like
# log_cmd it moves the excerpt mark: a phase that redirects a whole
# configure/make into the log has no per-command mark of its own, and
# without this its failure excerpt would quote the last *target* that ran.
log_section() {
    printf '\n\n===== %s =====\n' "$*" >> "$BUILD_LOG" 2>/dev/null || true
    BUILD_LOG_MARK=$(( $(wc -c < "$BUILD_LOG" 2>/dev/null || echo 0) + 1 ))
}

# The command that is about to run, recorded immediately before it runs.
# Without this the log holds diagnostics with no way to tell which of the
# five variants of the same target emitted them.
#
# The byte offset is what makes warn_failed's excerpt belong to *this*
# command: grepping the whole log would report the first error of the run
# for every subsequent failure, which is worse than no excerpt at all.
BUILD_LOG_MARK=1
log_cmd() {
    printf '\n+ %s\n' "$*" >> "$BUILD_LOG" 2>/dev/null || true
    BUILD_LOG_MARK=$(( $(wc -c < "$BUILD_LOG" 2>/dev/null || echo 0) + 1 ))
}

# A build failure, reported on the console with a pointer and the first
# real error line from that command's own output. "See the log" alone is
# one step too many when the log already knows which line matters.
warn_failed() {
    BUILD_FAILURES=$((BUILD_FAILURES + 1))
    warn "failed: $1 (see $BUILD_LOG)"
    local out first
    out=$(tail -c "+$BUILD_LOG_MARK" "$BUILD_LOG" 2>/dev/null || true)
    first=$(printf '%s\n' "$out" | grep -m1 -E 'error:|fatal error|undefined reference|cannot find' || true)
    # A configure script that fails does not necessarily say "error"
    # ("nasm not found or too old" is the whole diagnosis), so fall back
    # to its last line rather than printing nothing.
    # First line, not last: FFmpeg's configure signs off with a generic
    # "if you think configure made a mistake" blurb, so the tail is boilerplate
    # while the head is the diagnosis. Failures with a real error line never
    # reach this branch.
    [ -n "$first" ] || first=$(printf '%s\n' "$out" | grep -v '^[[:space:]]*$' | head -n1)
    [ -n "$first" ] && echo "         ${first:0:200}" >&2
    return 0
}

FGREP="${FGREP_DIR:-$VENDOR/fgrep}"
TAILSLAYER="${TAILSLAYER_DIR:-$VENDOR/tailslayer}"
SHIM="src/fuzzer_tool/adapters/afl_shim.c"
# Comparison logging lives in $SHIM behind -D__AFL_CMPLOG=1 (it used to be a
# separate cmplog_shim.c compiled to its own object and linked in). $CMPLOG_CFLAGS
# is what turns it on; $CMPLOG_LIBS is the -ldl its dlsym(RTLD_NEXT) layer needs.
CMPLOG_CFLAGS="-D__AFL_CMPLOG=1"
CMPLOG_LIBS="-ldl"
PERF_SHIM="src/fuzzer_tool/adapters/perf_shim.c"
LZ4="${LZ4_DIR:-$VENDOR/lz4}"
LIBBASE64="${LIBBASE64_DIR:-$VENDOR/libbase64}"
GREP_SRC="${GREP_DIR:-$VENDOR/grep}"
GREP_INC="-I$GREP_SRC -I$GREP_SRC/lib -I$GREP_SRC/src"
grep_objs() { echo "/tmp/grep_dfa$1.o /tmp/grep_localeinfo$1.o /tmp/grep_kwset$1.o"; }
# grep -P's engine is optional: config.h defines HAVE_LIBPCRE only when
# configure found pcre2, and the header can be present without the library
# being linkable. Probe by linking rather than trusting either, for the same
# reason ffmpeg_extralibs() test-links each -l it derives: a library named in
# a config file is a record of what configure saw, not of what links here.
GREP_PCRE_FLAGS=""
GREP_PCRE_LIBS=""
if [ -f "$GREP_SRC/config.h" ] && grep -q "define HAVE_LIBPCRE 1" "$GREP_SRC/config.h" 2>/dev/null; then
    if echo 'int main(void){return 0;}' | \
       ${DEFAULT_CC:-cc} -x c - -lpcre2-8 -o /dev/null >/dev/null 2>&1; then
        GREP_PCRE_FLAGS="-DGREP_HAVE_PCRE2"
        GREP_PCRE_LIBS="-lpcre2-8"
    fi
fi
SECP256K1="${SECP256K1_DIR:-$VENDOR/secp256k1}"
# brainflayer + its pinned libsecp256k1 (vendor/brainflayer/secp256k1), for
# the ec_pubkey_diff, hash_simd_diff and brainflayer_read differential targets.
BRAINFLAYER="${BRAINFLAYER_DIR:-$VENDOR/brainflayer}"
BRAINFLAYER_SECP256K1="$BRAINFLAYER/secp256k1"
# Krakken-2048 challenge sources, for the krakken_diff differential target.
KRAKKEN="${KRAKKEN_DIR:-$VENDOR/krakken}"
SQLITE="${SQLITE_DIR:-$VENDOR/sqlite}"
OPENSSL="${OPENSSL_DIR:-$VENDOR/openssl}"
# OpenSSL master (tools/vendor_openssl.sh --version=master): AVX2 decoder.
OPENSSL_MASTER="${OPENSSL_MASTER_DIR:-$VENDOR/openssl-master}"
LIBRESSL="${LIBRESSL_DIR:-$VENDOR/libressl}"
WOLFSSL="${WOLFSSL_DIR:-$VENDOR/wolfssl}"
# Shared by compile_sqlite_objects and the sqlite_read.so link: the wrapper
# includes sqlite3.h, and a header parsed under different SQLITE_* defines
# than the library it links against is the classic silent-ABI-mismatch bug
# (sqlite3_int64 widths, omitted APIs), so both sides use this one list.
SQLITE_DEFINES="-DSQLITE_THREADSAFE=0 -DSQLITE_OMIT_LOAD_EXTENSION=1 \
-DSQLITE_ENABLE_DESERIALIZE -DSQLITE_ENABLE_FTS4 -DSQLITE_ENABLE_FTS5 \
-DSQLITE_ENABLE_RTREE -DSQLITE_ENABLE_GEOPOLY -DSQLITE_ENABLE_DBSTAT_VTAB \
-DSQLITE_ENABLE_STMTVTAB"
TARGETS_MD5=".target.md5"
OPTS="${@:---all}"
HAS_FGREP=0
[ -d "$FGREP/src" ] && HAS_FGREP=1
HAS_FUZZGOAT=0
[ -f "$VENDOR/fuzzgoat/fuzzgoat.c" ] && HAS_FUZZGOAT=1
HAS_DVCP=0
[ -f "$VENDOR/dvcp/dvcp.c" ] && HAS_DVCP=1
WITH_CMPLOG=1  # default: cmplog linked into .so targets
WITH_TRACECMP=1  # default: compiler-IR comparison tracing (needs clang)

# ── Keeping comparison constants visible at -O2 ──────────────────────
#
# At -O2 clang folds memcmp/strcmp against compile-time constants into
# inline integer compares, so nothing reaches the LD_PRELOAD shim.
# Measured on targets/cmplog_exercise.c, seed "AAAAAAAAAAAAAAAA", counting
# how many of its 10 magic constants ("CMPl", "OG!", "fuzz", ...) reach the
# cmplog pair pool:
#
#   -O2                                          0/10   (5 operands)
#   -O2 -fsanitize-coverage=trace-cmp, preloaded 0/10   (5 operands)
#   -O2 -fsanitize-coverage=trace-cmp, linked    0/10  (12 operands)
#   -O0                                          9/10  (21 operands)
#   -O2 $NOBUILTIN_CMP                          10/10  (24 operands)
#   -O2 $NOBUILTIN_CMP + trace-cmp, linked      10/10  (36 operands)
#
# trace-cmp alone does NOT recover them, whatever the optimization level:
# SanitizerCoverage instruments IR `icmp`, and clang's ExpandMemCmp is a
# CodeGen pass that runs *after* it. So the compare trace-cmp sees is
# `memcmp_result == 0` -- it logs the literal pair (0, 1), and only later
# does the memcmp become `cmpl $0x6C504D43,(%rbx)`. On the -O2 trace-cmp
# build 11 of 20 logged pairs were that degenerate (0, 1).
#
# -fno-builtin-<fn> is what actually works: it keeps the call at the PLT so
# the shim intercepts it, while leaving every other -O2 optimization on.
# The two are complementary, not alternatives -- trace-cmp still catches
# genuine inline integer compares and switch dispatch, which the libc layer
# cannot see at all. Together they beat -O0 on operand count by 71%.
NOBUILTIN_CMP="-fno-builtin-memcmp -fno-builtin-bcmp -fno-builtin-strcmp"
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-strncmp -fno-builtin-strcasecmp"
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-strncasecmp -fno-builtin-memchr"
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-strstr -fno-builtin-memmem"
# strcasestr is intercepted by the cmplog layer but was missing here, so any
# target clang chose to fold it in was invisible to the libc layer. This list
# and the interceptor list in afl_shim.c must be kept in step.
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-strcasestr"
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-wmemcmp -fno-builtin-wcscmp"
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-wcsncmp -fno-builtin-wcscasecmp"
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-strpbrk -fno-builtin-strspn"
NOBUILTIN_CMP="$NOBUILTIN_CMP -fno-builtin-strcspn -fno-builtin-memrchr"

# ── Frame pointers: required by caller-context edge hashing ──────────────
#
# afl_shim.c's __afl_get_caller_ctx() (default-on via __AFL_CTX_SENSITIVE=1)
# computes edge_id = hash(__builtin_return_address(1)) ^ prev_loc ^ cur_loc.
# return_address(1) walks one frame past trace_pc_guard's own frame to reach
# the call site of whoever called the function the edge lives in -- and that
# function is in the LIBRARY, not in the shim's translation unit. So the
# frame-pointer requirement lands on every vendored archive we link, not
# just on the TU that does `-include afl_shim.c`.
#
# Every vendored library here was built at -O2 without this flag while
# build_simple_so_targets linked them into _nosan targets with CTX enabled.
# The comment there asserted the archives were "rebuilt under the same
# contract"; only the --vendor-tracecmp path actually was.
#
# The failure mode is not reliably a crash. Measured on the two-TU minimal
# case (library TU at -O2, shim TU with frame pointers):
#
#   library -fno-omit-frame-pointer -> return_address(1) = 0x55555555506d
#                                      (correct: inside the real caller)
#   library -fomit-frame-pointer    -> return_address(1) = 0x7ffff7c2a1ca
#                                      (wrong: a libc address, one frame skipped)
#
# Neither run crashed. A silently wrong context is worse than the SEGV in
# docs/learnings/2026-08-11-rebuild-shim-ctx-segv.md, because it yields
# stable-but-meaningless edge IDs: distinct call chains collapse together
# and unrelated ones separate, so coverage counts rise while meaning falls.
# The SEGV only appears when the bogus rbp happens to be unmapped.
#
# Applied unconditionally rather than gated on CTX: the cost is one register
# at -O2, the archives are shared between CTX and non-CTX targets, and a
# stale archive built without it is invisible at link time. It also keeps
# stack traces walkable for the crash reports (see build_c_targets).
FRAME_POINTER="-fno-omit-frame-pointer"

# ── Switch cases visible to coverage ─────────────────────────────────
#
# clang -O2's SimplifyCFG folds a value-returning switch into a range check
# plus table load *before* SanitizerCoverage runs: the cases get no edges and
# no trace_switch, and cmplog logs cmp(n, x-lo), an operand the input never
# holds. -fno-jump-tables disables the fold. Measured on fuzzgoat.c (clang 18,
# trace-pc-guard,trace-cmp): 277 -> 333 guards, 23 -> 27 trace_switch sites.
# Not fixed: a one-target contiguous range still becomes `x-lo < n`.
# Rides on every clang coverage flag: cov_flag_for_cc, sancov_trace_flags,
# build_vendored_ffmpeg_sancov. Opt-in (--switch-cases): fuzzgoat A/B null,
# FFmpeg LEAN- (~2-3% fewer edges; ledger #63-#64). Empty when off, so every
# flag string stays byte-identical and nothing rebuilds.
SWITCH_CASES_FLAG="-fno-jump-tables"
NO_JUMP_TABLES=""
GSTREAMER_COV_FLAGS="-fsanitize-coverage=trace-pc-guard -fsanitize-coverage=trace-cmp"

# Path-stable debug info. -g records absolute repo/vendor/build-root paths
# in DWARF and __FILE__, so one source built under two roots differs. Remap
# them to fixed placeholders; gdb: `set substitute-path /fuzz/vendor <root>`.
# Clang applies the last matching map, so the more specific roots follow
# REPO_ROOT (--in-tree-vendor nests vendor/ inside it).
# Not covered: ASAN's per-module name keeps the path as passed (clang 18).
DEBUG_CFLAGS="-g -ffile-prefix-map=$REPO_ROOT=/fuzz/src -ffile-prefix-map=$VENDOR=/fuzz/vendor -ffile-prefix-map=$TARGETS=/fuzz/build"

# ASAN flags for every target and library pass (recover mode: see the file).
. "$REPO_ROOT/tools/lib/asan_flags.sh"

WITH_VENDOR_TRACECMP=0
WITH_CLANG_SCOV=0
WITH_INDIR_COV=0
WITH_GCC_SCOV=0   # --gcc-scov: gcc -fsanitize-coverage=trace-pc on the targets
WITH_DISTANCE=0
WITH_NGRAM=0
WITH_FRONTIER=0
WITH_SAND=0
PROFILE_COV_FLAGS="-fprofile-instr-generate -fcoverage-mapping"  # --frontier
WITH_MSAN=0
WITH_TSAN=0
WITH_FFMPEG_SANCOV=1  # auto-rebuild vendored FFmpeg with coverage if needed
USE_CLANG=0
SANCOV_MODES="trace-pc-guard"  # --sancov=MODES; comma list for -fsanitize-coverage=

# Parse flags (can appear anywhere)
for arg in "$@"; do
    [ "$arg" = "--cmplog" ] && WITH_CMPLOG=1
    [ "$arg" = "--nocmplog" ] && WITH_CMPLOG=0
    # --tracecmp implies --cmplog (the unified shim covers both layers)
    [ "$arg" = "--tracecmp" ] && WITH_CMPLOG=1 && WITH_TRACECMP=1
    [ "$arg" = "--no-tracecmp" ] && WITH_TRACECMP=0
    [ "$arg" = "--vendor-tracecmp" ] && WITH_VENDOR_TRACECMP=1
    [ "$arg" = "--clang-scov" ] && WITH_CLANG_SCOV=1
    [ "$arg" = "--gcc-scov" ] && WITH_GCC_SCOV=1
    [ "$arg" = "--indir-cov" ] && WITH_INDIR_COV=1 && WITH_CLANG_SCOV=1
    [ "$arg" = "--ffmpeg-sancov" ] && WITH_FFMPEG_SANCOV=1
    [ "$arg" = "--distance" ] && WITH_DISTANCE=1
    [ "$arg" = "--ngram" ] && WITH_NGRAM=1
    [ "$arg" = "--frontier" ] && WITH_FRONTIER=1
    [ "$arg" = "--sand" ] && WITH_SAND=1
    [ "$arg" = "--msan" ] && WITH_MSAN=1
    [ "$arg" = "--tsan" ] && WITH_TSAN=1
    [ "$arg" = "--no-sibling-calls" ] && NO_SIBLING_CALLS=1
    [ "$arg" = "--switch-cases" ] && SWITCH_CASES=1
    [ "$arg" = "--sqlite-tracecmp" ] && SQLITE_TRACECMP=1
    case "$arg" in
        --sancov=*) SANCOV_MODES="${arg#--sancov=}" && WITH_CLANG_SCOV=1 ;;
        --ffmpeg-opts=*) FFMPEG_OPTS="${arg#--ffmpeg-opts=}" ;;
    esac
done

# --no-sibling-calls: a tail call (`return f(x);` at -O2) becomes a jmp, so f's
# return address is its caller's caller's and two wrappers around f get the
# same call-site context (measured on gcc 13, clang 18 and zig 0.17: a_tail and
# b_tail hash alike; at -O0, where nothing is a jmp, they differ). The flag
# costs a little speed, so it is opt-in. FRAME_POINTER feeds every target and
# vendored-library compile below, so the flag rides along with it.
NO_SIBLING_CALLS="${NO_SIBLING_CALLS:-0}"
if [ "$NO_SIBLING_CALLS" = "1" ]; then
    FRAME_POINTER="$FRAME_POINTER -fno-optimize-sibling-calls"
fi

# --switch-cases: see SWITCH_CASES_FLAG above.
SWITCH_CASES="${SWITCH_CASES:-0}"
if [ "$SWITCH_CASES" = "1" ]; then
    NO_JUMP_TABLES="$SWITCH_CASES_FLAG"
fi

# --sqlite-tracecmp: opt-in, +56% CPU and no coverage gain at 5k execs
# (DEEP_DIVE, Vendored SQLite target). Needs cmplog.
SQLITE_TRACECMP="${SQLITE_TRACECMP:-0}"

# --indir-cov extends whatever --sancov chose (flag order must not matter);
# a mode already present is not repeated.
add_indir_mode() {
    case ",$1," in
        *,indirect-calls,*) echo "$1" ;;
        *) echo "$1,indirect-calls" ;;
    esac
}
[ "$WITH_INDIR_COV" -eq 1 ] && SANCOV_MODES=$(add_indir_mode "$SANCOV_MODES")

# Modes are grouped by what they need at build/link time -- this is the one
# place that knows, so --sancov= and the --tracecmp vendored builds agree:
#   edge   produce edges; at least one is required (extras alone record none)
#   extra  shim-only add-ons; need nothing beyond afl_shim.c
#   cmp    comparison / divisor / index tracing; their callbacks live in the
#          shim's cmplog layer (-D__AFL_CMPLOG=1), so they imply WITH_CMPLOG.
#          trace-div/trace-gep are modifiers: alone in a flag clang emits no
#          call sites for them, so they ride along with an edge mode.
# Anything else is rejected: the target would fail to link, and only after
# every library object was compiled.
sancov_cmp_modes() { echo "trace-cmp trace-div trace-gep"; }

# The -fsanitize-coverage= flag the --tracecmp / --vendor-tracecmp builds use,
# plus the SIMD trace-cmp flags build_vcmp_pass picked.
sancov_trace_flags() {
    echo "-fsanitize-coverage=$(sancov_cmp_modes | tr ' ' ','),trace-pc-guard${NO_JUMP_TABLES:+ $NO_JUMP_TABLES}${VCMP_FLAGS:+ $VCMP_FLAGS}"
}

# SIMD trace-cmp. trace-cmp skips vector icmp, so `_mm_cmpeq_epi8(v, magic)`
# never reaches cmplog. tools/llvm/vcmp_pass.cpp logs it (see its header).
# Without LLVM dev headers, fall back to scalarizing loops so trace-cmp sees
# them; intrinsics stay dark. The plugin must match clang's LLVM major.
VCMP_PASS_SRC="tools/llvm/vcmp_pass.cpp"
VCMP_FALLBACK="-fno-vectorize -fno-slp-vectorize"
VCMP_FLAGS=""

build_vcmp_pass() {
    [ -n "$VCMP_FLAGS" ] && return 0
    VCMP_FLAGS="$VCMP_FALLBACK"

    local major cfg so="$TARGETS/vcmp_pass.so"
    major=$(clang -dumpversion 2>/dev/null | cut -d. -f1)
    cfg=$(command -v "llvm-config-$major" || command -v llvm-config) || {
        warn "llvm-config not found — SIMD trace-cmp falls back to $VCMP_FALLBACK"
        return 0
    }
    if [ "$("$cfg" --version | cut -d. -f1)" != "$major" ]; then
        warn "$cfg is not LLVM $major — SIMD trace-cmp falls back to $VCMP_FALLBACK"
        return 0
    fi

    if ! clang++ $("$cfg" --cxxflags) -shared -fPIC "$VCMP_PASS_SRC" -o "$so" 2>>"$BUILD_LOG"; then
        warn "vcmp_pass.so build failed (LLVM dev headers?) — falling back to $VCMP_FALLBACK"
        return 0
    fi
    VCMP_FLAGS="-fpass-plugin=$so"
    ok "vcmp_pass.so (SIMD trace-cmp)"
}

# True when any mode in the comma list needs the shim's cmplog layer.
sancov_needs_cmplog() {
    local m cmp
    cmp=$(sancov_cmp_modes)
    for m in ${1//,/ }; do
        case " $cmp " in *" $m "*) return 0 ;; esac
    done
    return 1
}

validate_sancov_modes() {
    local edge="trace-pc-guard inline-8bit-counters inline-bool-flag"
    local extra="pc-table control-flow trace-loads trace-stores indirect-calls"
    local cmp m has_edge=0
    cmp=$(sancov_cmp_modes)
    for m in ${1//,/ }; do
        case " $edge " in *" $m "*) has_edge=1; continue ;; esac
        case " $extra $cmp " in *" $m "*) continue ;; esac
        echo "unsupported --sancov mode: $m (supported: $edge $extra $cmp)" >&2
        return 1
    done
    [ "$has_edge" -eq 1 ] && return 0
    echo "--sancov needs one edge mode: $edge" >&2
    return 1
}
validate_sancov_modes "$SANCOV_MODES" || exit 1
sancov_needs_cmplog "$SANCOV_MODES" && WITH_CMPLOG=1
SANCOV_FLAG="-fsanitize-coverage=$SANCOV_MODES"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ok() { echo -e "  ${GREEN}OK${NC}: $1"; }
warn() { echo -e "  ${YELLOW}WARN${NC}: $1"; }

# warn_if_frame_pointer_omitted CONFIG_MAK WHAT [MAKE_FLAGS]
# Warns when the compile flags a configure step wrote would drop frame
# pointers: the LAST -f[no-]omit-frame-pointer in CFLAGS-like lines wins, so
# an -fomit-frame-pointer that configure appends after ours silently turns
# call-site context (CTX) into a constant. MAKE_FLAGS are the make-time
# assignments; only ECFLAGS counts, since ffbuild/common.mak appends it after
# everything configure wrote (FFMPEG_MAKE_FLAGS). Never fails the build: the
# answer is a warning, and a missing or unreadable file says nothing.
warn_if_frame_pointer_omitted() {
    local mak="$1" what="${2:-build}" make_flags="${3:-}" last ecflags=""
    [ -f "$mak" ] || return 0
    local word
    for word in $make_flags; do
        case "$word" in ECFLAGS=*) ecflags="$ecflags ${word#ECFLAGS=}" ;; esac
    done
    last="$( { grep -E '^(CC|CFLAGS|CPPFLAGS)[A-Z_]*=' "$mak" 2>/dev/null; echo "$ecflags"; } \
            | tr ' ' '\n' | grep -E '^-f(no-)?omit-frame-pointer$' | tail -n 1 || true)"
    if [ "$last" != "-fno-omit-frame-pointer" ]; then
        warn "$what: compile flags end with '${last:-no frame-pointer flag}'; call-site context (CTX) will collapse to a constant. Put -fno-omit-frame-pointer last (see FRAME_POINTER)"
    fi
    return 0
}

# Copy-on-write tree copy: reflinks share extents (btrfs/xfs), so staging a
# vendored tree costs no data I/O; elsewhere it falls back to a plain copy.
# Merges into $2, so build objects already there survive. $3.. name
# top-level entries to skip (e.g. .git).
cow_copy_tree() {
    local src="$1" dst="$2"; shift 2
    local skip=() name
    for name in "$@"; do skip+=(! -name "$name"); done
    mkdir -p "$dst"
    find "$src" -mindepth 1 -maxdepth 1 "${skip[@]}" \
        -exec cp -a --reflink=auto -t "$dst" -- {} +
}

# ── Incremental rebuild ─────────────────────────────────────────────
# The script relinked all 37 targets on every invocation, including a run
# that changed nothing. .target.md5 already noticed this — it reported
# "0 targets unchanged, 37 new targets" — but it is a post-hoc report, not
# a build-avoidance mechanism: it hashes artifacts after the compiler has
# already run.
#
# The check has two halves and needs both. mtime alone cannot distinguish
# png_read.so from png_read_asan.so: same source, same shim, different
# flags, and on a flag change the artifact is newer than every input while
# being wrong. The command line alone cannot notice an edited source. So
# the recorded command line must match *and* no input may be newer than
# the artifact.
#
# Inputs are taken from the command line itself: every path in it that is
# a real file is a dependency. That covers the source, the shim, and the
# vendored .a archives (which is what makes a rebuilt FFmpeg relink
# ffmpeg_read) without a second list to keep in sync. It does not cover
# headers a source pulls in — see BUILD_DEP_EXTRA below for the ones that
# matter here.
BUILD_CACHE="$TARGETS/.build_cache"
FORCE_REBUILD=0
for arg in "$@"; do
    case "$arg" in
        --force|-B) FORCE_REBUILD=1 ;;
    esac
done

# afl_shim.c is -include'd into every target, so an edit to it invalidates
# all of them; it is on the command line, so the generic check catches it.
# The headers it includes are not, and the shim is where nearly all the
# instrumentation lives, so treat that directory's headers as a dependency
# of every target rather than silently serving stale binaries after a
# header-only change.
BUILD_DEP_EXTRA=$(ls src/fuzzer_tool/adapters/*.h 2>/dev/null || true)

_stamp_path() { printf '%s/%s.cmd' "$BUILD_CACHE" "$(printf '%s' "$1" | md5sum | cut -d' ' -f1)"; }

# True when $out does not need rebuilding. $@ after $out is the exact
# command line that would build it.
target_is_current() {
    local out="$1"; shift
    [ "$FORCE_REBUILD" -eq 0 ] || return 1
    [ -f "$out" ] || return 1
    local stamp; stamp=$(_stamp_path "$out")
    [ -f "$stamp" ] || return 1
    [ "$(cat "$stamp")" = "$*" ] || return 1
    local dep
    for dep in "$@" $BUILD_DEP_EXTRA; do
        if [ -f "$dep" ] && [ "$dep" -nt "$out" ]; then return 1; fi
    done
    return 0
}

record_target_stamp() {
    local out="$1"; shift
    [ -f "$out" ] || return 0
    mkdir -p "$BUILD_CACHE"
    printf '%s' "$*" > "$(_stamp_path "$out")"
}

# ── Target checksum tracking (.target.md5, gitignored) ──────────────
# Records MD5 of every built binary and verifies them at the end.
# Escape a path for use in a POSIX basic/extended regex. Unescaped dots in
# a filename ("png_read.so") would otherwise match any character.
_md5_re() { printf '%s' "$1" | sed 's/[][\\.^$*+?(){}|/]/\\&/g'; }

# Snapshot the previous checksums, then start a fresh record.
#
# The truncation is what makes "removed" detectable at all: while the record
# was only appended to or replaced in place, it stayed a permanent superset
# of the baseline, so verify_target_md5's removed branch could never fire.
# Kept as a function rather than inline in Main so the invariant is testable
# without running a build.
snapshot_target_md5() {
    if [ -f "$TARGETS_MD5" ]; then
        cp -f "$TARGETS_MD5" "${TARGETS_MD5}.prev"
    fi
    : > "$TARGETS_MD5"
}

record_target_md5() {
    local file="$1"
    [ -f "$file" ] || return 0
    local md5 rel rel_re
    md5=$(md5sum "$file" | awk '{print $1}')
    rel="${file#./}"
    rel_re=$(_md5_re "$rel")
    # Drop any earlier entry for this path, so a target built twice in one
    # run (different flags, same output name) records its final state.
    if [ -f "$TARGETS_MD5" ]; then
        sed -i "\|^[0-9a-f]\+  ${rel_re}\$|d" "$TARGETS_MD5"
    fi
    echo "${md5}  ${rel}" >> "$TARGETS_MD5"
}

verify_target_md5() {
    local baseline="${TARGETS_MD5}.prev"
    if [ ! -f "$TARGETS_MD5" ]; then
        rm -f "$baseline"
        return 0
    fi
    echo "Verifying target checksums..."
    local new_count=0 changed_count=0 unchanged_count=0
    local removed_count=0 stale_count=0 kept_count=0
    local current_md5 rel rel_re stored_md5 prev_md5 line

    # Pass 1: every target built this run, against the previous build.
    while IFS= read -r line; do
        [ -z "$line" ] && continue
        stored_md5=$(echo "$line" | awk '{print $1}')
        rel=$(echo "$line" | awk '{print $2}')
        [ -f "$rel" ] || continue
        rel_re=$(_md5_re "$rel")
        current_md5=$(md5sum "$rel" | awk '{print $1}')

        # The recorded checksum must still match the file. This is the only
        # check that is actually a *verification* rather than a diff against
        # the last build: it catches a binary replaced after it was built.
        if [ "$current_md5" != "$stored_md5" ]; then
            stale_count=$((stale_count + 1))
            warn "$rel: on-disk checksum does not match the recorded one"
        fi

        if [ -f "$baseline" ] && grep -qE "^[0-9a-f]+  ${rel_re}\$" "$baseline"; then
            prev_md5=$(grep -E "^[0-9a-f]+  ${rel_re}\$" "$baseline" | head -n1 | awk '{print $1}')
            if [ "$current_md5" = "$prev_md5" ]; then
                unchanged_count=$((unchanged_count + 1))
            else
                changed_count=$((changed_count + 1))
                warn "$rel: checksum changed"
            fi
        else
            new_count=$((new_count + 1))
            ok "$rel: new binary"
        fi
    done < "$TARGETS_MD5"

    # Pass 2: baseline entries this run did not rebuild.
    #
    # This is only meaningful because the record is truncated at the start
    # of a build (see Main). Before that it was append-or-replace and never
    # cleared, so the record was always a superset of the baseline and the
    # "removed" branch below could not fire at all.
    #
    # Not rebuilt is not the same as gone. A partial build (--asan alone)
    # legitimately skips most targets, so an entry whose binary still exists
    # is carried forward rather than dropped; only a vanished binary is
    # worth a warning.
    if [ -f "$baseline" ]; then
        while IFS= read -r line; do
            [ -z "$line" ] && continue
            rel=$(echo "$line" | awk '{print $2}')
            rel_re=$(_md5_re "$rel")
            grep -qE "^[0-9a-f]+  ${rel_re}\$" "$TARGETS_MD5" 2>/dev/null && continue
            if [ -f "$rel" ]; then
                kept_count=$((kept_count + 1))
                echo "$line" >> "$TARGETS_MD5"
            else
                removed_count=$((removed_count + 1))
                warn "$rel: was built previously, binary is gone"
            fi
        done < "$baseline"
        rm -f "$baseline"
    fi

    ok "$unchanged_count targets unchanged"
    [ "$new_count" -gt 0 ] && ok "$new_count new targets"
    [ "$kept_count" -gt 0 ] && ok "$kept_count not rebuilt this run (carried forward)"
    [ "$changed_count" -gt 0 ] && warn "$changed_count targets changed"
    [ "$removed_count" -gt 0 ] && warn "$removed_count targets removed from build"
    [ "$stale_count" -gt 0 ] && warn "$stale_count targets modified after build"
    echo ""
    return 0
}

# ── Vendored libpng / zlib selection ────────────────────────────────
# Sets PNG_LIBS, ZLIB_LIBS, GZIP_LIBS, PNG_INC, ZLIB_INC in the caller's
# scope; callers declare them `local` first.
#
# One function rather than a copy per build mode. There were three, and
# within a day of being written they had already drifted: two omitted -lm
# on ZLIB_LIBS, two omitted -lpthread on PNG_LIBS, all three left GZIP_LIBS
# on the system library while handing gzip_read vendored headers, and only
# one said out loud which library it had picked.
#
# The link lines are the superset of what the three used. The extra
# -lm/-lpthread are no-ops where unneeded (glibc 2.34+ folds libpthread
# into libc), which is the cheaper error than a missing symbol in one build
# mode only.
# ── FFmpeg link dependencies ──────────────────────────────────────
#
# The vendored FFmpeg's external link deps were spelled out by hand as
# "-lm -lz -llzma -lbz2 -lpthread -ldl", which makes every one of them an
# unconditional requirement regardless of what configure actually enabled.
# On a --minimal tree configure disables lzma outright -- CONFIG_LZMA is not
# even emitted into config.mak -- yet -llzma still had to resolve, so a box
# without liblzma-dev lost all five ffmpeg_read variants to "cannot find
# -llzma". The helpers send stderr to /dev/null, so the only symptom was
# "WARN: failed: ffmpeg_read" with no cause.
#
# configure already records the answer. EXTRALIBS-<lib> in ffbuild/config.mak
# is the exact set that tree needs; read it instead of guessing. -ldl is
# appended because the shim's dlsym(RTLD_NEXT) layer needs it and that is a
# property of our link, not of FFmpeg's.
ffmpeg_extralibs() {
    local root="$1"
    local mak="$root/ffbuild/config.mak"
    local libs=""
    if [ -f "$mak" ]; then
        libs=$(sed -n 's/^EXTRALIBS-\(avformat\|avcodec\|avutil\|swresample\)=//p' "$mak" \
               | tr ' ' '\n' | grep -v '^$' | sort -u)
    fi
    # Fall back to the historical list only when config.mak is unreadable.
    # -lpthread is not in it: it moved to the unconditional tail below, so the
    # derived path gets it too. config.mak never names pthread (configure folds
    # it into --extra-libs), and dropping it from a link that used to have it
    # would be a silent regression on any glibc older than 2.34, where
    # libpthread is still a separate object.
    [ -n "$libs" ] || libs=$(printf '%s\n' -lm -lz -lbz2)

    # EXTRALIBS is a superset: configure records what it detected, not what the
    # static archives ended up referencing. A --minimal tree emits -lX11 via
    # EXTRALIBS-avutil while libavutil.a contains no X11 symbol at all, so
    # passing it through would fail the link on any box without libx11-dev --
    # the same unconditional-requirement bug, one library over. Drop the ones
    # that do not resolve: a library absent from the system cannot satisfy
    # anything, so if it really was needed the error becomes an honest
    # undefined reference naming the symbol instead of "cannot find -lfoo".
    local probe out=""
    for probe in $libs; do
        case "$probe" in
            -l*)
                # Unquoted: DEFAULT_CC is "ccache clang" when ccache exists;
                # quoted, it is no command and every library was dropped.
                # shellcheck disable=SC2086
                if echo 'int main(void){return 0;}' \
                   | ${DEFAULT_CC:-cc} -x c - "$probe" -o /dev/null 2>/dev/null; then
                    out="$out $probe"
                fi
                ;;
            *) out="$out $probe" ;;   # -pthread and friends are compiler flags
        esac
    done
    echo "${out# } -lpthread -ldl"
}

select_png_zlib_libs() {
    local vendor_zlib="$VENDOR/zlib/libz.a"
    local vendor_png="$VENDOR/libpng/.libs/libpng16.a"

    PNG_LIBS="-lpng -lz"
    ZLIB_LIBS="-lz"
    GZIP_LIBS="-lz"
    PNG_INC=""
    ZLIB_INC=""

    if [ -f "$vendor_zlib" ]; then
        # gzip_read and zlib_read share ZLIB_INC, so they must share the
        # library: inflateInit2 bakes the header's ZLIB_VERSION into a
        # runtime check against whatever libz is linked, and a mismatch is
        # Z_VERSION_ERROR on every input with no build or runtime error.
        ZLIB_LIBS="$vendor_zlib -lm"
        GZIP_LIBS="$vendor_zlib -lm"
        ZLIB_INC="-I$VENDOR/zlib"
    fi

    if [ -f "$vendor_png" ] && [ -f "$vendor_zlib" ]; then
        PNG_LIBS="$vendor_png $vendor_zlib -lm -lpthread"
        PNG_INC="-I$VENDOR/libpng -I$VENDOR/libpng/scripts"
    fi

    # Always announce the choice. Whether vendor/ is populated changes what
    # a benchmark number means, and tools/lib/eval_set.py pins targets/png_read
    # as a locked cell, so this must not be silent.
    local png_src="system" zlib_src="system"
    [ -f "$vendor_png" ] && [ -f "$vendor_zlib" ] && png_src="vendored"
    [ -f "$vendor_zlib" ] && zlib_src="vendored"
    echo "  libpng: $png_src, zlib: $zlib_src"
}

# ── Default compiler: prefer clang, fall back to gcc ────────────────
#
# clang is the default because it is the only compiler that can produce
# full automatic edge coverage here. Measured on targets/png_read.c:
#
#   clang -fsanitize-coverage=trace-pc-guard  -> 192 call sites, 127 bitmap slots
#   gcc   (manual __afl_map_edge only)        ->   0 call sites,  43 bitmap slots
#
# gcc's -fsanitize-coverage= accepts only trace-pc and trace-cmp, not the
# trace-pc-guard variant the AFL shim's guard callbacks are built on. gcc
# builds use trace-pc instead (see cov_flag_for_cc below): the shim's
# __sanitizer_cov_trace_pc() is defined in every build and, on gcc >= 12, the
# shim excludes its own code from instrumentation (it used to recurse until
# the stack overflowed). Library objects get gcc trace-pc automatically; target
# wrappers get it with --gcc-scov, mirroring --clang-scov. Edge ids differ from
# a clang build of the same source (PC-keyed, not guard-indexed), so share
# corpora by seed bytes, never by edge map.
#
# Without GCC_TRACE_PC (or on gcc < 12) targets fall back to the hand-placed
# __afl_map_edge() calls in the wrappers: shallower coverage, still working.
# See README "Feature Compatibility Matrix".
_pick_cc() {
    if [ "${USE_CCACHE:-1}" = "1" ] && command -v ccache &>/dev/null; then
        # Wrap clang with ccache. The `$cc` substitutions in compile_target
        # and build_target see "ccache clang" as a single command.
        if command -v clang &>/dev/null; then
            echo "ccache clang"
            return
        fi
    fi
    if command -v clang &>/dev/null; then
        echo "clang"
    else
        # >&2 matters: warn() writes to stdout, and this function's whole
        # stdout is captured by DEFAULT_CC="$(_pick_cc)". Without the
        # redirect, DEFAULT_CC on a clang-less box becomes the warning text
        # *and* "gcc" — a two-line value that is not a command, so every
        # `$cc ...` compile fails with "command not found". Each compile
        # helper redirects stderr to /dev/null, so the only symptom is a
        # string of "objects failed" warnings and silently missing targets.
        warn "clang not found, falling back to gcc (shallower edge coverage — see README)" >&2
        echo "gcc"
    fi
}
DEFAULT_CC="$(_pick_cc)"

# ── Per-compiler coverage flag ──────────────────────────────────────
#
# clang: -fsanitize-coverage=trace-pc-guard (or whatever --sancov chose).
# gcc:   -fsanitize-coverage=trace-pc, plus trace-cmp under --cmplog. gcc has
#        no trace-pc-guard, so its edges arrive through the shim's
#        __sanitizer_cov_trace_pc (PC-keyed ids); needs gcc >= 12 because the
#        shim marks its own code with no_sanitize_coverage and older gcc would
#        instrument the callback itself and recurse.
# GCC_TRACE_PC=0 restores the old behaviour (no coverage flag under gcc).
# Prints nothing when the compiler cannot take one.
GCC_TRACE_PC="${GCC_TRACE_PC:-1}"
cov_flag_for_cc() {
    local cc="$1" major first
    case "$cc" in
        *clang*) echo "${SANCOV_FLAG:--fsanitize-coverage=trace-pc-guard}${NO_JUMP_TABLES:+ $NO_JUMP_TABLES}"; return 0 ;;
    esac
    # zig cc is clang underneath, but (measured, zig 0.17) it turns UBSan on at
    # -O0: 134 coverage call sites instead of 31 on targets/compcov_gates.c, and
    # unresolved __ubsan_handle_* at link, since nothing here provides them.
    # -fno-sanitize=undefined puts it back at clang's behaviour.
    first="${cc%% *}"
    if [ "${first##*/}" = "zig" ]; then
        echo "${SANCOV_FLAG:--fsanitize-coverage=trace-pc-guard}${NO_JUMP_TABLES:+ $NO_JUMP_TABLES} -fno-sanitize=undefined"
        return 0
    fi
    [ "$GCC_TRACE_PC" = "1" ] || return 0
    # shellcheck disable=SC2086
    major="$($cc -dumpversion 2>/dev/null | cut -d. -f1)"
    case "$major" in ''|*[!0-9]*) return 0 ;; esac
    [ "$major" -ge 12 ] || return 0
    if [ "${WITH_CMPLOG:-0}" -eq 1 ]; then
        echo "-fsanitize-coverage=trace-pc,trace-cmp"
    else
        echo "-fsanitize-coverage=trace-pc"
    fi
}

# ── Compile perf_shim.so ─────────────────────────────────────────
compile_perf_shim() {
    local cc="${1:-$DEFAULT_CC}"
    local out="src/fuzzer_tool/adapters/perf_shim.so"
    if [ ! -f "$PERF_SHIM" ]; then
        warn "perf_shim.c not found, skipping"
        return 1
    fi
    local rc=0
    $cc -O2 $DEBUG_CFLAGS -shared -fPIC -o "$out" "$PERF_SHIM" 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        ok "perf_shim.so"
    else
        warn "failed: perf_shim.so"
    fi
}

# ── Compile fgrep library objects ──────────────────────────────────
compile_fgrep_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    echo "Compiling fgrep objects${suffix:+ ($suffix)}..."
    for src in regex_engine simd cpu; do
        $cc $flags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags -I"$FGREP/include" -I"$FGREP/src" \
            -c "$FGREP/src/${src}.c" -o "/tmp/${src}${suffix}.o"
    done
    for src in output search bmh_simd io fileutil; do
        $cc $flags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER -mavx2 $extra_cflags -I"$FGREP/include" -I"$FGREP/src" \
            -c "$FGREP/src/${src}.c" -o "/tmp/${src}${suffix}.o"
    done
    ok "fgrep objects${suffix:+ ($suffix)}"
}

# ── Compile lz4 library objects ────────────────────────────────────
# Vendored via tools/vendor_lz4.sh (extracts to vendor/lz4/).
#
# Compiled WITHOUT `-include $SHIM`: the shim goes only into the target
# wrapper (Hard Rule 8). `-include` applies to every .c on a command line,
# so compiling these alongside lz4_read.c would emit __afl_map_shm /
# __afl_area / __afl_guarded_call into all five objects and fail the link
# with multiple-definition errors.
# -DXXH_NAMESPACE=LZ4_ matches how upstream LZ4 builds its bundled xxhash;
# without it the xxhash symbols collide if anything else in the link pulls
# in its own copy.
compile_lz4_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -d "$LZ4/lib" ] || return 1
    echo "Compiling lz4 objects${suffix:+ ($suffix)}..."
    local rc=0
    for src in lz4 lz4frame lz4hc xxhash; do
        $cc $flags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags -DXXH_NAMESPACE=LZ4_ -I"$LZ4/lib" \
            -c "$LZ4/lib/${src}.c" -o "/tmp/${src}${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    done
    if [ $rc -eq 0 ]; then
        ok "lz4 objects${suffix:+ ($suffix)}"
    else
        warn "lz4 objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Compile libbase64 library objects ──────────────────────────────
# Vendored via tools/vendor_libbase64.sh (extracts to vendor/libbase64/).
#
# Compiled WITHOUT `-include $SHIM` (same discipline as the lz4 objects,
# Hard Rule 9). Three things differ from lz4:
#
#  * each x86 SIMD codec is its own TU with its own -m flag, so there is one
#    object per codec. The flags are probed first: a toolchain that cannot
#    assemble AVX-512VBMI gets that codec compiled as upstream's stub
#    (HAVE_<codec> 0) instead of failing the target. targets/libbase64_read.c
#    probes cpuid (and -1 from the stub) regardless, so a codec the CPU lacks
#    is never forced.
#  * every codec object is linked even when disabled: codec_choose_forced()
#    names all seven unconditionally, so a missing object is an undefined
#    reference at link time (this includes neon32/neon64, which compile to
#    stubs off ARM).
#  * lib/config.h is generated, not shipped: upstream's Makefile writes it to
#    select the codecs. It goes to /tmp/b64_cfg$suffix so the vendored tree
#    stays pristine and config.h cannot drift from the objects built against
#    it. lib/*.c's `#include "config.h"` resolves here because the tree has
#    no lib/config.h of its own.
#
# The object list is written to /tmp/b64_objs$suffix.list and read back by
# libbase64_objs(), so the link line always matches what was built.
LIBBASE64_CODECS="ssse3:-mssse3:SSSE3 sse41:-msse4.1:SSE41 sse42:-msse4.2:SSE42 avx:-mavx:AVX avx2:-mavx2:AVX2 avx512:-mavx512vl,-mavx512vbmi:AVX512"
COMPILE_B64_CFG="/tmp/b64_cfg"
compile_libbase64_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -d "$LIBBASE64/lib" ] || return 1
    echo "Compiling libbase64 objects${suffix:+ ($suffix)}..."

    local cfg="$COMPILE_B64_CFG$suffix"
    local inc="-I$cfg -I$LIBBASE64/lib -I$LIBBASE64/include"
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"   # clang: trace-pc-guard; gcc: trace-pc

    # Add trace-cmp when cmplog is enabled: the vendored library objects
    # carry the comparison instrumentation (edge coverage alone yields no
    # operands, so cmplog reports 0t 0p on libbase64).
    local cmplog_cflags=""
    if [ "$WITH_CMPLOG" -eq 1 ]; then
        cmplog_cflags="-fsanitize-coverage=trace-cmp"
    fi

    mkdir -p "$cfg"
    local objlist="/tmp/b64_objs${suffix}.list"
    : > "$objlist"

    local disabled="" spec name mflags macro rc=0
    for spec in $LIBBASE64_CODECS; do
        IFS=: read -r name mflags macro <<< "$spec"
        mflags="${mflags//,/ }"

        # Probe: this codec alone enabled, so codec.c compiles its intrinsics
        # path and the -m flags are actually exercised.
        write_b64_config "$cfg" "$macro"
        if ! $cc $flags $cov_flag $cmplog_cflags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $mflags $inc \
            -c "$LIBBASE64/lib/arch/$name/codec.c" -o /dev/null 2>>"$BUILD_LOG"; then
            warn "libbase64: $name codec not buildable here, using the stub"
            disabled="$disabled $name"
        fi
    done

    # Final config.h, plus the core TUs. Probe-dropped codecs stay off.
    write_b64_config "$cfg" "" "$disabled"
    local src
    for src in lib/lib lib/codec_choose lib/tables/tables lib/arch/generic/codec; do
        local obj="/tmp/b64_$(basename "$src")${suffix}.o"
        $cc $flags $cov_flag $cmplog_cflags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $inc \
            -c "$LIBBASE64/$src.c" -o "$obj" 2>>"$BUILD_LOG" || rc=$?
        echo "$obj" >> "$objlist"
    done

    # One object per codec, always. A disabled codec compiles with no -m flag:
    # HAVE_<codec> 0 selects the stub body, which needs no intrinsics.
    for spec in $LIBBASE64_CODECS; do
        IFS=: read -r name mflags _macro <<< "$spec"
        case " $disabled " in
            *" $name "*) mflags="" ;;
            *)           mflags="${mflags//,/ }" ;;
        esac
        local obj="/tmp/b64_${name}${suffix}.o"
        $cc $flags $cov_flag $cmplog_cflags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $mflags $inc \
            -c "$LIBBASE64/lib/arch/$name/codec.c" -o "$obj" 2>>"$BUILD_LOG" || rc=$?
        echo "$obj" >> "$objlist"
    done
    for name in neon32 neon64; do
        local obj="/tmp/b64_${name}${suffix}.o"
        $cc $flags $cov_flag $cmplog_cflags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $inc \
            -c "$LIBBASE64/lib/arch/$name/codec.c" -o "$obj" 2>>"$BUILD_LOG" || rc=$?
        echo "$obj" >> "$objlist"
    done

    if [ $rc -eq 0 ]; then
        ok "libbase64 objects${suffix:+ ($suffix)}"
    else
        warn "libbase64 objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# config.h selector for one codec (every other codec off), or all codecs on
# when no name is given, minus the space-separated names in $3 (e.g.
# " avx512"). lib/*.c include it by quoted name, so it must live on their -I
# path rather than in the tree.
write_b64_config() {
    local cfg="$1" only="${2:-}" disabled="${3:-}"
    local spec name _mflags macro
    : > "$cfg/config.h"
    for spec in $LIBBASE64_CODECS; do
        IFS=: read -r name _mflags macro <<< "$spec"
        case " $disabled " in
            *" $name "*) echo "#define HAVE_$macro 0" >> "$cfg/config.h"; continue ;;
        esac
        if [ -z "$only" ] || [ "$only" = "$macro" ]; then
            echo "#define HAVE_$macro 1" >> "$cfg/config.h"
        else
            echo "#define HAVE_$macro 0" >> "$cfg/config.h"
        fi
    done
    echo "#define HAVE_NEON32 0" >> "$cfg/config.h"
    echo "#define HAVE_NEON64 0" >> "$cfg/config.h"
}

# Object list written by compile_libbase64_objects() — one source of truth, so
# a codec the probe dropped is not named on a link line that then fails with a
# missing symbol far from the cause.
libbase64_objs() {
    cat "/tmp/b64_objs$1.list" 2>/dev/null | tr '\n' ' '
}


# Vendored via tools/vendor_grep.sh (extracts to vendor/grep/).
#
# targets/grep_read.c drives grep's matcher engines in-process. Only the
# three files it actually exercises are recompiled here with coverage
# instrumentation; the remaining gnulib support code comes from the
# prebuilt lib/libgreputils.a, which the linker pulls from only for symbols
# these objects leave undefined. Instrumenting all of gnulib would spend
# bitmap slots on code no pattern can reach.
#
# Same shim discipline as the lz4/secp256k1 objects (Hard Rule 8): compiled
# WITHOUT `-include $SHIM`, which applies to every .c on a command line and
# would emit __afl_map_shm / __afl_area into each object and fail the link.
#
# -include config.h is mandatory and must come first: gnulib's replacement
# headers under vendor/grep/lib #error out if config.h has not been seen.
# That also constrains the wrapper's own compile line, where the config.h
# -include has to precede the -include of the shim for the same reason.
compile_grep_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -f "$GREP_SRC/lib/libgreputils.a" ] || return 1
    echo "Compiling grep objects${suffix:+ ($suffix)}..."
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"   # clang: trace-pc-guard; gcc: trace-pc
    local rc=0
    for src in lib/dfa lib/localeinfo src/kwset; do
        $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
            -include "$GREP_SRC/config.h" $GREP_INC \
            -c "$GREP_SRC/${src}.c" -o "/tmp/grep_$(basename "$src")${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    done
    if [ $rc -eq 0 ]; then
        ok "grep objects${suffix:+ ($suffix)}"
    else
        warn "grep objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Compile secp256k1 library objects ─────────────────────────────
# Vendored via tools/vendor_secp256k1.sh (extracts to vendor/secp256k1/).
# libsecp256k1 is a plain source drop: the precomputed ECMULT tables are
# committed (src/precomputed_ecmult{,_gen}.c) and the wide-mul implementation
# auto-detects in src/util.h, so no configure step is needed. Modules (ecdh,
# recovery, extrakeys, schnorrsig, musig, ellswift, silentpayments) are
# #ifdef-gated header includes inside secp256k1.c — every module whose
# sources exist in the tree is enabled, giving the target the full API
# surface.
# Same shim discipline as the lz4 objects: compiled WITHOUT `-include $SHIM`
# (Hard Rule 8) — that flag applies to every .c on a command line, so
# compiling these alongside secp256k1_read.c would emit __afl_map_shm /
# __afl_area / __afl_guarded_call into all three objects and fail the link
# with multiple-definition errors.
compile_secp256k1_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -d "$SECP256K1/src" ] || return 1
    echo "Compiling secp256k1 objects${suffix:+ ($suffix)}..."
    local rc=0
    local module_flags=""
    for m in ecdh recovery extrakeys schnorrsig musig ellswift silentpayments; do
        [ -d "$SECP256K1/src/modules/$m" ] && \
            module_flags="$module_flags -DENABLE_MODULE_$(echo "$m" | tr '[:lower:]' '[:upper:]')"
    done
    # Coverage instrumentation for the library objects: trace-pc-guard inserts
    # __sanitizer_cov_trace_pc_guard calls into every basic block without
    # emitting __afl_map_shm / __afl_area (those stay in the wrapper only via
    # -include $SHIM). This gives real library-level coverage without the
    # multiple-definition errors that -include $SHIM would cause.
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"   # gcc rejects trace-pc-guard; it gets trace-pc
    for src in secp256k1 precomputed_ecmult precomputed_ecmult_gen; do
        $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $module_flags \
            -I"$SECP256K1/src" -I"$SECP256K1/include" \
            -c "$SECP256K1/src/${src}.c" -o "/tmp/${src}${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    done
    if [ $rc -eq 0 ]; then
        ok "secp256k1 objects${suffix:+ ($suffix)}"
    else
        warn "secp256k1 objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Compile brainflayer ec_pubkey_diff objects ────────────────────
# Vendored via tools/vendor_brainflayer.sh (clones daedalus/brainflayer and
# its pinned libsecp256k1 into vendor/brainflayer/).
#
# ec_pubkey_fast.c is brainflayer's precomputed-table pubkey derivation; it
# pulls the library's field/group/scalar/ecmult_gen implementations in as
# headers, so it needs -I"$BRAINFLAYER" to resolve its "secp256k1/src/..."
# includes, and -Wno-unused-function (its batch/incr helpers go unused in the
# differential harness) — both straight from brainflayer's own Makefile.
# The reference library (secp256k1.c) is compiled with -DHAVE_CONFIG_H so it
# reads the vendored libsecp256k1-config.h, whose 10x26 field matches the
# representation ec_pubkey_fast.c #includes.
#
# Same shim discipline as the secp256k1 objects (Hard Rule 8): compiled
# WITHOUT `-include $SHIM`, which applies to every .c on a command line and
# would emit __afl_map_shm / __afl_area into each object and fail the link.
compile_brainflayer_ec_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -f "$BRAINFLAYER/ec_pubkey_fast.c" ] || return 1
    [ -f "$BRAINFLAYER_SECP256K1/src/secp256k1.c" ] || return 1
    echo "Compiling brainflayer ec objects${suffix:+ ($suffix)}..."
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"   # clang: trace-pc-guard; gcc: trace-pc
    local rc=0
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags -Wno-unused-function \
        -I"$BRAINFLAYER" -c "$BRAINFLAYER/ec_pubkey_fast.c" \
        -o "/tmp/bf_ec_pubkey_fast${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -c "$BRAINFLAYER/mmapf.c" -o "/tmp/bf_mmapf${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags -DHAVE_CONFIG_H=1 \
        -I"$BRAINFLAYER_SECP256K1" -I"$BRAINFLAYER_SECP256K1/src" \
        -I"$BRAINFLAYER_SECP256K1/include" \
        -c "$BRAINFLAYER_SECP256K1/src/secp256k1.c" \
        -o "/tmp/bf_secp256k1${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        ok "brainflayer ec objects${suffix:+ ($suffix)}"
    else
        warn "brainflayer ec objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Compile brainflayer hash_simd_diff objects ─────────────────────
# sha256_pub.c (OpenSSL scalar + the SSE2/AVX2/AVX-512 SIMD lanes from
# sha256_simd.h) and ripemd160_256.c (scalar + ripemd160_simd.h lanes). Same
# shim discipline as above. The SIMD code uses GCC/clang vector extensions
# and target-attribute multiversioning; the OpenSSL scalar path pulls in
# -lcrypto, added at link in build_standalone_so_targets.
compile_brainflayer_hash_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -f "$BRAINFLAYER/sha256_pub.c" ] || return 1
    [ -f "$BRAINFLAYER/ripemd160_256.c" ] || return 1
    echo "Compiling brainflayer hash objects${suffix:+ ($suffix)}..."
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"
    local rc=0
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -c "$BRAINFLAYER/sha256_pub.c" -o "/tmp/bf_sha256_pub${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -c "$BRAINFLAYER/ripemd160_256.c" -o "/tmp/bf_ripemd160_256${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        ok "brainflayer hash objects${suffix:+ ($suffix)}"
    else
        warn "brainflayer hash objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Compile brainflayer_read objects ──────────────────────────────
# bloom.c (sliced bloom filter: trailer validation, slicing, scalar + AVX2
# lookups) and mmapf.c (bloom_open's mmap helper). Same shim discipline.
# bloom.c needs -lm (pow/exp/round), added at link.
compile_brainflayer_bloom_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -f "$BRAINFLAYER/bloom.c" ] || return 1
    echo "Compiling brainflayer bloom objects${suffix:+ ($suffix)}..."
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"
    local rc=0
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -c "$BRAINFLAYER/bloom.c" -o "/tmp/bf_bloom${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -c "$BRAINFLAYER/mmapf.c" -o "/tmp/bf_mmapf${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        ok "brainflayer bloom objects${suffix:+ ($suffix)}"
    else
        warn "brainflayer bloom objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Compile krakken_diff objects ───────────────────────────────────
# Vendored via tools/vendor_krakken.sh (clones the challenge repository to
# vendor/krakken/). Three implementations of one permutation, all linked
# into the differential target:
#   krakken.c                     scalar reference
#   krakken_multi.c               hand-written AVX2
#   krakken_faster_lattitude_3.c  AVX2 + AES-NI, separate unrolled 8-round path
#
# The two vectorised ones need -mavx2 at compile time (and -maes for the
# AES-NI path) even though the harness gates the calls on a runtime CPU
# check. krakken.h hands every includer a static S-box table and a static
# inline lookup, hence -Wno-unused-*.
#
# krakken_faster_lattitude_3.c exports the SAME four symbols as
# krakken_multi.c (init_rc_vectors_avx2, krakken_permute_avx2[_rounds],
# krakken_hash_avx2) plus krakken_hash_avx2_parallel, so linking both is a
# multiple-definition error. objcopy renames its five exports to krakken_v3_*
# after the compile, which is what the harness declares. A rename list that
# drifts from its exports fails the link rather than silently dropping an
# implementation — keep KRAKKEN_V3_RENAMES in step with `nm -g --defined-only`.
#
# Same shim discipline as the lz4/secp256k1 objects (Hard Rule 8): compiled
# WITHOUT `-include $SHIM`, since that flag applies to every .c on a command
# line and compiling these alongside krakken_diff.c would emit
# __afl_map_shm / __afl_area / __afl_guarded_call into each object and fail
# the link with multiple-definition errors. khash.c is not here: its
# hash_file() is static, so the harness #includes it instead.
#
# Every round-constant table is built behind a pthread_once, so the link
# needs -pthread (added at link in build_standalone_so_targets).
KRAKKEN_V3_RENAMES="init_rc_vectors_avx2=krakken_v3_init_rc
krakken_permute_avx2_rounds=krakken_v3_permute_rounds
krakken_permute_avx2=krakken_v3_permute
krakken_hash_avx2=krakken_v3_hash
krakken_hash_avx2_parallel=krakken_v3_hash_parallel"

compile_krakken_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -f "$KRAKKEN/krakken.c" ] || return 1
    [ -f "$KRAKKEN/krakken_multi.c" ] || return 1
    [ -f "$KRAKKEN/krakken_faster_lattitude_3.c" ] || return 1
    echo "Compiling krakken objects${suffix:+ ($suffix)}..."
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"
    local quiet="-Wno-unused-function -Wno-unused-const-variable"
    local rc=0
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        $quiet -I"$KRAKKEN" \
        -c "$KRAKKEN/krakken.c" -o "/tmp/krakken${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -mavx2 $quiet -I"$KRAKKEN" \
        -c "$KRAKKEN/krakken_multi.c" -o "/tmp/krakken_multi${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    $cc $flags $cov_flag -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -mavx2 -maes $quiet -I"$KRAKKEN" \
        -c "$KRAKKEN/krakken_faster_lattitude_3.c" \
        -o "/tmp/krakken_v3_raw${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        local redefine=()
        local pair
        while read -r pair; do
            [ -n "$pair" ] && redefine+=(--redefine-sym "$pair")
        done <<< "$KRAKKEN_V3_RENAMES"
        objcopy "${redefine[@]}" "/tmp/krakken_v3_raw${suffix}.o" \
            "/tmp/krakken_v3${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    fi
    if [ $rc -eq 0 ]; then
        ok "krakken objects${suffix:+ ($suffix)}"
    else
        warn "krakken objects${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Compile the sqlite amalgamation object ─────────────────────────
# Vendored via tools/vendor_sqlite.sh (extracts to vendor/sqlite/).
#
# One 9 MB translation unit, so this is the slowest single compile in the
# script (~1 min at -O2) — the object is cached in $TMPDIR across runs by
# suffix, same as the lz4/secp256k1 objects.
#
# Same shim discipline as those (Hard Rule 8): compiled WITHOUT
# `-include $SHIM`, since that flag applies to every .c on a command line
# and compiling sqlite3.c alongside sqlite_read.c would emit
# __afl_map_shm / __afl_area / __afl_guarded_call into both objects and
# fail the link with multiple-definition errors.
#
# Build defines follow SQLITE_ENABLE_* choices SQLite's own fuzzers use:
#   THREADSAFE=0            — the fuzzer drives one connection on one thread;
#                             mutex work is pure overhead per exec
#   OMIT_LOAD_EXTENSION     — no dlopen surface from a hostile file
#   ENABLE_DESERIALIZE      — sqlite3_deserialize(), the DB-image entry the
#                             target uses; a no-op on >= 3.36 (on by default
#                             unless SQLITE_OMIT_DESERIALIZE), kept for
#                             older vendored versions
#   FTS4/FTS5/RTREE/GEOPOLY/DBSTAT/STMTVTAB
#                           — virtual tables reachable from a corrupt schema
#                             or from SQL text; excluding them would hide the
#                             module code from the fuzzer entirely
# Coverage: trace-pc-guard instruments every basic block of the library
# without emitting the shim's symbols, the same trick compile_secp256k1_objects
# uses — without it the map only ever sees the wrapper's own landmarks.
compile_sqlite_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -f "$SQLITE/sqlite3.c" ] || return 1
    echo "Compiling sqlite amalgamation${suffix:+ ($suffix)} (this takes a minute)..."
    local rc=0
    # trace-pc-guard is clang-only (see _pick_cc): gcc's -fsanitize-coverage=
    # takes trace-pc and trace-cmp and errors out on this one, which would
    # fail the whole compile and drop the target on a gcc-only box.
    # cov_flag_for_cc hands gcc trace-pc instead (GCC_TRACE_PC=0 restores the
    # old uninstrumented-object behaviour).
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"
    # Library compares reach cmplog only if traced here; the callbacks live in
    # the wrapper's shim, so off with cmplog off. Opt-in: --sqlite-tracecmp.
    local cmplog_cflags=""
    [ "$WITH_CMPLOG" -eq 1 ] && [ "$SQLITE_TRACECMP" = "1" ] && cmplog_cflags="-fsanitize-coverage=trace-cmp"
    # FRAME_POINTER: the shim walks these frames for call context.
    $cc $flags $cov_flag $cmplog_cflags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $SQLITE_DEFINES -I"$SQLITE" \
        -c "$SQLITE/sqlite3.c" -o "/tmp/sqlite3${suffix}.o" 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        ok "sqlite object${suffix:+ ($suffix)}"
    else
        warn "sqlite object${suffix:+ ($suffix)} failed"
        return 1
    fi
}

# ── Build the OpenSSL libcrypto archive ────────────────────────────
# Vendored via tools/vendor_openssl.sh (extracts to vendor/openssl/).
#
# Not a plain source drop: Configure generates headers and the Makefile, so
# the build runs out of tree in $TARGETS/openssl/build<suffix>/ and the
# vendor root stays read-only. One tree per suffix: ASAN, UBSAN and no-san
# objects must not share an archive.
#
# Same shim discipline as lz4/sqlite (Hard Rule 9): libcrypto is built
# WITHOUT `-include $SHIM`; only openssl_read.c gets it.
#
# CFLAGS replace Configure's defaults, so they carry everything:
#   -fPIC        libcrypto.a is linked into a .so
#   cov_flag     every libcrypto basic block on the edge map (clang:
#                trace-pc-guard, gcc: trace-pc), as in compile_sqlite_objects
#   trace-cmp    cmplog operands come from the library, not the wrapper
#                (same reason as compile_libbase64_objects)
#   FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION
#                OpenSSL's own fuzz define: deterministic RNG, so one input
#                replays to one path
# Options drop what no target reaches (apps/tests/docs/modules cost build
# time only).
#
# Variant (5th arg), one tree each so objects never mix:
#   noasm  build<suffix>/      openssl_read: asm hides edges, so C everywhere
#   asm    build_asm<suffix>/  openssl_b64_diff: encode.c's AVX2 dispatch
#                              exists only with OPENSSL_CPUID_OBJ (asm on)
#   master build_master<suffix>/  asm, from $OPENSSL_MASTER (AVX2 decoder)
# Rebuilt when the Configure command, the vendored version or (git trees)
# the commit changes: master's VERSION.dat stays x.y.0-dev across commits.
OPENSSL_CONFIG_BASE="no-shared no-tests no-apps no-docs no-module no-dso no-threads"
# openssl_read only: algorithms off by default, code all the same. Names a
# release does not know are dropped (Configure rejects them).
OPENSSL_EXTRA_ALGS="weak-ssl-ciphers rc5 md2 lms ec_explicit_curves tls-deprecated-ec ec_nistp_64_gcc_128 ct-validation"
# Fixed-shape arithmetic: 80% of all block executions over the seed corpus,
# the same blocks for every input. Left without edges or trace-cmp (clang).
OPENSSL_NO_COV="crypto/bn/bn_asm.c crypto/sha/keccak1600.c crypto/sha/sha256.c"
# Input must not open files, set KDF or primality cost, or read the clock
# (__wrap_* in openssl_read.c).
OPENSSL_WRAP="-Wl,--wrap=BIO_new_file -Wl,--wrap=EVP_KDF_derive -Wl,--wrap=EVP_KDF_CTX_set_params -Wl,--wrap=time"
OPENSSL_WRAP="$OPENSSL_WRAP -Wl,--wrap=EVP_PKEY_param_check -Wl,--wrap=EVP_PKEY_public_check -Wl,--wrap=EVP_PKEY_private_check -Wl,--wrap=EVP_PKEY_pairwise_check"
# Not harnesses; a constant RNG (fuzz_rand, see openssl_read.c); stateful
# across execs (hashtable); already in openssl_read.c (cms and on).
OPENSSL_FUZZ_SKIP=" driver test-corpus fuzz_rand hashtable cms conf crl pkcs12 "

# OpenSSL's fuzz/ harnesses as ossl_h_<name>, one object each, in
# <bdir>/fuzz_h/. Example: ml-dsa.c -> ossl_h_ml_dsa, ossl_hinit_ml_dsa.
compile_openssl_harnesses() {
    local src="$1" bdir="$2" cc="$3" cflags="$4" f name rename
    local inc="-I$bdir/include -I$src/include -I$bdir -I$src"
    rm -rf "${bdir:?}/fuzz_h"
    mkdir -p "$bdir/fuzz_h"

    for f in "$src"/fuzz/*.c; do
        name="$(basename "$f" .c)"
        [[ "$OPENSSL_FUZZ_SKIP" == *" $name "* ]] && continue
        name="${name//-/_}"
        # Some define time() globally: keep each to itself.
        rename=""
        grep -q '^time_t time(' "$f" && rename="-Dtime=ossl_htime_$name"
        # shellcheck disable=SC2086
        $cc $cflags $inc -DFuzzerTestOneInput="ossl_h_$name" -DFuzzerInitialize="ossl_hinit_$name" \
            -DFuzzerCleanup="ossl_hfree_$name" $rename \
            -c "$f" -o "$bdir/fuzz_h/$name.o" 2>>"$BUILD_LOG" \
            || warn "openssl harness $name: compile failed, skipping"
    done
}

compile_openssl_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}" variant="${5:-noasm}"

    local src="$OPENSSL" bdir="$TARGETS/openssl/build${suffix}" opts="$OPENSSL_CONFIG_BASE no-asm"
    local libs="libcrypto.a" alg
    case "$variant" in
        noasm)
            libs="libcrypto.a libssl.a"
            for alg in $OPENSSL_EXTRA_ALGS; do
                grep -q "\"$alg\"" "$src/Configure" 2>/dev/null && opts="$opts enable-$alg"
            done ;;
        asm)    bdir="$TARGETS/openssl/build_asm${suffix}"; opts="$OPENSSL_CONFIG_BASE" ;;
        master) src="$OPENSSL_MASTER"; bdir="$TARGETS/openssl/build_master${suffix}"; opts="$OPENSSL_CONFIG_BASE" ;;
    esac
    [ -f "$src/Configure" ] || return 1
    local label="openssl libcrypto ${variant}${suffix:+ ($suffix)}"

    local cov_flag cmplog_cflags=""
    cov_flag="$(cov_flag_for_cc "$cc")"
    [ "$WITH_CMPLOG" -eq 1 ] && cmplog_cflags="-fsanitize-coverage=trace-cmp"
    local cflags="$flags $cov_flag $cmplog_cflags -fPIC -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags -DFUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION"
    local version
    version="$(tr '\n' ' ' < "$src/VERSION.dat" 2>/dev/null)"
    # Own checkout only: an in-tree vendor/ would resolve the fuzzer's HEAD.
    [ -e "$src/.git" ] && version="$version $(git -C "$src" rev-parse HEAD)"
    local no_cov=""
    if [ "$variant" = noasm ] && $cc --version 2>/dev/null | grep -q clang; then
        no_cov="$OPENSSL_NO_COV"
        cflags="$cflags -fsanitize-coverage-ignorelist=$bdir/no_cov.txt"
    fi
    # OpenSSL calls through cast function pointers by design (X509V3 methods).
    if [[ "$flags" == *undefined* ]] && $cc --version 2>/dev/null | grep -q clang; then
        cflags="$cflags -fno-sanitize=function"
    fi
    local stamp="CC=$cc CFLAGS=$cflags $opts VERSION=$version NO_COV=$no_cov"

    # Up to date: same Configure command and source version, archive present.
    if [ -f "$bdir/libcrypto.a" ] && [ "$(cat "$bdir/.fuzz_stamp" 2>/dev/null)" = "$stamp" ]; then
        ok "$label (up to date)"
        return 0
    fi

    echo "Building $label (this takes a few minutes)..."
    rm -rf "${bdir:?}"
    # 4.1.0 out-of-tree + no-apps writes apps/include/ without creating it.
    mkdir -p "$bdir/apps/include"
    # shellcheck disable=SC2086
    [ -n "$no_cov" ] && printf 'src:*/%s\n' $no_cov > "$bdir/no_cov.txt"
    local rc=0
    # shellcheck disable=SC2086
    (cd "$bdir" && CC="$cc" CFLAGS="$cflags" perl "$src/Configure" $opts \
        && make -j"$(nproc)" build_generated \
        && make -j"$(nproc)" $libs) >>"$BUILD_LOG" 2>&1 || rc=$?
    [ $rc -eq 0 ] && [ "$variant" = noasm ] && { compile_openssl_harnesses "$src" "$bdir" "$cc" "$cflags" || rc=$?; }
    if [ $rc -ne 0 ]; then
        warn "$label failed"
        return 1
    fi
    printf '%s' "$stamp" > "$bdir/.fuzz_stamp"
    ok "$label"
}

# ── Build the LibreSSL and wolfSSL archives ────────────────────────
# Same rules as OpenSSL above: out of tree in $TARGETS/<lib>/build<suffix>/,
# C only (asm hides edges), no `-include $SHIM`, archives for <lib>_read.so.
LIBRESSL_CONFIG="--disable-shared --enable-static --with-pic --disable-asm --disable-tests"
# --enable-all leaves out the hash-based signatures and the old protocols.
# SM2/3/4 need the separate wolfsm tree.
WOLFSSL_CONFIG="--enable-all --disable-shared --enable-static --with-pic --disable-asm --disable-examples --disable-crypttests --disable-benchmark"
WOLFSSL_CONFIG="$WOLFSSL_CONFIG --enable-lms --enable-xmss --enable-slhdsa --enable-mldsa --enable-acert --enable-tsp --enable-quic --enable-rpk"
WOLFSSL_CONFIG="$WOLFSSL_CONFIG --enable-tlsv10 --enable-oldtls --enable-secure-renegotiation --enable-dtlscid --enable-hrrcookie"
# Fixed-shape bignum arithmetic: 40% (LibreSSL) and 70% (wolfSSL) of block
# executions over the seed corpus, the same blocks for every input.
LIBRESSL_NO_COV="src:*/crypto/bn/bn_mont.c fun:MOD_EXP_CTIME_COPY_FROM_PREBUF fun:bn_sub_words fun:fe_add fun:fe_sub fun:fe_cswap"
WOLFSSL_NO_COV="fun:_sp_mul fun:_sp_sqr fun:_sp_mont_red fun:_sp_mont_red_sub_ct_n fun:_sp_cond_copy fun:_sp_add_off fun:_sp_sub_off"
# Input must not open files, read the clock or draw entropy; LibreSSL's
# digest finals are capped, which bounds every KDF (__wrap_* in <lib>_read.c).
LIBRESSL_WRAP="-Wl,--wrap=BIO_new_file -Wl,--wrap=time -Wl,--wrap=EVP_DigestFinal_ex"
LIBRESSL_WRAP="$LIBRESSL_WRAP -Wl,--wrap=arc4random -Wl,--wrap=arc4random_buf -Wl,--wrap=arc4random_uniform"
WOLFSSL_WRAP="-Wl,--wrap=fopen -Wl,--wrap=time -Wl,--wrap=gettimeofday -Wl,--wrap=getrandom"
WOLFSSL_WRAP="$WOLFSSL_WRAP -Wl,--wrap=wc_RNG_GenerateBlock -Wl,--wrap=wc_RNG_GenerateByte"

# configure && make, stamped: build_autoconf_lib <lib> <src> <bdir>
# <configure opts> <no_cov lines> <flags> <cc> <archive> <make args>...
# Each <make args> is one make run: "-C crypto" -> make -jN -C crypto.
build_autoconf_lib() {
    local lib="$1" src="$2" bdir="$3" opts="$4" no_cov="$5" flags="$6" cc="$7" archive="$8" step
    shift 8

    local cflags
    cflags="$flags $(cov_flag_for_cc "$cc") -fPIC -O2 -w $DEBUG_CFLAGS $FRAME_POINTER"
    [ "$WITH_CMPLOG" -eq 1 ] && cflags="$cflags -fsanitize-coverage=trace-cmp"
    if $cc --version 2>/dev/null | grep -q clang; then
        cflags="$cflags -fsanitize-coverage-ignorelist=$bdir/no_cov.txt"
        # Both call through cast function pointers by design (ASN.1 methods).
        [[ "$flags" == *undefined* ]] && cflags="$cflags -fno-sanitize=function"
    fi
    local version
    version="$(cat "$src/VERSION" 2>/dev/null) $(sha256sum < "$src/configure")"
    local stamp="CC=$cc CFLAGS=$cflags $opts VERSION=$version NO_COV=$no_cov"
    if [ -f "$bdir/$archive" ] && [ "$(cat "$bdir/.fuzz_stamp" 2>/dev/null)" = "$stamp" ]; then
        ok "$lib $(basename "$bdir") (up to date)"
        return 0
    fi

    echo "Building $lib $(basename "$bdir") (this takes a few minutes)..."
    rm -rf "${bdir:?}"
    mkdir -p "$bdir"
    (set -f; printf '%s\n' $no_cov) > "$bdir/no_cov.txt"
    # shellcheck disable=SC2086
    if ! (cd "$bdir" && CC="$cc" CFLAGS="$cflags" "$src/configure" $opts) >>"$BUILD_LOG" 2>&1; then
        warn "$lib configure failed"
        return 1
    fi
    for step in "$@"; do
        # shellcheck disable=SC2086
        make -C "$bdir" -j"$(nproc)" $step >>"$BUILD_LOG" 2>&1 || { warn "$lib make $step failed"; return 1; }
    done
    printf '%s' "$stamp" > "$bdir/.fuzz_stamp"
    ok "$lib $(basename "$bdir")"
}

compile_libressl_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}"
    # crypto/modes/ loads unaligned words by design on x86.
    [[ "$flags" == *undefined* ]] && flags="$flags -fno-sanitize=alignment"
    build_autoconf_lib libressl "$LIBRESSL" "$TARGETS/libressl/build${suffix}" \
        "$LIBRESSL_CONFIG" "$LIBRESSL_NO_COV" "$flags" "$cc" ssl/.libs/libssl.a \
        "-C crypto" "-C ssl"
}

compile_wolfssl_objects() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}"
    build_autoconf_lib wolfssl "$WOLFSSL" "$TARGETS/wolfssl/build${suffix}" \
        "$WOLFSSL_CONFIG" "$WOLFSSL_NO_COV" "$flags" "$cc" src/.libs/libwolfssl.a \
        src/libwolfssl.la
}

# ── Compile fuzzgoat library object ────────────────────────────────
# Fuzzgoat is vendored as source. To avoid multiple-definition errors with
# the AFL shim (which is injected via `-include $SHIM` into the wrapper TU
# only), compile fuzzgoat.c separately without the shim and link the object.
# clang -O2 deletes fuzzgoat's planted `*NULL` load as UB ("A" payload exits
# 0); this keeps it, so all 4 planted bugs stay findable.
FUZZGOAT_CFLAGS="-fno-delete-null-pointer-checks"
compile_fuzzgoat_object() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    # return 0, not 1: every other optional-vendor guard in this script
    # does the same, and under `set -e` a non-zero return from here aborts
    # the whole build.  Callers gate on $HAS_FUZZGOAT.
    [ -f "$VENDOR/fuzzgoat/fuzzgoat.c" ] || return 0
    # The object is the only thing that instruments json_parse_ex; the
    # wrapper TU carries just the __afl_map_edge calls.  Mirror the grep
    # objects: add cov_flag here rather than trusting callers to pass it --
    # the default ASAN / No-ASAN passes invoke with empty extra_cflags and
    # the .so was silently uninstrumented (88 trace refs, 0 in json_parse_ex)
    # while its PIE sibling had 198.  Per-suffix path so one pass's object
    # cannot clobber another's before its link.
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"   # clang: trace-pc-guard; gcc: trace-pc
    $cc $flags $cov_flag -O2 $FUZZGOAT_CFLAGS $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags -I"$VENDOR/fuzzgoat" \
        -c "$VENDOR/fuzzgoat/fuzzgoat.c" -o "/tmp/fuzzgoat${suffix}.o" 2>>"$BUILD_LOG"
}

# ── Compile DVCP library object ────────────────────────────────────
# Same split as fuzzgoat: dvcp.c without the shim, linked into dvcp_read.c.
# The renames let the wrapper feed ProcessImage(filename) from memory and
# swallow its per-record printf (targets/dvcp_read.c header).
# -fno-builtin: at plain -O2 (clang 18) malloc/memcpy/free fold away and
# every record crashes as stack-overflow; with it, heap overflow, double
# free, UAF, /0 and the header over-read each report as themselves.
DVCP_CFLAGS="-Dmain=dvcp_main -Dfopen=dvcp_fopen -Dprintf=dvcp_printf -fno-builtin"
compile_dvcp_object() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    [ -f "$VENDOR/dvcp/dvcp.c" ] || return 0
    local cov_flag
    cov_flag="$(cov_flag_for_cc "$cc")"
    $cc $flags $cov_flag -O2 $DVCP_CFLAGS $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags \
        -c "$VENDOR/dvcp/dvcp.c" -o "/tmp/dvcp${suffix}.o" 2>>"$BUILD_LOG"
}

# ── Build a target ────────────────────────────────────────────────
# Should build_target add the shim's cmplog layer for these compiler flags?
# MSAN/TSAN executables stay excluded by default (the in-TU layer was never
# measured there). They are included when --sancov names a cmp mode, because
# skipping it does not fail the link: the sanitizer runtimes ship weak no-op
# __sanitizer_cov_trace_cmp*/div*/gep stubs that win, so the requested compare
# tracing is silently dead.
build_wants_cmplog() {
    [ "$WITH_CMPLOG" -eq 1 ] || return 1
    case "$1" in
        *-fsanitize=memory* | *-fsanitize=thread*) sancov_needs_cmplog "$SANCOV_MODES" ;;
        *) return 0 ;;
    esac
}

build_target() {
    local src="$1" out="$2" libs="$3" extra_flags="$4" cc="${5:-$DEFAULT_CC}" extra_cflags="${6:-}"
    if [ ! -f "$src" ]; then
        warn "Source not found: $src"
        return 1
    fi
    local cmplog_cflags="" cmplog_libs=""
    # Vendored libraries (libpng/zlib/ffmpeg) are compiled with comparison
    # tracing, so their objects reference __sanitizer_cov_trace_const_cmp*;
    # an executable link needs a provider for those (a .so link tolerates
    # undefined symbols). Mirror build_so_target. See build_wants_cmplog
    # for the MSAN/TSAN rule.
    if build_wants_cmplog "$extra_flags"; then
        cmplog_cflags="$CMPLOG_CFLAGS"
        cmplog_libs="$CMPLOG_LIBS"
    fi
    local rc=0
    # FRAME_POINTER: ctx hashing is default-on in afl_shim.c; see the header.
    local cmd="$cc $extra_flags -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $cmplog_cflags -include $SHIM -o $out $src $libs $cmplog_libs"
    # shellcheck disable=SC2086
    if target_is_current "$out" $cmd; then
        ok "$(basename "$out") (up to date)"
        record_target_md5 "$out"
        return 0
    fi
    log_cmd "$cmd"
    $cc $extra_flags -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $cmplog_cflags -include "$SHIM" \
        -o "$out" "$src" $libs $cmplog_libs 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        ok "$(basename "$out")"
        # shellcheck disable=SC2086
        record_target_stamp "$out" $cmd
        record_target_md5 "$out"
    else
        warn_failed "$(basename "$out")"
    fi
}

# ── Build a .so target ───────────────────────────────────────────
build_so_target() {
    local src="$1" out="$2" libs="$3" extra_flags="$4" cc="${5:-$DEFAULT_CC}" extra_cflags="${6:-}"
    local cmplog_cflags="" cmplog_libs=""
    if [ ! -f "$src" ]; then
        warn "Source not found: $src"
        return 1
    fi
    if [ "$WITH_CMPLOG" -eq 1 ]; then
        cmplog_cflags="$CMPLOG_CFLAGS"
        cmplog_libs="$CMPLOG_LIBS"
    fi
    # When ASAN is enabled, explicitly link libasan so it's resolved at load time.
    # clang -shared -fsanitize=address does NOT add NEEDED libasan.so.8 (unlike gcc),
    # leaving ASAN symbols unresolved and breaking ctypes.CDLL loading.
    if [[ "$extra_flags" == *-fsanitize=address* ]]; then
        libs="$libs -lasan"
    fi
    # Same problem, UBSAN flavor: clang -shared -fsanitize=undefined does not
    # pull in a runtime providing __ubsan_handle_*_abort either (confirmed:
    # ctypes.CDLL fails with "undefined symbol: __ubsan_handle_..._abort" even
    # with -static-libsan). The system libubsan.so.1 (GCC's runtime, ABI-compatible
    # with clang's UBSAN instrumentation) resolves it and still aborts correctly
    # on a real check failure (verified: SIGABRT before any further code runs).
    # Skip when ASAN is also on (combined asan+ubsan already gets a runtime via
    # libasan above; double-linking both runtimes is unnecessary).
    if [[ "$extra_flags" == *-fsanitize=undefined* && "$extra_flags" != *-fsanitize=address* ]]; then
        libs="$libs -lubsan"
    fi
    local rc=0
    # Do NOT add -fsanitize-coverage=trace-cmp to the target's own code —
    # the target wrapper (png_read.c etc.) has almost no comparisons; all
    # the interesting comparisons are in the vendored libraries which are
    # compiled separately with trace-cmp. Adding it here just adds overhead
    # for zero benefit.
    # -Bsymbolic: prevents ASAN's LD_PRELOAD from overriding the trace-cmp
    # callbacks with no-ops (ASAN ships weak stubs that shadow our shim).
    # The callbacks are also compiled hidden now, which is the stronger
    # guarantee; -Bsymbolic is kept because it costs nothing and still
    # covers the __afl_* symbols.
    local bsymbolic_flag=""
    local target_cc="$cc"
    if [ "$WITH_CMPLOG" -eq 1 ]; then
        bsymbolic_flag="-Wl,-Bsymbolic"
        if command -v clang &>/dev/null; then
            target_cc="clang"
        fi
    fi
    # FRAME_POINTER: ctx hashing is default-on in afl_shim.c; see the header.
    local cmd="$target_cc $extra_flags -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $cmplog_cflags -shared -fPIC $bsymbolic_flag -include $SHIM -o $out $src $libs $cmplog_libs"
    # shellcheck disable=SC2086
    if target_is_current "$out" $cmd; then
        ok "$(basename "$out") (up to date)"
        record_target_md5 "$out"
        return 0
    fi
    log_cmd "$cmd"
    $target_cc $extra_flags -O2 $DEBUG_CFLAGS $FRAME_POINTER $extra_cflags $cmplog_cflags -shared -fPIC $bsymbolic_flag -include "$SHIM" \
        -o "$out" "$src" $libs $cmplog_libs 2>>"$BUILD_LOG" || rc=$?
    if [ $rc -eq 0 ]; then
        ok "$(basename "$out")"
        # shellcheck disable=SC2086
        record_target_stamp "$out" $cmd
        record_target_md5 "$out"
    else
        warn_failed "$(basename "$out")"
    fi
}

# ── Build fgrep targets ──────────────────────────────────────────
# The former fuzz_regex_compile / fuzz_pattern_match / fuzz_search_pipeline
# wrappers were consolidated into fgrep_read.c modes 4/5/6 (071a67f).
build_fgrep_targets() {
    local suffix="$1" flags="$2" label="$3"
    echo "Building fgrep targets ($label)..."
    local FGREP_INC="-I$FGREP/include -I$FGREP/src"

    local out_suffix="_noasan"
    [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && out_suffix="$suffix"
    [ "$WITH_CMPLOG" -eq 0 ] && out_suffix="${out_suffix}_nocmplog"
    # fgrep_read includes fgrep .c files directly and needs -mavx2 for AVX2 intrinsics
    build_target "${TARGETS_SRC:-$TARGETS}/fgrep_read.c" "$TARGETS/fgrep_read${out_suffix}" "$FGREP_INC -lpthread" "$flags -mavx2"
}

# ── Build fgrep .so targets ─────────────────────────────────────
build_fgrep_so_targets() {
    local suffix="$1" flags="$2" label="$3"
    echo "Building fgrep .so targets ($label)..."
    local FGREP_INC="-I$FGREP/include -I$FGREP/src"

    local out_suffix="_noasan"
    [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && out_suffix="$suffix"
    [ "$WITH_CMPLOG" -eq 0 ] && out_suffix="${out_suffix}_nocmplog"
    # fgrep_read includes fgrep .c files directly — needs -mavx2 for AVX2 intrinsics
    build_so_target "${TARGETS_SRC:-$TARGETS}/fgrep_read.c" "$TARGETS/fgrep_read${out_suffix}.so" "$FGREP_INC -lpthread" "$flags -mavx2"
}

# ── Build simple targets ─────────────────────────────────────────
build_simple_targets() {
    local suffix="$1" flags="$2" label="$3" cc="${4:-$DEFAULT_CC}" extra_cflags="${5:-}"
    echo "Building simple targets ($label)..."
    local out_suffix="_noasan"
    [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && out_suffix="$suffix"
    [ "$WITH_CMPLOG" -eq 0 ] && out_suffix="${out_suffix}_nocmplog"

    local FFMPEG_LIBS="-lavformat -lavcodec -lavutil -lswresample -lm"
    local FFMPEG_INC="-I/usr/include/x86_64-linux-gnu"
    # Vendored .a files live in $FUZZ_BUILD_ROOT (after build_vendored_ffmpeg_sancov
    # promotes them there). Fall back to legacy in-tree $VENDOR/ffmpeg location.
    # The ASAN and nosan build roots are independent: the nosan tree may not exist
    # yet when this function runs for an ASAN build, so the ASAN selection must
    # not be gated behind the nosan check.
    local ffmpeg_build_root="$FUZZ_BUILD_ROOT/ffmpeg"
    local ffmpeg_asan_build_root="$FUZZ_BUILD_ROOT/ffmpeg_asan"
    local ffmpeg_root=""
    if [[ "$flags" == *-fsanitize=address* ]]; then
        if [ -f "$ffmpeg_asan_build_root/libavformat/libavformat.a" ]; then
            ffmpeg_root="$ffmpeg_asan_build_root"
        elif [ -f "$VENDOR/ffmpeg_asan/libavformat/libavformat.a" ]; then
            ffmpeg_root="$VENDOR/ffmpeg_asan"
        fi
    fi
    if [ -z "$ffmpeg_root" ]; then
        if [ -f "$ffmpeg_build_root/libavformat/libavformat.a" ]; then
            ffmpeg_root="$ffmpeg_build_root"
        elif [ -f "$VENDOR/ffmpeg/libavformat/libavformat.a" ]; then
            ffmpeg_root="$VENDOR/ffmpeg"
        fi
    fi
    if [ -n "$ffmpeg_root" ]; then
        # build_vendored_ffmpeg_sancov drops .stale here when a rebuild failed
        # and left the previous run's archives behind. Linking against them
        # produces a target that reports OK and contains the old code, which is
        # worse than not building it, so say so at the point of use.
        if [ -f "$ffmpeg_root/.stale" ]; then
            warn "$ffmpeg_root archives are from a build that later failed — targets linked against them are stale"
        fi
        FFMPEG_LIBS="$ffmpeg_root/libavformat/libavformat.a $ffmpeg_root/libavcodec/libavcodec.a $ffmpeg_root/libavutil/libavutil.a $ffmpeg_root/libswresample/libswresample.a -lm -llzma -latomic -lX11 -lz -lbz2 $(ffmpeg_extralibs "$ffmpeg_root")"
        FFMPEG_INC="-I$ffmpeg_root"
    fi

    local PNG_LIBS ZLIB_LIBS GZIP_LIBS PNG_INC ZLIB_INC
    select_png_zlib_libs

    build_target "${TARGETS_SRC:-$TARGETS}/asan_target.c" "$TARGETS/asan_target${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/antifuzz_demo.c" "$TARGETS/antifuzz_demo${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/test_target.c" "$TARGETS/test_target${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/proto_target.c" "$TARGETS/proto_target${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/bithacks_diff.c" "$TARGETS/bithacks_diff${out_suffix}" "-lm" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/gf256_inv_diff.c" "$TARGETS/gf256_inv_diff${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/ascii_validate_diff.c" "$TARGETS/ascii_validate_diff${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/p6_flags_diff.c" "$TARGETS/p6_flags_diff${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/fxt_gates.c" "$TARGETS/fxt_gates${out_suffix}" "" "$flags" "$cc" "$extra_cflags"
    build_target "${TARGETS_SRC:-$TARGETS}/png_read.c" "$TARGETS/png_read${out_suffix}" "$PNG_LIBS" "$flags" "$cc" "$extra_cflags $PNG_INC"
    build_target "${TARGETS_SRC:-$TARGETS}/zlib_read.c" "$TARGETS/zlib_read${out_suffix}" "$ZLIB_LIBS" "$flags" "$cc" "$extra_cflags $ZLIB_INC"
    build_target "${TARGETS_SRC:-$TARGETS}/gzip_read.c" "$TARGETS/gzip_read${out_suffix}" "$GZIP_LIBS" "$flags" "$cc" "$extra_cflags $ZLIB_INC"
    build_target "${TARGETS_SRC:-$TARGETS}/jpeg_read.c" "$TARGETS/jpeg_read${out_suffix}" "-ljpeg" "$flags" "$cc" "$extra_cflags"
    # ffmpeg_read is built only in versioned form — see build_ffmpeg_versions.
    # grep_read — vendored GNU Grep (tools/vendor_grep.sh extracts to
    # vendor/grep). Skipped rather than built against the system grep: the
    # target links grep's matcher engines in-process, so without the vendored
    # source there is nothing to link.
    if compile_grep_objects "$suffix" "$flags" "$cc" "$extra_cflags"; then
        build_target "${TARGETS_SRC:-$TARGETS}/grep_read.c" "$TARGETS/grep_read${out_suffix}" \
            "$(grep_objs "$suffix") $GREP_SRC/lib/libgreputils.a $GREP_PCRE_LIBS" \
            "$flags" "$cc" "$extra_cflags -include $GREP_SRC/config.h $GREP_INC $GREP_PCRE_FLAGS"
    else
        warn "grep_read${out_suffix}: vendor/grep not found, skipping (run tools/vendor_grep.sh)"
    fi
    if [ "$HAS_FUZZGOAT" -eq 1 ]; then
        compile_fuzzgoat_object "$1" "$flags" "$cc" "$extra_cflags"
        build_target "${TARGETS_SRC:-$TARGETS}/fuzzgoat_read.c" "$TARGETS/fuzzgoat_read${out_suffix}" "/tmp/fuzzgoat${1}.o -lm" "$flags" "$cc" "$extra_cflags -I$VENDOR/fuzzgoat"
    fi
    if [ "$HAS_DVCP" -eq 1 ]; then
        compile_dvcp_object "$1" "$flags" "$cc" "$extra_cflags"
        build_target "${TARGETS_SRC:-$TARGETS}/dvcp_read.c" "$TARGETS/dvcp_read${out_suffix}" "/tmp/dvcp${1}.o" "$flags" "$cc" "$extra_cflags"
    fi
}

# ── MSAN / TSAN standalone executables ─────────────────────────
# These deliberately build *executables only*, never .so targets:
#
#   MSAN reports uninitialized reads across the whole process, so every
#   piece of linked code must be MSAN-instrumented or it produces
#   false positives. A .so loaded via ctypes into an uninstrumented
#   CPython would report on Python's own allocations, making the mode
#   useless. Run through the subprocess/exec path instead.
#
#   TSAN likewise intercepts the whole runtime and does not compose with
#   being dlopen'd into an already-running interpreter.
#
# Both are clang-only (gcc's MSAN support does not exist; its TSAN is
# weaker) and both are opt-in via --msan / --tsan since they are slower
# than ASAN and only relevant to specific bug classes:
#   MSAN -> use-of-uninitialized-value (ASAN cannot see these at all)
#   TSAN -> data races (relevant for threaded targets)
#
# sanitizer.py already parses MemorySanitizer/ThreadSanitizer reports, so
# no runtime-side work is needed to consume these binaries.
build_sanitizer_targets() {
    local suffix="$1" flags="$2" label="$3"
    if ! command -v clang &>/dev/null; then
        warn "$label targets need clang — skipping"
        return 0
    fi
    echo "Building simple targets ($label)..."
    # -fno-omit-frame-pointer keeps stack traces usable in the reports that
    # sanitizer.py parses; -fPIE/-pie is required by MSAN.
    local common="$flags -fno-omit-frame-pointer -fPIE -pie"
    build_target "${TARGETS_SRC:-$TARGETS}/asan_target.c" "$TARGETS/asan_target${suffix}" "" "$common" "clang"
    build_target "${TARGETS_SRC:-$TARGETS}/antifuzz_demo.c" "$TARGETS/antifuzz_demo${suffix}" "" "$common" "clang"
    build_target "${TARGETS_SRC:-$TARGETS}/test_target.c" "$TARGETS/test_target${suffix}" "" "$common" "clang"
    build_target "${TARGETS_SRC:-$TARGETS}/proto_target.c" "$TARGETS/proto_target${suffix}" "" "$common" "clang"
    build_target "${TARGETS_SRC:-$TARGETS}/grep_read.c" "$TARGETS/grep_read${suffix}" "" "$common" "clang"
    if [ "$HAS_FUZZGOAT" -eq 1 ]; then
        compile_fuzzgoat_object "$1" "$common" "clang" "-I$VENDOR/fuzzgoat"
        build_target "${TARGETS_SRC:-$TARGETS}/fuzzgoat_read.c" "$TARGETS/fuzzgoat_read${suffix}" "/tmp/fuzzgoat${1}.o -lm" "$common" "clang" "-I$VENDOR/fuzzgoat"
    fi
    if [ "$HAS_DVCP" -eq 1 ]; then
        compile_dvcp_object "$1" "$common" "clang"
        build_target "${TARGETS_SRC:-$TARGETS}/dvcp_read.c" "$TARGETS/dvcp_read${suffix}" "/tmp/dvcp${1}.o" "$common" "clang"
    fi
    # Targets linking uninstrumented system libraries (libpng/libz/libjpeg)
    # are intentionally omitted for MSAN: without an instrumented build of
    # those libraries every call into them reports a false uninitialized
    # read. Build them with --vendor-tracecmp-style vendored sources first
    # if you need MSAN coverage there.
    if [ "$label" != "MSAN" ]; then
        local PNG_LIBS ZLIB_LIBS GZIP_LIBS PNG_INC ZLIB_INC
        select_png_zlib_libs
        build_target "${TARGETS_SRC:-$TARGETS}/png_read.c" "$TARGETS/png_read${suffix}" "$PNG_LIBS" "$common" "clang" "$PNG_INC"
        build_target "${TARGETS_SRC:-$TARGETS}/zlib_read.c" "$TARGETS/zlib_read${suffix}" "$ZLIB_LIBS" "$common" "clang" "$ZLIB_INC"
        build_target "${TARGETS_SRC:-$TARGETS}/gzip_read.c" "$TARGETS/gzip_read${suffix}" "$GZIP_LIBS" "$common" "clang" "$ZLIB_INC"
    fi
}

# ── Rebuild vendored FFmpeg with sancov coverage ───────────────
# Builds two variants:
#   suffix=""      →  $FUZZ_BUILD_ROOT/ffmpeg/libav*/        (coverage only, no ASAN)
#   suffix="_asan" →  $FUZZ_BUILD_ROOT/ffmpeg_asan/libav*/   (coverage + ASAN)
#   suffix="_ubsan" → $FUZZ_BUILD_ROOT/ffmpeg_ubsan/libav*/  (coverage + UBSAN)
# Source is copied from $FUZZ_VENDOR_ROOT/ffmpeg to a scratch dir under
# $FUZZ_BUILD_ROOT so the read-only vendoring tree is never modified.
# FFmpeg's configure needs a stub for __sanitizer_cov_trace_pc_guard
# since those symbols are provided by cmplog_shim.o at final link.
# $2 names the vendored tree: "ffmpeg" (default) or "ffmpeg-<ver>" (--top=N).
build_vendored_ffmpeg_sancov() {
    local asan_suffix="${1:-}"  # "", "_asan" or "_ubsan"
    local src_name="${2:-ffmpeg}"
    [ "$WITH_FFMPEG_SANCOV" -eq 0 ] && return 0
    local SRC_DIR="$VENDOR/$src_name"
    [ -d "$SRC_DIR" ] || return 0
    # Build dir: $FUZZ_BUILD_ROOT/<src_name>[_asan]/ — sources staged here, never in vendoring.
    local BUILD_DIR="$FUZZ_BUILD_ROOT/${src_name}${asan_suffix}"
    mkdir -p "$BUILD_DIR"
    # Stage the source. This is the only place FFmpeg is actually built;
    # the read-only $VENDOR/ffmpeg tree is never touched.
    #
    # The stage is updated in place, not recreated. `rm -rf` here meant a
    # full re-copy of ~180MB and then a from-scratch compile of the whole
    # component set on every invocation, because the .o files live in the
    # stage and were deleted along with it. cow_copy_tree merges and leaves
    # them; reflinks make the copy itself near free, and cp -a keeps source
    # mtimes, so make rebuilds only what changed upstream. Deleting extras
    # would be wrong for the same reason — the objects have no counterpart
    # in $SRC_DIR.
    local STAGE_DIR="$BUILD_DIR/src"
    mkdir -p "$STAGE_DIR"
    # Copy source WITHOUT .git (1.8GB on FFmpeg 9.0.1) and other heavy unneeded dirs.
    # FFmpeg's configure/make is in-tree, so we need a full source copy, but
    # .git/.forgejo are not required for the build. Note: tests/ and doc/ are
    # referenced by FFmpeg's top-level Makefile, so leave them in place.
    local FFMPEG_DIR="$STAGE_DIR"
    # Output dir: $BUILD_DIR/libav*/ — the static .a artifacts.
    local OUT_DIR="$BUILD_DIR"

    # Two stamps, because the two halves have different costs and
    # different triggers.
    #
    #   config stamp — configure flags and the compiler. A change here
    #     invalidates config.mak and every object built against it, so it
    #     forces reconfigure + make clean.
    #   source stamp — the vendored tree's revision and the contents of
    #     patches/. A change here needs no reconfigure: the copy brings the
    #     edited files over and make rebuilds their objects.
    #
    # The early return this replaces was commented out with "always
    # rebuild to pick up patched sources" (see git history). That reason
    # was sound and the remedy was not: rebuilding everything, always, to
    # notice a patch that usually has not changed. The source stamp
    # notices the patch directly.
    local cc_id; cc_id=$(clang --version 2>/dev/null | head -1)
    local src_stamp cfg_stamp
    # What this has to detect is "the vendored source changed since the build
    # whose stamp is on disk". The previous expression contributed a *list of
    # paths* from `find -newer`: once a file was newer than configure it was in
    # the list, and every later edit to it produced a byte-identical list. Since
    # a fresh checkout leaves nearly every file newer than configure (3412 of
    # 3417 .c files here), the list was effectively constant, `git rev-parse
    # HEAD` does not move for a dirty tree, and so editing a demuxer, building,
    # editing again and rebuilding silently reused the first build from the
    # second iteration on -- the exact failure the removed early-return was
    # guarding against, in a narrower and quieter form.
    #
    # Stat metadata instead: path + mtime + size over the whole tree. It changes
    # on every write, and dropping -newer means added and deleted files register
    # too. Hashing contents would also work and is what you would reach for
    # first, but it reads 21 MB per call (4.1s here, twice per invocation)
    # against 0.03s for the stat walk -- and metadata errs toward rebuilding
    # when nothing changed, which is the safe direction. Headers are included:
    # a header-only edit was invisible to the old expression twice over.
    src_stamp=$( { (cd "$SRC_DIR" && git rev-parse HEAD 2>/dev/null) || echo "no-git"
                   find "$SRC_DIR" \( -name '*.c' -o -name '*.h' \) \
                        -printf '%P %T@ %s\n' 2>/dev/null | sort
                   cat "$REPO_ROOT"/patches/*.patch 2>/dev/null; } | md5sum | cut -d' ' -f1)
    local stamp_file="$BUILD_DIR/.sancov_stamp"
    local prev_src="" prev_cfg=""
    if [ -f "$stamp_file" ]; then
        prev_src=$(sed -n '1p' "$stamp_file")
        prev_cfg=$(sed -n '2p' "$stamp_file")
    fi

    local label="${asan_suffix:-" (nosan)"}"
    [ "$src_name" = "ffmpeg" ] || label=" ${src_name#ffmpeg-}$label"
    echo "Building vendored FFmpeg${label} with sancov coverage..."
    # FFmpeg's configure runs a link test that does not pass through ccache
    # cleanly (configure invokes "ccache clang" as if it were a cross-compiler
    # and aborts). Use plain clang for configure; the make step that follows
    # can still use ccache via the CC= env var we set later.
    local cc="clang"
    if ! command -v clang &>/dev/null; then
        warn "clang not found — cannot rebuild FFmpeg with coverage"
        return 1
    fi
    # Create sancov stub for configure's link test
    local stub_dir="/tmp/ffcover_$$"
    mkdir -p "$stub_dir"
    cat > "$stub_dir/sancov_stub.c" << 'STUBEOF'
void __sanitizer_cov_trace_pc_guard_init(void *s, void *e) { (void)s; (void)e; }
void __sanitizer_cov_trace_pc_guard(void *g) { (void)g; }
void __sanitizer_cov_trace_cmp1(unsigned char a, unsigned char b) { (void)a; (void)b; }
void __sanitizer_cov_trace_cmp2(unsigned short a, unsigned short b) { (void)a; (void)b; }
void __sanitizer_cov_trace_cmp4(unsigned int a, unsigned int b) { (void)a; (void)b; }
void __sanitizer_cov_trace_cmp8(unsigned long long a, unsigned long long b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp1(unsigned char a, unsigned char b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp2(unsigned short a, unsigned short b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp4(unsigned int a, unsigned int b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp8(unsigned long long a, unsigned long long b) { (void)a; (void)b; }
void __sanitizer_cov_trace_switch(unsigned long long v, unsigned long long *r) { (void)v; (void)r; }
STUBEOF
    $cc -c -o "$stub_dir/sancov_stub.o" "$stub_dir/sancov_stub.c" 2>/dev/null
    ar rcs "$stub_dir/libsancov_stub.a" "$stub_dir/sancov_stub.o" 2>/dev/null
    local COV_FLAGS="-fsanitize-coverage=trace-pc-guard -fsanitize-coverage=trace-cmp${NO_JUMP_TABLES:+ $NO_JUMP_TABLES}"
    local LINK_FLAGS=""
    local EXTRA_LIBS="-lsancov_stub"
    if [ "$asan_suffix" = "_asan" ]; then
        COV_FLAGS="$ASAN_CFLAGS $COV_FLAGS"
        LINK_FLAGS="-fsanitize=address"
        EXTRA_LIBS="-lsancov_stub"
    fi
    # UBSAN must instrument FFmpeg itself, not just the ffmpeg_read.c wrapper.
    if [ "$asan_suffix" = "_ubsan" ]; then
        COV_FLAGS="$UBSAN_CFLAGS $COV_FLAGS"
        LINK_FLAGS="-fsanitize=undefined"
    fi
    # --frontier: clang source coverage instead of sancov (tools/frontier.py).
    if [ "$asan_suffix" = "_cov" ]; then
        COV_FLAGS="$PROFILE_COV_FLAGS"
        LINK_FLAGS="-fprofile-instr-generate"
    fi
    # In COV_FLAGS, not just --extra-cflags, so cfg_stamp sees it.
    # FRAME_POINTER too: every other vendored library gets it, and FFmpeg's
    # configure otherwise leaves its -O3 default (-fomit-frame-pointer on gcc
    # and clang) in charge, so CTX walks frames with junk in rbp (the shim's
    # s337m_probe note). Kept in COV_FLAGS for the same reason as above: the
    # configure stamp must see it. warn_if_frame_pointer_omitted re-checks the
    # flags configure actually wrote, because flag order decides which wins.
    COV_FLAGS="$COV_FLAGS $FRAME_POINTER $DEBUG_CFLAGS"
    local cfg_stamp
    # Every configure input goes in the stamp: installing a dev package changes
    # $FFMPEG_FEATURE_FLAGS, and a stale tree would silently keep the old set.
    cfg_stamp=$(printf '%s|%s|%s|%s|%s|%s|%s' "$COV_FLAGS" "$LINK_FLAGS" "$EXTRA_LIBS" "$cc_id" \
                       "$FFMPEG_ASM_FLAG" "$FFMPEG_FEATURE_FLAGS" "$FFMPEG_MAKE_FLAGS" \
                       | md5sum | cut -d' ' -f1)

    # Nothing changed and the archives are all there: this is the common
    # case for a repeat run, and it used to cost a 180MB re-copy plus a
    # full recompile of the component set.
    local lib have_all=1
    for lib in libavformat libavcodec libavutil libswresample; do
        [ -f "$OUT_DIR/$lib/$lib.a" ] || have_all=0
    done
    if [ "$FORCE_REBUILD" -eq 0 ] && [ "$have_all" -eq 1 ] \
       && [ "$src_stamp" = "$prev_src" ] && [ "$cfg_stamp" = "$prev_cfg" ]; then
        # The stamp is written only on a successful build, and success clears
        # .stale, so reaching here with .stale present means it outlived the
        # failure it recorded. Clear it rather than warn forever.
        rm -f "$OUT_DIR/.stale"
        ok "vendored FFmpeg${label}: up to date"
        rm -rf "$stub_dir"
        return 0
    fi

    cow_copy_tree "$SRC_DIR" "$STAGE_DIR" .git .forgejo presets

    # Only a configure-level change needs the reconfigure and the clean.
    # A source-only change (a new patch, an updated vendored tree) is
    # exactly what make is for, and cleaning first would throw away every
    # object that the change did not touch.
    local need_configure=0
    [ "$cfg_stamp" = "$prev_cfg" ] || need_configure=1
    [ -f "$FFMPEG_DIR/ffbuild/config.mak" ] || need_configure=1

    # Set CC=ccache clang in the make environment so individual file
    # compilations cache. ccache decides based on argv[0] whether to cache;
    # it works correctly with "ccache clang foo.c" but not with
    # "ccache clang -c foo.c -o foo.o" via clang's internal driver. Either
    # way, setting CC=ccache clang makes the .o compilations cacheable.
    local make_cc="clang"
    if [ "${USE_CCACHE:-1}" = "1" ] && command -v ccache &>/dev/null; then
        make_cc="ccache clang"
    fi
    local cfg_ok=1
    if [ "$need_configure" -eq 1 ]; then
        (cd "$FFMPEG_DIR" && make clean >>"$BUILD_LOG" 2>&1 || true)
        log_section "vendored FFmpeg${label}: configure"
        (cd "$FFMPEG_DIR" && CC="$make_cc" ./configure --cc="$cc" --extra-cflags="$COV_FLAGS" \
            --extra-ldflags="-L$stub_dir $LINK_FLAGS" --extra-libs="$EXTRA_LIBS" \
            --enable-static --disable-shared --disable-programs --disable-doc \
            --disable-encoders --disable-muxers --disable-devices --disable-filters \
            --disable-avdevice \
            --disable-pthreads --disable-network --disable-hwaccels --disable-cuvid \
            --disable-nvenc --disable-vaapi --disable-vdpau --disable-vulkan \
            $FFMPEG_ASM_FLAG $FFMPEG_FEATURE_FLAGS \
            >>"$BUILD_LOG" 2>&1) || cfg_ok=0
    fi
    if [ "$cfg_ok" -eq 1 ]; then
        warn_if_frame_pointer_omitted "$FFMPEG_DIR/ffbuild/config.mak" "vendored FFmpeg${label}" "$FFMPEG_MAKE_FLAGS"
        log_section "vendored FFmpeg${label}: make"
        if (cd "$FFMPEG_DIR" && make -j$(nproc) CC="$make_cc" $FFMPEG_MAKE_FLAGS -s >>"$BUILD_LOG" 2>&1); then
            # Promote the .a artifacts to the canonical build location.
            for lib in libavformat libavcodec libavutil libswresample libswscale; do
                if [ -d "$FFMPEG_DIR/$lib" ]; then
                    mkdir -p "$OUT_DIR/$lib"
                    [ -f "$FFMPEG_DIR/$lib/$lib.a" ] && cp -f "$FFMPEG_DIR/$lib/$lib.a" "$OUT_DIR/$lib/$lib.a"
                    # Headers: copy dir contents (not the dir itself).
                    if [ -d "$FFMPEG_DIR/$lib" ]; then
                        cp -rn --reflink=auto "$FFMPEG_DIR/$lib"/*.h "$OUT_DIR/$lib/" 2>/dev/null || true
                    fi
                fi
            done
            # Top-level include headers (libavformat/avformat.h, etc.) live in $FFMPEG_DIR.
            for hdr in libavformat libavcodec libavutil libswresample libswscale; do
                [ -d "$OUT_DIR/$hdr" ] || continue
                cp -rn --reflink=auto "$FFMPEG_DIR/$hdr"/*.h "$OUT_DIR/$hdr/" 2>/dev/null || true
            done
            # ffbuild/config.mak records EXTRALIBS-<lib>, which is what
            # ffmpeg_extralibs() reads to derive the link line. Without it
            # promoted here, that function's [ -f "$root/ffbuild/config.mak" ]
            # is false for every caller passing the promoted directory, the
            # derivation is skipped and the hardcoded fallback is the only path
            # ever taken -- silently, since a fallback link line looks fine.
            if [ -f "$FFMPEG_DIR/ffbuild/config.mak" ]; then
                mkdir -p "$OUT_DIR/ffbuild"
                cp -f "$FFMPEG_DIR/ffbuild/config.mak" "$OUT_DIR/ffbuild/config.mak"
            fi
            printf '%s\n%s\n' "$src_stamp" "$cfg_stamp" > "$stamp_file"
            rm -f "$OUT_DIR/.stale"
            ok "vendored FFmpeg${label} → $OUT_DIR"
        else
            # A failed rebuild leaves the previous run's archives sitting in
            # $OUT_DIR, and the link step happily used them: the console read
            # "WARN: failed: vendored FFmpeg build" followed by "OK: ffmpeg_read",
            # and the target reported OK contained the old code. Mark them so
            # the link step can say so.
            touch "$OUT_DIR/.stale" 2>/dev/null || true
            warn_failed "vendored FFmpeg${label} build"
        fi
    else
        touch "$OUT_DIR/.stale" 2>/dev/null || true
        warn_failed "vendored FFmpeg${label} configure"
    fi
    rm -rf "$stub_dir"
}

# ── Multi-version FFmpeg (tools/vendor_ffmpeg.sh --top=N) ─────────
# One executable + one .so per vendored $VENDOR/ffmpeg-<ver> tree and OPTS
# variant:  ffmpeg_read_<ver>_<OPTS>  and  ffmpeg_read_<ver>_<OPTS>.so
#
#   OPTS     libs linked                 flags                       gate
#   asan     ffmpeg-<ver>_asan/*.a       -fsanitize=address          ASAN pass
#   noasan   ffmpeg-<ver>/*.a            (coverage only)             no-ASAN pass
#   ubsan    ffmpeg-<ver>_ubsan/*.a      -fsanitize=undefined        ASAN pass
#   ng2/ng3  ffmpeg-<ver>/*.a            trace-pc + __AFL_NGRAM_K=k  --ngram
#   ijon     ffmpeg-<ver>/*.a            -DFUZZ_IJON (IJON_SET/STATE) no-ASAN pass
#
# ubsan gets its own UBSAN-built tree: on the coverage-only tree only the
# wrapper was checked, so overflows inside libav* went unreported. ng* and
# ijon reuse the coverage-only tree; asan, noasan and ubsan each cost a
# configure+make per version.
# FFMPEG_OPTS=asan,ng2 (or --ffmpeg-opts=asan,ng2) restricts the matrix; unset
# means every variant whose pass is running.
# Load one version's .so per process: two libav* copies share one symbol
# namespace. Multi-target mode runs each in its own process and SHM map,
# so one corpus exercises every version.
ffmpeg_opt_wanted() {
    [ -z "${FFMPEG_OPTS:-}" ] && return 0
    case ",$FFMPEG_OPTS," in *",$1,"*) return 0 ;; esac
    return 1
}

# $1 suffix (_asan|_noasan|_ubsan|_ng<k>)  $2 flags  [$3 cc]  [$4 extra cflags]
build_ffmpeg_versions() {
    local suffix="$1" flags="$2" cc="${3:-$DEFAULT_CC}" extra_cflags="${4:-}"
    local tree_suffix="" dir ver root libs inc
    [ "$suffix" = "_asan" ] && tree_suffix="_asan"
    [ "$suffix" = "_ubsan" ] && tree_suffix="_ubsan"
    ffmpeg_opt_wanted "${suffix#_}" || return 0
    for dir in "$VENDOR"/ffmpeg-*/; do
        [ -f "$dir/configure" ] || continue
        ver="$(basename "$dir")"
        ver="${ver#ffmpeg-}"
        build_vendored_ffmpeg_sancov "$tree_suffix" "ffmpeg-$ver"

        # Stale archives are the previous build's code: link nothing, and drop
        # the old binaries so a campaign cannot pick them up as current.
        root="$FUZZ_BUILD_ROOT/ffmpeg-${ver}${tree_suffix}"
        if [ ! -f "$root/libavformat/libavformat.a" ] || [ -f "$root/.stale" ]; then
            rm -f "$TARGETS/ffmpeg_read_${ver}${suffix}" "$TARGETS/ffmpeg_read_${ver}${suffix}.so"
            warn_failed "ffmpeg_read_${ver}${suffix}: no current archives in $root"
            continue
        fi

        libs="$root/libavformat/libavformat.a $root/libavcodec/libavcodec.a $root/libavutil/libavutil.a $root/libswresample/libswresample.a $(ffmpeg_extralibs "$root")"
        inc="-I$root${extra_cflags:+ $extra_cflags}"
        build_target "${TARGETS_SRC:-$TARGETS}/ffmpeg_read.c" "$TARGETS/ffmpeg_read_${ver}${suffix}" "$libs" "$flags" "$cc" "$inc"
        # In-process (direct_lite) an FFmpeg abort inside glibc free() leaves an arena
        # lock held and the next malloc_trim deadlocks; give the .so its own heap.
        # Sanitizer builds that own malloc (asan/msan/tsan) are refused by the shim.
        local ph_inc="$inc"
        [[ "$flags" == *-fsanitize=address* || "$flags" == *-fsanitize=memory* || "$flags" == *-fsanitize=thread* ]] \
            || ph_inc="$inc -D__AFL_PRIVATE_HEAP=1"
        build_so_target "${TARGETS_SRC:-$TARGETS}/ffmpeg_read.c" "$TARGETS/ffmpeg_read_${ver}${suffix}.so" "$libs" "$flags" "$cc" "$ph_inc"
    done
}

# The variants beyond asan/noasan, in one place so the main passes stay short.
# ubsan rides the ASAN pass (as the unversioned _ubsan targets do); ng* needs
# clang for -fsanitize-coverage=trace-pc and runs only under --ngram.
build_ffmpeg_version_ubsan() {
    command -v clang &>/dev/null || { warn "clang not found — skipping ffmpeg_read_<ver>_ubsan"; return 0; }
    build_ffmpeg_versions "_ubsan" "$UBSAN_CFLAGS" "clang"
}
# IJON_SET / IJON_STATE annotations in ffmpeg_read.c change coverage even
# without --ijon (synthetic edges; IJON_STATE moves edge ids), so they live
# in their own variant and the default builds stay annotation-free.
build_ffmpeg_version_ijon() {
    build_ffmpeg_versions "_ijon" "-DFUZZ_IJON"
}
build_ffmpeg_version_ngram() {
    [ "$WITH_NGRAM" -eq 1 ] || return 0
    command -v clang &>/dev/null || { warn "clang not found — skipping ffmpeg_read_<ver>_ng<k>"; return 0; }
    local k
    for k in 2 3; do
        build_ffmpeg_versions "_ng$k" \
            "-D__AFL_DISTANCE_MODE -D__AFL_NGRAM_K=$k -fsanitize-coverage=trace-pc" "clang"
    done
}

# ── Vendored GStreamer: coverage + ASAN parity with FFmpeg ───────
# Out-of-tree meson build; $VENDOR/gstreamer-<ver> stays read-only.
# gst_parse is disabled because it needs flex, which this target never uses.
build_vendored_gstreamer() {
    [ "$WITH_GSTREAMER" -eq 1 ] || return 0
    local variant="${1:-}" src="$GSTREAMER_SRC"
    local build_tag="noasan"; [ "$variant" = "_asan" ] && build_tag="asan"
    local BUILD_DIR="$FUZZ_BUILD_ROOT/gstreamer-$GSTREAMER_VERSION-$build_tag"
    mkdir -p "$BUILD_DIR"

    local cc="clang" cxx="clang++"
    if [ "${USE_CCACHE:-1}" = "1" ] && command -v ccache &>/dev/null; then
        cc="ccache clang"
        cxx="ccache clang++"
    fi
    local COV_FLAGS="$GSTREAMER_COV_FLAGS $FRAME_POINTER $DEBUG_CFLAGS"
    local LINK_FLAGS=""
    if [ "$variant" = "_asan" ]; then
        COV_FLAGS="$ASAN_CFLAGS $COV_FLAGS"
        LINK_FLAGS="-fsanitize=address"
    fi

    # Meson also links build-time helper executables (mklicensestables, etc.)
    # from instrumented objects. FFmpeg supplies the same stub for configure.
    local stub_dir="$BUILD_DIR/sancov_stub"
    mkdir -p "$stub_dir"
    cat > "$stub_dir/sancov_stub.c" << 'STUBEOF'
void __sanitizer_cov_trace_pc_guard_init(void *s, void *e) { (void)s; (void)e; }
void __sanitizer_cov_trace_pc_guard(void *g) { (void)g; }
void __sanitizer_cov_trace_cmp1(unsigned char a, unsigned char b) { (void)a; (void)b; }
void __sanitizer_cov_trace_cmp2(unsigned short a, unsigned short b) { (void)a; (void)b; }
void __sanitizer_cov_trace_cmp4(unsigned int a, unsigned int b) { (void)a; (void)b; }
void __sanitizer_cov_trace_cmp8(unsigned long long a, unsigned long long b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp1(unsigned char a, unsigned char b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp2(unsigned short a, unsigned short b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp4(unsigned int a, unsigned int b) { (void)a; (void)b; }
void __sanitizer_cov_trace_const_cmp8(unsigned long long a, unsigned long long b) { (void)a; (void)b; }
void __sanitizer_cov_trace_switch(unsigned long long v, unsigned long long *r) { (void)v; (void)r; }
STUBEOF
    $cc -c -o "$stub_dir/sancov_stub.o" "$stub_dir/sancov_stub.c" 2>>"$BUILD_LOG"
    ar rcs "$stub_dir/libsancov_stub.a" "$stub_dir/sancov_stub.o"
    LINK_FLAGS="-L$stub_dir -lsancov_stub $LINK_FLAGS"

    local cc_id src_stamp cfg_stamp
    cc_id=$(clang --version 2>/dev/null | head -1)
    # meson keeps the compiler from the first setup on --reconfigure. A ccache
    # wrapper added later is silent otherwise, so force a fresh setup when it changes.
    local compiler_marker="$BUILD_DIR/.compiler"
    local prev_compiler="" need_fresh=0
    [ -f "$compiler_marker" ] && prev_compiler=$(cat "$compiler_marker")
    [ -f "$BUILD_DIR/build.ninja" ] && [ "$prev_compiler" != "$cc|$cxx" ] && need_fresh=1
    src_stamp=$( { (cd "$src" && git rev-parse HEAD 2>/dev/null) || echo "no-git"
                   find "$src" \( -name '*.c' -o -name '*.h' -o -name 'meson.build' \) \
                        -printf '%P %T@ %s\n' 2>/dev/null | sort; } | md5sum | cut -d' ' -f1)
    local meson_opts=(
        --wrap-mode=nofallback --default-library=static --buildtype=debugoptimized
        -Dauto_features=disabled -Dgpl=disabled -Dtests=disabled
        -Dexamples=disabled -Ddoc=disabled -Dintrospection=disabled
        -Dgtk_doc=disabled -Dnls=disabled -Dgst-examples=disabled
        -Dgstreamer:tools=disabled -Dgstreamer:benchmarks=disabled
        -Dgstreamer:gst_parse=false -Dbase=enabled -Dgood=enabled
        -Dgst-plugins-base:app=enabled -Dgst-plugins-base:typefind=enabled
        -Dgst-plugins-base:playback=enabled -Dgst-plugins-base:audioconvert=enabled
        -Dgst-plugins-base:videoconvertscale=enabled
        -Dgst-plugins-good:isomp4=enabled -Dgst-plugins-good:matroska=enabled
        -Dgst-plugins-good:wavparse=enabled -Dgst-plugins-good:avi=enabled
        -Dgst-plugins-good:flv=enabled
        -Dgst-plugins-base:subparse=enabled -Dgst-plugins-good:id3demux=enabled
        -Dgst-plugins-good:apetag=enabled -Dgst-plugins-good:auparse=enabled
        -Dgst-plugins-good:audioparsers=enabled -Dgst-plugins-bad:videoparsers=enabled
    )
    cfg_stamp=$(printf '%s|%s|%s|%s|%s|%s' "$COV_FLAGS" "$LINK_FLAGS" "$cc_id" "$cc|$cxx" \
                       "${meson_opts[*]}" "$GSTREAMER_VERSION" | md5sum | cut -d' ' -f1)

    local stamp_file="$BUILD_DIR/.sancov_stamp"
    local prev_src="" prev_cfg=""
    if [ -f "$stamp_file" ]; then
        prev_src=$(sed -n '1p' "$stamp_file")
        prev_cfg=$(sed -n '2p' "$stamp_file")
    fi
    local have_libs=1
    find "$BUILD_DIR" -name 'libgst*.a' -print -quit | grep -q . || have_libs=0
    if [ "$FORCE_REBUILD" -eq 0 ] && [ "$have_libs" -eq 1 ] \
       && [ "$src_stamp" = "$prev_src" ] && [ "$cfg_stamp" = "$prev_cfg" ]; then
        ok "vendored GStreamer${variant}: up to date"
        return 0
    fi

    echo "Building vendored GStreamer${variant} with sancov coverage..."
    # A failed build must not leave the previous successful stamps in place.
    rm -f "$stamp_file"
    if [ "$need_fresh" -eq 1 ]; then
        rm -rf "$BUILD_DIR/meson-private" "$BUILD_DIR/meson-info" "$BUILD_DIR/build.ninja"
    fi
    local reconfig=()
    [ -f "$BUILD_DIR/build.ninja" ] && reconfig=(--reconfigure)
    log_section "vendored GStreamer${variant}: meson setup"
    if env CC="$cc" CXX="$cxx" meson setup "${reconfig[@]}" "$BUILD_DIR" "$src" \
        "${meson_opts[@]}" "-Dc_args=$COV_FLAGS" "-Dcpp_args=$COV_FLAGS" \
        "-Dc_link_args=$LINK_FLAGS" "-Dcpp_link_args=$LINK_FLAGS" >>"$BUILD_LOG" 2>&1; then
        log_section "vendored GStreamer${variant}: ninja"
        if ninja -C "$BUILD_DIR" -j "$(nproc)" >>"$BUILD_LOG" 2>&1; then
            printf '%s\n%s\n' "$src_stamp" "$cfg_stamp" > "$stamp_file"
            printf '%s' "$cc|$cxx" > "$compiler_marker"
            ok "vendored GStreamer${variant}"
            return 0
        fi
    fi
    warn_failed "vendored GStreamer${variant}: see $BUILD_LOG"
    return 1
}

# $1 variant ("" or "_asan"), $2 wrapper flags, [$3 cc], [$4 .so suffix override]
build_gstreamer_versions() {
    [ "$WITH_GSTREAMER" -eq 1 ] || return 0
    local variant="${1:-}" flags="$2" cc="${3:-$DEFAULT_CC}" suffix_override="${4:-}"
    build_vendored_gstreamer "$variant" || return 0
    local build_tag="noasan" name_suffix="_noasan"
    if [ "$variant" = "_asan" ]; then
        build_tag="asan"
        name_suffix="_asan"
    fi
    [ -n "$suffix_override" ] && name_suffix="$suffix_override"
    local BUILD_DIR="$FUZZ_BUILD_ROOT/gstreamer-$GSTREAMER_VERSION-$build_tag"
    local so="$TARGETS/gstreamer_read_${GSTREAMER_VERSION}${name_suffix}.so"

    local -a libs=()
    local lib
    while IFS= read -r lib; do libs+=("$lib"); done < <(find "$BUILD_DIR" -name 'libgst*.a' | sort)
    if [ "${#libs[@]}" -eq 0 ]; then
        rm -f "$so"
        warn_failed "gstreamer_read${name_suffix}: no current archives in $BUILD_DIR"
        return 0
    fi

    local pkg_flags pkg_libs
    pkg_flags=$(pkg-config --cflags glib-2.0 gobject-2.0 2>/dev/null || true)
    pkg_libs=$(pkg-config --libs gobject-2.0 gmodule-2.0 gio-2.0 glib-2.0 2>/dev/null || true)
    local inc="-I$GSTREAMER_SRC/subprojects/gstreamer -I$GSTREAMER_SRC/subprojects/gstreamer/libs -I$BUILD_DIR/subprojects/gstreamer $pkg_flags"
    # Private heap is refused by the shim under sanitizers (ffmpeg uses the same gate).
    if [[ "$flags" != *-fsanitize=address* && "$flags" != *-fsanitize=memory* \
          && "$flags" != *-fsanitize=thread* ]]; then
        inc="$inc -D__AFL_PRIVATE_HEAP=1"
    fi
    local link_libs="-Wl,--start-group ${libs[*]} -Wl,--end-group $pkg_libs -lm -ldl -lpthread"
    local extra="-Wl,-Bsymbolic -Wl,-z,nodelete -Wl,--export-dynamic"
    # gstreamer_read.c ledgers linked-in mutexes to release an abandoned exec's.
    extra="$extra -Wl,--wrap=g_mutex_lock -Wl,--wrap=g_mutex_trylock -Wl,--wrap=g_mutex_unlock"
    mkdir -p "$(dirname "$so")"
    build_so_target "$TARGETS_SRC/gstreamer_read.c" "$so" "$link_libs" "$extra $flags" "$cc" "$inc"
}

# IJON_SET / IJON_STATE in gstreamer_read.c change coverage even without
# --ijon, so they get their own .so on the noasan tree (as ffmpeg _ijon).
build_gstreamer_version_ijon() {
    build_gstreamer_versions "" "$GSTREAMER_COV_FLAGS -DFUZZ_IJON" "" "_ijon"
}

# ── Build simple .so targets ────────────────────────────────────
build_simple_so_targets() {
    local suffix="$1" flags="$2" label="$3" cc="${4:-$DEFAULT_CC}" extra_cflags="${5:-}"
    echo "Building simple .so targets ($label)..."
    local out_suffix="_noasan"
    [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && out_suffix="$suffix"
    [ "$WITH_CMPLOG" -eq 0 ] && out_suffix="${out_suffix}_nocmplog"

    # No-ASAN .so targets link the vendored libpng/zlib/ffmpeg archives and
    # enable call-stack-sensitive edge hashing. The context walk reaches into
    # those archives' frames at runtime, so they must carry frame pointers
    # too -- see FRAME_POINTER in the header of this file, which is applied
    # by compile_vendored_libs and by every tools/vendor_*.sh.
    #
    # The shim's ctx hashing and distance channel are default-on since the
    # afl_shim.c flip; the only thing the build must add is FRAME_POINTER on
    # every shim TU (build_so_target/build_target add it centrally), so the
    # context walk sees real callers instead of junk-or-zero frames.
    flags="$flags $FRAME_POINTER"

    # Prefer vendored static libraries when available. The vendored .a files
    # are compiled with -fsanitize-coverage=trace-pc-guard and
    # -fno-builtin-* so their comparisons remain visible to cmplog and
    # their edge coverage callbacks resolve against afl_shim.c / ASAN.
    local PNG_LIBS ZLIB_LIBS GZIP_LIBS PNG_INC ZLIB_INC
    select_png_zlib_libs

    local FFMPEG_LIBS="-lavformat -lavcodec -lavutil -lswresample -lm"
    local FFMPEG_INC="-I/usr/include/x86_64-linux-gnu"
    # Select FFmpeg build dir based on suffix. Prefer $FUZZ_BUILD_ROOT (the
    # canonical build location for the .a files), fall back to legacy
    # $VENDOR/ffmpeg in-tree vendoring.
    #   _asan → $FUZZ_BUILD_ROOT/ffmpeg_asan/ (ASAN + coverage)
    #   _ubsan / _nosan / "" → $FUZZ_BUILD_ROOT/ffmpeg/ (coverage only)
    local ffmpeg_vendor_dir="$FUZZ_BUILD_ROOT/ffmpeg"
    [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && ffmpeg_vendor_dir="$FUZZ_BUILD_ROOT/ffmpeg_asan"
    if [ ! -f "$ffmpeg_vendor_dir/libavformat/libavformat.a" ]; then
        ffmpeg_vendor_dir="$VENDOR/ffmpeg"
        [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && ffmpeg_vendor_dir="$VENDOR/ffmpeg_asan"
    fi
    local VENDOR_FFMPEG_A="$ffmpeg_vendor_dir/libavformat/libavformat.a"
    if [ -f "$VENDOR_FFMPEG_A" ]; then
        FFMPEG_LIBS="$ffmpeg_vendor_dir/libavformat/libavformat.a $ffmpeg_vendor_dir/libavcodec/libavcodec.a $ffmpeg_vendor_dir/libavutil/libavutil.a $ffmpeg_vendor_dir/libswresample/libswresample.a -lm -llzma -latomic -lX11 -lz -lbz2 $(ffmpeg_extralibs "$ffmpeg_vendor_dir")"
        FFMPEG_INC="-I$ffmpeg_vendor_dir"
        echo "  Using vendored FFmpeg static libraries ($ffmpeg_vendor_dir)"
    fi

    build_so_target "${TARGETS_SRC:-$TARGETS}/asan_target.c" "$TARGETS/asan_target${out_suffix}.so" "" "$flags" "$cc" "$extra_cflags"
    build_so_target "${TARGETS_SRC:-$TARGETS}/antifuzz_demo.c" "$TARGETS/antifuzz_demo${out_suffix}.so" "" "$flags" "$cc" "$extra_cflags"
    build_so_target "${TARGETS_SRC:-$TARGETS}/test_target.c" "$TARGETS/test_target${out_suffix}.so" "" "$flags" "$cc" "$extra_cflags"
    build_so_target "${TARGETS_SRC:-$TARGETS}/proto_target.c" "$TARGETS/proto_target${out_suffix}.so" "" "$flags" "$cc" "$extra_cflags"
    build_so_target "${TARGETS_SRC:-$TARGETS}/png_read.c" "$TARGETS/png_read${out_suffix}.so" "$PNG_LIBS" "$flags" "$cc" "$extra_cflags $PNG_INC"
    build_so_target "${TARGETS_SRC:-$TARGETS}/zlib_read.c" "$TARGETS/zlib_read${out_suffix}.so" "$ZLIB_LIBS" "$flags" "$cc" "$extra_cflags $ZLIB_INC"
    build_so_target "${TARGETS_SRC:-$TARGETS}/gzip_read.c" "$TARGETS/gzip_read${out_suffix}.so" "$GZIP_LIBS" "$flags" "$cc" "$extra_cflags $ZLIB_INC"
    build_so_target "${TARGETS_SRC:-$TARGETS}/jpeg_read.c" "$TARGETS/jpeg_read${out_suffix}.so" "-ljpeg" "$flags" "$cc" "$extra_cflags"
    build_so_target "${TARGETS_SRC:-$TARGETS}/nop_target.c" "$TARGETS/nop_target${out_suffix}.so" "" "$flags" "$cc" "$extra_cflags"
    # prng_token_read — CWE-338 demo: a weak taus88 token compared against an
    # input field. .so only: the whole point is a generator instance that
    # survives across in-process (direct_lite) iterations, which a
    # process-per-exec build cannot show. No external deps.
    build_so_target "${TARGETS_SRC:-$TARGETS}/prng_token_read.c" "$TARGETS/prng_token_read${out_suffix}.so" "" "$flags" "$cc" "$extra_cflags"
    # ffmpeg_read.so is built only in versioned form — see build_ffmpeg_versions.
    # grep_read.so — see the note on the executable build above. The
    # config.h -include has to precede the shim's, which build_so_target
    # appends after $extra_cflags; gnulib's replacement headers #error out
    # if config.h has not been seen first.
    if compile_grep_objects "$suffix" "$flags" "$cc" "$extra_cflags"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/grep_read.c" "$TARGETS/grep_read${out_suffix}.so" \
            "$(grep_objs "$suffix") $GREP_SRC/lib/libgreputils.a $GREP_PCRE_LIBS -Wl,--export-dynamic" \
            "$flags" "$cc" "$extra_cflags -include $GREP_SRC/config.h $GREP_INC $GREP_PCRE_FLAGS"
    else
        warn "grep_read${out_suffix}.so: vendor/grep not found, skipping (run tools/vendor_grep.sh)"
    fi
    if [ "$HAS_FUZZGOAT" -eq 1 ]; then
        compile_fuzzgoat_object "$1" "$flags" "$cc" "$extra_cflags"
        # fuzzgoat plants heap bugs; keep them off the host heap (sanitizers own malloc).
        local ph_flag="-D__AFL_PRIVATE_HEAP=1"
        [[ "$flags" == *-fsanitize=* ]] && ph_flag=""
        build_so_target "${TARGETS_SRC:-$TARGETS}/fuzzgoat_read.c" "$TARGETS/fuzzgoat_read${out_suffix}.so" "/tmp/fuzzgoat${1}.o -lm" "$flags" "$cc" "$extra_cflags $ph_flag -I$VENDOR/fuzzgoat"
    fi
    if [ "$HAS_DVCP" -eq 1 ]; then
        compile_dvcp_object "$1" "$flags" "$cc" "$extra_cflags"
        # Planted heap bugs: same private-heap rule as fuzzgoat above.
        local dvcp_ph="-D__AFL_PRIVATE_HEAP=1"
        [[ "$flags" == *-fsanitize=* ]] && dvcp_ph=""
        build_so_target "${TARGETS_SRC:-$TARGETS}/dvcp_read.c" "$TARGETS/dvcp_read${out_suffix}.so" "/tmp/dvcp${1}.o" "$flags" "$cc" "$extra_cflags $dvcp_ph"
    fi
}

# ── Build standalone .so targets with external deps ─────────────
build_standalone_so_targets() {
    local suffix="$1" flags="$2" label="$3" cc="${4:-$DEFAULT_CC}" extra_cflags="${5:-}"
    local out_suffix="_noasan"
    [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && out_suffix="$suffix"
    [ "$WITH_CMPLOG" -eq 0 ] && out_suffix="${out_suffix}_nocmplog"

    # tailslayer — C++ target (g++), header-only library
    if [ -f "$TARGETS/tailslayer_read.cpp" ] && [ -d "$TAILSLAYER/include" ]; then
        local cxx=g++
        if command -v g++ &>/dev/null; then
            local src="$TARGETS/tailslayer_read.cpp"
            local out="$TARGETS/tailslayer_read${out_suffix}.so"
            local inc="-I$TAILSLAYER/include"
            local cmplog_cflags="" cmplog_libs=""
            # This one is a C++ TU. The cmplog layer's memchr/strstr/strcasestr
            # interceptors use the C signatures; C++ overloads the const-ness,
            # so keep it off here rather than fight the declaration mismatch.
            # (It was already effectively separate: the old build compiled the
            # shim as its own C object precisely to dodge this.)
            local bsym_flag=""
            [ "$WITH_CMPLOG" -eq 1 ] && bsym_flag="-Wl,-Bsymbolic"
            $cxx $flags -O2 $DEBUG_CFLAGS $FRAME_POINTER -shared -fPIC $bsym_flag -include "$SHIM" $inc \
                -o "$out" "$src" $cmplog_cflags $cmplog_libs 2>/dev/null && ok "tailslayer_read${out_suffix}.so" || warn "failed: tailslayer_read${out_suffix}.so"
        fi
    elif [ -f "$TARGETS/tailslayer_read.cpp" ] && [ ! -d "$TAILSLAYER/include" ]; then
        warn "tailslayer_read${out_suffix}.so: tailslayer headers not found at $TAILSLAYER/include, skipping"
    fi

    # tailslayer_addr — address-math target with oracles (docs/FINDINGS/tailslayer).
    # The C++ TU is compiled to an object WITHOUT the shim (the shim is C only);
    # the C entry file carries it via build_so_target's -include.
    if [ -f "$TARGETS/tailslayer_addr.cpp" ] && [ -d "$TAILSLAYER/include" ] && command -v g++ &>/dev/null; then
        local ts_obj="/tmp/tailslayer_addr${suffix}.o"
        if g++ $flags -O2 $DEBUG_CFLAGS $FRAME_POINTER -std=c++17 -fPIC -I"$TAILSLAYER/include" \
                -c "$TARGETS/tailslayer_addr.cpp" -o "$ts_obj" 2>>"$BUILD_LOG"; then
            build_so_target "$TARGETS/tailslayer_addr_entry.c" "$TARGETS/tailslayer_addr${out_suffix}.so" "$ts_obj -lstdc++ -lpthread -Wl,--export-dynamic" "$flags"
        else
            warn "failed: tailslayer_addr${out_suffix}.so"
        fi
    fi

    # lz4_read — vendored LZ4 (tools/vendor_lz4.sh extracts to vendor/lz4).
    # The library objects are compiled here with the same sanitizer flags as
    # the wrapper, so ASAN variants instrument the decoder itself rather than
    # just the wrapper around it. They are built WITHOUT `-include $SHIM`:
    # that flag applies to every .c on a command line, so compiling the
    # vendored sources alongside lz4_read.c would emit __afl_map_shm /
    # __afl_area / __afl_guarded_call into all five objects and fail the
    # link with multiple-definition errors (Hard Rule 8).
    local LZ4_OBJS="/tmp/lz4$suffix.o /tmp/lz4frame$suffix.o /tmp/lz4hc$suffix.o /tmp/xxhash$suffix.o"
    local LZ4_INC="-I$LZ4/lib -DXXH_NAMESPACE=LZ4_"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/lz4_read.c" ]; then
        :  # target source absent — nothing to build
    elif compile_lz4_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/lz4_read.c" "$TARGETS/lz4_read${out_suffix}.so" "$LZ4_OBJS -Wl,--export-dynamic -lpthread" "$flags $LZ4_INC"
    else
        warn "lz4_read${out_suffix}.so: vendor/lz4 not found, skipping (run tools/vendor_lz4.sh)"
    fi

    # libbase64_read — vendored libbase64 (tools/vendor_libbase64.sh extracts
    # to vendor/libbase64). Differential: every SIMD codec this CPU supports
    # against the plain codec, so a bug in the lane-wise shuffle code shows up
    # as a mismatch, not only as a segfault. Same object discipline as
    # lz4_read: library objects compiled separately, without -include $SHIM,
    # one object per codec with its own -m flag and a generated config.h.
    local LIBBASE64_INC="-I$LIBBASE64/include"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/libbase64_read.c" ]; then
        :  # target source absent — nothing to build
    elif compile_libbase64_objects "$suffix" "$flags" "$DEFAULT_CC" "$extra_cflags"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/libbase64_read.c" "$TARGETS/libbase64_read${out_suffix}.so" "$(libbase64_objs "$suffix") -Wl,--export-dynamic" "$flags $LIBBASE64_INC -DBASE64_STATIC_DEFINE"
    else
        warn "libbase64_read${out_suffix}.so: vendor/libbase64 not found, skipping (run tools/vendor_libbase64.sh)"
    fi

    # secp256k1_read — vendored libsecp256k1 (tools/vendor_secp256k1.sh
    # extracts to vendor/secp256k1). Same object discipline as lz4_read
    # above: library objects are compiled separately, without -include $SHIM.
    # The no-sanitizer pass writes _noasan.so.
    local SECP256K1_OBJS="/tmp/secp256k1${suffix}.o /tmp/precomputed_ecmult${suffix}.o /tmp/precomputed_ecmult_gen${suffix}.o"
    local SECP256K1_INC="-I$SECP256K1/src -I$SECP256K1/include"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/secp256k1_read.c" ]; then
        :  # target source absent — nothing to build
    elif [ "$suffix" = "_nosan" ]; then
        # Always compile fresh _nosan objects with coverage.
        if compile_secp256k1_objects "$suffix" "$flags" "$DEFAULT_CC"; then
            build_so_target "${TARGETS_SRC:-$TARGETS}/secp256k1_read.c" "$TARGETS/secp256k1_read${out_suffix}.so" "$SECP256K1_OBJS -Wl,--export-dynamic" "$flags $SECP256K1_INC"
        else
            warn "secp256k1_read${out_suffix}.so: compile failed, skipping"
        fi
    elif compile_secp256k1_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/secp256k1_read.c" "$TARGETS/secp256k1_read${out_suffix}.so" "$SECP256K1_OBJS -Wl,--export-dynamic" "$flags $SECP256K1_INC"
    else
        warn "secp256k1_read${out_suffix}.so: vendor/secp256k1 not found, skipping (run tools/vendor_secp256k1.sh)"
    fi

    # ecdsa_nonce_oracle — ECDSA nonce recovery checked against the library
    # verifier, the signer's nonce hygiene and synthesized signatures. Shares
    # the vendored libsecp256k1 objects above; compiled separately so the
    # target still builds when secp256k1_read.c is absent.
    if [ -f "${TARGETS_SRC:-$TARGETS}/ecdsa_nonce_oracle.c" ]; then
        if compile_secp256k1_objects "$suffix" "$flags" "$DEFAULT_CC"; then
            build_so_target "${TARGETS_SRC:-$TARGETS}/ecdsa_nonce_oracle.c" "$TARGETS/ecdsa_nonce_oracle${out_suffix}.so" "$SECP256K1_OBJS -Wl,--export-dynamic" "$flags $SECP256K1_INC"
        else
            warn "ecdsa_nonce_oracle${out_suffix}.so: vendor/secp256k1 not found, skipping (run tools/vendor_secp256k1.sh)"
        fi
    fi

    # ec_pubkey_diff — brainflayer's precomputed-table pubkey derivation vs
    # the reference libsecp256k1 (tools/vendor_brainflayer.sh -> vendor/
    # brainflayer). Same object discipline as secp256k1_read: the fast path,
    # mmap helper and reference library are compiled separately, without the
    # shim. The no-sanitizer pass writes _noasan.so.
    local BF_EC_OBJS="/tmp/bf_ec_pubkey_fast${suffix}.o /tmp/bf_mmapf${suffix}.o /tmp/bf_secp256k1${suffix}.o"
    local BF_EC_INC="-I$BRAINFLAYER"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/ec_pubkey_diff.c" ]; then
        :  # target source absent — nothing to build
    elif [ "$suffix" = "_nosan" ]; then
        if compile_brainflayer_ec_objects "$suffix" "$flags" "$DEFAULT_CC"; then
            build_so_target "${TARGETS_SRC:-$TARGETS}/ec_pubkey_diff.c" "$TARGETS/ec_pubkey_diff${out_suffix}.so" "$BF_EC_OBJS -Wl,--export-dynamic" "$flags $BF_EC_INC"
        else
            warn "ec_pubkey_diff${out_suffix}.so: compile failed, skipping"
        fi
    elif compile_brainflayer_ec_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/ec_pubkey_diff.c" "$TARGETS/ec_pubkey_diff${out_suffix}.so" "$BF_EC_OBJS -Wl,--export-dynamic" "$flags $BF_EC_INC"
    else
        warn "ec_pubkey_diff${out_suffix}.so: vendor/brainflayer not found, skipping (run tools/vendor_brainflayer.sh)"
    fi

    # hash_simd_diff — brainflayer's wide-SIMD SHA-256/RIPEMD-160 vs their
    # scalar (OpenSSL / scalar) references. Same object discipline. -lcrypto
    # for the OpenSSL scalar SHA-256 reference side.
    local BF_HASH_OBJS="/tmp/bf_sha256_pub${suffix}.o /tmp/bf_ripemd160_256${suffix}.o"
    local BF_HASH_INC="-I$BRAINFLAYER"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/hash_simd_diff.c" ]; then
        :  # target source absent — nothing to build
    elif [ "$suffix" = "_nosan" ]; then
        if compile_brainflayer_hash_objects "$suffix" "$flags" "$DEFAULT_CC"; then
            build_so_target "${TARGETS_SRC:-$TARGETS}/hash_simd_diff.c" "$TARGETS/hash_simd_diff${out_suffix}.so" "$BF_HASH_OBJS -lcrypto -Wl,--export-dynamic" "$flags $BF_HASH_INC"
        else
            warn "hash_simd_diff${out_suffix}.so: compile failed, skipping"
        fi
    elif compile_brainflayer_hash_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/hash_simd_diff.c" "$TARGETS/hash_simd_diff${out_suffix}.so" "$BF_HASH_OBJS -lcrypto -Wl,--export-dynamic" "$flags $BF_HASH_INC"
    else
        warn "hash_simd_diff${out_suffix}.so: vendor/brainflayer not found, skipping (run tools/vendor_brainflayer.sh)"
    fi

    # brainflayer_read — brainflayer's sliced bloom filter vs an independent
    # slice reference, scalar vs AVX2 lookups. Same object discipline.
    local BF_BLOOM_OBJS="/tmp/bf_bloom${suffix}.o /tmp/bf_mmapf${suffix}.o"
    local BF_BLOOM_INC="-I$BRAINFLAYER"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/brainflayer_read.c" ]; then
        :  # target source absent — nothing to build
    elif [ "$suffix" = "_nosan" ]; then
        if compile_brainflayer_bloom_objects "$suffix" "$flags" "$DEFAULT_CC"; then
            build_so_target "${TARGETS_SRC:-$TARGETS}/brainflayer_read.c" "$TARGETS/brainflayer_read${out_suffix}.so" "$BF_BLOOM_OBJS -lm -Wl,--export-dynamic" "$flags $BF_BLOOM_INC"
        else
            warn "brainflayer_read${out_suffix}.so: compile failed, skipping"
        fi
    elif compile_brainflayer_bloom_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/brainflayer_read.c" "$TARGETS/brainflayer_read${out_suffix}.so" "$BF_BLOOM_OBJS -lm -Wl,--export-dynamic" "$flags $BF_BLOOM_INC"
    else
        warn "brainflayer_read${out_suffix}.so: vendor/brainflayer not found, skipping (run tools/vendor_brainflayer.sh)"
    fi

    # krakken_diff — every Krakken-2048 implementation the challenge ships,
    # against each other: scalar, AVX2, AVX2+AES-NI (renamed krakken_v3_*),
    # khash's streaming framing (#included by the harness), and an
    # independent chunked absorber in the harness. Same object discipline.
    # -pthread for the pthread_once round-constant init in the library
    # objects; the -Wno-unused-* pair is for krakken.h, which hands every
    # includer a static S-box table and a static inline lookup the harness
    # never calls.
    local KRAKKEN_OBJS="/tmp/krakken${suffix}.o /tmp/krakken_multi${suffix}.o /tmp/krakken_v3${suffix}.o"
    local KRAKKEN_INC="-I$KRAKKEN -Wno-unused-function -Wno-unused-const-variable"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/krakken_diff.c" ]; then
        :  # target source absent — nothing to build
    elif [ ! -f "$KRAKKEN/krakken.c" ]; then
        warn "krakken_diff${out_suffix}.so: vendor/krakken not found, skipping (run tools/vendor_krakken.sh)"
    elif compile_krakken_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/krakken_diff.c" "$TARGETS/krakken_diff${out_suffix}.so" "$KRAKKEN_OBJS -pthread -Wl,--export-dynamic" "$flags $KRAKKEN_INC"
    else
        warn "krakken_diff${out_suffix}.so: compile failed, skipping"
    fi

    # sqlite_read — vendored SQLite amalgamation (tools/vendor_sqlite.sh
    # extracts to vendor/sqlite). Same object discipline as lz4_read and
    # secp256k1_read above: sqlite3.c is compiled separately, without
    # -include $SHIM. The no-sanitizer pass writes _noasan.so.
    local SQLITE_OBJS="/tmp/sqlite3${suffix}.o"
    # -lm: sqlite's math functions; -lpthread even at THREADSAFE=0 because
    # the shim's own machinery links against it.
    local SQLITE_LIBS="$SQLITE_OBJS -lm -lpthread -Wl,--export-dynamic"
    local SQLITE_INC="-I$SQLITE $SQLITE_DEFINES"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/sqlite_read.c" ]; then
        :  # target source absent — nothing to build
    elif [ ! -f "$SQLITE/sqlite3.c" ]; then
        warn "sqlite_read${out_suffix}.so: vendor/sqlite not found, skipping (run tools/vendor_sqlite.sh)"
    elif compile_sqlite_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        if [ "$suffix" = "_nosan" ]; then
            build_so_target "${TARGETS_SRC:-$TARGETS}/sqlite_read.c" "$TARGETS/sqlite_read${out_suffix}.so" "$SQLITE_LIBS" "$flags $SQLITE_INC"
        else
            build_so_target "${TARGETS_SRC:-$TARGETS}/sqlite_read.c" "$TARGETS/sqlite_read${out_suffix}.so" "$SQLITE_LIBS" "$flags $SQLITE_INC"
        fi
    else
        warn "sqlite_read${out_suffix}.so: amalgamation failed to compile, skipping"
    fi

    # openssl_read — vendored OpenSSL (tools/vendor_openssl.sh extracts to
    # vendor/openssl). libcrypto.a built out of tree, without -include $SHIM.
    # Generated headers (x509.h, ...) live in the build tree: it goes first.
    local OPENSSL_BDIR="$TARGETS/openssl/build${suffix}"
    local OPENSSL_INC="-I$OPENSSL_BDIR/include -I$OPENSSL/include"
    local OPENSSL_LIBS="$OPENSSL_BDIR/fuzz_h/*.o $OPENSSL_BDIR/libssl.a $OPENSSL_BDIR/libcrypto.a $OPENSSL_WRAP -lpthread -Wl,--export-dynamic"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/openssl_read.c" ]; then
        :  # target source absent — nothing to build
    elif [ ! -f "$OPENSSL/Configure" ]; then
        warn "openssl_read${out_suffix}.so: vendor/openssl not found, skipping (run tools/vendor_openssl.sh)"
    elif compile_openssl_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/openssl_read.c" "$TARGETS/openssl_read${out_suffix}.so" "$OPENSSL_LIBS" "$flags $OPENSSL_INC"
    else
        warn "openssl_read${out_suffix}.so: libcrypto failed to build, skipping"
    fi

    # libressl_read — vendored LibreSSL, libcrypto and libssl only.
    local LIBRESSL_BDIR="$TARGETS/libressl/build${suffix}"
    local LIBRESSL_LIBS="$LIBRESSL_BDIR/ssl/.libs/libssl.a $LIBRESSL_BDIR/crypto/.libs/libcrypto.a $LIBRESSL_WRAP -lpthread -Wl,--export-dynamic"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/libressl_read.c" ]; then
        :  # target source absent — nothing to build
    elif [ ! -f "$LIBRESSL/configure" ]; then
        warn "libressl_read${out_suffix}.so: vendor/libressl not found, skipping (run tools/vendor_libressl.sh)"
    elif compile_libressl_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/libressl_read.c" "$TARGETS/libressl_read${out_suffix}.so" "$LIBRESSL_LIBS" "$flags -I$LIBRESSL/include"
    else
        warn "libressl_read${out_suffix}.so: library failed to build, skipping"
    fi

    # wolfssl_read — vendored wolfSSL. options.h is generated: build tree first.
    local WOLFSSL_BDIR="$TARGETS/wolfssl/build${suffix}"
    local WOLFSSL_LIBS="$WOLFSSL_BDIR/src/.libs/libwolfssl.a $WOLFSSL_WRAP -lm -lpthread -Wl,--export-dynamic"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/wolfssl_read.c" ]; then
        :  # target source absent — nothing to build
    elif [ ! -f "$WOLFSSL/configure" ]; then
        warn "wolfssl_read${out_suffix}.so: vendor/wolfssl not found, skipping (run tools/vendor_wolfssl.sh)"
    elif compile_wolfssl_objects "$suffix" "$flags" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/wolfssl_read.c" "$TARGETS/wolfssl_read${out_suffix}.so" "$WOLFSSL_LIBS" "$flags -I$WOLFSSL_BDIR -I$WOLFSSL"
    else
        warn "wolfssl_read${out_suffix}.so: library failed to build, skipping"
    fi

    # openssl_b64_diff — AVX2 vs scalar base64 encoder, same vendored tree.
    # Links the asm libcrypto: encode.c's AVX2 dispatch needs asm on.
    local OPENSSL_ASM_BDIR="$TARGETS/openssl/build_asm${suffix}"
    local OPENSSL_ASM_INC="-I$OPENSSL_ASM_BDIR/include -I$OPENSSL/include"
    local OPENSSL_ASM_LIBS="$OPENSSL_ASM_BDIR/libcrypto.a -lpthread -Wl,--export-dynamic"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/openssl_b64_diff.c" ]; then
        :  # target source absent — nothing to build
    elif [ ! -f "$OPENSSL/Configure" ]; then
        warn "openssl_b64_diff${out_suffix}.so: vendor/openssl not found, skipping (run tools/vendor_openssl.sh)"
    elif compile_openssl_objects "$suffix" "$flags" "$DEFAULT_CC" "" asm; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/openssl_b64_diff.c" "$TARGETS/openssl_b64_diff${out_suffix}.so" "$OPENSSL_ASM_LIBS" "$flags $OPENSSL_ASM_INC"
    else
        warn "openssl_b64_diff${out_suffix}.so: asm libcrypto failed to build, skipping"
    fi

    # openssl_b64_diff_master — same source against OpenSSL master, whose
    # AVX2 decoder (dec_b64_avx2.c) is not in any release yet.
    local OPENSSL_MASTER_BDIR="$TARGETS/openssl/build_master${suffix}"
    local OPENSSL_MASTER_INC="-I$OPENSSL_MASTER_BDIR/include -I$OPENSSL_MASTER/include"
    local OPENSSL_MASTER_LIBS="$OPENSSL_MASTER_BDIR/libcrypto.a -lpthread -Wl,--export-dynamic"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/openssl_b64_diff.c" ] || [ ! -f "$OPENSSL_MASTER/Configure" ]; then
        :  # optional: vendored only with tools/vendor_openssl.sh --version=master
    elif compile_openssl_objects "$suffix" "$flags" "$DEFAULT_CC" "" master; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/openssl_b64_diff.c" "$TARGETS/openssl_b64_diff_master${out_suffix}.so" "$OPENSSL_MASTER_LIBS" "$flags $OPENSSL_MASTER_INC"
    else
        warn "openssl_b64_diff_master${out_suffix}.so: master libcrypto failed to build, skipping"
    fi
}

# ── Compile vendored libraries with sancov instrumentation ───────
compile_vendored_libs() {
    local cc="$1" scov_flag="$2" suffix="$3"
    echo "Compiling vendored libraries ($cc ${scov_flag:-no-sancov})..."

    # Keep comparison calls visible to cmplog even at -O2.
    local no_builtin_cmp="$NOBUILTIN_CMP"

    # zlib
    if [ -d "$VENDOR/zlib" ]; then
        (cd "$VENDOR/zlib" && CC=$cc CFLAGS="-O2 $DEBUG_CFLAGS -fPIC ${scov_flag} ${no_builtin_cmp} ${FRAME_POINTER}" \
            ./configure --static 2>/dev/null && make -j$(nproc) 2>/dev/null) && \
            ok "zlib (vendored)" || warn "zlib (vendored) failed"
    else
        warn "vendored zlib not found at $VENDOR/zlib"
    fi

    # libpng (depends on zlib)
    if [ -d "$VENDOR/libpng" ] && [ -d "$VENDOR/zlib" ]; then
        (cd "$VENDOR/libpng" && CC=$cc \
            CPPFLAGS="-I../zlib" \
            CFLAGS="-O2 $DEBUG_CFLAGS -fPIC ${scov_flag} ${no_builtin_cmp} ${FRAME_POINTER} -I../zlib" \
            LDFLAGS="-L../zlib" \
            ./configure --with-pkgconfig=no 2>/dev/null && make -j$(nproc) 2>/dev/null) && \
            ok "libpng (vendored)" || warn "libpng (vendored) failed"
    else
        warn "vendored libpng not found or zlib missing"
    fi

    # libjpeg-turbo
    if [ -d "$VENDOR/libjpeg-turbo" ]; then
        (cd "$VENDOR/libjpeg-turbo" && \
            cmake -DCMAKE_C_COMPILER=$cc \
                  -DCMAKE_C_FLAGS="-O2 $DEBUG_CFLAGS -fPIC ${scov_flag} ${no_builtin_cmp} ${FRAME_POINTER}" \
                  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
                  -G "Unix Makefiles" . 2>/dev/null && \
            make -j$(nproc) 2>/dev/null) && \
            ok "libjpeg-turbo (vendored)" || warn "libjpeg-turbo (vendored) failed"
    else
        warn "vendored libjpeg-turbo not found"
    fi
}

# IJON_MAX / IJON_SET in sqlite_read.c change coverage even without --ijon,
# so they get their own .so on the noasan tree (as ffmpeg/gstreamer _ijon).
build_sqlite_ijon() {
    local SQLITE_OBJS="/tmp/sqlite3_ijon.o"
    local SQLITE_INC="-I$SQLITE $SQLITE_DEFINES"
    if [ ! -f "${TARGETS_SRC:-$TARGETS}/sqlite_read.c" ]; then
        :  # target source absent — nothing to build
    elif [ ! -f "$SQLITE/sqlite3.c" ]; then
        warn "sqlite_read_ijon.so: vendor/sqlite not found, skipping (run tools/vendor_sqlite.sh)"
    elif compile_sqlite_objects "_ijon" "" "$DEFAULT_CC"; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/sqlite_read.c" "$TARGETS/sqlite_read_ijon.so" \
            "$SQLITE_OBJS -lm -lpthread -Wl,--export-dynamic" "-DFUZZ_IJON $SQLITE_INC"
    else
        warn "sqlite_read_ijon.so: amalgamation failed to compile, skipping"
    fi
}

# ── Build .so targets with vendored libraries ────────────────────
build_vendored_so_targets() {
    local suffix="$1" flags="$2" label="$3" cc="${4:-$DEFAULT_CC}" extra_cflags="${5:-}"
    echo "Building vendored .so targets ($label)..."
    local out_suffix="_noasan"
    [[ "$suffix" == _asan* || "$suffix" == _ubsan* ]] && out_suffix="$suffix"
    [ "$WITH_CMPLOG" -eq 0 ] && out_suffix="${out_suffix}_nocmplog"

    local ZLIB_OBJS=""
    local ZLIB_INC=""
    local PNG_OBJS=""
    local PNG_INC=""
    local JPEG_OBJS=""
    local JPEG_INC=""

    # Link against the built static archives (libz.a / libpng16.a), not a
    # glob of loose *.o files. `make all` in these trees also builds test/
    # tool binaries (pngtest.c, zlib's test/example.c, minigzip.c, ...)
    # whose .o files sit in the same directory and each define their own
    # main() -- glob every *.o and the final link fails with "multiple
    # definition of main" against the fuzz target wrapper's own main().
    # The .a archive is exactly the library's object subset with none of
    # that, including the ones nested under mips/intel/powerpc/ that a
    # flat top-level glob would miss entirely anyway.
    if [ -d "$VENDOR/zlib" ]; then
        [ -f "$VENDOR/zlib/libz.a" ] && ZLIB_OBJS="$VENDOR/zlib/libz.a"
        ZLIB_INC="-I$VENDOR/zlib"
    fi
    if [ -d "$VENDOR/libpng" ]; then
        [ -f "$VENDOR/libpng/.libs/libpng16.a" ] && PNG_OBJS="$VENDOR/libpng/.libs/libpng16.a"
        PNG_INC="-I$VENDOR/libpng -I$VENDOR/libpng/scripts"
    fi
    if [ -d "$VENDOR/libjpeg-turbo" ]; then
        JPEG_OBJS=$(ls "$VENDOR/libjpeg-turbo"/*.o 2>/dev/null | tr '\n' ' ')
        JPEG_INC="-I$VENDOR/libjpeg-turbo"
    fi

    # png_read.so — vendored libpng + zlib
    if [ -n "$PNG_OBJS" ] && [ -n "$ZLIB_OBJS" ]; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/png_read.c" "$TARGETS/png_read${out_suffix}_scov.so" \
            "$PNG_OBJS $ZLIB_OBJS -lm -lpthread" "$flags" "$cc" "$extra_cflags $PNG_INC $ZLIB_INC"
    else
        warn "png_read${out_suffix}_scov.so: vendored objects missing, skipping"
    fi

    # zlib_read.so — vendored zlib
    if [ -n "$ZLIB_OBJS" ]; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/zlib_read.c" "$TARGETS/zlib_read${out_suffix}_scov.so" \
            "$ZLIB_OBJS -lm" "$flags" "$cc" "$extra_cflags $ZLIB_INC"
    else
        warn "zlib_read${out_suffix}_scov.so: vendored zlib objects missing, skipping"
    fi

    # gzip_read.so — vendored zlib
    if [ -n "$ZLIB_OBJS" ]; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/gzip_read.c" "$TARGETS/gzip_read${out_suffix}_scov.so" \
            "$ZLIB_OBJS -lm" "$flags" "$cc" "$extra_cflags $ZLIB_INC"
    else
        warn "gzip_read${out_suffix}_scov.so: vendored zlib objects missing, skipping"
    fi

    # jpeg_read.so — vendored libjpeg-turbo
    if [ -n "$JPEG_OBJS" ]; then
        build_so_target "${TARGETS_SRC:-$TARGETS}/jpeg_read.c" "$TARGETS/jpeg_read${out_suffix}_scov.so" \
            "$JPEG_OBJS -lm -lpthread" "$flags" "$cc" "$extra_cflags $JPEG_INC"
    else
        warn "jpeg_read${out_suffix}_scov.so: vendored libjpeg-turbo objects missing, skipping"
    fi
}

# ── Verify AFL symbols ───────────────────────────────────────────
verify_afl() {
    echo "Verifying AFL symbols..."
    local count=0 fail_count=0
    # Every ELF in the build root: a fixed name list fell behind the
    # _noasan / _asan.so / _ubsan.so outputs and checked 8 of ~60 targets.
    # ffmpeg_read_* is summarised separately below.
    for f in "$TARGETS"/*; do
        [ -f "$f" ] || continue
        [[ "$(basename "$f")" == ffmpeg_read_* ]] && continue
        [ "$(head -c4 "$f" 2>/dev/null | od -An -tx1 | tr -d ' \n')" = "7f454c46" ] || continue
        local n=$(nm "$f" 2>/dev/null | grep -c __afl || true)
        if [ "$n" -gt 0 ]; then
            count=$((count + 1))
        else
            warn "$(basename "$f"): no AFL symbols"
            fail_count=$((fail_count + 1))
        fi
    done
    ok "$count targets with AFL symbols"
    if [ "$fail_count" -gt 0 ]; then
        warn "$fail_count targets without AFL symbols"
    fi

    # ffmpeg_read only ever exists in its versioned form now —
    # ffmpeg_read_<version>_<OPTS>[.so] — so it is checked by glob rather
    # than by a fixed name in the list above.
    local ffn=0 fffail=0
    for f in "$TARGETS"/ffmpeg_read_*; do
        [ -f "$f" ] || continue
        [[ "$f" == *.log || "$f" == *.cmd ]] && continue
        local n=$(nm "$f" 2>/dev/null | grep -c __afl || true)
        if [ "$n" -gt 0 ]; then
            ffn=$((ffn + 1))
        else
            warn "$(basename "$f"): no AFL symbols"
            fffail=$((fffail + 1))
        fi
    done
    [ "$ffn" -gt 0 ] && ok "$ffn versioned ffmpeg_read targets with AFL symbols"
    if [ "$fffail" -gt 0 ]; then
        warn "$fffail versioned ffmpeg_read targets without AFL symbols"
    fi
}

# ── Verify fuzz_shm_run in .so targets ──────────────────────────
verify_shm_run() {
    echo "Verifying fuzz_shm_run in .so targets..."
    local ok_count=0
    local fail_count=0
    for f in "$TARGETS"/*.so; do
        [ -f "$f" ] || continue
        if nm "$f" 2>/dev/null | grep -q "fuzz_shm_run"; then
            ok_count=$((ok_count + 1))
        else
            warn "$(basename "$f"): missing fuzz_shm_run"
            fail_count=$((fail_count + 1))
        fi
    done
    ok "$ok_count .so targets with fuzz_shm_run"
    if [ "$fail_count" -gt 0 ]; then
        warn "$fail_count .so targets missing fuzz_shm_run"
    fi
}

# ── Verify compiler-inserted edge coverage in .so targets ──────
#
# verify_afl only checks that the shim's __afl_* symbols are present, and they
# always are: the shim is -include'd into every target. It says nothing about
# whether the compiler inserted any CALLS to them. A .so carrying the shim but
# built without -fsanitize-coverage records zero edges, and the fuzzer prints
# "AFL instrumentation: detected" and then `shm: 0` for the whole campaign.
# Check the thing that actually produces edges.
verify_sancov() {
    [ "$WITH_CLANG_SCOV" -eq 0 ] && [ "$WITH_GCC_SCOV" -eq 0 ] && return 0
    echo "Verifying sancov instrumentation in .so targets..."
    local ok_count=0
    local fail_count=0
    for f in "$TARGETS"/*.so; do
        [ -f "$f" ] || continue
        nm "$f" 2>/dev/null | grep -q "fuzz_shm_run" || continue
        # Look for the __sancov_guards SECTION, not for __sanitizer_cov_*
        # symbols. The symbols are the shim's own callback definitions and are
        # present either way -- measured: an uninstrumented .so and an
        # instrumented one both report 12 of them to nm. Only the guard
        # section is emitted by -fsanitize-coverage=trace-pc-guard, and it is
        # the array the instrumented call sites index into. --sancov builds
        # carry __sancov_cntrs / __sancov_bools instead (inline modes).
        # gcc's trace-pc leaves no section, only calls to the shim callback. The
        # shim excludes its own code from instrumentation under gcc, so any call
        # means the target itself was instrumented.
        if readelf -S "$f" 2>/dev/null | grep -qE "__sancov_(guards|cntrs|bools)" ||
            { [ "$WITH_GCC_SCOV" -eq 1 ] &&
              objdump -d "$f" 2>/dev/null | grep -qE "call.*<__sanitizer_cov_trace_pc(@plt)?>"; }; then
            ok_count=$((ok_count + 1))
        else
            warn "$(basename "$f"): no __sancov_{guards,cntrs,bools} — in-process modes record ZERO edges"
            fail_count=$((fail_count + 1))
        fi
    done
    ok "$ok_count .so targets with compiler-inserted edge coverage"
    if [ "$fail_count" -gt 0 ]; then
        warn "$fail_count .so targets carry fuzz_shm_run but no edge instrumentation"
    fi
}

# ── Verify cmplog symbols in .so targets ───────────────────────
verify_cmplog() {
    [ "$WITH_CMPLOG" -eq 0 ] && return 0
    echo "Verifying cmplog symbols in .so targets..."
    local ok_count=0
    local fail_count=0
    for f in "$TARGETS"/*.so; do
        [ -f "$f" ] || continue
        if nm "$f" 2>/dev/null | grep -q "__cmplog_reset"; then
            ok_count=$((ok_count + 1))
        else
            warn "$(basename "$f"): missing __cmplog_reset"
            fail_count=$((fail_count + 1))
        fi
    done
    ok "$ok_count .so targets with cmplog"
    if [ "$fail_count" -gt 0 ]; then
        warn "$fail_count .so targets missing cmplog"
    fi
}

# ── Verify vendored trace-cmp caller/implementation resolution ──
# Checks that vendored libraries (zlib, libpng) have trace-cmp
# callers (U __sanitizer_cov_trace_cmp*), and that the final .so
# has those callers resolved (no U trace_cmp, only T definitions
# from cmplog_shim.o) with -Bsymbolic preventing ASAN override.
verify_vendor_tracecmp() {
    [ "$WITH_CMPLOG" -eq 0 ] && return 0
    # Only run when vendored .a files exist
    local ZLIB_A="$VENDOR/zlib/libz.a"
    local LIBPNG_A="$VENDOR/libpng/.libs/libpng16.a"
    [ -f "$ZLIB_A" ] || [ -f "$LIBPNG_A" ] || return 0

    echo "Verifying vendored trace-cmp resolution..."

    # ── Vendor static libs: count U trace_cmp callers ──────────────
    local vendor_zlib_callers=0 vendor_png_callers=0
    if [ -f "$ZLIB_A" ]; then
        vendor_zlib_callers=$(nm "$ZLIB_A" 2>/dev/null | grep -c 'U.*trace_cmp' || true)
        ok "vendor/zlib: $vendor_zlib_callers trace-cmp callers (U)"
    fi
    if [ -f "$LIBPNG_A" ]; then
        vendor_png_callers=$(nm "$LIBPNG_A" 2>/dev/null | grep -c 'U.*trace_cmp' || true)
        ok "vendor/libpng: $vendor_png_callers trace-cmp callers (U)"
    fi
    local total_vendor_callers=$((vendor_zlib_callers + vendor_png_callers))

    # ── Final .so: check resolution + -Bsymbolic ──────────────────
    local resolved_ok=0 resolved_fail=0 bsymbolic_ok=0 bsymbolic_fail=0
    local total_implementations=0 total_so_callers=0
    for f in "$TARGETS"/*.so; do
        [ -f "$f" ] || continue
        local impl_count=$(nm "$f" 2>/dev/null | grep -cE '[Tt].*trace_cmp' || true)
        local undef_count=$(nm "$f" 2>/dev/null | grep -c 'U.*trace_cmp' || true)
        total_implementations=$((total_implementations + impl_count))
        total_so_callers=$((total_so_callers + undef_count))

        if [ "$undef_count" -eq 0 ] && [ "$impl_count" -gt 0 ]; then
            resolved_ok=$((resolved_ok + 1))
        elif [ "$impl_count" -eq 0 ]; then
            warn "$(basename "$f"): no trace-cmp implementations (T)"
            resolved_fail=$((resolved_fail + 1))
        else
            warn "$(basename "$f"): $undef_count unresolved trace-cmp callers (U)"
            resolved_fail=$((resolved_fail + 1))
        fi

        if readelf -d "$f" 2>/dev/null | grep -q 'SYMBOLIC'; then
            bsymbolic_ok=$((bsymbolic_ok + 1))
        else
            warn "$(basename "$f"): missing -Bsymbolic (ASAN may override trace-cmp)"
            bsymbolic_fail=$((bsymbolic_fail + 1))
        fi
    done

    local total_tested=$((resolved_ok + resolved_fail))
    if [ "$total_vendor_callers" -gt 0 ]; then
        echo "  Vendor callers: $total_vendor_callers | .so implems: $total_implementations | .so unresolved: $total_so_callers"
    fi
    ok "$resolved_ok/$total_tested .so targets: trace-cmp fully resolved"
    if [ "$bsymbolic_fail" -eq 0 ]; then
        ok "$bsymbolic_ok/$total_tested .so targets: -Bsymbolic present"
    else
        warn "$bsymbolic_fail .so targets missing -Bsymbolic"
    fi
}

# ── Build AFLGo distance .so targets ──────────────────────────────
# Compiles the target wrapper with -fsanitize-coverage=trace-pc +
# -D__AFL_DISTANCE_MODE so the shim accumulates per-block distances
# into the SHM tail.  The cmplog shim is linked in (like the default
# .so builds) so `--cmplog` keeps the fuzzer in direct_lite mode
# instead of falling back to the persistent loader, where the tail is
# not streamed.  Builds ASAN and no-ASAN variants following the repo's
# ── SAND sanitizer executables (--sand) ──────────────────────────
# ASAN without coverage or cmplog, for fuzzer-tool fuzz --sand-target. The
# shim stays: it is the forkserver client. Any other ASAN/MSAN executable
# works too, only slower.
build_sand_targets() {
    if ! command -v clang &>/dev/null; then
        warn "clang not found — --sand requires clang"
        return 0
    fi
    echo "Building SAND executables (_sand)..."
    [ "$HAS_FUZZGOAT" -eq 1 ] && build_sand_target fuzzgoat \
        "$VENDOR/fuzzgoat/fuzzgoat.c" "$FUZZGOAT_CFLAGS -I$VENDOR/fuzzgoat" "-lm" "-I$VENDOR/fuzzgoat"
    [ "$HAS_DVCP" -eq 1 ] && build_sand_target dvcp "$VENDOR/dvcp/dvcp.c" "$DVCP_CFLAGS" "" ""
    return 0
}

# $1 name  $2 library source  $3 library cflags  $4 libs  $5 wrapper cflags
build_sand_target() {
    local name="$1" lib_src="$2" cflags="$3" libs="$4" wrap="$5" obj="/tmp/$1_sand.o"
    local WITH_CMPLOG=0  # build_target reads it: no compare tracing here
    # shellcheck disable=SC2086
    if ! clang $ASAN_CFLAGS -O2 $cflags $DEBUG_CFLAGS -c "$lib_src" -o "$obj" 2>>"$BUILD_LOG"; then
        warn_failed "${name}_read_sand"
        return 0
    fi
    build_target "${TARGETS_SRC:-$TARGETS}/${name}_read.c" "$TARGETS/${name}_read_sand" \
        "$obj $libs" "$ASAN_CFLAGS" "clang" "$wrap"
}

# ── Frontier coverage executables (--frontier) ───────────────────
# clang source-based coverage over wrapper *and* library sources, for
# tools/frontier.py (branch conditions taken one way only). fuzzgoat -O0;
# FFmpeg keeps configure's -O. frontier_stub.c replaces the AFL shim.
build_frontier_targets() {
    [ "$WITH_FRONTIER" -eq 0 ] && return 0
    if ! command -v clang &>/dev/null; then
        warn "clang not found — --frontier requires clang"
        return 1
    fi
    echo "Building frontier coverage executables (_cov)..."
    [ "$HAS_FUZZGOAT" -eq 1 ] && frontier_link "$TARGETS/fuzzgoat_read_cov" "fuzzgoat_read.c" \
        "$VENDOR/fuzzgoat/fuzzgoat.c -I$VENDOR/fuzzgoat -lm" "-O0"
    build_frontier_libpng
    build_frontier_ffmpeg
}

# png_read_cov: libpng core sources compiled straight into the exe (no
# configure in the read-only vendor tree); the prebuilt pnglibconf.h goes to
# the build root. zlib stays the system one: only libpng is measured.
LIBPNG_CORE="png pngerror pngget pngmem pngpread pngread pngrio pngrtran pngrutil pngset pngtrans pngwio pngwrite pngwtran pngwutil"
build_frontier_libpng() {
    local src="$VENDOR/libpng" conf="$FUZZ_BUILD_ROOT/libpng_cov"
    [ -f "$src/png.c" ] || { warn "libpng not vendored — skipping png_read_cov (tools/vendor_libpng.sh)"; return 0; }
    mkdir -p "$conf"
    cp -f "$src/scripts/pnglibconf.h.prebuilt" "$conf/pnglibconf.h"
    local f srcs=""
    for f in $LIBPNG_CORE; do srcs="$srcs $src/$f.c"; done
    frontier_link "$TARGETS/png_read_cov" "png_read.c" "-I$conf -I$src $srcs -lz -lm" "-O0"
}

# $1 out  $2 wrapper source (targets/)  $3 library sources/archives and flags  $4 opt level
frontier_link() {
    local out="$1" src="${TARGETS_SRC:-$TARGETS}/$2" libs="$3" opt="$4"
    # shellcheck disable=SC2086
    if clang $opt $DEBUG_CFLAGS $PROFILE_COV_FLAGS -o "$out" "$src" "$REPO_ROOT/tools/lib/frontier_stub.c" \
        $libs 2>>"$BUILD_LOG"; then
        ok "$(basename "$out")"
    else
        warn "failed: $(basename "$out") (see $BUILD_LOG)"
    fi
}

# One ffmpeg_read_<ver>_cov per vendored version, against its own _cov archives
# (configure + make with source coverage).
build_frontier_ffmpeg() {
    ffmpeg_opt_wanted "cov" || return 0
    local dir ver root
    for dir in "$VENDOR"/ffmpeg-*/; do
        [ -f "$dir/configure" ] || continue
        ver="$(basename "$dir")"
        ver="${ver#ffmpeg-}"
        build_vendored_ffmpeg_sancov "_cov" "ffmpeg-$ver"

        root="$FUZZ_BUILD_ROOT/ffmpeg-${ver}_cov"
        if [ ! -f "$root/libavformat/libavformat.a" ] || [ -f "$root/.stale" ]; then
            rm -f "$TARGETS/ffmpeg_read_${ver}_cov"
            warn_failed "ffmpeg_read_${ver}_cov: no current archives in $root"
            continue
        fi
        frontier_link "$TARGETS/ffmpeg_read_${ver}_cov" "ffmpeg_read.c" \
            "-I$root $root/libavformat/libavformat.a $root/libavcodec/libavcodec.a $root/libavutil/libavutil.a $root/libswresample/libswresample.a $(ffmpeg_extralibs "$root")" "-O1"
    done
}

# suffix convention (no suffix = no-ASAN, _asan = ASAN).
# NOTE: vendored libraries keep their default trace-pc-guard
# instrumentation, so distance is measured on the wrapper's own blocks
# only; rebuild the vendor libs with trace-pc to extend distance into
# library code.
build_distance_so_targets() {
    [ "$WITH_DISTANCE" -eq 0 ] && return 0
    if ! command -v clang &>/dev/null; then
        warn "clang not found — --distance requires clang"
        return 1
    fi
    echo "Building distance .so targets (trace-pc + AFLGo channel + cmplog)..."
    for variant in "nosan:-O2" "asan:-O2 $ASAN_CFLAGS -lasan"; do
        local label="${variant%%:*}"
        local extra_flags="${variant#*:}"
        local out_suffix="_dist"
        [ "$label" = "asan" ] && out_suffix="_dist_asan"
        for spec in "png_read:-lpng -lz" "zlib_read:-lz" "gzip_read:-lz" "jpeg_read:-ljpeg" "test_target:" "proto_target:"; do
            local name="${spec%%:*}"
            local libs="${spec#*:}"
            [ -f "${TARGETS_SRC:-$TARGETS}/$name.c" ] || continue
            local cmplog_cflags=""
            local cmplog_libs=""
            if [ "$WITH_CMPLOG" -eq 1 ]; then
                cmplog_cflags="$CMPLOG_CFLAGS"
                cmplog_libs="$CMPLOG_LIBS"
            fi
            clang $extra_flags $DEBUG_CFLAGS $FRAME_POINTER -D__AFL_DISTANCE_MODE -fsanitize-coverage=trace-pc \
                $cmplog_cflags -shared -fPIC -Wl,-Bsymbolic -include "$SHIM" \
                -o "$TARGETS/${name}${out_suffix}.so" "${TARGETS_SRC:-$TARGETS}/$name.c" \
                $libs $cmplog_libs 2>/dev/null || true  # missing lib: warned below, not fatal
            if [ -f "$TARGETS/${name}${out_suffix}.so" ]; then
                ok "${name}${out_suffix}.so ($label)"
            else
                warn "failed: ${name}${out_suffix}.so ($label)"
            fi
        done

        # fuzzgoat: the library object gets trace-pc too (no shim), or the
        # K-Scheduler node table covers only the wrapper.
        [ "$HAS_FUZZGOAT" -eq 1 ] || continue
        local fg_obj="/tmp/fuzzgoat${out_suffix}.o"
        clang ${extra_flags/-lasan/} $DEBUG_CFLAGS $FRAME_POINTER -fsanitize-coverage=trace-pc -fPIC \
            -I"$VENDOR/fuzzgoat" -c "$VENDOR/fuzzgoat/fuzzgoat.c" -o "$fg_obj" 2>>"$BUILD_LOG" || true
        clang $extra_flags $DEBUG_CFLAGS $FRAME_POINTER -D__AFL_DISTANCE_MODE -fsanitize-coverage=trace-pc \
            -shared -fPIC -Wl,-Bsymbolic -include "$SHIM" -I"$VENDOR/fuzzgoat" \
            -o "$TARGETS/fuzzgoat_read${out_suffix}.so" "${TARGETS_SRC:-$TARGETS}/fuzzgoat_read.c" \
            "$fg_obj" -lm 2>>"$BUILD_LOG" || true
        if [ -f "$TARGETS/fuzzgoat_read${out_suffix}.so" ]; then
            ok "fuzzgoat_read${out_suffix}.so ($label)"
        else
            warn "failed: fuzzgoat_read${out_suffix}.so ($label)"
        fi
    done
}

# ── Build n-gram .so flavors (_ng2 / _ng3) for every target ────────
# trace-pc wrapper + -D__AFL_NGRAM_K={2,3} + the AFLGo channel.
# Vendored libraries for png_read are rebuilt with trace-pc so library
# blocks emit __sanitizer_cov_trace_pc too — the K-Scheduler node table
# must cover library code or the horizon graph sees only the wrapper,
# which makes any centrality comparison a measurement of the harness.
# NOTE: rebuilds vendor/<lib> in place, clobbering artifacts of earlier
# vendor passes — same last-wins behaviour as --vendor-tracecmp. Run
# this pass last if you need both flavors' libs.
build_ngram_so_targets() {
    [ "$WITH_NGRAM" -eq 0 ] && return 0
    if ! command -v clang &>/dev/null; then
        warn "clang not found — --ngram requires clang"
        return 1
    fi
    echo "Building n-gram .so flavors (trace-pc + __AFL_NGRAM_K + AFLGo channel)..."

    # Helper: build one ngram-flavor .so
    build_ngram_flavor() {
        local src="$1" out="$2" libs="$3" flags="$4" cc="${5:-$DEFAULT_CC}" extra_cflags="${6:-}" k="${7:-2}"
        if [ ! -f "$src" ]; then
            warn "Source not found: $src"
            return 1
        fi
        local cmplog_cflags="" cmplog_libs=""
        if [ "$WITH_CMPLOG" -eq 1 ]; then
            cmplog_cflags="$CMPLOG_CFLAGS"
            cmplog_libs="$CMPLOG_LIBS"
        fi
        local bsymbolic_flag=""
        [ "$WITH_CMPLOG" -eq 1 ] && bsymbolic_flag="-Wl,-Bsymbolic"
        local rc=0
        $cc $flags -O2 $DEBUG_CFLAGS $FRAME_POINTER -D__AFL_DISTANCE_MODE -D__AFL_NGRAM_K=${k} \
            -fsanitize-coverage=trace-pc $extra_cflags $cmplog_cflags -shared -fPIC $bsymbolic_flag -include "$SHIM" \
            -o "$out" "$src" $libs $cmplog_libs 2>>"$BUILD_LOG" || rc=$?
        if [ $rc -eq 0 ]; then
            ok "$(basename "$out")"
            record_target_md5 "$out"
        else
            warn "failed: $(basename "$out")"
        fi
    }

    # png_read needs its vendored libs rebuilt with trace-pc so the K-Scheduler
    # sees edges inside libpng/zlib, not just the wrapper.
    local NG_VENDOR_LIBS="-lpng -lz -lm"
    local NG_VENDOR_INC=""
    if [ -f "$VENDOR_LIBPNG_DIR/configure" ] && [ -f "$VENDOR_ZLIB_DIR/configure" ]; then
        echo "  Rebuilding vendored libpng+zlib with trace-pc..."
        (cd "$VENDOR_ZLIB_DIR" && \
            make -s clean >/dev/null 2>&1; \
            CC=clang CFLAGS="-O2 $DEBUG_CFLAGS -fPIC $FRAME_POINTER -fsanitize-coverage=trace-pc" \
            ./configure --static 2>/dev/null && \
            make -j$(nproc) -s 2>/dev/null) && \
            ok "vendor/zlib (trace-pc)" || warn "vendor/zlib build failed"
        (cd "$VENDOR_LIBPNG_DIR" && \
            make -s clean >/dev/null 2>&1; \
            CC=clang CPPFLAGS="-I../zlib" \
            CFLAGS="-O2 $DEBUG_CFLAGS -fPIC $FRAME_POINTER -fsanitize-coverage=trace-pc -I../zlib" \
            LDFLAGS="-L../zlib" \
            ./configure --enable-shared=no --quiet 2>/dev/null && \
            make -j$(nproc) -s 2>/dev/null) && \
            ok "vendor/libpng (trace-pc)" || warn "vendor/libpng build failed"
        local PNG_A="$VENDOR_LIBPNG_DIR/.libs/libpng16.a"
        local Z_A="$VENDOR_ZLIB_DIR/libz.a"
        if [ -f "$PNG_A" ] && [ -f "$Z_A" ]; then
            NG_VENDOR_LIBS="$PNG_A $Z_A -lm"
            NG_VENDOR_INC="-I$VENDOR_LIBPNG_DIR -I$VENDOR_ZLIB_DIR"
        else
            warn "vendor .a missing after rebuild — system libpng/zlib fallback gives wrapper-only node coverage"
        fi
    else
        warn "vendor sources missing (run tools/vendor_libpng.sh) — system libpng/zlib fallback gives wrapper-only node coverage"
    fi

    for k in 2 3; do
        # png_read (special vendored handling)
        local cmplog_cflags="" cmplog_libs=""
        if [ "$WITH_CMPLOG" -eq 1 ]; then
            cmplog_cflags="$CMPLOG_CFLAGS"
            cmplog_libs="$CMPLOG_LIBS"
        fi
        clang -O2 $DEBUG_CFLAGS $FRAME_POINTER -D__AFL_DISTANCE_MODE -D__AFL_NGRAM_K=$k \
            -fsanitize-coverage=trace-pc $cmplog_cflags \
            -shared -fPIC -Wl,-Bsymbolic -include "$SHIM" \
            -o "$TARGETS/png_read_ng${k}.so" "${TARGETS_SRC:-$TARGETS}/png_read.c" \
            $NG_VENDOR_LIBS $NG_VENDOR_INC $cmplog_libs 2>/dev/null
        if [ -f "$TARGETS/png_read_ng${k}.so" ]; then
            ok "png_read_ng${k}.so"
        else
            warn "failed: png_read_ng${k}.so"
        fi

        # Simple .so targets without vendored libs
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/asan_target.c" "$TARGETS/asan_target_ng${k}.so" "" "" "" "" "$k"
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/antifuzz_demo.c" "$TARGETS/antifuzz_demo_ng${k}.so" "" "" "" "" "$k"
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/test_target.c" "$TARGETS/test_target_ng${k}.so" "" "" "" "" "$k"
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/proto_target.c" "$TARGETS/proto_target_ng${k}.so" "" "" "" "" "$k"
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/nop_target.c" "$TARGETS/nop_target_ng${k}.so" "" "" "" "" "$k"
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/grep_read.c" "$TARGETS/grep_read_ng${k}.so" "" "" "" "" "$k"

        # fuzzgoat_read
        if [ "$HAS_FUZZGOAT" -eq 1 ]; then
            compile_fuzzgoat_object "" "" "$DEFAULT_CC" ""
            build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/fuzzgoat_read.c" "$TARGETS/fuzzgoat_read_ng${k}.so" "/tmp/fuzzgoat.o -lm" "" "$DEFAULT_CC" "-I$VENDOR/fuzzgoat" "$k"
        fi

        # zlib_read / gzip_read (prefer vendored zlib, fall back to system -lz)
        local ZLIB_NG_LIBS="-lz"
        local ZLIB_NG_INC=""
        if [ -f "$VENDOR/zlib/libz.a" ]; then
            ZLIB_NG_LIBS="$VENDOR/zlib/libz.a -lm"
            ZLIB_NG_INC="-I$VENDOR/zlib"
        fi
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/zlib_read.c" "$TARGETS/zlib_read_ng${k}.so" "$ZLIB_NG_LIBS" "" "$DEFAULT_CC" "$ZLIB_NG_INC" "$k"
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/gzip_read.c" "$TARGETS/gzip_read_ng${k}.so" "$ZLIB_NG_LIBS" "" "$DEFAULT_CC" "$ZLIB_NG_INC" "$k"

        # jpeg_read
        local JPEG_NG_LIBS="-ljpeg"
        local JPEG_NG_INC=""
        if [ -d "$VENDOR/libjpeg-turbo" ]; then
            local JPEG_OBJS
            JPEG_OBJS=$(ls "$VENDOR/libjpeg-turbo"/*.o 2>/dev/null | tr '\n' ' ')
            if [ -n "$JPEG_OBJS" ]; then
                JPEG_NG_LIBS="$JPEG_OBJS -lm -lpthread"
                JPEG_NG_INC="-I$VENDOR/libjpeg-turbo"
            fi
        fi
        build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/jpeg_read.c" "$TARGETS/jpeg_read_ng${k}.so" "$JPEG_NG_LIBS" "" "$DEFAULT_CC" "$JPEG_NG_INC" "$k"

        # ffmpeg_read ng flavors are built only in versioned form — see
        # build_ffmpeg_version_ngram, which runs separately at the end of Main.

        # Standalone .so targets
        # tailsayer_read (C++)
        if [ -f "$TARGETS/tailsayer_read.cpp" ] && [ -d "$TAILSLAYER/include" ]; then
            local TAILSLAYER_INC="-I$TAILSLAYER/include"
            build_ngram_flavor "$TARGETS/tailsayer_read.cpp" "$TARGETS/tailsayer_read_ng${k}.so" "" "" "g++" "$TAILSLAYER_INC" "$k"
        fi

        # lz4_read
        local LZ4_OBJS="/tmp/lz4${k}.o /tmp/lz4frame${k}.o /tmp/lz4hc${k}.o /tmp/xxhash${k}.o"
        local LZ4_INC="-I$LZ4/lib -DXXH_NAMESPACE=LZ4_"
        if compile_lz4_objects "$k" "" "$DEFAULT_CC"; then
            build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/lz4_read.c" "$TARGETS/lz4_read_ng${k}.so" "$LZ4_OBJS -Wl,--export-dynamic -lpthread" "" "$DEFAULT_CC" "$LZ4_INC" "$k"
        else
            warn "lz4_read_ng${k}.so: vendor/lz4 not found, skipping (run tools/vendor_lz4.sh)"
        fi

        # secp256k1_read
        local SECP256K1_OBJS="/tmp/secp256k1${k}.o /tmp/precomputed_ecmult${k}.o /tmp/precomputed_ecmult_gen${k}.o"
        local SECP256K1_INC="-I$SECP256K1/src -I$SECP256K1/include"
        if compile_secp256k1_objects "$k" "" "$DEFAULT_CC"; then
            build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/secp256k1_read.c" "$TARGETS/secp256k1_read_ng${k}.so" "$SECP256K1_OBJS -Wl,--export-dynamic" "" "$DEFAULT_CC" "$SECP256K1_INC" "$k"
        else
            warn "secp256k1_read_ng${k}.so: vendor/secp256k1 not found, skipping (run tools/vendor_secp256k1.sh)"
        fi

        # sqlite_read
        local SQLITE_OBJS="/tmp/sqlite3${k}.o"
        local SQLITE_LIBS="$SQLITE_OBJS -lm -lpthread -Wl,--export-dynamic"
        local SQLITE_INC="-I$SQLITE $SQLITE_DEFINES"
        if [ -f "$SQLITE/sqlite3.c" ] && compile_sqlite_objects "$k" "" "$DEFAULT_CC"; then
            build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/sqlite_read.c" "$TARGETS/sqlite_read_ng${k}.so" "$SQLITE_LIBS" "" "$DEFAULT_CC" "$SQLITE_INC" "$k"
        else
            warn "sqlite_read_ng${k}.so: vendor/sqlite not found, skipping (run tools/vendor_sqlite.sh)"
        fi

        # fgrep_read
        if [ "$HAS_FGREP" -eq 1 ]; then
            local FGREP_INC="-I$FGREP/include -I$FGREP/src"
            build_ngram_flavor "${TARGETS_SRC:-$TARGETS}/fgrep_read.c" "$TARGETS/fgrep_read_ng${k}.so" "$FGREP_INC -lpthread" "-mavx2" "$DEFAULT_CC" "" "$k"
        fi
    done
}

# ── Vendored trace-cmp: rebuild libpng+zlib with trace-cmp, then link targets ─
VENDOR_ZLIB_DIR="$VENDOR/zlib"
VENDOR_LIBPNG_DIR="$VENDOR/libpng"

build_vendored_tracecmp_targets() {
    [ "$WITH_VENDOR_TRACECMP" -eq 0 ] && return 0

    local CC="clang"
    if ! command -v clang &>/dev/null; then
        warn "clang not found — --vendor-tracecmp requires clang"
        return 1
    fi
    # trace-div/trace-gep feed the shim's layer-3 single-operand records
    # (divisors, GEP indices). They are modifiers, not levels: alone in a
    # -fsanitize-coverage= flag clang emits no call sites for them, so they
    # ride along with trace-pc-guard rather than standing on their own.
    build_vcmp_pass
    local TRACE_FLAGS
    TRACE_FLAGS=$(sancov_trace_flags)
    # Caller-context edge hashing is default-on inside afl_shim.c, which only
    # the target TUs include; the libs here never see the define. What the
    # whole linked chain DOES need is frame pointers: the context walk
    # dereferences the caller's saved-frame-pointer slot at runtime (see
    # afl_shim.c), so every TU under these targets carries FRAME_POINTER.
    local CTX_FLAGS="$FRAME_POINTER"
    local ASAN_FLAGS=""
    for arg in "$@"; do
        [ "$arg" = "--asan" ] && ASAN_FLAGS="$ASAN_CFLAGS"
    done

    echo "Building vendored trace-cmp targets ($CC)..."
    local VENDOR_OK=0

    # ── zlib ────────────────────────────────────────────────────────
    if [ -f "$VENDOR_ZLIB_DIR/configure" ]; then
        # Configure plain, build the library alone with trace-cmp: configure's
        # probes and zlib's test programs link without the sancov callbacks,
        # so traced flags fail them (configure then drops vsnprintf/strerror).
        echo "  [1/3] Compiling vendor/zlib with trace-cmp..."
        (cd "$VENDOR_ZLIB_DIR" && \
            CC=clang CFLAGS="-O2 -fPIC" ./configure --static 2>/dev/null && \
            make -j$(nproc) -s CFLAGS="-O2 $DEBUG_CFLAGS -fPIC $CTX_FLAGS $TRACE_FLAGS" libz.a 2>/dev/null) && \
            ok "vendor/zlib (trace-cmp)" || warn "vendor/zlib build failed"
    else
        warn "vendor/zlib not found — skipping"
        VENDOR_OK=1
    fi

    # ── libpng ──────────────────────────────────────────────────────
    if [ -f "$VENDOR_LIBPNG_DIR/configure" ]; then
        echo "  [2/3] Compiling vendor/libpng with trace-cmp..."
        # Same split as zlib. The -lz probe links the traced libz.a, so it
        # fails on the callbacks: answer it from the autoconf cache.
        (cd "$VENDOR_LIBPNG_DIR" && \
            ac_cv_lib_z_zlibVersion=yes CC=clang CPPFLAGS="-I../zlib" \
            CFLAGS="-O2 -fPIC -I../zlib" LDFLAGS="-L../zlib" \
            ./configure --enable-shared=no --quiet 2>/dev/null && \
            make -j$(nproc) -s CFLAGS="-O2 $DEBUG_CFLAGS -fPIC $CTX_FLAGS $TRACE_FLAGS -I../zlib" \
                libpng16.la 2>/dev/null) && \
            ok "vendor/libpng (trace-cmp)" || warn "vendor/libpng build failed"
    else
        warn "vendor/libpng not found — skipping"
        VENDOR_OK=1
    fi

    # Verify vendor .a files exist
    local ZLIB_A="$VENDOR_ZLIB_DIR/libz.a"
    local LIBPNG_A="$VENDOR_LIBPNG_DIR/.libs/libpng16.a"
    if [ ! -f "$ZLIB_A" ] || [ ! -f "$LIBPNG_A" ]; then
        warn "Vendor .a files missing (zlib: $(test -f "$ZLIB_A" && echo ok || echo missing), libpng: $(test -f "$LIBPNG_A" && echo ok || echo missing))"
        return 1
    fi

    # Verify trace-cmp callbacks in vendor objects
    local ZLIB_TC=$(nm "$ZLIB_A" 2>/dev/null | grep -c 'U.*trace_cmp' || echo 0)
    local LIBPNG_TC=$(nm "$LIBPNG_A" 2>/dev/null | grep -c 'U.*trace_cmp' || echo 0)
    echo "  Vendor trace-cmp callbacks: zlib=${ZLIB_TC}, libpng=${LIBPNG_TC}"

    # ── Build .so targets ───────────────────────────────────────────
    echo "  [3/3] Linking targets against vendored trace-cmp libs..."

    local LIBS="-lm"
    local VENDOR_LIBS="$LIBPNG_A $ZLIB_A $LIBS"
    local VENDOR_INC="-I$VENDOR_LIBPNG_DIR -I$VENDOR_ZLIB_DIR"
    local OUT_SUFFIX="_tracecmp"
    local ALL_FLAGS="$CTX_FLAGS $TRACE_FLAGS $ASAN_FLAGS"

    # png_read. -D__AFL_CMPLOG=1 is required, not decorative: COMPCOV level 2
    # (__AFL_COMPCOV_LEVEL=2, byte-level folding of the target's own comparisons
    # into the edge map) and the trace-cmp callbacks the vendored libpng/zlib
    # objects call both live in the shim's cmplog layer. Without the define the
    # shim compiles neither, the .so builds and loads, and COMPCOV level 2 is a
    # silent no-op. -Wl,-Bsymbolic binds the shim's strong callbacks inside this
    # .so so a preloaded or sancov-runtime stub cannot interpose them (same link
    # line as the hand-built COMPCOV A/B). $CMPLOG_LIBS is the -ldl its dlsym needs.
    if [ -f "${TARGETS_SRC:-$TARGETS}/png_read.c" ]; then
        $CC -O2 $DEBUG_CFLAGS $ALL_FLAGS $CMPLOG_CFLAGS -shared -fPIC -Wl,-Bsymbolic -include "$SHIM" \
            -o "$TARGETS/png_read${OUT_SUFFIX}.so" \
            "${TARGETS_SRC:-$TARGETS}/png_read.c" $VENDOR_LIBS $VENDOR_INC $CMPLOG_LIBS 2>/dev/null && \
            ok "png_read${OUT_SUFFIX}.so" || warn "failed: png_read${OUT_SUFFIX}.so"
    fi

    # zlib_read
    if [ -f "${TARGETS_SRC:-$TARGETS}/zlib_read.c" ]; then
        $CC -O2 $DEBUG_CFLAGS $ALL_FLAGS -shared -fPIC -include "$SHIM" \
            -o "$TARGETS/zlib_read${OUT_SUFFIX}.so" \
            "${TARGETS_SRC:-$TARGETS}/zlib_read.c" "$ZLIB_A" $LIBS 2>/dev/null && \
            ok "zlib_read${OUT_SUFFIX}.so" || warn "failed: zlib_read${OUT_SUFFIX}.so"
    fi

    # gzip_read
    if [ -f "${TARGETS_SRC:-$TARGETS}/gzip_read.c" ]; then
        $CC -O2 $DEBUG_CFLAGS $ALL_FLAGS -shared -fPIC -include "$SHIM" \
            -o "$TARGETS/gzip_read${OUT_SUFFIX}.so" \
            "${TARGETS_SRC:-$TARGETS}/gzip_read.c" "$ZLIB_A" $LIBS 2>/dev/null && \
            ok "gzip_read${OUT_SUFFIX}.so" || warn "failed: gzip_read${OUT_SUFFIX}.so"
    fi

    # jpeg_read (needs system libjpeg — no vendored jpeg yet)
    if [ -f "${TARGETS_SRC:-$TARGETS}/jpeg_read.c" ]; then
        $CC -O2 $DEBUG_CFLAGS $ALL_FLAGS -shared -fPIC -include "$SHIM" \
            -o "$TARGETS/jpeg_read${OUT_SUFFIX}.so" \
            "${TARGETS_SRC:-$TARGETS}/jpeg_read.c" -ljpeg $LIBS 2>/dev/null && \
            ok "jpeg_read${OUT_SUFFIX}.so" || warn "failed: jpeg_read${OUT_SUFFIX}.so"
    fi

    # Verify trace-cmp symbols are UNDEFINED (U) in output .so files
    echo "  Verifying trace-cmp callbacks in output targets..."
    for f in "$TARGETS"/*"${OUT_SUFFIX}.so" "$TARGETS/png_read_asan_tracecmp.so"; do
        [ -f "$f" ] || continue
        local tc_count=$(nm "$f" 2>/dev/null | grep -c 'trace_cmp' || echo 0)
        if [ "$tc_count" -gt 0 ]; then
            ok "$(basename "$f"): $tc_count trace-cmp callbacks"
        else
            warn "$(basename "$f"): no trace-cmp callbacks found"
        fi
    done

    # Also build ASAN variant with tracecmp compiled in (two-step:
    # compile tracecmp_shim.c separately, then link together).
    # The two-step build uses hidden visibility in tracecmp_shim.c,
    # preventing ASAN's LD_PRELOAD from overriding the callbacks.
    # Only builds when --asan is passed.
    local HAS_ASAN=0
    for _arg in "$@"; do [ "$_arg" = "--asan" ] && HAS_ASAN=1; done
    if [ "$HAS_ASAN" -eq 1 ] && [ -f "${TARGETS_SRC:-$TARGETS}/png_read.c" ] && [ -f "src/fuzzer_tool/adapters/tracecmp_shim.c" ]; then
        local TC_SHIM_OBJ="/tmp/tracecmp_shim_asan_$$.o"
        # Link ASAN runtime statically via libasan.a to avoid LD_PRELOAD
        local ASAN_LIB="/usr/lib/gcc/x86_64-linux-gnu/14/libasan.a"
        if [ ! -f "$ASAN_LIB" ]; then
            ASAN_LIB=$(gcc -print-file-name=libasan.a 2>/dev/null)
        fi
        $CC -O2 $DEBUG_CFLAGS -fsanitize=address -fvisibility=hidden -fPIC -c \
            "src/fuzzer_tool/adapters/tracecmp_shim.c" \
            -o "$TC_SHIM_OBJ" 2>/dev/null
        if [ -f "$ASAN_LIB" ] && [ -f "$TC_SHIM_OBJ" ]; then
            $CC -O2 $DEBUG_CFLAGS $FRAME_POINTER \
                -fsanitize=address \
                -fsanitize-coverage=trace-cmp,trace-pc-guard \
                -shared -fPIC \
                -include "$SHIM" \
                -o "$TARGETS/png_read_asan_tracecmp.so" \
                "${TARGETS_SRC:-$TARGETS}/png_read.c" "$TC_SHIM_OBJ" \
                $VENDOR_LIBS $VENDOR_INC \
                -Wl,--whole-archive "$ASAN_LIB" -Wl,--no-whole-archive \
                2>/dev/null && \
            rm -f "$TC_SHIM_OBJ" && \
            ok "png_read_asan_tracecmp.so (ASAN + tracecmp, no LD_PRELOAD needed)" || \
            warn "failed: png_read_asan_tracecmp.so"
        else
            [ -f "$TC_SHIM_OBJ" ] && rm -f "$TC_SHIM_OBJ"
            warn "libasan.a not found at $ASAN_LIB — skipping ASAN variant"
        fi
    fi

    # Verify trace-cmp callbacks (non-ASAN targets have U symbols)
    echo "  Verifying trace-cmp callbacks in output targets..."
    for src in png_read zlib_read gzip_read; do
        local src_file="${TARGETS_SRC:-$TARGETS}/$src.c"
        local out_file="$TARGETS/${src}${OUT_SUFFIX}"
        [ -f "$src_file" ] || continue
        # Pick the right libs per target
        local tgt_libs="$LIBS"
        case "$src" in
            png_read) tgt_libs="$LIBPNG_A $ZLIB_A $LIBS" ;;
            zlib_read|gzip_read) tgt_libs="$ZLIB_A $LIBS" ;;
        esac
        $CC -O2 $DEBUG_CFLAGS $ALL_FLAGS -include "$SHIM" \
            -o "$out_file" "$src_file" $tgt_libs $VENDOR_INC 2>/dev/null && \
            ok "$(basename "$out_file")" || warn "failed: $(basename "$out_file")"
    done

    echo "  Done — target suffix: ${OUT_SUFFIX}"
}

# ── Build trace-cmp targets (Clang -fsanitize-coverage=trace-cmp) ─
build_tracecmp_targets() {
    [ "$WITH_TRACECMP" -eq 0 ] && return 0

    local CC="gcc"
    if [ "$USE_CLANG" -eq 1 ]; then
        if command -v clang &>/dev/null; then
            CC="clang"
        else
            warn "clang not found — trace-cmp targets require clang"
            return 1
        fi
    elif command -v clang &>/dev/null; then
        CC="clang"
    else
        warn "clang not found — trace-cmp targets require clang"
        return 1
    fi

    echo "Building trace-cmp targets ($CC)..."
    # trace-div/trace-gep feed the shim's layer-3 single-operand records
    # (divisors, GEP indices). They are modifiers, not levels: alone in a
    # -fsanitize-coverage= flag clang emits no call sites for them, so they
    # ride along with trace-pc-guard rather than standing on their own.
    build_vcmp_pass
    local TRACE_FLAGS
    TRACE_FLAGS=$(sancov_trace_flags)

    # The callbacks must be COMPILED IN, not LD_PRELOADed.
    #
    # -fsanitize-coverage pulls in compiler-rt's sancov runtime, which ships
    # *weak no-op definitions* of __sanitizer_cov_trace_{,const_}cmp{1,2,4,8}.
    # The executable is searched before LD_PRELOAD libraries in the global
    # symbol lookup order, so those stubs win and every callback returns
    # immediately -- the preloaded shim is never reached. Measured: an -O2
    # trace-cmp build of cmplog_exercise.c logged 4 CMP lines under
    # LD_PRELOAD (all from memchr, i.e. the libc layer only) and 20 with the
    # shim linked. A strong definition in the same link beats the weak stub;
    # -D__AFL_CMPLOG=1 puts one directly in the target's own TU, and marks
    # the callbacks hidden so nothing can interpose them afterwards.

    # $NOBUILTIN_CMP keeps memcmp/strcmp at the PLT so the libc layer still
    # sees their operands; trace-cmp cannot recover those (see the note at
    # the top of this file). The two layers are complementary.
    local rc=0
    local spec src
    for spec in "tracecmp_target" "cmplog_exercise"; do
        src="${TARGETS_SRC:-$TARGETS}/$spec.c"
        [ -f "$src" ] || { warn "source not found: $src"; continue; }

        rc=0
        $CC -O2 $DEBUG_CFLAGS $FRAME_POINTER $TRACE_FLAGS $NOBUILTIN_CMP $CMPLOG_CFLAGS -include "$SHIM" \
            -o "$TARGETS/${spec}_tcg" "$src" $CMPLOG_LIBS 2>/dev/null || rc=$?
        if [ $rc -eq 0 ]; then
            ok "${spec}_tcg (trace-cmp + no-builtin)"
        else
            warn "failed: ${spec}_tcg (trace-cmp)"
        fi

        rc=0
        $CC -O2 $DEBUG_CFLAGS $FRAME_POINTER $TRACE_FLAGS $NOBUILTIN_CMP $CMPLOG_CFLAGS -shared -fPIC -Wl,-Bsymbolic \
            -include "$SHIM" \
            -o "$TARGETS/${spec}_tcg.so" "$src" $CMPLOG_LIBS 2>/dev/null || rc=$?
        if [ $rc -eq 0 ]; then
            ok "${spec}_tcg.so (trace-cmp + no-builtin)"
        else
            warn "failed: ${spec}_tcg.so (trace-cmp)"
        fi
    done

    # fuzzgoat_read_tcg.so: the calibration target with trace-cmp in the
    # library object too. The default .so instruments edges only, so cmplog
    # logs nothing there ("0t 0p"). Object without the shim, shim only in the
    # wrapper (multiple-definition rule), as in compile_fuzzgoat_object.
    if [ "$HAS_FUZZGOAT" -eq 1 ]; then
        rc=0
        $CC -O2 $DEBUG_CFLAGS $FRAME_POINTER $TRACE_FLAGS $NOBUILTIN_CMP $FUZZGOAT_CFLAGS -fPIC \
            -I"$VENDOR/fuzzgoat" -c "$VENDOR/fuzzgoat/fuzzgoat.c" -o /tmp/fuzzgoat_tcg.o 2>>"$BUILD_LOG" || rc=$?
        [ $rc -eq 0 ] && $CC -O2 $DEBUG_CFLAGS $FRAME_POINTER $TRACE_FLAGS $NOBUILTIN_CMP $CMPLOG_CFLAGS \
            -D__AFL_PRIVATE_HEAP=1 -shared -fPIC -Wl,-Bsymbolic -include "$SHIM" -I"$VENDOR/fuzzgoat" \
            -o "$TARGETS/fuzzgoat_read_tcg.so" "${TARGETS_SRC:-$TARGETS}/fuzzgoat_read.c" \
            /tmp/fuzzgoat_tcg.o -lm $CMPLOG_LIBS 2>>"$BUILD_LOG" || rc=1
        if [ $rc -eq 0 ]; then
            ok "fuzzgoat_read_tcg.so (trace-cmp + no-builtin)"
        else
            warn "failed: fuzzgoat_read_tcg.so (trace-cmp)"
        fi
    fi

    # Verify the callbacks are DEFINED (T) in the target, not left undefined
    # for a preload that cannot win the lookup, and not the runtime's weak
    # no-op stub (W).
    for f in "$TARGETS/tracecmp_target_tcg" "$TARGETS/cmplog_exercise_tcg"; do
        [ -f "$f" ] || continue
        # T or t. The callbacks are compiled with hidden visibility now, and
        # the static linker resolves a fully-linked hidden global to a LOCAL
        # symbol -- nm prints 't'. That is strictly stronger than the 'T'
        # this check was written to assert: local means nothing outside the
        # binary can interpose it. 'W' is still the failure (the sancov
        # runtime's weak no-op won and cmplog would see nothing).
        if nm "$f" 2>/dev/null | grep -qE "^[0-9a-f]+ [Tt] __sanitizer_cov_trace_const_cmp4$"; then
            ok "$(basename "$f"): trace-cmp callbacks compiled in (non-interposable)"
        else
            warn "$(basename "$f"): trace-cmp callbacks are weak no-ops — cmplog will see nothing"
        fi
        # $NOBUILTIN_CMP must have kept memcmp a real call. With the shim
        # linked in, the call binds directly to the shim's own definition
        # rather than going through the PLT -- so match either form. If it
        # matches neither, ExpandMemCmp folded the comparison and the
        # constants are gone.
        if objdump -d "$f" 2>/dev/null | grep -qE "call.*<memcmp(@plt)?>"; then
            ok "$(basename "$f"): memcmp still a call (constants reach the pool)"
        else
            warn "$(basename "$f"): memcmp folded away — check \$NOBUILTIN_CMP"
        fi
    done

    # fuzzgoat_read_tcg.so: the default fuzzgoat .so has 0 compare call sites
    # ("cmplog: 0t 0p"); count them so this build cannot regress to that.
    local fg="$TARGETS/fuzzgoat_read_tcg.so" sites
    [ -f "$fg" ] || return 0
    sites=$(objdump -d "$fg" 2>/dev/null | grep -cE "call.*<__sanitizer_cov_trace_(const_)?cmp[1248]>" || true)
    if [ "$sites" -gt 0 ]; then
        ok "fuzzgoat_read_tcg.so: $sites trace-cmp call sites"
    else
        warn "fuzzgoat_read_tcg.so: no trace-cmp call sites — cmplog will see nothing"
    fi
}

# ── Print build feature matrix ──────────────────────────────────
# Always shows which features and target groups this invocation will build.
print_feature_matrix() {
    echo ""
    echo "Build feature matrix (flags: $OPTS):"
    printf '  %-20s %-12s %s\n' "Feature" "State" "Notes"
    printf '  %-20s %-12s %s\n' "-------" "-----" "-----"

    local state
    state=$([ "$WITH_CMPLOG" -eq 1 ] && echo "ON (default)" || echo "OFF")
    printf '  %-20s %-12s %s\n' "cmplog" "$state" "comparison tracing linked into .so targets"
    state=$([ "$WITH_TRACECMP" -eq 1 ] && echo "ON (default)" || echo "OFF")
    printf "  %-20s %-12s %s\n" "tracecmp" "$state" "compiler-IR tracing + no-builtin cmp (clang)"
    printf '  %-20s %-12s %s\n' "simd-tracecmp" "$state" "vector icmp via tools/llvm/vcmp_pass.cpp (llvm-dev; else -fno-vectorize)"
    state=$([ "$WITH_CLANG_SCOV" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "clang-scov" "$state" "compiler-inserted edge coverage (clang)"
    state=$([ "$WITH_GCC_SCOV" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "gcc-scov" "$state" "compiler-inserted edge coverage (gcc trace-pc)"
    state=$([ "$WITH_VENDOR_TRACECMP" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "vendor-tracecmp" "$state" "rebuild vendor libs + targets with trace-cmp (clang)"
    state=$([ "$WITH_DISTANCE" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "distance" "$state" "AFLGo SHM-tail distance .so targets (clang)"
    state=$([ "$WITH_FRONTIER" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "frontier" "$state" "branch-coverage _cov exes for tools/frontier.py (fuzzgoat, png, ffmpeg; clang)"
    state=$([ "$WITH_SAND" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "sand" "$state" "ASAN _sand exes without coverage for --sand-target (fuzzgoat, dvcp; clang)"
    state=$([ "$WITH_FFMPEG_SANCOV" -eq 1 ] && echo "ON (default)" || echo "OFF")
    printf '  %-20s %-12s %s\n' "ffmpeg-sancov" "$state" "auto-rebuild vendored FFmpeg with coverage"
    local ffvers
    ffvers=$(cd "$VENDOR" 2>/dev/null && ls -d ffmpeg-*/ 2>/dev/null | tr -d / | tr '\n' ' ')
    state=$([ -n "$ffvers" ] && [ $((BUILD_ASAN + BUILD_NOSAN)) -gt 0 ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "ffmpeg versions" "$state" "${ffvers:-none, run tools/vendor_ffmpeg.sh --top=3} (exe + .so, _asan/_noasan/_ubsan)"
    state=$([ "$WITH_GSTREAMER" -eq 1 ] && [ $((BUILD_ASAN + BUILD_NOSAN)) -gt 0 ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "gstreamer" "$state" "$([ "$WITH_GSTREAMER" -eq 1 ] && echo "$GSTREAMER_SRC" || echo "not vendored — run tools/vendor_gstreamer.sh") (_noasan/_asan/_ijon .so)"

    state=$([ "$BUILD_ASAN" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "ASAN variants" "$state" "executables + .so targets"
    printf '  %-20s %-12s %s\n' "UBSAN variants" "$state" "built alongside ASAN (.so)"
    state=$([ "$WITH_MSAN" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "MSAN variants" "$state" "--msan: uninit-value bugs (exe only, clang)"
    state=$([ "$WITH_TSAN" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "TSAN variants" "$state" "--tsan: data races (exe only, clang)"
    state=$([ "$BUILD_NOSAN" -eq 1 ] && echo "ON" || echo "OFF")
    printf '  %-20s %-12s %s\n' "No-ASAN variants" "$state" "executables + .so targets"

    state=$([ "$HAS_FGREP" -eq 1 ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "fgrep targets" "$state" "$([ "$HAS_FGREP" -eq 1 ] && echo "found at $FGREP" || echo "vendor/fgrep not found")"
    state=$([ -d "$TAILSLAYER/include" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "tailslayer_read" "$state" "$([ -d "$TAILSLAYER/include" ] && echo "found at $TAILSLAYER" || echo "headers not found at $TAILSLAYER/include")"
    state=$([ -d "$LZ4/lib" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "lz4_read" "$state" "$([ -d "$LZ4/lib" ] && echo "found at $LZ4" || echo "not vendored — run tools/vendor_lz4.sh")"
    state=$([ -f "$LIBBASE64/lib/lib.c" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "libbase64_read" "$state" "$([ -f "$LIBBASE64/lib/lib.c" ] && echo "found at $LIBBASE64" || echo "not vendored — run tools/vendor_libbase64.sh")"
    state=$([ "$HAS_FUZZGOAT" -eq 1 ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "fuzzgoat_read" "$state" "$([ "$HAS_FUZZGOAT" -eq 1 ] && echo "found at $VENDOR/fuzzgoat" || echo "not vendored — run tools/vendor_fuzzgoat.sh")"
    state=$([ "$HAS_DVCP" -eq 1 ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "dvcp_read" "$state" "$([ "$HAS_DVCP" -eq 1 ] && echo "found at $VENDOR/dvcp" || echo "not vendored — run tools/vendor_dvcp.sh")"
    state=$([ -d "$SECP256K1/src" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "secp256k1_read" "$state" "$([ -d "$SECP256K1/src" ] && echo "found at $SECP256K1" || echo "not vendored — run tools/vendor_secp256k1.sh")"
    printf '  %-20s %-12s %s\n' "ecdsa_nonce_oracle" "$state" "$([ -d "$SECP256K1/src" ] && echo "nonce recovery vs verifier + signer hygiene" || echo "not vendored — run tools/vendor_secp256k1.sh")"
    state=$([ -f "$SQLITE/sqlite3.c" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "sqlite_read" "$state" "$([ -f "$SQLITE/sqlite3.c" ] && echo "found at $SQLITE" || echo "not vendored — run tools/vendor_sqlite.sh")"
    state=$([ -f "$OPENSSL/Configure" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "openssl_read" "$state" "$([ -f "$OPENSSL/Configure" ] && echo "found at $OPENSSL" || echo "not vendored — run tools/vendor_openssl.sh")"
    printf '  %-20s %-12s %s\n' "openssl_b64_diff" "$state" "$([ -f "$OPENSSL/Configure" ] && echo "AVX2 vs scalar base64 (asm libcrypto)" || echo "not vendored — run tools/vendor_openssl.sh")"
    state=$([ -f "$OPENSSL_MASTER/Configure" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "openssl_b64_diff_master" "$state" "$([ -f "$OPENSSL_MASTER/Configure" ] && echo "AVX2 encoder + decoder, master $(git -C "$OPENSSL_MASTER" rev-parse --short HEAD 2>/dev/null)" || echo "optional — tools/vendor_openssl.sh --version=master")"
    state=$([ -f "$LIBRESSL/configure" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "libressl_read" "$state" "$([ -f "$LIBRESSL/configure" ] && echo "found at $LIBRESSL" || echo "not vendored — run tools/vendor_libressl.sh")"
    state=$([ -f "$WOLFSSL/configure" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "wolfssl_read" "$state" "$([ -f "$WOLFSSL/configure" ] && echo "found at $WOLFSSL" || echo "not vendored — run tools/vendor_wolfssl.sh")"
    state=$([ -f "$BRAINFLAYER_SECP256K1/src/secp256k1.c" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "ec_pubkey_diff" "$state" "$([ -f "$BRAINFLAYER/ec_pubkey_fast.c" ] && echo "found at $BRAINFLAYER" || echo "not vendored — run tools/vendor_brainflayer.sh")"
    state=$([ -f "$BRAINFLAYER/sha256_pub.c" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "hash_simd_diff" "$state" "$([ -f "$BRAINFLAYER/sha256_pub.c" ] && echo "found at $BRAINFLAYER" || echo "not vendored — run tools/vendor_brainflayer.sh")"
    state=$([ -f "$BRAINFLAYER/bloom.c" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "brainflayer_read" "$state" "$([ -f "$BRAINFLAYER/bloom.c" ] && echo "found at $BRAINFLAYER" || echo "not vendored — run tools/vendor_brainflayer.sh")"
    state=$([ -f "$KRAKKEN/krakken.c" ] && echo "BUILD" || echo "SKIP")
    printf '  %-20s %-12s %s\n' "krakken_diff" "$state" "$([ -f "$KRAKKEN/krakken.c" ] && echo "scalar vs AVX2 vs AES-NI, + khash/harness sponge framing" || echo "not vendored — run tools/vendor_krakken.sh")"
    echo ""
}

# ── Main ──────────────────────────────────────────────────────────
echo "=== Building fuzz targets ==="
log_init "$@"
echo "  log: $BUILD_LOG"

snapshot_target_md5

if [ "$HAS_FGREP" -eq 0 ]; then
    warn "fgrep directory not found at $FGREP — skipping fgrep targets"
fi

# ── ASAN runtime preflight
# Without clang's ASAN runtime every ASAN link failed on its own ("cannot
# find libclang_rt.asan*.a", 30 times) and nothing named the package. Probe
# one link: on failure warn once with the fix, skip ASAN (+ UBSAN) variants,
# and count one failure so the exit status still reports it.
check_asan_runtime() {
    [ "$BUILD_ASAN" -eq 1 ] || return 0
    local cc="${ASAN_PROBE_CC:-$DEFAULT_CC}"
    # Unquoted: $cc is "ccache clang" when ccache is present, and quoting it
    # would make the shell look for a binary literally named "ccache clang".
    if echo 'int main(void){return 0;}' \
        | $cc $ASAN_CFLAGS -x c - -o /dev/null 2>/dev/null; then
        return 0
    fi
    # The runtime package depends on which compiler probed.
    local pkg="libasan<N> for your gcc"
    $cc --version 2>/dev/null | grep -qi clang && pkg="libclang-rt-<clang major>-dev"
    warn "ASAN runtime missing for $cc -- skipping ASAN/UBSAN variants (Debian/Ubuntu: apt-get install $pkg)"
    BUILD_FAILURES=$((BUILD_FAILURES + 1))
    BUILD_ASAN=0
}
# ── end ASAN runtime preflight

# Dispatch by flags — multiple flags can be combined
HAS_ASAN_ARG=0
for _a in "$@"; do [ "$_a" = "--asan" ] && HAS_ASAN_ARG=1; done

BUILD_ASAN=0; BUILD_NOSAN=0
case "$OPTS" in
    --asan) BUILD_ASAN=1 ;;
    --fast|--nosan) BUILD_NOSAN=1 ;;
    --clang-scov) BUILD_ASAN=1; BUILD_NOSAN=1 ;;
    --vendor-tracecmp) [ "$HAS_ASAN_ARG" -eq 1 ] && BUILD_ASAN=1 || BUILD_NOSAN=1 ;;
    --ngram) BUILD_NOSAN=1 ;;
    --frontier|--sand) ;;
    *) BUILD_ASAN=1; BUILD_NOSAN=1 ;;
esac
check_asan_runtime

print_feature_matrix

if [ "$BUILD_ASAN" -eq 1 ]; then
    [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_asan" "$ASAN_CFLAGS"
    [ "$HAS_FGREP" -eq 1 ] && build_fgrep_targets "_asan" "$ASAN_CFLAGS" "ASAN"
    if command -v clang &>/dev/null; then
        [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_asan_tcg" "$ASAN_CFLAGS" "clang" "-fsanitize-coverage=trace-pc-guard"
    else
        warn "clang not found — .so targets will lack auto edge coverage (manual __afl_map_edge only)"
        [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_asan_tcg" "$ASAN_CFLAGS"
    fi
    build_vendored_ffmpeg_sancov "_asan"
    build_simple_targets "_asan" "$ASAN_CFLAGS" "ASAN"
    build_ffmpeg_versions "_asan" "$ASAN_CFLAGS"
    build_ffmpeg_version_ubsan
    build_gstreamer_versions "_asan" "$ASAN_CFLAGS $GSTREAMER_COV_FLAGS"
    [ "$HAS_FGREP" -eq 1 ] && build_fgrep_so_targets "_asan_tcg" "$ASAN_CFLAGS" "ASAN"
    build_simple_so_targets "_asan" "$ASAN_CFLAGS" "ASAN"
    build_standalone_so_targets "_asan" "$ASAN_CFLAGS" "ASAN"
fi
# UBSAN targets: compiled with -fsanitize=undefined (runtime built in)
# Uses nosan (coverage-only) FFmpeg libs — UBSAN doesn't need ASAN instrumentation.
if [ "$BUILD_ASAN" -eq 1 ]; then
    echo "  Building UBSAN targets..."
    build_ffmpeg_versions "_ubsan" "$UBSAN_CFLAGS" "clang"
    build_simple_so_targets "_ubsan" "$UBSAN_CFLAGS" "UBSAN" "clang"
    build_standalone_so_targets "_ubsan" "$UBSAN_CFLAGS" "UBSAN" "clang"
fi
# MSAN / TSAN: opt-in, executables only (see build_sanitizer_targets).
if [ "$WITH_MSAN" -eq 1 ]; then
    build_sanitizer_targets "_msan" "-fsanitize=memory -fsanitize-memory-track-origins=2" "MSAN"
fi
if [ "$WITH_TSAN" -eq 1 ]; then
    build_sanitizer_targets "_tsan" "-fsanitize=thread" "TSAN"
fi
if [ "$BUILD_NOSAN" -eq 1 ]; then
    [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_nosan" ""
    [ "$HAS_FGREP" -eq 1 ] && build_fgrep_targets "_nosan" "" "No-ASAN"
    if command -v clang &>/dev/null; then
        [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_nosan_tcg" "" "clang" "-fsanitize-coverage=trace-pc-guard"
    else
        [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_nosan_tcg" ""
    fi
    build_simple_targets "_nosan" "" "No-ASAN"
    [ "$HAS_FGREP" -eq 1 ] && build_fgrep_so_targets "_nosan_tcg" "" "No-ASAN"
    build_vendored_ffmpeg_sancov ""
    build_ffmpeg_versions "_noasan" ""
    build_ffmpeg_version_ijon
    build_gstreamer_versions "" "$GSTREAMER_COV_FLAGS"
    build_gstreamer_version_ijon
    build_sqlite_ijon
    build_simple_so_targets "_nosan" "" "No-ASAN"
    build_standalone_so_targets "_nosan" "" "No-ASAN"
fi
if [ "$WITH_CLANG_SCOV" -eq 1 ]; then
    SCOV_CC="clang"
    if ! command -v clang &>/dev/null; then
        warn "clang not found — --clang-scov requires clang"
    else
        SCOV_FLAGS="$SANCOV_FLAG"
        [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_asan" "$ASAN_CFLAGS" "$SCOV_CC" "$SCOV_FLAGS"
        [ "$HAS_FGREP" -eq 1 ] && compile_fgrep_objects "_nosan" "" "$SCOV_CC" "$SCOV_FLAGS"
        compile_vendored_libs "$SCOV_CC" "$SCOV_FLAGS" "_asan"
        [ "$HAS_FGREP" -eq 1 ] && build_fgrep_targets "_asan" "$ASAN_CFLAGS" "Clang-scov"
        [ "$HAS_FGREP" -eq 1 ] && build_fgrep_targets "_nosan" "" "Clang-scov"
        build_simple_targets "_asan" "$ASAN_CFLAGS" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        build_simple_targets "_nosan" "" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        # The .so targets need this pass just as much as the executables do,
        # and used to be left out of it entirely: build_simple_so_targets was
        # never called here, and build_standalone_so_targets took no
        # cc/extra_cflags to pass $SCOV_FLAGS through. Everything carrying
        # fuzz_shm_run -- i.e. everything the in-process and direct_lite modes
        # run -- therefore kept whatever the uninstrumented no-ASAN pass had
        # produced. `nm -D targets/test_target.so | grep -c sanitizer_cov`
        # returned 0, so every in-process campaign reported `shm: 0` and
        # `Edges discovered: 0` while still calling itself coverage-guided.
        # verify_sancov below now says so out loud.
        build_simple_so_targets "_asan" "$ASAN_CFLAGS" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        build_simple_so_targets "_nosan" "" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        build_vendored_so_targets "_asan" "$ASAN_CFLAGS" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        build_vendored_so_targets "_nosan" "" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        [ "$HAS_FGREP" -eq 1 ] && build_fgrep_so_targets "_asan" "$ASAN_CFLAGS" "Clang-scov"
        [ "$HAS_FGREP" -eq 1 ] && build_fgrep_so_targets "_nosan" "" "Clang-scov"
        build_standalone_so_targets "_asan" "$ASAN_CFLAGS" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        build_standalone_so_targets "_nosan" "" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        # UBSAN .so targets are built in their own pass above and were the
        # last variant left uninstrumented -- verify_sancov flagged all nine
        # of them. They carry fuzz_shm_run like every other .so, so without
        # this they record zero edges in-process exactly as the _asan and
        # _nosan ones did. Gated on BUILD_ASAN to match the pass that creates
        # them; without that guard this would build UBSAN targets that the
        # rest of the run never asked for.
        if [ "$BUILD_ASAN" -eq 1 ]; then
            build_simple_so_targets "_ubsan" "$UBSAN_CFLAGS" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
            build_standalone_so_targets "_ubsan" "$UBSAN_CFLAGS" "Clang-scov" "$SCOV_CC" "$SCOV_FLAGS"
        fi
    fi
fi
# ── gcc trace-pc pass (--gcc-scov) ──────────────────────────────────
# The gcc counterpart of the clang-scov pass: same outputs, instrumented with
# -fsanitize-coverage=trace-pc so the shim's __sanitizer_cov_trace_pc produces
# the edges. Narrower on purpose: the vendored-library, fgrep and UBSAN
# variants stay with the clang pass, whose helpers hard-code clang flags.
if [ "$WITH_GCC_SCOV" -eq 1 ]; then
    GCC_SCOV_CC="gcc"
    GCC_SCOV_FLAGS="$(cov_flag_for_cc "$GCC_SCOV_CC")"
    if ! command -v gcc &>/dev/null; then
        warn "gcc not found — --gcc-scov requires gcc"
    elif [ -z "$GCC_SCOV_FLAGS" ]; then
        warn "--gcc-scov needs gcc >= 12 and GCC_TRACE_PC=1 (found: $(gcc -dumpversion 2>/dev/null))"
    else
        build_simple_targets "_asan" "$ASAN_CFLAGS" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
        build_simple_targets "_nosan" "" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
        build_simple_so_targets "_asan" "$ASAN_CFLAGS" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
        build_simple_so_targets "_nosan" "" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
        build_standalone_so_targets "_asan" "$ASAN_CFLAGS" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
        build_standalone_so_targets "_nosan" "" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
        # UBSAN .so variants carry fuzz_shm_run too; same gate as the clang pass.
        if [ "$BUILD_ASAN" -eq 1 ]; then
            build_simple_so_targets "_ubsan" "$UBSAN_CFLAGS" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
            build_standalone_so_targets "_ubsan" "$UBSAN_CFLAGS" "Gcc-scov" "$GCC_SCOV_CC" "$GCC_SCOV_FLAGS"
        fi
    fi
fi
if [ "$WITH_VENDOR_TRACECMP" -eq 1 ]; then
    build_vendored_tracecmp_targets "$@"
fi
if [ "$WITH_DISTANCE" -eq 1 ]; then
    build_distance_so_targets
fi
if [ "$WITH_FRONTIER" -eq 1 ]; then
    build_frontier_targets
fi
if [ "$WITH_SAND" -eq 1 ]; then
    build_sand_targets
fi
if [ "$WITH_NGRAM" -eq 1 ]; then
    build_ngram_so_targets
    build_ffmpeg_version_ngram
fi

# ── Compile perf_shim.so (utility library, not a fuzz target) ────
echo "Compiling utility libraries..."
compile_perf_shim

# ── ffmpeg_read seed corpus (migrated from the retired build_ffmpeg_ready.sh) ──
# Only generated when at least one versioned ffmpeg_read target exists and
# the corpus is absent/empty — cheap synthetic WAV seeds good enough to get
# a --inprocess-direct campaign started against any ffmpeg_read_<ver>_<OPTS>.so.
if ls "$TARGETS"/ffmpeg_read_*.so >/dev/null 2>&1; then
    FFMPEG_CORPUS="$REPO_ROOT/corpus_ffmpeg"
    if [ ! -d "$FFMPEG_CORPUS" ] || [ -z "$(ls -A "$FFMPEG_CORPUS" 2>/dev/null)" ]; then
        echo "Generating ffmpeg_read seed corpus at $FFMPEG_CORPUS..."
        mkdir -p "$FFMPEG_CORPUS"
        python3 - "$FFMPEG_CORPUS" <<'PY'
import struct, sys, os
d = sys.argv[1]
def wav(p, n):
    s = b''.join(struct.pack('<hh',(i*137)%3000-1500,(i*91)%3000-1500) for i in range(n))
    body = b'WAVE'+b'fmt '+struct.pack('<I',16)+struct.pack('<HHIIHH',1,2,8000,32000,4,16)+b'data'+struct.pack('<I',len(s))+s
    open(p,'wb').write(b'RIFF'+struct.pack('<I',len(body))+body)
wav(os.path.join(d,'seed_stereo.wav'),64); wav(os.path.join(d,'seed_small.wav'),16)
b=open(os.path.join(d,'seed_stereo.wav'),'rb').read(); open(os.path.join(d,'seed_trunc.wav'),'wb').write(b[:len(b)//2])
PY
        ok "ffmpeg_read seed corpus generated"
    fi
fi

verify_afl
verify_shm_run
verify_sancov
verify_cmplog
verify_vendor_tracecmp
verify_target_md5
build_tracecmp_targets
if [ "$BUILD_FAILURES" -gt 0 ]; then
    warn "$BUILD_FAILURES build failure(s) — full output in $BUILD_LOG"
fi
echo "=== Done ==="
# warn_failed returns 0 on purpose so one optional target missing a system
# header does not trip `set -e` and kill the rest of the build. That leaves
# the count as the only record, and nothing turned it into an exit status: a
# run ending "WARN: 2 build failure(s)" still exited 0, so any CI step or
# wrapper checking $? saw a clean build. Same shape as the defect the build
# log was added to fix -- a real failure that never reaches the person who
# needs it -- one level up. FUZZ_BUILD_TOLERATE_FAILURES=1 restores the old
# behaviour for local runs where a missing optional dep is expected.
if [ "$BUILD_FAILURES" -gt 0 ] && [ "${FUZZ_BUILD_TOLERATE_FAILURES:-0}" != "1" ]; then
    exit 1
fi
