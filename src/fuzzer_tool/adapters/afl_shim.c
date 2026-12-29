/*
 * Sparse 8-byte edge entry shim for in-process fuzzing.
 *
 * Replaces the traditional AFL fixed-size byte bitmap with an open-addressing
 * hash table of 8-byte entries {edge_id, count}.  Each stored edge is uniquely
 * identified by its full 32-bit edge_id (caller_ctx ^ prev_loc ^ cur_loc,
 * call-stack-sensitive by default — see __afl_get_caller_ctx() below, or
 * plain prev_loc ^ cur_loc if built with -D__AFL_CTX_SENSITIVE=0) so there
 * are no silent bucket collisions.  AFL_MAP_SIZE is the number of hash table
 * ENTRIES, not bytes -- a caller that passes a byte count sizes the table
 * eight times too large, and attach refuses the segment as too small.
 * SHM size = SHM_TABLE_OFFSET + AFL_MAP_SIZE * sizeof(struct __afl_entry),
 * i.e. 32 bytes of front region plus 8 bytes per entry (see the layout map
 * further down), plus the 16-byte distance tail in __AFL_DISTANCE_MODE.
 *
 * Provides:
 *   - __afl_map_shm()     — attach to SHM segment
 *   - __afl_map_edge()    — record an edge via open-addressing hash table
 *   - __afl_map_reset()   — zero all entries between iterations
 *   - __sanitizer_cov_trace_pc_guard()      — compiler-inserted edge coverage
 *   - __sanitizer_cov_trace_pc_guard_init() — compiler-inserted edge coverage
 *   - __sanitizer_cov_trace_pc()            — trace-pc distance builds
 *                                             (__AFL_DISTANCE_MODE)
 *   (no __sancov_lowest_stack definition — the sanitizer runtimes own
 *   that symbol as a TLS variable; see the stack-tracking note below)
 *
 * With -D__AFL_CMPLOG=1 it additionally provides comparison logging
 * (formerly cmplog_shim.c), writing CMP records to $_CMPLOG_OUT:
 *   - libc interposition: memcmp/strcmp/strncmp/memchr/strcasecmp/
 *     strncasecmp/memmem/strstr/strcasestr, plus bcmp, wmemcmp, wcscmp,
 *     wcsncmp, wcscasecmp, strpbrk, strspn, strcspn, memrchr
 *   - Clang -fsanitize-coverage=trace-cmp callbacks
 *     (__sanitizer_cov_trace_cmp{1,2,4,8}, trace_const_cmp*, trace_switch)
 *   - Clang -fsanitize-coverage=trace-div,trace-gep callbacks, written as
 *     DIV/GEP records rather than CMP (__sanitizer_cov_trace_div{4,8},
 *     trace_gep)
 *   - __cmplog_reset() / __tracecmp_flush() / __tracecmp_reset()
 *
 * Also gated by ``-D__AFL_CMPLOG=1`` (no separate build flag) but toggled
 * at runtime by $__AFL_COMPCOV_LEVEL, COMPCOV folds byte-level comparison
 * progress directly into the edge map -- no log, no fd, no Python-side
 * drain -- so it works even when _CMPLOG_OUT is never set. See the
 * "COMPCOV" comment ahead of __afl_compcov_mark() further down for the
 * technique and the level semantics.
 *
 * ── Why the cmplog layer lives here and not in its own .so ────────────
 *
 * It used to be a separate cmplog_shim.c carrying its own copy of the edge
 * machinery (byte bitmap + Morris counting) behind `weak` definitions of
 * __afl_map_shm/__afl_map_reset/__sanitizer_cov_trace_pc_guard{,_init}.
 * `weak` only loses to a strong definition at STATIC link time. At dynamic
 * link time the first definition in the global lookup scope wins regardless
 * of binding, and LD_PRELOAD precedes dependency .so's -- so a preloaded
 * cmplog_shim.so preempted the target's own __afl_map_shm and the target's
 * __afl_area stayed NULL. Measured on a .so target built without
 * -Wl,-Bsymbolic: __afl_area = 0x7f4c757d6018 without the preload, (nil)
 * with it, i.e. the run recorded zero edges. Three further defects came
 * from the same duplication: the segment was attached twice (its
 * constructor re-called __afl_map_shm), AFL_MAP_SIZE was read as *bytes*
 * there and as *entries* here, and its crash handler restored the previous
 * disposition permanently so the comparison buffer was flushed on the first
 * crash only.
 *
 * One definition of the edge machinery removes all four by construction.
 * The cmplog layer now reuses this file's intrinsics: __afl_map_shm for
 * attachment, __afl_crash_handler for the pre-crash flush (every crash, not
 * just the first), __afl_auto_init for setup, and hidden visibility on the
 * trace-cmp callbacks so no LD_PRELOAD can interpose them.
 *
 * Build modes:
 *   -D__AFL_CMPLOG=1       edge coverage + comparison logging (needs -ldl)
 *   (default)              edge coverage only
 *   -D__AFL_PRELOAD_ONLY   comparison logging only, no edge machinery --
 *                          the LD_PRELOAD artifact for targets that were
 *                          never built with this shim. It deliberately
 *                          defines none of the __afl_* / trace_pc_guard
 *                          symbols, so it cannot shadow an instrumented
 *                          target the way cmplog_shim.so could.
 *   -D__AFL_PRIVATE_HEAP=1 the target's malloc family runs on a private
 *                          heap, so its heap bugs cannot corrupt the host
 *                          in direct_lite (see "Private heap" below;
 *                          refused under ASAN/MSAN/TSAN)
 *
 * Default-on channels (both opt-out with =0):
 *   __AFL_CTX_SENSITIVE=1  call-stack-sensitive edge hashing
 *   __AFL_DISTANCE_MODE=1  AFLGo SHM-tail distance channel (inert until
 *                          the fuzzer uploads a table via __AFL_DIST_SHM_ID)
 *
 * Debug-only (default off):
 *   __AFL_TRACE_FIRES=1    log every edge_id to $__AFL_FIRES_OUT
 *
 * Metadata layout (64 bytes at front of SHM; see SHM_TABLE_OFFSET below
 * for the authoritative map and the reasoning):
 *   offset 0:   uint32 stack_depth   (max stack depth in bytes)
 *   offset 4:   uint32 generation    (stale-entry tag, written by the fuzzer)
 *   offset 8:   uint64 path_hash     (rolling: hash = hash * 31 ^ edge_id)
 *   offset 16:  uint64 edge_count    (monotonic new-slot insertion count)
 *   offset 24:  uint64 dropped_edges (saturating; edges the probe lost)
 *   offset 32-63: reserved (padding to 64-byte cache-line alignment)
 *   offset 64+:   edge table ({edge_id, count} × map_size entries)
 *   after table:  distance tail (u64 dist_sum + u64 dist_count) in
 *                 __AFL_DISTANCE_MODE builds
 *
 * Compile target with:
 *   clang -O2 -g -shared -fPIC -include afl_shim.c -o target.so target.c -lpng -lz
 *
 * Call-stack-sensitive edge hashing (default, see __afl_get_caller_ctx()
 * below) walks one real stack frame via the saved frame pointer, so
 * build every shim TU with -fno-omit-frame-pointer for reliable
 * disambiguation at -O2+ (GCC/Clang already keep it at -O0/-O1). Without
 * an intact frame pointer the bounds-checked walk yields junk-or-zero
 * context — degraded signal, never a crash. Add -D__AFL_CTX_SENSITIVE=0
 * to opt back into the old plain prev_loc^cur_loc hash unconditionally.
 */
/* Unconditional: dladdr/Dl_info (__AFL_DISTANCE_MODE) and RTLD_NEXT /
 * memmem / strcasestr (__AFL_CMPLOG) all need it before any system
 * header, and getting it wrong is a silent implicit-declaration. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif

/* ── Build-mode gates ─────────────────────────────────────────────────
 *
 * __AFL_EDGE    the coverage machinery (default on)
 * __AFL_CMPLOG  the comparison-logging layer (default off)
 *
 * cmplog is off by default because it is not free: it defines memcmp,
 * strcmp and friends, so every call in the target routes through an
 * interposer, and the link acquires -ldl. Turning it on per target keeps
 * that cost where it buys something, and keeps __cmplog_reset out of the
 * symbol table of targets that do not have it -- which is what
 * services/fuzzer.py::_detect_cmplog reads to decide whether the target
 * can run in direct_lite mode. A shim that always exported the symbol
 * would make that probe a constant.
 */
#ifdef __AFL_PRELOAD_ONLY
#  undef __AFL_CMPLOG
#  define __AFL_CMPLOG 1
#  define __AFL_EDGE 0
#else
#  define __AFL_EDGE 1
#endif

#ifndef __AFL_CMPLOG
#  define __AFL_CMPLOG 0
#endif

/* ── Keeping the logger out of its own instrumentation ────────────────
 *
 * cmplog_shim.c was a separate translation unit, deliberately compiled
 * without -fsanitize-coverage ("it PROVIDES the callbacks, it does not
 * call them"). Merged in via -include it is part of the TARGET's TU and
 * gets instrumented with everything else.
 *
 * SanitizerCoverage skips functions named __sanitizer_cov_*, so the
 * callbacks themselves are safe -- but the record writer they call is not.
 * It contains comparisons, those comparisons get trace-cmp callbacks, and
 * the callback calls the record writer again: unbounded recursion, which
 * arrives as a stack-overflow SIGSEGV at startup rather than as anything
 * that looks like a coverage bug. Reproduced on
 * `gcc -D__AFL_CMPLOG=1 -fsanitize-coverage=trace-cmp` before this guard.
 *
 * __AFL_NO_COV suppresses instrumentation per function; the re-entrancy
 * flag in __afl_cmplog_ints is the backstop for toolchains without the
 * attribute. Both are cheap, and the failure mode without them is bad
 * enough to justify belt and braces. */
#if defined(__clang__)
#  if defined(__has_attribute) && __has_attribute(no_sanitize)
#    define __AFL_NO_COV __attribute__((no_sanitize("coverage")))
#  endif
#elif defined(__GNUC__)
#  if defined(__has_attribute) && __has_attribute(no_sanitize_coverage)
#    define __AFL_NO_COV __attribute__((no_sanitize_coverage))
#  endif
#endif
#ifndef __AFL_NO_COV
#  define __AFL_NO_COV
#endif

/* gcc, unlike clang, does not skip functions named __sanitizer_cov_*, so under
 * -fsanitize-coverage=trace-pc every shim function that the -include drags into
 * the target TU gets a call to __sanitizer_cov_trace_pc -- including that
 * callback itself, which recurses until the stack is gone. __AFL_GCC_NO_COV
 * marks shim code gcc must leave alone. It is empty under clang because the
 * pragma at the top of this file already exempts the whole shim there (before
 * that pragma it was empty to keep clang's guard numbering and edge ids still).
 * Needs gcc >= 12 (no_sanitize_coverage); build_targets.sh refuses trace-pc on
 * older gcc. */
#if !defined(__clang__)
#  define __AFL_GCC_NO_COV __AFL_NO_COV
#else
#  define __AFL_GCC_NO_COV
#endif

/* ── Shim state lives in its own sections ─────────────────────────────
 *
 * The shim is -include'd into the target TU, so its writable globals share
 * the target's .data/.bss -- the span trace-loads/trace-stores features are
 * keyed on. Every shim access (reset, the inlined __afl_map_edge in harness
 * wrappers, exit-time tail writes) would then mint data-flow ids for shim
 * bookkeeping. Placing shim globals in afl_shim_{data,bss} lets
 * __afl_dataflow skip them by linker-defined bounds. Code and guard order
 * are untouched, so edge ids do not move. Reset at the end of this file.
 * gcc has no such pragma and no trace-loads either. */
#if defined(__clang__)
#pragma clang section data="afl_shim_data" bss="afl_shim_bss"
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Shim code is never instrumented under clang. The shim is -include'd into
 * the target's translation unit, so without this every shim function got
 * coverage guards (510-552 sites) that numbered ahead of the target's own,
 * fed shim-internal edges into the map, and inflated the `blocks:`
 * denominator. Pushed after the system headers (their inlines are not ours);
 * popped on the last line of the file. Moves every clang guard index and so
 * every edge id: scheme 4, __afl_shim_uncovered below. */
#if defined(__clang__)
#  pragma clang attribute push(__attribute__((no_sanitize("coverage"))), apply_to = function)
#endif
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <ucontext.h>
#ifdef __GLIBC__
#include <gnu/libc-version.h>
#endif
#include <execinfo.h>
#include <fcntl.h>
#include <setjmp.h>
#include <unistd.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#include <dlfcn.h>
#include <err.h>
#include <error.h>
#include <pthread.h>
#include <stdarg.h>
#include <time.h>

/* Sanitizer runtime hook; weak, so builds without a runtime still link
 * (see "Sanitizer death callback"). */
extern void __sanitizer_set_death_callback(void (*cb)(void)) __attribute__((weak));

#if __AFL_CMPLOG
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <strings.h>
#include <wchar.h>
static void __afl_cmplog_flush(void);
static void __afl_cmplog_init(void);
static void __afl_cmplog_fini(void);
#endif

#ifndef __AFL_DISTANCE_MODE
/* AFLGo distance channel defaults ON; -D__AFL_DISTANCE_MODE=0 opts out.
 * The channel is inert unless the fuzzer uploads a distance table via
 * __AFL_DIST_SHM_ID (directed mode) — without one, sum/count stay 0 and
 * every reader degrades to the no-data path. */
#define __AFL_DISTANCE_MODE 1
#endif

#if __AFL_DISTANCE_MODE
#include <dlfcn.h>
#if __AFL_EDGE
static void __afl_map_dist_shm(void);
static void __afl_map_dist_hits_shm(void);
static void __afl_map_node_shm(void);
#endif
#endif
/* Edge-only definitions (2026-11-24 review): ungated declarations made
 * the preload build warn about functions it never compiles. */
#if __AFL_EDGE
static void __afl_map_block_shm(void);
static void __afl_map_ijon_shm(void);
static void __afl_map_c11_shm(void);
#endif

/* ── Health counters ──────────────────────────────────────────────────
 *
 * Failures the shim survives but the fuzzer cannot otherwise see. Read via
 * __afl_shim_health() (edge builds); index order is the ABI, append only.
 *   ATTACHED       1 when the edge table is attached
 *   MAP_ENTRIES    edge-table entries in effect
 *   SEG_REJECTED   SHM segments refused (bad id, size, or header)
 *   CMPLOG_DROPPED cmplog records lost (writer contention, failed write,
 *                  unopenable sink); the sum of the last four fields below
 *                  up to lost updates, since the counters are non-atomic
 *   STRAY_SIGNALS  crash signals outside __afl_guarded_call
 *   ABORTS_INTERCEPTED  abort() calls the shim's override turned into returns
 *   HANDLERS_DISPLACED  health reads that found another crash handler
 *                       installed over the shim's (re-armed on the next
 *                       guarded call)
 *   WGUARD         edge-table write guard in effect (__AFL_WGUARD_*)
 *   CMPLOG_REENTRANT   callbacks that found the writer lock held by their own
 *                      thread (the record writer re-entered through an
 *                      instrumented call, or a signal handler interrupted it)
 *   CMPLOG_CONTENDED   callbacks that found the lock held by *another* thread:
 *                      the target runs instrumented code on two threads
 *   CMPLOG_WRITE_FAILED  flushes that failed (FIFO full or closed); one count
 *                      per batch, however many records the batch held
 *   CMPLOG_NO_SINK     pending batches discarded because the sink fd was
 *                      replaced under the shim and reopening $_CMPLOG_OUT
 *                      failed; one count per batch. The shim then stops
 *                      generating records (every writer gates on fd >= 0),
 *                      so this counts the batch in flight, not later records
 * Non-atomic: magnitudes, never accounting records.
 *
 * Call-context fields (see __afl_ctx_collapse_suspect). All three are
 * derived from sticky flags at read time, not counted per edge:
 *   CTX_RA_CHANGES  0 = no main-stack frame walk yet, 1 = walks saw one
 *                   caller, 2 = two or more (saturating)
 *   CTX_COLLAPSED   1 when the collapse detector holds
 *   CTX_BAILS       1 if any frame walk failed a bounds check (context 0 for
 *                   that edge), else 0
 * The parser in tests/test_shim_health.py reads this enum line by line, so
 * keep one bare name per line and put comments here, not beside the names. */
enum {
    __AFL_HEALTH_ATTACHED = 0,
    __AFL_HEALTH_MAP_ENTRIES,
    __AFL_HEALTH_SEG_REJECTED,
    __AFL_HEALTH_CMPLOG_DROPPED,
    __AFL_HEALTH_STRAY_SIGNALS,
    __AFL_HEALTH_ABORTS_INTERCEPTED,
    __AFL_HEALTH_HANDLERS_DISPLACED,
    __AFL_HEALTH_WGUARD,
    __AFL_HEALTH_CMPLOG_REENTRANT,
    __AFL_HEALTH_CMPLOG_CONTENDED,
    __AFL_HEALTH_CMPLOG_WRITE_FAILED,
    __AFL_HEALTH_CMPLOG_NO_SINK,
    __AFL_HEALTH_CTX_RA_CHANGES,
    __AFL_HEALTH_CTX_COLLAPSED,
    __AFL_HEALTH_CTX_BAILS,
    __AFL_HEALTH_FIELDS
};
static uint64_t __afl_health[__AFL_HEALTH_FIELDS];

/* Strict decimal parse of an environment knob capped at *max*: the
 * value, or -1 when *s* is NULL, empty, or anything but a run of ASCII
 * digits. The 2026-11-24 review flagged the three remaining atoi()
 * callers -- two in the cmplog section, one here in the edge section --
 * so this helper lives in the common region both builds compile. atoi's
 * prefix semantics let "1junk" pass as 1 and "banana" as 0, and although
 * each of those three failed safe by accident, the file's own rule is
 * that a malformed value reads as unset, not as its longest numeric
 * prefix. The knob ceiling is 2^31 (__AFL_KNOB_MAX), which also makes a
 * hostile 40-digit string fail instead of wrapping the accumulator;
 * AFL_MAP_SIZE passes UINT32_MAX -- the one knob allowed the full
 * entry-count range -- so the edge section uses this helper too and it
 * is never dead code in any build. */
#define __AFL_KNOB_MAX (1ULL << 31)
__AFL_GCC_NO_COV static long long __afl_env_num_max(const char *s,
                                                    unsigned long long max) {
    if (!s || !s[0]) return -1;
    unsigned long long v = 0;
    for (const char *q = s; *q; q++) {
        if (*q < '0' || *q > '9') return -1;
        v = v * 10 + (unsigned)(*q - '0');
        if (v > max) return -1;
    }
    return (long long)v;
}

#if __AFL_EDGE

/* ── 8-byte hash table entry ──────────────────────────────────────────
 * edge_id == 0 means empty slot.  count is a simple saturating counter
 * (no Morris probabilistic counting needed with 32-bit range).          */
struct __afl_entry {
    uint32_t edge_id;
    uint32_t count;
};

#ifndef __AFL_CTX_SENSITIVE
/* On by default: call-stack context separates identical edges reached via
 * different callers. The walk below is hardened (bounds-checked single hop,
 * constructor-window guard), so frame-pointer-less builds degrade to noisy
 * or zero context rather than crash -- but meaningful disambiguation needs
 * -fno-omit-frame-pointer on every TU including this one (clang/gcc omit
 * them at -O1/-O2). Pass -D__AFL_CTX_SENSITIVE=0 to default to the old
 * plain prev_loc^cur_loc hash exactly.
 *
 * This macro only sets the DEFAULT. Both paths are always compiled in and
 * $__AFL_CTX_SENSITIVE ("0" or "1", read once at attach) picks one per run,
 * in either direction -- see __afl_ctx_on. */
#define __AFL_CTX_SENSITIVE 1
#endif

/* ── Context width ────────────────────────────────────────────────────
 *
 * The context term is XOR'd into edge_id, so its width directly bounds how
 * far context-sensitivity can inflate the number of distinct edge IDs: at
 * most 2^__AFL_CTX_BITS times the context-free count.
 *
 * That bound is the whole point. The guard values assigned by
 * trace_pc_guard_init are small sequential integers, so a context-free
 * edge_id = prev_loc ^ cur_loc lands in a dense range of roughly
 * 2 * guard_count. A full 32-bit context hash scatters those IDs across the
 * entire u32 space, which does not hurt the modulo but does mean the number
 * of LIVE distinct IDs is bounded only by the target's real call-graph
 * fan-in -- a quantity nothing in the build or the sizing path can predict.
 * The fixed-size open-addressing table then saturates, and a saturated
 * table silently drops edges (see the probe loop in __afl_map_edge).
 *
 * 8 bits is the default because it keeps the worst case within the map
 * sizes the per-execution reset can afford (see ShmCoverage.reset_edge_map:
 * the table is memset on every exec, measured at 3.8us for 8K entries and
 * 84.6us for 128K) while still separating the common case this feature
 * exists for -- the same library function reached from a handful of
 * distinct call sites. AFL++'s CTX variants mask for the same reason.
 *
 * Raise it with -D__AFL_CTX_BITS=N if a target genuinely has deep fan-in
 * AND the map has room; check the drop counter (offset 24, see
 * __afl_note_drop) rather than guessing. __AFL_CTX_BITS=0 is equivalent to __AFL_CTX_SENSITIVE=0.
 */
/* __AFL_CTX_BITS is the width used WHEN context is on, whatever the default
 * state: a -D__AFL_CTX_SENSITIVE=0 build can still be switched on per run and
 * then hashes 8 bits (or the -D__AFL_CTX_BITS it was built with). */
#ifndef __AFL_CTX_BITS
#  define __AFL_CTX_BITS 8
#endif

#if __AFL_CTX_BITS < 0 || __AFL_CTX_BITS > 32
#  error "__AFL_CTX_BITS must be in [0, 32]"
#endif

/* Width of the DEFAULT state: what the build does with no environment
 * override, and what the __afl_ctx_bits_N marker below advertises. */
#if __AFL_CTX_SENSITIVE
#  define __AFL_CTX_DEFAULT_BITS __AFL_CTX_BITS
#else
#  define __AFL_CTX_DEFAULT_BITS 0
#endif

#if __AFL_CTX_BITS >= 32
#  define __AFL_CTX_MASK 0xFFFFFFFFu
#elif __AFL_CTX_BITS == 0
#  define __AFL_CTX_MASK 0u
#else
#  define __AFL_CTX_MASK ((1u << __AFL_CTX_BITS) - 1u)
#endif

/* Runtime switch for the call-stack context term: both hash paths are always
 * compiled in and this picks one. $__AFL_CTX_SENSITIVE ("0" or "1", read once
 * at attach by __afl_map_shm; fuzzer-tool --ctx-sensitive /
 * --no-ctx-sensitive) selects it per run, in either direction; unset keeps
 * the build default (-D__AFL_CTX_SENSITIVE, 1). Off makes
 * __afl_get_caller_ctx() return 0 before the walk, so
 * edge_id = prev_loc ^ cur_loc exactly as the old context-free hash. A
 * context-free default build switched on needs -fno-omit-frame-pointer to
 * mean anything, like any context build.
 *
 * The __afl_ctx_bits_N marker states the DEFAULT width and
 * __afl_ctx_on_bits_N the width when on; __afl_ctx_env_capable says this shim
 * honours the variable at all. The Python side combines the three with the
 * same variable (elf.effective_ctx_bits) wherever it plans around the ids. */
static int __afl_ctx_on = __AFL_CTX_SENSITIVE && __AFL_CTX_BITS > 0;

/* Static advertisement of the context width, so the Python side can size
 * the coverage map BEFORE the first execution -- at sizing time there is no
 * running target to ask.  The value is encoded in the symbol NAME rather
 * than the symbol's contents so a plain symbol-table scan can read it,
 * reusing the machinery that already detects __cmplog_reset.  See
 * elf.detect_ctx_bits().  Always emitted, including as __afl_ctx_bits_0 for
 * context-free builds, so "no symbol" unambiguously means "shim predates
 * this" rather than "context is off". */
#define __AFL_CAT2(a, b) a##b
#define __AFL_CAT(a, b) __AFL_CAT2(a, b)
__attribute__((visibility("default"), used))
const uint32_t __AFL_CAT(__afl_ctx_bits_, __AFL_CTX_DEFAULT_BITS) = __AFL_CTX_DEFAULT_BITS;

/* Width when context is on, independent of the default; read with
 * __afl_ctx_env_capable below to know what $__AFL_CTX_SENSITIVE=1 means. */
__attribute__((visibility("default"), used))
const uint32_t __AFL_CAT(__afl_ctx_on_bits_, __AFL_CTX_BITS) = __AFL_CTX_BITS;

/* Presence-only: this shim reads $__AFL_CTX_SENSITIVE. Absent means an older
 * shim that ignores it, so the variable must not be planned around. See
 * elf.detect_ctx_env_capable(). */
__attribute__((visibility("default"), used))
const uint32_t __afl_ctx_env_capable = 1;

/* Static advertisement of ONE capability of this shim: that
 * __afl_get_caller_ctx() honours FUZZER_KEEP_ASLR=1 by hashing return
 * addresses relative to the load base (see __afl_ctx_use_relative()
 * below), and is therefore exec-stable with ASLR left on.
 *
 * The Python side sets FUZZER_KEEP_ASLR for the target whenever ASLR
 * survives startup (services/fuzzer._ensure_ctx_ids_are_exec_stable), and
 * without this marker it cannot tell whether that had any effect: a target
 * built against an older shim ignores the variable and reports a different
 * edge set in every process, which looks exactly like a target with endless
 * new coverage. Before this existed the only way to find out was to execute
 * the target three times and compare edge sets.
 *
 * Deliberately a bare name, not the value-in-the-name encoding
 * __afl_ctx_bits_N uses: there is no value here, only presence. Absent
 * means "this shim predates base-relative context", which is the one thing
 * the scanner needs to distinguish, and it means that for a context-free
 * build too -- where the question is moot, since __AFL_CTX_SENSITIVE=0 ids
 * carry no address-derived term to begin with. Emitted unconditionally for
 * the same reason __afl_ctx_bits_0 is: a missing symbol must mean "old
 * shim" and nothing else. See elf.detect_ctx_relative_capable(). */
__attribute__((visibility("default"), used))
const uint32_t __afl_ctx_relative_capable = 1;

/* Edge-id scheme marker. Present means edge ids come from the hashed
 * location scheme (guard indices and hand-written __afl_map_edge ids mixed
 * through __afl_guard_mix, zero remapped instead of `|= 1`); absent means
 * the older sequential-guard / `|= 1` scheme or no shim at all. The two
 * schemes assign different ids to the same edge, so seed_edges, owner
 * counts and virgin bits persisted under one are meaningless under the
 * other -- corpus_manager.check_coverage_contract refuses that resume.
 * Presence-only, like __afl_ctx_relative_capable. See
 * elf.detect_edge_id_scheme(). */
__attribute__((visibility("default"), used))
const uint32_t __afl_edge_ids_v2 = 2;

/* Presence-only: clang trace-pc ids are mixed (scheme 3; raw `key >> 1`
 * before). Clang-only because gcc's were already mixed. A guard build carries
 * it too but has no trace-pc call sites, so elf.detect_edge_id_scheme keeps
 * it at 2. */
#if defined(__clang__)
__attribute__((visibility("default"), used))
const uint32_t __afl_tracepc_ids_mixed = 3;

/* Presence-only: clang builds whose shim carries no coverage instrumentation
 * (scheme 4). Guard indices and trace-pc call addresses both moved, so ids of
 * guard and trace-pc builds changed. elf.detect_edge_id_scheme checks it first. */
__attribute__((visibility("default"), used))
const uint32_t __afl_shim_uncovered = 4;
#endif

/* Crash-handler scope marker. Present means the crash handler only jumps
 * inside __afl_guarded_call and hands every other signal back to its
 * previous owner, SIGPIPE is not hooked, and __afl_shim_health() exists.
 * Absent means an older shim: crashes outside the guard (one-shot and
 * forkserver runs) are reported as SIGSEGV, and a ctypes host dies on a
 * broken pipe. Presence-only. See elf.detect_scoped_crash_handler(). */
__attribute__((visibility("default"), used))
const uint32_t __afl_scoped_crash_handler = 1;

/* ── n-gram history depth ─────────────────────────────────────────────
 *
 * k = blocks encoded into one edge id: the current block plus its k−1
 * predecessors. k=2 IS the historical behaviour and stays byte-identical:
 * same layout, same exported __afl_prev_loc, same XOR edge ids, so existing
 * corpora and resume state remain valid. k is recorded in the resume
 * state's coverage contract and a mismatch refuses the resume outright
 * (corpus_manager.check_coverage_contract), because k>2 changes every
 * edge id. Only k>2 introduces the ring buffer and the
 * FNV-1a mix, which deliberately changes every edge id.
 */
#ifndef __AFL_NGRAM_K
#define __AFL_NGRAM_K 2
#endif

#if __AFL_NGRAM_K < 2
#error "__AFL_NGRAM_K must be >= 2"
#endif
#if __AFL_NGRAM_K > 4096
#error "__AFL_NGRAM_K too large (ring BSS / index sanity)"
#endif

__attribute__((visibility("default"), used))
const uint32_t __AFL_CAT(__afl_ngram_k_, __AFL_NGRAM_K) = __AFL_NGRAM_K;

/* ── Segment layout ───────────────────────────────────────────────────
 *
 *   offset  0  uint32  stack_depth     written by this shim
 *   offset  4  uint32  generation      written by the fuzzer
 *   offset  8  uint64  path_hash       written by this shim
 *   offset 16  uint64  edge_count      written by this shim
 *   offset 24  uint64  dropped_edges   written by this shim, saturating
 *   offset 32  reserved  padding to 64-byte cache-line alignment
 *   offset 64  struct __afl_entry[__afl_map_size]
 *   ...        16-byte AFLGo distance tail (adapters/shm.py SHM_TAIL_SIZE)
 *   ...        optional touched-slot bitmap: 8-byte magic, then one bit per
 *              table slot (adapters/shm.py SHM_TOUCHED_*). Appended, so no
 *              offset above moves and no layout bump is needed; the shim
 *              enables it only when the segment is large enough.
 *
 * One field per address, one writer per field, no bit packing anywhere.
 * That is the whole design rule here, and it is a reaction to what the
 * previous layout cost. A single uint32 at offset 4 held three bit fields
 * with two owners -- the ctx width, a drop count, and the generation tag --
 * and every write to any of them was a read-modify-write of the other two.
 * Two bugs came directly out of that: attach masked off the fuzzer's
 * generation while publishing the ctx width, and __afl_map_reset() wrote a
 * private static over the shared tag. A third was latent in the same shape,
 * inprocess.reset_bitmap() memsetting from the segment base and destroying
 * all three at once.
 *
 * Note that two uint32 fields side by side (offsets 0 and 4) are NOT bit
 * packing. They are separate addressable objects, so a store to one is not
 * a read-modify-write of the other, and the shim and the fuzzer can own one
 * each without coordinating. Adjacency was never the problem.
 *
 * SHM_TABLE_OFFSET must equal adapters/shm.py SHM_METADATA_SIZE, and each
 * field offset its counterpart there. A disagreement is not a degradation:
 * the target writes entries at its offset and the fuzzer reads them at its
 * own, so every edge id read back is a splice of two adjacent entries and
 * the fuzzer's own header words read as edges -- a plausible-looking stream
 * of garbage rather than a visible failure. tests/test_shm_layout.py pins
 * the constants against this source, and the layout marker below lets
 * elf.detect_shm_layout() refuse a stale prebuilt target before it runs.
 *
 * The table starts at a multiple of sizeof(struct __afl_entry), which keeps
 * (addr - base) / 8 an exact entry index in both languages and keeps the
 * merged 8-byte stores the compiler emits in the wipe loop aligned. It is
 * NOT a hot-path throughput argument: measured, a table at offset 28 costs
 * +0.4% median against a 14-24% run-to-run spread, i.e. nothing. The reason
 * to keep it is that the arithmetic stays exact and a future 64-bit entry
 * field would otherwise become genuinely misaligned.
 */
#define SHM_STACK_DEPTH_OFFSET  0
#define SHM_GENERATION_OFFSET   4
#define SHM_PATH_HASH_OFFSET    8
#define SHM_EDGE_COUNT_OFFSET  16
#define SHM_DROP_OFFSET        24
#define SHM_TABLE_OFFSET       64

/* Layout generation, advertised in the symbol NAME for the same reason
 * __afl_ctx_bits_N is: the fuzzer must be able to read it from a binary it
 * has not run, and a symbol-table scan is the only mechanism that works
 * before the first execution.
 *
 *   1  table at 24; ctx width, 16-bit drop count and generation packed into
 *      one uint32 at offset 4
 *   2  an intermediate that added a dedicated uint32 drop count at 24 and
 *      moved the table to 32, keeping ctx and generation packed at offset 4
 *   3  this one: every field its own address, uint64 drop count, ctx width
 *      no longer in the segment at all, table at 32
 *   4  same as 3 but table moved to 64 for 64-byte cache-line alignment:
 *      the front region (stack_depth, generation, path_hash, edge_count,
 *      dropped_edges) occupies offsets 0-31, offsets 32-63 are reserved
 *      padding, and the edge table starts at offset 64
 *
 * Absence of the marker means layout 1, which is what every shim built
 * before the marker existed produced. Layout 2 was delivered for review but
 * superseded before it shipped; it is listed so that a binary built from it
 * is refused rather than misread, since its table offset matches this one
 * but its offset-4 semantics do not. */
#define __AFL_SHM_LAYOUT 4
__attribute__((visibility("default"), used))
const uint32_t __AFL_CAT(__afl_shm_layout_, __AFL_SHM_LAYOUT) = __AFL_SHM_LAYOUT;

/* Default number of hash table entries.  AFL_MAP_SIZE directly sets
 * __afl_map_size (number of entries, not bytes).  Default 8192 entries:
 * edge table = 8192 × 8 = 65536 bytes, front region = 64 bytes. */
static uint32_t __afl_map_size  = 8192;

/* Exported (nm detection, ctypes in_dll) but not preemptible: default
 * visibility made a .so linked without -Bsymbolic read these per-edge
 * globals through the GOT, one extra load each. */
#define __AFL_HOT_VIS __attribute__((visibility("protected")))

__AFL_HOT_VIS struct __afl_entry *__afl_area = NULL;

/* Guard path, chosen per edge by one flag instead of ~10 setting checks.
 * FAST holds when the default setup does: table and header attached, write
 * guard off, not mid-setup, ctx on and not ASLR-relative, COMPCOV off, no
 * distance table (ffmpeg_read: -21 Ir/edge). __afl_fast is cleared before any
 * of those inputs change and recomputed by __afl_fast_refresh() after, so
 * it is never set while, say, __afl_area is NULL. */
enum __afl_path {
    __AFL_PATH_ANY,    /* every check */
    __AFL_PATH_FAST,   /* what __afl_fast vouches for, folded away */
    __AFL_PATH_LEAF,   /* FAST, main stack only: elsewhere the caller falls back */
};
static int __afl_fast = 0;

/* IJON per-thread state (ijon_xor_state, IJON_STATE) and feedback switch
 * (ijon_disable_feedback, IJON_DISABLE). Both enter every edge id in the
 * paper (§IV-A1, §IV-A3), which the FAST path cannot carry, so the first
 * call sets __ijon_edges and drops __afl_fast for the rest of the process.
 * A target that never calls either keeps the FAST path unchanged. */
static __thread uint32_t __ijon_state = 0;
static __thread uint32_t __ijon_off = 0;
static int __ijon_edges = 0;

/* IJON_DISABLE in force on this thread? For the synthetic channels, which
 * bypass __afl_map_loc_push. Global first: no TLS access without IJON. */
__AFL_NO_COV __attribute__((always_inline))
static inline int __afl_ijon_muted(void) {
    return __builtin_expect(__ijon_edges, 0) && __ijon_off;
}
/* noinline: kept out of its callers' bodies, so its mode-dependent branches
 * never become edges should a caller be instrumented. */
__AFL_NO_COV __attribute__((noinline)) static void __afl_fast_refresh(void);
#if __AFL_NGRAM_K == 2
__AFL_HOT_VIS uint32_t __afl_prev_loc = 0;
/* A separate load: folded into `xor reg, [mem]`, Zen 3+ reportedly cannot
 * forward it predictively. The empty asm stops the compiler refolding it. */
__AFL_NO_COV static inline uint32_t __afl_load_prev(void) {
    uint32_t prev = __afl_prev_loc;
    __asm__("" : "+r"(prev));
    return prev;
}
#else
/* k−1 predecessor slots, FIFO via __afl_prev_idx (next-overwrite target =
 * oldest entry). The index is uint32_t on purpose: an 8-bit counter wraps
 * at 256 and mis-addresses rings once k−1 > 255. */
static uint32_t __afl_prev_locs[__AFL_NGRAM_K - 1];
static uint32_t __afl_prev_idx  = 0;
#endif

/* Set while the SHM map / distance table is being attached. Setup code is
 * no longer instrumented (clang pragma near the top, __AFL_GCC_NO_COV under
 * gcc); this is the safeguard from when it was: an edge fired there walked
 * a frame without the caller-context stack contract and segfaulted
 * (observed at -O1). No useful context exists during setup, so callbacks
 * skip it. Updated by __afl_map_shm, read by __afl_get_caller_ctx. */
static volatile int __afl_mapping = 0;

/* Metadata pointers (front region, before the edge table) */
static uint32_t *__afl_stack_depth = NULL;   /* offset 0:  uint32 */
static uint32_t *__afl_gen_word    = NULL;   /* offset 4:  uint32 */
static uint64_t *__afl_path_hash   = NULL;   /* offset 8:  uint64 */
static uint64_t *__afl_edge_count  = NULL;   /* offset 16: uint64 */
static uint64_t *__afl_dropped     = NULL;   /* offset 24: uint64 */

/* Stack-depth sampling on/off. $__AFL_STACK_DEPTH ("0" or "1", read once at
 * attach) turns it off where nothing reads offset 0: the fuzzer exports 0
 * unless --honggfuzz, the depth's only consumer (-11 Ir/edge). Unset keeps
 * it on, so one-shot runs and external readers see the live value. */
static int __afl_stack_on = 1;

/* Touched-slot bitmap (optional region after the distance tail, see
 * adapters/shm.py SHM_TOUCHED_*). NULL unless the segment was sized for it:
 * a segment without the region is the old layout and is never written past
 * its end. Bit i is set when table slot i becomes live in the current
 * generation -- on first claim and on reclaim of a stale entry, never on a
 * plain hit. Cleared on every generation bump (either reset path). */
static uint64_t *__afl_touched     = NULL;

/* Atomic or plain OR when a slot goes live in the touched bitmap.
 * -D__AFL_TOUCHED_ATOMIC=0|1 sets the default (1: atomic). $__AFL_TOUCHED_ATOMIC
 * ("0" or "1", read once at attach by __afl_map_shm; fuzzer-tool
 * --touched-atomic / --no-touched-atomic) overrides it per run, so one
 * binary serves both. Atomic mode is plain until a second thread exists
 * (__afl_touch_atomic_now); 0 forces plain. Read per first touch, never per hit. */
#ifndef __AFL_TOUCHED_ATOMIC
#define __AFL_TOUCHED_ATOMIC 1
#endif
static int __afl_touched_atomic = __AFL_TOUCHED_ATOMIC;
#define SHM_TOUCHED_MAGIC   "TOUCHBM1"
#define SHM_TOUCHED_HEADER  8
#define SHM_TAIL_BYTES      16

/* ── Generation word (offset 4) ────────────────────────────────────────
 *
 * The tag that distinguishes entries written by the current execution from
 * entries left by earlier ones, so a reset does not have to memset the
 * table. Written by the fuzzer's reset_edge_map(), read by __afl_map_edge
 * on every edge fire -- the most-read field in the segment.
 *
 * One writer, which is the point. It previously shared a uint32 with the
 * ctx width and the drop count, and both of the bugs that produced came
 * from a second writer read-modify-writing the word around its own field.
 *
 * Only the low 8 bits are meaningful, and widening the field would not
 * change that: the tag is stored in each entry's `count` high byte
 * ((gen << 24) | 1), and an 8-byte entry has no room for more. The
 * wrap-at-256 table wipe in reset_edge_map() follows from the entry, not
 * from this word.                                                          */
#define __AFL_GEN_MASK 0xFFu

/* ── Dropped-edge counter (offset 24, uint64, saturating) ──────────────
 *
 * Counts edges DISCARDED because the open-addressing probe found no free
 * slot within its window. That closes a self-masking failure: when the
 * table fills, the probe loop in __afl_map_edge runs to completion and
 * returns without recording anything -- the edge is lost, silently. Every
 * occupancy figure the fuzzer computes is derived from edges it actually
 * received, so a saturated table looks UNDER-occupied from the outside, and
 * EdgeTracker.recommended_map_size() (which otherwise triggers on load
 * factor > 0.7) can never fire in precisely the situation it was written
 * for. Counting at the point of loss is the only place the information
 * exists.
 *
 * It began as 16 bits packed into the word at offset 4, and the packing
 * cost it the signal. Measured on a 1024-entry table fed 4000 guards --
 * 1,953 drops per execution -- the field pinned at 65,535 after 34
 * EXECUTIONS. Its only magnitude consumer, the stall-triggered resize, does
 * not run until --stall executions have passed with no new edge (default
 * 1,000), so on any target that saturates every value that consumer ever
 * read was the ceiling. A pinned counter also has no derivative, which
 * ruled out the per-execution question that actually matters: was THIS
 * execution's edge set truncated?
 *
 * 64 bits removes the ceiling rather than moving it, and costs nothing: on
 * a drop-saturated path where this fires on nearly every edge, u64 against
 * u32 measured +0.02% min / +0.06% median against a 1.4% spread.
 *
 * Increments are non-atomic, which is fine: a saturation signal, compared
 * against zero or used as a magnitude, never an accounting record.
 * Saturating rather than wrapping, because a wrap would read as zero drops
 * -- the exact self-masking the counter exists to prevent. On a 32-bit
 * build the increment is two stores, so a concurrent reader could observe a
 * torn value mid-carry; nothing in this tree builds -m32, but this shim is
 * compiled into third-party targets, and a torn read here is a wrong
 * magnitude in a report, not a wrong decision.
 *
 * Deliberately NOT cleared between executions: this is the cumulative count
 * for the segment, and the fuzzer derives per-execution counts by
 * differencing. Clearing it here would need the shim to know where an
 * execution begins, which on the persistent and in-process paths it does
 * not. Cleared only by ShmCoverage.reset_dropped_edges(), after a resize,
 * when drops against the old table stop being evidence about the new one. */
#define __AFL_DROP_MAX 0xFFFFFFFFFFFFFFFFull

/* Maximum linear-probe distance in __afl_map_edge, for both lookup and
 * insertion. Bounds the per-edge-execution cost to a constant instead of
 * O(map_size) in the worst case.
 *
 * The trade is a drop rate at high load: an edge whose whole window is
 * occupied by other edges is discarded and counted via __afl_note_drop(),
 * so the cost is observable through ShmCoverage.read_dropped_edges().
 * Simulated drop rate against the only target in the tree that exceeds the
 * 8192-entry floor (ffmpeg_read: 201,279 distinct edges in a 262,144-entry
 * map, load 0.77):
 *
 *     window   8 -> 4.43%      window  32 -> 0.40%
 *     window  16 -> 1.60%      window  64 -> 0.04%
 *
 * 64 is the default because a dropped edge is permanently invisible to the
 * fuzzer, not merely delayed, and 0.04% buys nearly all of the cost bound
 * that 16 does. Every other instrumented target sits at ~13% load, where
 * every one of these windows drops nothing at all. Override at build time
 * with -D__AFL_PROBE_MAX=N. */
#ifndef __AFL_PROBE_MAX
#define __AFL_PROBE_MAX 64u
#endif

__attribute__((always_inline))
static inline void __afl_note_drop(void) {
    if (!__afl_dropped) return;
    uint64_t v = *__afl_dropped;
    if (v != __AFL_DROP_MAX) *__afl_dropped = v + 1;
}

/* ── Write guard ───────────────────────────────────────────────────────
 *
 * The target runs attacker-chosen input in this address space, so a wild
 * store from a memory bug can plant or erase edges in the segment. The
 * guard write-locks the shim's mapping and unlocks it only around the
 * shim's own stores:
 *
 *     target code ── store ──> segment          SIGSEGV (locked)
 *     shim hook   ── open ── store ── close     ok
 *
 *   PKEY      x86 protection key, WD bit set in PKRU. open/close are
 *             RDPKRU/WRPKRU (userspace, no syscall). PKRU is per thread:
 *             threads that predate pkey_alloc keep the default PKRU,
 *             which access-disables the new key (reads fault too).
 *   MPROTECT  same brackets via mprotect, two syscalls per edge: proves
 *             every write site is bracketed on hosts without PKU.
 *   OFF       default; also when pkey_alloc is refused (no PKU).
 *
 * Opt-in: __AFL_WGUARD=pkey|mprotect, set by --shm-write-guard.
 *
 * open() returns the previous PKRU and close() restores it, so nesting
 * and signal handlers (which run with the kernel's default PKRU) restore
 * the state they found. Reads stay allowed while locked, except under the
 * default PKRU (signal handlers, threads predating pkey_alloc).
 *
 * Not covered: the fuzzer's own mapping of the segment in in-process
 * modes, which shares this address space and stays writable. */
enum { __AFL_WGUARD_OFF, __AFL_WGUARD_PKEY, __AFL_WGUARD_MPROTECT };

static int      __afl_wguard_mode  = __AFL_WGUARD_OFF;
static int      __afl_wguard_pkey  = -1;
static uint32_t __afl_wguard_bits  = 0;      /* AD|WD bits of our key in PKRU */
static void    *__afl_wguard_base  = NULL;   /* MPROTECT: locked region */
static size_t   __afl_wguard_len   = 0;
static uint32_t __afl_wguard_depth = 0;      /* MPROTECT: open nesting, all threads */
static __thread uint32_t __afl_wguard_tdepth = 0;  /* this thread's share of it */

#if defined(__x86_64__)
__AFL_NO_COV __attribute__((always_inline))
static inline uint32_t __afl_rdpkru(void) {
    uint32_t eax, edx;
    __asm__ volatile(".byte 0x0f,0x01,0xee" : "=a"(eax), "=d"(edx) : "c"(0));
    return eax;
}

__AFL_NO_COV __attribute__((always_inline))
static inline void __afl_wrpkru(uint32_t v) {
    __asm__ volatile(".byte 0x0f,0x01,0xef" : : "a"(v), "c"(0), "d"(0) : "memory");
}
#endif

/* MPROTECT slow path. Out of line and uninstrumented: inlined into an
 * instrumented caller, a coverage callback lands between the depth bump
 * and the mprotect and writes into a still-locked mapping.
 *
 * The count is atomic: threads share it, and a lost ++/-- left it stuck
 * (segment writable for good) or hit 0 early. Residual: a thread opening
 * while another's 0->1 mprotect is in flight can store before it lands. */
__attribute__((noinline, cold))
__AFL_NO_COV static void __afl_wguard_mp_open(void) {
    __afl_wguard_tdepth++;
    if (__atomic_fetch_add(&__afl_wguard_depth, 1, __ATOMIC_ACQ_REL) == 0)
        mprotect(__afl_wguard_base, __afl_wguard_len, PROT_READ | PROT_WRITE);
}

__attribute__((noinline, cold))
__AFL_NO_COV static void __afl_wguard_mp_close(void) {
    __afl_wguard_tdepth--;
    if (__atomic_sub_fetch(&__afl_wguard_depth, 1, __ATOMIC_ACQ_REL) == 0)
        mprotect(__afl_wguard_base, __afl_wguard_len, PROT_READ);
}

/* open() token: 0 = nothing to undo, so close() tests a register instead
 * of reloading the mode. PKEY carries the saved PKRU in the low 32 bits. */
typedef uint64_t __afl_wtok_t;
#define __AFL_WTOK_PKEY     (1ull << 32)
#define __AFL_WTOK_MPROTECT (1ull << 33)

__AFL_NO_COV __attribute__((always_inline))
static inline __afl_wtok_t __afl_wguard_open(void) {
    if (__builtin_expect(__afl_wguard_mode == __AFL_WGUARD_OFF, 1)) return 0;
#if defined(__x86_64__)
    if (__afl_wguard_mode == __AFL_WGUARD_PKEY) {
        uint32_t saved = __afl_rdpkru();
        __afl_wrpkru(saved & ~__afl_wguard_bits);
        return __AFL_WTOK_PKEY | saved;
    }
#endif
    __afl_wguard_mp_open();
    return __AFL_WTOK_MPROTECT;
}

__AFL_NO_COV __attribute__((always_inline))
static inline void __afl_wguard_close(__afl_wtok_t tok) {
    if (__builtin_expect(!tok, 1)) return;
#if defined(__x86_64__)
    if (tok & __AFL_WTOK_PKEY) {
        __afl_wrpkru((uint32_t)tok);
        return;
    }
#endif
    __afl_wguard_mp_close();
}

/* Out-of-line brackets for cold instrumented callers (reset, distance
 * tail). Inlined there, the mode branches become coverage edges that
 * differ between guard modes. */
__attribute__((noinline))
__AFL_NO_COV static __afl_wtok_t __afl_wguard_open_cold(void) {
    return __afl_wguard_open();
}

__attribute__((noinline))
__AFL_NO_COV static void __afl_wguard_close_cold(__afl_wtok_t tok) {
    __afl_wguard_close(tok);
}

/* Guard state at a guarded call's entry, restored by __afl_wguard_land
 * when the call escapes by siglongjmp. The jump skips every close() between
 * the fault and the landing: MPROTECT keeps the brackets this thread left
 * open (segment writable), PKEY keeps the signal handler's default PKRU
 * (our key access-disabled: the next read of the segment faults).
 *
 *   PKEY      __AFL_WTOK_PKEY | PKRU
 *   else      this thread's open-bracket count                        */
__attribute__((noinline))
__AFL_NO_COV static uint64_t __afl_wguard_snap(void) {
#if defined(__x86_64__)
    if (__afl_wguard_mode == __AFL_WGUARD_PKEY) return __AFL_WTOK_PKEY | __afl_rdpkru();
#endif
    return __afl_wguard_tdepth;
}

__attribute__((noinline))
__AFL_NO_COV static void __afl_wguard_land(uint64_t snap) {
#if defined(__x86_64__)
    if (snap & __AFL_WTOK_PKEY) {
        __afl_wrpkru((uint32_t)snap);
        return;
    }
#endif
    uint32_t lost = __afl_wguard_tdepth - (uint32_t)snap;
    if (!lost) return;
    __afl_wguard_tdepth = (uint32_t)snap;
    if (__atomic_sub_fetch(&__afl_wguard_depth, lost, __ATOMIC_ACQ_REL) == 0)
        mprotect(__afl_wguard_base, __afl_wguard_len, PROT_READ);
}

/* Lock [p, p+len) with protection key; 0 on success. The key is allocated
 * once and reused by a re-attach. pkey_alloc sets WD in this thread's PKRU,
 * and threads created later inherit it. */
__attribute__((noinline))
__AFL_NO_COV static int __afl_wguard_pkey_arm(void *p, size_t len) {
#if defined(__x86_64__) && defined(SYS_pkey_alloc) && defined(SYS_pkey_mprotect)
    if (__afl_wguard_pkey < 0) {
        long k = syscall(SYS_pkey_alloc, 0, PKEY_DISABLE_WRITE);
        if (k < 0) return -1;
        __afl_wguard_pkey = (int)k;
        __afl_wguard_bits = 3u << (2 * (unsigned)k);
    }
    return (int)syscall(SYS_pkey_mprotect, p, len, PROT_READ | PROT_WRITE, __afl_wguard_pkey);
#else
    (void)p; (void)len;
    return -1;
#endif
}

/* An explicitly requested guard that could not be armed must not fail
 * silently: the run continues unguarded, which is exactly the state the
 * user asked not to be in (2026-11-24 review F5). write(2), as every
 * other loud failure here; the wording avoids the crash-scanner tokens. */
__attribute__((noinline, cold))
__AFL_NO_COV static void __afl_wguard_arm_fail(const char *want) {
    char msg[128];
    int n = snprintf(msg, sizeof(msg),
                     "__afl_shim: __AFL_WGUARD=%.16s could not be armed"
                     " -- coverage unguarded\n", want);
    if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
}

/* Arm the guard on a freshly attached segment. Opt-in via __AFL_WGUARD
 * (fuzzer-tool --shm-write-guard): "pkey" or "mprotect"; unset or empty
 * leaves it off quietly, any other value or a failed arm says so. */
__attribute__((noinline))
__AFL_NO_COV static void __afl_wguard_arm(void *p, size_t len) {
    long page = sysconf(_SC_PAGESIZE);
    if (page > 0) len = (len + (size_t)page - 1) & ~((size_t)page - 1);

    const char *want = getenv("__AFL_WGUARD");
    __afl_wguard_mode = __AFL_WGUARD_OFF;
    if (!want || !want[0]) return;

    if (strcmp(want, "mprotect") == 0) {
        /* A re-attach keeps the count: zeroed under another thread's open
         * bracket, its close wrapped it and every later open skipped the
         * unlock. Left writable while brackets are open; the last close
         * locks the new mapping. */
        __afl_wguard_base = p;
        __afl_wguard_len  = len;
        int open_brackets = __atomic_load_n(&__afl_wguard_depth, __ATOMIC_ACQUIRE) != 0;
        if (!open_brackets && mprotect(p, len, PROT_READ) != 0) {
            __afl_wguard_arm_fail(want);
            return;
        }
        __afl_wguard_mode = __AFL_WGUARD_MPROTECT;
        return;
    }

    if (strcmp(want, "pkey") == 0) {
        if (__afl_wguard_pkey_arm(p, len) == 0) {
            __afl_wguard_mode = __AFL_WGUARD_PKEY;
            return;
        }
        __afl_wguard_arm_fail(want);   /* no PKU, or keys exhausted */
        return;
    }

    /* An explicit value that armed nothing: a typo, not an off. */
    __afl_wguard_arm_fail(want);
}

/* Per-iteration state */
static uint64_t  __afl_path_hash_acc = 0;       /* rolling path hash accumulator */
static uint32_t  __afl_max_stack_depth = 0;     /* max stack depth this iteration */
static uintptr_t __afl_stack_base = 0;          /* frame address of first sample this iteration */
static uint64_t  __afl_iter_edge_count = 0;     /* new-slot insertions this iteration */
static uint64_t  __afl_total_edge_count = 0;    /* cumulative slot claims, never reset */
static uint8_t   __afl_generation = 0;          /* generation counter for tag-based reset */

/* ── SHM attachment ──────────────────────────────────────────────────── */

/* Parse a SysV segment id from the environment: ASCII digits only, fits
 * an int. -1 otherwise. atoi() could not fail: "123junk" attached segment
 * 123 and "banana" attached segment 0. Digits only, as AFL_MAP_SIZE:
 * strtol alone accepted " 123" and "+123". */
__AFL_GCC_NO_COV static int __afl_parse_shmid(const char *s) {
    for (const char *q = s; *q; q++)
        if (*q < '0' || *q > '9') return -1;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v < 0 || v > INT_MAX) return -1;
    return (int)v;
}

/* Set once a segment has been refused. adapters/inprocess.py retries
 * __afl_map_shm() when __afl_area is still NULL after load (for the case
 * where the environment arrived late); a refusal is final for that id, so
 * the retry must not print and count it again. A different id (the next
 * resize) is a new request. The id is kept as a hash of the whole string:
 * a 32-byte copy never matched a longer id, so each retry re-counted it. */
static int      __afl_shm_refused = 0;
static uint64_t __afl_shm_refused_id = 0;

#define __AFL_FNV_OFFSET 1469598103934665603ULL
#define __AFL_FNV_PRIME  1099511628211ULL

/* FNV-1a of a NUL-terminated string. */
__AFL_GCC_NO_COV static uint64_t __afl_str_hash(const char *s) {
    uint64_t h = __AFL_FNV_OFFSET;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * __AFL_FNV_PRIME;
    return h;
}

/* Retired segments, kept mapped. A resize or refusal unpublishes the old
 * segment, but a target thread that loaded __afl_area before may still be
 * mid-edge in it; shmdt would turn that store into a SEGV blamed on the
 * input. Ring of __AFL_SHM_GRAVE: the oldest is detached only when a new
 * one needs its slot, so a writer would have to stall across that many
 * re-attaches to hit an unmapped segment. Python only grows the table
 * (shm.py resize), so the retired bytes are bounded by GRAVE times the
 * live segment, and stay below it under geometric growth. */
#ifndef __AFL_SHM_GRAVE
#  define __AFL_SHM_GRAVE 32
#endif
static void    *__afl_shm_grave[__AFL_SHM_GRAVE];
static uint32_t __afl_shm_grave_next = 0;

/* Single-threaded by design (2026-11-24 review noted the unguarded
 * increments): every caller -- __afl_shm_detach and the refusal paths --
 * runs under __afl_auto_init's attach, which the Python side drives from
 * one thread while the target is stopped at a breakpoint or between
 * execs; a resize never races another. The ++ and the slot store are
 * therefore plain, and MUST stay plain: a lock here could be re-entered
 * from a preload constructor (no pthread guarantees yet), and torn slot
 * writes are what the grave exists to prevent. If attach ever becomes
 * concurrent, this ring needs a CAS cursor and slot exchange, not a
 * mutex -- __atomic_compare_exchange on grave_next and, on the winner,
 * an exchange of the slot. */
__AFL_GCC_NO_COV static void __afl_shm_retire(void *seg) {
    if (!seg) return;
    void **slot = &__afl_shm_grave[__afl_shm_grave_next++ % __AFL_SHM_GRAVE];
    if (*slot) shmdt(*slot);
    *slot = seg;
}

/* Segment this shim shmat'd, NULL when none, and its id. Kept apart from
 * __afl_area, which the forkserver and inprocess.py's fallback repoint. */
static void *__afl_shm_seg = NULL;
static int   __afl_shm_seg_id = -1;

/* Coverage off: unpublish the table, then retire the segment. Area first
 * -- every recording path but the leaf guard tests it before anything else.
 * The header and bitmap pointers stay on the retired segment, mapped until
 * GRAVE later re-attaches (each repoints them): NULLed, a thread between
 * its check and its load faulted, blamed on the input. */
__AFL_GCC_NO_COV static void __afl_shm_detach(void) {
    void *seg = __afl_shm_seg;
    if (!seg) return;
    __afl_fast = 0;
    __atomic_store_n(&__afl_area, NULL, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __afl_wguard_mode = __AFL_WGUARD_OFF;
    __afl_shm_seg     = NULL;
    __afl_shm_seg_id  = -1;
    __afl_shm_retire(seg);
}

/* Refusing a re-attach detaches the old segment rather than keeping it:
 * the fuzzer has already removed it, so edges written there are lost while
 * health reports "attached". Detached, the state is the one a refused
 * first attach leaves -- coverage off, reported. */
__AFL_GCC_NO_COV static void __afl_refuse_shm(const char *id) {
    __afl_shm_refused = 1;
    __afl_shm_refused_id = __afl_str_hash(id);
    __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
    __afl_shm_detach();
}

__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __afl_map_shm(void) {
    char *id = getenv("__AFL_SHM_ID");
    if (!id) return;   /* not under the fuzzer — silence is correct here */
    if (__afl_shm_refused && __afl_str_hash(id) == __afl_shm_refused_id) return;
    __afl_fast = 0;    /* everything below may change what it vouches for */

    /* Past this point the fuzzer has explicitly asked for coverage, so a
     * failure must not be silent. It used to be: all three early returns
     * below left __afl_area NULL, the target then ran to completion and
     * exited 0 having recorded nothing, and the fuzzer read back an
     * all-zero header indistinguishable from "the child never wrote".
     * That is the whole of the "Loose thread" from the 2026-08 edge-coverage
     * analysis -- three sightings across ~50 runs, unresolvable each time
     * because neither side left a trace. Its surviving remnant is item (G)
     * in docs/handover/handover_done_2026-09-06.md §1; the
     * analysis document itself no longer exists (see the round-13 entry in
     * that file's "What was removed").
     *
     * write(2) rather than fprintf: this runs from a constructor, before
     * the target's own stdio setup, and may run inside a forkserver child.
     * The wording deliberately contains none of the tokens
     * ExecutionRunner.is_crash() scans stderr for (SIGSEGV, SIGABRT,
     * SIGFPE, SIGBUS, "Segmentation fault", "Aborted"), so a diagnostic
     * cannot be misread as a crashing input. */

    /* strtol, not atoi: atoi cannot fail. It returns 0 for "0", for "" and
     * for "banana" alike, so the only malformed id the old `shmid < 0`
     * guard could catch was an explicitly negative one. Everything else
     * fell through to shmat() and came back as an attach failure
     * ("shmat(0) failed: Invalid argument") rather than as the parse
     * failure it actually was -- a diagnostic pointing at the wrong half
     * of the operation. That is what
     * TestAttachFailureIsLoud::test_unparseable_id_is_reported was seeing:
     * it passes "0", which atoi happily accepts.
     *
     * Reachable outside the test: __AFL_SHM_ID is inherited across exec,
     * so anything that truncates or clobbers the environment yields a
     * malformed id, not a negative one.
     *
     * 0 itself is *not* rejected here. It is syntactically a valid id, and
     * the kernel can hand one out (ipc ids start at seq 0), so refusing it
     * would trade this bug for a rarer one. A bogus 0 still fails loudly,
     * one line down, at shmat. */
    int shmid = __afl_parse_shmid(id);
    if (shmid < 0) {
        char msg[128];
        int n = snprintf(msg, sizeof(msg),
                         "__afl_shim: __AFL_SHM_ID=%.32s is not a valid segment id"
                         " -- coverage disabled\n", id);
        if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
        __afl_refuse_shm(id);
        return;
    }

    /* Read map size from environment.  AFL_MAP_SIZE is the number of
     * hash table entries (not bytes).  The Python side allocates SHM as
     * SHM_TABLE_OFFSET + AFL_MAP_SIZE * sizeof(struct __afl_entry) bytes,
     * plus the 16-byte distance tail.                                      */
    /* Strict parse: atoi("-5") became a 4-billion-entry map and every
     * probe wrote past the segment. Unset, "" and "0" keep the size in
     * effect: the default, or the previous attach's. Parsed into a local,
     * published with the table below, so no other thread sees the new size
     * before the new table. Shared helper now, as every other env knob;
     * UINT32_MAX cap -- this is the one value that legitimately reaches it. */
    uint32_t map_size = __afl_map_size;
    char *size_str = getenv("AFL_MAP_SIZE");
    if (size_str && size_str[0]) {
        long long s = __afl_env_num_max(size_str, UINT32_MAX);
        if (s < 0) {
            char msg[128];
            int n = snprintf(msg, sizeof(msg),
                             "__afl_shim: AFL_MAP_SIZE=%.32s is not a valid entry count"
                             " -- coverage disabled\n", size_str);
            if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
            __afl_refuse_shm(id);
            return;
        }
        if (s > 0)
            map_size = (uint32_t)s;
    }

    /* SHM was allocated as header bytes + table bytes. Check the arithmetic
     * first: on a 32-bit build a valid uint32 map size overflows size_t before
     * IPC_STAT gets to reject the segment. */
    const size_t tail_bytes = (__AFL_DISTANCE_MODE ? 2 * sizeof(uint64_t) : 0);
    if ((size_t)map_size >
        (SIZE_MAX - SHM_TABLE_OFFSET - tail_bytes) / sizeof(struct __afl_entry)) {
        char msg[128];
        int n = snprintf(msg, sizeof(msg),
                         "__afl_shim: AFL_MAP_SIZE=%u overflows the address space"
                         " -- coverage disabled\n", map_size);
        if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
        __afl_refuse_shm(id);
        return;
    }
    /* The segment already held is reused, not mapped again: retiring it
     * would leave two mappings of one segment. */
    int reuse = __afl_shm_seg && shmid == __afl_shm_seg_id;
    void *p = reuse ? __afl_shm_seg : shmat(shmid, NULL, 0);
    if (p == (void *)-1) {
        char msg[160];
        int n = snprintf(msg, sizeof(msg),
                         "__afl_shim: shmat(%d) failed: %.64s"
                         " -- coverage disabled\n", shmid, strerror(errno));
        if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
        __afl_refuse_shm(id);
        return;
    }

    /* The segment must hold the table AFL_MAP_SIZE promises. A mismatch
     * (bytes passed for entries, a foreign segment) otherwise writes past
     * the end: a SIGSEGV blamed on the input, or silent corruption.
     * IPC_STAT failing leaves the size unverified, so the segment is
     * refused like an undersized one. */
    struct shmid_ds ds;
    size_t need = SHM_TABLE_OFFSET + (size_t)map_size * sizeof(struct __afl_entry)
                + tail_bytes;
    int stat_ok = shmctl(shmid, IPC_STAT, &ds) == 0;
    if (!stat_ok) ds.shm_segsz = 0;
    if (!stat_ok || (size_t)ds.shm_segsz < need) {
        char msg[192];
        int n = snprintf(msg, sizeof(msg),
                         "__afl_shim: segment %d is %zu bytes, %u entries need %zu"
                         " -- too small, coverage disabled\n",
                         shmid, (size_t)ds.shm_segsz, map_size, need);
        if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
        if (!reuse) shmdt(p);   /* never published; a reused one is retired */
        __afl_refuse_shm(id);
        return;
    }

    /* Runtime ctx switch; see __afl_ctx_on. */
    {
        const char *cx = getenv("__AFL_CTX_SENSITIVE");
        if (cx && cx[0] && !cx[1] && (cx[0] == '0' || cx[0] == '1')) {
            __afl_ctx_on = cx[0] == '1' && __AFL_CTX_BITS > 0;
        } else if (cx && cx[0]) {
            char msg[128];
            int n = snprintf(msg, sizeof(msg),
                             "__afl_shim: __AFL_CTX_SENSITIVE=%.16s is not 0 or 1"
                             " -- ignored, ctx=%d\n", cx, __afl_ctx_on);
            if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
        }
    }

    /* Runtime stack-depth switch; see __afl_stack_on. */
    {
        const char *sd = getenv("__AFL_STACK_DEPTH");
        if (sd && sd[0] && !sd[1] && (sd[0] == '0' || sd[0] == '1')) {
            __afl_stack_on = sd[0] == '1';
        } else if (sd && sd[0]) {
            char msg[128];
            int n = snprintf(msg, sizeof(msg),
                             "__afl_shim: __AFL_STACK_DEPTH=%.16s is not 0 or 1"
                             " -- ignored, stack depth=%d\n", sd, __afl_stack_on);
            if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
        }
    }

    /* Edge table starts after the front region */
    uint8_t *base = (uint8_t *)p;
    uint64_t *touched = NULL;

    /* Optional touched-slot bitmap. Enabled only when the segment is big
     * enough to hold it after the tail; the magic is how the fuzzer learns
     * this shim fills it (an older shim never writes it). Written before
     * the mapping is write-locked below. */
    {
        size_t tail_end = SHM_TABLE_OFFSET
                        + (size_t)map_size * sizeof(struct __afl_entry)
                        + SHM_TAIL_BYTES;
        /* Size the optional bitmap without overflowing size_t. */
        size_t words = (size_t)map_size / 64 + (((size_t)map_size % 64) != 0);
        int bm_size_ok = words <= (SIZE_MAX - SHM_TOUCHED_HEADER) / sizeof(uint64_t);
        size_t bm_bytes = bm_size_ok ? SHM_TOUCHED_HEADER + words * sizeof(uint64_t) : 0;
        int bm_end_ok = bm_size_ok && tail_end <= SIZE_MAX - bm_bytes;
        if (bm_end_ok && shmctl(shmid, IPC_STAT, &ds) == 0 &&
            (size_t)ds.shm_segsz >= tail_end + bm_bytes) {
            /* A reused mapping is already write-locked, and carries it. */
            if (!reuse) memcpy(base + tail_end, SHM_TOUCHED_MAGIC, SHM_TOUCHED_HEADER);
            touched = (uint64_t *)(base + tail_end + SHM_TOUCHED_HEADER);
            const char *ta = getenv("__AFL_TOUCHED_ATOMIC");
            if (ta && ta[0] && !ta[1] && (ta[0] == '0' || ta[0] == '1')) {
                __afl_touched_atomic = ta[0] == '1';
            } else if (ta && ta[0]) {
                /* A typo must not silently pick a mode the user did not ask for. */
                char msg[128];
                int n = snprintf(msg, sizeof(msg),
                                 "__afl_shim: __AFL_TOUCHED_ATOMIC=%.16s is not 0 or 1"
                                 " -- ignored, atomic=%d\n", ta, __afl_touched_atomic);
                if (n > 0) { ssize_t w = write(2, msg, (size_t)n); (void)w; }
            }
        }
    }

    /* Publish header pointers and table, then the size (release). Edge
     * paths load the size first (acquire, __afl_home_slot/map_from_home)
     * and the table after, so:
     *
     *   size new  ->  table new                 (release/acquire)
     *   size old  ->  table old or new, and new holds old's slots
     *
     * The second line needs a growing table: Python only grows it (shm.py
     * resize). A shrinking re-attach is safe only with no concurrent
     * writer. No dark window: a FAST-path edge never sees a NULL table. */
    void *old_seg = __afl_shm_seg;
    /* One pointer per field; see the layout map above. */
    __afl_stack_depth = (uint32_t *)(base + SHM_STACK_DEPTH_OFFSET);
    __afl_gen_word    = (uint32_t *)(base + SHM_GENERATION_OFFSET);
    __afl_path_hash   = (uint64_t *)(base + SHM_PATH_HASH_OFFSET);
    __afl_edge_count  = (uint64_t *)(base + SHM_EDGE_COUNT_OFFSET);
    __afl_dropped     = (uint64_t *)(base + SHM_DROP_OFFSET);
    __afl_touched     = touched;
    __afl_shm_seg     = p;
    __afl_shm_seg_id  = shmid;
    __atomic_store_n(&__afl_area, (struct __afl_entry *)(base + SHM_TABLE_OFFSET),
                     __ATOMIC_RELAXED);
    __atomic_store_n(&__afl_map_size, map_size, __ATOMIC_RELEASE);

    /* Write-lock the mapping; shim stores go through open/close. After the
     * publish: arming retargets the guard, and the old table must not be
     * written once it is. */
    size_t seg_len = need;
    if (shmctl(shmid, IPC_STAT, &ds) == 0) seg_len = (size_t)ds.shm_segsz;
    __afl_wguard_arm(p, seg_len);

    /* A resize re-attach: nothing new points into the old mapping, but a
     * writer mid-edge may, so it is retired, not detached. */
    if (old_seg != p) __afl_shm_retire(old_seg);

    /* Nothing is published here. Attach used to write the ctx width into
     * the segment, and the mask it used to do so zeroed the fuzzer's
     * generation tag on every execution. The write is gone rather than
     * merely corrected: the segment copy of the ctx width had no reader
     * outside the test suite, and the value is already available to the
     * fuzzer before the target has ever run, from the __afl_ctx_bits_N
     * marker symbol that elf.detect_ctx_bits() reads -- which is the source
     * the sizing path actually uses, because sizing happens before the
     * first execution. A field with no reader and a second writer on a word
     * someone else owns is a hazard with no upside.
     *
     * The consequence worth stating: this shim now never writes the
     * generation word at all on the attach path, so that class of clobber
     * is structurally impossible here rather than fixed by a mask. */

    /* Setup code is uninstrumented (clang pragma, __AFL_GCC_NO_COV);
     * __afl_mapping only keeps a stray edge from walking frames here. */
    __afl_mapping = 1;
#if __AFL_DISTANCE_MODE
    __afl_map_dist_shm();
    __afl_map_dist_hits_shm();
    __afl_map_node_shm();
#endif
    __afl_map_block_shm();
    __afl_map_c11_shm();
    __afl_map_ijon_shm();
    __afl_mapping = 0;
    __afl_fast_refresh();
}

static void __afl_check_crash_handlers(void);

/* Call-context collapse detector.
 *
 * __afl_caller_ctx_as() walks saved frame pointers. If the instrumented code
 * was built without them (gcc/clang -O2 default: -fomit-frame-pointer), the
 * walk does not fail: it reads the frame of whatever function last linked
 * rbp -- for a harness, main's -- passes every bounds check, and returns the
 * SAME return address for every edge. The result is a constant context:
 * valid-looking edge ids that carry no call-site information, no crash, no
 * log line. docs/learnings/2026-10-27-ctx-collapse-selfcheck.md has the
 * measurements.
 *
 * Two failure shapes, one signature. (a) rbp still holds a caller's frame
 * (nothing in the instrumented code touched it): constant context. (b) rbp
 * is a general register holding junk: the walk fails a bounds check and every
 * edge gets context 0 (flagged in CTX_BAILS). Either way the main-stack slow
 * path (the one that runs when the return address changed since the last
 * edge) ran at most once, yet at least __AFL_CTX_COLLAPSE_MIN_EDGES distinct
 * edge slots were claimed. A real target with that many edges reaches its
 * instrumented functions from more than one call site. Cost: one increment on
 * the cache-miss path and on the bail-out paths, nothing on the hit path (91%
 * of edges on ffmpeg_read).
 *
 * Limits: main-thread frames only (a target that runs entirely on a worker
 * thread is never judged), and a harness whose whole coverage sits in ONE
 * function reached from ONE call site trips it legitimately, so this is a
 * suspicion, reported as such. */
#ifndef __AFL_CTX_COLLAPSE_MIN_EDGES
#  define __AFL_CTX_COLLAPSE_MIN_EDGES 128
#endif
#define __AFL_STR2(x) #x
#define __AFL_STR(x) __AFL_STR2(x)
/* -D__AFL_CTX_CHECK=0 compiles the detector and its per-edge bookkeeping out
 * entirely, for raw-speed runs. */
#ifndef __AFL_CTX_CHECK
#  define __AFL_CTX_CHECK 1
#endif
/* Sticky flags, set by plain stores on the miss and bail paths only. Not
 * counters: a counter is a read-modify-write on one address per edge, a
 * loop-carried dependency through memory on exactly the targets this detects
 * (every edge bails) or stresses (every edge misses). Measured on a 150-call
 * chain, worst case vs the shim before the detector: inline counters +5 to
 * +10%, out-of-line counters +8 to +19%, sticky flags 0 to +5%
 * (docs/learnings/2026-10-27-ctx-collapse-selfcheck.md). */
static uint8_t __afl_ctx_walked = 0, __afl_ctx_multi = 0, __afl_ctx_bailed = 0;
__AFL_GCC_NO_COV static int __afl_ctx_collapse_suspect(void) {
#if __AFL_CTX_CHECK
    if (!__afl_ctx_on) return 0;
    /* Never saw a second context (!multi), and the walk did run at least
     * once, either through (walked: constant context) or into a bounds check
     * (bailed: junk rbp, context 0 on every edge). Neither flag set means no
     * walk happened at all, which says nothing. */
    return !__afl_ctx_multi && (__afl_ctx_walked || __afl_ctx_bailed) &&
           __afl_total_edge_count >= __AFL_CTX_COLLAPSE_MIN_EDGES;
#else
    return 0;
#endif
}

/* One stderr line per process, from an atexit hook. The tag lets
 * core/shim_health.ShimWatch.stderr() dedup it across executions. Not run by
 * forkserver children that leave through _exit(); direct mode reads the
 * CTX_COLLAPSED counter instead. */
static int __afl_ctx_reported = 0;
__AFL_GCC_NO_COV static void __afl_ctx_report_collapse(void) {
    static const char msg[] =
        "__afl_shim: call-context looks collapsed: >="
        __AFL_STR(__AFL_CTX_COLLAPSE_MIN_EDGES) " distinct edges but a "
        "single caller return address (or failed frame walks); the instrumented code was probably built "
        "without -fno-omit-frame-pointer, so edge ids carry no call-site context\n";
    if (__afl_ctx_reported || !__afl_ctx_collapse_suspect()) return;
    __afl_ctx_reported = 1;
    ssize_t w = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)w;
}

__attribute__((constructor))
__AFL_GCC_NO_COV static void __afl_ctx_arm_report(void) {
    atexit(__afl_ctx_report_collapse);
}

/* Copy up to n health counters (see __AFL_HEALTH_*) into out; returns the
 * number of fields this shim has, so a caller can detect a newer shim
 * with more fields than it asked for. out may be NULL when n == 0. */
__attribute__((visibility("default")))
__AFL_GCC_NO_COV uint32_t __afl_shim_health(uint64_t *out, uint32_t n) {
    __afl_check_crash_handlers();
    __afl_health[__AFL_HEALTH_CTX_COLLAPSED] = (uint64_t)__afl_ctx_collapse_suspect();
    __afl_health[__AFL_HEALTH_CTX_RA_CHANGES] =
        __afl_ctx_walked ? (__afl_ctx_multi ? 2u : 1u) : 0u;
    __afl_health[__AFL_HEALTH_CTX_BAILS] = __afl_ctx_bailed;
    __afl_health[__AFL_HEALTH_ATTACHED] = __afl_area != NULL;
    __afl_health[__AFL_HEALTH_MAP_ENTRIES] = __afl_map_size;
    __afl_health[__AFL_HEALTH_WGUARD] = (uint64_t)__afl_wguard_mode;
    for (uint32_t i = 0; i < n && i < __AFL_HEALTH_FIELDS; i++)
        out[i] = __afl_health[i];
    return __AFL_HEALTH_FIELDS;
}

/* ── Call-stack-sensitive context ───────────────────────────────────────
 *
 * Plain prev_loc^cur_loc coverage is call-site-blind: a shared-library
 * function (or any statically-shared code path — inlined helper reused
 * across TUs, common error path, etc.) produces the IDENTICAL edge_id
 * sequence no matter which caller reached it. Two bugs only reachable
 * through different callers of the same library function look like one
 * bug to the fuzzer, and the search never learns that "reach it via
 * caller A" and "reach it via caller B" are different frontiers worth
 * exploring separately.
 *
 * __afl_get_caller_ctx() recovers a cheap 1-level call-stack context: the
 * return address of whoever called the function that CONTAINS the
 * current edge (not the edge's own PC — that's already cur_loc).
 *
 * Both call sites that invoke __afl_map_loc() are real (non-inlined)
 * functions: __sanitizer_cov_trace_pc_guard() and __sanitizer_cov_trace_pc().
 * __afl_map_loc() (and its public
 * __afl_map_edge() wrapper) itself is always_inline, so it never introduces its
 * own stack frame — from the CPU's point of view, this code still runs
 * inside trace_pc_guard/trace_pc's frame regardless of the C-level call
 * boundary. Frame 0 from that vantage is trace_pc_guard's own return
 * address, i.e. the instrumented call site within the CURRENT function —
 * that's redundant with cur_loc, already captured by *guard. Frame 1
 * walks one further: the return address saved in the CURRENT function's
 * own frame, i.e. the call site of whoever called the function this edge
 * lives in. That's the missing signal — which caller reached this shared
 * code — and it stays constant for every edge hit during that one
 * invocation, exactly like AFL++'s CTX instrumentation.
 *
 * Caveats (real, not hidden):
 *   - **Wants an intact frame-pointer chain. Default clang/gcc builds
 *     omit frame pointers (-O1/-O2, x86-64); the walk below is hardened
 *     (bounds-checked single hop) so such builds do not SEGV, but the
 *     context is then junk-or-zero rather than a real caller. Meaningful
 *     disambiguation demands -fno-omit-frame-pointer on every TU —
 *     tools/build_targets.sh applies it to every shim build.**
 *   - A tail call elides its own frame, so a tail-called function's true
 *     "caller of my caller" becomes invisible and two distinct call
 *     chains can collapse onto the same ctx. That under-disambiguates
 *     (fewer distinct edges than the ideal) rather than fabricating a
 *     false edge — the same conservative failure mode AFL++ accepts.
 *   - Build with `-D__AFL_CTX_SENSITIVE=0` to fall back to the old
 *     2-term hash exactly (e.g. to keep byte-for-byte corpus/edge_id
 *     compatibility with a pre-context session).                        */

/* __AFL_CTX_SENSITIVE and __AFL_CTX_BITS are configured at the top of this
 * file: __afl_map_shm() (above) reads __AFL_CTX_BITS for the runtime
 * switch, and the __afl_ctx_bits_N marker advertises the width. The
 * segment no longer carries it. The caveats that govern whether you
 * should turn this on are documented immediately above. */

/* COMPCOV (cmplog builds) reuses the base-relative helpers below for its
 * site keys; the context walk shares them. */
/* dladdr()/Dl_info, for __afl_ctx_resolve_base() below. Included here
 * (rather than assumed from the __AFL_DISTANCE_MODE include further up)
 * because CTX_SENSITIVE and DISTANCE_MODE are independently-gated default-on
 * channels -- a build with -D__AFL_DISTANCE_MODE=0 must not lose this
 * declaration. <dlfcn.h>'s own include guard makes a second #include here
 * a no-op when both channels are on. */
#include <dlfcn.h>

/* ── ASLR-invariant caller context, opt-in ────────────────────────────
 *
 * dladdr() walks the link map, so it is too slow to call on every trace_pc
 * hit -- cache resolved bases in a small direct-mapped table keyed by `ra`.
 * The set of distinct return addresses is compile-time-bounded (one per
 * call site in the binary), so a slot collision just costs one redundant
 * dladdr() call on the next hit; it is never a correctness problem, since
 * the `ra` tag check catches the mismatch and re-resolves. */
/* Slot count, a power of two (the index is a mask). Only used when
 * FUZZER_KEEP_ASLR=1 selects base-relative mode; the default raw-address
 * mode never reaches dladdr(). 16384 slots (256 KiB of BSS) sits on the EPS
 * plateau measured on ffmpeg 9.0.2 (clang): ~1% above the collision-free
 * dladdr() count, while 256-1024 lose 10-22% EPS and larger tables only add
 * page-fault cost. Scale to ~16x the target's distinct call sites. */
#define __AFL_CTX_CACHE_SIZE 16384
_Static_assert((__AFL_CTX_CACHE_SIZE & (__AFL_CTX_CACHE_SIZE - 1)) == 0,
               "__AFL_CTX_CACHE_SIZE must be a power of two");

static struct {
    uintptr_t ra;
    uintptr_t base;
} __afl_ctx_base_cache[__AFL_CTX_CACHE_SIZE];
/* Tag of a slot a writer holds; never a return address. */
#define __AFL_CTX_BASE_BUSY ((uintptr_t)1)

__AFL_NO_COV static inline uintptr_t __afl_ctx_resolve_base(void *ra) {
    uintptr_t key = (uintptr_t)ra;
    /* Return addresses are instruction-aligned (>=2 bytes on every arch
     * this shim targets), so the low bits never disambiguate two distinct
     * call sites -- drop them before folding into a slot index. */
    uint32_t slot = (uint32_t)((key >> 2) & (__AFL_CTX_CACHE_SIZE - 1));
    uintptr_t *tag = &__afl_ctx_base_cache[slot].ra;
    uintptr_t *val = &__afl_ctx_base_cache[slot].base;

    /* Seqlock read: tag, base, tag. Another thread may rewrite the slot
     * between the tag check and the base load; the second tag load sees
     * its cleared or new tag and falls through to dladdr. */
    if (__atomic_load_n(tag, __ATOMIC_ACQUIRE) == key) {
        uintptr_t b = __atomic_load_n(val, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(tag, __ATOMIC_RELAXED) == key) return b;
    }

    Dl_info info;
    uintptr_t base = 0;
    if (dladdr(ra, &info) && info.dli_fbase) base = (uintptr_t)info.dli_fbase;

    /* Tag claimed before base, set after: no reader pairs a tag with
     * another key's base (cf. __afl_ctx_last_ra below). One writer per
     * slot: two interleaved left tag A over base B. The loser resolves
     * uncached. */
    uintptr_t seen = __atomic_load_n(tag, __ATOMIC_RELAXED);
    if (seen == __AFL_CTX_BASE_BUSY ||
        !__atomic_compare_exchange_n(tag, &seen, __AFL_CTX_BASE_BUSY, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
        return base;
    __atomic_store_n(val, base, __ATOMIC_RELAXED);
    __atomic_store_n(tag, key, __ATOMIC_RELEASE);
    return base;
}

/* FUZZER_KEEP_ASLR is fixed for the process's whole lifetime -- adapters/
 * process.py's disable_aslr() reads it once, before any exec happens -- so
 * resolve it once here too rather than calling getenv() on every hit.
 * -1 = not yet resolved, 0 = raw-address mode (default: ASLR disabled,
 * so the raw return address is already exec-stable and relativizing it
 * would just add dladdr() cost for nothing), 1 = base-relative mode. */
static int __afl_ctx_relative_mode = -1;

/* One-time getenv, out of line: kept in the body below, it stopped clang
 * inlining the per-edge check (a call/ret per edge, ~0.3 ns). */
__attribute__((noinline, cold))
__AFL_NO_COV static int __afl_ctx_relative_init(void) {
    const char *v = getenv("FUZZER_KEEP_ASLR");
    __afl_ctx_relative_mode = (v && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    return __afl_ctx_relative_mode;
}

__AFL_NO_COV __attribute__((always_inline))
static inline int __afl_ctx_use_relative(void) {
    int mode = __afl_ctx_relative_mode;
    if (__builtin_expect(mode >= 0, 1)) return mode;
    return __afl_ctx_relative_init();
}
/* Frame-slot load ASAN cannot see. The walk's one unvalidated hop can pass
 * the range check yet land in a stack redzone; an instrumented load then
 * aborts the whole in-process fuzzer. no_sanitize("address") on the walk
 * does not help: it is always_inline, so ASAN instruments it as part of its
 * caller. Inline asm is never instrumented. The address is inside the live
 * stack window, so the raw read cannot fault. */
__AFL_NO_COV __attribute__((always_inline))
static inline void *__afl_raw_load(void *const *p) {
    void *v;
#if defined(__x86_64__)
    __asm__("movq (%1), %0" : "=r"(v) : "r"(p));
#elif defined(__aarch64__)
    __asm__("ldr %0, [%1]" : "=r"(v) : "r"(p));
#else
    v = *p;
#endif
    return v;
}

/* Upper bound (exclusive) of the calling thread's stack, resolved once per
 * thread. 0 = unresolved, 1 = resolution failed (walk disabled for the thread).
 * The 4 MiB span check below only bounds the HOP LENGTH; it says nothing about
 * whether the target of the hop is still on the stack. Near the top of a stack
 * (main thread, shallow call depth, ASLR off: only a few KiB below 0x7ffffffff000)
 * a junk saved-FP value just above `cur` passes the span check yet points past the
 * stack end -- unmapped, or non-canonical (0x800000010000), where the load raises
 * #GP / SIGSEGV from inside the coverage callback. The junk comes from any frame
 * compiled without frame pointers, where rbp is a general-purpose register
 * (ffmpeg's s337m_probe held 0x800000010000 in it). */
static __thread uintptr_t __afl_ctx_stack_hi = 0;
/* Lower bound, resolved with hi. A frame below it is off the thread stack
 * (sigaltstack, coroutine), where cfp in (cur, hi] is not known mapped. */
static __thread uintptr_t __afl_ctx_stack_lo = 0;
/* Main thread's [lo, hi) in plain globals, published by its first resolve.
 * Stacks don't overlap, so a frame inside it is on the main thread and needs
 * no TLS read. A .so reaches __afl_ctx_stack_* through __tls_get_addr on
 * every edge (ffmpeg_read: -22 Ir/edge, -15% wall-clock); initial-exec TLS
 * is not an option, the shim's TLS block exceeds glibc's dlopen surplus. */
static uintptr_t __afl_ctx_main_lo = 0;
static uintptr_t __afl_ctx_main_hi = 0;
/* Main thread's last walk: return address -> ctx. ctx is a pure function of
 * ra, and 91% of consecutive ffmpeg_read edges read the same ra, so a hit
 * skips the base lookup and the mix. Main stack only: other threads never
 * read or write it. Written ra = 0, ctx, ra, so a signal handler on the main
 * stack never pairs a new ra with an old ctx. */
static uintptr_t __afl_ctx_last_ra  = 0;
static uintptr_t __afl_ctx_last_ctx = 0;
/* Last caller frame that passed the main-stack checks. Every value stored
 * was validated, and the main stack never unmaps, so a match skips the bound
 * loads; ra still decides the hit. */
static uintptr_t __afl_ctx_last_cfp = 0;

__AFL_NO_COV __attribute__((noinline))
static uintptr_t __afl_ctx_resolve_stack_hi(void) {
    uintptr_t hi = 1;
    __afl_ctx_stack_hi = 1;   /* re-entrancy: pthread_getattr_np may malloc */
    pthread_attr_t a;
    if (pthread_getattr_np(pthread_self(), &a) == 0) {
        void *lo = NULL;
        size_t sz = 0;
        if (pthread_attr_getstack(&a, &lo, &sz) == 0 && sz) {
            hi = (uintptr_t)lo + sz;
            __afl_ctx_stack_lo = (uintptr_t)lo;
        }
        pthread_attr_destroy(&a);
    }
    __afl_ctx_stack_hi = hi;
    if (hi > 1 && (pid_t)syscall(SYS_gettid) == getpid()) {
        __afl_ctx_main_lo = __afl_ctx_stack_lo;
        __afl_ctx_main_hi = hi;
    }
    return hi;
}

/* Collapse-detector bookkeeping: plain byte stores, no call, no
 * read-modify-write (see the flags' comment above __afl_ctx_collapse_suspect).
 * A miss with a nonzero last_ra means a second distinct caller; the load is
 * on the miss path only, the hit path is what it was before the detector. */
#if __AFL_CTX_CHECK
#  define __AFL_CTX_NOTE_BAIL() (__afl_ctx_bailed = 1)
#  define __AFL_CTX_NOTE_MISS()                                                     \
    do {                                                                            \
        __afl_ctx_walked = 1;                                                       \
        if (__afl_raw_load((void *const *)&__afl_ctx_last_ra)) __afl_ctx_multi = 1; \
    } while (0)
#else
#  define __AFL_CTX_NOTE_BAIL() ((void)0)
#  define __AFL_CTX_NOTE_MISS() ((void)0)
#endif
/* A failed walk: context 0 for this edge. */
#define __AFL_CTX_BAIL() do { __AFL_CTX_NOTE_BAIL(); return 0; } while (0)

__attribute__((always_inline))
static inline uint32_t __afl_caller_ctx_as(enum __afl_path path, int *off_main) {
    if (path == __AFL_PATH_ANY && (__afl_mapping || !__afl_ctx_on)) return 0;
    /* Safe two-level unwind.  trace-pc-guard fires at basic-block entry,
     * including a function's *entry* block before its prologue has linked
     * the frame pointer.  At that instant the second frame up is not yet
     * established, so __builtin_return_address(1) — documented as possibly
     * crashing for any nonzero argument — walks an unlinked pointer and
     * faults.  Instead we read the saved frame pointer by hand and
     * bounds-check the single unvalidated hop against the current stack
     * window, returning 0 (no context for this edge) rather than
     * dereferencing a wild pointer.  fp[0] is our own saved FP and is
     * always valid; caller_fp[1] is only read after the range check. */
    void **fp = (void **)__builtin_frame_address(0);
    if (!fp) __AFL_CTX_BAIL();  /* frame-pointer-less build: no walkable chain */
    uintptr_t cur = (uintptr_t)fp;
    void **caller_fp = (void **)__afl_raw_load(fp);   /* saved FP of the frame above */
    uintptr_t cfp = (uintptr_t)caller_fp;
    /* The stack grows down, so a genuine older frame sits at a higher
     * address than ours and within a sane single-hop span (4 MiB covers
     * any realistic frame without risking a wild read).  Anything outside
     * that window is an unlinked/garbage frame — skip context for it. */
    if (cfp <= cur || cfp - cur > (4u << 20)) __AFL_CTX_BAIL();

    /* Same validated frame, cur on the main stack (cur < cfp <= hi - 16):
     * the checks below would pass again. -0.8% Ir on a hit-heavy loop. */
    if (cfp == (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_last_cfp) &&
        cur >= (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_main_lo)) {
        void *hit = __afl_raw_load(caller_fp + 1);
        /* ctx before ra: a handler rewriting the pair between the two
         * loads then fails the ra match instead of lending its ctx. */
        void *hit_ctx = __afl_raw_load((void *const *)&__afl_ctx_last_ctx);
        if (hit && (uintptr_t)hit == (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_last_ra))
            return (uint32_t)(uintptr_t)hit_ctx;
    }

    /* Raw loads: a plain read here gets an ASAN check in every guard callback.
     * Main stack: the globals; any other stack (or before the first
     * resolve, when both are 0): this thread's TLS. */
    uintptr_t hi = (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_main_hi);
    uintptr_t lo = (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_main_lo);
    /* caller_fp[0..1] (16 bytes) must lie wholly inside this thread's stack and
     * the slot must be 8-aligned; otherwise it is junk from a frame-pointer-less
     * callee and loading it can fault. */
    int main_stack = cur >= lo && cur < hi;
    if (main_stack) {
        /* Main stack: lo <= cur < hi already, so only the hop is checked. */
        if ((cfp & 7u) || cfp > hi - 16) __AFL_CTX_BAIL();
    } else if (path == __AFL_PATH_LEAF) {
        *off_main = 1;   /* TLS path calls out: not in the leaf */
        return 0;
    } else {
        hi = (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_stack_hi);
        if (!hi) hi = __afl_ctx_resolve_stack_hi();
        if (hi <= 1 || (cfp & 7u) || cfp > hi - 16) __AFL_CTX_BAIL();
        /* cur >= lo with cur < cfp <= hi - 16 puts the hop inside the stack, so
         * no canonical-address test is needed (an x86 `cfp >> 47` one rejected
         * every aarch64 stack with bit 47 set). */
        if (cur < (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_stack_lo)) __AFL_CTX_BAIL();
    }
    void *ra = __afl_raw_load(caller_fp + 1);   /* return addr into caller's caller */
    if (!ra) return 0;
    void *ra_ctx = __afl_raw_load((void *const *)&__afl_ctx_last_ctx);   /* before ra, as above */
    if (main_stack && (uintptr_t)ra == (uintptr_t)__afl_raw_load((void *const *)&__afl_ctx_last_ra)) {
        __afl_ctx_last_cfp = cfp;
        return (uint32_t)(uintptr_t)ra_ctx;
    }
    /* Cache miss: the return address changed (or first walk). Flagged for
     * __afl_ctx_collapse_suspect(); this is the cold path, the hit above is not. */
    if (main_stack) __AFL_CTX_NOTE_MISS();

    /* The claim that used to sit here -- "ASLR/PIE base differences across
     * runs don't matter, we only need identical call chains WITHIN one
     * process/session to hash identically" -- only holds under a forkserver
     * model, where every child is forked from one already-randomized parent
     * and so shares its bases. adapters/process.py's disable_aslr() docstring
     * spells out why that assumption doesn't hold here: the default execution
     * path spawns a fresh process per input, ShmCoverage._seen_edge_ids in
     * the fuzzer parent persists across all of them, and under PIE+ASLR a
     * fresh exec gets a fresh base -- so the raw address below would hash
     * differently every time even for the identical call chain, and
     * is_new_coverage() would never return False. That's why ASLR is
     * disabled globally by default; this function does not by itself make
     * caller_ctx exec-stable.
     *
     * The one case that needs ASLR left on (FUZZER_KEEP_ASLR=1 -- ASAN
     * shadow-memory range collisions, see disable_aslr()) would otherwise
     * lose caller_ctx's cross-exec meaning entirely. In that case, resolve
     * `ra` to a load-base-relative offset first: link-time layout, unlike
     * the runtime load address, survives ASLR. Same trick __AFL_DISTANCE_MODE
     * already uses for __afl_base, and PtraceCoverage.record_edge uses via
     * /proc/pid/maps -- just not previously wired into this function. */
    uintptr_t addr = (uintptr_t)ra;
    if (path == __AFL_PATH_ANY && __afl_ctx_use_relative()) {
        uintptr_t base = __afl_ctx_resolve_base(ra);
        /* dladdr() failure (base == 0) falls back to the raw address --
         * degraded (exec-unstable) context for that one call site, not a
         * crash or a corrupted hash. */
        if (base) addr -= base;
    }

    /* Fold to 32 bits via a hash, not a truncation: return addresses (or
     * their base-relative offsets) in the same binary share high bits, so a
     * plain cast would collapse distinct call sites into the same low 32
     * bits far more than a real 64-bit space would. Fibonacci-hashing style
     * mix (splitmix64 finalizer) also spreads addresses that are only a few
     * bytes apart (adjacent call instructions — common for PLT stubs / thin
     * wrapper callers) into different buckets instead of adjacent ones. */
    uint64_t p = (uint64_t)addr;
    p ^= p >> 33;
    p *= 0xff51afd7ed558ccdULL;
    p ^= p >> 33;
    p *= 0xc4ceb9fe1a85ec53ULL;
    p ^= p >> 33;
    /* Mask AFTER mixing, never before: the splitmix finalizer is what
     * spreads adjacent call sites apart, so truncating its output keeps
     * that spreading while bounding the ID inflation. Masking the raw
     * return address instead would put neighbouring call instructions in
     * the same bucket, which is exactly what the mixing exists to avoid. */
    uint32_t ctx = (uint32_t)p & __AFL_CTX_MASK;
    if (main_stack) {
        __afl_ctx_last_ra = 0;
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
        __afl_ctx_last_ctx = ctx;
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
        __afl_ctx_last_ra = (uintptr_t)ra;
        /* A handler that walked between the two stores left its own ctx
         * under this ra: drop the pair. */
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
        if (__afl_ctx_last_ctx != ctx) __afl_ctx_last_ra = 0;
        __afl_ctx_last_cfp = cfp;
    }
    return ctx;
}

__attribute__((always_inline))
static inline uint32_t __afl_get_caller_ctx(void) {
    return __afl_caller_ctx_as(__AFL_PATH_ANY, NULL);
}

/* ── Fire log (debug build only) ───────────────────────────────────────
 * -D__AFL_TRACE_FIRES=1 appends every final edge_id, one decimal per line, to
 * $__AFL_FIRES_OUT: the sequence the path hash folds, so two runs can be
 * diffed fire by fire (edge-id handover P0-1). Compiled out by default --
 * a write(2) per fire. Opened lazily: guards can fire from other
 * constructors before ours. Unset or unopenable path: logging stays off. */
#ifndef __AFL_TRACE_FIRES
#define __AFL_TRACE_FIRES 0
#endif

#if __AFL_TRACE_FIRES
#include <fcntl.h>
static int __afl_fire_fd = -2;  /* -2 not yet opened, -1 off */

__AFL_NO_COV static void __afl_log_fire(uint32_t edge_id) {
    if (__afl_fire_fd == -2) {
        const char *p = getenv("__AFL_FIRES_OUT");
        __afl_fire_fd = (p && p[0]) ? open(p, O_WRONLY | O_CREAT | O_APPEND, 0644) : -1;
    }
    if (__afl_fire_fd < 0) return;
    char b[16];
    int n = snprintf(b, sizeof b, "%u\n", edge_id);
    if (n > 0) { ssize_t w = write(__afl_fire_fd, b, (size_t)n); (void)w; }
}
#endif

/* ── Edge recording (open-addressing hash table) ───────────────────────
 *
 * Hash: edge_id = caller_ctx ^ prev_loc ^ cur_loc  (__AFL_CTX_SENSITIVE=1)
 *       edge_id = prev_loc ^ cur_loc               (__AFL_CTX_SENSITIVE=0)
 * caller_ctx disambiguates identical prev_loc^cur_loc sequences reached
 * through different call chains (e.g. the same shared-library function
 * invoked from two different call sites) — see __afl_get_caller_ctx().
 * Probe: linear probing from edge_id % map_size until we find a matching
 *        edge_id or an empty slot (edge_id == 0).                       */

/* Location width shared by guard ids and hand-written __afl_map_edge ids;
 * widened by __sanitizer_cov_trace_pc_guard_init (see "Guard numbering").
 * 16 bits is the floor for manual-only (gcc, no trace-pc-guard) builds,
 * whose wrappers carry tens of hand-picked ids. */
static uint32_t __afl_loc_mask = 0xFFFFu;

__AFL_NO_COV static inline uint32_t __afl_guard_mix(uint64_t x);

/* Edge id for cur_loc: n-gram / previous-location hash, optionally
 * XORed with the caller context. May return 0 -- caller remaps it. */
__attribute__((always_inline))
static inline uint32_t __afl_edge_hash_as(uint32_t cur_loc, enum __afl_path path) {
#if __AFL_NGRAM_K > 2
    /* FNV-1a over the k−1 ring slots (oldest→newest from __afl_prev_idx)
     * then cur_loc. Order-sensitive and cheap (2 ops/slot); XOR chains go
     * commutative and lose path direction once k>2. */
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < (uint32_t)(__AFL_NGRAM_K - 1); i++) {
        h ^= __afl_prev_locs[(__afl_prev_idx + i) % (__AFL_NGRAM_K - 1)];
        h *= 16777619u;
    }
    h ^= cur_loc;
    h *= 16777619u;
    if (path == __AFL_PATH_ANY && __builtin_expect(__ijon_edges, 0))
        h ^= __ijon_state & __afl_loc_mask;   /* IJON_STATE */
    return __afl_caller_ctx_as(path, NULL) ^ h;
#else
    /* IJON_STATE: state ^ (prev ^ cur), the paper's state ⊕ (ids*2) ⊕ idt.
     * Masked to location width so ids stay on Python's dense path. FAST
     * folds this away: __ijon_edges keeps a stateful process off it. The
     * global is tested first: a TLS load in a .so can be a call. */
    uint32_t st = 0;
    if (path == __AFL_PATH_ANY && __builtin_expect(__ijon_edges, 0))
        st = __ijon_state & __afl_loc_mask;
    return __afl_caller_ctx_as(path, NULL) ^ __afl_load_prev() ^ cur_loc ^ st;
#endif
}

/* Home slot: Fibonacci hash of edge_id scaled to map size, no divide.
 *   slot = ((uint32)(edge_id * 0x9E3779B1) * size) >> 32
 * Not edge_id % size: the call-site context is XORed into the LOW 8 bits,
 * so under a modulo every context variant of an edge homed in one 256-slot
 * block. ffmpeg packed those blocks solid and overflowed the probe window
 * at 28% global load (51M drops). The multiply carries low-bit differences
 * into the high half, spreading variants across the table. Mirrored by
 * adapters/shm.py:home_slot. Size loaded with acquire, before any table
 * load: see the publish order in __afl_map_shm. */
#define __AFL_HOME_GOLDEN 0x9E3779B1u
__attribute__((always_inline))
static inline uint32_t __afl_home_slot(uint32_t edge_id) {
    uint32_t h = edge_id * __AFL_HOME_GOLDEN;
    uint32_t size = __atomic_load_n(&__afl_map_size, __ATOMIC_ACQUIRE);
    return (uint32_t)(((uint64_t)h * size) >> 32);
}

/* Mark table slot idx live in this generation (no-op without the bitmap).
 *
 * Atomic OR by default. Two threads setting different bits in one word with a
 * plain read-modify-write can lose one. The fuzzer reads the bitmap in two
 * places and a lost bit hurts both: stability calibration sees a slot that
 * fired in some runs and not others (a false "unstable" edge, masked for
 * good), and the bitmap scan simply never sees the edge (lost coverage).
 * Measured cost: +16-24% on the shim's per-exec time at 500 first touches
 * per exec, about 1.2us, against 100us+ saved by the scan on large maps.
 * Paid only once a second thread exists (__afl_touch_atomic_now). */
/* glibc >= 2.32 clears it before a second thread starts and never sets it
 * back. Weak: absent (older glibc, musl) reads as "maybe threaded". */
extern char __libc_single_threaded __attribute__((weak));

/* Atomic mode pays the lock only once another writer can exist: with one
 * thread a plain OR cannot lose a bit. Per first touch, never per hit. */
__attribute__((always_inline))
static inline int __afl_touch_atomic_now(void) {
    if (!__afl_touched_atomic) return 0;
    return !&__libc_single_threaded || !__libc_single_threaded;
}

__attribute__((always_inline))
static inline void __afl_touch(uint32_t idx) {
    if (!__afl_touched) return;
    uint64_t bit = 1ull << (idx & 63);
    if (__afl_touch_atomic_now())
        __atomic_fetch_or(&__afl_touched[idx >> 6], bit, __ATOMIC_RELAXED);
    else
        __afl_touched[idx >> 6] |= bit;
}

/* Claim an empty slot. Out of line and cold, like __afl_slot_reclaim: both
 * run once per edge per generation, and inlined at every coverage site they
 * cost the hit path callee-saved registers (ffmpeg_read: -1.9 Ir/edge).
 *
 * The claim is one 8-byte compare-and-swap against the entry the caller
 * loaded. A plain store lost the slot to a concurrent claim (another thread,
 * or a signal handler that ran instrumented code between the load and here):
 * the edge it had stored over vanished and dropped_edges stayed 0
 * (formal/tla/ShimTableRace.tla, Cas). On failure the slot is judged again on
 * what is there now.
 *
 * Returns 1 when the slot is ours, 0 when it now holds a different edge (the
 * caller keeps probing), -1 when it now holds this edge (the caller treats it
 * as an existing entry: `*seen` is the current value). Counts stay plain: a
 * lost bump is benign. */
typedef uint64_t __attribute__((may_alias)) __afl_u64_alias;

__AFL_NO_COV __attribute__((noinline, cold))
static int __afl_slot_claim(struct __afl_entry *area, uint32_t idx,
                            uint32_t edge_id, uint32_t tag,
                            struct __afl_entry *seen) {
    struct __afl_entry want = { edge_id, tag | 1 };
    uint64_t expect, desire;
    memcpy(&desire, &want, sizeof desire);
    for (;;) {
        memcpy(&expect, seen, sizeof expect);
        if (__atomic_compare_exchange_n((__afl_u64_alias *)&area[idx], &expect, desire,
                                        0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
        memcpy(seen, &expect, sizeof expect);    /* the slot moved: decide again */
        if (seen->edge_id == edge_id) return -1;
        if (seen->edge_id != 0) return 0;
    }
    __afl_touch(idx);
    __afl_iter_edge_count++;                     /* track per-iteration new-slot insertion */
    __afl_total_edge_count++;                    /* track cumulative across-reset count */
    if (__afl_edge_count)                        /* write CUMULATIVE count live to SHM header */
        *__afl_edge_count = __afl_total_edge_count;
    return 1;
}

/* Reclaim a stale entry for the same edge in place (see __afl_probe_slot). */
__AFL_NO_COV __attribute__((noinline, cold))
static void __afl_slot_reclaim(struct __afl_entry *area, uint32_t idx, uint32_t tag) {
    area[idx].count = tag | 1;
    __afl_touch(idx);
    __afl_iter_edge_count++;
}

/* Settle edge_id in slot idx if the slot is empty or already holds it.
 * Returns 1 when settled, 0 on a collision with a different edge.
 * tag = gen << 24, the generation as stored in count's high byte. */
__attribute__((always_inline))
static inline int __afl_probe_slot(struct __afl_entry *area, uint32_t idx,
                                   uint32_t edge_id, uint32_t tag) {
    struct __afl_entry e = area[idx];                /* one 8-byte load */

    if (e.edge_id == 0) {                            /* empty slot — claim (CAS) */
        int r = __afl_slot_claim(area, idx, edge_id, tag, &e);
        if (r >= 0) return r;                        /* ours, or a different edge took it */
        /* Another claimant stored this same edge first: `e` is its entry, fall
         * through and treat it as an existing edge. */
    }

    /* Hash collision against a live or stale *different* edge -- keep
     * probing. A stale different edge is not reclaimed: its slot still
     * records an edge this target has genuinely reached, and dropping it
     * would lose cumulative coverage. */
    if (e.edge_id != edge_id) return 0;

    /* Existing edge, this generation: bump the saturating 24-bit count.
     * (count ^ tag) < 2^24 <=> high byte == gen. */
    if ((e.count ^ tag) < 0x01000000u) {
        if ((e.count & 0x00FFFFFFu) != 0x00FFFFFFu)
            area[idx].count = e.count + 1;
        return 1;
    }

    /* Stale entry for this same edge: reclaim IN PLACE.
     *
     * This branch used to fall through and keep probing, which meant
     * every generation inserted a *fresh duplicate* of every edge
     * that fired, in a new slot, while the stale copy was never
     * freed. The table therefore filled at (edges per exec) slots
     * per execution regardless of how few distinct edges the target
     * had, saturated after roughly map_size/edges_per_exec
     * executions, and from then on could claim no slot at all --
     * every subsequent execution reported ZERO current-generation
     * edges, silently ending coverage guidance mid-campaign.
     * Measured pre-fix on an 8192-entry map with 43 distinct edges:
     * saturated at exec ~190, edge visibility 43 -> 0 at exec 200.
     *
     * Reclaiming in place makes table occupancy the union of
     * distinct edges ever seen, which is bounded by the target's
     * guard count -- the behaviour the generation design intended.
     * total_edge_count is deliberately NOT bumped here: this edge
     * already owns a slot. It counts slot claims, not distinct edges:
     * after a table wipe known edges claim again and bump it, which
     * shm.py's read fast path relies on as its change signal. */
    __afl_slot_reclaim(area, idx, tag);
    return 1;
}

/* ── Probe run ISA ────────────────────────────────────────────────────
 *
 * __afl_probe_run settles edge_id in the first slot of [start, start + n)
 * that is empty or already holds it. Chosen at compile time:
 *
 *     -D__AFL_PROBE_ISA=0  scalar, one slot per step (default, legacy)
 *     -D__AFL_PROBE_ISA=1  SSE2, 2 slots per compare
 *     -D__AFL_PROBE_ISA=2  AVX2, 4 slots per compare (needs -mavx2)
 *
 * An ISA the compiler cannot target falls back to scalar. The SIMD runs
 * check the first slot scalar (hot edges hit their home slot), then compare
 * edge ids of a vector of entries against edge_id and 0 at once:
 *
 *     entries  [id0 c0 | id1 c1 | id2 c2 | id3 c3]   one 32-byte load
 *     mask     cmpeq(id) | cmpeq(0), even lanes only -> first hit = ctz / 2
 *
 * Loads never pass start + n (the remainder is scalar), so no read leaves
 * the table. Placement is identical to scalar: tests/test_shim_simd_probe.py. */
#define __AFL_PROBE_SCALAR 0
#define __AFL_PROBE_SSE2   1
#define __AFL_PROBE_AVX2   2

#ifndef __AFL_PROBE_ISA
#  define __AFL_PROBE_ISA __AFL_PROBE_SCALAR
#endif
#if __AFL_PROBE_ISA < __AFL_PROBE_SCALAR || __AFL_PROBE_ISA > __AFL_PROBE_AVX2
#  error "__AFL_PROBE_ISA must be 0 (scalar), 1 (SSE2) or 2 (AVX2)"
#endif

/* -D__AFL_PROBE_MSI=1: walk the window with a per-edge odd step instead of
 * +1 (mask-step-index, nullprogram.com 2022-08-08). In a power-of-two table an
 * odd step visits every slot, and displaced edges stop piling onto the same
 * run, so the window fills later. Simulated at 2^18 entries, window 64: load
 * 0.77 drops 0.051% -> 0.000%, load 0.90 0.99% -> 0.0015%; no difference at
 * load 0.13. Off by default: a step gives up the contiguous run the SIMD probe
 * loads, and each extra probe lands on its own cache line. A table whose size
 * is not a power of two keeps step 1. Placement differs from the default, so
 * readers that re-derive slots (shm.py record_edge) mirror only the default. */
#ifndef __AFL_PROBE_MSI
#  define __AFL_PROBE_MSI 0
#endif
#if __AFL_PROBE_MSI && __AFL_PROBE_ISA != __AFL_PROBE_SCALAR
#  error "__AFL_PROBE_MSI needs __AFL_PROBE_ISA=0: a stepped probe has no contiguous run to vectorize"
#endif
#define __AFL_STEP_MUL   0x85EBCA6Bu
#define __AFL_STEP_SHIFT 16

#if __AFL_PROBE_ISA == __AFL_PROBE_AVX2 && defined(__AVX2__)
#  define __AFL_PROBE_MODE __AFL_PROBE_AVX2
#  define __AFL_PROBE_LANES 4u
#elif __AFL_PROBE_ISA == __AFL_PROBE_SSE2 && defined(__SSE2__)
#  define __AFL_PROBE_MODE __AFL_PROBE_SSE2
#  define __AFL_PROBE_LANES 2u
#else
#  define __AFL_PROBE_MODE __AFL_PROBE_SCALAR
#endif

#if __AFL_PROBE_MODE != __AFL_PROBE_SCALAR
#  include <immintrin.h>
#endif

/* The mode actually built, for tests and benches. */
static const int __afl_probe_mode __attribute__((unused)) = __AFL_PROBE_MODE;

#if __AFL_PROBE_MODE == __AFL_PROBE_AVX2
/* Even-lane bits of the 8 x 32-bit movemask: the edge_id halves. */
#  define __AFL_PROBE_ID_BITS 0x55u
__attribute__((always_inline))
static inline int __afl_probe_vec(const struct __afl_entry *e, __m256i id, __m256i zero) {
    __m256i v = _mm256_loadu_si256((const __m256i *)e);
    __m256i hit = _mm256_or_si256(_mm256_cmpeq_epi32(v, id), _mm256_cmpeq_epi32(v, zero));
    return _mm256_movemask_ps(_mm256_castsi256_ps(hit)) & __AFL_PROBE_ID_BITS;
}
#elif __AFL_PROBE_MODE == __AFL_PROBE_SSE2
/* Even-lane bits of the 4 x 32-bit movemask: the edge_id halves. */
#  define __AFL_PROBE_ID_BITS 0x5u
__attribute__((always_inline))
static inline int __afl_probe_vec(const struct __afl_entry *e, __m128i id, __m128i zero) {
    __m128i v = _mm_loadu_si128((const __m128i *)e);
    __m128i hit = _mm_or_si128(_mm_cmpeq_epi32(v, id), _mm_cmpeq_epi32(v, zero));
    return _mm_movemask_ps(_mm_castsi128_ps(hit)) & __AFL_PROBE_ID_BITS;
}
#endif

#if __AFL_PROBE_MODE != __AFL_PROBE_SCALAR
/* Scalar redo of a whole run after another thread won a vector hit's claim.
 * Slots never empty, so a redo settles where a resume would; resuming at the
 * lost slot made clang carry its index through the vector loop (+5-13%).
 * Not `cold`: that moved hot blocks too (+5-12% at load 0.13-0.50). */
__AFL_NO_COV __attribute__((noinline))
static int __afl_probe_redo(struct __afl_entry *area, uint32_t start,
                            uint32_t n, uint32_t edge_id, uint32_t tag) {
    for (uint32_t i = 0; i < n; i++)
        if (__afl_probe_slot(area, start + i, edge_id, tag)) return 1;
    return 0;
}
#endif

__attribute__((always_inline))
static inline int __afl_probe_run(struct __afl_entry *area, uint32_t start,
                                  uint32_t n, uint32_t edge_id, uint32_t tag) {
#if __AFL_PROBE_MODE == __AFL_PROBE_SCALAR
    for (uint32_t i = 0; i < n; i++)
        if (__afl_probe_slot(area, start + i, edge_id, tag)) return 1;
    return 0;
#else
    if (!n) return 0;

    /* First slot scalar: the nearest displaced edges settle without a vector load. */
    if (__afl_probe_slot(area, start, edge_id, tag)) return 1;

#  if __AFL_PROBE_MODE == __AFL_PROBE_AVX2
    __m256i id = _mm256_set1_epi32((int)edge_id), zero = _mm256_setzero_si256();
#  else
    __m128i id = _mm_set1_epi32((int)edge_id), zero = _mm_setzero_si128();
#  endif

    /* Whole vectors; the first lane with a hit is the slot scalar would pick. */
    uint32_t i = 1;
    for (; i + __AFL_PROBE_LANES <= n; i += __AFL_PROBE_LANES) {
        int m = __afl_probe_vec(&area[start + i], id, zero);
        if (!m) continue;

        uint32_t at = i + (uint32_t)(__builtin_ctz(m) >> 1);
        if (__afl_probe_slot(area, start + at, edge_id, tag)) return 1;
        return __afl_probe_redo(area, start, n, edge_id, tag);
    }

    for (; i < n; i++)
        if (__afl_probe_slot(area, start + i, edge_id, tag)) return 1;
    return 0;
#endif
}

/* Record edge_id in the SHM table for generation gen (see __afl_map_loc).
 *
 * The window is split once into two straight runs instead of testing the
 * wrap on every slot:
 *
 *     [pos ............ size)  head = min(window, size - pos) slots
 *     [0 .. window - head)     only when the window crosses the end
 *
 * Globals are copied to locals: the table stores are uint32_t, so the
 * compiler must otherwise assume they alias __afl_map_size and reload it
 * every step. Measured against the per-slot-wrap loop, 2^18 entries:
 * -7% at load 0.13, -11% at load 0.77 (min ns per edge).
 * Cache-line bucket homes were measured and rejected; SIMD runs are
 * opt-in (__AFL_PROBE_ISA); see docs/DEEP_DIVE.md "Edge-table probe". */
#if __AFL_PROBE_MSI
/* Odd step for edge_id: any odd step generates a power-of-two table. */
__attribute__((always_inline))
static inline uint32_t __afl_probe_step(uint32_t edge_id, uint32_t size) {
    uint32_t mask = size - 1;
    if (size & mask) return 1;
    return (((edge_id * __AFL_STEP_MUL) >> __AFL_STEP_SHIFT) | 1u) & mask;
}

/* Stepped counterpart of the linear version below: settles edge_id in the
 * first of `window` slots pos, pos+step, ... that is empty or holds it. */
__attribute__((always_inline))
static inline void __afl_probe_insert(struct __afl_entry *area, uint32_t size,
                                      uint32_t edge_id, uint32_t pos,
                                      uint32_t window, uint32_t gen) {
    uint32_t step = __afl_probe_step(edge_id, size);
    uint32_t tag  = gen << 24;

    for (uint32_t i = 0; i < window; i++) {
        if (__afl_probe_slot(area, pos, edge_id, tag)) return;
        pos += step;
        if (pos >= size) pos -= size;
    }
    __afl_note_drop();
}
#else
__attribute__((always_inline))
static inline void __afl_probe_insert(struct __afl_entry *area, uint32_t size,
                                      uint32_t edge_id, uint32_t pos,
                                      uint32_t window, uint32_t gen) {
    uint32_t tag  = gen << 24;
    uint32_t head = (size - pos < window) ? size - pos : window;

    if (__afl_probe_run(area, pos, head, edge_id, tag)) return;
    if (__afl_probe_run(area, 0, window - head, edge_id, tag)) return;

    /* Window exhausted and still nowhere to put it. Unlike the old
     * unbounded loop, this does not mean the table is full -- it means
     * this edge's neighbourhood is. Count it either way: a dropped edge
     * is invisible to the fuzzer, and read_dropped_edges() is how that
     * cost is meant to be observed. */
    __afl_note_drop();
}
#endif /* __AFL_PROBE_MSI */

/* Shift cur_loc into the previous-location state for the next edge. */
__attribute__((always_inline))
static inline void __afl_push_prev(uint32_t cur_loc) {
#if __AFL_NGRAM_K > 2
    __afl_prev_locs[__afl_prev_idx] = cur_loc >> 1;
    __afl_prev_idx = (__afl_prev_idx + 1) % (__AFL_NGRAM_K - 1);
#else
    __afl_prev_loc = cur_loc >> 1;
#endif
}

/* Id-space split, active only when COMPCOV is requested.
 *
 * Bit 31 belongs to synthetic channels (COMPCOV, DATAFLOW): they set it. With
 * $__AFL_COMPCOV_LEVEL > 0, real edge ids never carry it, so a COMPCOV mark
 * can never equal a real id and a reader can tell the two apart from the id
 * alone. With COMPCOV off, __afl_map_loc leaves ids exactly as they always
 * were (keep = all ones, tag = 0), so saved corpora/state stay valid.
 *
 * Real ids are already below 2^24 with the default k=2 hashing (see
 * __AFL_GUARD_MAX_BITS), so the reservation is a no-op there. It matters for
 * __AFL_NGRAM_K > 2, whose FNV-1a edge hash is a full 32 bits (measured on
 * compcov_gates at k=3: 27 of 52 real ids had bit 31 set unmasked).
 *
 * Chosen once, at the top of __afl_auto_init, before the coverage area is
 * attached -- __afl_area is NULL until then, so no edge can be mapped under
 * the wrong scheme, and one run never mixes the two. Parsed from the same env
 * var as __afl_compcov_level but independently of it: this block precedes the
 * cmplog section. Every synthetic caller passes through __AFL_SYNTH_ID(). */
#define __AFL_SYNTH_ID_BIT 0x80000000u
#define __AFL_REAL_ID_MASK 0x7FFFFFFFu
#define __AFL_SYNTH_ID(h32) ((uint32_t)(h32) | __AFL_SYNTH_ID_BIT)

static uint32_t __afl_id_keep = 0xFFFFFFFFu; /* AND-mask applied to real ids  */
static uint32_t __afl_id_tag  = 0;           /* bits of cur_loc carried over   */

__AFL_NO_COV static void __afl_id_scheme_init(void) {
#if __AFL_CMPLOG
    /* Digits-only parse, not atoi: "1junk" must read as unset (the
     * review's one remaining prefix-parse site). */
    const char *c = getenv("__AFL_COMPCOV_LEVEL");
    if (__afl_env_num_max(c, __AFL_KNOB_MAX) > 0) {
        __afl_id_keep = __AFL_REAL_ID_MASK;
        __afl_id_tag  = __AFL_SYNTH_ID_BIT;
    }
#endif
}

/* Settle edge_id starting at its home slot pos, for generation gen. */
__attribute__((always_inline))
static inline void __afl_map_from_home(uint32_t edge_id, uint32_t pos, uint32_t gen) {
    /* One {size, table} snapshot, size first (see __afl_map_shm): a resize
     * between two loads would pair the old table with the new size. pos
     * came from an earlier, never larger, size. */
    uint32_t size = __atomic_load_n(&__afl_map_size, __ATOMIC_ACQUIRE);
    struct __afl_entry *area = __afl_area;

    /* Home slot first: hot edges settle there, before any window math
     * (ffmpeg_read: -8 Ir/edge). The rest of the window follows from
     * pos + 1, so placement is unchanged. */
    if (__afl_probe_slot(area, pos, edge_id, gen << 24)) return;

    /* Linear probe, bounded to __AFL_PROBE_MAX slots.
     *
     * The bound converts a map_size-iteration worst case into a constant.
     * It is only correct because insertion is bounded by the same constant:
     * an edge is therefore always within __AFL_PROBE_MAX of its home slot
     * or absent, so a bounded lookup can never miss an edge a bounded
     * insert placed. Do not bound one without the other. */
    uint32_t window = __AFL_PROBE_MAX;
    if (window > size) window = size;
    if (window < 2) { __afl_note_drop(); return; }

#if __AFL_PROBE_MSI
    uint32_t next = pos + __afl_probe_step(edge_id, size);
    if (next >= size) next -= size;
#else
    uint32_t next = pos + 1 == size ? 0 : pos + 1;
#endif
    __afl_probe_insert(area, size, edge_id, next, window - 1, gen);
}

/* Insert a final, non-zero edge id for the current generation. No
 * prev_loc hashing and no prev_loc push: synthetic channels that must not
 * rename the real edge after them (COMPCOV) call this directly;
 * __afl_map_loc() is this plus the edge-chain bookkeeping. */
__attribute__((always_inline))
static inline void __afl_map_id_raw_as(uint32_t edge_id, enum __afl_path path) {
    uint32_t gen = __afl_generation;
    if (path == __AFL_PATH_FAST || __afl_gen_word)
        gen = *__afl_gen_word & __AFL_GEN_MASK;

    __afl_map_from_home(edge_id, __afl_home_slot(edge_id), gen);
}

__attribute__((always_inline))
static inline void __afl_map_id_raw(uint32_t edge_id) {
    __afl_map_id_raw_as(edge_id, __AFL_PATH_ANY);
}

/* __afl_map_id_raw() inside the write guard. */
__attribute__((always_inline))
static inline void __afl_map_id(uint32_t edge_id) {
    __afl_wtok_t wk = __afl_wguard_open();
    __afl_map_id_raw(edge_id);
    __afl_wguard_close(wk);
}

/* ── Stack depth ──────────────────────────────────────────────────────
 *
 * The first coverage point after a reset pins the base frame; later ones
 * measure how far below it they sit:
 *
 *     high  | base        <- first sample            depth = base - fp
 *           | ...
 *     low   | fp          <- deepest sample so far   (stack grows down)
 *
 * Frame addresses instead of -fsanitize-coverage=stack-depth: the runtimes
 * own __sancov_lowest_stack, so no build flag or link change is needed.
 * Samples at or above the base, or more than __AFL_STACK_WINDOW below it,
 * belong to another thread's stack and are ignored. Published live, like
 * path_hash, so a one-shot run that never calls __afl_map_reset still
 * reports it. Inline-8bit-counters/bool-flag builds have no per-edge
 * callback and report 0. */
#ifndef __AFL_STACK_WINDOW
#  define __AFL_STACK_WINDOW ((uintptr_t)1 << 26)  /* 64 MiB */
#endif

__attribute__((always_inline))
static inline void __afl_note_stack(void) {
    uintptr_t fp = (uintptr_t)__builtin_frame_address(0);

    if (!__afl_stack_base) {
        __afl_stack_base = fp;
        if (__afl_stack_depth) *__afl_stack_depth = 0;
        return;
    }
    if (fp >= __afl_stack_base) return;

    uintptr_t depth = __afl_stack_base - fp;
    if (depth > __AFL_STACK_WINDOW || depth <= __afl_max_stack_depth) return;

    __afl_max_stack_depth = (uint32_t)depth;
    if (__afl_stack_depth) *__afl_stack_depth = __afl_max_stack_depth;
}

/* Map cur_loc, then push next_prev as the previous location. FAST folds
 * away every setting check __afl_fast vouches for. */
__attribute__((always_inline))
static inline void __afl_map_loc_push(uint32_t cur_loc, enum __afl_path path,
                                      uint32_t next_prev) {
    const int any = path == __AFL_PATH_ANY;
    if (any && !__afl_area) return;
    if (any && __builtin_expect(__ijon_edges, 0) && __ijon_off) {   /* IJON_DISABLE */
        __afl_push_prev(next_prev);
        return;
    }
    __afl_wtok_t wk = any ? __afl_wguard_open() : 0;
    if (__afl_stack_on) __afl_note_stack();

    /* COMPCOV on: clear bit 31 of the hash, then carry bit 31 over from
     * cur_loc. Real callers never set it, so their ids never carry it; the
     * synthetic callers that route through here (__sfuzz_state,
     * __fuzz_event_at: they want the prev_loc chain) set it on cur_loc and
     * keep their tag whatever the hash width. COMPCOV off: keep = ~0, tag = 0, the hash is untouched. */
    uint32_t edge_id = __afl_edge_hash_as(cur_loc, path);
    if (any && __builtin_expect(__afl_id_tag != 0, 0))   /* COMPCOV only (-3 Ir/edge off) */
        edge_id = (edge_id & __afl_id_keep) | (cur_loc & __afl_id_tag);
    /* edge_id == 0 means "empty slot" to the probe loop below, so a valid
     * edge that hashes to 0 would be silently dropped and the slot
     * reclaimed by the next collision. Remap exactly that one value to 1.
     *
     * Not `edge_id |= 1`: that forces bit 0 on EVERY id, which erases bit 0
     * of cur_loc (and of the context tag) for all edges, so (p, 2k) and
     * (p, 2k+1) -- very often the two successors of one branch -- became
     * one id. Measured on fuzzgoat: 80 of 344 real edges merged by that
     * alone. The remap below merges only the id-0 edge with the id-1 edge. */
    if (!edge_id) edge_id = 1;
    __afl_map_id_raw_as(edge_id, path);

    /* Accumulate rolling path hash: hash = hash * 31 ^ edge_id */
    __afl_path_hash_acc = (__afl_path_hash_acc * 31) ^ edge_id;
    if (!any || __afl_path_hash)
        *__afl_path_hash = __afl_path_hash_acc;
#if __AFL_TRACE_FIRES
    __afl_log_fire(edge_id);
#endif
    if (any) __afl_wguard_close(wk);

    __afl_push_prev(next_prev);
}

__attribute__((always_inline))
static inline void __afl_map_loc_as(uint32_t cur_loc, enum __afl_path path) {
    __afl_map_loc_push(cur_loc, path, cur_loc);
}

__attribute__((always_inline))
static inline void __afl_map_loc(uint32_t cur_loc) {
    __afl_map_loc_as(cur_loc, __AFL_PATH_ANY);
}

/* Synthetic edge (state/LTL event) that stays in the prev_loc chain.
 * Pushes the location masked to real width: the raw id carries bit 31,
 * which >> 1 turned into bit 30 of every next real id -- past
 * VIRGIN_DENSE_MAX (2^24) and off Python's dense path. The next real edge
 * still depends on the event; only the width changes. */
__attribute__((always_inline))
static inline void __afl_map_synth_loc(uint32_t synth_loc) {
    __afl_map_loc_push(synth_loc, __AFL_PATH_ANY, synth_loc & __afl_loc_mask);
}

/* ── Compiler-inserted edge coverage callbacks ────────────────────────
 * Hidden visibility: PIE builds call these via the PLT, so a libasan
 * LD_PRELOAD (the fuzzer-tool CLI preloads it for ASAN targets) would
 * interpose its own weak stubs over ours.  Hidden visibility forces
 * direct call instructions within the target, bypassing PLT resolution
 * entirely (same pattern as the abort() override below). */

/* Hand-written coverage points (the harness wrappers in targets/<name>.c call
 * this with ids like 0x1100 + depth). Those ids are small, sequential and
 * hand-picked, so fed straight in as cur_loc they alias exactly like the
 * old sequential guards did: prev >> 1 drops bit 0 of the previous id, so
 * (0x1102 -> X) and (0x1103 -> X) were one edge, and XORs of neighbouring
 * constants collide (11 of the 12 residual merges on fuzzgoat after guard
 * hashing were between wrapper ids). Mix them into the same location space
 * as guard ids. Internal callers that already hold a well-spread location
 * (guards, trace-pc keys, SGFuzz transition hashes) use __afl_map_loc.
 *
 * Deliberately outside the __AFL_DISTANCE_MODE gate: every harness wrapper
 * calls this, so under -D__AFL_DISTANCE_MODE=0 (the documented opt-out) an
 * executable failed to link and a .so linked with __afl_map_edge undefined,
 * which dlopen(RTLD_NOW) refuses and RTLD_LAZY turns into a crash on the
 * first coverage point. */
__attribute__((always_inline))
static inline void __afl_map_edge(uint32_t cur_loc) {
    uint32_t v = __afl_guard_mix((uint64_t)cur_loc ^ 0x6a09e667f3bcc909ULL) & __afl_loc_mask;
    __afl_map_loc(v ? v : 1);
}

#if __AFL_DISTANCE_MODE
/* Defined further down, after the distance-table state -- forward-declared
 * here so the guard callback (which comes first in the file) can reach it.
 * __afl_probe_distance() must be called with a PC computed via
 * __builtin_return_address(0) taken directly in the CALLER's own body
 * (frame 0 there is the instrumented call site) -- never from inside
 * another function, or the wrong frame gets captured. Same rule
 * __afl_get_caller_ctx() already documents for __afl_map_edge(). */
__AFL_NO_COV static uint64_t __afl_pc_key(uintptr_t pc);
__AFL_NO_COV static void __afl_probe_distance(uint64_t key);
struct __afl_dist_entry;
static struct __afl_dist_entry *__afl_dist_table;
#endif

__AFL_NO_COV __attribute__((noinline)) static void __afl_fast_refresh(void) {
    __afl_fast = __afl_area && __afl_gen_word && __afl_path_hash &&
                 __afl_wguard_mode == __AFL_WGUARD_OFF && !__afl_mapping &&
                 __afl_ctx_on && !__afl_ctx_use_relative() && !__afl_id_tag &&
                 !__ijon_edges
#if __AFL_DISTANCE_MODE
                 && !__afl_dist_table
#endif
                 ;
}

/* ── Block coverage bitmap ─────────────────────────────────────────────
 *
 * Which guard sites ever fired: the "blocks: hit/instrumented" figure the
 * edge map cannot give (an edge id hashes hashed guard ids). Bit i is the
 * global guard index i, numbered across modules in init order; the header
 * carries how many sites were numbered. Cumulative: Python only counts.
 *
 *   [u32 head = 4 + payload][u32 guard sites][payload bits]
 *
 * The leaf guard marks from its settle path, i.e. once per new edge per
 * execution, never on a home-slot hit. */
#define __AFL_GUARD_MAX_REGIONS 64

struct __afl_guard_region {
    const uint32_t *start;
    const uint32_t *stop;
    uint32_t first;  /* global index of start[0] */
};

static struct __afl_guard_region __afl_guard_regions[__AFL_GUARD_MAX_REGIONS];
static uint32_t  __afl_guard_nregions;
static uint32_t  __afl_guard_total;   /* guard sites numbered so far */
static uint8_t  *__afl_block_bitmap = NULL;
static uint32_t *__afl_block_sites = NULL;
static uint32_t  __afl_block_bits = 0;

/* C11 segment (AFL++ C11 mode, ICSE'26): local-variable count per function
 * entry guard, filled by core/c11.py from DWARF + the pc-table. The leaf
 * marks below raise a per-exec max, stamped with the generation word so
 * Python reads it only at admission and never resets it per exec.
 *
 *   [u32 head = 12 + entries][u32 gen][u32 max][u32 pad][u8 locals[entries]]
 *
 * Example: main (3 locals) calls parse (11): max = 11 for that exec. */
struct __afl_c11_seg {
    uint32_t head;
    uint32_t gen;
    uint32_t max;
    uint32_t pad;
    uint8_t  locals[];
};
#define __AFL_C11_HEAD_BYTES 12  /* gen/max/pad past the u32 head */

static struct __afl_c11_seg *__afl_c11 = NULL;
static uint32_t __afl_c11_entries = 0;

/* Raise this exec's C11 max. A stale gen means the first mark of a new exec. */
__AFL_NO_COV static inline void __afl_c11_raise(uint32_t idx) {
    uint32_t l = __afl_c11->locals[idx];
    if (!l || !__afl_gen_word) return;

    uint32_t g = *__afl_gen_word;
    if (__afl_c11->gen != g) {
        __afl_c11->gen = g;
        __afl_c11->max = l;
        return;
    }
    if (l > __afl_c11->max) __afl_c11->max = l;
}

/* One region per module, so the scan is 1-2 compares in practice. Indices
 * past the payload are dropped: the header is a write bound. */
__AFL_NO_COV __attribute__((noinline))
static void __afl_block_mark(const uint32_t *guard) {
    for (uint32_t i = 0; i < __afl_guard_nregions; i++) {
        const struct __afl_guard_region *r = &__afl_guard_regions[i];
        if (guard < r->start || guard >= r->stop) continue;

        uint32_t idx = r->first + (uint32_t)(guard - r->start);
        if (__afl_c11 && idx < __afl_c11_entries) __afl_c11_raise(idx);
        if (idx >= __afl_block_bits) return;

        /* Test first: a set bit is the common case, and a read keeps the
         * line shared between threads. */
        uint8_t bit = (uint8_t)(1u << (idx & 7));
        if (!(__afl_block_bitmap[idx >> 3] & bit))
            __atomic_fetch_or(&__afl_block_bitmap[idx >> 3], bit, __ATOMIC_RELAXED);
        return;
    }
}

/* Leaf guard: the fast path makes no call that returns into it, so it needs
 * no callee-saved registers (5 pushes and pops a call). Every way off it is
 * a tail call; musttail guarantees the generic body's frame sits where the
 * guard's would, so its ctx walk and distance key read the same caller
 * frame. Without musttail (gcc) the generic body is inlined instead. */
#if defined(__clang__) && defined(__has_attribute)
#  if __has_attribute(musttail) && __AFL_NGRAM_K == 2 && !__AFL_TRACE_FIRES
#    define __AFL_LEAF_GUARD 1
#  endif
#endif
#ifndef __AFL_LEAF_GUARD
#  define __AFL_LEAF_GUARD 0
#endif

/* Generic guard body: every check, plus the distance channel. */
#if __AFL_LEAF_GUARD
__AFL_NO_COV __attribute__((noinline))
static void __afl_guard_slow(uint32_t *guard)
#else
__AFL_GCC_NO_COV __attribute__((always_inline))
static inline void __afl_guard_slow(uint32_t *guard)
#endif
{
    __afl_map_loc(*guard);
    if (__afl_block_bitmap) __afl_block_mark(guard);
#if __AFL_DISTANCE_MODE
    /* Guard builds get the same AFLGo distance / K-Scheduler node-bitmap
     * channel as trace-pc builds, keyed off this call site's own return
     * address -- exactly the address icfg.py's probe_key_node_table() and
     * TargetDistance.pc_distance_table() recover when they scan for calls
     * to __sanitizer_cov_trace_pc_guard instead of the bare trace_pc.
     * Table first: without one the key is dead work (-4 Ir/edge). */
    if (__afl_dist_table)
        __afl_probe_distance(__afl_pc_key((uintptr_t)__builtin_return_address(0)));
#endif
}

#if __AFL_LEAF_GUARD
/* Path hash and prev_loc chain once the edge is in the table. */
__attribute__((always_inline))
static inline void __afl_guard_finish(uint32_t edge_id, uint32_t cur_loc) {
    __afl_path_hash_acc = (__afl_path_hash_acc * 31) ^ edge_id;
    *__afl_path_hash = __afl_path_hash_acc;
    __afl_push_prev(cur_loc);
}

/* Home slot missed (claim, reclaim, collision): the rest of the insert and
 * the finish, so this call is the leaf guard's last act. */
__AFL_NO_COV __attribute__((noinline))
static void __afl_guard_settle(uint32_t edge_id, uint32_t pos, uint32_t gen,
                               uint32_t cur_loc, const uint32_t *guard) {
    __afl_map_from_home(edge_id, pos, gen);
    if (__afl_block_bitmap) __afl_block_mark(guard);
    __afl_guard_finish(edge_id, cur_loc);
}
#endif

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void __sanitizer_cov_trace_pc_guard(uint32_t *guard) {
    uint32_t cur_loc = *guard;
    if (cur_loc == 0) return;   /* trace-pc-guard never passes NULL */
#if __AFL_LEAF_GUARD
    if (!__builtin_expect(__afl_fast, 1))
        __attribute__((musttail)) return __afl_guard_slow(guard);
    int off_main = 0;
    uint32_t ctx = __afl_caller_ctx_as(__AFL_PATH_LEAF, &off_main);
    if (off_main)
        __attribute__((musttail)) return __afl_guard_slow(guard);
    if (__afl_stack_on) __afl_note_stack();

    /* __afl_map_loc_as(FAST) with the home-slot hit inline. */
    uint32_t edge_id = ctx ^ __afl_load_prev() ^ cur_loc;
    if (!edge_id) edge_id = 1;
    uint32_t gen = *__afl_gen_word & __AFL_GEN_MASK;
    uint32_t pos = __afl_home_slot(edge_id);
    struct __afl_entry *area = __afl_area;
    struct __afl_entry e = area[pos];
    if (e.edge_id != edge_id || (e.count ^ (gen << 24)) >= 0x01000000u) {
        __afl_guard_settle(edge_id, pos, gen, cur_loc, guard);
        return;
    }
    if ((e.count & 0x00FFFFFFu) != 0x00FFFFFFu)
        area[pos].count = e.count + 1;
    __afl_guard_finish(edge_id, cur_loc);
#else
    if (__builtin_expect(__afl_fast, 1)) {
        __afl_map_loc_as(cur_loc, __AFL_PATH_FAST);
        if (__afl_block_bitmap) __afl_block_mark(guard);
        return;
    }
    __afl_guard_slow(guard);
#endif
}

/* ── SGFuzz state transitions (instrumented sources only) ─────────────
 *
 * core/state_vars.py rewrites every assignment to an enum-typed variable
 * so it also calls here with (variable id, new value). A parser keeps its
 * state in such a variable, and the assignments are the state machine's
 * transitions -- which edge coverage cannot see as transitions at all: it
 * records the code that performs one, so two runs visiting the same
 * blocks in a different order are one bitmap.
 *
 * The transition is folded into the edge map rather than into a channel
 * of its own. SGFuzz keeps an explicit State Transition Tree; an edge
 * carries the same "this pair is new" signal and arrives already wired to
 * every consumer of coverage -- scoring, scheduling, admission, the n-gram
 * ring -- with no plumbing added. What it does not carry is the tree
 * itself, so nothing can schedule *by state*; see docs/TODO.md.
 *
 * The hash mixes the previous value with the current one, so it is the
 * transition that is the coverage item, not the state: reaching DONE from
 * BODY and reaching DONE from INIT are different edges.
 *
 * No-op in an uninstrumented target -- nothing calls it. */
#define SFUZZ_MAX_VARS 256

static __thread uint64_t __sfuzz_prev[SFUZZ_MAX_VARS];

/* Order-free digest of every state variable's current value, kept
 * incrementally (xor out the old (slot, value), xor in the new). 0 means no
 * variable has moved. --ltl reads it with each event to spot a repeated
 * program state. A never-set slot and a slot set to 0 are the same. */
static __thread uint64_t __sfuzz_digest = 0;

__AFL_NO_COV static inline uint64_t __sfuzz_mix(unsigned slot, uint64_t v) {
    uint64_t x = (v ^ ((uint64_t)slot << 56)) + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __sfuzz_state(unsigned var_id, unsigned long long value) {
    unsigned slot = var_id % SFUZZ_MAX_VARS;
    uint64_t prev = __sfuzz_prev[slot];
    __sfuzz_prev[slot] = (uint64_t)value;
    __sfuzz_digest ^= __sfuzz_mix(slot, prev) ^ __sfuzz_mix(slot, (uint64_t)value);

    /* FNV-1a over (id, previous, current), tagged synthetic (bit 31, see
     * __AFL_SYNTH_ID_BIT). The pushed prev_loc is masked to real width. */
    uint64_t h = 1469598103934665603ULL;
    h = (h ^ var_id) * 1099511628211ULL;
    h = (h ^ prev) * 1099511628211ULL;
    h = (h ^ (uint64_t)value) * 1099511628211ULL;

    __afl_map_synth_loc(__AFL_SYNTH_ID(h >> 32));
}

/* ── LTL events (--ltl) ────────────────────────────────────────────────
 *
 * The target marks property-relevant points with __fuzz_event(id), or
 * __fuzz_event_at(id, offset) when it knows how many input bytes it has
 * consumed (the offset lets the fuzzer keep that prefix and mutate only the
 * tail). Each call does two things:
 *
 *   1. folds (previous event, this event) into the edge map, like
 *      __sfuzz_state, so a new event ORDER is coverage with no new plumbing;
 *   2. appends one 12-byte record {id, offset, digest} to $__LTL_EVENTS_OUT,
 *      where core/ltl.py reads it. `digest` is __sfuzz_digest, 0 when no
 *      state variable has moved. Unset or unopenable path: no logging.
 *
 * No-op in an uninstrumented target -- nothing calls it. */
#include <fcntl.h>

#define LTL_NO_OFFSET 0xFFFFFFFFu

static __thread uint32_t __ltl_prev_event = LTL_NO_OFFSET;

/* Defined after the log-fd helpers (see "Log descriptors the target can
 * steal"), which the cmplog layer shares. */
__AFL_NO_COV static void __ltl_emit(uint32_t id, uint32_t offset);
__AFL_NO_COV static void __ltl_reclaim(void);

__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __fuzz_event_at(unsigned id, unsigned offset) {
    if (__ltl_prev_event == LTL_NO_OFFSET) __ltl_reclaim();   /* first event this run */

    uint64_t h = 1469598103934665603ULL;
    h = (h ^ __ltl_prev_event) * 1099511628211ULL;
    h = (h ^ id) * 1099511628211ULL;
    __ltl_prev_event = id;

    __afl_map_synth_loc(__AFL_SYNTH_ID(h >> 32));
    __ltl_emit(id, offset);
}

__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __fuzz_event(unsigned id) {
    __fuzz_event_at(id, LTL_NO_OFFSET);
}

/* ── Guard numbering ──────────────────────────────────────────────────
 *
 * Guards used to be numbered 1..N sequentially and used as cur_loc
 * directly. That pinned every edge_id = (prev >> 1) ^ cur below ~2N, so a
 * module with N blocks had at most N odd ids for its (typically >N) edges:
 * pigeonhole-guaranteed aliasing, and structured aliasing on top -- XOR of
 * small consecutive integers collides systematically (on fuzzgoat, 8 real
 * edges shared id 95). 344 real edges in the fuzzgoat corpus reached Python
 * as 145 ids. Classic AFL avoids this by giving each block a random cur_loc.
 *
 * Here each guard gets a deterministic hash of its index (ids must be
 * stable across execs and resumes, so never rand()), masked to a width
 * sized from the module's guard count: ceil(log2(N)) + __AFL_GUARD_SLACK_BITS,
 * capped at __AFL_GUARD_MAX_BITS. The cap keeps every id (a masked cur_loc
 * XOR a narrower prev and an 8-bit context tag) below adapters/shm.py's
 * VIRGIN_DENSE_MAX = 2^24, so the direct-indexed virgin map stays on its
 * fast path. The slack is the memory/collision trade: the Python side keeps
 * per-id dense arrays whose size tracks the largest id, so width costs
 * memory, and expected colliding pairs are ~E^2 / 2^(bits+1) for E edges.
 *
 * guard_counter is per module (hidden visibility), so the module's guard
 * count salts the hash to keep two modules from minting the same stream.
 * Modules with identical guard counts still share it -- a residual, not a
 * regression: under sequential numbering every module aliased every other. */
#ifndef __AFL_GUARD_SLACK_BITS
#define __AFL_GUARD_SLACK_BITS 10
#endif
#ifndef __AFL_GUARD_MAX_BITS
#define __AFL_GUARD_MAX_BITS 24
#endif
#if __AFL_GUARD_MAX_BITS > 24 || __AFL_GUARD_MAX_BITS < 8
#error "__AFL_GUARD_MAX_BITS must be in [8, 24] (see VIRGIN_DENSE_MAX)"
#endif

__AFL_NO_COV static inline uint32_t __afl_guard_mix(uint64_t x) {
    /* splitmix64 finalizer, same mixer __afl_get_caller_ctx uses. */
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (uint32_t)(x ^ (x >> 31));
}

/* Id width for n blocks seen so far: ceil(log2(n)) + slack, capped. Widens
 * __afl_loc_mask to match. Shared by guards and inline counters. */
__AFL_NO_COV static uint32_t __afl_guard_width(uint64_t n) {
    unsigned bits = 1;
    while (bits < 32 && (1ULL << bits) <= n) bits++;
    bits += __AFL_GUARD_SLACK_BITS;
    if (bits > __AFL_GUARD_MAX_BITS) bits = __AFL_GUARD_MAX_BITS;
    uint32_t mask = (uint32_t)((1ULL << bits) - 1);
    if (mask > __afl_loc_mask) __afl_loc_mask = mask;
    return mask;
}

#define __AFL_GUARD_SALT 0xd1b54a32d192ed03ULL

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void __sanitizer_cov_trace_pc_guard_init(uint32_t *start, uint32_t *stop) {
    if (start == stop || *start) return;

    /* Region for the block bitmap; past the cap a module is numbered but
     * never marked. */
    if (__afl_guard_nregions < __AFL_GUARD_MAX_REGIONS)
        __afl_guard_regions[__afl_guard_nregions++] =
            (struct __afl_guard_region){start, stop, __afl_guard_total};

    uint32_t mask = __afl_guard_width((uint64_t)(stop - start) + __afl_guard_total);
    uint64_t salt = (uint64_t)(stop - start) * __AFL_GUARD_SALT;
    for (uint32_t *g = start; g < stop; g++) {
        /* 0 means "disabled guard" to __sanitizer_cov_trace_pc_guard. */
        uint32_t v = __afl_guard_mix(salt ^ ++__afl_guard_total) & mask;
        *g = v ? v : 1;
    }

    /* A module dlopen'd after attach grows the denominator. */
    if (__afl_block_sites) *__afl_block_sites = __afl_guard_total;
}

/* ── Inline counters, bool flags, pc-table ────────────────────────────
 *
 * inline-8bit-counters / inline-bool-flag bump one byte per block in place
 * and never call back, so nothing reaches the edge table until someone
 * reads the bytes. __afl_sancov_fold() does: each nonzero byte becomes one
 * block id, minted like a guard id (module-salted hash of its running
 * index, masked by __afl_guard_width), and the byte is cleared for the
 * next execution. Block ids, not edges: a byte array has no prev_loc order.
 *
 * Fold points -- Python reads the map only after one of them:
 *   __afl_guarded_call return   direct_lite / persistent loops
 *   __afl_crash_handler         crash inside that call
 *   destructor                  one-shot subprocess / forkserver child
 *
 *   module ctor ── init(start, stop) ──> region[i] = {start, stop, first, mask, salt}
 *   exec ── bytes bump ──> fold ── byte != 0 ──> __afl_map_id(mix(salt ^ (first + j)))
 *
 * pc-table maps each block to its PC; the edge map needs none of it, so
 * it is only dumped (see the pc-table / control-flow dump below).
 *
 * Hidden visibility on all init callbacks: libasan ships weak no-op stubs
 * that would otherwise interpose over PLT calls (see guard callbacks). */
#define __AFL_SANCOV_MAX_REGIONS 64

struct __afl_sancov_region {
    uint8_t *start;
    uint8_t *stop;
    uint32_t first;  /* running index of start[0] across regions */
    uint32_t mask;
    uint64_t salt;
};

static struct __afl_sancov_region __afl_sancov_regions[__AFL_SANCOV_MAX_REGIONS];
static uint32_t __afl_sancov_nregions;

/* Bounded table: regions past the cap are left unread (one per module,
 * so 64 instrumented modules in one process before anything is lost). */
__AFL_NO_COV static void __afl_sancov_register(uint8_t *start, uint8_t *stop) {
    static uint32_t counter;
    if (start >= stop || __afl_sancov_nregions == __AFL_SANCOV_MAX_REGIONS) return;

    /* A module ctor can run twice (dlopen after static init); keep one. */
    for (uint32_t i = 0; i < __afl_sancov_nregions; i++)
        if (__afl_sancov_regions[i].start == start) return;

    uint64_t n = (uint64_t)(stop - start);
    struct __afl_sancov_region *r = &__afl_sancov_regions[__afl_sancov_nregions++];
    r->start = start;
    r->stop  = stop;
    r->first = counter;
    r->mask  = __afl_guard_width(n + counter);
    r->salt  = n * __AFL_GUARD_SALT;
    counter += (uint32_t)n;
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void __sanitizer_cov_8bit_counters_init(uint8_t *start, uint8_t *stop) {
    __afl_sancov_register(start, stop);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void __sanitizer_cov_bool_flag_init(uint8_t *start, uint8_t *stop) {
    __afl_sancov_register(start, stop);
}

/* ── pc-table / control-flow dump ($__AFL_SANCOV_OUT) ─────────────────
 *
 * pc-table: one (PC, flags) pair per block, index-matched to the module's
 * guards; flags bit 0 marks a function entry. control-flow: per block
 * PC, successors, 0, callees (-1 = indirect), 0. Mirrors
 * adapters/sancov_tables.py.
 *
 *   [u32 magic][u32 kind][u32 first guard][u32 pad][u64 bias][u64 count][count x u64]
 *
 * Values stay absolute; bias is the module's load bias (ELF vaddr =
 * value - bias). first is the global guard index of pc-table entry 0, so
 * Python can read function entries off the block bitmap.
 *
 * Init-time only, nothing per exec. The first process to create the file
 * owns it (O_EXCL): one-shot runs re-run every ctor, and only the first
 * may dump. Later modules (dlopen) append through the kept fd. */
#include <link.h>

#define __AFL_SANCOV_MAGIC    0x564f4353u   /* "SCOV" LE */
#define __AFL_SANCOV_NO_FIRST 0xffffffffu
#define __AFL_SANCOV_MAX_SEEN 64

enum __afl_sancov_kind { __AFL_SANCOV_PCS = 1, __AFL_SANCOV_CFS = 2 };

struct __afl_sancov_rec {
    uint32_t magic;
    uint32_t kind;
    uint32_t first;
    uint32_t pad;
    uint64_t bias;
    uint64_t count;
};
_Static_assert(sizeof(struct __afl_sancov_rec) == 32, "sancov_tables.py _HEAD");

static int __afl_sancov_fd = -2;   /* -2 not yet opened, -1 off */
static struct stat __afl_sancov_st;    /* what the fd was opened on */
static const uintptr_t *__afl_sancov_seen[__AFL_SANCOV_MAX_SEEN];
static uint32_t __afl_sancov_nseen;
static uint32_t __afl_sancov_paired;   /* guard regions already given a pc-table */

__AFL_NO_COV static int __afl_sancov_same(int fd) {
    struct stat st;
    return fstat(fd, &st) == 0 && st.st_dev == __afl_sancov_st.st_dev &&
           st.st_ino == __afl_sancov_st.st_ino;
}

/* The fd lives in the target's table: a target that closed every
 * descriptor got the number back for its own file, and a later module's
 * tables went into it. Checked before each use; the dump file is reopened,
 * never created twice. */
__AFL_NO_COV static int __afl_sancov_open(void) {
    if (__afl_sancov_fd == -1) return -1;

    const char *p = getenv("__AFL_SANCOV_OUT");
    if (__afl_sancov_fd == -2) {
        __afl_sancov_fd = -1;
        if (p && p[0])
            __afl_sancov_fd = open(p, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_APPEND, 0600);
        if (__afl_sancov_fd >= 0 && fstat(__afl_sancov_fd, &__afl_sancov_st) != 0) {
            close(__afl_sancov_fd);
            __afl_sancov_fd = -1;
        }
        return __afl_sancov_fd;
    }
    if (__afl_sancov_same(__afl_sancov_fd)) return __afl_sancov_fd;

    /* Stolen: the number is the target's now, never closed here. */
    int fd = (p && p[0]) ? open(p, O_WRONLY | O_CLOEXEC | O_APPEND) : -1;
    if (fd >= 0 && !__afl_sancov_same(fd)) {
        close(fd);
        fd = -1;
    }
    __afl_sancov_fd = fd;
    return fd;
}

/* Every TU's ctor passes the same linker-wide bounds: dump once. */
__AFL_NO_COV static int __afl_sancov_first_sight(const uintptr_t *start) {
    for (uint32_t i = 0; i < __afl_sancov_nseen; i++)
        if (__afl_sancov_seen[i] == start) return 0;
    if (__afl_sancov_nseen == __AFL_SANCOV_MAX_SEEN) return 0;

    __afl_sancov_seen[__afl_sancov_nseen++] = start;
    return 1;
}

__AFL_NO_COV static void __afl_sancov_write(int fd, const void *buf, size_t len) {
    const char *b = (const char *)buf;
    while (len) {
        ssize_t w = write(fd, b, len);
        if (w <= 0) return;   /* ENOSPC/EINTR: a torn tail, which the parser drops */
        b += w;
        len -= (size_t)w;
    }
}

/* Load bias of the module holding p: 0 for ET_EXEC, the base for PIE/.so. */
__AFL_NO_COV static uint64_t __afl_sancov_bias(const void *p) {
    Dl_info info;
    struct link_map *lm = NULL;
    if (!dladdr1(p, &info, (void **)&lm, RTLD_DL_LINKMAP) || !lm) return 0;
    return (uint64_t)lm->l_addr;
}

/* The module ctor calls guard_init right before pcs_init, so its guard
 * region is the newest one; equal size confirms the index match. */
__AFL_NO_COV static uint32_t __afl_sancov_first(uint64_t blocks) {
    if (__afl_guard_nregions <= __afl_sancov_paired) return __AFL_SANCOV_NO_FIRST;

    const struct __afl_guard_region *r = &__afl_guard_regions[__afl_guard_nregions - 1];
    if ((uint64_t)(r->stop - r->start) != blocks) return __AFL_SANCOV_NO_FIRST;

    __afl_sancov_paired = __afl_guard_nregions;
    return r->first;
}

__AFL_NO_COV static void __afl_sancov_dump(enum __afl_sancov_kind kind, uint32_t first,
                                           const uintptr_t *start, const uintptr_t *stop) {
    int fd = __afl_sancov_open();
    if (fd < 0) return;

    struct __afl_sancov_rec h = {
        __AFL_SANCOV_MAGIC, (uint32_t)kind, first, 0,
        __afl_sancov_bias((const void *)start[0]), (uint64_t)(stop - start),
    };
    __afl_sancov_write(fd, &h, sizeof h);
    __afl_sancov_write(fd, start, (size_t)(stop - start) * sizeof *start);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void __sanitizer_cov_pcs_init(const uintptr_t *start, const uintptr_t *stop) {
    if (start >= stop || !__afl_sancov_first_sight(start)) return;

    uint32_t first = __afl_sancov_first((uint64_t)(stop - start) / 2);
    __afl_sancov_dump(__AFL_SANCOV_PCS, first, start, stop);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void __sanitizer_cov_cfs_init(const uintptr_t *start, const uintptr_t *stop) {
    if (start >= stop || !__afl_sancov_first_sight(start)) return;
    __afl_sancov_dump(__AFL_SANCOV_CFS, __AFL_SANCOV_NO_FIRST, start, stop);
}

__AFL_NO_COV static inline void __afl_sancov_mark(const struct __afl_sancov_region *r,
                                                   uint32_t idx) {
    uint32_t v = __afl_guard_mix(r->salt ^ (r->first + idx + 1)) & r->mask;
    __afl_map_id(v ? v : 1);
}

/* One region. Most blocks stay cold, so test 64 bytes per vector load and
 * only walk chunks that carry a hit. Measured on 1M cold counters (clang):
 * 27us at -O1 / 18us at -O2, against 83 / 66us for a u64 stride. */
typedef uint64_t __afl_v64 __attribute__((vector_size(64), aligned(1)));

/* One bit per nonzero byte of a 64-byte chunk, byte j -> bit j. Per word:
 * flag each nonzero byte in its top bit (low 7 bits + 0x7f carries into
 * bit 7 iff nonzero; | w covers bit 7 itself; no carry crosses bytes),
 * then gather the 8 flags into the top byte with one multiply
 * (orlp.net "Extracting and Depositing Bits"):
 *
 *   h >> 7   = 0000000h 0000000g ... 0000000a    (a = byte 0)
 *   * 0x0102040810204080 -> top byte hgfedcba -> >> 56
 *
 * The fold then visits set bits only. Measured on 1M counters (clang -O2):
 * 1.7x at 0.05% hit, 2.9x at 0.8%, 5.6x at 12.8% vs testing all 64 bytes. */
#define __AFL_LOW7 0x7f7f7f7f7f7f7f7fULL
#define __AFL_GATHER8 0x0102040810204080ULL

__AFL_NO_COV static inline uint64_t __afl_sancov_nz_mask(const uint8_t *p) {
    __afl_v64 w = *(const __afl_v64 *)p;
    uint64_t m = 0;
    for (int k = 0; k < 8; k++) {
        uint64_t x = w[k];
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        x = __builtin_bswap64(x);
#endif
        uint64_t h = (((x & __AFL_LOW7) + __AFL_LOW7) | x) & ~__AFL_LOW7;
        m |= ((h >> 7) * __AFL_GATHER8 >> 56) << (8 * k);
    }
    return m;
}

__AFL_NO_COV static void __afl_sancov_fold_region(const struct __afl_sancov_region *r) {
    uint8_t *p = r->start;
    uint32_t n = (uint32_t)(r->stop - r->start);
    uint32_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __afl_v64 w = *(const __afl_v64 *)(p + i);
        if (!(w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7])) continue;

        for (uint64_t m = __afl_sancov_nz_mask(p + i); m; m &= m - 1)
            __afl_sancov_mark(r, i + (uint32_t)__builtin_ctzll(m));
        /* One vector store, not memset: this runs in the crash handler,
         * and -O0 lowers memset to a libc call. */
        *(__afl_v64 *)(p + i) = (__afl_v64){0};
    }

    for (; i < n; i++) {
        if (!p[i]) continue;
        __afl_sancov_mark(r, i);
        p[i] = 0;
    }
}

/* Async-signal-safe: plain loads/stores into already-mapped memory.
 * noinline: inlined into an instrumented caller (__afl_guarded_call), the
 * body inherits the caller's counters and re-ticks them after clearing. */
__attribute__((noinline))
__AFL_NO_COV static void __afl_sancov_fold(void) {
    if (!__afl_area) return;
    for (uint32_t i = 0; i < __afl_sancov_nregions; i++)
        __afl_sancov_fold_region(&__afl_sancov_regions[i]);
}

__attribute__((destructor))
__AFL_NO_COV static void __afl_sancov_fold_exit(void) {
    __afl_sancov_fold();
}

/* ── Data-flow features (trace-loads / trace-stores) ──────────────────
 *
 * Every instrumented load/store calls here with its address. A (site,
 * offset) pair becomes one synthetic edge when the address lies in this
 * module's writable PT_LOAD span (.data/.bss): which global slot an
 * instruction touched is state edges cannot see -- table[3] and table[9]
 * run the same blocks. Stack and heap addresses move with ASLR, so they
 * are dropped; keying on them would make every run look new. Same filter
 * as Centipede's data-flow features.
 *
 * Both keys are base-relative, so ids are stable across ASLR. The span
 * is resolved in __afl_auto_init; accesses before that see lo == hi == 0
 * and return on the first compare. */
#include <link.h>

static uintptr_t __afl_data_lo;
static uintptr_t __afl_data_hi;
static uintptr_t __afl_data_base;
static uintptr_t __afl_img_lo;  /* whole module span, all PT_LOADs */
static uintptr_t __afl_img_hi;

/* Linker-defined bounds of the shim's own state (see the section pragma at
 * the top). Weak: absent under gcc, where both ranges read as empty. */
extern char __start_afl_shim_data[] __attribute__((weak, visibility("hidden")));
extern char __stop_afl_shim_data[] __attribute__((weak, visibility("hidden")));
extern char __start_afl_shim_bss[] __attribute__((weak, visibility("hidden")));
extern char __stop_afl_shim_bss[] __attribute__((weak, visibility("hidden")));

__AFL_NO_COV static inline int __afl_is_shim_state(uintptr_t a) {
    if (a - (uintptr_t)__start_afl_shim_bss <
        (uintptr_t)__stop_afl_shim_bss - (uintptr_t)__start_afl_shim_bss) return 1;
    return a - (uintptr_t)__start_afl_shim_data <
           (uintptr_t)__stop_afl_shim_data - (uintptr_t)__start_afl_shim_data;
}

/* dl_iterate_phdr callback: find the object holding `self`, record the
 * union of its writable PT_LOAD segments. Returns 1 to stop the walk. */
__AFL_NO_COV static int __afl_data_phdr(struct dl_phdr_info *info, size_t size, void *self) {
    (void)size;
    uintptr_t addr = (uintptr_t)self;
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    uintptr_t img_lo = UINTPTR_MAX, img_hi = 0;
    int owns = 0;

    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD) continue;

        uintptr_t s = info->dlpi_addr + ph->p_vaddr;
        uintptr_t e = s + ph->p_memsz;
        if (addr >= s && addr < e) owns = 1;
        if (s < img_lo) img_lo = s;
        if (e > img_hi) img_hi = e;
        if (!(ph->p_flags & PF_W)) continue;
        if (s < lo) lo = s;
        if (e > hi) hi = e;
    }
    if (!owns || hi <= lo) return 0;

    __afl_data_base = info->dlpi_addr;
    __afl_data_lo = lo;
    __afl_data_hi = hi;
    __afl_img_lo = img_lo;
    __afl_img_hi = img_hi;
    return 1;
}

__AFL_NO_COV static void __afl_map_data_range(void) {
    dl_iterate_phdr(__afl_data_phdr, &__afl_data_lo);
}

__AFL_NO_COV static inline void __afl_dataflow(void *addr, void *pc) {
    uintptr_t off = (uintptr_t)addr - __afl_data_lo;
    if (off >= __afl_data_hi - __afl_data_lo) return;  /* also lo == hi == 0 */
    if (__afl_is_shim_state((uintptr_t)addr)) return;
    if (!__afl_area || __afl_ijon_muted()) return;

    uint64_t h = 1469598103934665603ULL; /* FNV-1a, as __afl_compcov_mark */
    h = (h ^ ((uintptr_t)pc - __afl_data_base)) * 1099511628211ULL;
    h = (h ^ 0x44415441464c4f57ULL) * 1099511628211ULL; /* "DATAFLOW" salt */
    h = (h ^ off) * 1099511628211ULL;
    __afl_map_id(__AFL_SYNTH_ID(h >> 32));
}

/* The return address must be taken in the callback's own body. */
#define __AFL_DATAFLOW_CB(name)                                     \
    __AFL_GCC_NO_COV __attribute__((visibility("hidden"))) void name(void *addr) {   \
        __afl_dataflow(addr, __builtin_return_address(0));          \
    }

__AFL_DATAFLOW_CB(__sanitizer_cov_load1)
__AFL_DATAFLOW_CB(__sanitizer_cov_load2)
__AFL_DATAFLOW_CB(__sanitizer_cov_load4)
__AFL_DATAFLOW_CB(__sanitizer_cov_load8)
__AFL_DATAFLOW_CB(__sanitizer_cov_load16)
__AFL_DATAFLOW_CB(__sanitizer_cov_store1)
__AFL_DATAFLOW_CB(__sanitizer_cov_store2)
__AFL_DATAFLOW_CB(__sanitizer_cov_store4)
__AFL_DATAFLOW_CB(__sanitizer_cov_store8)
__AFL_DATAFLOW_CB(__sanitizer_cov_store16)

/* ── Indirect calls (indirect-calls) ─────────────────────────────────
 *
 * clang calls this with the callee address before every indirect call. Edge
 * coverage sees the callee's entry block but not the (site, callee) pair:
 * a vtable or function-pointer table dispatches the same blocks from many
 * sites, and one site reaching a new table slot is a new behaviour.
 *
 *     call site (return address) --.
 *                                  +--> hash --> synthetic id
 *     callee    (this call)     ---'
 *
 * Both keys are base-relative, so ids are stable across ASLR. A callee
 * outside this module (libc, another DSO) has an offset that moves every
 * run, so it is dropped, like stack/heap addresses in __afl_dataflow.
 * Opt-in at build time (--indir-cov / --sancov=...,indirect-calls): no
 * instrumented call, no callback, no map pressure.
 *
 * The return address must be taken in the callback's own body. */
__attribute__((visibility("hidden"))) __AFL_NO_COV
void __sanitizer_cov_trace_pc_indir(uintptr_t callee) {
    if (callee - __afl_img_lo >= __afl_img_hi - __afl_img_lo) return;  /* also lo == hi == 0 */
    if (!__afl_area || __afl_ijon_muted()) return;

    uintptr_t site = (uintptr_t)__builtin_return_address(0);
    uint64_t h = 1469598103934665603ULL; /* FNV-1a, as __afl_dataflow */
    h = (h ^ (site - __afl_data_base)) * 1099511628211ULL;
    h = (h ^ 0x494e444952454354ULL) * 1099511628211ULL; /* "INDIRECT" salt */
    h = (h ^ (callee - __afl_data_base)) * 1099511628211ULL;
    __afl_map_id(__AFL_SYNTH_ID(h >> 32));
}

/* ── PC-keyed edge coverage (-fsanitize-coverage=trace-pc) ─────────────
 *
 * Independent of the AFLGo distance channel: gcc has no trace-pc-guard, so
 * trace-pc is how a gcc build gets automatic edge coverage at all, and it must
 * keep working under -D__AFL_DISTANCE_MODE=0 (distance only adds the table
 * probe below).
 *
 * Ids are mixed to __AFL_TRACEPC_BITS. The raw key is a sparse code offset
 * whose low bits are shared by neighbouring blocks, so prev ^ cur aliases:
 * clang fed `key >> 1` raw until scheme 3 and merged ~2% of edges (2.3% on
 * tests/test_regression_tracepc_alias.py). The width is private to this
 * callback and never touches __afl_loc_mask, so hand-written __afl_map_edge
 * ids in the same binary keep their width.
 *
 *   clang  Fibonacci hash, top 24 bits: one multiply (~1.1 ns per callback
 *          over raw; splitmix measured the same). Full dense width: its
 *          trace-pc builds (distance, ngram) are the large targets, and the
 *          block count is unknown here.
 *   gcc    splitmix & 20 bits, unchanged, so state saved under it stays valid. */
#ifndef __AFL_TRACEPC_BITS
#  if defined(__clang__)
#    define __AFL_TRACEPC_BITS 24
#  else
#    define __AFL_TRACEPC_BITS 20
#  endif
#endif
#if __AFL_TRACEPC_BITS > 24 || __AFL_TRACEPC_BITS < 8
#error "__AFL_TRACEPC_BITS must be in [8, 24] (see VIRGIN_DENSE_MAX)"
#endif
#define __AFL_TRACEPC_SALT 0x3c6ef372fe94f82bULL
#define __AFL_TRACEPC_GOLDEN 0x9E3779B97F4A7C15ULL  /* 2^64 / phi, odd */

static uint64_t   __afl_base = 0;           /* dladdr-derived object base */

/* PC -> base-relative key, resolving __afl_base lazily on first use (any
 * caller works to resolve it -- dladdr identifies the mapped object, not
 * the specific PC within it). Shared by __sanitizer_cov_trace_pc() and
 * __sanitizer_cov_trace_pc_guard(); matches the forward declaration above
 * so the guard callback, defined earlier in this file, can call it. */
__AFL_NO_COV static uint64_t __afl_pc_key(uintptr_t pc) {
    if (__afl_base == 0) {
        Dl_info info;
        if (dladdr((void *)pc, &info) && info.dli_fbase)
            __afl_base = (uintptr_t)info.dli_fbase;
        else
            __afl_base = 1;  /* dladdr failed — treat the PC as absolute */
    }
    return (uint64_t)pc - __afl_base;
}

/* Hidden visibility: same PLT-interposition rationale as the guard
 * callbacks -- the CLI's libasan LD_PRELOAD must not shadow this.
 * __AFL_GCC_NO_COV is load-bearing: without it gcc instruments this very
 * function and recurses (see its definition). */
__AFL_GCC_NO_COV __attribute__((visibility("hidden")))
void __sanitizer_cov_trace_pc(void) {
    uintptr_t pc = (uintptr_t)__builtin_return_address(0);
    uint64_t key = __afl_pc_key(pc);

#if defined(__clang__)
    /* Fibonacci hash, top bits: one multiply spreads neighbouring keys. */
    uint32_t v = (uint32_t)((key * __AFL_TRACEPC_GOLDEN) >> (64 - __AFL_TRACEPC_BITS));
#else
    uint32_t v = __afl_guard_mix(key ^ __AFL_TRACEPC_SALT) &
                 (uint32_t)((1ULL << __AFL_TRACEPC_BITS) - 1);
#endif
    __afl_map_loc(v ? v : 1);
#if __AFL_DISTANCE_MODE
    __afl_probe_distance(key);
#endif
}

/* ── AFLGo distance channel (__AFL_DISTANCE_MODE builds only) ─────────
 *
 * Distance builds compile the target with -fsanitize-coverage=trace-pc
 * instead of trace-pc-guard, so __sanitizer_cov_trace_pc() receives the
 * PC of every instrumented site.  We (1) record the edge (PC-based),
 * and (2) look up the block's AFLGo distance in a table the fuzzer
 * uploads to a second SHM segment (__AFL_DIST_SHM_ID), accumulating
 * sum/count written to the tail of the coverage SHM at reset.
 *
 * The distance table keys are block addresses relative to the object's
 * load base; the runtime key is pc - dladdr_base.  Entries with
 * key == 0 are empty slots.  Blocks without a table entry do not
 * contribute to the average (AFLGo semantics).                       */

#if __AFL_DISTANCE_MODE

/* Layout must match DistanceTableShm (Python): 4-byte header = SLOT
 * capacity (power of two >= 2x entries — the slack guarantees empty
 * slots so the k == 0 probe break fires on misses instead of scanning
 * the whole table), then 16-byte entries (u64 key, u32 dist, u32
 * node_idx) inserted at key % capacity with linear probing, exactly
 * like the lookup below. Packed keeps the C stride at 16 — without it
 * the struct pads and every entry misreads. node_idx feeds the
 * K-Scheduler node bitmap; NODE_IDX_NONE-equivalent values fail the
 * bounds check below. */
struct __afl_dist_entry {
    uint64_t key;
    uint32_t dist;
    uint32_t node_idx;
} __attribute__((packed));

static uint32_t   __afl_dist_cap = 0;      /* slot capacity, read at attach */
static struct __afl_dist_entry *__afl_dist_table = NULL;
static uint32_t   __afl_dist_window = 0;    /* max slots one lookup walks */
static uint64_t   __afl_dist_sum = 0;
static uint64_t   __afl_dist_hits = 0;

/* Likelihood-metric site counters (DistHitsShm): u32 slots head, then one
 * u32 count per distance-table slot, bumped on every table hit. Cumulative;
 * Python reads deltas. Plain increment: a lost update under threads only
 * blurs a statistic. Slots bound the index if the table is swapped. */
static uint32_t  *__afl_dist_hit_cnt = NULL;
static uint32_t   __afl_dist_hit_slots = 0;

/* K-Scheduler node-visit bitmap (see NodeBitmapShm): u32 size_bytes head,
 * then the payload. Eagerly written on probe hits, read-and-cleared by
 * Python after each execution — no destructor writer. */
static uint8_t   *__afl_node_bitmap = NULL;
static uint32_t   __afl_node_bitmap_bytes = 0;

#endif /* __AFL_DISTANCE_MODE */

/* Attach an auxiliary segment whose u32 header sizes its payload, and
 * refuse it when header + payload overruns the segment: both headers are
 * trusted as loop bounds on the hot path. Returns NULL on any failure. */
__AFL_GCC_NO_COV static void *__afl_attach_sized(const char *env, uint64_t entry_bytes) {
    char *id = getenv(env);
    if (!id) return NULL;
    int shmid = __afl_parse_shmid(id);
    if (shmid < 0) {
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return NULL;
    }
    void *p = shmat(shmid, NULL, 0);
    if (p == (void *)-1) {
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return NULL;
    }

    /* Size first: the u32 header must itself lie inside the segment, and an
     * IPC_STAT failure leaves the size unverified. The header is a loop bound
     * on the hot path, so either case refuses the segment. */
    struct shmid_ds ds;
    if (shmctl(shmid, IPC_STAT, &ds) != 0 || (uint64_t)ds.shm_segsz < 4) {
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return NULL;
    }
    uint64_t head = *(uint32_t *)p;
    uint64_t need = 4 + head * entry_bytes;
    if (head == 0 || (uint64_t)ds.shm_segsz < need) {
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return NULL;
    }
    return p;
}

#if __AFL_DISTANCE_MODE
/* Auxiliary segment held by id. A resize re-runs __afl_map_shm, which used
 * to shmat the same id again each time and never detach the last one. */
struct __afl_aux_seg {
    int   shmid;
    void *seg;
};

/* 1 when env still names the segment a holds: nothing to attach. */
__AFL_GCC_NO_COV static int __afl_aux_held(const char *env, const struct __afl_aux_seg *a) {
    const char *id = getenv(env);
    return a->seg && id && __afl_parse_shmid(id) == a->shmid;
}

/* Hold p, attached from env; the previous segment is retired like a
 * resized edge table (a probe may still be reading it). */
__AFL_GCC_NO_COV static void __afl_aux_hold(const char *env, struct __afl_aux_seg *a, void *p) {
    __afl_shm_retire(a->seg);
    a->shmid = __afl_parse_shmid(getenv(env));
    a->seg   = p;
}

static struct __afl_aux_seg __afl_node_seg = {-1, NULL};
static struct __afl_aux_seg __afl_dist_seg = {-1, NULL};
static struct __afl_aux_seg __afl_dist_hits_seg = {-1, NULL};

__AFL_GCC_NO_COV static void __afl_map_node_shm(void) {
    if (__afl_aux_held("__AFL_NODE_BITMAP_ID", &__afl_node_seg)) return;
    void *p = __afl_attach_sized("__AFL_NODE_BITMAP_ID", 1);
    if (!p) return;
    uint32_t bytes = *(uint32_t *)p;
    if (bytes > (1u << 28)) {  /* insane header: detach, don't leak the mapping */
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return;
    }
    __afl_node_bitmap_bytes = bytes;
    __afl_node_bitmap = (uint8_t *)((uint8_t *)p + 4);
    __afl_aux_hold("__AFL_NODE_BITMAP_ID", &__afl_node_seg, p);
}
#endif /* __AFL_DISTANCE_MODE */

/* Block bitmap (see __afl_block_mark). Once: a resize re-runs map_shm. */
__AFL_GCC_NO_COV static void __afl_map_block_shm(void) {
    if (__afl_block_bitmap) return;
    void *p = __afl_attach_sized("__AFL_BLOCK_BITMAP_ID", 1);
    if (!p) return;

    /* head = guard-site slot + payload; no payload means nothing to mark. */
    uint32_t head = *(uint32_t *)p;
    if (head <= 4 || head > (1u << 28)) {
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return;
    }
    __afl_block_sites = (uint32_t *)p + 1;
    *__afl_block_sites = __afl_guard_total;
    __afl_block_bits = (head - 4) * 8;
    __afl_block_bitmap = (uint8_t *)p + 8;
}

/* C11 segment (see struct __afl_c11_seg). Once, like the block bitmap. */
__AFL_GCC_NO_COV static void __afl_map_c11_shm(void) {
    if (__afl_c11) return;
    void *p = __afl_attach_sized("__AFL_C11_SHM_ID", 1);
    if (!p) return;

    uint32_t head = *(uint32_t *)p;
    if (head <= __AFL_C11_HEAD_BYTES || head > (1u << 28)) {
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return;
    }
    __afl_c11_entries = head - __AFL_C11_HEAD_BYTES;
    __afl_c11 = (struct __afl_c11_seg *)p;
}

/* ── IJON annotations (ijon.h) ────────────────────────────────────────
 *
 * The target names the state it cares about; the fuzzer rewards progress
 * in it (Aschermann et al., S&P 2020). API and helper hashes follow the
 * upstream runtime (RUB-SysSec/ijon llvm_mode/afl-llvm-rt.o.c). Channels:
 *
 *   ijon_map_set/inc   (state ^ addr) becomes a synthetic edge, like
 *                      __sfuzz_state, so every coverage consumer sees it.
 *                      __afl_map_id, not the prev_loc chain: the real edge
 *                      after an annotation keeps its id (COMPCOV's rule).
 *   ijon_max/ijon_min  raise a u64 slot in the max-map segment
 *                      ($__AFL_IJON_SHM_ID); Python admits an input that
 *                      beats the campaign max of any slot.
 *   ijon_xor_state     per-thread state xored into map_set/inc addresses
 *                      and every real edge id (ANY path; see __ijon_edges).
 *   ijon_disable_*     no edge, synthetic edge or IJON write from this thread
 *                      until ijon_enable_feedback. Not covered: inline
 *                      counters, which are process-wide and folded at the end.
 *
 * Max-map segment, owned by adapters/shm.py IjonMaxShm:
 *
 *   offset 0  uint32  head    8-byte words, header included (slots + 1)
 *   offset 4  uint32  dirty   set here on any raise, cleared by Python
 *   offset 8  uint64  slots[head - 1]   power of two; slot ids wrap
 *   ...       4 pad bytes: __afl_attach_sized checks 4 + head * 8
 *
 * A separate segment, so the edge segment layout (and __AFL_SHM_LAYOUT)
 * is unchanged. Python zeroes the slots after every read. No-op without
 * the segment, and in a target with no annotations nothing calls here.
 *
 * Every entry point is noinline: -include puts this file in the target's
 * TU, and an inlined body's branches become edges of the caller (the
 * __afl_run_reset lesson). Upstream links them from a separate object. */
#define IJON_SET_SALT 0x494a4f4e53455431ULL   /* "IJONSET1" */
#define IJON_INC_SALT 0x494a4f4e494e4331ULL   /* "IJONINC1" */
#define IJON_MAX_WORDS (1u << 20)             /* header sanity cap */
#define IJON_STACK_FRAMES 16                  /* upstream hashstack depth */

/* Per-run dedup of map_set ids: direct-mapped, epoch-tagged, so a run
 * reset is one increment instead of a clear. A collision re-maps an id
 * (one extra hit), never drops one. Example: IJON_SET(3) in a loop of
 * 50 leaves count 1, so the hit-count bucket does not move with reps. */
#define IJON_SEEN_SLOTS 256

struct __ijon_seen_entry {
    uint32_t id;
    uint32_t epoch;
};

static __thread struct __ijon_seen_entry __ijon_seen[IJON_SEEN_SLOTS];
static __thread uint32_t __ijon_epoch = 1;
static __thread uint32_t __ijon_state_log = 0;

static uint64_t *__ijon_slots = NULL;
static uint32_t *__ijon_dirty = NULL;
static uint32_t  __ijon_mask  = 0;

/* Once: a resize re-runs map_shm, and the segment never changes. */
__AFL_GCC_NO_COV static void __afl_map_ijon_shm(void) {
    if (__ijon_slots) return;
    void *p = __afl_attach_sized("__AFL_IJON_SHM_ID", sizeof(uint64_t));
    if (!p) return;

    /* Slots must be a power of two: the slot wrap is a mask. */
    uint32_t head = *(uint32_t *)p;
    uint32_t n = head - 1;
    if (head < 2 || head > IJON_MAX_WORDS || (n & (n - 1))) {
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        return;
    }
    __ijon_dirty = (uint32_t *)p + 1;
    __ijon_mask  = n - 1;
    __atomic_store_n(&__ijon_slots, (uint64_t *)p + 1, __ATOMIC_RELEASE);
}

/* Per-run reset (__afl_run_reset): set-dedup, state and the feedback
 * switch must not leak from one input into the next. */
__AFL_NO_COV static inline void __ijon_run_reset(void) {
    __ijon_epoch++;
    __ijon_state = 0;
    __ijon_state_log = 0;
    __ijon_off = 0;
}

__AFL_NO_COV static inline uint32_t __ijon_id(uint64_t salt, uint32_t addr) {
    uint64_t h = 1469598103934665603ULL;   /* FNV-1a, as __sfuzz_state */
    h = (h ^ salt) * 1099511628211ULL;
    h = (h ^ (addr ^ __ijon_state)) * 1099511628211ULL;
    return __AFL_SYNTH_ID(h >> 32);
}

/* ── map channel ── */

__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_map_set(uint32_t addr) {
    if (!__afl_area || __ijon_off) return;

    uint32_t id = __ijon_id(IJON_SET_SALT, addr);
    struct __ijon_seen_entry *e = &__ijon_seen[id & (IJON_SEEN_SLOTS - 1)];
    if (e->id == id && e->epoch == __ijon_epoch) return;   /* set this run */

    e->id = id;
    e->epoch = __ijon_epoch;
    __afl_map_id(id);
}

__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_map_inc(uint32_t addr) {
    if (!__afl_area || __ijon_off) return;
    __afl_map_id(__ijon_id(IJON_INC_SALT, addr));
}

/* ── max channel ── */

/* CAS loop: two threads raising one slot must keep the larger value. */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_max(uint32_t addr, uint64_t value) {
    uint64_t *slots = __atomic_load_n(&__ijon_slots, __ATOMIC_ACQUIRE);
    if (!slots || __ijon_off) return;

    uint64_t *p = &slots[addr & __ijon_mask];
    uint64_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (value > cur) {
        if (!__atomic_compare_exchange_n(p, &cur, value, 1,
                                         __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            continue;
        __atomic_store_n(__ijon_dirty, 1u, __ATOMIC_RELAXED);
        return;
    }
}

/* Smallest value = largest complement; 0 stays "never set". */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_min(uint32_t addr, uint64_t value) {
    ijon_max(addr, UINT64_MAX - value);
}

/* ── state ── */

/* First use: leave the FAST path for good (see __ijon_edges). */
__AFL_NO_COV static inline __attribute__((always_inline)) void __ijon_need_edges(void) {
    if (__builtin_expect(__ijon_edges, 1)) return;
    __ijon_edges = 1;
    __afl_fast = 0;
}

__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_xor_state(uint32_t value) {
    __ijon_need_edges();
    __ijon_state ^= value;
}

/* State = xor of the last four pushed bytes: order-sensitive history.
 * Example: push(1), push(2) and push(2), push(1) are different states. */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_push_state(uint32_t value) {
    __ijon_need_edges();
    __ijon_state ^= __ijon_state_log;
    __ijon_state_log = (__ijon_state_log << 8) | (value & 0xff);
    __ijon_state ^= __ijon_state_log;
}

__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_enable_feedback(void) {
    __ijon_off = 0;
}

__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV void ijon_disable_feedback(void) {
    __ijon_need_edges();
    __ijon_off = 1;
}

/* ── helpers (upstream definitions) ── */

/* Bytes equal before the first mismatch or NUL. */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV uint32_t ijon_strdist(char *a, char *b) {
    uint32_t i = 0;
    while (a[i] && b[i] && a[i] == b[i]) i++;
    return i;
}

/* Bytes equal before the first mismatch, NULs included. */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV uint32_t ijon_memdist(char *a, char *b, size_t len) {
    uint32_t i = 0;
    while (i < len && a[i] == b[i]) i++;
    return i;
}

/* splitmix64 finalizer. */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV uint64_t ijon_simple_hash(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV uint32_t ijon_hashint(uint32_t old, uint32_t val) {
    return (uint32_t)ijon_simple_hash(((uint64_t)old << 32) | val);
}

/* (char) cast kept from upstream: bytes >= 0x80 hash sign-extended. */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV uint32_t ijon_hashmem(uint32_t old, char *val, size_t len) {
    old = ijon_hashint(old, (uint32_t)len);
    for (size_t i = 0; i < len; i++) old = ijon_hashint(old, (uint32_t)(int)val[i]);
    return old;
}

__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV uint32_t ijon_hashstr(uint32_t old, char *val) {
    return ijon_hashmem(old, val, strlen(val));
}

/* Hash of the call stack. Return addresses are made load-base relative
 * under FUZZER_KEEP_ASLR, the __afl_compcov_site rule, so ids are
 * exec-stable. Frame 0 (this function) is skipped. */
__attribute__((visibility("default"), noinline))
__AFL_GCC_NO_COV uint32_t ijon_hashstack(void) {
    void *frames[IJON_STACK_FRAMES];
    int n = backtrace(frames, IJON_STACK_FRAMES);
    int rel = __afl_ctx_use_relative();

    uint64_t h = 0;
    for (int i = 1; i < n; i++) {
        uintptr_t a = (uintptr_t)frames[i];
        uintptr_t base = rel ? __afl_ctx_resolve_base(frames[i]) : 0;
        h ^= ijon_simple_hash(a - base);
    }
    return (uint32_t)h;
}

#if __AFL_DISTANCE_MODE
/* An id change under a concurrently probing thread can still pair one
 * table with the other's bounds; ids change only at campaign setup. */
__AFL_GCC_NO_COV static void __afl_map_dist_shm(void) {
    if (__afl_aux_held("__AFL_DIST_SHM_ID", &__afl_dist_seg)) return;
    void *p = __afl_attach_sized("__AFL_DIST_SHM_ID", sizeof(struct __afl_dist_entry));
    if (!p) return;

    /* The probe masks with capacity - 1 instead of % capacity. */
    uint32_t cap = *(uint32_t *)p;
    if (cap == 0 || (cap & (cap - 1))) {
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        __afl_dist_table = NULL;  /* no stale table from an earlier attach */
        return;
    }
    /* Trailer after the slots: the writer's max displacement D. No key sits
     * more than D past its home, so D + 1 slots bound every lookup, even in
     * a table with no empty slot. No trailer (older writer) or D >= cap (a
     * shrunk header reads slot bytes as D): walk cap, as before. */
    __afl_dist_window = cap;
    uint64_t slots_end = 4 + (uint64_t)cap * sizeof(struct __afl_dist_entry);
    struct shmid_ds ds;
    int shmid = __afl_parse_shmid(getenv("__AFL_DIST_SHM_ID"));
    if (shmctl(shmid, IPC_STAT, &ds) == 0 && (uint64_t)ds.shm_segsz >= slots_end + 4) {
        uint32_t d = *(uint32_t *)((uint8_t *)p + slots_end);
        if (d < cap) __afl_dist_window = d + 1;
    }

    /* Bound fixed here, checked against the segment size by
     * __afl_attach_sized: the live header is the fuzzer's to rewrite, and
     * a larger value read per probe masked past the segment. */
    __afl_dist_cap = cap;
    __afl_dist_table = (struct __afl_dist_entry *)((uint8_t *)p + 4);
    __afl_aux_hold("__AFL_DIST_SHM_ID", &__afl_dist_seg, p);
}

/* Site counters, after the table: refused unless the slot count equals the
 * table capacity (counts are indexed by table slot). */
__AFL_GCC_NO_COV static void __afl_map_dist_hits_shm(void) {
    if (__afl_aux_held("__AFL_DIST_HITS_ID", &__afl_dist_hits_seg)) return;
    void *p = __afl_attach_sized("__AFL_DIST_HITS_ID", sizeof(uint32_t));
    if (!p) return;

    uint32_t slots = *(uint32_t *)p;
    if (!__afl_dist_table || slots != __afl_dist_cap) {
        shmdt(p);
        __afl_health[__AFL_HEALTH_SEG_REJECTED]++;
        __afl_dist_hit_cnt = NULL;
        return;
    }
    __afl_dist_hit_slots = slots;
    __afl_dist_hit_cnt = (uint32_t *)((uint8_t *)p + 4);
    __afl_aux_hold("__AFL_DIST_HITS_ID", &__afl_dist_hits_seg, p);
}

/* Distance-table lookup + node-bitmap probe for one already-computed key.
 * Shared by __sanitizer_cov_trace_pc() (PC-based edge, trace-pc builds) and
 * __sanitizer_cov_trace_pc_guard() (guard-counter edge, trace-pc-guard
 * builds) — the AFLGo distance / K-Scheduler node-bitmap channel works
 * under either coverage flavor as long as icfg.py's probe-key scan looks
 * for calls to whichever of the two symbols the build actually calls. */
__AFL_NO_COV static void __afl_probe_distance(uint64_t key) {
    if (!__afl_dist_table) return;

    /* Capacity is a nonzero power of two (checked at attach): & replaces a
     * division per probe step, 29.7 -> 19.3 ns per lookup (clang -O2). */
    uint32_t mask = __afl_dist_cap - 1;
    uint32_t pos = (uint32_t)(key & mask);
    /* window <= capacity (attach), so no clamp per lookup. */
    uint32_t n = __afl_dist_window;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = (pos + i) & mask;
        uint64_t k = __afl_dist_table[idx].key;
        if (k == 0) break;  /* empty slot — no distance for this block */
        if (k == key) {
            __afl_dist_sum += __afl_dist_table[idx].dist;
            __afl_dist_hits++;
            if (__afl_dist_hit_cnt && idx < __afl_dist_hit_slots)
                __afl_dist_hit_cnt[idx]++;
            uint32_t nidx = __afl_dist_table[idx].node_idx;
            if (__afl_area && __afl_node_bitmap &&
                nidx < __afl_node_bitmap_bytes * 8u) {
                /* Test, then atomic OR, as __afl_block_mark: a plain |=
                 * lost a node when two threads shared the byte. */
                uint8_t bit = (uint8_t)(1u << (nidx & 7u));
                if (!(__afl_node_bitmap[nidx >> 3] & bit))
                    __atomic_fetch_or(&__afl_node_bitmap[nidx >> 3], bit, __ATOMIC_RELAXED);
            }
            break;
        }
    }
}

#endif /* __AFL_DISTANCE_MODE */

#if __AFL_DISTANCE_MODE
/* Write the accumulated distance sum/count to the SHM tail (16 bytes
 * past the edge table; the Python side always allocates them).
 * count==0 means "no distance data" for the reader. */
__AFL_GCC_NO_COV static void __afl_write_distance_tail(void) {
    /* Size first, acquire, then the table -- the publish order in
     * __afl_map_shm (see __afl_map_from_home). The reverse (table, then a
     * plain size) paired a retired table with a new size and wrote past
     * its end; size-first keeps every interleaving inside a mapped
     * segment: an old size lands inside the new, larger table. */
    uint32_t size = __atomic_load_n(&__afl_map_size, __ATOMIC_ACQUIRE);
    struct __afl_entry *area = __afl_area;
    if (area) {
        uint64_t *dist_sum = (uint64_t *)((uint8_t *)area +
                                          size * sizeof(struct __afl_entry));
        __afl_wtok_t wk = __afl_wguard_open_cold();
        *dist_sum = __afl_dist_sum;
        *(dist_sum + 1) = __afl_dist_hits;
        __afl_wguard_close_cold(wk);
    }
}
#endif /* __AFL_DISTANCE_MODE */

/* ── LLVM stack depth tracking ────────────────────────────────────────
 * The sanitizer runtimes (ASAN/TSAN/UBSAN coverage) provide
 * __sancov_lowest_stack as a TLS variable that they call themselves; we
 * must NOT define it — under clang the sanitizer runtime is linked for
 * any sanitizer or sanitize-coverage build, and a function
 * definition with the same name collides with the runtime's TLS
 * variable at link time ("TLS definition ... mismatches non-TLS").
 * Nothing outside the runtimes calls it, so omitting it is safe. */

/* ── Per-run state ─────────────────────────────────────────────────────
 * What a run must not inherit from the previous one in the same process:
 * the prev_loc chain (else the first edge id depends on the last input),
 * path hash, stack window, and the calling thread's SGFuzz/LTL/IJON state.
 * Table, generation and header are left alone, so it stacks with the
 * fuzzer's reset_edge_map(). Uninstrumented and out of line: inlined into
 * the instrumented guard, its sfuzz branch became an edge of the run. */
__attribute__((noinline))
__AFL_NO_COV static void __afl_run_reset(void) {
#if __AFL_NGRAM_K > 2
    memset(__afl_prev_locs, 0, sizeof(__afl_prev_locs));
    __afl_prev_idx = 0;
#else
    __afl_prev_loc = 0;
#endif
    __ltl_prev_event = LTL_NO_OFFSET;
    __ijon_run_reset();
    __afl_path_hash_acc = 0;
    __afl_max_stack_depth = 0;
    __afl_stack_base = 0;
    __afl_iter_edge_count = 0;

    /* digest == 0 <=> every slot is 0 (bar a 2^-64 xor cancellation), so
     * targets without state variables skip the 2 KiB clear. */
    if (__sfuzz_digest) {
        memset(__sfuzz_prev, 0, sizeof(__sfuzz_prev));
        __sfuzz_digest = 0;
    }
}

/* Per-exec reset for in-process drivers; no generation bump. */
__attribute__((visibility("default")))
__AFL_NO_COV void __afl_exec_reset(void) {
    __afl_run_reset();
}

/* ── Reset (zero all entries between iterations) ───────────────────────
 * Also writes accumulated metadata (stack_depth, path_hash) to the
 * metadata region so Python can read them, then resets accumulators. */

__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __afl_map_reset(void) {
    if (__afl_area) {
        /* Advance the tag that is actually in effect, which lives in the
         * diag word: __afl_map_edge reads it from there, and the fuzzer's
         * reset_edge_map() writes it there. The private static is only the
         * fallback for a target running with no segment attached.
         *
         * This used to increment the static and write the result to the
         * word, which is correct only while the two cannot disagree. They
         * could not, for an accidental reason: __afl_map_shm() zeroed the
         * word's generation bits at attach, matching a freshly-zeroed
         * static. Now that attach preserves the fuzzer's tag, a static at 0
         * against a word at 1 writes 1 back -- no advance at all, leaving
         * the previous execution's entries readable as live. */
        uint32_t gen = __afl_generation;
        if (__afl_gen_word)
            gen = *__afl_gen_word & __AFL_GEN_MASK;
        __afl_generation = (gen + 1) & __AFL_GEN_MASK;
        __afl_wtok_t wk = __afl_wguard_open_cold();

        /* Generation tags are 8 bits, so they repeat every 256 resets. An
         * entry keeps the tag of the last execution in which its edge
         * fired, so an edge that fired once and then went quiet is read as
         * live again exactly 256 executions later -- a ghost edge, credited
         * to an execution that never reached that code.
         *
         * Measured pre-fix: fire edge A once, then run N executions that
         * never fire it, and A reappears in the live set at N = 256, 512,
         * 768 ... The reclaim fix does not help here; it is the tag space
         * that is too small, not the reclaim logic.
         *
         * Wiping the table on wrap bounds staleness to one 256-execution
         * cycle and cannot alias. Cost is one memset per 256 resets --
         * ~86.9us amortised over 256 executions, ~0.34us each, against the
         * 2.2us the generation scheme saves on every other execution. The
         * win that motivated generation tagging is kept; only the aliasing
         * is paid for.
         *
         * The wipe must happen when the counter returns to 0, i.e. covering
         * every entry written under any prior tag. */
        if (__afl_generation == 0) {
            for (uint32_t i = 0; i < __afl_map_size; i++) {
                __afl_area[i].edge_id = 0;
                __afl_area[i].count   = 0;
            }
        }

        if (__afl_gen_word) {
            *__afl_gen_word = __afl_generation;
        }

        /* Bits mean "went live this generation"; the bump made every entry
         * stale. Same clear as shm.py reset_edge_map(). After the word
         * write: this function's own edges land in the new generation. */
        if (__afl_touched)
            memset(__afl_touched, 0,
                   ((size_t)__afl_map_size / 64 + ((size_t)__afl_map_size % 64 != 0))
                       * sizeof(uint64_t));

        /* Write metadata before resetting accumulators */
        if (__afl_stack_depth) {
            *__afl_stack_depth = __afl_max_stack_depth;
        }
        if (__afl_path_hash) {
            *__afl_path_hash = __afl_path_hash_acc;
        }
        if (__afl_edge_count) {
            *__afl_edge_count = __afl_total_edge_count;
        }
#if __AFL_DISTANCE_MODE
        __afl_write_distance_tail();
#endif
        __afl_wguard_close_cold(wk);
    }
    __afl_run_reset();
#if __AFL_DISTANCE_MODE
    __afl_dist_sum = 0;
    __afl_dist_hits = 0;
#endif
}

#if __AFL_DISTANCE_MODE
/* In-process (direct_lite) mode has no process boundary between
 * iterations and nothing calls __afl_map_reset — export a flush that
 * writes the accumulated tail and zeroes the accumulators WITHOUT
 * touching the edge table (the fuzzer reads coverage after the run).
 * The Python runner calls it after each in-process run. */
__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __afl_dist_flush(void) {
    __afl_write_distance_tail();
    __afl_dist_sum = 0;
    __afl_dist_hits = 0;
}

/* One-shot subprocess runs never call __afl_map_reset — write the tail
 * at process exit instead.  (Persistent/in-process loops call reset per
 * iteration and the destructor only repeats the final values.) */
__attribute__((destructor))
__AFL_GCC_NO_COV static void __afl_write_distance_tail_exit(void) {
    __afl_write_distance_tail();
}
#endif /* __AFL_DISTANCE_MODE */

#endif /* __AFL_EDGE */

#if __AFL_EDGE || __AFL_CMPLOG
/* ── Log descriptors the target can steal ─────────────────────────────
 *
 * The shim's log fds live in the target's fd table. A target that closes
 * every descriptor (daemon-style closefrom) and opens its own file gets
 * the same number back, and the shim's records went into the target's
 * file: measured, a target's output file held our CMP lines and the log
 * held nothing. Remember what each fd was opened on and check it before
 * writing; a stolen number is dropped (never closed -- it is the
 * target's now) and the path reopened. O_CLOEXEC: programs the target
 * execs never needed them. */
struct __afl_fd_id {
    dev_t dev;
    ino_t ino;
    int   fifo;   /* sink is a pipe: flush in atomic chunks */
};

#if __AFL_CMPLOG
static struct __afl_fd_id __afl_cmplog_fd_id;
#endif

__AFL_NO_COV static int __afl_log_open(const char *path, int extra_flags, struct __afl_fd_id *id) {
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | extra_flags, 0644);
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0) {
        id->dev = st.st_dev;
        id->ino = st.st_ino;
        id->fifo = S_ISFIFO(st.st_mode);
    }
    return fd;
}

/* 1 when fd still refers to the file it was opened on. fstat(2) is
 * async-signal-safe, so the crash-handler flush may call this. */
__AFL_NO_COV static int __afl_log_fd_ours(int fd, const struct __afl_fd_id *id) {
    struct stat st;
    return fd >= 0 && fstat(fd, &st) == 0 && st.st_dev == id->dev && st.st_ino == id->ino;
}

/* Before a write: drop a stolen fd and reopen the path from *env*. */
__AFL_NO_COV static void __afl_log_keep(int *fd, struct __afl_fd_id *id, const char *env,
                                        int extra_flags) {
    if (*fd < 0 || __afl_log_fd_ours(*fd, id)) return;
    const char *path = getenv(env);
    *fd = (path && path[0]) ? __afl_log_open(path, extra_flags, id) : -1;
}
#endif

#if __AFL_EDGE
#include <sched.h>

#define LTL_ENV "__LTL_EVENTS_OUT"
#define LTL_FD_UNOPENED (-2)
#define LTL_FD_OPENING  (-3)
/* Yields a waiter spends on another thread's open(2) before dropping the
 * event: the opener may be this thread, interrupted by a signal handler. */
#define LTL_OPEN_YIELDS 4096

static int __ltl_fd = LTL_FD_UNOPENED;  /* < 0 and not the above: off */
static struct __afl_fd_id __ltl_fd_id;

/* First caller opens; a racing thread waits (one open(2)) rather than
 * opening a second fd. CAS, not a plain store: two threads both saw -2. */
__AFL_NO_COV static int __ltl_open(void) {
    int fd = __atomic_load_n(&__ltl_fd, __ATOMIC_ACQUIRE);
    if (fd == LTL_FD_UNOPENED &&
        __atomic_compare_exchange_n(&__ltl_fd, &fd, LTL_FD_OPENING, 0,
                                    __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE)) {
        const char *p = getenv(LTL_ENV);
        fd = (p && p[0]) ? __afl_log_open(p, 0, &__ltl_fd_id) : -1;
        __atomic_store_n(&__ltl_fd, fd, __ATOMIC_RELEASE);
        return fd;
    }
    for (int i = 0; fd == LTL_FD_OPENING && i < LTL_OPEN_YIELDS; i++) {
        sched_yield();
        fd = __atomic_load_n(&__ltl_fd, __ATOMIC_ACQUIRE);
    }
    return fd == LTL_FD_OPENING ? -1 : fd;
}

/* Target closed our fd and reused the number: reopen, never write it.
 * Once per run (first event), not per event: the fstat cost 2.5x per
 * event. An event after a mid-run steal still lands in the target's file
 * until the next run's first event. */
__AFL_NO_COV static void __ltl_reclaim(void) {
    if (__ltl_open() >= 0) __afl_log_keep(&__ltl_fd, &__ltl_fd_id, LTL_ENV, 0);
}

__AFL_NO_COV static void __ltl_emit(uint32_t id, uint32_t offset) {
    int fd = __ltl_open();
    if (fd < 0) return;

    uint64_t d = __sfuzz_digest;
    uint32_t digest = d ? (uint32_t)((d >> 32) ^ d) | 1u : 0;
    uint32_t rec[3] = {id, offset, digest};
    ssize_t w = write(fd, rec, sizeof rec);
    (void)w;
}
#endif /* __AFL_EDGE */

/* ══════════════════════════════════════════════════════════════════════
 * Comparison logging (-D__AFL_CMPLOG=1)
 *
 * Two interception layers, one output stream ($_CMPLOG_OUT):
 *
 *   Layer 1  libc interposition via dlsym(RTLD_NEXT) — memcmp/strcmp/...
 *            Catches explicit library calls. Needs -fno-builtin-<fn> on
 *            the target or -O2 folds the call away before it can be seen
 *            (see $NOBUILTIN_CMP in tools/build_targets.sh).
 *   Layer 2  Clang -fsanitize-coverage=trace-cmp callbacks. Catches
 *            inlined/folded integer compares and switch dispatch, which
 *            Layer 1 cannot see at all.
 *
 * Record format, unchanged from cmplog_shim.c so existing logs still
 * parse (core/cmplog.py::collect_tokens):
 *   Layer 1:  CMP <hex a> <hex b> <result> <n>
 *   Layer 2:  CMP <hex a> <hex b> <result> <n> 0x<pc>
 * ══════════════════════════════════════════════════════════════════════ */
#if __AFL_CMPLOG

#define CMPLOG_BUFFER_SIZE (256 * 1024)

/* Longest operand pair written to the cmplog stream, in bytes. The record
 * writer truncates to this, so the interceptors must not promise more than
 * it records -- and memchr sizes a stack buffer from it. */
#define CMPLOG_MAX_OPERAND 64

/* Worst-case record: "CMP " + 2*2*64 hex + 4 separators + result + n + pc
 * + newline. 320 covers it with room to spare. */
#define CMPLOG_MAX_RECORD 320

/* Raw fd, not FILE*.
 *
 * The pre-crash flush runs inside a signal handler, and fwrite/fprintf are
 * not async-signal-safe -- cmplog_shim.c called both from its handler. A
 * raw descriptor plus write(2) is safe there, and drops the stdio lock from
 * a path that runs on every intercepted comparison. O_APPEND so the
 * external truncation in CmplogCollector.reset_log() stays coherent. */
static int    __afl_cmplog_fd  = -1;
static char   __afl_cmplog_buf[CMPLOG_BUFFER_SIZE];
static size_t __afl_cmplog_pos = 0;
static size_t __afl_cmplog_sent = 0;   /* flushed prefix of buf, see flush */
/* Record emission off (__cmplog_pause): the collector parses one round in
 * twenty, and ffmpeg emits ~400k records per run (3.1x the target's cost).
 * Counts/sites channels keep running. */
static int    __afl_cmplog_paused = 0;

/* Close *fd* only while it is ours; a stolen number is the target's. */
__AFL_NO_COV static void __afl_log_close(int *fd, const struct __afl_fd_id *id) {
    if (__afl_log_fd_ours(*fd, id)) close(*fd);
    *fd = -1;
}

/* One owner of buf/pos at a time. Without it two threads could both pass
 * the room check, one advance pos, and the other write a whole record past
 * the buffer end. Try-lock, never wait: a contended record is dropped and
 * counted (__AFL_HEALTH_CMPLOG_DROPPED), so a signal handler or the
 * re-entrant trace-cmp path can never deadlock on it. */
/* The word names its owner (0 = free): a thread-local's address. A crash
 * handler or guard landing interrupting our own writer may flush (pos only
 * advances once a record is complete) and must release, or siglongjmp
 * leaves the lock held for good. A separate thread-local "held" flag,
 * stored after the exchange, left a window: on ffmpeg_read (clang -O2) the
 * timeout tick landed there, ownership read "not mine", and every later
 * record dropped as CONTENDED. The CAS is now the only step. */
static volatile uintptr_t __afl_cmplog_lock = 0;
static __thread char __afl_cmplog_self;

/* 1 when this thread owns the lock. */
__AFL_NO_COV static inline int __afl_cmplog_mine(void) {
    return __atomic_load_n(&__afl_cmplog_lock, __ATOMIC_RELAXED) == (uintptr_t)&__afl_cmplog_self;
}

/* The atomic step of acquire: 1 when this call took the lock. */
__AFL_NO_COV static inline int __afl_cmplog_take(void) {
    uintptr_t free_word = 0;
    return __atomic_compare_exchange_n(&__afl_cmplog_lock, &free_word,
                                       (uintptr_t)&__afl_cmplog_self, 0,
                                       __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
}

__AFL_NO_COV static inline int __afl_cmplog_acquire(void) {
    if (__afl_cmplog_take()) return 1;

    __afl_health[__AFL_HEALTH_CMPLOG_DROPPED]++;
    __afl_health[__afl_cmplog_mine() ? __AFL_HEALTH_CMPLOG_REENTRANT
                                     : __AFL_HEALTH_CMPLOG_CONTENDED]++;
    return 0;
}

__AFL_NO_COV static inline void __afl_cmplog_release(void) {
    __atomic_store_n(&__afl_cmplog_lock, 0, __ATOMIC_RELEASE);
}

/* ── COMPCOV: partial-match feedback straight into the edge map ────────
 *
 * CMPLOG (above) reifies a comparison's operands so redqueen-style
 * substitution can solve it in one step, at the cost of a record per
 * fire and a Python-side drain/parse pass. COMPCOV answers a narrower
 * question -- "did this execution get *closer* to satisfying a wide
 * comparison than the last one?" -- and answers it for free: it folds
 * each byte of progress directly into the same edge table CMPLOG already
 * attaches to, with no log, no fd, no drain. Same technique as AFL++'s
 * laf-intel/CompareCoverage (split-compares / libcompcov): a comparison
 * that is all-or-nothing to plain edge coverage (the branch after it is
 * one bit, taken or not) becomes visible one matching byte at a time, so
 * novelty search has a gradient to climb instead of a wall to guess past.
 * Reference: https://github.com/AFLplusplus/AFLplusplus (laf-intel,
 * libcompcov), and the QEMU-mode writeup this file's byte-walk mirrors:
 * https://andreafioraldi.github.io/articles/2019/07/20/aflpp-qemu-compcov.html
 *
 * Off by default (level 0) even in a __AFL_CMPLOG=1 build -- it rides
 * the same Layer 1/2 interception CMPLOG already pays for (no separate
 * compile-time gate, no second libc interposer, no ODR risk from two
 * memcmp()s under two flags) but is not free at runtime: it turns one
 * comparison into up to N-1 extra edge-table probe/insert calls. Opt in
 * per run with $__AFL_COMPCOV_LEVEL:
 *   0  disabled (default)
 *   1  constant/immediate comparisons only -- fires from
 *      __sanitizer_cov_trace_const_cmp*, where the compiler has already
 *      told us one operand is a compile-time constant. Cheap: this class
 *      is rare relative to total comparison volume in most targets.
 *   2  all comparisons -- also fires from the non-const trace_cmp*
 *      callbacks and from the Layer 1 libc interceptors (memcmp/strcmp/
 *      strncmp/bcmp and the wide-char and case-insensitive variants).
 *      There is no runtime-cheap way to tell a "constant" byte buffer
 *      from a mutated one the way the compiler can for an integer
 *      immediate, so libc-level comparisons only ever fire at level 2.
 *
 * Requires __AFL_EDGE (the target actually attached to an edge map);
 * under __AFL_PRELOAD_ONLY the level is still parsed but every mark call
 * is a no-op, matching that build's documented absence of edge
 * machinery -- see __afl_compcov_mark's __AFL_EDGE=0 stub below.
 *
 * A COMPCOV mark is a synthetic edge, same idea and same trade as
 * __sfuzz_state's transition hash above, but inserted via __afl_map_id():
 * it bypasses the prev_loc chain, so the real edge after a comparison
 * keeps one id however far the match got. Bit 31 is set on every mark, and
 * whenever COMPCOV is on it is masked off every real id (see the id-space
 * note at __AFL_SYNTH_ID_BIT), so a mark can never equal a real edge id; it
 * can still collide with another synthetic channel. No channel of its own, so every existing
 * coverage consumer -- scoring, scheduling, admission, novelty -- sees
 * COMPCOV progress with no plumbing added. Marking every byte of a long
 * match also means a target with wide, hot comparisons wants a bigger
 * AFL_MAP_SIZE than an edge-only run of the same target, same caveat
 * upstream documents for laf-intel/CompCov. */
static int __afl_compcov_level = 0;

/* Longest byte-buffer comparison COMPCOV walks per call, independent of
 * CMPLOG_MAX_OPERAND: this cap bounds edge-table writes per intercepted
 * call (up to one per byte of match), not bytes logged, so it is kept
 * well below CMPLOG_MAX_OPERAND to keep the extra probe/insert cost
 * bounded even at level 2 on a target with long matching prefixes. */
#define COMPCOV_MAX_OPERAND 32

/* Forward decl: defined below, ahead of __afl_cmplog_bytes, which needs it
 * for the same reason -- bounding a byte-walk to memory that is actually
 * mapped and (for ASAN builds) unpoisoned before reading past a mismatch
 * that might be the buffer's own end. */
__AFL_NO_COV static size_t __afl_readable_len(const void *p, size_t want);

/* Where a byte walk stops. The value is the element width whose all-zero
 * match ends a string: bytes past the terminator are never compared (and
 * may be uninitialised), so marking them mints input-independent noise.
 *   strncmp("AB\0QQ", "AB\0QQ", 6) -> STR marks 0..2, MEM would mark 0..5 */
enum __afl_compcov_kind {
    COMPCOV_MEM  = 0,               /* memcmp/bcmp/wmemcmp: full length */
    COMPCOV_STR  = 1,               /* strcmp/strncmp: stop after '\0' */
    COMPCOV_WSTR = sizeof(wchar_t), /* wcscmp/wcsncmp: stop after L'\0' */
};

#if __AFL_EDGE
/* Exec-stable site key: the raw return address moves with ASLR, so a
 * target run with FUZZER_KEEP_ASLR=1 keys on the load-base-relative
 * offset instead -- same rule as __afl_get_caller_ctx(). */
__AFL_NO_COV static inline uint64_t __afl_compcov_site(void *pc) {
    uintptr_t addr = (uintptr_t)pc;
    if (!__afl_ctx_use_relative()) return addr;

    uintptr_t base = __afl_ctx_resolve_base(pc);
    return base ? addr - base : addr;
}

/* Fold one byte (or one power-of-two width step) of comparison progress
 * into the edge table as a synthetic edge, keyed on the comparison site
 * (__afl_compcov_site) and how far the match got. Same FNV-1a shape as
 * __sfuzz_state's hash, salted differently so the two synthetic-edge
 * channels do not structurally alias each other. */
__AFL_NO_COV static inline void __afl_compcov_mark(uint64_t site, uint32_t tag) {
    if (!__afl_area || __afl_ijon_muted()) return;

    uint64_t h = 1469598103934665603ULL; /* FNV-1a offset basis */
    h = (h ^ site) * 1099511628211ULL;
    h = (h ^ 0x434f4d5043564356ULL) * 1099511628211ULL; /* "COMPCVCV" salt */
    h = (h ^ tag) * 1099511628211ULL;
    __afl_map_id(__AFL_SYNTH_ID(h >> 32));
}

/* Layer 2: a and b are the raw operands of an n-byte trace-cmp callback
 * (n in {1,2,4,8}). Walks byte counts 1..n-1 (never n itself -- an
 * n-byte match is full equality, which already produces a genuine branch
 * edge right after the callback returns, so marking it here would just
 * duplicate that edge under a different id) and stops at the first byte
 * that breaks the low-to-high match, mirroring afl_compcov_log_32's
 * chained-if shape. is_const selects the level gate: the trace_const_cmp*
 * callbacks pass 1 (fires from level >= 1), the plain trace_cmp*
 * callbacks pass 0 (fires from level >= 2 only). */
__AFL_NO_COV static inline void __afl_compcov_ints(uint64_t a, uint64_t b, size_t n,
                                                    void *pc, int is_const) {
    int level = __afl_compcov_level;
    if (level < (is_const ? 1 : 2)) return;
    if ((a & 0xFF) != (b & 0xFF)) return; /* no progress: skip the site lookup */

    uint64_t site = __afl_compcov_site(pc);
    for (size_t i = 1; i < n; i++) {
        uint64_t mask = (i >= 8) ? ~0ULL : ((1ULL << (i * 8)) - 1);
        if ((a & mask) != (b & mask)) return;
        __afl_compcov_mark(site, (uint32_t)i);
    }
}

/* Layer 1: walks two byte buffers from the front, marking each matching
 * position before the first mismatch (or COMPCOV_MAX_OPERAND, whichever
 * is shorter) -- the libcompcov __compcov_trace shape. Only ever gated
 * at level 2: unlike an integer compare, a libc call site gives no
 * compiler-verified signal that either buffer is a constant. Caller is
 * responsible for n already being a length safe to read from both a and
 * b (the same n it already passed to __afl_cmplog_bytes). kind says
 * whether a matched terminator ends the walk (see enum __afl_compcov_kind). */
__AFL_NO_COV static inline void __afl_compcov_bytes(const void *a, const void *b, size_t n,
                                                     void *pc, enum __afl_compcov_kind kind) {
    if (__afl_compcov_level < 2 || !a || !b || n == 0) return;
    size_t k = n > COMPCOV_MAX_OPERAND ? COMPCOV_MAX_OPERAND : n;
    /* Same readability clamp __afl_cmplog_bytes applies: a caller-supplied
     * n (strncmp's bound, in particular) is not a promise that all n bytes
     * are mapped on both sides, only that reading up to the first
     * difference or terminator is safe. */
    size_t ka = __afl_readable_len(a, k), kb = __afl_readable_len(b, k);
    k = ka < kb ? ka : kb;
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    if (k == 0 || pa[0] != pb[0]) return; /* no progress: skip the site lookup */

    uint64_t site = __afl_compcov_site(pc);
    size_t w = (size_t)kind;
    for (size_t i = 0; i < k; i++) {
        if (pa[i] != pb[i]) return;
        __afl_compcov_mark(site, (uint32_t)i);

        /* Matched a whole element: stop if it was the terminator. */
        if (w == 0 || (i + 1) % w != 0) continue;
        size_t z = 0;
        while (z < w && pa[i + 1 - w + z] == 0) z++;
        if (z == w) return;
    }
}

/* ── VALUE PROFILE: operand distance as synthetic edges ───────────────
 *
 * COMPCOV sees a comparison get closer one matching low byte at a time.
 * Value profile (libFuzzer -use_value_profile, AFL++ -r) also sees bit
 * and magnitude progress: per site, the Hamming distance popcount(a^b)
 * and the bit length of |a-b| each become a synthetic edge, so an input
 * reaching a distance no earlier input reached is new coverage.
 *
 *   cmp4(0x41424344, 0x41424345): ham 1, arith bitlen(1) = 1
 *   cmp4(100, 4096) (a `<` bound): ham 5, arith bitlen(3996) = 12
 *
 * At most 65 + 65 ids per site, so corpus growth per site is bounded.
 * Each id enters once per run (epoch-tagged dedup, IJON's epoch), so its
 * hit count stays 1 and a loop around the compare adds no bucket noise.
 * The table is 2-way: a direct-mapped one let two colliding ids in one
 * loop evict each other every iteration (measured: count 100 for 100).
 * Live only with $__AFL_VP_SHM_ID attached; its `on` word lets Python
 * switch it on mid-run (--value-profile stall). */
#define VP_HAM_SALT   0x56414c50524f4631ULL   /* "VALPROF1" */
#define VP_ARITH_SALT 0x56414c50524f4632ULL   /* "VALPROF2" */
#define VP_SEEN_SETS  512   /* 2-way: 1024 ids per run before eviction */

/* Capability marker: core/elf.detect_vp_capable reads it by name. */
__attribute__((visibility("default"), used)) const uint32_t __afl_value_profile = 1;

static volatile uint32_t *__afl_vp_on = NULL;   /* segment word 1; NULL = no channel */
struct __afl_vp_set {
    struct __ijon_seen_entry way[2];
    uint32_t mru;   /* way hit or filled last */
};
static __thread struct __afl_vp_set __afl_vp_seen[VP_SEEN_SETS];

/* True when *id* was already marked this run; else records it. */
__AFL_NO_COV static inline int __afl_vp_seen_run(uint32_t id) {
    struct __afl_vp_set *set = &__afl_vp_seen[id & (VP_SEEN_SETS - 1)];
    uint32_t ep = __ijon_epoch;
    for (uint32_t w = 0; w < 2; w++) {
        if (set->way[w].id == id && set->way[w].epoch == ep) {
            set->mru = w;
            return 1;
        }
    }

    /* Victim: a stale way first, else the least recently used. */
    uint32_t v = set->way[0].epoch != ep ? 0 : set->way[1].epoch != ep ? 1 : set->mru ^ 1;
    set->way[v].id = id;
    set->way[v].epoch = ep;
    set->mru = v;
    return 0;
}

__AFL_NO_COV static inline void __afl_vp_mark(uint64_t site, uint64_t salt, uint32_t tag) {
    uint64_t h = 1469598103934665603ULL;   /* FNV-1a, as __afl_compcov_mark */
    h = (h ^ site) * 1099511628211ULL;
    h = (h ^ salt) * 1099511628211ULL;
    h = (h ^ tag) * 1099511628211ULL;
    uint32_t id = __AFL_SYNTH_ID(h >> 32);

    if (__afl_vp_seen_run(id)) return;
    __afl_map_id(id);
}

/* a, b: an n-byte comparison's operands (n in {1,2,4,8}). */
__AFL_NO_COV static inline void __afl_vp_ints(uint64_t a, uint64_t b, size_t n, void *pc) {
    if (!__afl_vp_on || !*__afl_vp_on || !__afl_area || __afl_ijon_muted()) return;

    uint64_t mask = n >= 8 ? ~0ULL : ((1ULL << (n * 8)) - 1);
    a &= mask;
    b &= mask;
    uint64_t site = __afl_compcov_site(pc);
    __afl_vp_mark(site, VP_HAM_SALT, (uint32_t)__builtin_popcountll(a ^ b));

    uint64_t d = a > b ? a - b : b - a;
    __afl_vp_mark(site, VP_ARITH_SALT, d ? 64u - (uint32_t)__builtin_clzll(d) : 0u);
}
#else /* !__AFL_EDGE: __AFL_PRELOAD_ONLY has no edge map to mark into */
__AFL_NO_COV static inline void __afl_vp_ints(uint64_t a, uint64_t b, size_t n, void *pc) {
    (void)a; (void)b; (void)n; (void)pc;
}
__AFL_NO_COV static inline void __afl_compcov_ints(uint64_t a, uint64_t b, size_t n,
                                                    void *pc, int is_const) {
    (void)a; (void)b; (void)n; (void)pc; (void)is_const;
}
__AFL_NO_COV static inline void __afl_compcov_bytes(const void *a, const void *b, size_t n,
                                                     void *pc, enum __afl_compcov_kind kind) {
    (void)a; (void)b; (void)n; (void)pc; (void)kind;
}
#endif /* __AFL_EDGE */

/* ── Per-callback comparison counters ($_CMPLOG_COUNTS) ───────────────
 *
 * The CMP record stream cannot answer "how many comparisons fired, and
 * how many were satisfied", for three structural reasons:
 *
 *   1. No function identity. Every layer-1 interceptor funnels into
 *      __afl_cmplog_bytes and every layer-2 callback into
 *      __afl_cmplog_ints, so a record cannot say which one produced it:
 *      const_cmp is indistinguishable from cmp, and a switch case is
 *      indistinguishable from an 8-byte compare.
 *   2. No multiplicity. The Python side dedups on (op_a, op_b, width)
 *      per batch and again against the running pair set, then truncates
 *      the log -- a comparison that fired a million times with the same
 *      operands reaches the collector once.
 *   3. No satisfied comparisons at all on layer 1. __afl_cmplog_bytes
 *      drops result == 0 on purpose (see its comment): a solved compare
 *      is exactly the pollution the pair pool must not carry. The record
 *      that would prove the compare was satisfied is the one never written.
 *
 * Counting therefore lives in the interceptors, ahead of the record
 * writer, and travels on its own channel. Two counters per site: fired
 * (the interceptor was entered) and asserted (the comparison's predicate
 * held -- operands equal for the cmp family, needle found for the search
 * family, non-empty span for strspn/strcspn, a == b for trace-cmp).
 *
 * The counts go to $_CMPLOG_COUNTS rather than into $_CMPLOG_OUT because
 * the collector caps its read of the record stream at 10k lines per pass
 * and truncates regardless; a CNT record past the cap would be silently
 * dropped, and rotation would eat it too.
 *
 * Dumps are DELTAS, zeroed as they are written. That makes summation on
 * the Python side correct in every execution mode without the reader
 * knowing anything about process lifetimes: a subprocess run dumps once
 * at exit, a direct_lite run dumps repeatedly into the same file, and
 * both simply add up.
 *
 * Counting is off unless _CMPLOG_COUNTS is set: memcmp is hot in most
 * targets and an unread counter is pure overhead. */
enum {
    __AFL_CMP_MEMCMP = 0,
    __AFL_CMP_STRCMP,
    __AFL_CMP_STRNCMP,
    __AFL_CMP_STRCASECMP,
    __AFL_CMP_STRNCASECMP,
    __AFL_CMP_BCMP,
    __AFL_CMP_MEMCHR,
    __AFL_CMP_MEMRCHR,
    __AFL_CMP_MEMMEM,
    __AFL_CMP_STRSTR,
    __AFL_CMP_STRCASESTR,
    __AFL_CMP_STRPBRK,
    __AFL_CMP_STRSPN,
    __AFL_CMP_STRCSPN,
    __AFL_CMP_WMEMCMP,
    __AFL_CMP_WCSNCMP,
    __AFL_CMP_WCSCMP,
    __AFL_CMP_WCSCASECMP,
    __AFL_CMP_TRACE_CMP1,
    __AFL_CMP_TRACE_CMP2,
    __AFL_CMP_TRACE_CMP4,
    __AFL_CMP_TRACE_CMP8,
    __AFL_CMP_TRACE_CONST_CMP1,
    __AFL_CMP_TRACE_CONST_CMP2,
    __AFL_CMP_TRACE_CONST_CMP4,
    __AFL_CMP_TRACE_CONST_CMP8,
    __AFL_CMP_TRACE_SWITCH,
    __AFL_CMP_SITES
};

/* Index-matched to the enum above. Longest is "trace_const_cmp1" (16). */
static const char *const __afl_cmp_names[__AFL_CMP_SITES] = {
    "memcmp",      "strcmp",      "strncmp",     "strcasecmp",
    "strncasecmp", "bcmp",        "memchr",      "memrchr",
    "memmem",      "strstr",      "strcasestr",  "strpbrk",
    "strspn",      "strcspn",     "wmemcmp",     "wcsncmp",
    "wcscmp",      "wcscasecmp",  "trace_cmp1",  "trace_cmp2",
    "trace_cmp4",  "trace_cmp8",  "trace_const_cmp1", "trace_const_cmp2",
    "trace_const_cmp4", "trace_const_cmp8", "trace_switch",
};

/* Process-private storage; repointed into $_CMPLOG_COUNTS_SHM when set
 * (see __afl_cmp_shm_attach). */
static uint64_t __afl_cmp_fired_own[__AFL_CMP_SITES];
static uint64_t __afl_cmp_hit_own[__AFL_CMP_SITES];
static uint64_t *__afl_cmp_fired = __afl_cmp_fired_own;
static uint64_t *__afl_cmp_hit = __afl_cmp_hit_own;
static int      __afl_cmp_counts_fd = -1;
static struct __afl_fd_id __afl_cmp_counts_fd_id;

/* ── Per-SITE comparison counters ($_CMPLOG_SITE_COUNTS) ──────────────
 *
 * The per-callback counters above answer "which family is the wall" and
 * can never answer "which comparison". Two memcmp call sites share one
 * bucket, so a target with one satisfied memcmp per execution and a
 * million unsatisfied ones reports a 10^-6 assert rate rather than the two
 * separate facts it actually is.
 *
 * Keying by program counter separates them. The call site comes from
 * __builtin_return_address(0) evaluated inside the interceptor, which is
 * the instruction after the call -- so the counting macro picks it up
 * without a single interceptor having to pass it, and layer 2 gets the
 * same site identity it already puts in its records.
 *
 * Absolute addresses rather than module offsets, matching the pc field
 * layer-2 records already carry. That is only sound because the fuzzer
 * disables ASLR for the target (personality(ADDR_NO_RANDOMIZE), set in
 * adapters/process.py and inherited across fork and exec); without it the
 * same site would occupy a fresh slot on every execution and the table
 * would fill with one-hit entries.
 *
 * Open addressing with linear probing and a hard probe bound. Never grows
 * and never evicts: a full table stops admitting new sites and counts the
 * refusals, which is the failure mode that can be reported rather than the
 * one that silently reallocates on the hot path. Entries are zeroed by a
 * dump but keep their keys, so a site pays its insertion cost once.
 *
 * On its own env var and its own fd, deliberately separate from
 * $_CMPLOG_COUNTS: this is a hash and a probe per comparison, against two
 * array increments for the per-callback counters, and memcmp is hot enough
 * in most targets that the difference is not something to opt everyone
 * into. */
#define __AFL_CMP_SITE_SLOTS 4096u   /* power of two: mask instead of modulo */
#define __AFL_CMP_SITE_PROBES 8      /* give up rather than walk the table */

struct __afl_cmp_site {
    uint64_t pc;        /* 0 = empty slot; a real return address is never 0 */
    uint64_t fired;
    uint64_t hit;
    uint32_t id;        /* which callback, index into __afl_cmp_names */
};

static struct __afl_cmp_site __afl_cmp_sites_own[__AFL_CMP_SITE_SLOTS];
static struct __afl_cmp_site *__afl_cmp_sites = __afl_cmp_sites_own;
static uint64_t __afl_cmp_site_dropped_own;   /* insertions the table refused */
static uint64_t *__afl_cmp_site_dropped = &__afl_cmp_site_dropped_own;
static int      __afl_cmp_sites_fd = -1;
static struct __afl_fd_id __afl_cmp_sites_fd_id;

/* ── Counters in SHM ($_CMPLOG_COUNTS_SHM) ────────────────────────────
 *
 * Both counter sets above, in a SysV segment the fuzzer created, instead of
 * text dumped per exec and parsed back (~1000 CNS lines per ffmpeg exec).
 * The fuzzer reads them through numpy views and zeroes what it read: the
 * same delta contract as the dumps, so the dumps become no-ops.
 *
 *     magic | site_dropped | fired[27] | hit[27] | sites[4096]
 *
 * Mirrors adapters/cmp_shm.py. The magic is written last at attach: a
 * fuzzer that never sees it (an older shim) keeps reading the sidecars.
 * Shared across fork, so a forked child's comparisons land here too, and
 * nothing may zero it on fork (see __afl_cmplog_atfork_child).
 * A separate segment, not part of the edge map: __AFL_SHM_LAYOUT is
 * unchanged. */
#define __AFL_CMP_SHM_MAGIC 0x31304d4853504d43ULL   /* "CMPSHM01" LE */

struct __afl_cmp_shm {
    uint64_t magic;
    uint64_t site_dropped;
    uint64_t fired[__AFL_CMP_SITES];
    uint64_t hit[__AFL_CMP_SITES];
    struct __afl_cmp_site sites[__AFL_CMP_SITE_SLOTS];
};
_Static_assert(sizeof(struct __afl_cmp_site) == 32, "cmp_shm.py _SITE layout");

static int __afl_cmp_shm_on = 0;      /* counters live in the segment */
static int __afl_cmp_shm_sites = 0;   /* ... and per-site counting is on */

/* Counting is on with a sidecar fd or the segment. */
#define __AFL_CMP_COUNTS_ON (__afl_cmp_counts_fd >= 0 || __afl_cmp_shm_on)
#define __AFL_CMP_SITES_ON  (__afl_cmp_sites_fd >= 0 || __afl_cmp_shm_sites)

/* Attach $_CMPLOG_COUNTS_SHM and repoint the counters into it.
 * 1 on success; 0 leaves the sidecar path in charge. */
__AFL_NO_COV static int __afl_cmp_shm_attach(int want_sites) {
    if (__afl_cmp_shm_on) return 1;
    const char *id = getenv("_CMPLOG_COUNTS_SHM");
    if (!id || !id[0]) return 0;

    /* Digits-only, as every other segment id: strtol's prefix semantics
     * let " 12" and "+12" attach a segment a malformed value must read
     * as unset for. Capped at INT_MAX so the cast to int cannot go
     * negative (a knob-range value above it would). */
    int shmid = (int)__afl_env_num_max(id, INT_MAX);
    if (shmid < 0) return 0;

    /* Refuse a segment too small for the layout rather than write past it. */
    struct shmid_ds ds;
    if (shmctl((int)shmid, IPC_STAT, &ds) < 0) return 0;
    if (ds.shm_segsz < sizeof(struct __afl_cmp_shm)) return 0;

    void *p = shmat((int)shmid, NULL, 0);
    if (p == (void *)-1) return 0;

    struct __afl_cmp_shm *seg = p;
    __afl_cmp_fired = seg->fired;
    __afl_cmp_hit = seg->hit;
    __afl_cmp_sites = seg->sites;
    __afl_cmp_site_dropped = &seg->site_dropped;
    __afl_cmp_shm_on = 1;
    __afl_cmp_shm_sites = want_sites;
    __atomic_store_n(&seg->magic, __AFL_CMP_SHM_MAGIC, __ATOMIC_RELEASE);
    return 1;
}

/* Any trace-cmp consumer live: counts, sites, COMPCOV, or records not
 * paused. Every trace-cmp callback returns on 0 before touching anything
 * else; with records paused (19 rounds in 20) they cost 33 Ir each for
 * nothing, 22% of ffmpeg_read's instructions. Consumers are configured at
 * init (env), so __afl_cmplog_init and __cmplog_pause are the only
 * writers. A closed or stolen fd leaves it on: slower, never a lost record. */
static int __afl_cmp_on = 0;
static int __afl_cmplog_cfg = 0;   /* records configured at init */

/* ── Record table ($_CMPLOG_RECORDS_SHM) ──────────────────────────────
 * CMP records as binary operands in a segment the fuzzer created, instead
 * of hex text on the FIFO: no formatting, no write(2), no parse, nothing
 * lost to a full pipe. DIV/GEP records stay on the text stream.
 *
 *   hdr | sites[S] | recs[R] | bytes[B]
 *
 * Trace-cmp records append to one shared array in write order, each
 * tagged with its site; the site table (keyed by (pc, width), sized per
 * target by the fuzzer) holds pc, width and a count capped at H per
 * generation. Memory is S + R entries, not S x H. Libc records (no pc) go
 * to a flat array. The fuzzer drains, zeroes the used counts and bumps
 * gen; a site with another stamp is free, so reset is O(1).
 * Mirrors adapters/cmplog_rec_shm.py. A separate segment, not part of the
 * edge map: __AFL_SHM_LAYOUT is unchanged (as for __afl_cmp_shm). */
#define __AFL_REC_MAGIC 0x3230434552504d43ULL   /* "CMPREC02" LE */
#define __AFL_REC_PROBES 8
#define __AFL_REC_OPERAND 64   /* == CMPLOG_MAX_OPERAND */

struct __afl_rec_hdr {
    uint64_t magic;
    uint32_t gen, int_sites, int_hits, byte_slots;
    uint32_t rec_slots, rec_used, byte_used, pad;
    uint64_t site_dropped, hit_dropped, rec_dropped, byte_dropped;
    uint64_t pad2;
};
struct __afl_rec_site { uint64_t pc; uint32_t gen, count; uint8_t width, pad[7]; };
struct __afl_rec_int { uint64_t a, b; uint32_t site, pad; };
struct __afl_rec_bytes {
    unsigned char a[__AFL_REC_OPERAND], b[__AFL_REC_OPERAND];
    uint32_t n;
    int32_t result;
    uint8_t k, pad[3];
};
_Static_assert(sizeof(struct __afl_rec_hdr) == 80, "cmplog_rec_shm.py _HEADER");
_Static_assert(sizeof(struct __afl_rec_site) == 24, "cmplog_rec_shm.py _SITE");
_Static_assert(sizeof(struct __afl_rec_int) == 24, "cmplog_rec_shm.py _REC");
_Static_assert(sizeof(struct __afl_rec_bytes) == 140, "cmplog_rec_shm.py _BYTES");

static struct __afl_rec_hdr *__afl_rec;   /* NULL: records go to text */
static struct __afl_rec_site *__afl_rec_sites;
static struct __afl_rec_int *__afl_rec_ints;
static struct __afl_rec_bytes *__afl_rec_bytes_tab;
/* Sizes copied at attach: the header is the fuzzer's to rewrite, so no
 * index is ever bounded by a value read back from it. */
static uint32_t __afl_rec_nsites, __afl_rec_nhits, __afl_rec_nrecs, __afl_rec_nbytes;

/* Any record sink live: the text stream (fd) or the records segment. The
 * libc recorders gate on this, not on the fd alone -- a run with only
 * $_CMPLOG_RECORDS_SHM attached (no _CMPLOG_OUT) otherwise dropped every
 * record the memcmp family did not write: memcmp/bcmp/strncmp reached
 * __afl_cmplog_bytes (which gates on both sinks) while strcmp, strcasecmp,
 * strstr and the wide-char and set-scan recorders returned early on the
 * fd. __afl_cmplog_bytes / __afl_cmplog_ints keep their own gate; this is
 * for the callers that skip work before reaching them. */
__AFL_NO_COV static inline int __afl_cmp_rec_on(void) {
    return __afl_cmplog_fd >= 0 || __afl_rec != NULL;
}

/* Value profile attached: callbacks stay live even while its `on` word is
 * 0 (--value-profile stall), since only init and pause re-gate them. */
__AFL_NO_COV static inline int __afl_vp_attached(void) {
#if __AFL_EDGE
    return __afl_vp_on != NULL;
#else
    return 0;
#endif
}

__AFL_NO_COV static void __afl_cmp_refresh(void) {
    __afl_cmp_on = __AFL_CMP_COUNTS_ON || __AFL_CMP_SITES_ON ||
                   __afl_compcov_level > 0 || __afl_vp_attached() ||
                   ((__afl_cmplog_cfg || __afl_rec) && !__afl_cmplog_paused);
}

/* splitmix64's finalizer. The low bits of a return address are nearly
 * constant across sites in one function, so the index has to come from
 * mixed bits or every site in a hot loop lands in the same probe run. */
__AFL_NO_COV static inline uint64_t __afl_cmp_site_hash(uint64_t pc, uint32_t id) {
    uint64_t x = pc ^ ((uint64_t)id << 56);
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/* Attach $_CMPLOG_RECORDS_SHM. 0 (records stay on text) unless the id,
 * the geometry and the segment size all check out. */
__AFL_NO_COV static int __afl_rec_attach(void) {
    const char *id = getenv("_CMPLOG_RECORDS_SHM");
    if (!id || !id[0]) return 0;

    /* Digits-only, as _CMPLOG_COUNTS_SHM above; INT_MAX keeps the cast
     * to int non-negative. */
    int shmid = (int)__afl_env_num_max(id, INT_MAX);
    if (shmid < 0) return 0;

    struct shmid_ds ds;
    if (shmctl((int)shmid, IPC_STAT, &ds) < 0) return 0;
    if (ds.shm_segsz < sizeof(struct __afl_rec_hdr)) return 0;

    void *p = shmat((int)shmid, NULL, 0);
    if (p == (void *)-1) return 0;

    struct __afl_rec_hdr *h = p;
    uint64_t ns = h->int_sites, nh = h->int_hits, nr = h->rec_slots, nb = h->byte_slots;
    uint64_t need = sizeof *h + ns * sizeof(struct __afl_rec_site)
                  + nr * sizeof(struct __afl_rec_int) + nb * sizeof(struct __afl_rec_bytes);
    if (ns < 2 || (ns & (ns - 1)) || nh == 0 || nr == 0 || nb == 0 || need > ds.shm_segsz) {
        shmdt(p);
        return 0;
    }

    char *base = p;
    __afl_rec_sites = (struct __afl_rec_site *)(base + sizeof *h);
    __afl_rec_ints = (struct __afl_rec_int *)(__afl_rec_sites + ns);
    __afl_rec_bytes_tab = (struct __afl_rec_bytes *)(__afl_rec_ints + nr);
    __afl_rec_nsites = (uint32_t)ns;
    __afl_rec_nhits = (uint32_t)nh;
    __afl_rec_nrecs = (uint32_t)nr;
    __afl_rec_nbytes = (uint32_t)nb;
    __afl_rec = h;
    __atomic_store_n(&h->magic, __AFL_REC_MAGIC, __ATOMIC_RELEASE);
    return 1;
}

/* Site slot of (pc, width) this generation, claimed when free; NULL when
 * the probe run is full. Caller holds the cmplog lock. */
__AFL_NO_COV static struct __afl_rec_site *__afl_rec_site(uint64_t pc, uint8_t width,
                                                          uint32_t *slot) {
    uint32_t gen = __afl_rec->gen, mask = __afl_rec_nsites - 1;
    uint64_t idx = __afl_cmp_site_hash(pc, width);
    for (int probe = 0; probe < __AFL_REC_PROBES; probe++) {
        uint32_t i = (uint32_t)(idx + (uint64_t)probe) & mask;
        struct __afl_rec_site *s = &__afl_rec_sites[i];
        if (s->gen == gen && s->pc == pc && s->width == width) {
            *slot = i;
            return s;
        }
        if (s->gen == gen) continue;

        /* Free this generation: claim it. */
        s->pc = pc;
        s->width = width;
        s->count = 0;
        s->gen = gen;
        *slot = i;
        return s;
    }
    return NULL;
}

/* One trace-cmp record; caller holds the lock. */
__AFL_NO_COV static void __afl_rec_put_int(uint64_t a, uint64_t b, size_t n, void *pc) {
    struct __afl_rec_hdr *h = __afl_rec;
    uint32_t slot = 0;
    struct __afl_rec_site *s = __afl_rec_site((uint64_t)(uintptr_t)pc, (uint8_t)n, &slot);
    if (!s) {
        h->site_dropped++;
        return;
    }
    if (s->count >= __afl_rec_nhits) {
        h->hit_dropped++;
        return;
    }
    uint32_t used = h->rec_used;
    if (used >= __afl_rec_nrecs) {
        h->rec_dropped++;
        return;
    }

    struct __afl_rec_int *e = &__afl_rec_ints[used];
    e->a = a;
    e->b = b;
    e->site = slot;
    h->rec_used = used + 1;
    s->count++;
}

/* One libc record, operands already clipped to k readable bytes. */
__AFL_NO_COV static void __afl_rec_put_bytes(const unsigned char *a, const unsigned char *b,
                                             size_t k, size_t n, int result) {
    struct __afl_rec_hdr *h = __afl_rec;
    uint32_t used = h->byte_used;
    if (used >= __afl_rec_nbytes) {
        h->byte_dropped++;
        return;
    }

    struct __afl_rec_bytes *e = &__afl_rec_bytes_tab[used];
    __builtin_memcpy(e->a, a, k);
    __builtin_memcpy(e->b, b, k);
    e->k = (uint8_t)k;
    e->n = n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
    e->result = result;
    h->byte_used = used + 1;
}

__AFL_NO_COV static void __afl_cmp_site_count(uint32_t id, int satisfied, void *pc_ptr) {
    uint64_t pc = (uint64_t)(uintptr_t)pc_ptr;
    if (pc == 0) return;   /* no caller frame: nothing to key on */
    uint64_t idx = __afl_cmp_site_hash(pc, id) & (__AFL_CMP_SITE_SLOTS - 1);
    for (int probe = 0; probe < __AFL_CMP_SITE_PROBES; probe++) {
        struct __afl_cmp_site *e = &__afl_cmp_sites[(idx + (uint64_t)probe)
                                                    & (__AFL_CMP_SITE_SLOTS - 1)];
        if (e->pc == 0) {
            e->pc = pc;
            e->id = id;
        } else if (e->pc != pc || e->id != id) {
            continue;
        }
        e->fired++;
        if (satisfied) e->hit++;
        return;
    }
    (*__afl_cmp_site_dropped)++;
}

/* The fd doubles as the enable flag: no output file, no counting. */
#define __AFL_CMP_COUNT(id, satisfied)                                   \
    /* Expanded inside the interceptor, so frame 0's return address is   \
     * the call site in the target. */                                   \
    __AFL_CMP_COUNT_AT((id), (satisfied), __builtin_return_address(0))

/* Same, with the call site given: the weak hooks get it from the runtime. */
#define __AFL_CMP_COUNT_AT(id, satisfied, pc)                            \
    do {                                                                 \
        /* Each argument is evaluated once: a caller may pass a call. */ \
        const unsigned __afl_cid = (unsigned)(id);                       \
        const int __afl_csat = (satisfied) ? 1 : 0;                      \
        void *const __afl_cpc = (void *)(pc);                            \
        if (__AFL_CMP_COUNTS_ON) {                                       \
            __afl_cmp_fired[__afl_cid]++;                                \
            if (__afl_csat) __afl_cmp_hit[__afl_cid]++;                  \
        }                                                                \
        if (__AFL_CMP_SITES_ON)                                          \
            __afl_cmp_site_count(__afl_cid, __afl_csat, __afl_cpc);      \
    } while (0)

__AFL_NO_COV static void __afl_cmplog_new_scope(void);

/* Length of the longest prefix of p[0..max) that ends a record. Records
 * are <= CMPLOG_MAX_RECORD < PIPE_BUF, so one always fits. */
__AFL_NO_COV static size_t __afl_rec_cut(const char *p, size_t max) {
    size_t n = max;
    while (n > 0 && p[n - 1] != '\n') n--;
    return n;
}

/* Records configured but no sink yet (a FIFO with no reader at init):
 * writers skip on fd < 0, so nothing is buffered and the flush below never
 * reaches its reopen. Retried here instead, per flush/reset/fork, never per
 * record: one failed open(2) (ENXIO) while the reader is missing. */
__AFL_NO_COV static void __afl_cmplog_retry(void) {
    if (__afl_cmplog_fd >= 0 || !__afl_cmplog_cfg) return;
    const char *path = getenv("_CMPLOG_OUT");
    if (path && path[0])
        __afl_cmplog_fd = __afl_log_open(path, O_NONBLOCK, &__afl_cmplog_fd_id);
}

/* Caller holds __afl_cmplog_lock. */
__AFL_NO_COV static void __afl_cmplog_flush_locked(void) {
    if (__afl_cmplog_pos == 0) {
        __afl_cmplog_retry();
        return;
    }
    /* Lazy reopen: if Python rotated the log and closed the fd, reopen
     * from the current _CMPLOG_OUT so the next write doesn't silently
     * drop cmplog records.
     *
     * O_NONBLOCK here is what makes _CMPLOG_OUT safe to point at a FIFO:
     * a blocking open(2) of a FIFO for write-only stalls until a reader
     * shows up, and this call can run from __afl_auto_init before the
     * forkserver hello handshake. With O_NONBLOCK, opening a FIFO with no
     * reader yet fails immediately (ENXIO) instead of hanging, and
     * __afl_cmplog_retry reopens on every later flush, reset and fork -- so
     * the reader (the Python-side FIFO drain thread) just needs to exist by
     * the time the *next* one fires, not before this one. No-op for a regular
     * file: O_NONBLOCK only changes open(2)/write(2) semantics for FIFOs
     * and some device nodes. */
    __afl_log_keep(&__afl_cmplog_fd, &__afl_cmplog_fd_id, "_CMPLOG_OUT", O_NONBLOCK);
    if (__afl_cmplog_fd < 0) {
        const char *path = getenv("_CMPLOG_OUT");
        if (path && path[0]) {
            __afl_cmplog_fd = __afl_log_open(path, O_NONBLOCK, &__afl_cmplog_fd_id);
        }
        if (__afl_cmplog_fd < 0) {
            /* pos > 0 here, so records were buffered while the fd was
             * valid and are lost now; count the batch. */
            __afl_health[__AFL_HEALTH_CMPLOG_DROPPED]++;
            __afl_health[__AFL_HEALTH_CMPLOG_NO_SINK]++;
            __afl_cmplog_pos = 0;
            __afl_cmplog_sent = 0;
            /* Dropped records are still marked seen: forget them. */
            __afl_cmplog_new_scope();
            return;
        }
    }
    /* A pipe write of <= PIPE_BUF bytes is all-or-EAGAIN. One big write
     * into a full pipe stored half a record, and the next flush glued its
     * first record onto that half. Chunk at record ends instead. */
    size_t max = __afl_cmplog_fd_id.fifo ? PIPE_BUF : __afl_cmplog_pos;
    /* Progress is published before each write: a signal whose handler
     * flushes (crash, guard) lands after the bytes are out but before this
     * loop sees the count, and a local offset made the nested flush write
     * them again. Short write: step back to what went out, unless a nested
     * flush already moved on. */
    while (__afl_cmplog_sent < __afl_cmplog_pos) {
        size_t off = __afl_cmplog_sent;
        size_t len = __afl_cmplog_pos - off;
        if (len > max) len = __afl_rec_cut(__afl_cmplog_buf + off, max);
        __afl_cmplog_sent = off + len;
        ssize_t w = write(__afl_cmplog_fd, __afl_cmplog_buf + off, len);
        /* w <= 0 covers EAGAIN (pipe full, nothing draining it right now)
         * the same way it already covered EINTR/ENOSPC: drop the rest of
         * this batch and move on, never block or spin. On a regular file
         * this is unreachable in practice; on a FIFO it is the expected
         * steady-state path whenever the collector falls behind. */
        if (w <= 0) {
            __afl_health[__AFL_HEALTH_CMPLOG_DROPPED]++;
            __afl_health[__AFL_HEALTH_CMPLOG_WRITE_FAILED]++;
            __afl_cmplog_new_scope();
            break;
        }
        if ((size_t)w < len && __afl_cmplog_sent == off + len) __afl_cmplog_sent = off + (size_t)w;
    }
    __afl_cmplog_pos = 0;
    __afl_cmplog_sent = 0;
}

/* Skipped, not waited for, while another thread owns the buffer. */
__AFL_NO_COV static void __afl_cmplog_flush(void) {
    if (__afl_cmplog_mine()) {   /* signal landed inside our own writer */
        __afl_cmplog_flush_locked();
        return;
    }
    if (!__afl_cmplog_acquire()) return;
    __afl_cmplog_flush_locked();
    __afl_cmplog_release();
}

/* ── Async-signal-safe integer formatting ─────────────────────────────
 * sprintf() was used for the result/width/pc fields. Hand-rolling them
 * keeps the whole record writer callable from __afl_crash_handler and
 * removes a printf parse from the hot path. */
__AFL_GCC_NO_COV static char *__afl_put_i64(char *p, int64_t v) {
    /* Magnitude in unsigned arithmetic: -v is undefined for INT64_MIN. */
    uint64_t u = (uint64_t)v;
    if (v < 0) { *p++ = '-'; u = 0 - u; }
    char tmp[20];
    int n = 0;
    do { tmp[n++] = (char)('0' + (u % 10)); u /= 10; } while (u);
    while (n) *p++ = tmp[--n];
    return p;
}

__AFL_GCC_NO_COV static char *__afl_put_hex64(char *p, uint64_t v) {
    static const char hex[] = "0123456789abcdef";
    *p++ = '0'; *p++ = 'x';
    char tmp[16];
    int n = 0;
    do { tmp[n++] = hex[v & 0xf]; v >>= 4; } while (v);
    while (n) *p++ = tmp[--n];
    return p;
}

__AFL_GCC_NO_COV static char *__afl_put_hexbytes(char *p, const unsigned char *b, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        *p++ = hex[b[i] >> 4];
        *p++ = hex[b[i] & 0xf];
    }
    return p;
}

/* ── Counter dump: "CNT <name> <fired> <asserted>" ────────────────────
 *
 * Writes the delta since the previous dump and zeroes as it goes, so
 * callers may dump as often as they like without double counting. Only
 * sites that fired are emitted, which keeps the common case (a target
 * touching three of the twenty-seven) to three short lines.
 *
 * write(2) and hand-rolled formatting only: this runs from the crash
 * handler, where stdio is not async-signal-safe. Worst-case line is
 * "CNT " + 16 name + 2 * 20 digits + 2 separators + newline = 63 bytes,
 * so the 64-byte headroom check below cannot under-reserve. */
__AFL_NO_COV static void __afl_cmp_dump_counts(void) {
    if (__afl_cmp_shm_on) return;   /* the fuzzer reads the segment */
    __afl_log_keep(&__afl_cmp_counts_fd, &__afl_cmp_counts_fd_id, "_CMPLOG_COUNTS", 0);
    if (__afl_cmp_counts_fd < 0) return;
    char buf[2048];
    char *p = buf;
    for (int i = 0; i < __AFL_CMP_SITES; i++) {
        if (__afl_cmp_fired[i] == 0) continue;
        if ((size_t)(p - buf) + 64 > sizeof(buf)) break;  /* next dump gets the rest */
        const char *nm = __afl_cmp_names[i];
        *p++ = 'C'; *p++ = 'N'; *p++ = 'T'; *p++ = ' ';
        while (*nm) *p++ = *nm++;
        *p++ = ' ';
        p = __afl_put_i64(p, (int64_t)__afl_cmp_fired[i]);
        *p++ = ' ';
        p = __afl_put_i64(p, (int64_t)__afl_cmp_hit[i]);
        *p++ = '\n';
        __afl_cmp_fired[i] = 0;
        __afl_cmp_hit[i]   = 0;
    }
    size_t len = (size_t)(p - buf), off = 0;
    while (off < len) {
        ssize_t w = write(__afl_cmp_counts_fd, buf + off, len - off);
        if (w <= 0) break;   /* EINTR/ENOSPC: drop the rest, never spin */
        off += (size_t)w;
    }
}

__AFL_NO_COV static void __afl_cmp_write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w <= 0) return;   /* EINTR/ENOSPC: drop the rest, never spin */
        off += (size_t)w;
    }
}

/* CNS <callback> <pc-hex> <fired> <asserted>, deltas, same contract as CNT.
 * Keys survive the dump -- only the counters are zeroed -- so a site pays
 * its insertion probe once for the life of the process rather than once
 * per sync point. */
__AFL_NO_COV static void __afl_cmp_dump_sites(void) {
    if (__afl_cmp_shm_on) return;   /* the fuzzer reads the segment */
    __afl_log_keep(&__afl_cmp_sites_fd, &__afl_cmp_sites_fd_id, "_CMPLOG_SITE_COUNTS", 0);
    if (__afl_cmp_sites_fd < 0) return;
    char buf[4096];
    char *p = buf;
    for (unsigned i = 0; i < __AFL_CMP_SITE_SLOTS; i++) {
        struct __afl_cmp_site *e = &__afl_cmp_sites[i];
        if (e->pc == 0 || e->fired == 0) continue;
        if ((size_t)(p - buf) + 96 > sizeof(buf)) {
            /* Flush and keep going: the table is orders of magnitude
             * larger than any sane stack buffer, and dropping the tail
             * would systematically lose whichever sites hash high. */
            __afl_cmp_write_all(__afl_cmp_sites_fd, buf, (size_t)(p - buf));
            p = buf;
        }
        const char *nm = e->id < __AFL_CMP_SITES ? __afl_cmp_names[e->id] : "?";
        *p++ = 'C'; *p++ = 'N'; *p++ = 'S'; *p++ = ' ';
        while (*nm) *p++ = *nm++;
        *p++ = ' ';
        p = __afl_put_hex64(p, e->pc);
        *p++ = ' ';
        p = __afl_put_i64(p, (int64_t)e->fired);
        *p++ = ' ';
        p = __afl_put_i64(p, (int64_t)e->hit);
        *p++ = '\n';
        e->fired = 0;
        e->hit   = 0;
    }
    if (*__afl_cmp_site_dropped) {
        if ((size_t)(p - buf) + 64 > sizeof(buf)) {
            __afl_cmp_write_all(__afl_cmp_sites_fd, buf, (size_t)(p - buf));
            p = buf;
        }
        *p++ = 'C'; *p++ = 'N'; *p++ = 'D'; *p++ = ' ';
        p = __afl_put_i64(p, (int64_t)*__afl_cmp_site_dropped);
        *p++ = '\n';
        *__afl_cmp_site_dropped = 0;
    }
    if (p != buf) __afl_cmp_write_all(__afl_cmp_sites_fd, buf, (size_t)(p - buf));
}

/* ── Operand readability ──────────────────────────────────────────────
 * The length an interceptor hands us is a semantic bound -- how many bytes
 * the real call was allowed to look at -- not a readable one. strncmp stops
 * at the first NUL or mismatch, so strncmp(p, "http:", 5) on a 2-byte p that
 * differs at byte 1 is legal C, and logging 5 bytes of p reads 3 past the
 * end. FFmpeg's url_find_protocol does exactly that against the protocol
 * table; a campaign against ffmpeg_read surfaced it as an ASAN
 * heap-buffer-overflow whose top frames were __afl_put_hexbytes and
 * __afl_cmplog_bytes -- our own instrumentation crashing, reported as a
 * crash in the target.
 *
 * Bounding it inside each interceptor is what the file has been doing
 * (strcmp measures with __afl_fb_len; the memmem site carries a comment
 * about the same class of read), and strncmp and strncasecmp are the two
 * that were missed out of 18 call sites. So the bound belongs here, at the
 * one place that dereferences the operands, where a new interceptor cannot
 * forget it.
 *
 * Two layers, because they cover different builds:
 *   - Page clamp, always. A read that stays inside the page holding p cannot
 *     fault: the caller just read from that page. This is the only guard a
 *     non-ASAN target gets, and it is the one that matters there -- a fault
 *     in the nosan .so is an in-process SIGSEGV with our frame on top and no
 *     redzone diagnostic to say whose fault it was.
 *   - __asan_region_is_poisoned when it resolves. Weak symbol: present in an
 *     ASAN build, NULL otherwise. Gives the exact object bound, not the page
 *     bound.
 *
 * Deliberately not a truncation to the first mismatch. That is provably safe
 * and destroys the point of the record: with buf all 'A',
 * strncmp(buf, "PREFIX_", 7) mismatches at byte 0, so the semantic bound is
 * one byte and the literal never reaches the pool -- the token redqueen
 * exists to inject. Clamping by readability keeps the whole operand whenever
 * it is legal to read, and shortens only when it is not.
 *
 * Prototype must match <sanitizer/asan_interface.h> exactly (non-const):
 * library sources compiled with -include this shim may include it. */
extern void *__asan_region_is_poisoned(void *p, size_t n)
    __attribute__((weak));

/* Prefix of [p, p+want) ASAN has not poisoned; all of it without ASAN. */
__AFL_NO_COV static size_t __afl_unpoisoned_len(const void *p, size_t want) {
    if (__asan_region_is_poisoned) {
        const void *bad = __asan_region_is_poisoned((void *)p, want);
        if (bad) want = (size_t)((const char *)bad - (const char *)p);
    }
    return want;
}

__AFL_NO_COV static size_t __afl_readable_len(const void *p, size_t want) {
    static size_t page_size = 0;
    if (!p || want == 0) return 0;
    if (page_size == 0) {
        long ps = sysconf(_SC_PAGESIZE);
        page_size = ps > 0 ? (size_t)ps : 4096;
    }
    uintptr_t addr = (uintptr_t)p;
    size_t to_page_end = page_size - (size_t)(addr & (uintptr_t)(page_size - 1));
    if (want > to_page_end) want = to_page_end;
    return __afl_unpoisoned_len(p, want);
}

/* ── Per-drain record dedup ───────────────────────────────────────────
 * 79% of ffmpeg's records repeat one already written since the last drain
 * (format probes and av_opt_set_defaults2 in loops); the collector dedups
 * each drain anyway, so a repeat only costs formatting, write(2) and room
 * under the 10k-line read cap. Each record's fingerprint goes into an
 * open-addressed table and a hit is dropped before formatting. The
 * generation stamp clears the table in O(1) at __cmplog_reset (the drain
 * boundary) and in a fork child. A full probe run fails open: a repeat
 * costs bytes, a false drop would cost a record. Caller holds the lock.
 *
 * A slot is one word: fingerprint high 48 bits | 16-bit generation (0 =
 * never written). 2^18 slots keep ffmpeg's ~85k distinct records per drain
 * near 30% load; 2^17 x 16 B slots (same 2 MB) overflowed the probe window
 * and re-emitted ~2% of repeats, and ran slower (synthetic: 13.7 vs 8.6
 * ns/record, PR #101). */
#define CMPLOG_DEDUP_SLOTS  (1u << 18)
#define CMPLOG_DEDUP_PROBES 8
#define CMPLOG_DEDUP_GEN_MASK 0xffffULL
#define CMPLOG_FNV_OFFSET   0xcbf29ce484222325ULL
#define CMPLOG_FNV_PRIME    0x100000001b3ULL

static uint64_t __afl_cmplog_seen_tab[CMPLOG_DEDUP_SLOTS];
static uint64_t __afl_cmplog_gen = 1;

/* splitmix64 finalizer. */
__AFL_NO_COV static inline uint64_t __afl_rec_mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__AFL_NO_COV static void __afl_cmplog_new_scope(void) {
    if (++__afl_cmplog_gen <= CMPLOG_DEDUP_GEN_MASK) return;
    /* Every 65535 drains: wrapped stamps would read as live, so wipe. */
    memset(__afl_cmplog_seen_tab, 0, sizeof __afl_cmplog_seen_tab);
    __afl_cmplog_gen = 1;
}

/* 1 when *fp* was already written in this scope; records it otherwise. */
__AFL_NO_COV static int __afl_cmplog_seen(uint64_t fp) {
    uint32_t idx = (uint32_t)fp & (CMPLOG_DEDUP_SLOTS - 1);
    uint64_t key = (fp & ~CMPLOG_DEDUP_GEN_MASK) | __afl_cmplog_gen;
    for (int probe = 0; probe < CMPLOG_DEDUP_PROBES; probe++) {
        uint64_t *e = &__afl_cmplog_seen_tab[(idx + (uint32_t)probe) & (CMPLOG_DEDUP_SLOTS - 1)];
        if ((*e & CMPLOG_DEDUP_GEN_MASK) != __afl_cmplog_gen) {
            *e = key;
            return 0;
        }
        if (*e == key) return 1;
    }
    return 0;
}

/* Dedup scope ($__AFL_CMPLOG_DEDUP_SCOPE). "drain" (default): the table
 * clears at every __cmplog_reset, so each drain holds one exec's full set.
 * "campaign": it survives drains, so input-invariant records (init code,
 * format probes) are written once per campaign and the 10k-line read
 * window fills with new ones. __cmplog_rescope() clears it on demand for
 * consumers that need one exec's full set (the I2S probe). Fork children
 * start a fresh scope either way. A saturated table fails open. */
static int __afl_cmplog_scope_campaign;

/* ── Per-site record cap ($__AFL_CMPLOG_SITE_CAP) ─────────────────────
 * A loop compare (i < n, buf[i] == c) writes one distinct record per
 * iteration, which dedup cannot catch. With a cap N, a trace-cmp site
 * writes at most N records per drain (AFL++ keeps 32 hits per site).
 * Repeats dropped by dedup do not use the cap, so under campaign scope
 * the window advances: drain 1 logs i = 0..N-1, drain 2 logs N..2N-1.
 *
 * A slot is one word: pc hash high 32 bits | 16-bit generation | 16-bit
 * count. Generation as in the dedup table; a full probe run fails open. */
#define CMPLOG_SITE_SLOTS   (1u << 16)
#define CMPLOG_SITE_PROBES  4
#define CMPLOG_SITE_KEY_MASK 0xffffffff00000000ULL
#define CMPLOG_SITE_GEN_SHIFT 16
#define CMPLOG_SITE_COUNT_MASK 0xffffULL
#define CMPLOG_SITE_CAP_MAX 0xffff

static uint64_t __afl_cmplog_site_tab[CMPLOG_SITE_SLOTS];
static uint64_t __afl_cmplog_site_gen = 1;
static uint32_t __afl_cmplog_site_cap;   /* 0 = off */

/* New drain for the site counters: O(1), wipe on wrap. */
__AFL_NO_COV static void __afl_cmplog_site_epoch(void) {
    if (++__afl_cmplog_site_gen <= CMPLOG_SITE_COUNT_MASK) return;
    memset(__afl_cmplog_site_tab, 0, sizeof __afl_cmplog_site_tab);
    __afl_cmplog_site_gen = 1;
}

/* Counter slot of *pc* this drain, claimed at count 0 when new; NULL when
 * the cap is off or the probe run is full. Caller holds the lock. */
__AFL_NO_COV static uint64_t *__afl_cmplog_site_slot(void *pc) {
    if (!__afl_cmplog_site_cap) return NULL;

    uint64_t h = __afl_rec_mix((uint64_t)(uintptr_t)pc);
    uint64_t key = h & CMPLOG_SITE_KEY_MASK;
    uint64_t gen = __afl_cmplog_site_gen << CMPLOG_SITE_GEN_SHIFT;
    for (int probe = 0; probe < CMPLOG_SITE_PROBES; probe++) {
        uint64_t *e = &__afl_cmplog_site_tab[((uint32_t)h + (uint32_t)probe) & (CMPLOG_SITE_SLOTS - 1)];
        if ((*e & ~CMPLOG_SITE_KEY_MASK & ~CMPLOG_SITE_COUNT_MASK) != gen) {
            *e = key | gen;
            return e;
        }
        if ((*e & CMPLOG_SITE_KEY_MASK) == key) return e;
    }
    return NULL;
}

/* Drain boundary (__cmplog_reset, persistent iteration). */
__AFL_NO_COV static void __afl_cmplog_drain_scope(void) {
    __afl_cmplog_site_epoch();
    if (!__afl_cmplog_scope_campaign) __afl_cmplog_new_scope();
}

/* Fingerprint of a layer-1 record: every field its line prints. */
__AFL_NO_COV static uint64_t __afl_bytes_fp(const unsigned char *a, const unsigned char *b,
                                            size_t k, size_t n, int result) {
    uint64_t h = CMPLOG_FNV_OFFSET;
    for (size_t i = 0; i < k; i++) h = (h ^ a[i]) * CMPLOG_FNV_PRIME;
    for (size_t i = 0; i < k; i++) h = (h ^ b[i]) * CMPLOG_FNV_PRIME;
    h = __afl_rec_mix(h ^ (uint64_t)n);
    return __afl_rec_mix(h ^ (uint64_t)(int64_t)result ^ ((uint64_t)k << 56));
}

/* ── Layer 1 record: two byte buffers ─────────────────────────────────
 * result == 0 is dropped: an already-satisfied comparison is exactly the
 * "looks unsolved but is solved" pollution the pair pool must not carry. */
__AFL_NO_COV static void __afl_cmplog_emit(const void *a, const void *b, size_t k, size_t n,
                                           int result);

/* Nothing to record: no sink, paused, empty, or already satisfied. */
__AFL_NO_COV static inline int __afl_cmplog_skip(const void *a, const void *b, size_t n,
                                                 int result) {
    return (__afl_cmplog_fd < 0 && !__afl_rec) || __afl_cmplog_paused || !a || !b || n == 0 ||
           result == 0;
}

/* Operands of unknown extent: clamp each at its page end, since the next
 * page may be unmapped. Both are hexdumped at the same width, so the record
 * is as wide as the shorter readable side. */
__AFL_NO_COV static void __afl_cmplog_bytes(const void *a, const void *b, size_t n, int result) {
    if (__afl_cmplog_skip(a, b, n, result)) return;
    size_t k = n > CMPLOG_MAX_OPERAND ? CMPLOG_MAX_OPERAND : n;
    size_t ka = __afl_readable_len(a, k), kb = __afl_readable_len(b, k);
    __afl_cmplog_emit(a, b, ka < kb ? ka : kb, n, result);
}

/* Operands the caller has just read in full (a failed memchr/memrchr scan,
 * its own needle buffer): no page clamp. The clamp cut a window crossing a
 * page to its front, so memrchr's tail window became the head again:
 *   window buf+36..buf+99, page ends at +68 -> record buf+36..buf+67 */
__AFL_NO_COV static void __afl_cmplog_bytes_read(const void *a, const void *b, size_t n,
                                                 int result) {
    if (__afl_cmplog_skip(a, b, n, result)) return;
    size_t k = n > CMPLOG_MAX_OPERAND ? CMPLOG_MAX_OPERAND : n;
    size_t ka = __afl_unpoisoned_len(a, k), kb = __afl_unpoisoned_len(b, k);
    __afl_cmplog_emit(a, b, ka < kb ? ka : kb, n, result);
}

/* Dedup, then write one record of width k (k <= CMPLOG_MAX_OPERAND). */
__AFL_NO_COV static void __afl_cmplog_emit(const void *a, const void *b, size_t k, size_t n,
                                           int result) {
    if (k == 0) return;
    uint64_t fp = __afl_bytes_fp((const unsigned char *)a, (const unsigned char *)b, k, n, result);
    if (!__afl_cmplog_acquire()) return;
    if (__afl_cmplog_seen(fp)) {
        __afl_cmplog_release();
        return;
    }
    if (__afl_rec) {
        __afl_rec_put_bytes((const unsigned char *)a, (const unsigned char *)b, k, n, result);
        __afl_cmplog_release();
        return;
    }
    if (__afl_cmplog_pos + CMPLOG_MAX_RECORD > CMPLOG_BUFFER_SIZE)
        __afl_cmplog_flush_locked();
    char *p = __afl_cmplog_buf + __afl_cmplog_pos;
    *p++ = 'C'; *p++ = 'M'; *p++ = 'P'; *p++ = ' ';
    p = __afl_put_hexbytes(p, (const unsigned char *)a, k);
    *p++ = ' ';
    p = __afl_put_hexbytes(p, (const unsigned char *)b, k);
    *p++ = ' ';
    p = __afl_put_i64(p, result);
    *p++ = ' ';
    p = __afl_put_i64(p, (int64_t)n);
    *p++ = '\n';
    __afl_cmplog_pos = (size_t)(p - __afl_cmplog_buf);
    __afl_cmplog_release();
}

/* ── Layer 2 record: two integers plus the comparison site ────────────
 * pc is __builtin_return_address(0) from the callback: the instruction
 * after the call, i.e. the comparison site itself once inlined. */

__AFL_NO_COV static inline void __afl_cmplog_ints(uint64_t a, uint64_t b, size_t n, void *pc) {
    if ((__afl_cmplog_fd < 0 && !__afl_rec) || __afl_cmplog_paused) return;
    /* The lock is also the backstop for toolchains where __AFL_NO_COV
     * expands to nothing: an instrumented record writer re-enters through
     * its own trace-cmp callbacks, finds the lock held, and returns
     * instead of recursing until the stack is gone. */
    if (!__afl_cmplog_acquire()) return;
    /* Cap before dedup: a capped record must stay unseen, or campaign
     * scope would never write it. */
    uint64_t *site = __afl_cmplog_site_slot(pc);
    if (site && (*site & CMPLOG_SITE_COUNT_MASK) >= __afl_cmplog_site_cap) {
        __afl_cmplog_release();
        return;
    }
    /* a and b fix the printed sign field; 'I' keeps it apart from operands. */
    uint64_t fp = __afl_rec_mix(__afl_rec_mix(a ^ 'I') ^ b);
    if (__afl_cmplog_seen(__afl_rec_mix(fp ^ ((uint64_t)n << 56) ^ (uint64_t)(uintptr_t)pc))) {
        __afl_cmplog_release();
        return;
    }
    if (site) (*site)++;
    if (__afl_rec) {
        __afl_rec_put_int(a, b, n, pc);
        __afl_cmplog_release();
        return;
    }
    if (__afl_cmplog_pos + CMPLOG_MAX_RECORD > CMPLOG_BUFFER_SIZE)
        __afl_cmplog_flush_locked();
    unsigned char ab[8], bb[8];
    for (size_t i = 0; i < n; i++) {
        ab[i] = (unsigned char)(a >> (i * 8));
        bb[i] = (unsigned char)(b >> (i * 8));
    }
    char *p = __afl_cmplog_buf + __afl_cmplog_pos;
    *p++ = 'C'; *p++ = 'M'; *p++ = 'P'; *p++ = ' ';
    p = __afl_put_hexbytes(p, ab, n);
    *p++ = ' ';
    p = __afl_put_hexbytes(p, bb, n);
    *p++ = ' ';
    p = __afl_put_i64(p, (a < b) ? -1 : (a > b) ? 1 : 0);
    *p++ = ' ';
    p = __afl_put_i64(p, (int64_t)n);
    *p++ = ' ';
    p = __afl_put_hex64(p, (uint64_t)(uintptr_t)pc);
    *p++ = '\n';
    __afl_cmplog_pos = (size_t)(p - __afl_cmplog_buf);
    __afl_cmplog_release();
}

/* ── Layer 1: libc interposition ──────────────────────────────────────
 *
 * dlsym(RTLD_NEXT) resolution is lazy rather than constructor-only.
 * cmplog_shim.c resolved everything in its constructor and dereferenced
 * the pointers unconditionally, which is a NULL call for any comparison
 * that happens before the constructor runs. As an LD_PRELOAD object it
 * got to run early enough to mostly get away with it; compiled into the
 * target it is one constructor among many and the ordering is not ours to
 * choose. Each interceptor now resolves on first use, and falls back to a
 * naive implementation if resolution fails or would recurse (dlsym itself
 * calls into the str/mem functions we are interposing -- without the guard
 * the first memcmp would re-enter through dlsym forever). */

static __thread int __afl_in_dlsym = 0;

/* ── Sanitizer interceptors first ─────────────────────────────────────
 * Our strong memcmp outranks ASAN's weak one, and RTLD_NEXT from an
 * object holding the runtime (clang's static default) skips it: memcmp
 * went straight to libc and ASAN never checked an over-long read.
 * Forward to __interceptor_<name> (ASAN/MSAN/TSAN) when one resolves, so
 * the sanitizer still sees the call; RTLD_NEXT otherwise.
 *
 *   target -> our memcmp -> __interceptor_memcmp -> REAL(memcmp) (libc)
 *
 * REAL() is the runtime's own RTLD_NEXT lookup. Loaded ahead of us in the
 * global scope (LD_PRELOAD=libasan.so:shim.so), REAL is us and the chain
 * loops; that layout keeps RTLD_NEXT, which lands on the runtime anyway. */
#include <link.h>

#define AFL_SYM_NAME_MAX 64

static const char *const __afl_icpt_prefix[] = {
    "__interceptor_", "__interceptor_trampoline_",   /* compiler-rt >= 17 */
};

__AFL_NO_COV static struct link_map *__afl_obj_of(const void *p) {
    Dl_info info;
    struct link_map *lm = NULL;
    if (!dladdr1(p, &info, (void **)&lm, RTLD_DL_LINKMAP)) return NULL;
    return lm;
}

/* 1 when the runtime holding *icpt* could have bound REAL() to us. */
__AFL_NO_COV static int __afl_icpt_loops(const void *icpt) {
    struct link_map *rt = __afl_obj_of(icpt), *us = __afl_obj_of((const void *)__afl_obj_of);
    if (!rt || !us) return 1;
    if (rt == us) return 0;   /* static runtime: its RTLD_NEXT skips us */
    struct link_map *l = rt->l_next;
    while (l && l != us) l = l->l_next;
    if (!l) return 0;         /* we precede the runtime */
    /* We follow it. Only a global-scope copy of us was visible to REAL()
     * (a dlopen RTLD_LOCAL target, the direct_lite shape, never is). */
    void *g = dlsym(RTLD_DEFAULT, "__cmplog_reset");
    return g && __afl_obj_of(g) == us;
}

__AFL_NO_COV static void *__afl_icpt_sym(const char *name) {
    char buf[AFL_SYM_NAME_MAX];
    for (size_t i = 0; i < sizeof __afl_icpt_prefix / sizeof __afl_icpt_prefix[0]; i++) {
        const char *pre = __afl_icpt_prefix[i];
        size_t n = 0;
        while (*pre && n < sizeof buf - 1) buf[n++] = *pre++;
        for (const char *s = name; *s && n < sizeof buf - 1; s++) buf[n++] = *s;
        buf[n] = 0;
        void *p = dlsym(RTLD_DEFAULT, buf);
        if (!p) continue;
        return __afl_icpt_loops(p) ? NULL : p;
    }
    return NULL;
}

/* One lookup under the recursion guard. */
__AFL_GCC_NO_COV static void *__afl_sym_lookup(const char *name) {
    __afl_in_dlsym = 1;
    void *p = __afl_icpt_sym(name);
    if (!p) p = dlsym(RTLD_NEXT, name);
    __afl_in_dlsym = 0;
    return p;
}

/* Slots given their fallback because the lookup ran inside dlsym (guard
 * up), not because the symbol is missing. Caching that fallback pinned the
 * naive version, past the sanitizer interceptor, for the process. Each slot
 * leaves NULL once, so the list never holds more than the slot count. */
#define AFL_RESOLVE_PENDING_MAX 32
static __thread struct { void **slot; const char *name; }
    __afl_pending[AFL_RESOLVE_PENDING_MAX];
static __thread int __afl_pending_n;

/* Lookup came back empty: use the fallback. Out of line and cold, so the
 * interceptors' resolved path keeps its old code. */
__attribute__((noinline, cold))
__AFL_GCC_NO_COV static void __afl_resolve_miss(void **slot, const char *name, void *fallback) {
    *slot = fallback;
    if (!__afl_in_dlsym || __afl_pending_n >= AFL_RESOLVE_PENDING_MAX) return;
    __afl_pending[__afl_pending_n].slot = slot;
    __afl_pending[__afl_pending_n].name = name;
    __afl_pending_n++;
}

/* Re-resolve the pending slots once the outermost lookup returned. Swaps
 * fallback for real, never through NULL: another thread may be calling it. */
__AFL_GCC_NO_COV static void __afl_resolve_pending(void) {
    while (__afl_pending_n > 0) {
        int i = --__afl_pending_n;
        /* Copied out: a miss nested in the lookup reuses entry i. */
        void **slot = __afl_pending[i].slot;
        void *p = __afl_sym_lookup(__afl_pending[i].name);
        if (p) __atomic_store_n(slot, p, __ATOMIC_RELEASE);
    }
}

__attribute__((noinline, cold))
__AFL_GCC_NO_COV static void *__afl_next_sym(const char *name) {
    if (__afl_in_dlsym) return NULL;
    void *p = __afl_sym_lookup(name);
    __afl_resolve_pending();
    return p;
}

typedef int   (*afl_cmp_fn)(const void *, const void *, size_t);
typedef int   (*afl_str_cmp_fn)(const char *, const char *);
typedef int   (*afl_strn_cmp_fn)(const char *, const char *, size_t);
typedef void *(*afl_chr_fn)(const void *, int, size_t);
typedef void *(*afl_memmem_fn)(const void *, size_t, const void *, size_t);
typedef char *(*afl_str_str_fn)(const char *, const char *);
typedef int   (*afl_wchar_cmp_fn)(const wchar_t *, const wchar_t *, size_t);
typedef int   (*afl_wchar_cmp_2arg_fn)(const wchar_t *, const wchar_t *);
typedef void *(*afl_memrchr_fn)(const void *, int, size_t);
typedef char *(*afl_strpbrk_fn)(const char *, const char *);
typedef size_t(*afl_strspn_fn)(const char *, const char *);
typedef size_t(*afl_strcspn_fn)(const char *, const char *);
typedef int   (*afl_bcmp_fn)(const void *, const void *, size_t);

static afl_cmp_fn      real_memcmp      = NULL;
static afl_str_cmp_fn  real_strcmp      = NULL;
static afl_strn_cmp_fn real_strncmp     = NULL;
static afl_chr_fn      real_memchr      = NULL;
static afl_str_cmp_fn  real_strcasecmp  = NULL;
static afl_strn_cmp_fn real_strncasecmp = NULL;
static afl_memmem_fn   real_memmem      = NULL;
static afl_str_str_fn  real_strstr      = NULL;
static afl_str_str_fn  real_strcasestr  = NULL;
static afl_wchar_cmp_fn      real_wmemcmp     = NULL;
static afl_wchar_cmp_fn      real_wcsncmp     = NULL;
static afl_wchar_cmp_2arg_fn real_wcscmp      = NULL;
static afl_wchar_cmp_2arg_fn real_wcscasecmp  = NULL;
static afl_memrchr_fn  real_memrchr     = NULL;
static afl_strpbrk_fn real_strpbrk      = NULL;
static afl_strspn_fn  real_strspn       = NULL;
static afl_strcspn_fn real_strcspn      = NULL;
static afl_bcmp_fn    real_bcmp        = NULL;

/* Fallbacks. Only reached before the loader can satisfy dlsym, or if the
 * symbol genuinely is not there. Correctness first, speed irrelevant. */
__AFL_NO_COV static int   __afl_fb_lower(int c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }
__AFL_NO_COV static size_t __afl_fb_len(const char *s) { const char *p = s; while (*p) p++; return (size_t)(p - s); }

__AFL_NO_COV static int __afl_fb_memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *x = a, *y = b;
    for (size_t i = 0; i < n; i++) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}
__AFL_NO_COV static int __afl_fb_strncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char x = (unsigned char)a[i], y = (unsigned char)b[i];
        if (x != y) return x < y ? -1 : 1;
        if (!x) return 0;
    }
    return 0;
}
__AFL_NO_COV static int __afl_fb_strcmp(const char *a, const char *b) {
    return __afl_fb_strncmp(a, b, (size_t)-1);
}
__AFL_NO_COV static int __afl_fb_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int x = __afl_fb_lower((unsigned char)a[i]), y = __afl_fb_lower((unsigned char)b[i]);
        if (x != y) return x < y ? -1 : 1;
        if (!x) return 0;
    }
    return 0;
}
__AFL_NO_COV static int __afl_fb_strcasecmp(const char *a, const char *b) {
    return __afl_fb_strncasecmp(a, b, (size_t)-1);
}
__AFL_GCC_NO_COV static void *__afl_fb_memchr(const void *s, int c, size_t n) {
    const unsigned char *p = s;
    for (size_t i = 0; i < n; i++) if (p[i] == (unsigned char)c) return (void *)(p + i);
    return NULL;
}
__AFL_GCC_NO_COV static void *__afl_fb_memmem(const void *h, size_t hl, const void *n, size_t nl) {
    if (nl == 0) return (void *)h;
    if (hl < nl) return NULL;
    const unsigned char *p = h;
    for (size_t i = 0; i + nl <= hl; i++)
        if (__afl_fb_memcmp(p + i, n, nl) == 0) return (void *)(p + i);
    return NULL;
}
__AFL_GCC_NO_COV static char *__afl_fb_strstr(const char *h, const char *n) {
    return (char *)__afl_fb_memmem(h, __afl_fb_len(h), n, __afl_fb_len(n));
}
__AFL_GCC_NO_COV static char *__afl_fb_strcasestr(const char *h, const char *n) {
    size_t nl = __afl_fb_len(n), hl = __afl_fb_len(h);
    if (nl == 0) return (char *)h;
    if (hl < nl) return NULL;
    for (size_t i = 0; i + nl <= hl; i++)
        if (__afl_fb_strncasecmp(h + i, n, nl) == 0) return (char *)(h + i);
    return NULL;
}

/* ── Fallbacks: wide-char, set-scan, memrchr, bcmp ───────────────────
 * Same contract as the existing fallbacks: correct first, speed
 * irrelevant. Only reached before the loader can satisfy dlsym, or if
 * the symbol genuinely is not present in the target's libc. */

__AFL_NO_COV static int __afl_fb_bcmp(const void *a, const void *b, size_t n) {
    const unsigned char *x = a, *y = b;
    for (size_t i = 0; i < n; i++) if (x[i] != y[i]) return 1;
    return 0;
}

__AFL_NO_COV static int __afl_fb_wmemcmp(const wchar_t *a, const wchar_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

/* strlen / wcslen for an operand the REAL call has only proven readable up to
 * its first mismatch (or first match, for the set scans), never to its NUL.
 * strcmp("AAAA", "Z") returns at byte 0, so an unterminated buffer ending at a
 * page boundary is fine for libc -- glibc's strcmp never crosses a page it does
 * not need -- but an unbounded __afl_fb_len() afterwards runs off the mapping
 * and the shim itself faults (a SIGSEGV with our frame on top, reported as a
 * target crash). Stop at the end of the page holding s[0] (and at the first
 * ASAN-poisoned byte, via __afl_readable_len): the caller read s[0], so that
 * much is safe. A terminated string is measured exactly; one that spans pages
 * is reported as its first-page prefix, which cmplog/compcov (<= 64 bytes) never
 * look past. */
__AFL_NO_COV static size_t __afl_safe_len(const char *s) {
    size_t cap = __afl_readable_len(s, (size_t)-1);
    size_t i = 0;
    while (i < cap && s[i]) i++;
    return i;
}

__AFL_NO_COV static size_t __afl_safe_wcslen(const wchar_t *s) {
    size_t cap = __afl_readable_len(s, (size_t)-1) / sizeof(wchar_t);
    size_t i = 0;
    while (i < cap && s[i]) i++;
    return i;
}

__AFL_NO_COV static int __afl_fb_wcsncmp(const wchar_t *a, const wchar_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        wchar_t x = a[i], y = b[i];
        if (x != y) return x < y ? -1 : 1;
        if (!x) return 0;
    }
    return 0;
}

__AFL_NO_COV static int __afl_fb_wcscmp(const wchar_t *a, const wchar_t *b) {
    return __afl_fb_wcsncmp(a, b, (size_t)-1);
}

__AFL_NO_COV static wchar_t __afl_fb_wlower(wchar_t c) {
    return (c >= L'A' && c <= L'Z') ? c + (L'a' - L'A') : c;
}

__AFL_NO_COV static int __afl_fb_wcscasecmp(const wchar_t *a, const wchar_t *b) {
    for (;;) {
        wchar_t x = __afl_fb_wlower(*a++), y = __afl_fb_wlower(*b++);
        if (x != y) return x < y ? -1 : 1;
        if (!x) return 0;
    }
}

__AFL_NO_COV static char *__afl_fb_strpbrk(const char *s, const char *accept) {
    for (const char *p = s; *p; p++)
        for (const char *q = accept; *q; q++)
            if (*p == *q) return (char *)p;
    return NULL;
}

__AFL_NO_COV static size_t __afl_fb_strspn(const char *s, const char *accept) {
    size_t n = 0;
    for (const char *p = s; *p; p++) {
        int found = 0;
        for (const char *q = accept; *q; q++)
            if (*p == *q) { found = 1; break; }
        if (!found) break;
        n++;
    }
    return n;
}

__AFL_NO_COV static size_t __afl_fb_strcspn(const char *s, const char *reject) {
    size_t n = 0;
    for (const char *p = s; *p; p++) {
        int found = 0;
        for (const char *q = reject; *q; q++)
            if (*p == *q) { found = 1; break; }
        if (found) break;
        n++;
    }
    return n;
}

__AFL_NO_COV static void *__afl_fb_memrchr(const void *s, int c, size_t n) {
    const unsigned char *p = s;
    for (size_t i = n; i > 0; i--) {
        if (p[i - 1] == (unsigned char)c) return (void *)(p + i - 1);
    }
    return NULL;
}

#define __AFL_RESOLVE(slot, type, name, fallback)                   \
    do {                                                            \
        if (!(slot)) {                                              \
            (slot) = (type)__afl_next_sym(name);                    \
            if (!(slot)) __afl_resolve_miss((void **)&(slot), name, \
                                            (void *)(fallback));    \
        }                                                           \
    } while (0)

/* ── Override vs weak hook: one compare, one record ───────────────────
 * The overrides forward to __interceptor_<name> when one resolves, and
 * that interceptor reports the same compare to __sanitizer_weak_hook_<name>
 * (see "Sanitizer weak hooks" below):
 *
 *   memcmp (override) -- mute=1 --> __interceptor_memcmp --> hook: muted
 *   __interceptor_memcmp (direct, other DSO) ------------> hook: records
 *
 * The mute is per thread: another thread's direct call still records.
 * Default TLS model: initial-exec would move the shim's whole TLS segment
 * into static TLS, which a dlopen'ed .so cannot get ("cannot allocate
 * memory in static TLS block"). */
static __thread int __afl_hook_mute;

/* Evaluate a forwarded call with the hooks muted. The previous value is
 * restored, not cleared: a nested forwarded call must not unmute its
 * caller. A siglongjmp out of the call skips the restore; the guard puts
 * the value back on landing (__afl_guard_run). */
#define __AFL_MUTED(call)                                           \
    ({                                                              \
        const int __afl_mute_prev = __afl_hook_mute;                \
        __afl_hook_mute = 1;                                        \
        __typeof__(call) __afl_r = (call);                          \
        __afl_hook_mute = __afl_mute_prev;                          \
        __afl_r;                                                    \
    })

/* Bytes of an n-byte bounded string compare worth logging: through the first
 * NUL of either side, as strcmp logs. What follows it was never compared;
 * logged, it made every call a distinct record. 0 = an empty side.
 *
 *   strncmp("GET\0junk", "PUT\0junk", 8)  ->  4
 *   strncmp("GETX", "PUTY", 4)             ->  4 (no NUL: n)
 *
 * w is the unit width (a constant: the masks fold); scans the readable,
 * loggable prefix only, 8 bytes at a time. */
__AFL_NO_COV __attribute__((always_inline))
static inline size_t __afl_str_cut(const void *a, const void *b, size_t n, size_t w) {
    size_t k = n > CMPLOG_MAX_OPERAND ? CMPLOG_MAX_OPERAND : n;
    size_t ka = __afl_readable_len(a, k), kb = __afl_readable_len(b, k);
    k = ka < kb ? ka : kb;

    const uint64_t ones = ~0ULL / (~0ULL >> (64 - 8 * w));   /* 1 in every unit */
    const uint64_t tops = ones << (8 * w - 1);
    for (size_t i = 0; i < k; i += 8) {
        /* Short last word: pad with ones, which are not a NUL. */
        uint64_t x = ~0ULL, y = ~0ULL;
        if (k - i >= 8) {
            __builtin_memcpy(&x, (const char *)a + i, 8);
            __builtin_memcpy(&y, (const char *)b + i, 8);
        } else {
            __builtin_memcpy(&x, (const char *)a + i, k - i);
            __builtin_memcpy(&y, (const char *)b + i, k - i);
        }

#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        x = __builtin_bswap64(x);
        y = __builtin_bswap64(y);
#endif

        /* Top bit of every zero unit; the lowest one set is exact. */
        uint64_t nul = ((x - ones) & ~x & tops) | ((y - ones) & ~y & tops);
        if (!nul) continue;
        size_t at = i + ((size_t)__builtin_ctzll(nul) >> 3) / w * w;
        return at ? at + w : 0;
    }
    return n;
}

/* __afl_cmplog_bytes for the bounded string compares. */
__AFL_NO_COV __attribute__((always_inline))
static inline void __afl_cmplog_strn(const void *a, const void *b, size_t n, size_t w,
                                           int result) {
    if (__afl_cmplog_skip(a, b, n, result)) return;
    __afl_cmplog_bytes(a, b, __afl_str_cut(a, b, n, w), result);
}

/* Post-call recorders shared by the overrides and the weak hooks. pc is
 * the target's call site: the override's return address, or the hook's
 * called_pc. */
__AFL_NO_COV static inline void __afl_on_memcmp(const void *a, const void *b, size_t n,
                                                int r, void *pc, int site) {
    __AFL_CMP_COUNT_AT(site, r == 0, pc);
    __afl_cmplog_bytes(a, b, n, r);
    __afl_compcov_bytes(a, b, n, pc, COMPCOV_MEM);
}

__AFL_NO_COV static inline void __afl_on_strcmp(const char *a, const char *b, int r, void *pc) {
    __AFL_CMP_COUNT_AT(__AFL_CMP_STRCMP, r == 0, pc);
    if (!__afl_cmp_rec_on() && __afl_compcov_level < 2) return;

    size_t na = __afl_safe_len(a), nb = __afl_safe_len(b), n = na < nb ? na : nb;
    if (n == 0) return;
    __afl_cmplog_bytes(a, b, n + 1, r);
    __afl_compcov_bytes(a, b, n + 1, pc, COMPCOV_STR);
}

__AFL_NO_COV static inline void __afl_on_strncmp(const char *a, const char *b, size_t n,
                                                 int r, void *pc) {
    __AFL_CMP_COUNT_AT(__AFL_CMP_STRNCMP, r == 0, pc);
    if (n == 0) return;
    __afl_cmplog_strn(a, b, n, 1, r);
    __afl_compcov_bytes(a, b, n, pc, COMPCOV_STR);
}

__AFL_NO_COV static inline void __afl_on_strcasecmp(const char *a, const char *b, int r,
                                                    void *pc) {
    __AFL_CMP_COUNT_AT(__AFL_CMP_STRCASECMP, r == 0, pc);
    if (!__afl_cmp_rec_on() && __afl_compcov_level < 2) return;

    size_t na = __afl_safe_len(a), nb = __afl_safe_len(b), n = na < nb ? na : nb;
    /* Level 2 is documented to fire from the case-insensitive interceptors
     * too; raw bytes, like the memcmp family ("MAGIC" vs "MAGICX" marks the
     * 5 matching positions, case-differing bytes do not). */
    if (n > 0) {
        __afl_cmplog_bytes(a, b, n + 1, r);
        __afl_compcov_bytes(a, b, n + 1, pc, COMPCOV_STR);
    }
}

__AFL_NO_COV static inline void __afl_on_strncasecmp(const char *a, const char *b, size_t n,
                                                     int r, void *pc) {
    __AFL_CMP_COUNT_AT(__AFL_CMP_STRNCASECMP, r == 0, pc);
    if (n == 0) return;
    __afl_cmplog_strn(a, b, n, 1, r);
    __afl_compcov_bytes(a, b, n, pc, COMPCOV_STR);
}

/* gcc -Wmissing-attributes (2026-11-24 review F6): the afl_cmp_* weak
 * aliases below carry fewer attributes than the glibc declarations they
 * shadow (leaf/nonnull/pure). Copying those attributes would be wrong --
 * our versions record comparisons and are not pure, and a pure attribute
 * would license the optimizer to drop repeat calls -- so the alias takes
 * only the name and the warning is suppressed for the region. clang does
 * not warn, hence the gate. */
#if !defined(__clang__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wmissing-attributes"
#endif
__AFL_NO_COV int memcmp(const void *a, const void *b, size_t n) {
    __AFL_RESOLVE(real_memcmp, afl_cmp_fn, "memcmp", __afl_fb_memcmp);
    int result = __AFL_MUTED(real_memcmp(a, b, n));
    __afl_on_memcmp(a, b, n, result, __builtin_return_address(0), __AFL_CMP_MEMCMP);
    return result;
}
__AFL_NO_COV int afl_cmp_memcmp(const void *a, const void *b, size_t n)
    __attribute__((weak, alias("memcmp")));

__AFL_NO_COV int strcmp(const char *a, const char *b) {
    __AFL_RESOLVE(real_strcmp, afl_str_cmp_fn, "strcmp", __afl_fb_strcmp);
    int result = __AFL_MUTED(real_strcmp(a, b));
    __afl_on_strcmp(a, b, result, __builtin_return_address(0));
    return result;
}
__AFL_NO_COV int afl_cmp_strcmp(const char *a, const char *b)
    __attribute__((weak, alias("strcmp")));

__AFL_NO_COV int strncmp(const char *a, const char *b, size_t n) {
    __AFL_RESOLVE(real_strncmp, afl_strn_cmp_fn, "strncmp", __afl_fb_strncmp);
    int result = __AFL_MUTED(real_strncmp(a, b, n));
    __afl_on_strncmp(a, b, n, result, __builtin_return_address(0));
    return result;
}
__AFL_NO_COV int afl_cmp_strncmp(const char *a, const char *b, size_t n)
    __attribute__((weak, alias("strncmp")));

/* glibc's C23 const-generic macros (string.h, __glibc_const_generic) turn
 * these names into _Generic(...) expressions; a definition would expand into
 * one and fail to parse. The interposers below are plain functions. */
#undef memchr
#undef strstr
#undef strpbrk

__AFL_NO_COV void *memchr(const void *s, int c, size_t n) {
    __AFL_RESOLVE(real_memchr, afl_chr_fn, "memchr", __afl_fb_memchr);
    void *result = real_memchr(s, c, n);
    __AFL_CMP_COUNT(__AFL_CMP_MEMCHR, result != NULL);
    /* A one-byte pair (s[0] vs c) is memory-safe but a weak anchor: the
     * input-to-state indexer has a single byte to locate in the input, which
     * matches everywhere and therefore nowhere useful. Materialise the needle
     * into a stack buffer instead, so the haystack side keeps a window worth
     * searching for. Only built when the search failed -- the record writer
     * discards result==0 anyway, so on a successful memchr the memset would
     * be pure cost on what is often a hot loop. */
    if (__afl_cmp_rec_on() && n > 0 && !result) {
        size_t k = n > CMPLOG_MAX_OPERAND ? CMPLOG_MAX_OPERAND : n;
        unsigned char needle[CMPLOG_MAX_OPERAND];
        for (size_t i = 0; i < k; i++) needle[i] = (unsigned char)c;
        __afl_cmplog_bytes_read(s, needle, k, -1);
    }
    return result;
}
__AFL_NO_COV void * afl_cmp_memchr(const void *s, int c, size_t n)
    __attribute__((weak, alias("memchr")));

__AFL_NO_COV int strcasecmp(const char *a, const char *b) {
    __AFL_RESOLVE(real_strcasecmp, afl_str_cmp_fn, "strcasecmp", __afl_fb_strcasecmp);
    int result = __AFL_MUTED(real_strcasecmp(a, b));
    __afl_on_strcasecmp(a, b, result, __builtin_return_address(0));
    return result;
}
__AFL_NO_COV int afl_cmp_strcasecmp(const char *a, const char *b)
    __attribute__((weak, alias("strcasecmp")));

__AFL_NO_COV int strncasecmp(const char *a, const char *b, size_t n) {
    __AFL_RESOLVE(real_strncasecmp, afl_strn_cmp_fn, "strncasecmp", __afl_fb_strncasecmp);
    int result = __AFL_MUTED(real_strncasecmp(a, b, n));
    __afl_on_strncasecmp(a, b, n, result, __builtin_return_address(0));
    return result;
}
__AFL_NO_COV int afl_cmp_strncasecmp(const char *a, const char *b, size_t n)
    __attribute__((weak, alias("strncasecmp")));

/* The NULL checks below are deliberate: these are declared nonnull, but a
 * fuzz target reaching them with NULL is a bug we want to log around, not
 * crash inside.
 *
 * Suppressing -Wnonnull-compare (which is what this block used to do) is
 * exactly the wrong remedy: it hides the diagnostic while the optimizer still
 * folds `&& n` to always-true and deletes the branch, so the guard silently
 * stops existing. Verified on gcc 13.3 -O2: with a plain `&& n` the `test`
 * against the needle register is absent from the emitted body. Neither
 * `((uintptr_t)n) != 0` nor -fno-delete-null-pointer-checks restores it --
 * the fold comes from the __nonnull attribute on glibc's declaration, not
 * from null-check deletion.
 *
 * __afl_launder_ptr() routes the value through an empty asm with a "+r"
 * constraint, so the optimizer must treat it as an opaque register value with
 * no inherited nonnull provenance. The compare survives, costs one register
 * move, and touches no memory (a `volatile` local also works but spills to
 * the stack, which is not something these interceptors should do per call).
 *
 * Because the compared value now comes out of an asm rather than directly
 * from a nonnull parameter, -Wnonnull-compare no longer fires and the pragma
 * is unnecessary -- which is the point: the warning is left armed to catch
 * any future guard that forgets to launder. */
__attribute__((always_inline))
static inline const void *__afl_launder_ptr(const void *p) {
    __asm__("" : "+r"(p));
    return p;
}

__AFL_NO_COV static inline void __afl_on_memmem(const void *h, size_t hl, const void *n,
                                                size_t nl, int found, void *pc) {
    __AFL_CMP_COUNT_AT(__AFL_CMP_MEMMEM, found, pc);
    /* input-to-state needs one half from the buffer and one to plant;
     * log haystack-vs-needle, not needle-vs-itself.
     *
     * Pass the real outcome: the record writer drops result==0, which is the
     * filter that keeps already-solved comparisons out of the pool. A
     * hardcoded -1 logs a *successful* match as if it were still unsolved.
     *
     * Log min(hl, nl) bytes rather than requiring hl >= nl. Demanding a
     * full-length haystack dropped the case the pool needs most: an input
     * shorter than the token it must contain is exactly the state early
     * fuzzing is in, and it was logging nothing at all there. A needle prefix
     * is a partial anchor; nothing is none. */
    /* h was previously unguarded here even though __afl_cmplog_bytes reads it:
     * memmem is __nonnull((1,3)), so a NULL haystack is just as reachable from
     * a buggy target as a NULL needle, and it dereferences one line later. */
    if (!__afl_cmp_rec_on() || !__afl_launder_ptr(n) || !__afl_launder_ptr(h)) return;
    if (nl == 0 || nl > CMPLOG_MAX_OPERAND || hl == 0) return;

    size_t k = hl < nl ? hl : nl;
    __afl_cmplog_bytes(h, n, k, found ? 0 : -1);
}

/* strstr / strcasestr: same min(strnlen(h, nl), nl) rule as memmem. A
 * haystack shorter than the needle is the case worth planting into, not
 * the case to skip. */
__AFL_NO_COV static inline void __afl_on_strstr(const char *h, const char *n, int found,
                                                void *pc, int site) {
    __AFL_CMP_COUNT_AT(site, found, pc);
    if (!__afl_cmp_rec_on() || !__afl_launder_ptr(n) || !__afl_launder_ptr(h)) return;

    size_t nl = __afl_fb_len(n);
    size_t k = 0;
    while (k < nl && h[k]) k++;
    if (k > 0 && nl <= CMPLOG_MAX_OPERAND)
        __afl_cmplog_bytes(h, n, k, found ? 0 : -1);
}

__AFL_NO_COV void *memmem(const void *h, size_t hl, const void *n, size_t nl) {
    __AFL_RESOLVE(real_memmem, afl_memmem_fn, "memmem", __afl_fb_memmem);
    void *result = __AFL_MUTED(real_memmem(h, hl, n, nl));
    __afl_on_memmem(h, hl, n, nl, result != NULL, __builtin_return_address(0));
    return result;
}
__AFL_NO_COV void * afl_cmp_memmem(const void *h, size_t hl, const void *n, size_t nl)
    __attribute__((weak, alias("memmem")));

__AFL_NO_COV char *strstr(const char *h, const char *n) {
    __AFL_RESOLVE(real_strstr, afl_str_str_fn, "strstr", __afl_fb_strstr);
    char *result = __AFL_MUTED(real_strstr(h, n));
    __afl_on_strstr(h, n, result != NULL, __builtin_return_address(0), __AFL_CMP_STRSTR);
    return result;
}
__AFL_NO_COV char * afl_cmp_strstr(const char *h, const char *n)
    __attribute__((weak, alias("strstr")));

__AFL_NO_COV char *strcasestr(const char *h, const char *n) {
    __AFL_RESOLVE(real_strcasestr, afl_str_str_fn, "strcasestr", __afl_fb_strcasestr);
    char *result = __AFL_MUTED(real_strcasestr(h, n));
    __afl_on_strstr(h, n, result != NULL, __builtin_return_address(0), __AFL_CMP_STRCASESTR);
    return result;
}
__AFL_NO_COV char * afl_cmp_strcasestr(const char *h, const char *n)
    __attribute__((weak, alias("strcasestr")));

/* ── New interceptors: bcmp, widec, set-scan, memrchr ─────────────
 * Added to extend cmplog coverage beyond the original memcmp/strcmp/...
 * set of functions. Patterns:
 *   - memcmp-like: log two buffers
 *   - wchar_t functions: log n * sizeof(wchar_t) bytes
 *   - set-scan: log haystack vs set
 *   - memrchr: materialize needle like memchr */

__AFL_NO_COV int bcmp(const void *a, const void *b, size_t n) {
    __AFL_RESOLVE(real_bcmp, int (*)(const void *, const void *, size_t), "bcmp", __afl_fb_bcmp);
    int result = __AFL_MUTED(real_bcmp(a, b, n));
    __afl_on_memcmp(a, b, n, result, __builtin_return_address(0), __AFL_CMP_BCMP);
    return result;
}
__AFL_NO_COV int afl_cmp_bcmp(const void *a, const void *b, size_t n)
    __attribute__((weak, alias("bcmp")));

__AFL_NO_COV int wmemcmp(const wchar_t *a, const wchar_t *b, size_t n) {
    __AFL_RESOLVE(real_wmemcmp, afl_wchar_cmp_fn, "wmemcmp", __afl_fb_wmemcmp);
    int result = real_wmemcmp(a, b, n);
    __AFL_CMP_COUNT(__AFL_CMP_WMEMCMP, result == 0);
    /* Gated on any record sink OR compcov-active: compcov has no fd of
     * its own, so a run with only $__AFL_COMPCOV_LEVEL set (no
     * _CMPLOG_OUT, no records segment) must not skip this block. */
    if ((__afl_cmp_rec_on() || __afl_compcov_level >= 2) && n > 0) {
        /* Saturate before multiplying: n * 4 wraps for n >= 2^62. */
        size_t k = n > CMPLOG_MAX_OPERAND / sizeof(wchar_t) ? CMPLOG_MAX_OPERAND
                                                             : n * sizeof(wchar_t);
        __afl_cmplog_bytes(a, b, k, result);
        __afl_compcov_bytes(a, b, k, __builtin_return_address(0), COMPCOV_MEM);
    }
    return result;
}
__AFL_NO_COV int afl_cmp_wmemcmp(const wchar_t *a, const wchar_t *b, size_t n)
    __attribute__((weak, alias("wmemcmp")));

__AFL_NO_COV int wcsncmp(const wchar_t *a, const wchar_t *b, size_t n) {
    __AFL_RESOLVE(real_wcsncmp, afl_wchar_cmp_fn, "wcsncmp", __afl_fb_wcsncmp);
    int result = real_wcsncmp(a, b, n);
    __AFL_CMP_COUNT(__AFL_CMP_WCSNCMP, result == 0);
    if ((__afl_cmp_rec_on() || __afl_compcov_level >= 2) && n > 0) {
        /* Saturate before multiplying: n * 4 wraps for n >= 2^62. */
        size_t k = n > CMPLOG_MAX_OPERAND / sizeof(wchar_t) ? CMPLOG_MAX_OPERAND
                                                             : n * sizeof(wchar_t);
        if (k > 0) {
            __afl_cmplog_strn(a, b, k, sizeof(wchar_t), result);
            __afl_compcov_bytes(a, b, k, __builtin_return_address(0), COMPCOV_WSTR);
        }
    }
    return result;
}
__AFL_NO_COV int afl_cmp_wcsncmp(const wchar_t *a, const wchar_t *b, size_t n)
    __attribute__((weak, alias("wcsncmp")));

__AFL_NO_COV int wcscmp(const wchar_t *a, const wchar_t *b) {
    __AFL_RESOLVE(real_wcscmp, afl_wchar_cmp_2arg_fn, "wcscmp", __afl_fb_wcscmp);
    int result = real_wcscmp(a, b);
    __AFL_CMP_COUNT(__AFL_CMP_WCSCMP, result == 0);
    if (__afl_cmp_rec_on() || __afl_compcov_level >= 2) {
        size_t na = __afl_safe_wcslen(a), nb = __afl_safe_wcslen(b), n = na < nb ? na : nb;
        if (n > 0) {
            size_t k = (n + 1) * sizeof(wchar_t);   /* + terminator, as strcmp */
            if (k > CMPLOG_MAX_OPERAND) k = CMPLOG_MAX_OPERAND;
            __afl_cmplog_bytes(a, b, k, result);
            __afl_compcov_bytes(a, b, k, __builtin_return_address(0), COMPCOV_WSTR);
        }
    }
    return result;
}
__AFL_NO_COV int afl_cmp_wcscmp(const wchar_t *a, const wchar_t *b)
    __attribute__((weak, alias("wcscmp")));

__AFL_NO_COV int wcscasecmp(const wchar_t *a, const wchar_t *b) {
    __AFL_RESOLVE(real_wcscasecmp, afl_wchar_cmp_2arg_fn, "wcscasecmp", __afl_fb_wcscasecmp);
    int result = real_wcscasecmp(a, b);
    __AFL_CMP_COUNT(__AFL_CMP_WCSCASECMP, result == 0);
    if (__afl_cmp_rec_on() || __afl_compcov_level >= 2) {
        size_t na = __afl_safe_wcslen(a), nb = __afl_safe_wcslen(b), n = na < nb ? na : nb;
        if (n > 0) {
            size_t k = (n + 1) * sizeof(wchar_t);   /* + terminator, as strcmp */
            if (k > CMPLOG_MAX_OPERAND) k = CMPLOG_MAX_OPERAND;
            __afl_cmplog_bytes(a, b, k, result);
            /* Level 2, as the narrow case-insensitive pair above. */
            __afl_compcov_bytes(a, b, k, __builtin_return_address(0), COMPCOV_WSTR);
        }
    }
    return result;
}
__AFL_NO_COV int afl_cmp_wcscasecmp(const wchar_t *a, const wchar_t *b)
    __attribute__((weak, alias("wcscasecmp")));

__AFL_NO_COV char *strpbrk(const char *s, const char *accept) {
    __AFL_RESOLVE(real_strpbrk, afl_strpbrk_fn, "strpbrk", __afl_fb_strpbrk);
    char *result = real_strpbrk(s, accept);
    __AFL_CMP_COUNT(__AFL_CMP_STRPBRK, result != NULL);
    if (__afl_cmp_rec_on() && __afl_launder_ptr(s) && __afl_launder_ptr(accept)) {
        size_t sl = __afl_safe_len(s), al = __afl_safe_len(accept);
        if (sl > 0 && al > 0) {
            size_t k = sl < al ? sl : al;
            if (k > CMPLOG_MAX_OPERAND) k = CMPLOG_MAX_OPERAND;
            __afl_cmplog_bytes(s, accept, k, result ? 0 : -1);
        }
    }
    return result;
}
__AFL_NO_COV char * afl_cmp_strpbrk(const char *s, const char *accept)
    __attribute__((weak, alias("strpbrk")));

__AFL_NO_COV size_t strspn(const char *s, const char *accept) {
    __AFL_RESOLVE(real_strspn, afl_strspn_fn, "strspn", __afl_fb_strspn);
    size_t result = real_strspn(s, accept);
    __AFL_CMP_COUNT(__AFL_CMP_STRSPN, result != 0);
    if (__afl_cmp_rec_on() && __afl_launder_ptr(s) && __afl_launder_ptr(accept)) {
        size_t sl = __afl_safe_len(s), al = __afl_safe_len(accept);
        if (sl > 0 && al > 0) {
            size_t k = sl < al ? sl : al;
            if (k > CMPLOG_MAX_OPERAND) k = CMPLOG_MAX_OPERAND;
            __afl_cmplog_bytes(s, accept, k, result ? 0 : -1);  /* drop solved */
        }
    }
    return result;
}
__AFL_NO_COV size_t afl_cmp_strspn(const char *s, const char *accept)
    __attribute__((weak, alias("strspn")));

__AFL_NO_COV size_t strcspn(const char *s, const char *reject) {
    __AFL_RESOLVE(real_strcspn, afl_strcspn_fn, "strcspn", __afl_fb_strcspn);
    size_t result = real_strcspn(s, reject);
    __AFL_CMP_COUNT(__AFL_CMP_STRCSPN, result != 0);
    if (__afl_cmp_rec_on() && __afl_launder_ptr(s) && __afl_launder_ptr(reject)) {
        size_t sl = __afl_safe_len(s), rl = __afl_safe_len(reject);
        if (sl > 0 && rl > 0) {
            size_t k = sl < rl ? sl : rl;
            if (k > CMPLOG_MAX_OPERAND) k = CMPLOG_MAX_OPERAND;
            __afl_cmplog_bytes(s, reject, k, result ? 0 : -1);  /* drop solved */
        }
    }
    return result;
}
__AFL_NO_COV size_t afl_cmp_strcspn(const char *s, const char *reject)
    __attribute__((weak, alias("strcspn")));

__AFL_NO_COV void *memrchr(const void *s, int c, size_t n) {
    __AFL_RESOLVE(real_memrchr, afl_memrchr_fn, "memrchr", __afl_fb_memrchr);
    void *result = real_memrchr(s, c, n);
    __AFL_CMP_COUNT(__AFL_CMP_MEMRCHR, result != NULL);
    if (__afl_cmp_rec_on() && n > 0 && !result) {
        /* memrchr scans from the end, so the bytes it compared first are
         * the tail; logging the head anchored the pair on bytes it may
         * never have reached. */
        unsigned char needle[CMPLOG_MAX_OPERAND];
        for (size_t i = 0; i < CMPLOG_MAX_OPERAND; i++) needle[i] = (unsigned char)c;
        size_t k = n > CMPLOG_MAX_OPERAND ? CMPLOG_MAX_OPERAND : n;
        __afl_cmplog_bytes_read((const unsigned char *)s + (n - k), needle, k, -1);
    }
    return result;
}
__AFL_NO_COV void * afl_cmp_memrchr(const void *s, int c, size_t n)
    __attribute__((weak, alias("memrchr")));
#if !defined(__clang__)
#  pragma GCC diagnostic pop
#endif

/* ── Sanitizer weak hooks ─────────────────────────────────────────────
 * The overrides above see direct calls only. A compare that lands on the
 * runtime's interceptor without passing through them -- another DSO bound
 * to libasan's memcmp, a direct __interceptor_* call -- is reported by
 * the runtime to these hooks after the real call, with its result:
 *
 *   caller -> __interceptor_strcmp -> REAL(strcmp) -> hook(pc, a, b, r)
 *
 * Same recorders as the overrides, so records, counters and COMPCOV
 * marks are indistinguishable by route; a forwarded override call is
 * muted (see __afl_hook_mute). bcmp reports through the memcmp hook.
 *
 * Default visibility: the runtime looks them up. A static runtime binds
 * them at link time; a shared one (libasan.so) only sees definitions in
 * the global scope, so a dlopen(RTLD_LOCAL) target's hooks stay unbound
 * and only its overrides record. ASAN, MSAN and TSAN share the
 * interceptors; a build with no runtime never calls them. */
#define __AFL_HOOK_GATE()                                                 \
    do {                                                                  \
        if (__afl_hook_mute || __builtin_expect(!__afl_cmp_on, 1)) return; \
    } while (0)

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_memcmp(void *pc, const void *a, const void *b, size_t n, int r) {
    __AFL_HOOK_GATE();
    __afl_on_memcmp(a, b, n, r, pc, __AFL_CMP_MEMCMP);
}

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_strcmp(void *pc, const char *a, const char *b, int r) {
    __AFL_HOOK_GATE();
    __afl_on_strcmp(a, b, r, pc);
}

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_strncmp(void *pc, const char *a, const char *b, size_t n, int r) {
    __AFL_HOOK_GATE();
    __afl_on_strncmp(a, b, n, r, pc);
}

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_strcasecmp(void *pc, const char *a, const char *b, int r) {
    __AFL_HOOK_GATE();
    __afl_on_strcasecmp(a, b, r, pc);
}

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_strncasecmp(void *pc, const char *a, const char *b, size_t n,
                                       int r) {
    __AFL_HOOK_GATE();
    __afl_on_strncasecmp(a, b, n, r, pc);
}

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_strstr(void *pc, const char *h, const char *n, char *r) {
    __AFL_HOOK_GATE();
    __afl_on_strstr(h, n, r != NULL, pc, __AFL_CMP_STRSTR);
}

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_strcasestr(void *pc, const char *h, const char *n, char *r) {
    __AFL_HOOK_GATE();
    __afl_on_strstr(h, n, r != NULL, pc, __AFL_CMP_STRCASESTR);
}

__AFL_NO_COV __attribute__((visibility("default")))
void __sanitizer_weak_hook_memmem(void *pc, const void *h, size_t hl, const void *n, size_t nl,
                                  void *r) {
    __AFL_HOOK_GATE();
    __afl_on_memmem(h, hl, n, nl, r != NULL, pc);
}

/* ── Layer 2: Clang -fsanitize-coverage=trace-cmp callbacks ───────────
 *
 * Hidden visibility, same rationale as the trace_pc_guard callbacks above:
 * the target calls these directly instead of through the PLT, so no
 * LD_PRELOAD (libasan's weak stubs, an older cmplog_shim.so) can interpose
 * them. Under __AFL_PRELOAD_ONLY they must stay exported -- interposition
 * is the entire point of that build -- so the attribute is conditional. */
#if __AFL_EDGE
#  define __AFL_CMP_VIS __AFL_NO_COV __attribute__((visibility("hidden")))
#else
#  define __AFL_CMP_VIS __AFL_NO_COV __attribute__((visibility("default")))
#endif

/* WingFuzz few-bits-set pruning (LoadCmpTracer.cc, instrumentConst).
 * A constant with < 2 bits set or < 2 bits clear in its compare width
 * (0, 1, -1, 0x80, 0x7f...) gives input-to-state nothing to replace with,
 * so its record is dropped. Record filter only: counters and COMPCOV still
 * see the compare. Off unless $__AFL_CMP_PRUNE_CONST is a non-zero number.
 *
 *   x == 0x7f      pruned (1 clear bit)       x == 0x41      kept
 *   x == 0x80000000 pruned (1 set bit)         x == 0x71727374 kept */
static int __afl_prune_const;

__AFL_NO_COV static inline int __afl_const_pruned(uint64_t c, size_t n) {
    if (!__afl_prune_const) return 0;

    unsigned bits = (unsigned)(n * 8);
    uint64_t mask = n >= 8 ? ~0ULL : ((1ULL << bits) - 1);
    unsigned set = (unsigned)__builtin_popcountll(c & mask);
    return set < 2 || bits - set < 2;
}

#define MAX_SWITCH_CASES 256

/* First statement of every trace-cmp callback; see __afl_cmp_on. */
#define __AFL_CMP_GATE() \
    do { if (__builtin_expect(!__afl_cmp_on, 1)) return; } while (0)

__AFL_CMP_VIS void __sanitizer_cov_trace_cmp1(uint8_t a, uint8_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 1, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CMP1, a == b);
    __afl_cmplog_ints(a, b, 1, __builtin_return_address(0));
}
__AFL_CMP_VIS void __sanitizer_cov_trace_cmp2(uint16_t a, uint16_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 2, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CMP2, a == b);
    __afl_cmplog_ints(a, b, 2, __builtin_return_address(0));
    __afl_compcov_ints(a, b, 2, __builtin_return_address(0), 0);
}
__AFL_CMP_VIS void __sanitizer_cov_trace_cmp4(uint32_t a, uint32_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 4, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CMP4, a == b);
    __afl_cmplog_ints(a, b, 4, __builtin_return_address(0));
    __afl_compcov_ints(a, b, 4, __builtin_return_address(0), 0);
}
__AFL_CMP_VIS void __sanitizer_cov_trace_cmp8(uint64_t a, uint64_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 8, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CMP8, a == b);
    __afl_cmplog_ints(a, b, 8, __builtin_return_address(0));
    __afl_compcov_ints(a, b, 8, __builtin_return_address(0), 0);
}
__AFL_CMP_VIS void __sanitizer_cov_trace_const_cmp1(uint8_t a, uint8_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 1, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CONST_CMP1, a == b);
    if (!__afl_const_pruned(a, 1))
        __afl_cmplog_ints(a, b, 1, __builtin_return_address(0));
}
__AFL_CMP_VIS void __sanitizer_cov_trace_const_cmp2(uint16_t a, uint16_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 2, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CONST_CMP2, a == b);
    if (!__afl_const_pruned(a, 2))
        __afl_cmplog_ints(a, b, 2, __builtin_return_address(0));
    __afl_compcov_ints(a, b, 2, __builtin_return_address(0), 1);
}
__AFL_CMP_VIS void __sanitizer_cov_trace_const_cmp4(uint32_t a, uint32_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 4, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CONST_CMP4, a == b);
    if (!__afl_const_pruned(a, 4))
        __afl_cmplog_ints(a, b, 4, __builtin_return_address(0));
    __afl_compcov_ints(a, b, 4, __builtin_return_address(0), 1);
}
__AFL_CMP_VIS void __sanitizer_cov_trace_const_cmp8(uint64_t a, uint64_t b) {
    __AFL_CMP_GATE();
    __afl_vp_ints(a, b, 8, __builtin_return_address(0));
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CONST_CMP8, a == b);
    if (!__afl_const_pruned(a, 8))
        __afl_cmplog_ints(a, b, 8, __builtin_return_address(0));
    __afl_compcov_ints(a, b, 8, __builtin_return_address(0), 1);
}

/* gcc trace-cmp also hooks float/double compares (clang never does). The
 * input carries IEEE bits, so log those, not a converted value:
 *
 *   f == 3.25f   ->  CMP <f bits> 00005040 ... 4 0x<pc>
 *
 * Counted with the integer compare of the same width: a new name would
 * resize the cmp_shm.py segment. Satisfied is float equality (-0.0 == 0.0,
 * NaN never). */
__AFL_CMP_VIS void __sanitizer_cov_trace_cmpf(float a, float b) {
    __AFL_CMP_GATE();
    uint32_t x, y;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CMP4, a == b);
    __afl_cmplog_ints(x, y, 4, __builtin_return_address(0));
    __afl_compcov_ints(x, y, 4, __builtin_return_address(0), 0);
}
__AFL_CMP_VIS void __sanitizer_cov_trace_cmpd(double a, double b) {
    __AFL_CMP_GATE();
    uint64_t x, y;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    __AFL_CMP_COUNT(__AFL_CMP_TRACE_CMP8, a == b);
    __afl_cmplog_ints(x, y, 8, __builtin_return_address(0));
    __afl_compcov_ints(x, y, 8, __builtin_return_address(0), 0);
}

/* GCC declares this builtin as void(unsigned long, void *) and warns on the
 * uint64_t* form cmplog_shim.c used. That never surfaced while the shim was
 * a standalone TU compiled without -fsanitize-coverage; it does now. Match
 * the builtin and cast inside. */
__AFL_CMP_VIS void __sanitizer_cov_trace_switch(uint64_t val, void *cases) {
    __AFL_CMP_GATE();
    if (!cases) return;
    uint64_t *ref = (uint64_t *)cases;
    int64_t count = (int64_t)ref[0];
    if (count <= 0) return;
    void *pc = __builtin_return_address(0);
    /* One dispatch is one comparison, whatever the case count. Counting
     * inside the loop would report a 200-case jump table as 200 compares
     * and, worse, as 199 unsatisfied ones -- the arm that was actually
     * taken drowned in the arms that never could be. Asserted here means
     * the value hit some case, i.e. the switch did not fall to default.
     * Deliberately NOT clamped: a case past the logging cap still counts
     * (test_regression_big_switch_counted); count is compiler data. */
    if (__AFL_CMP_COUNTS_ON || __AFL_CMP_SITES_ON) {
        int matched = 0;
        for (int64_t i = 0; i < count; i++)
            if (val == ref[2 + i]) { matched = 1; break; }
        __AFL_CMP_COUNT(__AFL_CMP_TRACE_SWITCH, matched);
    }
    /* ref[1] is the case width in bits. Logging a 1-byte switch at 8
     * bytes pads the operand with zeros the input never contains. */
    size_t width = (size_t)(ref[1] / 8);
    if (width != 1 && width != 2 && width != 4) width = 8;
    /* A huge switch is clamped, not skipped: its first cases still log.
     * A volume bound only: the matched scan above is exact. */
    if (count > MAX_SWITCH_CASES) count = MAX_SWITCH_CASES;
    for (int64_t i = 0; i < count; i++)
        __afl_cmplog_ints(val, ref[2 + i], width, pc);
}

/* ── SIMD trace-cmp (tools/llvm/vcmp_pass.cpp) ────────────────────────
 *
 * trace-cmp skips vector icmp; the pass spills both operands and calls:
 *
 *   splat constant  icmp eq <16 x i8> %v, splat(0x42)
 *                   -> __afl_trace_vcmp_splat(&v, 0x42, 16, 1)
 *                   -> one Layer-2 record per lane: CMP 42 61 ... 1 0x<pc>
 *   anything else   icmp ne <16 x i8> %v, "ABCD...P"
 *                   -> __afl_trace_vcmp(&k, &v, 16, 1)
 *                   -> one Layer-1 record: CMP 4142..50 6162..70 -1 16
 *
 * Counted under the lane-width trace-cmp name: a new name would resize
 * the cmp_shm.py segment (same trade as trace_cmpf). Lane widths outside
 * {1,2,4,8} log but do not count. */
__AFL_NO_COV static inline int __afl_vcmp_id(uint32_t lane, int base) {
    switch (lane) {
    case 1: return base;
    case 2: return base + 1;
    case 4: return base + 2;
    case 8: return base + 3;
    default: return -1;
    }
}

/* memcmp sign without calling memcmp: the shim interposes it. */
__AFL_NO_COV static inline int __afl_vcmp_sign(const unsigned char *a, const unsigned char *b,
                                               size_t n) {
    for (size_t i = 0; i < n; i++)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

__AFL_CMP_VIS void __afl_trace_vcmp(const void *a, const void *b, uint32_t n, uint32_t lane) {
    __AFL_CMP_GATE();
    int r = __afl_vcmp_sign((const unsigned char *)a, (const unsigned char *)b, n);
    int id = __afl_vcmp_id(lane, __AFL_CMP_TRACE_CMP1);
    if (id >= 0) __AFL_CMP_COUNT(id, r == 0);

    __afl_cmplog_bytes(a, b, n, r);
}

__AFL_CMP_VIS void __afl_trace_vcmp_splat(const void *v, uint64_t c, uint32_t lanes,
                                          uint32_t lane) {
    __AFL_CMP_GATE();
    int id = __afl_vcmp_id(lane, __AFL_CMP_TRACE_CONST_CMP1);
    if (id < 0) return;

    /* One lane per record, capped like a byte record: <128 x i8> logs 64. */
    void *pc = __builtin_return_address(0);
    if (lanes > CMPLOG_MAX_OPERAND) lanes = CMPLOG_MAX_OPERAND;
    int pruned = __afl_const_pruned(c, lane);
    int matched = 0;
    for (uint32_t i = 0; i < lanes; i++) {
        uint64_t x = 0;
        memcpy(&x, (const unsigned char *)v + (size_t)i * lane, lane);
        matched |= x == c;
        if (!pruned) __afl_cmplog_ints(c, x, lane, pc);
    }

    __AFL_CMP_COUNT(id, matched);
}

/* ── Layer 3: single operands (-fsanitize-coverage=trace-div,trace-gep) ─
 *
 * trace-div hands us the runtime divisor of every non-constant division;
 * trace-gep the runtime index of every GEP. Both are input-derived far more
 * often than they are constant, and neither is visible to trace-cmp -- a
 * division is not a comparison and an array index is only compared against
 * the bound when the target bothers to check it.
 *
 * They get their own record kinds rather than a CMP with an invented
 * opponent: the fuzzer counts CMP records to find comparison walls, and a
 * divisor has nothing to be satisfied against. core/cmplog.py pairs each
 * observed operand with the values that make it interesting (0/1/all-ones
 * for a divisor -- all-ones is -1, the MIN / -1 overflow -- and 0/all-ones
 * for an index).
 *
 *   DIV <hex value> <width> 0x<pc>
 *   GEP <hex index> <width> 0x<pc>
 *
 * The floor is the throttle. Every loop counter is a GEP index, so logging
 * them all would cost more stream than the pairs are worth; below
 * CMPLOG_OPERAND_MIN plain havoc reaches the value anyway. Keep it in step
 * with track_parser.OPERAND_MIN_VALUE, which drops the same records again
 * on the reading side. */
#define CMPLOG_OPERAND_MIN 256

__AFL_NO_COV static inline void __afl_cmplog_operand(const char *kind, uint64_t v,
                                                     size_t n, void *pc) {
    if (__afl_cmplog_fd < 0 || __afl_cmplog_paused || v < CMPLOG_OPERAND_MIN) return;
    if (!__afl_cmplog_acquire()) return;
    uint64_t fp = __afl_rec_mix(v ^ (uint64_t)(unsigned char)kind[0]);
    if (__afl_cmplog_seen(__afl_rec_mix(fp ^ ((uint64_t)n << 56) ^ (uint64_t)(uintptr_t)pc))) {
        __afl_cmplog_release();
        return;
    }

    if (__afl_cmplog_pos + CMPLOG_MAX_RECORD > CMPLOG_BUFFER_SIZE)
        __afl_cmplog_flush_locked();

    unsigned char vb[8];
    for (size_t i = 0; i < n; i++) vb[i] = (unsigned char)(v >> (i * 8));

    char *p = __afl_cmplog_buf + __afl_cmplog_pos;
    *p++ = kind[0]; *p++ = kind[1]; *p++ = kind[2]; *p++ = ' ';
    p = __afl_put_hexbytes(p, vb, n);
    *p++ = ' ';
    p = __afl_put_i64(p, (int64_t)n);
    *p++ = ' ';
    p = __afl_put_hex64(p, (uint64_t)(uintptr_t)pc);
    *p++ = '\n';
    __afl_cmplog_pos = (size_t)(p - __afl_cmplog_buf);

    __afl_cmplog_release();
}

__AFL_CMP_VIS void __sanitizer_cov_trace_div4(uint32_t val) {
    __AFL_CMP_GATE();
    __afl_cmplog_operand("DIV", val, 4, __builtin_return_address(0));
}
__AFL_CMP_VIS void __sanitizer_cov_trace_div8(uint64_t val) {
    __AFL_CMP_GATE();
    __afl_cmplog_operand("DIV", val, 8, __builtin_return_address(0));
}
__AFL_CMP_VIS void __sanitizer_cov_trace_gep(uintptr_t idx) {
    __AFL_CMP_GATE();
    __afl_cmplog_operand("GEP", (uint64_t)idx, sizeof(uintptr_t),
                         __builtin_return_address(0));
}

/* Zero the per-callback and per-site counters, keeping site keys (a site
 * the parent already inserted costs a child no probe). Shared by the fork
 * hook below and the forkserver. */
__AFL_NO_COV static void __afl_cmp_counts_zero(void) {
    for (int i = 0; i < __AFL_CMP_SITES; i++) {
        __afl_cmp_fired[i] = 0;
        __afl_cmp_hit[i]   = 0;
    }
    for (unsigned i = 0; i < __AFL_CMP_SITE_SLOTS; i++) {
        __afl_cmp_sites[i].fired = 0;
        __afl_cmp_sites[i].hit   = 0;
    }
    *__afl_cmp_site_dropped = 0;
}

/* fork() child: the record buffer, its lock and the counters are the
 * parent's. A lock held by another parent thread has no owner here, so
 * every child record was dropped; records the parent had buffered were
 * flushed twice, once per process. Start the child clean. */
__AFL_NO_COV static void __afl_cmplog_atfork_child(void) {
    __afl_cmplog_pos = 0;
    __afl_cmplog_sent = 0;
    __atomic_store_n(&__afl_cmplog_lock, 0, __ATOMIC_RELEASE);
    /* Shared counters are not the parent's copy: zeroing them here would
     * wipe what the parent (or the fuzzer, in direct_lite) has not read. */
    if (!__afl_cmp_shm_on) __afl_cmp_counts_zero();
    __afl_cmplog_new_scope();
    __afl_cmplog_site_epoch();
    /* Forkserver: the parent never flushes, so each child retries. */
    __afl_cmplog_retry();
}

/* ── Lifecycle ────────────────────────────────────────────────────────
 * Called from __afl_auto_init (edge builds) or the preload-only
 * constructor below. */
__AFL_NO_COV static void __afl_cmplog_init(void) {
    pthread_atfork(NULL, NULL, __afl_cmplog_atfork_child);
    /* COMPCOV level: parsed independently of _CMPLOG_OUT below -- a run
     * that wants only the edge-map partial-match signal, and none of the
     * record/counts/sites log machinery, sets this and nothing else.
     * Malformed values keep the default level, not atoi's prefix. */
    long long v = __afl_env_num_max(getenv("__AFL_COMPCOV_LEVEL"), __AFL_KNOB_MAX);
    if (v >= 0)
        __afl_compcov_level = v > 2 ? 2 : (int)v;
#if __AFL_EDGE
    /* Value profile segment: [u32 head = 1][u32 on]. */
    void *vp = __afl_attach_sized("__AFL_VP_SHM_ID", 4);
    if (vp) __afl_vp_on = (volatile uint32_t *)vp + 1;
#endif
    const char *prune = getenv("__AFL_CMP_PRUNE_CONST");
    long long prune_v = __afl_env_num_max(prune, __AFL_KNOB_MAX);
    __afl_prune_const = prune_v > 0;
    /* Record knobs; see "Dedup scope" and "Per-site record cap". */
    const char *cap = getenv("__AFL_CMPLOG_SITE_CAP");
    /* Digits-only like the knobs above: "12junk", " 12" and "-5" read as
     * unset (strtol took the numeric prefix), and an absurdly long value
     * reads as malformed rather than saturating to the cap maximum. */
    long long cap_v = __afl_env_num_max(cap, __AFL_KNOB_MAX);
    __afl_cmplog_site_cap = cap_v <= 0 ? 0
        : (cap_v > CMPLOG_SITE_CAP_MAX ? CMPLOG_SITE_CAP_MAX : (uint32_t)cap_v);
    const char *scope = getenv("__AFL_CMPLOG_DEDUP_SCOPE");
    __afl_cmplog_scope_campaign = scope && strcmp(scope, "campaign") == 0;
    /* Opened before the _CMPLOG_OUT check, and on its own fd: the counters
     * are useful on their own (a target's comparison profile costs no
     * record stream at all), and the record stream gets truncated and
     * rotated on a schedule the counts must not share. */
    const char *counts = getenv("_CMPLOG_COUNTS");
    /* Separate switch, not a mode of the one above: per-site counting is a
     * hash and a probe per comparison against two array increments, and
     * memcmp is hot enough in most targets that it is not something to opt
     * everyone into. */
    const char *sites = getenv("_CMPLOG_SITE_COUNTS");
    int want_sites = sites && sites[0];
    /* The segment, when offered, replaces both sidecars. */
    if (!__afl_cmp_shm_attach(want_sites)) {
        if (counts && counts[0])
            __afl_cmp_counts_fd = __afl_log_open(counts, 0, &__afl_cmp_counts_fd_id);
        if (want_sites)
            __afl_cmp_sites_fd = __afl_log_open(sites, 0, &__afl_cmp_sites_fd_id);
    }
    /* Before _CMPLOG_OUT: with the table attached, CMP records skip text. */
    __afl_rec_attach();
    const char *path = getenv("_CMPLOG_OUT");
    /* O_NONBLOCK: see the matching comment in __afl_cmplog_flush. Without
     * it, a FIFO sink with no reader open yet would hang the target here,
     * before the forkserver hello -- the loader would then be waiting on
     * a hello that never arrives, with nothing in the logs to explain
     * why. */
    if (path && path[0])
        __afl_cmplog_fd = __afl_log_open(path, O_NONBLOCK, &__afl_cmplog_fd_id);
    /* Configured, not opened: a failed open is retried (__afl_cmplog_retry). */
    __afl_cmplog_cfg = path && path[0];
    __afl_cmp_refresh();
}

__AFL_NO_COV static void __afl_cmplog_fini(void) {
    __afl_cmplog_flush();
    /* Last chance for a short-lived process: in subprocess mode this is the
     * only dump the run ever gets. */
    __afl_cmp_dump_counts();
    __afl_cmp_dump_sites();
    __afl_log_close(&__afl_cmp_counts_fd, &__afl_cmp_counts_fd_id);
    __afl_log_close(&__afl_cmp_sites_fd, &__afl_cmp_sites_fd_id);
    __afl_log_close(&__afl_cmplog_fd, &__afl_cmplog_fd_id);
}

/* ── Public API (in-process / direct_lite) ────────────────────────────
 * __cmplog_reset is also the symbol services/fuzzer.py::_detect_cmplog
 * greps for to decide whether a target has the layer compiled in, so it
 * must stay exported and must not exist in non-cmplog builds. */
__AFL_NO_COV __attribute__((visibility("default")))
void __cmplog_reset(void) {
    __afl_cmplog_flush();
    __afl_cmplog_drain_scope();
    /* The per-iteration sync point in direct_lite/persistent modes. Dumping
     * here (not from __afl_cmplog_flush, which also runs on buffer-full in
     * the hot path) keeps the counts channel off the fast path. */
    __afl_cmp_dump_counts();
    __afl_cmp_dump_sites();
    /* The flush checks ownership only when it had records to write. */
    __afl_log_keep(&__afl_cmplog_fd, &__afl_cmplog_fd_id, "_CMPLOG_OUT", O_NONBLOCK);
    if (__afl_cmplog_fd >= 0) {
        /* ftruncate/lseek are meaningless on a FIFO (ESPIPE) -- the
         * truncate-to-resync protocol direct_lite relies on only applies
         * to a seekable, size-bounded sink. fstat guards the syscalls
         * instead of just letting them fail: on a pipe there is nothing
         * to reset because there is nothing sitting on disk to begin
         * with -- the Python-side drain thread already owns and empties
         * it continuously, so "reset" is correctly a no-op here rather
         * than a silently-ignored error. */
        struct stat __cmplog_st;
        if (fstat(__afl_cmplog_fd, &__cmplog_st) == 0 && S_ISREG(__cmplog_st.st_mode)) {
            if (ftruncate(__afl_cmplog_fd, 0) != 0) { /* best effort */ }
            lseek(__afl_cmplog_fd, 0, SEEK_SET);
        }
    }
}

/* Fresh dedup scope and site counters, whatever the scope knob says. */
__AFL_NO_COV __attribute__((visibility("default")))
void __cmplog_rescope(void) {
    __afl_cmplog_new_scope();
    __afl_cmplog_site_epoch();
}

/* paused != 0: drop CMP/DIV/GEP records until called again with 0. */
__AFL_NO_COV __attribute__((visibility("default")))
void __cmplog_pause(int paused) {
    __afl_cmplog_paused = paused != 0;
    __afl_cmp_refresh();
}

__AFL_NO_COV __attribute__((visibility("default")))
void __cmplog_close(void) {
    __afl_cmplog_flush();
    __afl_log_close(&__afl_cmplog_fd, &__afl_cmplog_fd_id);
}

__AFL_NO_COV __attribute__((visibility("default")))
const char *__cmplog_get_path(void) { return getenv("_CMPLOG_OUT"); }

__AFL_NO_COV __attribute__((visibility("default")))
void __tracecmp_flush(void) {
    __afl_cmplog_flush();
    __afl_cmp_dump_counts();
    __afl_cmp_dump_sites();
}

__AFL_NO_COV __attribute__((visibility("default")))
void __tracecmp_reset(void) { __cmplog_reset(); }

/* Crash-time flush: the buffer and the counters of a dying process.
 * write(2)-only, so legal in a signal handler or a sanitizer death
 * callback. Per crash, not once: in a persistent/direct_lite loop every
 * crash would otherwise lose up to 256KB of records, and a crashing
 * execution's comparison profile is the one most worth having. */
__AFL_NO_COV static void __afl_cmplog_crash_flush(void) {
    __afl_cmplog_flush();
    if (__afl_cmplog_mine()) __afl_cmplog_release();
    __afl_cmp_dump_counts();
    __afl_cmp_dump_sites();
}

__AFL_NO_COV __attribute__((visibility("default")))
const char *__tracecmp_get_path(void) { return __cmplog_get_path(); }

__attribute__((destructor))
__AFL_NO_COV static void __afl_cmplog_fini_dtor(void) { __afl_cmplog_fini(); }

#endif /* __AFL_CMPLOG */

#if __AFL_EDGE

/* ── Input file alias (wtf fshooks port) ──────────────────────────────
 *
 * A library that opens a hardcoded path cannot take the fuzzer's input.
 * FUZZ_INPUT_ALIAS names that path; the hooks swap it for FUZZ_INPUT_PATH,
 * the fuzzer's memfd (adapters/memfd_input.py):
 *
 *   lib: fopen("/etc/app.conf") -> hook -> real fopen("/proc/<pid>/fd/<n>")
 *
 * Hidden, like the signal API: binds every call inside this DSO (library
 * objects linked in too, -Bsymbolic or not) and nothing outside it. Asm
 * labels, not C names: _FILE_OFFSET_BITS=64 redirects open to open64 in the
 * headers, and two C definitions would then share one symbol. Exact string
 * match only. The alias stands for a regular file: lstat follows the memfd's
 * /proc symlink, O_NOFOLLOW is dropped. Unset or empty env: pass-through.
 * Real calls go to RTLD_NEXT (libc), past a sanitizer's open interceptor. */
#define __AFL_ALIAS_ENV "FUZZ_INPUT_ALIAS"
#define __AFL_ALIAS_TO_ENV "FUZZ_INPUT_PATH"
#define __AFL_IO_HOOK __attribute__((visibility("hidden"), used)) __AFL_NO_COV

enum { __AFL_ALIAS_UNREAD, __AFL_ALIAS_ON, __AFL_ALIAS_OFF };
static int __afl_alias_state = __AFL_ALIAS_UNREAD;
static const char *__afl_alias_from;
static const char *__afl_alias_to;

/* Own compare: strcmp is the cmplog hook and would log the shim's compare. */
__AFL_NO_COV static int __afl_path_eq(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}

/* *path*, or the memfd path when *path* is the alias. Env read once, lazily:
 * in-process targets get it set before their first open, not before load. */
__AFL_NO_COV static const char *__afl_alias(const char *path) {
    if (__builtin_expect(__afl_alias_state == __AFL_ALIAS_UNREAD, 0)) {
        __afl_alias_from = getenv(__AFL_ALIAS_ENV);
        __afl_alias_to = getenv(__AFL_ALIAS_TO_ENV);
        int on = __afl_alias_from && *__afl_alias_from && __afl_alias_to && *__afl_alias_to;
        __afl_alias_state = on ? __AFL_ALIAS_ON : __AFL_ALIAS_OFF;
    }
    if (__afl_alias_state != __AFL_ALIAS_ON || !path) return path;
    return __afl_path_eq(path, __afl_alias_from) ? __afl_alias_to : path;
}

/* libc's *name*, cached in *slot*; NULL (errno ENOSYS) when unresolvable. */
__AFL_NO_COV static void *__afl_io_real(void **slot, const char *name) {
    if (!*slot) *slot = dlsym(RTLD_NEXT, name);
    if (!*slot) errno = ENOSYS;
    return *slot;
}

typedef int (*__afl_open_fn)(const char *, int, ...);
typedef int (*__afl_openat_fn)(int, const char *, int, ...);
typedef FILE *(*__afl_fopen_fn)(const char *, const char *);
typedef int (*__afl_stat_fn)(const char *, struct stat *);
typedef int (*__afl_stat64_fn)(const char *, struct stat64 *);
typedef int (*__afl_access_fn)(const char *, int);

/* open(2) passes a mode only with O_CREAT / O_TMPFILE. */
#define __AFL_OPEN_MODE(flags, mode)                        \
    do {                                                    \
        if ((flags) & (O_CREAT | O_TMPFILE)) {              \
            va_list ap;                                     \
            va_start(ap, flags);                            \
            (mode) = va_arg(ap, int);                       \
            va_end(ap);                                     \
        }                                                   \
    } while (0)

/* Swapped path: drop O_NOFOLLOW, the memfd path is a /proc symlink. */
#define __AFL_ALIAS_FLAGS(orig, p, flags) ((p) == (orig) ? (flags) : ((flags) & ~O_NOFOLLOW))

#define __AFL_DEF_OPEN(cname, sym)                                              \
    __AFL_IO_HOOK int cname(const char *path, int flags, ...) __asm__(sym);     \
    __AFL_IO_HOOK int cname(const char *path, int flags, ...) {                 \
        static void *real;                                                      \
        int mode = 0;                                                           \
        __AFL_OPEN_MODE(flags, mode);                                           \
        const char *p = __afl_alias(path);                                      \
        __afl_open_fn fn = (__afl_open_fn)__afl_io_real(&real, sym);            \
        if (!fn) return -1;                                                     \
        return fn(p, __AFL_ALIAS_FLAGS(path, p, flags), mode);                  \
    }

#define __AFL_DEF_OPENAT(cname, sym)                                            \
    __AFL_IO_HOOK int cname(int dirfd, const char *path, int flags, ...)        \
        __asm__(sym);                                                           \
    __AFL_IO_HOOK int cname(int dirfd, const char *path, int flags, ...) {      \
        static void *real;                                                      \
        int mode = 0;                                                           \
        __AFL_OPEN_MODE(flags, mode);                                           \
        const char *p = __afl_alias(path);                                      \
        __afl_openat_fn fn = (__afl_openat_fn)__afl_io_real(&real, sym);        \
        if (!fn) return -1;                                                     \
        return fn(dirfd, p, __AFL_ALIAS_FLAGS(path, p, flags), mode);           \
    }

#define __AFL_DEF_FOPEN(cname, sym)                                             \
    __AFL_IO_HOOK FILE *cname(const char *path, const char *mode) __asm__(sym); \
    __AFL_IO_HOOK FILE *cname(const char *path, const char *mode) {             \
        static void *real;                                                      \
        __afl_fopen_fn fn = (__afl_fopen_fn)__afl_io_real(&real, sym);          \
        return fn ? fn(__afl_alias(path), mode) : NULL;                         \
    }

/* lstat on the alias stats the memfd (follows the /proc link): real_sym. */
#define __AFL_DEF_STAT(cname, sym, real_sym, st_t, fn_t)                        \
    __AFL_IO_HOOK int cname(const char *path, st_t *st) __asm__(sym);           \
    __AFL_IO_HOOK int cname(const char *path, st_t *st) {                       \
        static void *real, *follow;                                             \
        const char *p = __afl_alias(path);                                      \
        fn_t fn = (fn_t)(p == path ? __afl_io_real(&real, sym)                  \
                                   : __afl_io_real(&follow, real_sym));         \
        return fn ? fn(p, st) : -1;                                             \
    }

__AFL_DEF_OPEN(__afl_io_open, "open")
__AFL_DEF_OPEN(__afl_io_open64, "open64")
__AFL_DEF_OPENAT(__afl_io_openat, "openat")
__AFL_DEF_OPENAT(__afl_io_openat64, "openat64")
__AFL_DEF_FOPEN(__afl_io_fopen, "fopen")
__AFL_DEF_FOPEN(__afl_io_fopen64, "fopen64")

/* stat/lstat are libc symbols from glibc 2.33; older ones inline __xstat. */
#if defined(__GLIBC__) && __GLIBC_PREREQ(2, 33)
__AFL_DEF_STAT(__afl_io_stat, "stat", "stat", struct stat, __afl_stat_fn)
__AFL_DEF_STAT(__afl_io_stat64, "stat64", "stat64", struct stat64, __afl_stat64_fn)
__AFL_DEF_STAT(__afl_io_lstat, "lstat", "stat", struct stat, __afl_stat_fn)
__AFL_DEF_STAT(__afl_io_lstat64, "lstat64", "stat64", struct stat64, __afl_stat64_fn)
#endif

__AFL_IO_HOOK int __afl_io_access(const char *path, int mode) __asm__("access");
__AFL_IO_HOOK int __afl_io_access(const char *path, int mode) {
    static void *real;
    __afl_access_fn fn = (__afl_access_fn)__afl_io_real(&real, "access");
    return fn ? fn(__afl_alias(path), mode) : -1;
}

/* ── Signal API interposers: real calls ───────────────────────────────
 *
 * sigaction / signal / sigprocmask / pthread_sigmask are interposed for
 * the target (hidden, see "Signal API inside a guard"). The shim's own
 * calls below must reach libc, so they are routed here by macro; the
 * macro is #undef'd at the end of the shim, before the target's code. */
typedef int (*__afl_sigaction_fn)(int, const struct sigaction *, struct sigaction *);
typedef int (*__afl_sigmask_fn)(int, const sigset_t *, sigset_t *);

__AFL_GCC_NO_COV static int __afl_real_sigaction(int sig, const struct sigaction *act,
                                                 struct sigaction *old) {
    static __afl_sigaction_fn real;
    if (!real) real = (__afl_sigaction_fn)dlsym(RTLD_NEXT, "sigaction");
    if (!real) { errno = ENOSYS; return -1; }
    return real(sig, act, old);
}

/* pthread_sigmask convention: 0 or an errno value. */
__AFL_GCC_NO_COV static int __afl_real_sigmask(int how, const sigset_t *set, sigset_t *old) {
    static __afl_sigmask_fn real;
    if (!real) real = (__afl_sigmask_fn)dlsym(RTLD_NEXT, "pthread_sigmask");
    if (!real) return ENOSYS;
    return real(how, set, old);
}

#define sigaction(sig, act, old) __afl_real_sigaction(sig, act, old)

/* ── Crash signal handler ─────────────────────────────────────────────
 * Uses sigsetjmp/siglongjmp instead of the traditional restore-and-re-raise
 * approach because glibc's abort() resets the handler to SIG_DFL after the
 * first SIGABRT and re-raises — killing the process before the fuzzer can
 * recover.  siglongjmp escapes the signal handler entirely, jumping back to
 * __afl_guarded_call which can then report the crash via its return value.
 *
 * This is needed for crashes from pre-compiled code (libasan, libc) that
 * bypasses the abort() preprocessor override below.  The override covers
 * the target's own source (FFmpeg av_assert0, etc.).                         */

static struct sigaction __afl_old_handlers[8];
/* No SIGPIPE: its default (and Python's SIG_IGN) is not a crash, and a
 * host interpreter writing to a closed pipe must get EPIPE, not a jump. */
static int __afl_guard_signals[] = {
    SIGSEGV, SIGABRT, SIGFPE, SIGBUS, SIGILL, SIGSYS, SIGTRAP,
};
#define __afl_NUM_GUARD_SIGNALS \
    (int)(sizeof(__afl_guard_signals) / sizeof(__afl_guard_signals[0]))

/* The active guard frame of this thread: the jump buffer of the innermost
 * __afl_guarded_call on its stack, or NULL when nothing is guarded.
 *
 * Only valid while that call is on the stack. Jumping anywhere else --
 * one-shot and forkserver children, which never call it, or a host
 * process after the call returned -- resumes a dead frame: SIGFPE
 * surfaced as SIGSEGV, ASAN's SEGV report was lost, and a ctypes host died
 * on its own broken pipe.
 *
 * Per thread: a fault on a worker thread the entry spawned must not jump
 * onto the guarded thread's stack (the host then ran on the worker's OS
 * thread and hung at exit). Per frame: a nested guarded call saves the
 * outer frame and restores it, so a crash after the inner call returned
 * still lands in the outer one (a single global buffer killed the host).
 * Cleared in a fork() child, whose copy of the guarded frame belongs to a
 * copy of the host. */
static __thread sigjmp_buf *volatile __afl_guard_jmp = NULL;
/* Kernel tid of the thread that owns the frame. A vfork() child shares
 * this TLS and stack but not the tid: jumping from it ran the host in the
 * child, on the parent's stack. Reset in a fork() child. */
static __thread pid_t __afl_guard_tid = 0;

__AFL_GCC_NO_COV static int __afl_guard_mine(void) {
    return __afl_guard_tid == (pid_t)syscall(SYS_gettid);
}
static __thread volatile sig_atomic_t __afl_guard_timed = 0;  /* active frame is timed */
/* Last escape result of a nested frame (-sig, exit status, -1 timeout). An
 * entry that hands it back unchanged keeps it unmasked at the outermost
 * frame. Cleared when an outermost run starts. */
static __thread int __afl_guard_nested_rc = 0;
static __thread int __afl_guard_nested_set = 0;
static volatile sig_atomic_t __afl_handlers_live = 0;
static int __afl_guard_index(int sig);
/* A guarded call is in flight, process-wide, and the thread running it.
 * Dispositions and exit() are process-wide; a worker the entry spawned has
 * no frame, so these route its exit() to the owner. Plain stores, not a
 * locked counter (+10 ns per call, ~8%): with guards on several host
 * threads at once, the latest outermost one wins. */
static volatile int __afl_guards_active = 0;
static pthread_t __afl_guard_owner;
/* __AFL_JMP_EXIT | status from a worker's exit(), for the owner. Atomic
 * everywhere: workers write it, the owner (and its handler) take it. */
static volatile sig_atomic_t __afl_exit_pending = 0;
/* A worker claimed an escape. Held from the claim until the frame that
 * took it has popped (or the next outermost entry): clearing pending in the
 * handler re-opened the claim, and a second worker ran the landing again
 * with its own code. */
static volatile int __afl_exit_claimed = 0;
static __thread int __afl_exit_took = 0;   /* this landing took a worker's escape */
/* si_addr of the last guarded crash on this thread; read by
 * __afl_last_fault_addr() (guard-page overread labelling). */
static __thread uintptr_t __afl_guard_fault = 0;

/* Test seam: -D__AFL_TEST_LANDING_HOOK=fn calls fn(code) at the top of
 * the landing, to force a race into its window. Absent: no code. */
#ifdef __AFL_TEST_LANDING_HOOK
void __AFL_TEST_LANDING_HOOK(int code);
#define __afl_test_landing(code) __AFL_TEST_LANDING_HOOK(code)
#else
#define __afl_test_landing(code) ((void)0)
#endif

/* siglongjmp values: a signal number, or one of these escape codes. */
#define __AFL_JMP_EXIT     0x100   /* | (status & 0xFF): exit()/_exit() in the guard */
#define __AFL_JMP_TIMEOUT  0x200   /* the guard's timer expired */

/* What __afl_guarded_call_timeout returns when the budget runs out. -1 is
 * free: guard signals are >= SIGILL (4), so -sig is never -1, and it is
 * the fuzzer's cross-backend timeout sentinel. */
#define __AFL_GUARD_TIMEOUT_RC (-1)

/* Only a hardware fault re-executes into the same fault. Returning from
 * anything else loses the signal: a seccomp SIGSYS (si_code SYS_SECCOMP,
 * > 0) resumed past the trapped syscall and the violation vanished. */
__AFL_GCC_NO_COV static int __afl_is_hw_fault(int sig, const siginfo_t *si) {
    if (!si || si->si_code <= 0) return 0;
    return sig == SIGSEGV || sig == SIGBUS || sig == SIGFPE || sig == SIGILL;
}

/* Alternate signal stack for threads that call __afl_guarded_call. A stack
 * overflow leaves no room to run the handler on the faulting stack, so the
 * kernel killed the whole process -- the fuzzer itself in direct mode.
 * One mapping per guarded thread, never freed (bounded by thread count);
 * an existing alternate stack (ASAN's, the host's) is kept. */
#define __AFL_ALTSTACK_SIZE (64 * 1024)
static __thread int __afl_altstack_ready = 0;

__AFL_GCC_NO_COV static void __afl_install_altstack(void) {
    __afl_altstack_ready = 1;

    stack_t cur;
    if (sigaltstack(NULL, &cur) == 0 && !(cur.ss_flags & SS_DISABLE)) return;

    void *mem = mmap(NULL, __AFL_ALTSTACK_SIZE, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return;
    stack_t ss;
    ss.ss_sp = mem;
    ss.ss_size = __AFL_ALTSTACK_SIZE;
    ss.ss_flags = 0;
    if (sigaltstack(&ss, NULL) != 0) munmap(mem, __AFL_ALTSTACK_SIZE);
}

__AFL_GCC_NO_COV static void __afl_restore_crash_handlers(void) {
    for (int i = 0; i < __afl_NUM_GUARD_SIGNALS; i++)
        sigaction(__afl_guard_signals[i], &__afl_old_handlers[i], NULL);
    __afl_handlers_live = 0;
}

/* ── Crash symbolization (hydration of the crash sidecar) ─────────────
 *
 * __sanitizer_symbolize_pc() is the sanitizer runtime's PC symbolizer. It
 * is NOT async-signal-safe (it may allocate and spawn llvm-symbolizer), so
 * the handler never calls it while a guard frame can catch the signal:
 * it only records {sig, pc, fault addr} in thread-local storage, and
 * __afl_guard_run symbolizes after siglongjmp, in ordinary context.
 * Where nothing can catch the signal (forkserver/one-shot children, which
 * die right after the handler), the handler symbolizes inline under a
 * short alarm(2) so a wedged symbolizer cannot hang the child.
 *
 * Output: one line appended to $__AFL_CRASH_SYM_OUT per crash,
 *   SYM <sig> <pc-hex> <fault-hex> <fn>|<file>|<line>|<module>|<offset>
 * Inlined frames are joined with ';'. The text field is "-" when no
 * sanitizer runtime is linked (the weak symbol is unresolved): the raw PC
 * is still written, and the Python side can resolve it from DWARF.
 * Unset env var = the whole feature is a no-op. */
#ifndef __AFL_CRASH_SYM
#define __AFL_CRASH_SYM 1
#endif

/* Faulting PC out of the ucontext; 0 on an architecture we do not decode.
 * Outside the __AFL_CRASH_SYM gate: the timeout and worker-exit deferral
 * read it to tell which runtime (libc, sanitizer, other DSO) a jump would
 * leave, whether or not crash symbolization is built. */
__AFL_NO_COV static uintptr_t __afl_sym_pc_of(void *uc) {
    if (!uc) return 0;
#if defined(__x86_64__) && defined(REG_RIP)
    return (uintptr_t)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
    return (uintptr_t)((ucontext_t *)uc)->uc_mcontext.pc;
#else
    return 0;
#endif
}

#if __AFL_CRASH_SYM
extern void __sanitizer_symbolize_pc(void *pc, const char *fmt, char *out_buf,
                                     size_t out_buf_size) __attribute__((weak));

/* Self-contained formatters: the cmplog ones live under __AFL_CMPLOG. */
__AFL_NO_COV static char *__afl_sym_put_dec(char *p, int v) {
    /* Magnitude in unsigned arithmetic: -v is undefined for INT_MIN. */
    uint64_t u = (uint64_t)v;
    if (v < 0) { *p++ = '-'; u = 0 - u; }
    char tmp[20]; int n = 0;
    do { tmp[n++] = (char)('0' + u % 10); u /= 10; } while (u);
    while (n) *p++ = tmp[--n];
    return p;
}
__AFL_NO_COV static char *__afl_sym_put_hex(char *p, uint64_t v) {
    static const char hex[] = "0123456789abcdef";
    *p++ = '0'; *p++ = 'x';
    int started = 0;
    for (int sh = 60; sh >= 0; sh -= 4) {
        unsigned d = (unsigned)((v >> sh) & 0xf);
        if (d || started || sh == 0) { *p++ = hex[d]; started = 1; }
    }
    return p;
}
__AFL_NO_COV static void __afl_sym_write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w <= 0) return;
        off += (size_t)w;
    }
}

#define __AFL_SYM_MAX_FRAMES 24
#define __AFL_SYM_ALARM_S 2   /* bound on an inline symbolizer call */
struct __afl_sym_pending {
    int sig;
    uintptr_t pc;
    uintptr_t addr;
    int nframes;
    uintptr_t frames[__AFL_SYM_MAX_FRAMES];   /* frames[0] == pc */
};
static __thread struct __afl_sym_pending __afl_sym_pend;
static __thread int __afl_sym_have = 0;
static __thread int __afl_sym_busy = 0;

/* backtrace() lazily dlopens libgcc_s on first use (malloc, locks): do that
 * once at load, never first inside a signal handler. */
__AFL_GCC_NO_COV __attribute__((constructor)) static void __afl_sym_prime(void) {
    void *tmp[2];
    (void)backtrace(tmp, 2);
}

/* backtrace() reads the frame chain unchecked: a smashed saved rbp faulted
 * it inside the handler, signal blocked, and the kernel killed the process
 * (the fuzzer, in direct mode). The fault signals are unblocked for the
 * unwind and a nested fault jumps back here: the record keeps the pc. */
static __thread sigjmp_buf *volatile __afl_sym_unwind = NULL;

__AFL_NO_COV static int __afl_sym_backtrace(void **bt, int cap) {
    sigset_t faults, old;
    sigemptyset(&faults);
    for (int i = 0; i < __afl_NUM_GUARD_SIGNALS; i++)
        sigaddset(&faults, __afl_guard_signals[i]);
    __afl_real_sigmask(SIG_UNBLOCK, &faults, &old);

    sigjmp_buf jb;
    volatile int n = 0;
    if (sigsetjmp(jb, 0) == 0) {
        __afl_sym_unwind = &jb;
        n = backtrace(bt, cap);
    }
    __afl_sym_unwind = NULL;

    __afl_real_sigmask(SIG_SETMASK, &old, NULL);
    return n;
}

/* Stores the PC and a bounded backtrace. For SIGABRT and friends the
 * faulting PC is inside libc (abort -> pthread_kill), so the PC alone names
 * nothing of the target; the callers do. backtrace() unwinds across the
 * signal trampoline, and we drop everything above the interrupted frame. */
__AFL_NO_COV static void __afl_sym_capture(int sig, siginfo_t *si, void *uc) {
    if (__afl_sym_busy) return;           /* the symbolizer itself faulted */
    /* getenv in a handler: lock-free in glibc, but not AS-safe against a
     * concurrent setenv. Not cached at load: the host sets the variable
     * after dlopen (CrashSymbolSink). */
    const char *out = getenv("__AFL_CRASH_SYM_OUT");
    if (!out || !out[0]) return;
    __afl_sym_pend.sig = sig;
    __afl_sym_pend.pc = __afl_sym_pc_of(uc);
    __afl_sym_pend.addr = si ? (uintptr_t)si->si_addr : 0;
    __afl_sym_pend.nframes = 0;

    void *bt[__AFL_SYM_MAX_FRAMES + 8];
    int n = __afl_sym_backtrace(bt, (int)(sizeof(bt) / sizeof(bt[0])));
    int start = -1;
    for (int i = 0; i < n && __afl_sym_pend.pc; i++)
        if ((uintptr_t)bt[i] == __afl_sym_pend.pc) { start = i; break; }
    if (start < 0) {
        /* PC not found in the unwind (or unknown arch): keep what we have. */
        if (__afl_sym_pend.pc) {
            __afl_sym_pend.frames[0] = __afl_sym_pend.pc;
            __afl_sym_pend.nframes = 1;
        }
    } else {
        for (int i = start; i < n && __afl_sym_pend.nframes < __AFL_SYM_MAX_FRAMES; i++)
            __afl_sym_pend.frames[__afl_sym_pend.nframes++] = (uintptr_t)bt[i];
    }
    __afl_sym_have = 1;
}

/* __AFL_CRASH_SYM_RAW=1: PCs only, no __sanitizer_symbolize_pc. The record
 * then names the crash site for dedup at the cost of a backtrace, not a
 * symbolizer call per crash. Read once. */
__AFL_NO_COV static int __afl_sym_raw(void) {
    static int raw = -1;
    if (raw < 0) {
        const char *v = getenv("__AFL_CRASH_SYM_RAW");
        raw = v && v[0] == '1';
    }
    return raw;
}

/* Unsymbolized frame as "??|??|0|<module>|0x<off>" (the symbolizer's
 * field order): Python skips libc / runtime frames by module. Runs after
 * the guard jump, outside the handler; text stays "-" if dladdr fails. */
__AFL_NO_COV static void __afl_sym_module(char *text, size_t cap, uintptr_t pc) {
    Dl_info info;
    if (!dladdr((void *)pc, &info) || !info.dli_fname || !info.dli_fbase) return;

    static const char head[] = "??|??|0|";
    char *p = text, *end = text + cap - 20;   /* room for "|0x" + 16 hex + NUL */
    for (const char *t = head; *t; t++) *p++ = *t;
    for (const char *t = info.dli_fname; *t && p < end; t++) *p++ = *t;
    *p++ = '|';
    p = __afl_sym_put_hex(p, (uint64_t)(pc - (uintptr_t)info.dli_fbase));
    *p = 0;
}

/* Append the pending record. Plain open/write/close each time: a crash is
 * rare, and holding no fd means a fork child or a stolen fd number cannot
 * corrupt the stream. */
__AFL_NO_COV static void __afl_sym_emit(void) {
    if (!__afl_sym_have) return;
    __afl_sym_have = 0;
    const char *path = getenv("__AFL_CRASH_SYM_OUT");
    if (!path || !path[0]) return;

    char buf[8192];
    char *p = buf;
    *p++ = 'S'; *p++ = 'Y'; *p++ = 'M'; *p++ = ' ';
    p = __afl_sym_put_dec(p, __afl_sym_pend.sig);
    *p++ = ' ';
    p = __afl_sym_put_hex(p, (uint64_t)__afl_sym_pend.pc);
    *p++ = ' ';
    p = __afl_sym_put_hex(p, (uint64_t)__afl_sym_pend.addr);
    *p++ = ' ';

    /* <pc-hex>:<text> entries joined by '@'; text is '-' without a runtime.
     * The runtime symbolizes pc-1 (it assumes a return address), which is
     * right for callers' saved PCs but lands frame 0, the exact faulting
     * PC, on the previous instruction: under clang that is the ASAN check,
     * line 0. So frame 0 passes pc+1 and callers pass pc as-is. */
    int nf = __afl_sym_pend.nframes ? __afl_sym_pend.nframes : 1;
    for (int i = 0; i < nf; i++) {
        uintptr_t pc = __afl_sym_pend.nframes ? __afl_sym_pend.frames[i] : __afl_sym_pend.pc;
        char text[384];
        text[0] = '-'; text[1] = 0;
        if (__sanitizer_symbolize_pc && pc && !__afl_sym_raw()) {
            __afl_sym_busy = 1;
            memset(text, 0, sizeof(text));
            __sanitizer_symbolize_pc((void *)(i ? pc : pc + 1), "%f|%s|%l|%m|%o",
                                     text, sizeof(text));
            __afl_sym_busy = 0;
            text[sizeof(text) - 1] = 0;
            /* Inlined frames come NUL-separated ("leaf|..\0caller|..\0\0"):
             * join them with ';' or only the innermost survives. */
            for (size_t k = 0; k + 2 < sizeof(text); k++)
                if (!text[k] && text[k + 1]) text[k] = ';';
        } else if (pc) {
            __afl_sym_module(text, sizeof(text), pc);
        }
        for (char *q = text; *q; q++)
            if (*q == '\n') *q = ';';
            else if (*q == '@' || *q == ' ') *q = '_';
        if (!text[0]) { text[0] = '-'; text[1] = 0; }
        if (p + 2 * 18 + sizeof(text) + 4 > buf + sizeof(buf) - 2) break;
        if (i) *p++ = '@';
        p = __afl_sym_put_hex(p, (uint64_t)pc);
        *p++ = ':';
        for (const char *t = text; *t; t++) *p++ = *t;
    }
    *p++ = '\n';

    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return;
    __afl_sym_write_all(fd, buf, (size_t)(p - buf));
    close(fd);
}
#else
#define __afl_sym_capture(sig, si, uc) ((void)0)
#define __afl_sym_emit() ((void)0)
#endif

/* What a dying process still owes the fuzzer: cmplog records and
 * counters, and the inline-counter fold. Idempotent (each part drains
 * what it wrote), so the crash handler and the death callback may both
 * run. */
__AFL_GCC_NO_COV static void __afl_crash_flush(void) {
#if __AFL_CMPLOG
    __afl_cmplog_crash_flush();
#endif
    __afl_sancov_fold();
}

/* ── Sanitizer death callback ─────────────────────────────────────────
 * A sanitizer that halts on a report (ASAN's default halt_on_error=1,
 * MSAN/TSAN/UBSAN without recover) prints it and leaves through its
 * runtime's raw exit_group: no destructor, no signal, so neither the
 * crash handler nor the dtors run and the crashing input's buffered
 * cmplog, inline counters and distance tail were lost.
 *
 *   report -> Die() -> user callback (here) -> internal _exit / abort
 *
 * The runtime keeps one user callback: a target registering its own
 * later replaces this one. */
__AFL_GCC_NO_COV static void __afl_san_death(void) {
    __afl_crash_flush();
#if __AFL_DISTANCE_MODE
    __afl_write_distance_tail();
#endif
}

/* ── Swallowed-signal marker ──────────────────────────────────────────
 * A target that installs its own SIGSEGV/SIGABRT/... handler and then
 * exits normally (a crash reporter, an AntiFuzz guard) turns a fault into
 * exit 0 or exit 1: no signal death for the fuzzer to see. The shim keeps
 * its own handler first in line and chains to the target's (see sigaction()
 * below); before chaining it writes this line to stderr, and the runner
 * reads it as a crash whatever the exit code. Async-signal-safe: write(2)
 * of a stack buffer, no stdio. */
#define __AFL_SWALLOW_MARK "__AFL_SHIM_FATAL_SIGNAL: "

__AFL_GCC_NO_COV static void __afl_report_swallowed(int sig) {
    char buf[64];
    char *p = buf;
    for (const char *m = __AFL_SWALLOW_MARK; *m; m++) *p++ = *m;
    char digits[8];
    int n = 0;
    for (unsigned v = (unsigned)sig; v && n < 7; v /= 10) digits[n++] = (char)('0' + v % 10);
    if (!n) digits[n++] = '0';
    while (n) *p++ = digits[--n];
    *p++ = '\n';
    ssize_t r = write(2, buf, (size_t)(p - buf));
    (void)r;
}

/* The target owns a real handler for the signal (not SIG_DFL/SIG_IGN):
 * the one case where a death by the signal can be hidden from the parent. */
__AFL_GCC_NO_COV static int __afl_target_handles(int sig) {
    int i = __afl_guard_index(sig);
    if (i < 0) return 0;
    const struct sigaction *o = &__afl_old_handlers[i];
    if (o->sa_flags & SA_SIGINFO) return o->sa_sigaction != NULL;
    return o->sa_handler != SIG_DFL && o->sa_handler != SIG_IGN;
}

__AFL_GCC_NO_COV static void __afl_crash_handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;   /* unused when crash symbolization is not built */
#if __AFL_CRASH_SYM
    /* The unwind of an earlier crash faulted: back to its capture. */
    sigjmp_buf *unwind = __afl_sym_unwind;
    if (unwind) {
        __afl_sym_unwind = NULL;
        siglongjmp(*unwind, 1);
    }
#endif

    /* Flush before escaping, on every crash (see __afl_cmplog_crash_flush). */
    __afl_crash_flush();
    __afl_sym_capture(sig, si, uc);
    sigjmp_buf *jb = __afl_guard_jmp;
    if (jb && __afl_guard_mine()) {
        __afl_guard_fault = si ? (uintptr_t)si->si_addr : 0;
        /* A tick held by sa_mask fires as siglongjmp unmasks it, before
         * the landing: untimed, it cannot turn this crash into a timeout. */
        __afl_guard_timed = 0;
        siglongjmp(*jb, sig);   /* __afl_guard_run symbolizes after the jump */
    }

#if __AFL_CRASH_SYM
    /* No guard frame: this process dies after the handler. Symbolize now,
     * bounded so a wedged symbolizer cannot turn a crash into a hang. */
    if (__afl_sym_have) {
        /* The previous alarm is put back: this path also runs ahead of a
         * target handler that recovers, whose watchdog it cancelled. */
        unsigned pending = alarm(__AFL_SYM_ALARM_S);
        __afl_sym_emit();
        alarm(pending);
    }
#endif

    /* Not ours to recover: hand the signal back to whoever owned it.
     * A hardware fault re-executes and faults again with its real si_addr;
     * anything else (kill, abort, seccomp) is re-raised and delivered once
     * this handler returns. __afl_guarded_call re-arms later. */
    __afl_health[__AFL_HEALTH_STRAY_SIGNALS]++;
    /* Known false positive: a fault the target's handler recovers from
     * (GC write barrier, JIT guard page) is marked too, and the shim's
     * handlers are off until the next guarded call. Kept: whether the
     * handler recovers is unknown here, and a miss is a blind crash. */
    if (__afl_target_handles(sig)) __afl_report_swallowed(sig);
    __afl_restore_crash_handlers();
    if (__afl_is_hw_fault(sig, si))
        return;
    raise(sig);
}

#define __AFL_TIMEOUT_SIG        (SIGRTMIN + 5)   /* guard tick, see Guard timer */

/* The tick is masked in the handler: one landing in a slow crash path
 * reported the crash as a timeout. A re-arm after a partial displacement
 * finds the shim still installed on some signals; their saved owner is
 * kept, else a stray one was "restored" to the shim and re-raised forever. */
__AFL_GCC_NO_COV static void __afl_install_crash_handlers(void) {
    struct sigaction sa, old;
    sa.sa_sigaction = __afl_crash_handler;
    sigemptyset(&sa.sa_mask);
    sigaddset(&sa.sa_mask, __AFL_TIMEOUT_SIG);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    for (int i = 0; i < __afl_NUM_GUARD_SIGNALS; i++) {
        if (sigaction(__afl_guard_signals[i], &sa, &old) != 0) continue;
        if ((old.sa_flags & SA_SIGINFO) && old.sa_sigaction == __afl_crash_handler) continue;
        __afl_old_handlers[i] = old;
    }
    __afl_handlers_live = 1;
}

/* Called from __afl_shim_health(): a host that installs its own handler
 * after load (Python's signal module, faulthandler) leaves the guard
 * unable to recover -- the host's handler returns, the fault re-executes,
 * forever. Count it and let the next guarded call take the signals back;
 * the host's handler becomes the "previous owner" stray signals go to. */
__AFL_GCC_NO_COV static void __afl_check_crash_handlers(void) {
    if (!__afl_handlers_live) return;
    struct sigaction cur;
    for (int i = 0; i < __afl_NUM_GUARD_SIGNALS; i++) {
        if (sigaction(__afl_guard_signals[i], NULL, &cur) != 0) continue;
        if ((cur.sa_flags & SA_SIGINFO) && cur.sa_sigaction == __afl_crash_handler) continue;
        __afl_health[__AFL_HEALTH_HANDLERS_DISPLACED]++;
        __afl_handlers_live = 0;
        return;
    }
}

/* ── Signal API inside a guard ────────────────────────────────────────
 *
 * Hidden: binds the wrapper and the library objects linked into it, never
 * the host (same pattern as exit()). Outside a guard, all are the real
 * calls.
 *
 *   sigaction / signal  a crash handler the target installs mid-call
 *                       returned into the same fault forever (SIG_IGN:
 *                       the kernel killed the host). Kept as the previous
 *                       owner instead: the guard still catches the crash,
 *                       strays outside it reach the target's handler, and
 *                       the target reads back what it set.
 *   sigprocmask /       a blocked hardware-fault signal is forced to
 *   pthread_sigmask     SIG_DFL by the kernel and killed the host. Guard,
 *                       timer and exit signals stay deliverable on the
 *                       guarded thread; the rest of the mask applies.
 *
 * Not covered: sigset(), bsd_signal(), sysv_signal(), raw syscalls. */
#define __AFL_EXIT_SIG           (SIGRTMIN + 6)   /* worker exit(), see Worker exit() */

__AFL_GCC_NO_COV static int __afl_guard_index(int sig) {
    for (int i = 0; i < __afl_NUM_GUARD_SIGNALS; i++)
        if (__afl_guard_signals[i] == sig) return i;
    return -1;
}

/* The guard's own signals, once their handlers are installed. A target
 * resetting every disposition (daemon init loops) dropped them: SIG_DFL
 * killed the host on the next tick, SIG_IGN ended timeouts for good. */
static int __afl_timeout_handler_live;
static volatile int __afl_exit_handler_live;

__AFL_GCC_NO_COV static int __afl_owns_rt_sig(int sig) {
    if (sig == __AFL_TIMEOUT_SIG) return __afl_timeout_handler_live;
    if (sig == __AFL_EXIT_SIG) return __afl_exit_handler_live;
    return 0;
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV int (sigaction)(int sig, const struct sigaction *act, struct sigaction *old) {
    /* Swallowed: the target reads back the default it expects to replace. */
    if (__afl_owns_rt_sig(sig)) {
        if (old) memset(old, 0, sizeof(*old));
        return 0;
    }

    int i = __afl_guard_index(sig);
    /* Not gated on a guard being active: a one-shot or forkserver child
     * never enters one, and the target's handler then replaced ours, so a
     * fault it swallowed (exit 0 / exit 1) was invisible to the parent.
     * Kept as the previous owner instead; the crash handler reports the
     * signal and chains to it. */
    if (i < 0 || !__afl_handlers_live)
        return __afl_real_sigaction(sig, act, old);

    if (old) *old = __afl_old_handlers[i];
    if (act) __afl_old_handlers[i] = *act;
    return 0;
}

/* glibc's BSD semantics: SA_RESTART, the signal masked in its handler. */
__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void (*(signal)(int sig, void (*handler)(int)))(int) {
    struct sigaction sa, old;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sigaddset(&sa.sa_mask, sig);
    sa.sa_flags = SA_RESTART;
    if ((sigaction)(sig, &sa, &old) < 0) return SIG_ERR;
    return old.sa_handler;
}

/* *set* without the signals a guard needs, when this thread is guarded. */
__AFL_GCC_NO_COV static const sigset_t *__afl_mask_filter(int how, const sigset_t *set,
                                                         sigset_t *tmp) {
    if (!set || how == SIG_UNBLOCK || !__afl_guard_jmp) return set;
    *tmp = *set;
    for (int i = 0; i < __afl_NUM_GUARD_SIGNALS; i++)
        sigdelset(tmp, __afl_guard_signals[i]);
    sigdelset(tmp, __AFL_TIMEOUT_SIG);
    sigdelset(tmp, __AFL_EXIT_SIG);
    return tmp;
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV int pthread_sigmask(int how, const sigset_t *set, sigset_t *old) {
    sigset_t tmp;
    return __afl_real_sigmask(how, __afl_mask_filter(how, set, &tmp), old);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV int sigprocmask(int how, const sigset_t *set, sigset_t *old) {
    int e = pthread_sigmask(how, set, old);
    if (!e) return 0;
    errno = e;
    return -1;
}

/* ── Guard timer ──────────────────────────────────────────────────────
 *
 * A C infinite loop never returns to the host, so the host's own SIGALRM
 * handler (a Python one only sets a flag between bytecodes) cannot end it:
 * direct mode hung forever. A per-thread POSIX timer delivers a real-time
 * signal to the guarded thread only; its handler leaves through the guard.
 *
 * Arming and disarming a one-shot timer per call cost two syscalls,
 * measured +455 ns per call -- about 12% of the cheapest direct-mode
 * execution. Instead the timer ticks periodically at a quarter of the
 * budget and is only reprogrammed when the budget changes; every timed
 * call bumps an epoch, and a tick ends the call once the same epoch has
 * spanned __AFL_TIMEOUT_TICKS more ticks:
 *
 *     call starts      tick 1        tick 2  ...  tick 5
 *     |----------------|- - - -|- - - -|- - - -|- - -X   timeout
 *     ^ epoch e         saw e, 1      2              > 4 -> jump
 *
 * so a hang is cut between the budget and 1.25x it, with no syscall in the
 * steady state. The period is floored at 1 ms (finer budgets round up).
 * Ticks outside a timed frame are ignored. Cost: the guarded thread takes
 * one signal per period while the timer runs; SA_RESTART restarts most
 * syscalls, but sleep()/poll() inside a timed entry can return early with
 * EINTR. One timer per guarded thread, never deleted (bounded). */
#define __AFL_TIMEOUT_TICKS      4
#define __AFL_TIMEOUT_MIN_TICK_US 1000u

static __thread int __afl_timer_state = 0;       /* 0 unset, 1 ready, -1 unavailable */
static __thread timer_t __afl_timer;
static __thread uint64_t __afl_timer_budget_us = 0;  /* budget the period was set for */
static __thread volatile uint64_t __afl_guard_epoch = 0;      /* bumped per timed call */
static __thread uint64_t __afl_tick_epoch = 0;
static __thread uint32_t __afl_tick_count = 0;
static int __afl_timeout_handler_live = 0;

/* Recover-mode ASAN holds its thread-registry lock while printing a report.
 * Jumping out of one left it held: the next thread exit blocked in ASAN's
 * FinishThread forever (fuzzer shutdown hang). A tick during a report
 * defers; the next tick after it ends the call. Weak: NULL without ASAN.
 * Residual: the few instructions between the lock and the report being
 * registered. */
extern int __asan_report_present(void) __attribute__((weak));

/* Same deferral inside the private heap's lock. glibc's own locks (arenas,
 * stdio FILE locks) and a shared sanitizer runtime's (ASAN's allocator) are
 * covered below by pc and FILE-lock ownership, as are other shared libraries'
 * (GLib); not covered: a library or runtime linked statically into the target. A jump from inside them leaves them held. */
#if __AFL_PRIVATE_HEAP
__AFL_GCC_NO_COV static int __afl_ph_held(void);
#else
#define __afl_ph_held() 0
#endif

/* Same deferral inside glibc, even with the private heap: libc's own
 * allocations (asprintf, strdup, iconv) and the heap's foreign-pointer
 * fallbacks take the arena lock. A jump from there left it held, and the
 * host's next malloc waited forever (ffmpeg calibration, 48 h in
 * __lll_lock_wait_private), or found the arena half-updated and aborted.
 *
 *   tick 1..TICKS                 count down the budget
 *   then, pc outside libc         jump
 *   then, pc in libc              defer; retick every FAST_TICK_US so the
 *                                 next exit from libc is caught (a loop
 *                                 99% inside asprintf still leaves it)
 *   pc parked in one syscall      jump after BLOCKED_TICKS: a thread asleep
 *                                 in a futex or read holds no arena lock
 *   LIBC_DEFER_TICKS spent        jump anyway (CPU-bound hang inside libc)
 *
 * Worst case a hang ends ~200 ms after its budget instead of never. */
#define __AFL_TIMEOUT_FAST_TICK_US     50u
#define __AFL_TIMEOUT_LIBC_DEFER_TICKS 4096u  /* ~205 ms at the fast tick */
#define __AFL_TIMEOUT_BLOCKED_TICKS    2000u  /* ~100 ms parked in one syscall */

/* Executable spans of the runtimes a tick defers in; 0/0 = not mapped.
 *   LIBC  glibc (arenas, stdio locks)
 *   VDSO  clock_gettime and friends: ASAN's allocator reads the clock under
 *         its region mutex (release-to-OS interval)
 *   SAN   a shared sanitizer runtime (libasan.so). Its size-class allocator
 *         maps, refills and releases pages (madvise) under a region mutex; a
 *         jump from there leaked it and the next allocation of that class
 *         waited forever (ffmpeg_read ASAN in-process at -t 0.002: 3 of the
 *         first 5 jumps had pc in libasan). Left unmapped when the runtime is
 *         linked into the executable or this object: target code lives there. */
enum { __AFL_RT_LIBC, __AFL_RT_VDSO, __AFL_RT_SAN, __AFL_RT_SPANS };
static uintptr_t __afl_rt_lo_of[__AFL_RT_SPANS];
static uintptr_t __afl_rt_hi_of[__AFL_RT_SPANS];

/* dl_iterate_phdr argument: find the object holding fn, fill span `rt`. */
struct __afl_span {
    uintptr_t fn;
    int rt;
};
static __thread int __afl_tick_fast;          /* period is FAST_TICK_US */
static __thread uint32_t __afl_tick_deferred; /* libc deferrals this call */
static __thread uint32_t __afl_tick_parked;   /* consecutive same-syscall ticks */
static __thread uintptr_t __afl_tick_pc;      /* pc of the previous deferral */

/* dl_iterate_phdr callback: union of the executable PT_LOADs of the object
 * holding span->fn. Returns 1 to stop the walk. */
__AFL_GCC_NO_COV static int __afl_libc_phdr(struct dl_phdr_info *info, size_t size, void *arg) {
    (void)size;
    struct __afl_span *span = arg;
    uintptr_t addr = span->fn, lo = UINTPTR_MAX, hi = 0;
    int owns = 0;

    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD || !(ph->p_flags & PF_X)) continue;

        uintptr_t s = info->dlpi_addr + ph->p_vaddr, e = s + ph->p_memsz;
        if (addr >= s && addr < e) owns = 1;
        if (s < lo) lo = s;
        if (e > hi) hi = e;
    }
    if (!owns) return 0;

    /* The executable (empty name) or this object: target code lives there. */
    uintptr_t self = (uintptr_t)&__afl_libc_phdr;
    if (span->rt == __AFL_RT_SAN && (!info->dlpi_name[0] || (self >= lo && self < hi)))
        return 1;

    __afl_rt_lo_of[span->rt] = lo;
    __afl_rt_hi_of[span->rt] = hi;
    return 1;
}

/* Every other shared object mapped at timer setup (GLib, ld.so, libstdc++)
 * is a runtime too: GLib's own locks (signal, type, param-spec pool) leaked
 * the same way, and every later call blocked on them (gstreamer_read on
 * system GStreamer: param-spec pool mutex). Not the executable or this
 * object: target code lives there. Objects dlopened later are not mapped. */
#define __AFL_RT_MAX_LIBS 256u
static uintptr_t __afl_lib_lo[__AFL_RT_MAX_LIBS];
static uintptr_t __afl_lib_hi[__AFL_RT_MAX_LIBS];
static unsigned __afl_n_libs;

/* dl_iterate_phdr callback: append the executable span of each shared object. */
__AFL_GCC_NO_COV static int __afl_lib_phdr(struct dl_phdr_info *info, size_t size, void *arg) {
    (void)size;
    (void)arg;
    if (!info->dlpi_name[0] || __afl_n_libs >= __AFL_RT_MAX_LIBS) return 0;

    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD || !(ph->p_flags & PF_X)) continue;

        uintptr_t s = info->dlpi_addr + ph->p_vaddr, e = s + ph->p_memsz;
        if (s < lo) lo = s;
        if (e > hi) hi = e;
    }

    uintptr_t self = (uintptr_t)&__afl_lib_phdr;
    if (hi <= lo || (self >= lo && self < hi)) return 0;
    __afl_lib_lo[__afl_n_libs] = lo;
    __afl_lib_hi[__afl_n_libs] = hi;
    __afl_n_libs++;
    return 0;
}

__AFL_GCC_NO_COV static void __afl_map_lib_spans(void) {
    __afl_n_libs = 0;
    dl_iterate_phdr(__afl_lib_phdr, NULL);
}

/* Located once, outside signal context. gnu_get_libc_version: defined only
 * by glibc, never interposed (malloc may be, e.g. by an LD_PRELOAD shim).
 * __asan_report_present: defined only by the ASAN runtime (weak, above). */
__AFL_GCC_NO_COV static void __afl_map_libc_range(void) {
    struct __afl_span spans[__AFL_RT_SPANS] = {
#ifdef __GLIBC__
        [__AFL_RT_LIBC] = {(uintptr_t)&gnu_get_libc_version, __AFL_RT_LIBC},
#endif
        [__AFL_RT_VDSO] = {(uintptr_t)getauxval(AT_SYSINFO_EHDR), __AFL_RT_VDSO},
        [__AFL_RT_SAN]  = {(uintptr_t)&__asan_report_present, __AFL_RT_SAN},
    };

    for (int i = 0; i < __AFL_RT_SPANS; i++) {
        if (!spans[i].fn) continue;   /* no vDSO, no ASAN, or not glibc */
        dl_iterate_phdr(__afl_libc_phdr, &spans[i]);
    }
    __afl_map_lib_spans();
}

/* Start of the runtime span holding pc; 0 = target code. */
__AFL_GCC_NO_COV static uintptr_t __afl_rt_lo(uintptr_t pc) {
    for (int i = 0; i < __AFL_RT_SPANS; i++) {
        uintptr_t lo = __afl_rt_lo_of[i];
        if (pc - lo < __afl_rt_hi_of[i] - lo) return lo;
    }
    for (unsigned i = 0; i < __afl_n_libs; i++) {
        uintptr_t lo = __afl_lib_lo[i];
        if (pc - lo < __afl_lib_hi[i] - lo) return lo;
    }
    return 0;
}

/* pc sits on, or just past, a syscall instruction: the kernel rewinds pc
 * onto it to restart an interrupted wait. Text bytes, always readable. */
__AFL_GCC_NO_COV static int __afl_at_syscall(uintptr_t pc, uintptr_t lo) {
#if defined(__x86_64__)
    const uint8_t *p = (const uint8_t *)pc;   /* syscall = 0f 05 */
    if (p[0] == 0x0f && p[1] == 0x05) return 1;
    return pc - 2 >= lo && p[-2] == 0x0f && p[-1] == 0x05;
#elif defined(__aarch64__)
    const uint32_t *p = (const uint32_t *)pc; /* svc #0 = d4000001 */
    if (p[0] == 0xd4000001u) return 1;
    return pc - 4 >= lo && p[-1] == 0xd4000001u;
#else
    (void)pc;
    (void)lo;
    return 0;
#endif
}

__AFL_GCC_NO_COV static void __afl_timer_period(uint64_t tick_us) {
    struct itimerspec its;
    its.it_value.tv_sec = (time_t)(tick_us / 1000000u);
    its.it_value.tv_nsec = (long)(tick_us % 1000000u) * 1000;
    its.it_interval = its.it_value;
    timer_settime(__afl_timer, 0, &its, NULL);
}

__AFL_GCC_NO_COV static uint64_t __afl_tick_of(uint64_t budget_us) {
    uint64_t tick = budget_us / __AFL_TIMEOUT_TICKS;
    return tick < __AFL_TIMEOUT_MIN_TICK_US ? __AFL_TIMEOUT_MIN_TICK_US : tick;
}

/* Back to the budget's period: the fast tick must not outlive the call. */
__AFL_GCC_NO_COV static void __afl_tick_slow(void) {
    if (!__afl_tick_fast) return;
    __afl_tick_fast = 0;
    __afl_timer_period(__afl_tick_of(__afl_timer_budget_us));
}

/* 1 while a jump from pc could leave a glibc or sanitizer lock held (see
 * above). */
__AFL_GCC_NO_COV static int __afl_libc_defer(uintptr_t pc) {
    uintptr_t lo = __afl_rt_lo(pc);
    if (!lo) return 0;
    if (++__afl_tick_deferred > __AFL_TIMEOUT_LIBC_DEFER_TICKS) return 0;

    int parked = pc == __afl_tick_pc && __afl_at_syscall(pc, lo);
    __afl_tick_parked = parked ? __afl_tick_parked + 1 : 0;
    __afl_tick_pc = pc;
    if (__afl_tick_parked >= __AFL_TIMEOUT_BLOCKED_TICKS) return 0;

    if (!__afl_tick_fast) {
        __afl_tick_fast = 1;
        __afl_timer_period(__AFL_TIMEOUT_FAST_TICK_US);
    }
    return 1;
}

/* A stdio FILE lock held by the guarded thread (flockfile, or a flush blocked
 * in write) defers the jump wherever the pc is: a jump left it held, and the
 * next thread to use that FILE waited forever. The budget's own period keeps
 * ticking (the wait is for an unlock, not a libc exit); after STDIO_DEFER_US
 * the tick jumps anyway (a lock never released). glibc only: open FILEs are
 * linked from _IO_list_all through _chain; a FILE's _lock is _IO_lock_t,
 * whose owner is THREAD_SELF == pthread_self() (layout stable since 2.2.5). */
#define __AFL_TIMEOUT_STDIO_DEFER_US 1000000u
static __thread uint32_t __afl_tick_stdio;    /* stdio deferrals this call */

#ifdef __GLIBC__
extern FILE *_IO_list_all;
struct __afl_io_lock {
    int lock;
    int cnt;
    void *owner;
};
#define __AFL_IO_USER_LOCK  0x8000   /* _IO_USER_LOCK: the FILE has no lock */
#define __AFL_MAX_OPEN_FILES 4096    /* walk bound: a torn _chain cannot loop */

/* 1 when this thread owns some open FILE's lock. Read-only walk. */
__AFL_GCC_NO_COV static int __afl_stdio_held(void) {
    void *self = (void *)pthread_self();
    FILE *f = _IO_list_all;
    for (int n = 0; f && n < __AFL_MAX_OPEN_FILES; f = f->_chain, n++) {
        if (f->_flags & __AFL_IO_USER_LOCK || !f->_lock) continue;
        if (((struct __afl_io_lock *)f->_lock)->owner == self) return 1;
    }
    return 0;
}
#else
#define __afl_stdio_held() 0
#endif

/* 1 while a jump would leave a FILE lock held (see above). */
__AFL_GCC_NO_COV static int __afl_stdio_defer(void) {
    if (!__afl_stdio_held()) return 0;

    uint64_t period = __afl_tick_of(__afl_timer_budget_us);
    uint64_t cap = __AFL_TIMEOUT_STDIO_DEFER_US / period;
    if (++__afl_tick_stdio > (cap ? cap : 1)) return 0;

    __afl_tick_slow();   /* a libc deferral may have sped the tick */
    return 1;
}

__AFL_GCC_NO_COV static void __afl_timeout_handler(int sig, siginfo_t *si, void *uc) {
    (void)sig;
    sigjmp_buf *jb = __afl_guard_jmp;
    if (!jb || !__afl_guard_timed || !si || si->si_code != SI_TIMER) return;

    if (__afl_tick_epoch != __afl_guard_epoch) {
        __afl_tick_epoch = __afl_guard_epoch;
        __afl_tick_count = 0;
        __afl_tick_deferred = 0;
        __afl_tick_parked = 0;
        __afl_tick_pc = 0;
        __afl_tick_stdio = 0;
    }
    if (++__afl_tick_count <= __AFL_TIMEOUT_TICKS) return;
    if (__asan_report_present && __asan_report_present()) return;
    if (__afl_ph_held()) return;
    if (__afl_stdio_defer()) return;
    if (__afl_libc_defer(__afl_sym_pc_of(uc))) return;

    __afl_tick_slow();
    siglongjmp(*jb, __AFL_JMP_TIMEOUT);
}

__AFL_GCC_NO_COV static int __afl_install_timeout_handler(void) {
    struct sigaction sa;
    sa.sa_sigaction = __afl_timeout_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
    if (sigaction(__AFL_TIMEOUT_SIG, &sa, NULL) != 0) return 0;
    __afl_timeout_handler_live = 1;
    return 1;
}

__AFL_GCC_NO_COV static int __afl_timer_ready(void) {
    if (__afl_timer_state) return __afl_timer_state > 0;
    __afl_timer_state = -1;
    if (!__afl_rt_hi_of[__AFL_RT_LIBC]) __afl_map_libc_range();

    if (!__afl_timeout_handler_live && !__afl_install_timeout_handler()) return 0;

    struct sigevent sev;
    memset(&sev, 0, sizeof(sev));
    sev.sigev_notify = SIGEV_THREAD_ID;
    sev.sigev_signo = __AFL_TIMEOUT_SIG;
    sev._sigev_un._tid = (pid_t)syscall(SYS_gettid);
    if (timer_create(CLOCK_MONOTONIC, &sev, &__afl_timer) != 0) return 0;
    __afl_timer_state = 1;
    return 1;
}

/* Reprogram the periodic tick for a new budget; a no-op when unchanged. */
__AFL_GCC_NO_COV static void __afl_timer_budget(uint64_t budget_us) {
    if (budget_us == __afl_timer_budget_us) return;
    __afl_timer_budget_us = budget_us;
    __afl_tick_fast = 0;
    __afl_timer_period(__afl_tick_of(budget_us));
}

/* ── Private heap (-D__AFL_PRIVATE_HEAP=1) ────────────────────────────
 *
 * In direct_lite the target shares the fuzzer's process, so its heap is the
 * fuzzer's heap. A use-after-free or an overflow in the target poisons
 * glibc's tcache/top chunk, and the fuzzer dies on its next malloc, outside
 * any guard. The signal guard cannot undo that.
 *
 * This block gives the target its own allocator. malloc & co. are defined
 * here with hidden visibility, so every call in this module (wrapper plus the
 * library objects linked into it) binds here and the host keeps libc's.
 *
 *   host malloc ──► libc heap                     (never touched by target)
 *   target malloc ─► class regions, 16 B .. 1 MiB (one 128 MiB span each)
 *                    + mmap'd blocks above 1 MiB
 *
 * Slot state, free stacks and call stamps live in a side table, not next to
 * the data: an overflow or a write through a dangling pointer cannot corrupt
 * the allocator. A double or invalid free is detected from the side table and
 * raised as SIGABRT inside the guard, as glibc would have.
 *
 * After a crash, exit or timeout the guard frees everything that call's
 * thread allocated in it, so an abandoned input does not leak. State owned
 * by earlier calls, or by other threads, survives.
 *
 * Limits: pointers cross the libc boundary only as foreign ones (strdup'd
 * memory is freed through libc), but libc functions that realloc/free a
 * caller buffer (getline) cannot take a private pointer. Alignments above
 * 4 KiB are refused. Sanitizer builds have their own allocator: refused. */
#if __AFL_PRIVATE_HEAP

#ifdef __has_feature
#  if __has_feature(address_sanitizer) || __has_feature(memory_sanitizer) || \
      __has_feature(thread_sanitizer)
#    error "__AFL_PRIVATE_HEAP replaces malloc; sanitizer builds already have their own allocator"
#  endif
#endif

#include <malloc.h>
#include <sched.h>

#define __AFL_PH_MIN_SHIFT    4                 /* 16 B smallest slot */
#define __AFL_PH_MAX_SHIFT    20                /* 1 MiB largest slot */
#define __AFL_PH_CLASSES      (__AFL_PH_MAX_SHIFT - __AFL_PH_MIN_SHIFT + 1)
#define __AFL_PH_REGION_SHIFT 27                /* 128 MiB of address space per class */
#define __AFL_PH_REGION       ((size_t)1 << __AFL_PH_REGION_SHIFT)
#define __AFL_PH_MAX_SLOT     ((size_t)1 << __AFL_PH_MAX_SHIFT)
#define __AFL_PH_PAGE         4096u
#define __AFL_PH_BIG_SHIFT    12
#define __AFL_PH_BIG_SLOTS    (1u << __AFL_PH_BIG_SHIFT)
#define __AFL_PH_TOMB         ((void *)1)
#define __AFL_PH_TOMB_FRACTION 4                /* compact past BIG_SLOTS / 4 tombs */
#define __AFL_PH_HASH         0x9E3779B97F4A7C15ULL
#define __AFL_PH_ABORT_RC     134
#define __AFL_PH_META_BYTES   13                /* state 1 + stamp 8 + stack 4 per slot */
#define __AFL_PH_STALE_SLOTS  64                /* freed big blocks remembered (power of 2) */
#define __AFL_PH_DOUBLE_FREE  "free(): double free detected (private heap)\n"

/* Marker for the host: bound by InProcessRunner. Absent => the target shares
 * the host's glibc heap, and an abort() inside malloc/free leaves an arena
 * lock held that the guard's siglongjmp cannot release (every later host
 * malloc/malloc_trim then deadlocks). */
__attribute__((visibility("default"), used))
int __afl_private_heap_active(void) { return 1; }

enum { __AFL_PH_NEVER, __AFL_PH_LIVE, __AFL_PH_FREED };
enum { __AFL_PH_COLD, __AFL_PH_READY, __AFL_PH_OFF };

typedef struct {
    uint8_t *state;
    uint64_t *stamp;      /* guard call that allocated the slot; 64-bit: no wrap */
    uint32_t *stack;      /* freed slot indices, reused LIFO */
    uint32_t nfresh, nstack, nslots;
} __afl_ph_cls;

typedef struct { void *p; size_t len; uint64_t stamp; } __afl_ph_big;

static struct {
    char *base;
    __afl_ph_cls cls[__AFL_PH_CLASSES];
    __afl_ph_big big[__AFL_PH_BIG_SLOTS];
    unsigned big_used, big_tombs;         /* non-NULL slots; TOMB slots */
    void *stale[__AFL_PH_STALE_SLOTS];    /* ring of freed big blocks */
    unsigned stale_next;
    uint64_t calls;
    volatile uintptr_t lock;              /* holder's __afl_ph_token(), 0 free */
    int mode;
} __afl_ph;

/* Per thread: the stamp of this thread's innermost guard call (0 outside).
 * A process-global stamp let one thread's crash free another's slots. */
static __thread uint64_t __afl_ph_stamp;

static void *(*__afl_ph_rmalloc)(size_t);
static void *(*__afl_ph_rrealloc)(void *, size_t);
static void (*__afl_ph_rfree)(void *);
static int (*__afl_ph_rmemalign)(void **, size_t, size_t);
static size_t (*__afl_ph_rusable)(void *);
static __thread int __afl_ph_resolving;

/* Unique per live thread, never 0: the lock records its holder. The TCB
 * address: no __tls_get_addr call on the malloc path. */
__AFL_GCC_NO_COV static uintptr_t __afl_ph_token(void) { return (uintptr_t)__builtin_thread_pointer(); }

__AFL_GCC_NO_COV static void __afl_ph_lock(void) {
    uintptr_t me = __afl_ph_token(), idle = 0;
    while (!__atomic_compare_exchange_n(&__afl_ph.lock, &idle, me, 0,
                                        __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        idle = 0;
        sched_yield();
    }
}

__AFL_GCC_NO_COV static void __afl_ph_unlock(void) {
    __atomic_store_n(&__afl_ph.lock, 0, __ATOMIC_RELEASE);
}

/* The guard tick defers while this thread holds the lock. */
__AFL_GCC_NO_COV static int __afl_ph_held(void) {
    return __atomic_load_n(&__afl_ph.lock, __ATOMIC_RELAXED) == __afl_ph_token();
}

/* Reserve all class spans and side tables in one lazily committed mapping. */
__AFL_GCC_NO_COV static int __afl_ph_init(void) {
    if (__afl_ph.mode != __AFL_PH_COLD) return __afl_ph.mode == __AFL_PH_READY;
    __afl_ph_lock();
    if (__afl_ph.mode != __AFL_PH_COLD) {
        __afl_ph_unlock();
        return __afl_ph.mode == __AFL_PH_READY;
    }

    size_t data = (size_t)__AFL_PH_CLASSES * __AFL_PH_REGION, meta = 0;
    for (int c = 0; c < __AFL_PH_CLASSES; c++)
        meta += (__AFL_PH_REGION >> (c + __AFL_PH_MIN_SHIFT)) * __AFL_PH_META_BYTES;

    char *m = mmap(NULL, data + __AFL_PH_REGION + meta, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        __afl_ph.mode = __AFL_PH_OFF;
        __afl_ph_unlock();
        return 0;
    }

    /* Slots are size-aligned only if the span is region-aligned. */
    __afl_ph.base = (char *)(((uintptr_t)m + __AFL_PH_REGION - 1) & ~(uintptr_t)(__AFL_PH_REGION - 1));
    char *cur = m + data + __AFL_PH_REGION;
    for (int c = 0; c < __AFL_PH_CLASSES; c++) {
        __afl_ph_cls *k = &__afl_ph.cls[c];
        size_t n = __AFL_PH_REGION >> (c + __AFL_PH_MIN_SHIFT);
        k->nslots = (uint32_t)n;
        k->state = (uint8_t *)cur;
        cur += n;
        k->stamp = (uint64_t *)cur;
        cur += n * sizeof(uint64_t);
        k->stack = (uint32_t *)cur;
        cur += n * sizeof(uint32_t);
    }
    __afl_ph.mode = __AFL_PH_READY;
    __afl_ph_unlock();
    return 1;
}

/* libc's own entry points, for memory this heap does not own. */
__AFL_GCC_NO_COV static int __afl_ph_resolve(void) {
    if (__afl_ph_rmalloc) return 1;
    if (__afl_ph_resolving) return 0;      /* dlsym allocating while we resolve */
    __afl_ph_resolving = 1;
    __afl_ph_rfree = (void (*)(void *))dlsym(RTLD_NEXT, "free");
    __afl_ph_rrealloc = (void *(*)(void *, size_t))dlsym(RTLD_NEXT, "realloc");
    __afl_ph_rmemalign = (int (*)(void **, size_t, size_t))dlsym(RTLD_NEXT, "posix_memalign");
    __afl_ph_rusable = (size_t (*)(void *))dlsym(RTLD_NEXT, "malloc_usable_size");
    __afl_ph_rmalloc = (void *(*)(size_t))dlsym(RTLD_NEXT, "malloc");
    __afl_ph_resolving = 0;
    return __afl_ph_rmalloc != NULL;
}

__AFL_GCC_NO_COV static void *__afl_ph_libc(size_t n, size_t align) {
    void *p = NULL;
    if (!__afl_ph_resolve()) {
        errno = ENOMEM;
        return NULL;
    }
    if (align <= 16) return __afl_ph_rmalloc(n);
    return __afl_ph_rmemalign(&p, align, n) ? NULL : p;
}

/* Raise SIGABRT from the allocator itself: the abort() macro below is a no-op. */
__AFL_GCC_NO_COV static void __afl_ph_die(const char *msg) {
    ssize_t w = write(STDERR_FILENO, msg, strlen(msg));
    (void)w;
    raise(SIGABRT);
    syscall(SYS_exit_group, __AFL_PH_ABORT_RC);
}

/* ── Foreign pointers: refuse what glibc would abort on under its lock ──
 * A free or realloc of a pointer the heap does not own (a host chunk, a
 * wild or already-freed pointer) goes on to glibc. For a chunk in the main
 * brk heap glibc's non-tcache, non-fastbin path takes the arena lock and
 * only then checks the neighbours ("double free or corruption (!prev)",
 * "(out)", "(top)"): the abort() leaves the lock held, the guard's
 * siglongjmp cannot release it, and once the process has a second thread
 * the host's next malloc waits forever (fuzzgoat direct_lite, 1 in 33 runs).
 *
 * The same checks, made here without the lock, end in __afl_ph_die: the
 * identical SIGABRT, raised where the guard can recover. A pointer glibc
 * accepts passes: an in-use chunk is followed by a header whose prev_inuse
 * bit is set and that lies inside the heap. Pointers outside [heap] (mmapped
 * chunks abort without the lock; thread arenas) are forwarded unchanged.
 * Chunk: size field at p-8, flags in the low 3 bits (1 prev_inuse, 2 mmapped). */
static uintptr_t __afl_ph_heap_lo;       /* start of [heap]; 0 = unknown, no check */

/* Read once from /proc/self/maps: no malloc, no stdio, and no str*() (the
 * shim overrides the compare family: this would log as target compares). */
__AFL_GCC_NO_COV static void __afl_ph_find_heap(void) {
    static const char tag[] = "[heap]";
    char buf[16384];
    int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    size_t have = 0;
    for (;;) {
        ssize_t r = read(fd, buf + have, sizeof(buf) - have);
        if (r <= 0) break;
        have += (size_t)r;
        size_t start = 0;
        for (size_t i = 0; i < have; i++) {
            if (buf[i] != '\n') continue;
            if (i - start >= sizeof(tag) - 1) {
                size_t k = 0;
                while (k < sizeof(tag) - 1 && buf[i - (sizeof(tag) - 1) + k] == tag[k]) k++;
                if (k == sizeof(tag) - 1) {          /* line ends in "[heap]" */
                    uintptr_t v = 0;
                    for (size_t j = start; j < i && buf[j] != '-'; j++) {
                        char c = buf[j];
                        v = (v << 4) | (uintptr_t)(c <= '9' ? c - '0' : c - 'a' + 10);
                    }
                    __afl_ph_heap_lo = v;
                    close(fd);
                    return;
                }
            }
            start = i + 1;
        }
        have -= start;                       /* keep the partial last line */
        for (size_t i = 0; i < have; i++) buf[i] = buf[start + i];
        if (have == sizeof(buf)) have = 0;   /* a line longer than the buffer */
    }
    close(fd);
}

__AFL_GCC_NO_COV static const char *__afl_ph_foreign_err(const void *vp) {
    static int looked;
    if (!looked) {
        looked = 1;
        __afl_ph_find_heap();
    }
    uintptr_t p = (uintptr_t)vp, lo = __afl_ph_heap_lo;
    if (!lo || p < lo + 16) return NULL;
    uintptr_t hi = (uintptr_t)sbrk(0);
    if (p >= hi) return NULL;

    size_t hdr = *(const size_t *)(p - 8);
    if (hdr & 2) return NULL;                       /* mmapped: no arena lock */
    size_t sz = hdr & ~(size_t)7;
    if ((p & 15) || sz < 32 || (sz & 15) || sz > hi - (p - 16))
        return "free(): invalid pointer (private heap guard)\n";
    uintptr_t next = p - 16 + sz;
    if (next + 16 > hi)                             /* past the top chunk, or the top */
        return "double free or corruption (out) (private heap guard)\n";
    if (!(*(const size_t *)(next + 8) & 1))         /* neighbour says this chunk is free */
        return "double free or corruption (!prev) (private heap guard)\n";
    return NULL;
}

__AFL_GCC_NO_COV static int __afl_ph_in(const void *p) {
    if (__afl_ph.mode != __AFL_PH_READY) return 0;
    return (const char *)p >= __afl_ph.base &&
           (size_t)((const char *)p - __afl_ph.base) < (size_t)__AFL_PH_CLASSES * __AFL_PH_REGION;
}

__AFL_GCC_NO_COV static unsigned __afl_ph_slot_of(size_t need) {
    unsigned shift = need <= 1 ? 0 : 64 - (unsigned)__builtin_clzll(need - 1);
    return shift < __AFL_PH_MIN_SHIFT ? __AFL_PH_MIN_SHIFT : shift;
}

/* Pop a freed slot or carve a fresh one. The slot is stamped last, so a
 * longjmp in between loses the slot instead of duplicating it. */
__AFL_GCC_NO_COV static void *__afl_ph_take(unsigned c) {
    __afl_ph_cls *k = &__afl_ph.cls[c];
    uint32_t i;
    if (k->nstack) i = k->stack[--k->nstack];
    else if (k->nfresh < k->nslots) i = k->nfresh++;
    else return NULL;
    k->stamp[i] = __afl_ph_stamp;
    k->state[i] = __AFL_PH_LIVE;
    return __afl_ph.base + ((size_t)c << __AFL_PH_REGION_SHIFT) + ((size_t)i << (c + __AFL_PH_MIN_SHIFT));
}

/* Class and index of p; an error message unless p starts a live slot. */
__AFL_GCC_NO_COV static const char *__afl_ph_slot(const void *p, __afl_ph_cls **kp, uint32_t *ip) {
    size_t off = (size_t)((const char *)p - __afl_ph.base);
    unsigned c = (unsigned)(off >> __AFL_PH_REGION_SHIFT);
    size_t in = off & (__AFL_PH_REGION - 1);
    if (in & (((size_t)1 << (c + __AFL_PH_MIN_SHIFT)) - 1)) return "free(): invalid pointer (private heap)\n";

    __afl_ph_cls *k = &__afl_ph.cls[c];
    uint32_t i = (uint32_t)(in >> (c + __AFL_PH_MIN_SHIFT));
    if (k->state[i] == __AFL_PH_FREED) return __AFL_PH_DOUBLE_FREE;
    if (k->state[i] != __AFL_PH_LIVE) return "free(): invalid pointer (private heap)\n";
    *kp = k;
    *ip = i;
    return NULL;
}

/* Returns an error message, NULL when the slot was freed. State is written
 * before the push, so a longjmp in between leaks the slot, never duplicates it. */
__AFL_GCC_NO_COV static const char *__afl_ph_put(const void *p) {
    __afl_ph_cls *k;
    uint32_t i;
    const char *err = __afl_ph_slot(p, &k, &i);
    if (err) return err;
    k->state[i] = __AFL_PH_FREED;
    k->stack[k->nstack++] = i;
    return NULL;
}

__AFL_GCC_NO_COV static size_t __afl_ph_size_of(const void *p) {
    size_t off = (size_t)((const char *)p - __afl_ph.base);
    return (size_t)1 << ((off >> __AFL_PH_REGION_SHIFT) + __AFL_PH_MIN_SHIFT);
}

/* Blocks above the largest class: own mapping, tracked in an open-addressing table. */
__AFL_GCC_NO_COV static unsigned __afl_ph_home(const void *p) {
    return (unsigned)(((uint64_t)(uintptr_t)p >> 12) * __AFL_PH_HASH >> (64 - __AFL_PH_BIG_SHIFT));
}

__AFL_GCC_NO_COV static int __afl_ph_big_find(const void *p) {
    unsigned h = __afl_ph_home(p);
    for (unsigned n = 0; n < __AFL_PH_BIG_SLOTS; n++) {
        unsigned i = (h + n) & (__AFL_PH_BIG_SLOTS - 1);
        if (__afl_ph.big[i].p == p) return (int)i;
        if (!__afl_ph.big[i].p) return -1;
    }
    return -1;
}

/* Insertion slot for p: its first TOMB or NULL. One NULL is always kept,
 * for __afl_ph_big_compact to start from; -1 when none is left. */
__AFL_GCC_NO_COV static int __afl_ph_big_slot(const void *p) {
    unsigned h = __afl_ph_home(p);
    for (unsigned n = 0; n < __AFL_PH_BIG_SLOTS; n++) {
        unsigned i = (h + n) & (__AFL_PH_BIG_SLOTS - 1);
        if (__afl_ph.big[i].p == __AFL_PH_TOMB) return (int)i;
        if (!__afl_ph.big[i].p) return __afl_ph.big_used + 1 < __AFL_PH_BIG_SLOTS ? (int)i : -1;
    }
    return -1;
}

/* Rehash in place, dropping tombs: they never revert to NULL, so misses
 * (every foreign free) probed ever longer runs. The scan starts past a
 * NULL, so no probe run wraps over it: each entry lands at or before its
 * old slot, and no later move breaks the path to an earlier one. */
__AFL_GCC_NO_COV static void __afl_ph_big_compact(void) {
    unsigned s = 0;
    while (s < __AFL_PH_BIG_SLOTS && __afl_ph.big[s].p) s++;
    if (s == __AFL_PH_BIG_SLOTS) return;

    for (unsigned n = 1; n < __AFL_PH_BIG_SLOTS; n++) {
        __afl_ph_big *e = &__afl_ph.big[(s + n) & (__AFL_PH_BIG_SLOTS - 1)];
        if (!e->p) continue;
        __afl_ph_big v = *e;
        e->p = NULL;
        if (v.p == __AFL_PH_TOMB) continue;

        unsigned h = __afl_ph_home(v.p);
        while (__afl_ph.big[h].p) h = (h + 1) & (__AFL_PH_BIG_SLOTS - 1);
        __afl_ph.big[h] = v;
    }
    __afl_ph.big_used -= __afl_ph.big_tombs;
    __afl_ph.big_tombs = 0;
}

/* Tombs keep probe runs intact; compacted once they pass 1/TOMB_FRACTION. */
__AFL_GCC_NO_COV static void __afl_ph_big_bury(unsigned i) {
    __afl_ph.big[i].p = __AFL_PH_TOMB;
    __afl_ph.big_tombs++;
}

/* A freed big block's address died with its tomb, so a second free went on
 * to glibc over unmapped memory. Remembered here, bounded to the last
 * STALE_SLOTS frees. Caller holds the lock. */
__AFL_GCC_NO_COV static void __afl_ph_big_forget(void *p) {
    __afl_ph.stale[__afl_ph.stale_next++ & (__AFL_PH_STALE_SLOTS - 1)] = p;
}

/* 1 when p is a big block this heap freed and nothing mapped since: a double
 * free. libc chunks start 16 B into their mapping and skip the scan; a
 * page-aligned one (memalign) at a reused address is mapped and passes. */
__AFL_GCC_NO_COV static int __afl_ph_big_stale(const void *p) {
    if ((uintptr_t)p & (__AFL_PH_PAGE - 1)) return 0;
    int hit = 0;
    __afl_ph_lock();
    for (unsigned i = 0; i < __AFL_PH_STALE_SLOTS && !hit; i++) hit = __afl_ph.stale[i] == p;
    __afl_ph_unlock();
    unsigned char resident;
    return hit && mincore((void *)p, 1, &resident) != 0 && errno == ENOMEM;
}

__AFL_GCC_NO_COV static void __afl_ph_big_tidy(void) {
    if (__afl_ph.big_tombs > __AFL_PH_BIG_SLOTS / __AFL_PH_TOMB_FRACTION) __afl_ph_big_compact();
}

__AFL_GCC_NO_COV static void *__afl_ph_big_new(size_t n) {
    if (n > SIZE_MAX - 2 * __AFL_PH_PAGE) {
        errno = ENOMEM;
        return NULL;
    }
    size_t len = (n + __AFL_PH_PAGE - 1) & ~(size_t)(__AFL_PH_PAGE - 1);

    /* Mapped under the lock, which the tick defers on: a jump between the
     * mmap and the insert leaked a mapping no table tracked. */
    __afl_ph_lock();
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        __afl_ph_unlock();
        errno = ENOMEM;
        return NULL;
    }

    int i = __afl_ph_big_slot(p);
    if (i < 0 && __afl_ph.big_tombs) {
        __afl_ph_big_compact();
        i = __afl_ph_big_slot(p);
    }
    if (i < 0) {
        munmap(p, len);
        __afl_ph_unlock();
        errno = ENOMEM;
        return NULL;
    }

    __afl_ph_big *s = &__afl_ph.big[i];
    if (s->p == __AFL_PH_TOMB) __afl_ph.big_tombs--;
    else __afl_ph.big_used++;
    s->p = p;
    s->len = len;
    s->stamp = __afl_ph_stamp;
    __afl_ph_unlock();
    return p;
}

/* 1 when p was a tracked big block (now unmapped). */
__AFL_GCC_NO_COV static int __afl_ph_big_del(void *p) {
    __afl_ph_lock();
    int i = __afl_ph_big_find(p);
    if (i < 0) {
        __afl_ph_unlock();
        return 0;
    }

    size_t len = __afl_ph.big[i].len;
    __afl_ph_big_forget(p);
    __afl_ph_big_bury((unsigned)i);
    __afl_ph_big_tidy();
    munmap(p, len);   /* under the lock, as the mmap */
    __afl_ph_unlock();
    return 1;
}

__AFL_GCC_NO_COV static void *__afl_ph_alloc(size_t n, size_t align) {
    if (!__afl_ph_init()) return __afl_ph_libc(n, align);
    if (align > __AFL_PH_PAGE) {
        errno = ENOMEM;
        return NULL;
    }

    size_t need = n > align ? n : align;
    if (need > __AFL_PH_MAX_SLOT) return __afl_ph_big_new(n);

    unsigned c = __afl_ph_slot_of(need) - __AFL_PH_MIN_SHIFT;
    __afl_ph_lock();
    void *p = __afl_ph_take(c);
    __afl_ph_unlock();
    if (p) return p;
    return __afl_ph_libc(n, align);        /* class span exhausted */
}

__AFL_GCC_NO_COV static void __afl_ph_release(void *p) {
    if (!p) return;
    if (__afl_ph_in(p)) {
        __afl_ph_lock();
        const char *err = __afl_ph_put(p);
        __afl_ph_unlock();
        if (err) __afl_ph_die(err);
        return;
    }
    if (__afl_ph_big_del(p)) return;
    if (__afl_ph_big_stale(p)) __afl_ph_die(__AFL_PH_DOUBLE_FREE);
    const char *err = __afl_ph_foreign_err(p);
    if (err) __afl_ph_die(err);
    if (__afl_ph_resolve()) __afl_ph_rfree(p);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void *malloc(size_t n) { return __afl_ph_alloc(n, 16); }

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void free(void *p) { __afl_ph_release(p); }

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void *calloc(size_t a, size_t b) {
    size_t n;
    if (__builtin_mul_overflow(a, b, &n)) {
        errno = ENOMEM;
        return NULL;
    }
    void *p = __afl_ph_alloc(n, 16);
    if (!p) return NULL;
    if (__afl_ph_in(p)) {                  /* class slot: no big-table probe */
        memset(p, 0, n);
        return p;
    }
    __afl_ph_lock();
    int big = __afl_ph_big_find(p) >= 0;   /* fresh mapping: already zero */
    __afl_ph_unlock();
    if (!big) memset(p, 0, n);
    return p;
}

__AFL_GCC_NO_COV static size_t __afl_ph_usable(void *p) {
    if (__afl_ph_in(p)) return __afl_ph_size_of(p);
    __afl_ph_lock();
    int i = __afl_ph_big_find(p);
    size_t len = i < 0 ? 0 : __afl_ph.big[i].len;
    __afl_ph_unlock();
    if (i >= 0) return len;
    return (__afl_ph_resolve() && __afl_ph_rusable) ? __afl_ph_rusable(p) : 0;
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV size_t malloc_usable_size(void *p) { return p ? __afl_ph_usable(p) : 0; }

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void *realloc(void *p, size_t n) {
    if (!p) return __afl_ph_alloc(n, 16);
    if (!n) {
        __afl_ph_release(p);
        return NULL;
    }

    int cls = __afl_ph_in(p), ours = cls;
    if (!ours) {
        __afl_ph_lock();
        ours = __afl_ph_big_find(p) >= 0;
        __afl_ph_unlock();
    }
    if (!ours) {
        if (__afl_ph_big_stale(p)) __afl_ph_die(__AFL_PH_DOUBLE_FREE);
        const char *err = __afl_ph_foreign_err(p);
        if (err) __afl_ph_die(err);
        return __afl_ph_resolve() ? __afl_ph_rrealloc(p, n) : NULL;
    }

    size_t have = cls ? __afl_ph_size_of(p) : __afl_ph_usable(p);
    if (n <= have && n > have / 2) {             /* same class: keep */
        /* Freed or interior class pointers were handed back as live. The
         * unlocked read races only a concurrent free of p: a target bug. */
        __afl_ph_cls *k;
        uint32_t i;
        const char *err = cls ? __afl_ph_slot(p, &k, &i) : NULL;
        if (err) __afl_ph_die(err);
        return p;
    }

    void *q = __afl_ph_alloc(n, 16);
    if (!q) return NULL;
    memcpy(q, p, have < n ? have : n);
    __afl_ph_release(p);
    return q;
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void *reallocarray(void *p, size_t a, size_t b) {
    size_t n;
    if (__builtin_mul_overflow(a, b, &n)) {
        errno = ENOMEM;
        return NULL;
    }
    return realloc(p, n);
}

__AFL_GCC_NO_COV static int __afl_ph_pow2(size_t a) { return a && !(a & (a - 1)); }

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void *memalign(size_t a, size_t n) {
    if (!__afl_ph_pow2(a)) {
        errno = EINVAL;
        return NULL;
    }
    return __afl_ph_alloc(n, a);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void *aligned_alloc(size_t a, size_t n) { return memalign(a, n); }

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void *valloc(size_t n) { return __afl_ph_alloc(n, __AFL_PH_PAGE); }

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV int posix_memalign(void **out, size_t a, size_t n) {
    if (!__afl_ph_pow2(a) || a % sizeof(void *)) return EINVAL;
    void *p = __afl_ph_alloc(n, a);
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}

/* Guard hooks. A call gets a fresh stamp; leaving restores the caller's, so a
 * nested guard does not retag its parent's later allocations. */
__AFL_GCC_NO_COV static uint64_t __afl_ph_enter(void) {
    uint64_t prev = __afl_ph_stamp, s;
    do s = __atomic_add_fetch(&__afl_ph.calls, 1, __ATOMIC_RELAXED);
    while (!s);                         /* 0 means "no guard call" */
    __afl_ph_stamp = s;
    return prev;
}

__AFL_GCC_NO_COV static void __afl_ph_leave(uint64_t prev) { __afl_ph_stamp = prev; }

/* Number of calls abandoned so far (crash, exit or timeout). Everything such
 * a call allocated is freed, including state the target meant to keep for its
 * next call (a cached context, a scratch buffer in a global). The target
 * compares this against the value it saw last and drops its own pointers when
 * it moved: otherwise the next call frees them and the heap reports a double
 * free, then does so again on every call after it. */
static uint32_t __afl_ph_abandoned;
__attribute__((visibility("default"), used))
__AFL_GCC_NO_COV uint32_t __afl_ph_abandon_count(void) {
    return __atomic_load_n(&__afl_ph_abandoned, __ATOMIC_RELAXED);
}

/* Crash, exit or timeout: free what this thread's call allocated. The jump
 * may have landed inside the allocator, so a lock this thread holds is
 * dropped first; another thread's is waited for, not broken. */
__AFL_GCC_NO_COV static void __afl_ph_reclaim(void) {
    __atomic_add_fetch(&__afl_ph_abandoned, 1, __ATOMIC_RELAXED);
    if (__afl_ph_held()) __afl_ph_unlock();
    if (__afl_ph.mode != __AFL_PH_READY) return;
    uint64_t me = __afl_ph_stamp;

    __afl_ph_lock();
    for (int c = 0; c < __AFL_PH_CLASSES; c++) {
        __afl_ph_cls *k = &__afl_ph.cls[c];
        for (uint32_t i = 0; i < k->nfresh; i++) {
            if (k->state[i] != __AFL_PH_LIVE || k->stamp[i] != me) continue;
            k->state[i] = __AFL_PH_FREED;
            k->stack[k->nstack++] = i;
        }
    }
    for (unsigned i = 0; i < __AFL_PH_BIG_SLOTS; i++) {
        __afl_ph_big *s = &__afl_ph.big[i];
        if (!s->p || s->p == __AFL_PH_TOMB || s->stamp != me) continue;
        munmap(s->p, s->len);
        __afl_ph_big_forget(s->p);
        __afl_ph_big_bury(i);
    }
    __afl_ph_big_tidy();
    __afl_ph_unlock();
}

/* Every jump abandons the call: exit-on-error too, or each one leaked its
 * slots until the spans ran out and malloc fell back to libc. */
__AFL_GCC_NO_COV static void __afl_ph_unwind(uint64_t prev) {
    __afl_ph_reclaim();
    __afl_ph_leave(prev);
}

/* Live allocations: a leak probe for tests and health reads. */
__attribute__((visibility("default")))
__AFL_GCC_NO_COV long __afl_ph_live(void) {
    long n = 0;
    if (__afl_ph.mode != __AFL_PH_READY) return 0;
    for (int c = 0; c < __AFL_PH_CLASSES; c++)
        for (uint32_t i = 0; i < __afl_ph.cls[c].nfresh; i++)
            n += __afl_ph.cls[c].state[i] == __AFL_PH_LIVE;
    for (unsigned i = 0; i < __AFL_PH_BIG_SLOTS; i++)
        n += __afl_ph.big[i].p && __afl_ph.big[i].p != __AFL_PH_TOMB;
    return n;
}

/* fork() child: a thread holding the lock did not come along, and the
 * child's first malloc spun forever. Its half-done take/put leaks a slot at
 * worst (both are ordered for a jump at any point). */
__AFL_GCC_NO_COV static void __afl_ph_fork_reset(void) { __afl_ph.lock = 0; }

#else
#define __afl_ph_enter() 0u
#define __afl_ph_leave(prev) ((void)(prev))
#define __afl_ph_unwind(prev) ((void)(prev))
#define __afl_ph_fork_reset() ((void)0)
#endif

/* Fault address of the last crash a guarded call recovered on this
 * thread (0 if none had si_addr). Meaningful for SIGSEGV/SIGBUS only. */
__attribute__((visibility("default")))
__AFL_GCC_NO_COV uintptr_t __afl_last_fault_addr(void) {
    return __afl_guard_fault;
}

/* ── Worker exit() ────────────────────────────────────────────────────
 *
 * exit() on a worker thread the entry spawned ended the host: the worker
 * has no frame to jump to, and jumping onto the owner's stack from another
 * thread is not possible. The worker posts its status and signals the
 * owner, whose handler leaves through the owner's guard; the worker ends
 * itself only (pthread_exit):
 *
 *   owner: guard ─► entry ─► pthread_join ··· EXIT_SIG ─► siglongjmp ─► status
 *   worker:                  exit(5) ─► claim, pending=5, pthread_kill, pthread_exit
 *
 * A pending status is dropped at the next outermost guard, so a late
 * signal cannot end a later call. Residual: a worker that exits while the
 * owner is already joining it stays unjoined (its stack is not freed). */
__AFL_GCC_NO_COV static void __afl_guard_enter(void) {
    __atomic_store_n(&__afl_guard_owner, pthread_self(), __ATOMIC_RELAXED);
    /* Relaxed, as the plain stores were: a seq_cst one is a locked xchg per call. */
    __atomic_store_n(&__afl_exit_pending, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&__afl_exit_claimed, 0, __ATOMIC_RELAXED);
    __afl_guards_active = 1;
}

__AFL_GCC_NO_COV static void __afl_guard_leave(void) {
    __afl_guards_active = 0;
}

/* The owner is jumped from wherever the worker's signal finds it: out of
 * glibc malloc it kept the arena lock and the host's next malloc hung.
 * Same spans as the tick (see Guard timer); the worker re-sends until the
 * owner is clear or parked in one syscall, or the tries run out. */
static volatile uint32_t __afl_exit_tries;    /* signals sent for this exit */
static volatile uint32_t __afl_exit_parked;   /* consecutive same-syscall ones */
static volatile uintptr_t __afl_exit_pc;      /* pc of the previous deferral */

__AFL_GCC_NO_COV static int __afl_exit_defer(uintptr_t pc) {
    if (__afl_exit_tries > __AFL_TIMEOUT_LIBC_DEFER_TICKS) return 0;
    if (__asan_report_present && __asan_report_present()) return 1;
    if (__afl_ph_held()) return 1;

    uintptr_t lo = __afl_rt_lo(pc);
    if (!lo) return 0;

    int parked = pc == __afl_exit_pc && __afl_at_syscall(pc, lo);
    __afl_exit_parked = parked ? __afl_exit_parked + 1 : 0;
    __afl_exit_pc = pc;
    return __afl_exit_parked < __AFL_TIMEOUT_BLOCKED_TICKS;
}

__AFL_GCC_NO_COV static void __afl_exit_handler(int sig, siginfo_t *si, void *uc) {
    (void)sig; (void)si;
    sigjmp_buf *jb = __afl_guard_jmp;
    int code = __atomic_load_n(&__afl_exit_pending, __ATOMIC_ACQUIRE);
    if (!jb || !code) return;
    if (__afl_exit_defer(__afl_sym_pc_of(uc))) return;
    __atomic_store_n(&__afl_exit_pending, 0, __ATOMIC_RELAXED);
    __afl_guard_timed = 0;
    __afl_exit_took = 1;
    siglongjmp(*jb, code);
}

static volatile int __afl_exit_handler_live = 0;

__AFL_GCC_NO_COV static int __afl_exit_sig_ready(void) {
    if (__afl_exit_handler_live) return 1;
    struct sigaction sa;
    sa.sa_sigaction = __afl_exit_handler;
    sigemptyset(&sa.sa_mask);
    sigaddset(&sa.sa_mask, __AFL_TIMEOUT_SIG);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
    if (sigaction(__AFL_EXIT_SIG, &sa, NULL) != 0) return 0;
    if (!__afl_rt_hi_of[__AFL_RT_LIBC]) __afl_map_libc_range();
    __afl_exit_handler_live = 1;
    return 1;
}

/* ── Signal ownership across modules ──────────────────────────────────
 *
 * Dispositions are per process, shim state per module. With several
 * shim-linked .so in one process (multi-target direct_lite) the handler
 * that fires may belong to a module with no guard frame. Modules re-arming
 * in turn saved each other as "previous owner" (A.old = B, B.old = A): a
 * crash in a third module bounced between them forever.
 *
 * The host hands ownership over on every module switch:
 *
 *   old module            new module
 *   signals_release()  -> signals_claim()   -> guarded call
 *   (tick stopped)        (handlers ours)      (crash/timeout/exit land here)
 */
__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __afl_signals_release(void) {
    if (__afl_timer_state > 0) __afl_timer_period(0);
    __afl_timer_budget_us = 0;   /* next timed call re-programs the tick */
}

/* Saved previous owners stay as first installed (load order: acyclic). */
__AFL_GCC_NO_COV static void __afl_take_crash_handlers(void) {
    struct sigaction sa;
    sa.sa_sigaction = __afl_crash_handler;
    sigemptyset(&sa.sa_mask);
    sigaddset(&sa.sa_mask, __AFL_TIMEOUT_SIG);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    for (int i = 0; i < __afl_NUM_GUARD_SIGNALS; i++)
        sigaction(__afl_guard_signals[i], &sa, NULL);
    __afl_handlers_live = 1;
}

__attribute__((visibility("default")))
__AFL_GCC_NO_COV void __afl_signals_claim(void) {
    __afl_take_crash_handlers();
    __afl_exit_handler_live = 0;
    if (__afl_timer_state > 0) __afl_install_timeout_handler();
}

/* Hand escape *code* (a signal number, or __AFL_JMP_EXIT | status) to the
 * owner and end this thread; returns only when no guard runs. */
__AFL_GCC_NO_COV static void __afl_worker_jump(int code) {
    if (!__afl_guards_active || !__afl_exit_sig_ready()) return;
    pthread_detach(pthread_self());

    /* First escape wins until its frame pops: a later worker neither
     * overwrites the code in flight nor re-arms it while the owner's landing
     * runs (the landing would run twice). It waits and ends. */
    int none = 0;
    if (!__atomic_compare_exchange_n(&__afl_exit_claimed, &none, 1, 0,
                                     __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
        while (__atomic_load_n(&__afl_exit_pending, __ATOMIC_ACQUIRE) && __afl_guards_active)
            usleep(__AFL_TIMEOUT_FAST_TICK_US);
        pthread_exit(NULL);
    }
    __atomic_store_n(&__afl_exit_pending, code, __ATOMIC_RELEASE);
    __afl_exit_tries = 0;
    __afl_exit_parked = 0;
    __afl_exit_pc = 0;

    /* Re-sent while the owner defers (see __afl_exit_defer). */
    pthread_t owner = __atomic_load_n(&__afl_guard_owner, __ATOMIC_RELAXED);
    while (__atomic_load_n(&__afl_exit_pending, __ATOMIC_ACQUIRE) && __afl_guards_active) {
        __afl_exit_tries++;
        pthread_kill(owner, __AFL_EXIT_SIG);
        usleep(__AFL_TIMEOUT_FAST_TICK_US);
    }
    pthread_exit(NULL);
}

/* Hand *status* to the owner (the caller then exits for real if none). */
__AFL_GCC_NO_COV static void __afl_worker_exit(int status) {
    __afl_worker_jump(__AFL_JMP_EXIT | (status & 0xFF));
}

/* ── Guarded call wrapper ─────────────────────────────────────────────
 *
 * InProcessRunner's direct_lite mode calls this instead of the fuzz entry.
 * It sets up a sigsetjmp frame, calls the entry, and returns normally;
 * a crash, exit or timeout inside the entry siglongjmps back here.
 *
 * Returns the entry's own return value (outermost frame: masked to
 * 0..255, as an exit status), or:
 *   -sig     a crash signal on the guarded thread (-6 SIGABRT, -11 SIGSEGV)
 *   status   exit(status) / _exit(status) inside the entry (see below)
 *   -1       the timeout expired (__afl_guarded_call_timeout only)
 * Matches the subprocess convention (run_target_stdin returns -sig, an
 * exit status, or -1 for a timeout). */
__AFL_GCC_NO_COV static int __afl_guard_run(int (*entry)(const uint8_t *, size_t),
                           const uint8_t *data, size_t size, uint64_t timeout_us) {
    /* A stray signal handed the dispositions back, or a health read found
     * them displaced; take them again. */
    if (!__afl_handlers_live)
        __afl_install_crash_handlers();
    if (!__afl_altstack_ready)
        __afl_install_altstack();
    if (!__afl_guard_tid)
        __afl_guard_tid = (pid_t)syscall(SYS_gettid);
    int timed = timeout_us && __afl_timer_ready();
    uint64_t prev_budget = __afl_timer_budget_us;
    if (timed) __afl_timer_budget(timeout_us);

    sigjmp_buf jb;
    sigjmp_buf *prev = __afl_guard_jmp;
    sig_atomic_t prev_timed = __afl_guard_timed;
    /* Nested timed: the outer frame gets its own tick period back. */
    int restore_budget = timed && prev_timed;
    uint64_t ph_prev = __afl_ph_enter();
    uint64_t wg_prev = __afl_wguard_snap();

    /* Outermost frame starts a run; a nested call is part of its caller's. */
    if (!prev) {
        __afl_run_reset();
        __afl_guard_enter();
        __afl_guard_nested_set = 0;
    }

    /* An escape from inside a forwarded libc compare skips __AFL_MUTED's
     * restore and would leave this thread's weak hooks muted for good. */
#if __AFL_CMPLOG
    int mute_prev = __afl_hook_mute;
#endif
    int code = sigsetjmp(jb, 1);
    if (code == 0) {
        /* A frame nested in a timed one stays under the outer budget: a
         * plain inner call used to switch timing off and its hang survived.
         * The budget's clock starts at the outermost timed frame. */
        if (timed && !prev_timed) __afl_guard_epoch++;
        __afl_guard_timed = timed || prev_timed;
        __afl_guard_jmp = &jb;
        int rc = entry(data, size);
        /* A worker's exit/abort whose signal had not landed yet: the owner
         * joined after the worker detached (EINVAL) and returned. Take it
         * as the handler would; after the swap a late signal finds 0. */
        int pend = __atomic_exchange_n(&__afl_exit_pending, 0, __ATOMIC_SEQ_CST);
        if (pend) {
            __afl_exit_took = 1;
            siglongjmp(jb, pend);
        }
        __afl_guard_jmp = prev;
        __afl_guard_timed = prev_timed;
        __afl_tick_slow();   /* returned while a libc deferral sped the tick */
        if (!prev) __afl_guard_leave();
        if (restore_budget) __afl_timer_budget(prev_budget);
        __afl_ph_leave(ph_prev);
        __afl_sancov_fold();
        /* Outermost frame: report a return as exit() would (-6 -> 250,
         * -1 -> 255), so it never collides with -sig or the -1 timeout.
         * A nested frame's escape handed back by the entry stays as is. */
        if (prev || (__afl_guard_nested_set && rc == __afl_guard_nested_rc)) return rc;
        return rc & 0xFF;
    }

    __afl_test_landing(code);
    __afl_wguard_land(wg_prev);
    /* The LTL sink's open(2) is interruptible, and a jump from inside
     * __ltl_open's CAS->store window left the fd in LTL_FD_OPENING for
     * good: every later event span the yield loop and was dropped.
     * Reset as the fork child does; a waiter re-reads and re-races
     * cleanly (2026-11-24 review F2). */
    if (__ltl_fd == LTL_FD_OPENING) __ltl_fd = LTL_FD_UNOPENED;
#if __AFL_CMPLOG
    __afl_hook_mute = mute_prev;
    /* A timeout tick can land mid-record; a lock left held drops every
     * later record as REENTRANT. pos only advances on complete records. */
    if (__afl_cmplog_mine()) __afl_cmplog_release();
#endif
    __afl_guard_jmp = prev;
    __afl_guard_timed = prev_timed;
    /* A crash or exit after a libc deferral: the same budget would keep
     * the fast tick and time the next call out (__afl_timer_budget no-ops). */
    __afl_tick_slow();
    /* Frame popped: a later worker escape belongs to the outer frame. */
    if (__afl_exit_took) {
        __afl_exit_took = 0;
        __atomic_store_n(&__afl_exit_claimed, 0, __ATOMIC_SEQ_CST);
    }
    if (!prev) __afl_guard_leave();
    if (restore_budget) __afl_timer_budget(prev_budget);
    __afl_ph_unwind(ph_prev);
    __afl_sancov_fold();
    if (code < __AFL_JMP_EXIT) __afl_sym_emit();   /* a real crash signal */
#if __AFL_CRASH_SYM
    else __afl_sym_have = 0;
#endif
    int esc = -code;
    if (code == __AFL_JMP_TIMEOUT) esc = __AFL_GUARD_TIMEOUT_RC;
    else if (code & __AFL_JMP_EXIT) esc = code & 0xFF;

    /* Nested: the outer frame may get this back from its entry, unmasked. */
    if (prev) {
        __afl_guard_nested_rc = esc;
        __afl_guard_nested_set = 1;
    }
    return esc;
}

__attribute__((visibility("default")))
__AFL_GCC_NO_COV int __afl_guarded_call(int (*entry)(const uint8_t *, size_t),
                       const uint8_t *data, size_t size) {
    return __afl_guard_run(entry, data, size, 0);
}

/* As __afl_guarded_call, but ends a hang after timeout_us microseconds
 * (0 = no limit) and returns -1. The target is abandoned mid-execution,
 * exactly as on a crash: whatever it held (locks, half-built heap state)
 * stays as it was. */
__attribute__((visibility("default")))
__AFL_GCC_NO_COV int __afl_guarded_call_timeout(int (*entry)(const uint8_t *, size_t),
                               const uint8_t *data, size_t size, uint64_t timeout_us) {
    return __afl_guard_run(entry, data, size, timeout_us);
}

/* fork() inside a guarded entry: the child's copy of the guard frame
 * belongs to a copy of the host. Left armed, a crash in the child jumped
 * there and the child went on running the fuzzer. */
__AFL_GCC_NO_COV static void __afl_guard_atfork_child(void) {
    /* The thread that was opening the LTL sink is not in the child. */
    if (__ltl_fd == LTL_FD_OPENING) __ltl_fd = LTL_FD_UNOPENED;
    __afl_guard_jmp = NULL;
    __afl_guard_tid = 0;
    __afl_guard_timed = 0;
    __afl_timer_state = 0;      /* POSIX timers are not inherited */
    __afl_timer_budget_us = 0;
    __afl_guards_active = 0;    /* the parent's guards are not the child's */
    __atomic_store_n(&__afl_exit_pending, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&__afl_exit_claimed, 0, __ATOMIC_RELAXED);
    __afl_ph_fork_reset();
}

/* ── exit() / _exit() inside a guarded call ──────────────────────────
 *
 * A target that exits on bad input (libjpeg's default error_exit, CLI-style
 * libraries) ended the host process in direct mode -- the fuzzer itself.
 * Inside a guard they now leave through it and return the status, as a
 * subprocess's exit status would. Outside a guard they are the real calls,
 * so one-shot targets and forked children exit exactly as before.
 *
 * Hidden visibility binds every call in this module (the wrapper and any
 * library objects linked into it) without interposing on the host, the
 * same pattern as the trace-pc-guard callbacks. Other shared libraries
 * keep libc's exit. */
__AFL_GCC_NO_COV static void __afl_guard_escape(int status) {
    sigjmp_buf *jb = __afl_guard_jmp;
    if (jb) {
        if (!__afl_guard_mine()) return;   /* vfork() child: the real exit */
        /* Untimed, as the crash and worker-exit landings: after a libc
         * deferral a fast tick in the landing re-landed it as a timeout. */
        __afl_guard_timed = 0;
        siglongjmp(*jb, __AFL_JMP_EXIT | (status & 0xFF));
    }
    __afl_worker_exit(status);
}

__attribute__((visibility("hidden"), noreturn))
__AFL_GCC_NO_COV void _exit(int status) {
    __afl_guard_escape(status);
    syscall(SYS_exit_group, status);
    __builtin_unreachable();
}

__attribute__((visibility("hidden"), noreturn))
__AFL_GCC_NO_COV void _Exit(int status) {
    _exit(status);
}

/* libc's own error-and-exit helpers reach exit() through an internal
 * alias, past the hidden definition below, so errx(4, ...) inside a guard
 * still ended the host. Reimplemented on top of it: the message goes to
 * stderr as libc would print it, then exit() leaves through the guard.
 * gnulib error() (grep) and BSD err() are the common callers. */
__attribute__((visibility("hidden"), noreturn))
void exit(int status);

__attribute__((visibility("hidden"), noreturn))
__AFL_GCC_NO_COV void verr(int status, const char *fmt, va_list ap) {
    vwarn(fmt, ap);
    exit(status);
}

__attribute__((visibility("hidden"), noreturn))
__AFL_GCC_NO_COV void verrx(int status, const char *fmt, va_list ap) {
    vwarnx(fmt, ap);
    exit(status);
}

__attribute__((visibility("hidden"), noreturn))
__AFL_GCC_NO_COV void err(int status, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    verr(status, fmt, ap);
}

__attribute__((visibility("hidden"), noreturn))
__AFL_GCC_NO_COV void errx(int status, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    verrx(status, fmt, ap);
}

/* glibc error(): "prog: message[: strerror(errnum)]\n" after flushing
 * stdout; exits only for a nonzero status. */
__AFL_GCC_NO_COV static void __afl_verror(int status, int errnum, const char *where, unsigned line,
                         const char *fmt, va_list ap) {
    fflush(stdout);
    fprintf(stderr, "%s:", program_invocation_name);
    if (where) fprintf(stderr, "%s:%u:", where, line);
    fputc(' ', stderr);
    vfprintf(stderr, fmt, ap);
    if (errnum) fprintf(stderr, ": %s", strerror(errnum));
    fputc('\n', stderr);
    if (status) exit(status);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void error(int status, int errnum, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    __afl_verror(status, errnum, NULL, 0, fmt, ap);
    va_end(ap);
}

__attribute__((visibility("hidden")))
__AFL_GCC_NO_COV void error_at_line(int status, int errnum, const char *file, unsigned line,
                   const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    __afl_verror(status, errnum, file, line, fmt, ap);
    va_end(ap);
}

__attribute__((visibility("hidden"), noreturn))
__AFL_GCC_NO_COV void exit(int status) {
    __afl_guard_escape(status);
    void (*real_exit)(int) = (void (*)(int))dlsym(RTLD_NEXT, "exit");
    if (real_exit)
        real_exit(status);
    _exit(status);   /* no libc exit reachable: at least end the process */
}

/* ── abort() override (all builds) ───────────────────────────────────
 * Replace abort() calls for fuzzing: instead of killing the process,
 * write a marker to stderr and return.  Libraries like FFmpeg call abort()
 * on internal assertion failures (~1600 av_assert0 sites), which would
 * flood the fuzzer with false crashes.  It reaches only abort() calls in
 * translation units compiled with -include afl_shim.c, after this macro.
 * Not covered: library .o files built without the shim (tools/build_targets.sh
 * compiles those in a separate pass), assert() (__assert_fail calls libc's
 * abort), and other shared libraries.
 *
 * In ASAN builds, the __asan_default_options shim (loaded before libasan
 * by the fuzzer) sets halt_on_error=0:abort_on_error=0, so ASAN-detected
 * errors write the report to stderr and return normally — abort() is no
 * longer part of ASAN's own error path.  This makes it safe to override
 * abort() unconditionally: library-internal assertions (av_assert0) are
 * caught, while ASAN bugs produce their full report via stderr capture
 * and the SanitizerReport pipeline.
 *
 * The noreturn warning is suppressed because we intentionally override
 * the behavior for the fuzzing use case.                                  */

/* Override libc abort() for all fuzzing builds.
 *
 * Instead of killing the process, write a marker to stderr and return.
 * Libraries like FFmpeg call abort() on internal assertion failures
 * (~1600 av_assert0 sites), which would flood the fuzzer with false
 * crash detections.
 *
 * A macro + static helper avoids the GCC "noreturn function does return"
 * warning that would fire if we defined void abort(void) directly
 * (stdlib.h declares abort() as __noreturn__).  The preprocessor
 * replaces the abort() calls after it with __afl_shim_abort() before the compiler
 * sees the declaration mismatch.                                           */
/* --abort-is-crash (__AFL_ABORT_CRASH=1): abort() raises SIGABRT, a real
 * crash, for targets whose assertions are bugs. Read once, on first abort;
 * atomic, since first aborts on several threads raced on the cache. */
__AFL_GCC_NO_COV static int __afl_abort_is_crash(void) {
    static int mode = -1;
    int m = __atomic_load_n(&mode, __ATOMIC_RELAXED);
    if (m >= 0) return m;

    const char *v = getenv("__AFL_ABORT_CRASH");
    m = v && v[0] == '1';
    __atomic_store_n(&mode, m, __ATOMIC_RELAXED);
    return m;
}

/* Inside __afl_guarded_call, on the thread that owns the frame: a SIGABRT
 * here is recovered by the guard. A returned abort was a crash the fuzzer
 * never saw (UBSAN aborts went unclassified); raised, the guard reports
 * -SIGABRT and the campaign continues. */
__AFL_GCC_NO_COV static int __afl_abort_guarded(void) {
    return __afl_guard_jmp && __afl_guard_mine();
}

__AFL_GCC_NO_COV static int __afl_abort_handler_ours(void) {
    struct sigaction cur;
    if (sigaction(SIGABRT, NULL, &cur) != 0) return 0;
    return (cur.sa_flags & SA_SIGINFO) && cur.sa_sigaction == __afl_crash_handler;
}

/* Deliver SIGABRT to the guard whatever the target or host left: a handler
 * set past the sigaction wrapper (sigset) returned into the target, and a
 * SIGABRT blocked on entry stayed pending. The guard's siglongjmp restores
 * the mask sigsetjmp saved, so the unblock ends with the call. */
__AFL_GCC_NO_COV static void __afl_abort_to_guard(void) {
    if (!__afl_abort_handler_ours()) __afl_install_crash_handlers();

    sigset_t s;
    sigemptyset(&s);
    sigaddset(&s, SIGABRT);
    pthread_sigmask(SIG_UNBLOCK, &s, NULL);
    raise(SIGABRT);
}

/*   owner thread        -> SIGABRT into its guard
 *   worker of a guard   -> handed to the owner, which leaves as SIGABRT
 *   no guard            -> marker + return (raise with --abort-is-crash) */
__AFL_GCC_NO_COV __attribute__((unused)) static void __afl_shim_abort(void) {
    static const char msg[] = "[shim] abort() intercepted\n";
    ssize_t w = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)w;
    if (__afl_abort_guarded()) __afl_abort_to_guard();
    __afl_worker_jump(SIGABRT);   /* returns only when no guard runs */

    if (__afl_abort_is_crash()) raise(SIGABRT);   /* returns only if SIGABRT is blocked */
    __afl_health[__AFL_HEALTH_ABORTS_INTERCEPTED]++;
}

/* ── Recovered ASAN store reports end the guarded call ────────────────
 * In-process ASAN runs in recover mode: __asan_report_store*_noabort
 * prints and returns, then the bad store runs. A wild one (DVCP's
 * buff4[size3] = 'c') wrote into ASAN's chunk headers; a later free died
 * on CHECK asan_allocator.cpp:239 and took the host with it.
 *
 *   store check fails -> wrapper -> real report (returns, ASAN state clean)
 *                     -> guarded? SIGABRT into the guard: store never runs
 *
 * A longjmp out of Die() leaves ASAN's report lock set; the real report
 * returning first does not. Hidden: the target's own references bind
 * here, dlsym(RTLD_DEFAULT) still finds the runtime's. Shared objects
 * only: an executable's static runtime defines the same names. Reads and
 * unguarded stores keep recover-mode behaviour. */
#if defined(__PIC__) && !defined(__PIE__)
#  if defined(__SANITIZE_ADDRESS__)
#    define __AFL_STORE_ABANDON 1
#  elif defined(__has_feature)
#    if __has_feature(address_sanitizer)
#      define __AFL_STORE_ABANDON 1
#    endif
#  endif
#endif

#ifdef __AFL_STORE_ABANDON
typedef void (*__afl_store_rep_t)(uintptr_t);
typedef void (*__afl_store_rep_n_t)(uintptr_t, uintptr_t);

/* The runtime's entry for *name*, resolved once into *slot. */
__AFL_GCC_NO_COV static void *__afl_real_store_rep(const char *name, void **slot) {
    void *p = __atomic_load_n(slot, __ATOMIC_RELAXED);
    if (p) return p;
    p = dlsym(RTLD_DEFAULT, name);
    __atomic_store_n(slot, p, __ATOMIC_RELAXED);
    return p;
}

/* After the report: leave through the guard, as a guarded abort() does. */
__AFL_GCC_NO_COV static void __afl_store_abandon(void) {
    if (__afl_abort_guarded()) __afl_abort_to_guard();
    __afl_worker_jump(SIGABRT);   /* returns only when no guard runs */
}

#define __AFL_STORE_WRAP(w)                                                   \
    __attribute__((visibility("hidden"))) __AFL_GCC_NO_COV                    \
    void __asan_report_store##w##_noabort(uintptr_t addr) {                   \
        static void *real;                                                    \
        __afl_store_rep_t f = (__afl_store_rep_t)__afl_real_store_rep(        \
            "__asan_report_store" #w "_noabort", &real);                      \
        if (f) f(addr);                                                       \
        __afl_store_abandon();                                                \
    }
__AFL_STORE_WRAP(1)
__AFL_STORE_WRAP(2)
__AFL_STORE_WRAP(4)
__AFL_STORE_WRAP(8)
__AFL_STORE_WRAP(16)
#undef __AFL_STORE_WRAP

__attribute__((visibility("hidden"))) __AFL_GCC_NO_COV
void __asan_report_store_n_noabort(uintptr_t addr, uintptr_t size) {
    static void *real;
    __afl_store_rep_n_t f = (__afl_store_rep_n_t)__afl_real_store_rep(
        "__asan_report_store_n_noabort", &real);
    if (f) f(addr, size);
    __afl_store_abandon();
}
#endif /* __AFL_STORE_ABANDON */
#define abort() __afl_shim_abort()

/* ── Forkserver ───────────────────────────────────────────────────────
 *
 * The point of a forkserver is that the ELF load, the dynamic linker, libc
 * init and the target's own constructors happen ONCE. Every subsequent
 * execution is a fork() from a process already sitting at that point, which
 * is why AFL gets several times the throughput of a spawn-per-input loop.
 *
 * fuzz_loader.c used to be called a forkserver while doing fork+exec per
 * input, which pays the whole tax every time: measured 0.99x against
 * posix_spawn on an ASAN target with real static init (93.8 vs 92.6
 * exec/s). The exec is the cost, so the server has to live inside the
 * target — here — not in the loader.
 *
 * Protocol (AFL's, on AFL's fd numbers):
 *   target -> FORKSRV_FD+1 : 4-byte hello, once, after init
 *   loader -> FORKSRV_FD   : 4 bytes, "run one"
 *   target -> FORKSRV_FD+1 : 4-byte child pid
 *   target -> FORKSRV_FD+1 : 4-byte wait status
 *
 * This installs late (default constructor priority), so ASAN's runtime and
 * anything else registered earlier is already up when we fork. Coverage
 * written during that pre-fork init is recorded once and then cleared by
 * the fuzzer's per-exec reset; children never re-record it. That matches
 * AFL and costs nothing — init edges are constant across inputs, so they
 * carry no signal.
 *
 * Absent the control pipe (any normal run of the binary) this is a single
 * failed read and the target runs exactly as before.                       */

#define AFL_FORKSRV_FD 198

/* Exact-length transfer on the forkserver pipes. write_p == 0 reads, else
 * writes. Retries EINTR and accumulates short transfers. Returns 1 when all
 * n bytes moved, 0 on a clean EOF before the first byte (reads only), -1 on
 * a real error or an EOF in the middle of a message. Async-signal-safe. */
__AFL_NO_COV static int __afl_fs_io(int write_p, int fd, void *buf, size_t n) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = write_p ? write(fd, (char *)buf + done, n - done)
                            : read(fd, (char *)buf + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return (!write_p && done == 0) ? 0 : -1;
        done += (size_t)r;
    }
    return 1;
}

/* ── Persistent mode and deferred init (AFL++-compatible macros) ──────
 *
 *     while (__AFL_LOOP(1000)) { read input; run; }   one child, n inputs
 *     __AFL_INIT();                                   fork after setup
 *
 * Persistent: between inputs the child raises SIGSTOP; the forkserver
 * resumes it with SIGCONT instead of forking. Only in a forkserver child
 * with __AFL_PERSISTENT=1: anywhere else the loop body runs once, as a
 * plain main() would. Deferred: with __AFL_DEFER_FORKSRV=1 the constructor
 * does not start the forkserver and __AFL_INIT() does. The fuzzer sets
 * both only when it finds the macros' signature strings in the binary
 * (core/elf.py detect_afl_modes). */
static int __afl_forksrv_child = 0;   /* this process is a forkserver child */
static int __afl_persistent = 0;      /* __AFL_PERSISTENT=1, read at server start */
static int __afl_defer_pending = 0;   /* constructor deferred the forkserver */

__AFL_GCC_NO_COV static void __afl_start_forkserver(void) {
    char hello[4] = {0, 0, 0, 0};

    /* Opt-in: only enter forkserver mode when the loader explicitly asks
     * for it.  Without this guard, any ctypes.CDLL()-loaded .so that happens
     * to inherit fds 198/199 from its parent would enter the forkserver loop
     * and hang the loader waiting for a command that never comes.
     *
     * The value is compared against "1" rather than merely tested for
     * presence, so that __AFL_FORKSRV=0 disables rather than enables --
     * a bare getenv() != NULL check makes the documented "=1" spelling
     * incidental and turns every falsy value into an opt-in.
     *
     * fuzz_loader.c sets this in the forkserver child only, between fork()
     * and execl(). */
    const char *optin = getenv("__AFL_FORKSRV");
    if (!optin || strcmp(optin, "1") != 0) return;

    const char *persist = getenv("__AFL_PERSISTENT");
    __afl_persistent = persist && strcmp(persist, "1") == 0;

    /* This loop is itself instrumented — it lives in the same translation
     * unit as the target. Left recording, it would (a) write its own edges
     * into the map AFTER the fuzzer's per-exec reset, attributing the
     * server's control flow to whatever input is running, and (b) leave
     * __afl_prev_loc at a different value each iteration, so the same input
     * would produce different edge ids on its first executions.
     * (Both were measured: b'hello' gave 5, then 6, then a stable 6 edges.)
     *
     * Detaching __afl_area suppresses recording through the null check that
     * is already the first line of __afl_map_edge, so the hot path pays
     * nothing extra, and prev_loc is left untouched because that check
     * returns before prev_loc is read or written — every child forks from
     * an identical coverage state. */
    struct __afl_entry *saved_area = __afl_area;
    int saved_fast = __afl_fast;
    __afl_fast = 0;
    __afl_area = NULL;

    /* Resolve the ctx stack bound once, here: with __afl_area detached the
     * loop never walks, so each child otherwise pays pthread_getattr_np
     * (a /proc/self/maps parse) on its first edge. Forked TLS inherits it. */
    if (__afl_ctx_on && !__afl_ctx_stack_hi) __afl_ctx_resolve_stack_hi();

#if __AFL_CMPLOG
    /* Same argument, one layer over: every child forks from the parent's
     * counter state, so anything counted before this point is re-counted
     * once per execution, forever. The offender is this function's own
     * strcmp(optin, "1") twenty lines above, which goes through the
     * interceptor like any other call and lands in the SATISFIED column --
     * the scarcer and more load-bearing of the two numbers. Measured
     * against a target making exactly one unsatisfied memcmp per run,
     * driven through the protocol below: 20 executions reported
     * memcmp (20, 0) and strcmp (20, 20), a comparison the target never
     * makes.
     *
     * Zeroed rather than dumped, for the reason the area above is detached
     * rather than saved: this is the server's own bookkeeping, not the
     * target's behaviour. Genuine comparisons from a constructor that ran
     * before us go with it, which is the same trade the detach already
     * makes for init edges -- identical on every execution, so they carry
     * no per-execution signal.
     *
     * Totals were usable without this; per-execution vectors were not,
     * since each carried a constant offset.
     *
     * The site table inherits identically -- the opt-in strcmp above has a
     * call site like any other, so without this it becomes a permanent
     * phantom entry reporting one satisfied comparison per execution, at a
     * PC inside the shim. Counters only: the keys are worth keeping. */
    __afl_cmp_counts_zero();
#endif

    /* Hello last: it marks the server ready, and the fuzzer may drain the
     * shared counters from then on -- a hello sent before the zeroing let
     * it read the strcmps above as a phantom target comparison. */
    if (__afl_fs_io(1, AFL_FORKSRV_FD + 1, hello, 4) != 1) {
        /* No control pipe: not being driven by the loader. */
        __afl_area = saved_area;
        __afl_fast = saved_fast;
        __afl_persistent = 0;
        return;
    }

    /* An ignored SIGCHLD auto-reaps children, so waitpid() below fails
     * with ECHILD and the status is lost. Reap here with the default
     * disposition; each child gets the target's own setting back. */
    struct sigaction chld_dfl, chld_old;
    chld_dfl.sa_handler = SIG_DFL;
    sigemptyset(&chld_dfl.sa_mask);
    chld_dfl.sa_flags = 0;
    sigaction(SIGCHLD, &chld_dfl, &chld_old);

    pid_t child = -1;
    int child_stopped = 0;   /* persistent child parked in SIGSTOP */
    while (1) {
        char cmd[4];
        /* EOF: the loader closed the pipe, end quietly. A signal landing
         * on the blocked read() (EINTR) or a short read must not kill the
         * server and read as a lost campaign. */
        int got = __afl_fs_io(0, AFL_FORKSRV_FD, cmd, 4);
        if (got == 0) _exit(0);
        if (got < 0) _exit(1);

        /* Parked child killed meanwhile (late timeout kill, OOM killer):
         * waking it reported the corpse's status for an input that never
         * ran. Reaped here; a fresh child takes the input. */
        if (child_stopped && waitpid(child, NULL, WNOHANG) == child) child_stopped = 0;

        if (child_stopped) {
            /* Persistent: wake the parked child for the next input. */
            child_stopped = 0;
            kill(child, SIGCONT);
            if (__afl_fs_io(1, AFL_FORKSRV_FD + 1, &child, 4) != 1) _exit(0);
            goto wait_child;
        }

        child = fork();
        if (child < 0) _exit(1);

        if (child == 0) {
            /* Child: lead its own process group, so the loader's timeout
             * kill reaches whatever the target forks (fuzz_loader.c
             * kill_tree); restore recording, drop the control pipe, and
             * fall through into main(). */
            setpgid(0, 0);
            /* A parked child outlived the server (EOF, or the loader's
             * SIGKILL): under an ignored SIGHUP it resumed, ran one stale
             * input and parked for good. The kernel ends it with the server. */
            if (__afl_persistent) prctl(PR_SET_PDEATHSIG, SIGKILL);
            __afl_area = saved_area;
            __afl_fast_refresh();
#if __AFL_DISTANCE_MODE
            /* Probes keep accumulating with the area detached; they were
             * the server's, not this input's. */
            __afl_dist_sum = 0;
            __afl_dist_hits = 0;
#endif
            sigaction(SIGCHLD, &chld_old, NULL);
            close(AFL_FORKSRV_FD);
            close(AFL_FORKSRV_FD + 1);
            __afl_forksrv_child = 1;
            return;
        }

        /* Both sides, before the pid is published: the loader may kill
         * the group as soon as it reads it. */
        setpgid(child, child);
        if (__afl_fs_io(1, AFL_FORKSRV_FD + 1, &child, 4) != 1) _exit(0);

    wait_child:;
        int status = 0;
        /* WUNTRACED: a persistent child's SIGSTOP ends one input. */
        while (waitpid(child, &status, __afl_persistent ? WUNTRACED : 0) < 0) {
            /* Retry EINTR only — a stray signal must not be read as a
             * crash. Anything else would spin forever; end the server so
             * the loader sees EOF instead of a hang. */
            if (errno != EINTR) _exit(1);
        }

        /* Parked, not finished: the input ran clean. The loader only knows
         * exit and signal statuses, so report exit 0. */
        if (WIFSTOPPED(status)) {
            child_stopped = 1;
            status = 0;
        }

        if (__afl_fs_io(1, AFL_FORKSRV_FD + 1, &status, 4) != 1) _exit(0);
    }
}

/* Per-input work an exiting child would do, for a child that stays. */
__AFL_GCC_NO_COV static void __afl_persist_sync(void) {
    /* Inline counters only reach the map folded: unfolded, every parked
     * input reported no edges and the last one reported them all. */
    __afl_sancov_fold();
#if __AFL_DISTANCE_MODE
    __afl_dist_flush();
#endif
#if __AFL_CMPLOG
    __afl_cmplog_flush();
    __afl_cmp_dump_counts();
    __afl_cmp_dump_sites();
    /* A fork child starts a scope; a parked one dropped every record an
     * earlier input had already emitted. */
    __afl_cmplog_drain_scope();
#endif
}

/* __AFL_LOOP(max_cnt): 1 while this child should run another input. */
__attribute__((unused))
__AFL_GCC_NO_COV static int __afl_persistent_loop(unsigned max_cnt) {
    static int first = 1;
    static unsigned left = 0;
    if (first) {
        first = 0;
        left = max_cnt ? max_cnt : 1;
        return 1;
    }
    if (!(__afl_persistent && __afl_forksrv_child) || --left == 0) return 0;

    __afl_persist_sync();
    raise(SIGSTOP);
    /* Resumed: the next input starts from a clean run state (prev_loc,
     * path hash), as a fresh fork would. */
    __afl_exec_reset();
    return 1;
}

/* __AFL_INIT(): start the forkserver here if the constructor deferred it. */
__attribute__((unused))
__AFL_GCC_NO_COV static void __afl_manual_init(void) {
    if (!__afl_defer_pending) return;
    __afl_defer_pending = 0;
    __afl_start_forkserver();
}

/* The signature strings let the fuzzer see which macro a harness uses. */
#define __AFL_LOOP(_n)                                                        \
    ({                                                                        \
        static volatile const char *__afl_sig_loop __attribute__((used)) =   \
            "##SIG_AFL_PERSISTENT##";                                         \
        (void)__afl_sig_loop;                                                 \
        __afl_persistent_loop(_n);                                            \
    })
#define __AFL_INIT()                                                          \
    do {                                                                      \
        static volatile const char *__afl_sig_init __attribute__((used)) =   \
            "##SIG_AFL_DEFER_FORKSRV##";                                      \
        (void)__afl_sig_init;                                                 \
        __afl_manual_init();                                                  \
    } while (0)

/* ── SHM testcase delivery (__AFL_FUZZ_TEST_CASE_BUF / _LEN) ─────────
 *
 *     unsigned char *buf = __AFL_FUZZ_TEST_CASE_BUF;   once, stable
 *     while (__AFL_LOOP(n)) { int len = __AFL_FUZZ_TEST_CASE_LEN; ... }
 *
 * With __AFL_SHM_FUZZ_ID (set by fuzz_loader.c when the fuzzer asks for
 * it) the input is read in place from {u32 len; u8 data[]}: no file write,
 * no read(2). Without it the macros read argv[1], else stdin, into a
 * buffer of the same capacity, as the harnesses' old main() did, so a
 * crash still replays with `target file`.
 *
 * The buffer is larger than the input, so under ASAN [len, cap) is
 * poisoned per input: a read one past the input must still be reported. */
#define __AFL_SHM_FUZZ_BYTES (1u << 20)   /* data capacity; = fuzz_loader.c */

struct __afl_fuzz_seg {
    uint32_t len;
    uint8_t data[];
};

extern void __asan_poison_memory_region(void const volatile *, size_t) __attribute__((weak));
extern void __asan_unpoison_memory_region(void const volatile *, size_t) __attribute__((weak));

static struct __afl_fuzz_seg *__afl_fuzz_seg = NULL;
static uint8_t *__afl_fuzz_data = NULL;   /* segment data, or the fallback */
static uint32_t __afl_fuzz_cap = 0;
static int __afl_argc = 0;
static char **__afl_argv = NULL;

/* glibc passes (argc, argv, envp) to constructors: the fallback needs
 * argv[1], and the harness's main() no longer looks at it. */
__attribute__((constructor))
__AFL_GCC_NO_COV static void __afl_fuzz_args(int argc, char **argv) {
    __afl_argc = argc;
    __afl_argv = argv;
}

__AFL_GCC_NO_COV static void __afl_fuzz_attach(void) {
    if (__afl_fuzz_data) return;

    /* Digits-only, as every other segment id (see __afl_cmp_shm_attach). */
    const char *id = getenv("__AFL_SHM_FUZZ_ID");
    int shmid = (id && id[0]) ? __afl_parse_shmid(id) : -1;
    struct shmid_ds ds;
    if (shmid >= 0 &&
        shmctl((int)shmid, IPC_STAT, &ds) == 0 && ds.shm_segsz > sizeof(struct __afl_fuzz_seg)) {
        void *p = shmat((int)shmid, NULL, 0);
        if (p != (void *)-1) {
            __afl_fuzz_seg = p;
            __afl_fuzz_data = __afl_fuzz_seg->data;
            __afl_fuzz_cap = (uint32_t)(ds.shm_segsz - sizeof(struct __afl_fuzz_seg));
            return;
        }
    }

    __afl_fuzz_data = malloc(__AFL_SHM_FUZZ_BYTES);
    __afl_fuzz_cap = __afl_fuzz_data ? __AFL_SHM_FUZZ_BYTES : 0;
}

/* Fallback: read argv[1] if given, else stdin, up to capacity. */
__AFL_GCC_NO_COV static uint32_t __afl_fuzz_read_alt(void) {
    int fd = 0;
    if (__afl_argc >= 2 && __afl_argv && __afl_argv[1]) {
        fd = open(__afl_argv[1], O_RDONLY);
        if (fd < 0) return 0;
    }
    uint32_t n = 0;
    while (n < __afl_fuzz_cap) {
        ssize_t r = read(fd, __afl_fuzz_data + n, __afl_fuzz_cap - n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        n += (uint32_t)r;
    }
    if (fd != 0) close(fd);
    return n;
}

__attribute__((unused))
__AFL_GCC_NO_COV static unsigned char *__afl_fuzz_buf(void) {
    __afl_fuzz_attach();
    return __afl_fuzz_data;
}

__attribute__((unused))
__AFL_GCC_NO_COV static int __afl_fuzz_len(void) {
    __afl_fuzz_attach();
    if (!__afl_fuzz_data) return 0;

    uint32_t n;
    if (__afl_fuzz_seg) {
        n = __atomic_load_n(&__afl_fuzz_seg->len, __ATOMIC_ACQUIRE);
        if (n > __afl_fuzz_cap) n = __afl_fuzz_cap;
    } else {
        /* The previous call poisoned the tail this read fills. */
        if (__asan_unpoison_memory_region)
            __asan_unpoison_memory_region(__afl_fuzz_data, __afl_fuzz_cap);
        n = __afl_fuzz_read_alt();
    }

    if (__asan_poison_memory_region && __asan_unpoison_memory_region) {
        __asan_unpoison_memory_region(__afl_fuzz_data, n);
        __asan_poison_memory_region(__afl_fuzz_data + n, __afl_fuzz_cap - n);
    }
    return (int)n;
}

/* AFL++'s manual-control surface; turns on the AFL++ main() harnesses
 * already carry behind this guard. Both spellings of the testcase macros. */
#define __AFL_HAVE_MANUAL_CONTROL 1
#define __AFL_FUZZ_INIT()
#define __AFL_FUZZ_TEST_CASE_BUF (__afl_fuzz_buf())
#define __AFL_FUZZ_TEST_CASE_LEN                                              \
    ({                                                                        \
        static volatile const char *__afl_sig_fuzz __attribute__((used)) =   \
            "##SIG_AFL_SHM_FUZZ##";                                           \
        (void)__afl_sig_fuzz;                                                 \
        __afl_fuzz_len();                                                     \
    })
#define __AFL_FUZZ_TESTCASE_BUF __AFL_FUZZ_TEST_CASE_BUF
#define __AFL_FUZZ_TESTCASE_LEN __AFL_FUZZ_TEST_CASE_LEN

/* ── Allocation-size channel ──────────────────────────────────────────
 * Edges say which code ran, not how much memory it asked for: an input
 * that turns malloc(16) into malloc(1 MB) on the same path is no new
 * coverage, yet size is what reaches allocation-size-too-big, OOM and
 * size-overflow bugs (MemLock's signal). With $__AFL_ALLOC_SIZES=1 the
 * sanitizer's malloc hook marks one synthetic edge per log2 size class:
 *
 *   malloc(n) -> runtime -> __afl_alloc_hook(p, n) -> edge(class(n))
 *   class = bit length of n: 0 -> 0, 1 -> 1, 16..31 -> 5, 1 MB -> 21
 *
 * Hit counts bucket per class like any edge, so "more 4 KB blocks" counts
 * too. No call site: the hook runs inside the runtime.
 *
 * Only the target's allocations count. In its own executable everything
 * is the target; a dlopen'ed .so shares the process with the host, so
 * there only the guarded thread's allocations count, while
 * __afl_guarded_call runs.
 *
 * Needs a sanitizer allocator (ASAN/MSAN/TSAN); without one the weak
 * installer is NULL and the env is inert. Hooks cannot be removed, so
 * they are installed once, at attach. */
#define AFL_ALLOC_CLASSES 65                 /* bit lengths 0..64 */
#define AFL_ALLOC_SALT    0x414c4c4f43535a45ULL /* "ALLOCSZE" */

extern int __sanitizer_install_malloc_and_free_hooks(
    void (*malloc_hook)(const volatile void *, size_t),
    void (*free_hook)(const volatile void *)) __attribute__((weak));

static uint32_t __afl_alloc_ids[AFL_ALLOC_CLASSES];
static int __afl_alloc_exe = 0;   /* shim lives in the main executable */

/* This thread runs the guarded target. No TLS: the hook runs inside malloc,
 * and a dlopen'ed module's first dynamic-TLS access in a thread mallocs,
 * re-entering the hook until the stack faults. pthread_self() reads the
 * thread pointer and allocates nothing. */
__AFL_NO_COV static inline int __afl_alloc_guarded(void) {
    return __afl_guards_active &&
           pthread_equal(__atomic_load_n(&__afl_guard_owner, __ATOMIC_RELAXED), pthread_self());
}

__AFL_NO_COV static void __afl_alloc_hook(const volatile void *p, size_t n) {
    (void)p;
    if (!__afl_area || __afl_ijon_muted()) return;
    if (!__afl_alloc_exe && !__afl_alloc_guarded()) return;   /* host, not target */

    unsigned cls = n ? 64u - (unsigned)__builtin_clzll((unsigned long long)n) : 0;
    __afl_map_id(__afl_alloc_ids[cls]);
}

/* Required by the installer (it refuses a NULL pair); frees carry no size. */
__AFL_NO_COV static void __afl_free_hook(const volatile void *p) { (void)p; }

/* The main executable's link map has an empty name. */
__AFL_NO_COV static int __afl_in_main_exe(void) {
    Dl_info info;
    struct link_map *lm = NULL;
    if (!dladdr1((const void *)__afl_in_main_exe, &info, (void **)&lm, RTLD_DL_LINKMAP))
        return 0;
    return lm && lm->l_name && lm->l_name[0] == '\0';
}

__AFL_NO_COV static void __afl_alloc_init(void) {
    /* Not strcmp: that is our own override, and would count as a target
     * comparison in every run that sets the env. */
    const char *on = getenv("__AFL_ALLOC_SIZES");
    if (!on || on[0] != '1' || on[1] != '\0') return;
    if (!__sanitizer_install_malloc_and_free_hooks) return;

    /* Ids precomputed: the hook is on every malloc. FNV-1a, salted apart
     * from the COMPCOV / dataflow channels. */
    for (uint32_t c = 0; c < AFL_ALLOC_CLASSES; c++) {
        uint64_t h = 1469598103934665603ULL;
        h = (h ^ AFL_ALLOC_SALT) * 1099511628211ULL;
        h = (h ^ c) * 1099511628211ULL;
        __afl_alloc_ids[c] = __AFL_SYNTH_ID(h >> 32);
    }
    __afl_alloc_exe = __afl_in_main_exe();
    /* The runtime keeps a small fixed table and returns 0 when it is full
     * (several shim copies each installing one). A silent miss would look
     * like a target with no allocation signal. */
    if (!__sanitizer_install_malloc_and_free_hooks(__afl_alloc_hook, __afl_free_hook))
        fputs("[afl_shim] --alloc-sizes: sanitizer malloc hook table full; "
              "allocation-size edges disabled\n", stderr);
}

/* Auto-attach when loaded */
__attribute__((constructor))
__AFL_GCC_NO_COV static void __afl_auto_init(void) {
    /* The whole startup window runs on an unusual stack (libc init →
     * constructor), which the caller-context frame walk cannot survive in
     * every build (-O1/-O2 omit frame pointers; observed SEGV in
     * map_shm/install_crash_handlers). suppress ctx until done. */
    __afl_id_scheme_init(); /* before __afl_map_shm: see the id-space note */
    __afl_mapping = 1;
    __afl_map_shm();
    __afl_map_data_range();
#if __AFL_CMPLOG
    /* One constructor, one attachment. cmplog_shim.c had its own, which
     * re-entered __afl_map_shm and shmat'd the segment a second time --
     * measured 2 attachments per exec against 1 for the shim alone. */
    __afl_cmplog_init();
#endif
    __afl_install_crash_handlers();
    if (__sanitizer_set_death_callback) __sanitizer_set_death_callback(__afl_san_death);
    __afl_alloc_init();
    pthread_atfork(NULL, NULL, __afl_guard_atfork_child);
    __afl_mapping = 0;
    __afl_fast_refresh();
    /* Last: the crash handlers must already be installed in the parent so
     * every forked child inherits them. Deferred: __AFL_INIT() starts it. */
    const char *defer = getenv("__AFL_DEFER_FORKSRV");
    if (defer && strcmp(defer, "1") == 0) {
        __afl_defer_pending = 1;
        return;
    }
    __afl_start_forkserver();
}

#endif /* __AFL_EDGE */

#if !__AFL_EDGE && __AFL_CMPLOG
/* ── Preload-only lifecycle ───────────────────────────────────────────
 *
 * No edge machinery, so no __afl_guarded_call to escape to: the process
 * really is dying and the only job is to get the buffer out first.
 *
 * Hardware faults (SIGSEGV/SIGBUS/SIGFPE) must NOT be re-raised with
 * raise(): raise() produces a *software* signal, and the kernel only
 * populates siginfo_t.si_addr for hardware faults. A ptrace tracer reading
 * PTRACE_GETSIGINFO would then see si_addr=0 instead of the real faulting
 * address, silently defeating fault-address capture and collapsing
 * NULL-deref vs wild-pointer crashes into one dedup bucket. Restore the
 * previous disposition and return instead: the faulting instruction
 * re-executes, faults again in hardware, and the signal is delivered with
 * genuine si_addr intact.
 *
 * SIGABRT is software-generated -- there is no faulting instruction to
 * re-execute, so returning would resume past the abort(). Keep the
 * explicit raise(); it carries no meaningful si_addr anyway. */
static struct sigaction __afl_pre_old_segv;
static struct sigaction __afl_pre_old_abrt;
static struct sigaction __afl_pre_old_bus;
static struct sigaction __afl_pre_old_fpe;

__AFL_NO_COV static void __afl_preload_crash_handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    /* Runs on the alternate stack (see __afl_preload_altstack): a stack
     * overflow leaves no room on the faulting stack, and the flush below
     * is exactly what that crash must still get to do. */
    __afl_cmplog_flush();
    __afl_cmp_dump_counts();
    __afl_cmp_dump_sites();
    struct sigaction *old;
    /* By si_code, not by number: raise(SIGSEGV) / kill() has no faulting
     * instruction, and returning swallowed the signal (exit 0). */
    int hardware_fault = si && si->si_code > 0;
    switch (sig) {
    case SIGSEGV: old = &__afl_pre_old_segv; break;
    case SIGBUS:  old = &__afl_pre_old_bus;  break;
    case SIGFPE:  old = &__afl_pre_old_fpe;  break;
    case SIGABRT: old = &__afl_pre_old_abrt; hardware_fault = 0; break;
    default:      signal(sig, SIG_DFL); raise(sig); return;
    }
    sigaction(sig, old, NULL);
    if (hardware_fault)
        return;  /* re-execute the faulting instruction; preserves si_addr */
    raise(sig);
}

/* Alternate stack for the handler above (2026-11-24 review): the edge-mode
 * handler installs one (__afl_install_altstack, edge-only) so a stack-
 * overflow SIGSEGV can still run its flush; the preload handler alone ran
 * on the faulting -- possibly exhausted -- stack, so the crash that most
 * needed the cmplog buffer out was the one least able to flush it. Main
 * thread only: the constructor runs before the target can spawn others,
 * and a thread without an altstack simply falls back to its own stack
 * (SA_ONSTACK is a no-op then), which is the old behavior, not worse. An
 * existing alternate stack (ASAN's, the target's own) is kept. */
#define __AFL_PRE_ALTSTACK_SIZE (64 * 1024)
__AFL_NO_COV static void __afl_preload_altstack(void) {
    stack_t cur;
    if (sigaltstack(NULL, &cur) == 0 && !(cur.ss_flags & SS_DISABLE)) return;
    void *mem = mmap(NULL, __AFL_PRE_ALTSTACK_SIZE, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return;
    stack_t ss;
    ss.ss_sp = mem;
    ss.ss_size = __AFL_PRE_ALTSTACK_SIZE;
    ss.ss_flags = 0;
    if (sigaltstack(&ss, NULL) != 0) munmap(mem, __AFL_PRE_ALTSTACK_SIZE);
}

__attribute__((constructor))
__AFL_NO_COV static void __afl_preload_init(void) {
    __afl_cmplog_init();
    if (__sanitizer_set_death_callback) __sanitizer_set_death_callback(__afl_cmplog_crash_flush);
    __afl_preload_altstack();
    struct sigaction sa;
    sa.sa_sigaction = __afl_preload_crash_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaction(SIGSEGV, &sa, &__afl_pre_old_segv);
    sigaction(SIGABRT, &sa, &__afl_pre_old_abrt);
    sigaction(SIGBUS,  &sa, &__afl_pre_old_bus);
    sigaction(SIGFPE,  &sa, &__afl_pre_old_fpe);
}
#endif /* !__AFL_EDGE && __AFL_CMPLOG */

#if defined(__clang__)
#pragma clang section data="" bss=""
#endif

/* The target's sigaction() calls bind to the interposer, not the macro. */
#undef sigaction

#if defined(__clang__)
#  pragma clang attribute pop
#endif
