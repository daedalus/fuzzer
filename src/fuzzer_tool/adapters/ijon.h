/*
 * IJON annotations (Aschermann et al., "IJON: Exploring Deep State Spaces
 * via Fuzzing", S&P 2020). Include from target or library sources; the
 * runtime lives in afl_shim.c, linked into the wrapper only. Runtime API
 * and macros follow upstream (RUB-SysSec/ijon), so annotated sources port
 * unchanged.
 *
 *   IJON_SET(x)        value x of this site is coverage (once per run)
 *   IJON_INC(x)        same, but every call counts (hit-count buckets)
 *   IJON_MAX(x)        keep the input reaching the largest x at this site
 *   IJON_MAX(slot, x)  same, in an explicit slot (paper Listing 9)
 *   IJON_MIN(x)        keep the input reaching the smallest x at this site
 *   IJON_MIN(slot, x)  same, in an explicit slot
 *   IJON_CMP(x, y)     coverage per number of bits where x and y differ
 *   IJON_DIST(x, y)    keep the input bringing x closest to y
 *   IJON_STRDIST(x, y) coverage per matched prefix length, per call stack
 *   IJON_CTX(x)        evaluate x with this site xored into the state
 *   IJON_BITS(x)       leading zero bits of 32-bit x (0 for x == 0)
 *   IJON_STATE(n)      xor n into the state every edge id carries
 *   IJON_DISABLE()     stop recording coverage until IJON_ENABLE()
 *   IJON_HASH_INT/STR/MEM/STACK   the paper's names for the hash helpers
 *
 * Example, a maze: IJON_SET(ijon_hashint(x, y)) rewards each new cell; a
 * checksum: IJON_CMP(computed, stored) rewards each extra matching bit.
 *
 * Macro names follow the paper (Aschermann et al., S&P 2020, §III, §IV-A)
 * and the upstream README. The first IJON_STATE / IJON_DISABLE call moves
 * the process off the shim's fast edge path for good (it cannot carry the
 * state); targets that never call either keep it.
 */
#ifndef FUZZER_TOOL_IJON_H
#define FUZZER_TOOL_IJON_H

#include <stddef.h>
#include <stdint.h>

void ijon_map_set(uint32_t addr);
void ijon_map_inc(uint32_t addr);
void ijon_max(uint32_t addr, uint64_t value);
void ijon_min(uint32_t addr, uint64_t value);

void ijon_xor_state(uint32_t value);
void ijon_push_state(uint32_t value);
void ijon_enable_feedback(void);
void ijon_disable_feedback(void);

uint32_t ijon_strdist(char *a, char *b);
uint32_t ijon_memdist(char *a, char *b, size_t len);
uint64_t ijon_simple_hash(uint64_t x);
uint32_t ijon_hashint(uint32_t old, uint32_t val);
uint32_t ijon_hashstr(uint32_t old, char *val);
uint32_t ijon_hashmem(uint32_t old, char *val, size_t len);
uint32_t ijon_hashstack(void);

/* Helpers below compile into the target's TU, which is instrumented; at -O0
 * they stay out of line and their branches became target edges (+3 guard
 * sites per IJON_SET, and hit counts that grow with call count). Own macro,
 * not the shim's __AFL_NO_COV: library TUs include this without the shim.
 * No-op at -O1+: the helpers fold away (_IJON_SITE handles long paths). */
#if defined(__has_attribute)
#if __has_attribute(no_sanitize_coverage)
#define _IJON_NO_COV __attribute__((no_sanitize_coverage))
#elif defined(__clang__)
#define _IJON_NO_COV __attribute__((no_sanitize("coverage")))
#endif
#endif
#ifndef _IJON_NO_COV
#define _IJON_NO_COV
#endif

/* Per-site id. Upstream calls ijon_hashstr(__LINE__, __FILE__) on every
 * annotation; this FNV-1a fold is constant at -O1+ for a literal path. */
_IJON_NO_COV static inline uint32_t _ijon_site(uint32_t line, const char *file) {
    uint32_t h = 2166136261u;
    for (; *file; file++) h = (h ^ (uint8_t)*file) * 16777619u;
    return h ^ (line * 0x9E3779B1u);
}

/* Same id, never inlined. clang folds the loop above for up to 100
 * characters; past that it was inlined as a loop, and sancov, which runs
 * after inlining, gave the target +2 guards per annotation. */
#define _IJON_FOLD_MAX 96

_IJON_NO_COV __attribute__((noinline, unused)) static uint32_t
_ijon_site_far(uint32_t line, const char *file) {
    return _ijon_site(line, file);
}

#define _IJON_SITE                                                        \
    (sizeof(__FILE__) - 1 <= _IJON_FOLD_MAX ? _ijon_site(__LINE__, __FILE__) \
                                            : _ijon_site_far(__LINE__, __FILE__))
#define _IJON_CONCAT2(x, y) x##y
#define _IJON_CONCAT(x, y) _IJON_CONCAT2(x, y)
#define _IJON_UNIQ_NAME() _IJON_CONCAT(_ijon_tmp_, __LINE__)

/* Functions, not ternaries in the caller: no caller branch, and each
 * argument is evaluated once (IJON_DIST(i++, 7) increments i once). */
_IJON_NO_COV static inline uint64_t _ijon_abs_dist(uint64_t x, uint64_t y) {
    return x < y ? y - x : x - y;
}

_IJON_NO_COV static inline int _ijon_bits(uint32_t x) {
    return x == 0 ? 0 : __builtin_clz(x);
}

#define IJON_SET(x) ijon_map_set(_IJON_SITE ^ (uint32_t)(x))
#define IJON_INC(x) ijon_map_inc(_IJON_SITE ^ (uint32_t)(x))
/* One or two arguments: IJON_MAX(x) or IJON_MAX(slot, x). */
#define _IJON_ARITY(_1, _2, NAME, ...) NAME
#define _IJON_MAX1(x) ijon_max(_IJON_SITE, (uint64_t)(x))
#define _IJON_MAX2(slot, x) ijon_max((uint32_t)(slot), (uint64_t)(x))
#define _IJON_MIN1(x) ijon_min(_IJON_SITE, (uint64_t)(x))
#define _IJON_MIN2(slot, x) ijon_min((uint32_t)(slot), (uint64_t)(x))
#define IJON_MAX(...) _IJON_ARITY(__VA_ARGS__, _IJON_MAX2, _IJON_MAX1)(__VA_ARGS__)
#define IJON_MIN(...) _IJON_ARITY(__VA_ARGS__, _IJON_MIN2, _IJON_MIN1)(__VA_ARGS__)
#define IJON_CMP(x, y) IJON_INC(__builtin_popcountll((uint64_t)(x) ^ (uint64_t)(y)))
#define IJON_DIST(x, y) IJON_MIN(_ijon_abs_dist((uint64_t)(x), (uint64_t)(y)))
#define IJON_STRDIST(x, y) IJON_SET(ijon_hashint(ijon_hashstack(), ijon_strdist(x, y)))
#define IJON_BITS(x) _ijon_bits((uint32_t)(x))

#define IJON_STATE(n) ijon_xor_state((uint32_t)(n))
#define IJON_ENABLE() ijon_enable_feedback()
#define IJON_DISABLE() ijon_disable_feedback()

#define IJON_HASH_INT(old, val) ijon_hashint((old), (val))
#define IJON_HASH_STR(old, str) ijon_hashstr((old), (str))
#define IJON_HASH_MEM(old, mem, len) ijon_hashmem((old), (char *)(mem), (len))
#define IJON_HASH_STACK(old) ijon_hashint((old), ijon_hashstack())

/* Upstream's IJON_CTX, with its name typos fixed. */
#define IJON_CTX(x)                                         \
    ({                                                      \
        uint32_t _ijon_h = _IJON_SITE;                      \
        ijon_xor_state(_ijon_h);                            \
        __typeof__(x) _IJON_UNIQ_NAME() = (x);              \
        ijon_xor_state(_ijon_h);                            \
        _IJON_UNIQ_NAME();                                  \
    })

#endif /* FUZZER_TOOL_IJON_H */
