/* Differential fuzz target: Krakken-2048's three implementations of one
 * sponge against each other.
 *
 * Krakken-2048 is an experimental 2048-bit SPN-ARX permutation (32 x 64-bit
 * words, 8 rounds, 9 layers per round) wrapped in a sponge with a 1280-bit
 * rate and 768-bit capacity. The challenge repository ships the same
 * construction three times over, which is the whole reason it is worth
 * fuzzing: a scalar reference, a hand-written AVX2 version, and a separate
 * streaming hasher. Hand-vectorised permutation layers are a classic home
 * for lane-crossing, rotate-amount and blend-mask bugs that only bite on
 * particular word positions, and sponge framing rewritten a second time is
 * a classic home for padding and block-boundary bugs.
 *
 *   family P  permutation   reference: krakken_permute_scalar_rounds
 *                          under test: krakken_permute_avx2_rounds
 *   family H  sponge hash   reference: krakken_hash_scalar
 *                          under test: krakken_hash_avx2
 *   family S  framing       reference: an independent chunked absorber in
 *                                      this file (explicit little-endian,
 *                                      modelled on the spec and on the
 *                                      repository's own khash streaming
 *                                      tool, not on krakken.c)
 *                          under test: krakken_hash_scalar, one shot
 *
 * Family S shares the permutation with its reference on purpose: what it
 * tests is the sponge *framing* — absorb loop, padding, squeeze — across a
 * chunk split the one-shot path never sees. Families P and H are the ones
 * that test two independent implementations of the permutation itself.
 *
 * Input layout (no mode byte — the payload is the input):
 *   family = (size + buf[0]) % 3, so both length and content mutations can
 *     reach every family. One family per exec: a single Krakken permutation
 *     costs ~120 us (the scalar reference measures 1.31 MB/s), so running
 *     all three per exec would cost ~1.6 ms and put the campaign under
 *     1000 execs/s. See docs/port-backlog.md § Krakken.
 *   family P: the first 256 bytes are the state, zero-padded if shorter;
 *     the round count is 1 + size % 8, so a mismatch can be localised to a
 *     round without a second target.
 *   family H: the message is the first KRAKKEN_DIFF_MAX_MSG bytes; the
 *     digest length cycles through the squeeze boundaries (32 / 159 / 160 /
 *     161 / 192) so the second squeeze block is exercised.
 *   family S: the message is the first KRAKKEN_DIFF_MAX_MSG bytes, fed to
 *     the reference in chunks of 1 + size % KRAKKEN_RATE bytes.
 *
 * Every byte string is a legal input: Krakken hashes arbitrary byte strings
 * and the permutation takes an arbitrary 2048-bit state, so there is no
 * reject path and no input is out of bounds.
 *
 * A mismatch raises SIGABRT (the shim rewrites abort() into a return),
 * reported by the runner as a crash. Agreement is the expected result and
 * returns 0.
 *
 * The AVX2 side is gated on a runtime CPU check: on a host without AVX2 the
 * P and H comparisons would be a SIGILL, which the runner cannot tell from
 * a finding. Without AVX2 those families still run their reference side, so
 * ASAN still sees the scalar code.
 *
 * Family S encodes the rate block explicitly little-endian. krakken.c reads
 * the state through a `union { uint64_t w[32]; uint8_t b[256]; }`, i.e. in
 * host byte order, so on a big-endian host the two disagree on every input.
 * That divergence is the upstream portability bug, documented in the
 * repository's own implementation notes, not something this target can
 * usefully rediscover once per exec — family S is compiled out there.
 *
 * Vendor the sources first (clones the challenge repository into
 * vendor/krakken/):
 *   tools/vendor_krakken.sh
 * Then build via the normal path:
 *   tools/build_targets.sh
 *
 * NOTE: `-include afl_shim.c` applies to EVERY .c on a command line, so
 * krakken.c and krakken_multi.c are compiled SEPARATELY, without the shim —
 * same discipline as lz4_read.c. See compile_krakken_objects() in
 * build_targets.sh.
 */
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "krakken.h"

/* AFL edge coverage — provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

/* Sponge geometry, from the Krakken specification. */
#define KRAKKEN_STATE_BYTES 256u
#define KRAKKEN_STATE_WORDS 32u
#define KRAKKEN_RATE 160u
#define KRAKKEN_ROUNDS 8
#define KRAKKEN_PAD_FIRST 0x06u
#define KRAKKEN_PAD_LAST 0x80u

/* Bound the per-exec work. Two full rate blocks plus the padded final block
 * exercises the absorb loop and every padding case; more only buys
 * permutations at ~120 us each. direct_lite runs in-process, so an
 * adversarial length must not be allowed to spin the whole campaign. */
#define KRAKKEN_DIFF_MAX_MSG 320u

/* Longest digest any family asks for (see KRAKKEN_DIFF_OUTLENS). */
#define KRAKKEN_DIFF_MAX_OUT 192u

#define KRAKKEN_DIFF_FAMILIES 3u

/* Digest lengths around the squeeze boundary: one short, the three cases
 * either side of a full rate block, and one that forces a second squeeze
 * permutation. */
static const size_t KRAKKEN_DIFF_OUTLENS[] = {32u, 159u, 160u, 161u, 192u};
#define KRAKKEN_DIFF_NOUTLENS (sizeof(KRAKKEN_DIFF_OUTLENS) / sizeof(KRAKKEN_DIFF_OUTLENS[0]))

#if defined(__x86_64__) || defined(__i386__)
#define KRAKKEN_DIFF_HAVE_AVX2_BUILD 1
#else
#define KRAKKEN_DIFF_HAVE_AVX2_BUILD 0
#endif

/* Resolve the CPU feature once, not per exec (Hard Rule 57). A host without
 * AVX2 would take SIGILL inside krakken_permute_avx2, which the runner
 * would report as a crash in the target rather than a missing feature. */
static int krakken_diff_avx2(void) {
#if KRAKKEN_DIFF_HAVE_AVX2_BUILD
    static int cached = -1;

    if (cached < 0) {
        __builtin_cpu_init();
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }

    return cached;
#else
    return 0;
#endif
}

/* ── family P: permutation, scalar vs AVX2 ───────────────────────
 *
 * The round count comes from the input so a disagreement is already
 * localised: round r fails and round r-1 does not.
 */
static void krakken_diff_permute(const unsigned char *buf, size_t size) {
    uint64_t ref[KRAKKEN_STATE_WORDS];
    uint64_t got[KRAKKEN_STATE_WORDS];
    size_t take = size < KRAKKEN_STATE_BYTES ? size : KRAKKEN_STATE_BYTES;
    int rounds = (int)(size % (size_t)KRAKKEN_ROUNDS) + 1;

    __afl_map_edge(0xC100);
    __afl_map_edge(0xC110u + (unsigned)rounds);

    memset(ref, 0, sizeof(ref));
    memcpy(ref, buf, take);
    memcpy(got, ref, sizeof(ref));

    krakken_permute_scalar_rounds(ref, rounds);

    if (!krakken_diff_avx2()) {
        __afl_map_edge(0xC101);
        return;
    }

#if KRAKKEN_DIFF_HAVE_AVX2_BUILD
    krakken_permute_avx2_rounds(got, rounds);

    if (memcmp(ref, got, sizeof(ref)) != 0) {
        __afl_map_edge(0xC102);
        raise(SIGABRT);
    }
#endif

    __afl_map_edge(0xC103);
}

/* ── family H: sponge hash, scalar vs AVX2 ───────────────────────── */
static void krakken_diff_hash(const unsigned char *buf, size_t size) {
    uint8_t ref[KRAKKEN_DIFF_MAX_OUT];
    uint8_t got[KRAKKEN_DIFF_MAX_OUT];
    size_t msglen = size < KRAKKEN_DIFF_MAX_MSG ? size : KRAKKEN_DIFF_MAX_MSG;
    size_t outlen = KRAKKEN_DIFF_OUTLENS[size % KRAKKEN_DIFF_NOUTLENS];

    __afl_map_edge(0xC200);
    __afl_map_edge(0xC210u + (unsigned)(size % KRAKKEN_DIFF_NOUTLENS));

    krakken_hash_scalar(ref, outlen, buf, msglen);

    if (!krakken_diff_avx2()) {
        __afl_map_edge(0xC201);
        return;
    }

#if KRAKKEN_DIFF_HAVE_AVX2_BUILD
    krakken_hash_avx2(got, outlen, buf, msglen);

    if (memcmp(ref, got, outlen) != 0) {
        __afl_map_edge(0xC202);
        raise(SIGABRT);
    }
#endif

    __afl_map_edge(0xC203);
}

/* ── family S: sponge framing, chunked reference vs one shot ──────
 *
 * An independent absorber. It keeps the state as 32 little-endian words and
 * never aliases it as bytes, so it pins the byte order the specification
 * states instead of the host order krakken.c inherits from its union.
 */
#if __BYTE_ORDER__ != __ORDER_BIG_ENDIAN__

typedef struct {
    uint64_t w[KRAKKEN_STATE_WORDS];
    uint8_t block[KRAKKEN_RATE];
    size_t used;
} krakken_sponge;

static void sponge_absorb_block(krakken_sponge *s) {
    size_t i;

    for (i = 0; i < KRAKKEN_RATE; i++) {
        s->w[i / 8] ^= (uint64_t)s->block[i] << (8 * (i % 8));
    }

    krakken_permute_scalar(s->w);
}

static void sponge_update(krakken_sponge *s, const unsigned char *in, size_t len) {
    while (len > 0) {
        size_t room = KRAKKEN_RATE - s->used;
        size_t take = len < room ? len : room;

        memcpy(s->block + s->used, in, take);
        s->used += take;
        in += take;
        len -= take;

        if (s->used < KRAKKEN_RATE) {
            continue;
        }

        sponge_absorb_block(s);
        s->used = 0;
    }
}

/* Always a final padded block, even on an exact rate multiple. */
static void sponge_final(krakken_sponge *s, uint8_t *out, size_t outlen) {
    size_t i;

    memset(s->block + s->used, 0, KRAKKEN_RATE - s->used);
    s->block[s->used] ^= KRAKKEN_PAD_FIRST;
    s->block[KRAKKEN_RATE - 1] ^= KRAKKEN_PAD_LAST;
    sponge_absorb_block(s);

    for (i = 0; i < outlen; i++) {
        out[i] = (uint8_t)(s->w[i / 8] >> (8 * (i % 8)));
    }
}

static void krakken_diff_stream(const unsigned char *buf, size_t size) {
    krakken_sponge s;
    uint8_t ref[32];
    uint8_t got[32];
    size_t msglen = size < KRAKKEN_DIFF_MAX_MSG ? size : KRAKKEN_DIFF_MAX_MSG;
    size_t chunk = (size % KRAKKEN_RATE) + 1;
    size_t off = 0;

    __afl_map_edge(0xC300);
    __afl_map_edge(0xC310u + (unsigned)(chunk % 8u));

    memset(&s, 0, sizeof(s));

    while (off < msglen) {
        size_t take = msglen - off < chunk ? msglen - off : chunk;

        sponge_update(&s, buf + off, take);
        off += take;
    }

    sponge_final(&s, ref, sizeof(ref));
    krakken_hash_scalar(got, sizeof(got), buf, msglen);

    if (memcmp(ref, got, sizeof(ref)) != 0) {
        __afl_map_edge(0xC301);
        raise(SIGABRT);
    }

    __afl_map_edge(0xC302);
}

#else /* big-endian: krakken.c's host-order state view is the known upstream
       * divergence, not a finding this target should raise per exec. */
static void krakken_diff_stream(const unsigned char *buf, size_t size) {
    (void)buf;
    (void)size;
    __afl_map_edge(0xC3FF);
}
#endif

__attribute__((visibility("default")))
int fuzz_krakken_diff(const unsigned char *buf, size_t size) {
    __afl_map_edge(0xC000);

    if (size == 0) {
        return 0;
    }

    switch (((size + buf[0]) % KRAKKEN_DIFF_FAMILIES)) {
        case 0:
            krakken_diff_permute(buf, size);
            break;
        case 1:
            krakken_diff_hash(buf, size);
            break;
        default:
            krakken_diff_stream(buf, size);
            break;
    }

    return 0;
}

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) {
    return fuzz_krakken_diff(buf, size);
}
