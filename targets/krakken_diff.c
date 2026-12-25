/* Differential fuzz target: every Krakken-2048 implementation the challenge
 * repository ships, against each other, in one target.
 *
 * Krakken-2048 is an experimental 2048-bit SPN-ARX permutation (32 x 64-bit
 * words, 8 rounds, 9 layers per round) wrapped in a sponge with a 1280-bit
 * rate and 768-bit capacity. The challenge repository implements it four
 * times over, which is the whole reason it is worth fuzzing. Hand-vectorised
 * permutation layers are a classic home for lane-crossing, rotate-amount and
 * blend-mask bugs that only bite on particular word positions, and sponge
 * framing rewritten a second time is a classic home for padding and
 * block-boundary bugs.
 *
 *   krakken.c                     scalar permutation + one-shot sponge
 *                                 --> the reference for every family
 *   krakken_multi.c               hand-written AVX2 permutation + sponge
 *   krakken_faster_lattitude_3.c  AVX2 + AES-NI, with a separate unrolled
 *                                 eight-round code path. Exports the same
 *                                 four symbols as krakken_multi.c, so the
 *                                 build renames them to krakken_v3_*
 *                                 (objcopy --redefine-sym); upstream's own
 *                                 comparison test does not cover it at all.
 *   tools/khash/khash.c           streaming framing: its own absorb loop
 *                                 over a 64 KiB read buffer with a
 *                                 pending/used carry. Its copies of
 *                                 krakken.c / krakken_multi.c are
 *                                 byte-identical to the top-level ones, so
 *                                 only the framing here is new; it is
 *                                 #included because hash_file() is static,
 *                                 and driven through fmemopen().
 *
 * One family per exec, selected by (size + buf[0]) % 3 so both length and
 * content mutations can reach every family. A single Krakken permutation
 * costs ~120 us (the scalar reference measures 1.31 MB/s), so running every
 * family per exec would put the campaign near 300 execs/s.
 *
 *   family P  permutation   reference krakken_permute_scalar_rounds
 *                           vs krakken_permute_avx2_rounds, krakken_v3_permute_rounds
 *   family H  sponge hash   reference krakken_hash_scalar
 *                           vs krakken_hash_avx2, krakken_v3_hash
 *   family S  framing       reference: an independent chunked absorber in
 *                           this file (explicit little-endian, modelled on
 *                           the spec, not on krakken.c)
 *                           vs krakken_hash_scalar one-shot, and khash's
 *                           hash_file() over fmemopen
 *
 * Family S shares the permutation with everything it compares on purpose:
 * what it tests is the sponge *framing* — absorb loop, padding, squeeze —
 * across a chunk split the one-shot path never sees. It deliberately leaves
 * KHASH_HAVE_AVX2 undefined so khash selects the scalar permutation: the
 * AVX2 permutation is family P's and family H's variable, and mixing it in
 * here would mean a disagreement no longer localises to the framing.
 *
 * Input layout (no mode byte — the payload is the input):
 *   family P: the first 256 bytes are the state, zero-padded if shorter;
 *     the round count is 1 + size % 8, so a mismatch can be localised to a
 *     round without a second target.
 *   family H: the message is the first KRAKKEN_DIFF_MAX_MSG bytes; the
 *     digest length cycles through the squeeze boundaries (32 / 159 / 160 /
 *     161 / 192) so the second squeeze block is exercised.
 *   family S: the message is the first KRAKKEN_DIFF_MAX_MSG bytes, fed to
 *     the harness reference in chunks of 1 + size % KRAKKEN_RATE bytes.
 *
 * Every byte string is a legal input: Krakken hashes arbitrary byte strings
 * and the permutation takes an arbitrary 2048-bit state, so there is no
 * reject path and no input is out of bounds.
 *
 * A mismatch raises SIGABRT (the shim rewrites abort() into a return),
 * reported by the runner as a crash. Agreement is the expected result and
 * returns 0.
 *
 * The AVX2 implementations are gated on a runtime CPU check: on a host
 * without AVX2 those comparisons would be a SIGILL, which the runner cannot
 * tell from a finding. The AES-NI sub-path inside the v3 implementation has
 * its own runtime gate upstream. Without AVX2 every family still runs its
 * reference side, so ASAN still sees the scalar code.
 *
 * Family S encodes the rate block explicitly little-endian. krakken.c reads
 * the state through a `union { uint64_t w[32]; uint8_t b[256]; }`, i.e. in
 * host byte order, so on a big-endian host the two disagree on every input.
 * That divergence is the upstream portability bug, documented in the
 * repository's own implementation notes, not something this target should
 * rediscover once per exec — family S is compiled out there.
 *
 * Known gap: khash's pending/used carry only runs when one fread returns
 * less than a whole rate block, which needs a message over its 64 KiB read
 * buffer — ~410 permutations, far past KRAKKEN_DIFF_MAX_MSG. Family S
 * therefore covers khash's absorb, padding and squeeze, not its carry. The
 * harness reference does cover arbitrary chunk splits.
 *
 * Vendor the sources first (clones the challenge repository into
 * vendor/krakken/):
 *   tools/vendor_krakken.sh
 * Then build via the normal path:
 *   tools/build_targets.sh
 *
 * NOTE: `-include afl_shim.c` applies to EVERY .c on a command line, so
 * krakken.c, krakken_multi.c and krakken_faster_lattitude_3.c are compiled
 * SEPARATELY, without the shim — same discipline as lz4_read.c. khash.c is
 * #included into this translation unit instead, so it is instrumented with
 * the harness and adds no .c to the command line. See
 * compile_krakken_objects() in build_targets.sh.
 */
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "krakken.h"

/* khash's streaming hasher. hash_file() is static upstream, so the whole
 * translation unit comes in here; its main() is renamed out of the way. */
#define main krakken_khash_main_unused
#include "tools/khash/khash.c"
#undef main

/* krakken_faster_lattitude_3.c, renamed by the build so it can be linked
 * beside krakken_multi.c (both export the krakken_*_avx2 names). */
void krakken_v3_permute_rounds(uint64_t state[32], int rounds);
void krakken_v3_hash(uint8_t *out, size_t outlen, const uint8_t *in, size_t inlen);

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
 * AVX2 would take SIGILL inside the vectorised implementations, which the
 * runner would report as a crash in the target rather than a missing
 * feature. */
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

/* ── Oracles ──────────────────────────────────────────────────────
 *
 * One comparison per implementation under test, each with its own edge so
 * the crash says which one disagreed.
 */
static void expect_state(const uint64_t *ref, const uint64_t *got, unsigned edge) {
    if (memcmp(ref, got, KRAKKEN_STATE_WORDS * sizeof(uint64_t)) == 0) {
        return;
    }

    __afl_map_edge(edge);
    raise(SIGABRT);
}

static void expect_digest(const uint8_t *ref, const uint8_t *got, size_t n, unsigned edge) {
    if (memcmp(ref, got, n) == 0) {
        return;
    }

    __afl_map_edge(edge);
    raise(SIGABRT);
}

/* ── family P: permutation, scalar vs AVX2 vs AVX2+AES-NI ─────────
 *
 * The round count comes from the input so a disagreement is already
 * localised: round r fails and round r-1 does not.
 */
static void krakken_diff_permute(const unsigned char *buf, size_t size) {
    uint64_t ref[KRAKKEN_STATE_WORDS];
    uint64_t avx2[KRAKKEN_STATE_WORDS];
    uint64_t v3[KRAKKEN_STATE_WORDS];
    size_t take = size < KRAKKEN_STATE_BYTES ? size : KRAKKEN_STATE_BYTES;
    int rounds = (int)(size % (size_t)KRAKKEN_ROUNDS) + 1;

    __afl_map_edge(0xC100);
    __afl_map_edge(0xC110u + (unsigned)rounds);

    memset(ref, 0, sizeof(ref));
    memcpy(ref, buf, take);
    memcpy(avx2, ref, sizeof(ref));
    memcpy(v3, ref, sizeof(ref));

    krakken_permute_scalar_rounds(ref, rounds);

    if (!krakken_diff_avx2()) {
        __afl_map_edge(0xC101);
        return;
    }

#if KRAKKEN_DIFF_HAVE_AVX2_BUILD
    krakken_permute_avx2_rounds(avx2, rounds);
    expect_state(ref, avx2, 0xC102);

    krakken_v3_permute_rounds(v3, rounds);
    expect_state(ref, v3, 0xC104);
#endif

    __afl_map_edge(0xC103);
}

/* ── family H: sponge hash, scalar vs AVX2 vs AVX2+AES-NI ─────────── */
static void krakken_diff_hash(const unsigned char *buf, size_t size) {
    uint8_t ref[KRAKKEN_DIFF_MAX_OUT];
    uint8_t avx2[KRAKKEN_DIFF_MAX_OUT];
    uint8_t v3[KRAKKEN_DIFF_MAX_OUT];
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
    krakken_hash_avx2(avx2, outlen, buf, msglen);
    expect_digest(ref, avx2, outlen, 0xC202);

    krakken_v3_hash(v3, outlen, buf, msglen);
    expect_digest(ref, v3, outlen, 0xC204);
#endif

    __afl_map_edge(0xC203);
}

/* ── family S: sponge framing ─────────────────────────────────────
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

/* khash hashes a FILE*, so the message is handed to it as a memory stream.
 * A failed fmemopen (a zero-length mapping is implementation-defined) is
 * skipped rather than reported: it is not the target's bug. */
static int khash_digest(const unsigned char *buf, size_t len, uint8_t out[HASH_BYTES]) {
    FILE *stream = fmemopen((void *)(uintptr_t)buf, len, "rb");
    int rc;

    if (!stream) {
        return -1;
    }

    rc = hash_file(stream, out);
    fclose(stream);

    return rc;
}

static void krakken_diff_stream(const unsigned char *buf, size_t size) {
    krakken_sponge s;
    uint8_t ref[HASH_BYTES];
    uint8_t oneshot[HASH_BYTES];
    uint8_t streamed[HASH_BYTES];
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

    krakken_hash_scalar(oneshot, sizeof(oneshot), buf, msglen);
    expect_digest(ref, oneshot, sizeof(ref), 0xC301);

    if (khash_digest(buf, msglen, streamed) == 0) {
        expect_digest(ref, streamed, sizeof(ref), 0xC303);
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
