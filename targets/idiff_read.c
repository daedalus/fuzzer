/* idiff_read.c -- impossible-differential certificate oracle for a 4-round toy SPN.
 *
 * The cipher is the 16-bit SPN of src/fuzzer_tool/core/impossible_diff.py:
 *   4 words of 4 bits, PRESENT 4-bit S-box, cyclic binary diffusion
 *   y_i = x_i ^ x_{i+1} ^ x_{i+2} (i mod 4), round key rotl_nibbles(master, r)
 *   XORed after the mix (SubWords -> Mix -> AddRoundKey).
 *
 * Over the middle rounds 1..2 the following truncated differentials are
 * impossible (found by tools/impossible_diff.py search):
 *   diff after round 0  == 0x9909
 *   diff before round 3 == one active nibble == 1 at any of the 4 positions
 * A pair that satisfies both would prove that a bijective S-box mapped a nonzero
 * difference to zero, or that the diffusion or round structure is broken.
 *
 * Input: the first 2 bytes are the plaintext, little endian. A violation prints
 * the witness pair and raises SIGABRT. Correct implementations never fire for
 * any of the 65536 plaintexts; `idiff_read exh` sweeps all of them.
 *
 * Falsification build (tests only): -DIDIFF_BUG makes the S-box non-bijective
 * (sbox[15] = sbox[14]); plaintext 0x1bb4 (bytes b4 1b) then fires with key
 * 0x1234. Build with tools/build_targets.sh (clang, ASAN, afl_shim).
 */
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* AFL edge coverage -- provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

#define IDIFF_WORDS 4u
#define IDIFF_WORD_BITS 4u
#define IDIFF_WORD_MASK 0xFu
#ifndef IDIFF_MASTER_KEY
#define IDIFF_MASTER_KEY 0x1234u
#endif

/* Impossible differentials over middle rounds 1..2 (r_before=1, r_mid=2). */
#define IDIFF_PLAINTEXT_DIFF 0x0001u
#define IDIFF_ALPHA 0x9909u
#define IDIFF_BETA_COUNT 4u
static const uint16_t IDIFF_BETAS[IDIFF_BETA_COUNT] = {
    0x0001u, 0x0010u, 0x0100u, 0x1000u,
};

/* PRESENT 4-bit S-box. */
static uint8_t g_sbox[16] = {
    0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
    0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2,
};

/* Fault injection for the oracle's falsification test only. */
static void init_sbox(void) {
#ifdef IDIFF_BUG
    g_sbox[15] = g_sbox[14];
#endif
}

static uint16_t sub_words(uint16_t state) {
    uint16_t out = 0;
    for (unsigned i = 0; i < IDIFF_WORDS; i++) {
        unsigned w = (state >> (IDIFF_WORD_BITS * i)) & IDIFF_WORD_MASK;
        out |= (uint16_t)((uint16_t)g_sbox[w] << (IDIFF_WORD_BITS * i));
    }
    return out;
}

static uint16_t mix_words(uint16_t state) {
    uint16_t out = 0;
    for (unsigned i = 0; i < IDIFF_WORDS; i++) {
        unsigned a = (state >> (IDIFF_WORD_BITS * i)) & IDIFF_WORD_MASK;
        unsigned b = (state >> (IDIFF_WORD_BITS * ((i + 1u) % IDIFF_WORDS))) & IDIFF_WORD_MASK;
        unsigned c = (state >> (IDIFF_WORD_BITS * ((i + 2u) % IDIFF_WORDS))) & IDIFF_WORD_MASK;
        out |= (uint16_t)((uint16_t)(a ^ b ^ c) << (IDIFF_WORD_BITS * i));
    }
    return out;
}

static uint16_t round_key(unsigned round) {
    unsigned shift = (round % IDIFF_WORDS) * IDIFF_WORD_BITS;
    if (shift == 0u) {
        return (uint16_t)IDIFF_MASTER_KEY;
    }
    return (uint16_t)(((IDIFF_MASTER_KEY << shift) | (IDIFF_MASTER_KEY >> (16u - shift))) & 0xFFFFu);
}

static uint16_t round_fn(uint16_t state, unsigned round) {
    return (uint16_t)(mix_words(sub_words(state)) ^ round_key(round));
}

static uint16_t crypt_rounds(uint16_t state, unsigned rounds) {
    for (unsigned r = 0; r < rounds; r++) {
        state = round_fn(state, r);
    }
    return state;
}

/* Returns the violating beta, or 0 when this plaintext is clean. */
static uint16_t violation_beta(uint16_t plaintext) {
    uint16_t other = (uint16_t)(plaintext ^ IDIFF_PLAINTEXT_DIFF);

    uint16_t after0 = crypt_rounds(plaintext, 1u);
    uint16_t after0b = crypt_rounds(other, 1u);
    if ((uint16_t)(after0 ^ after0b) != IDIFF_ALPHA) {
        return 0;
    }
    __afl_map_edge(0x4101u);

    uint16_t before3 = crypt_rounds(plaintext, 3u);
    uint16_t before3b = crypt_rounds(other, 3u);
    uint16_t diff = (uint16_t)(before3 ^ before3b);
    for (unsigned i = 0; i < IDIFF_BETA_COUNT; i++) {
        if (diff == IDIFF_BETAS[i]) {
            __afl_map_edge(0x4200u + i);
            return diff;
        }
    }
    return 0;
}

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) {
    init_sbox();
    uint16_t plaintext = 0;
    if (buf && size >= 1u) {
        plaintext |= (uint16_t)buf[0];
    }
    if (buf && size >= 2u) {
        plaintext |= (uint16_t)((uint16_t)buf[1] << 8);
    }
    __afl_map_edge(0x4000u);
    uint16_t beta = violation_beta(plaintext);
    if (beta != 0) {
        fprintf(stderr,
                "IMPOSSIBLE DIFFERENTIAL: plaintext=0x%04x plaintext'=0x%04x "
                "alpha=0x%04x beta=0x%04x key=0x%04x\n",
                plaintext, (uint16_t)(plaintext ^ IDIFF_PLAINTEXT_DIFF),
                IDIFF_ALPHA, beta, (unsigned)IDIFF_MASTER_KEY);
        raise(SIGABRT);
    }
    return 0;
}

int main(int argc, char **argv) {
    init_sbox();
    if (argc > 1 && strcmp(argv[1], "exh") == 0) {
        unsigned violations = 0;
        for (unsigned p = 0; p < 0x10000u; p++) {
            uint16_t beta = violation_beta((uint16_t)p);
            if (beta != 0) {
                if (violations < 8u) {
                    printf("violation: plaintext=0x%04x beta=0x%04x\n", p, beta);
                }
                violations++;
            }
        }
        printf("violations=%u\n", violations);
        return violations ? 1 : 0;
    }
    unsigned char buf[256];
    FILE *f = stdin;
    if (argc > 1) {
        f = fopen(argv[1], "rb");
        if (!f) {
            return 1;
        }
    }
    size_t n = fread(buf, 1, sizeof buf, f);
    if (f != stdin) {
        fclose(f);
    }
    return fuzz_shm_run(buf, n);
}
