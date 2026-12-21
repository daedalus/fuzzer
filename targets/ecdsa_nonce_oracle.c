/* Fuzz target: ECDSA nonce oracle for the vendored libsecp256k1.
 *
 * Given a signature (r, s), digest e and private key x, the signing equation
 *     s = k^-1 (e + r x) mod n
 * solves for the nonce
 *     k = s^-1 (e + r x) mod n.
 *
 * Three independent properties are checked, each with the library as the
 * oracle for the nonce arithmetic in targets/ecdsa_nonce_oracle.c:
 *
 *   mode 0x01  differential: for arbitrary (r, s, e) the library verifier
 *              accepts the signature for Q = xG iff kG has x-coordinate r
 *              (mod n). A disagreement is a bug in the verifier or in the
 *              recovery arithmetic, and both sides are exercised on inputs
 *              the signer would never produce.
 *   mode 0x02  signer: signing the same message twice must recover the same
 *              nonce, and two different messages must never recover the
 *              same nonce (reuse leaks the key). Every recovered k must
 *              also reproduce its own r via kG.
 *   mode 0x04  synthesis: a nonce chosen by the fuzzer builds a valid
 *              signature that the verifier must accept, and recovery must
 *              return the chosen nonce (also for the high-s form).
 *
 * A violated invariant raises SIGABRT, which the runner reports as a crash.
 * Malformed input (invalid key, k = 0, s = 0, ...) returns 0: that is
 * expected, not a crash.
 *
 * Input layout:
 *   byte 0      mode bits
 *   bytes 1..32 x   secret key (invalid -> return 0)
 *   bytes 33..64 e  digest
 *   bytes 65..96 r
 *   bytes 97..128 s
 *   bytes 129..160 k (synthesis mode)
 *   bytes 161..  ignored
 *
 * Vendor the sources first (tools/vendor_secp256k1.sh -> $FUZZ_VENDOR_ROOT/
 * secp256k1), then build via tools/build_targets.sh. Same object discipline
 * as secp256k1_read.c: the library objects are compiled separately, without
 * the shim; only this wrapper TU gets -include afl_shim.c.
 */
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "secp256k1.h"
#include "int128_impl.h"  /* internal: 128-bit helpers for the scalar code */
#include "scalar_impl.h"  /* internal: scalar arithmetic, compiled into this TU */

/* AFL edge coverage — provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

/* Signing and pubkey creation need the ecmult_gen table, which the static
 * context does not carry. Build one context and reuse it across in-process
 * (direct_lite) execs, like ec_pubkey_diff does. */
static secp256k1_context *nonce_ctx = NULL;

static const secp256k1_context *get_ctx(void) {
    if (nonce_ctx == NULL) {
        nonce_ctx = secp256k1_context_create(SECP256K1_CONTEXT_SIGN);
    }
    return nonce_ctx;
}

/* Cap the payload so no path does unbounded work on adversarial lengths. */
#define NONCE_FUZZ_MAX_IN 512u
#define FIELD_SIZE 32u

/* Input offsets, see the layout above. */
#define OFF_X 1u
#define OFF_E 33u
#define OFF_R 65u
#define OFF_S 97u
#define OFF_K 129u

/* Copy at most 32 bytes, right-aligned and zero-padded, so short inputs
 * still yield a scalar instead of being rejected outright. */
static void take32(unsigned char out[FIELD_SIZE], const unsigned char *buf,
                   size_t size, size_t off) {
    memset(out, 0, FIELD_SIZE);
    if (off >= size) return;
    size_t n = size - off;
    if (n > FIELD_SIZE) n = FIELD_SIZE;
    memcpy(out + (FIELD_SIZE - n), buf + off, n);
}

static void load_scalar(secp256k1_scalar *out, const unsigned char *buf,
                        size_t size, size_t off) {
    unsigned char bytes[FIELD_SIZE];
    take32(bytes, buf, size, off);
    secp256k1_scalar_set_b32(out, bytes, NULL); /* reduces mod n */
}

/* Canonical secret key from the input; false when the scalar is 0 or >= n. */
static int load_key(secp256k1_scalar *x, unsigned char xb[FIELD_SIZE],
                    const unsigned char *buf, size_t size) {
    take32(xb, buf, size, OFF_X);
    return secp256k1_scalar_set_b32_seckey(x, xb);
}

/* k = s^-1 (e + r x) mod n. False when s = 0 (no inverse). */
static int recover_nonce(secp256k1_scalar *k, const secp256k1_scalar *r,
                         const secp256k1_scalar *s, const secp256k1_scalar *x,
                         const secp256k1_scalar *e) {
    secp256k1_scalar s_inv, r_x, sum;
    if (secp256k1_scalar_is_zero(s)) return 0;
    secp256k1_scalar_inverse(&s_inv, s);
    secp256k1_scalar_mul(&r_x, r, x);
    secp256k1_scalar_add(&sum, e, &r_x);
    secp256k1_scalar_mul(k, &s_inv, &sum);
    return 1;
}

/* r = (kG).x mod n; false for k = 0 or when the x-coordinate is 0. */
static int nonce_r(const secp256k1_context *ctx, secp256k1_scalar *r,
                   const secp256k1_scalar *k) {
    unsigned char kb[FIELD_SIZE], pub[65];
    size_t pub_len = sizeof(pub);
    secp256k1_pubkey pk;

    if (secp256k1_scalar_is_zero(k)) return 0;
    secp256k1_scalar_get_b32(kb, k);
    if (!secp256k1_ec_pubkey_create(ctx, &pk, kb)) return 0;
    if (!secp256k1_ec_pubkey_serialize(ctx, pub, &pub_len, &pk,
                                      SECP256K1_EC_UNCOMPRESSED))
        return 0;
    if (pub_len != sizeof(pub)) return 0;
    secp256k1_scalar_set_b32(r, pub + 1, NULL);
    return !secp256k1_scalar_is_zero(r);
}

/* Does kG have x-coordinate r (mod n)? This is exactly the ECDSA
 * verification equation for Q = xG, evaluated from the recovered k. */
static int nonce_matches_r(const secp256k1_context *ctx,
                           const secp256k1_scalar *k,
                           const secp256k1_scalar *r) {
    secp256k1_scalar rx;
    return nonce_r(ctx, &rx, k) && secp256k1_scalar_eq(&rx, r);
}

/* Library verification for Q = xG. Normalizes first: libsecp256k1 rejects
 * high-s signatures by policy, and normalization keeps r (k -> -k flips the
 * y sign, not the x-coordinate). */
static int signature_verifies(const secp256k1_context *ctx,
                              const secp256k1_scalar *r,
                              const secp256k1_scalar *s,
                              const secp256k1_scalar *e,
                              const secp256k1_scalar *x) {
    unsigned char compact[64], msg[FIELD_SIZE], xb[FIELD_SIZE];
    secp256k1_pubkey pk;
    secp256k1_ecdsa_signature sig, normalized;

    secp256k1_scalar_get_b32(compact, r);
    secp256k1_scalar_get_b32(compact + 32, s);
    secp256k1_scalar_get_b32(msg, e);
    secp256k1_scalar_get_b32(xb, x);
    if (!secp256k1_ec_pubkey_create(ctx, &pk, xb)) return 0;
    if (!secp256k1_ecdsa_signature_parse_compact(ctx, &sig, compact)) return 0;
    secp256k1_ecdsa_signature_normalize(ctx, &normalized, &sig);
    return secp256k1_ecdsa_verify(ctx, &normalized, msg, &pk);
}

/* Sign and split into (r, s); false on a library rejection or a zero part. */
static int sign_and_split(const secp256k1_context *ctx,
                          const unsigned char xb[FIELD_SIZE],
                          const unsigned char msg[FIELD_SIZE],
                          secp256k1_scalar *r, secp256k1_scalar *s) {
    secp256k1_ecdsa_signature sig;
    unsigned char compact[64];

    if (!secp256k1_ecdsa_sign(ctx, &sig, msg, xb, NULL, NULL)) {
        __afl_map_edge(0xA011);
        return 0;
    }
    secp256k1_ecdsa_signature_serialize_compact(ctx, compact, &sig);
    secp256k1_scalar_set_b32(r, compact, NULL);
    secp256k1_scalar_set_b32(s, compact + 32, NULL);
    return !secp256k1_scalar_is_zero(r) && !secp256k1_scalar_is_zero(s);
}

/* ── mode 0x01: recovery vs the verifier on arbitrary signatures ──── */
static void fuzz_recover_diff(const secp256k1_context *ctx,
                              const unsigned char *buf, size_t size,
                              const secp256k1_scalar *x) {
    secp256k1_scalar r, s, e, k;
    int matches = 0;

    load_scalar(&r, buf, size, OFF_R);
    load_scalar(&s, buf, size, OFF_S);
    load_scalar(&e, buf, size, OFF_E);

    int verifies = signature_verifies(ctx, &r, &s, &e, x);
    if (recover_nonce(&k, &r, &s, x, &e)) matches = nonce_matches_r(ctx, &k, &r);

    __afl_map_edge(0xA010u + (unsigned)verifies);
    __afl_map_edge(0xA020u + (unsigned)matches);
    if (verifies != matches) raise(SIGABRT);
}

/* ── mode 0x02: nonce hygiene of the signer ────────────────────────── */
static void fuzz_signer(const secp256k1_context *ctx,
                        const unsigned char *buf, size_t size,
                        const secp256k1_scalar *x,
                        const unsigned char xb[FIELD_SIZE]) {
    unsigned char msg1[FIELD_SIZE], msg2[FIELD_SIZE];
    secp256k1_scalar e1, e2, k1, k1b, k2, r, s;

    take32(msg1, buf, size, OFF_E);
    memcpy(msg2, msg1, FIELD_SIZE);
    msg2[0] ^= 0x01u; /* guarantees a different digest scalar */
    secp256k1_scalar_set_b32(&e1, msg1, NULL);
    secp256k1_scalar_set_b32(&e2, msg2, NULL);

    if (!sign_and_split(ctx, xb, msg1, &r, &s)) return;
    if (!recover_nonce(&k1, &r, &s, x, &e1)) return;
    if (!nonce_matches_r(ctx, &k1, &r)) raise(SIGABRT);

    /* Deterministic signer: same key + message => same nonce. */
    if (!sign_and_split(ctx, xb, msg1, &r, &s)) return;
    if (!recover_nonce(&k1b, &r, &s, x, &e1)) return;
    if (!secp256k1_scalar_eq(&k1, &k1b)) raise(SIGABRT);

    /* Different message: a reused nonce would leak the key. */
    if (!sign_and_split(ctx, xb, msg2, &r, &s)) return;
    if (!recover_nonce(&k2, &r, &s, x, &e2)) return;
    if (!nonce_matches_r(ctx, &k2, &r)) raise(SIGABRT);
    if (secp256k1_scalar_eq(&k1, &k2)) raise(SIGABRT);
}

/* ── mode 0x04: synthesize a valid signature from a chosen nonce ──── */
static void fuzz_synthesis(const secp256k1_context *ctx,
                           const unsigned char *buf, size_t size,
                           const secp256k1_scalar *x) {
    secp256k1_scalar k, k_inv, e, r, s, r_x, sum, k2, s_high;
    unsigned char kb[FIELD_SIZE];

    take32(kb, buf, size, OFF_K);
    if (!secp256k1_scalar_set_b32_seckey(&k, kb)) return;
    load_scalar(&e, buf, size, OFF_E);
    if (!nonce_r(ctx, &r, &k)) return;

    /* s = k^-1 (e + r x) is valid by construction for Q = xG. */
    secp256k1_scalar_inverse(&k_inv, &k);
    secp256k1_scalar_mul(&r_x, &r, x);
    secp256k1_scalar_add(&sum, &e, &r_x);
    secp256k1_scalar_mul(&s, &k_inv, &sum);
    if (secp256k1_scalar_is_zero(&s)) return;

    if (!signature_verifies(ctx, &r, &s, &e, x)) raise(SIGABRT);
    if (!recover_nonce(&k2, &r, &s, x, &e)) raise(SIGABRT);
    if (!secp256k1_scalar_eq(&k2, &k)) raise(SIGABRT);

    /* High-s form: r is unchanged, so recovery must still match r. */
    secp256k1_scalar_negate(&s_high, &s);
    if (!recover_nonce(&k2, &r, &s_high, x, &e)) raise(SIGABRT);
    if (!nonce_matches_r(ctx, &k2, &r)) raise(SIGABRT);
}

__attribute__((visibility("default")))
int fuzz_ecdsa_nonce(const unsigned char *buf, size_t size) {
    secp256k1_scalar x;
    unsigned char xb[FIELD_SIZE];
    const secp256k1_context *ctx = get_ctx();

    __afl_map_edge(0xA000);
    if (size == 0) {
        __afl_map_edge(0xA001);
        return 0;
    }
    if (size > NONCE_FUZZ_MAX_IN) size = NONCE_FUZZ_MAX_IN;
    if (ctx == NULL) {
        __afl_map_edge(0xA007);
        return 0;
    }
    if (!load_key(&x, xb, buf, size)) {
        __afl_map_edge(0xA002);
        return 0;
    }

    unsigned char mode = buf[0];
    if (mode & 0x01u) {
        __afl_map_edge(0xA003);
        fuzz_recover_diff(ctx, buf, size, &x);
    }
    if (mode & 0x02u) {
        __afl_map_edge(0xA004);
        fuzz_signer(ctx, buf, size, &x, xb);
    }
    if (mode & 0x04u) {
        __afl_map_edge(0xA005);
        fuzz_synthesis(ctx, buf, size, &x);
    }
    __afl_map_edge(0xA006);
    return 0;
}

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) {
    return fuzz_ecdsa_nonce(buf, size);
}
