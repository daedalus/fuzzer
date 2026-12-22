/* Fuzz target for OpenSSL libcrypto (vendored, 4.1.x) — DER decoders
 * for X.509 certificates, CRLs, CSRs, PKCS#7 and keys, plus the printers
 * and re-encoders reachable from a parsed object -- and libssl, with the
 * operations behind the decoders (see "Deep surfaces").
 *
 * Modeled on sqlite_read.c: same __afl_map_edge landmark scheme, same
 * fuzz_shm_run entry point for direct_lite mode, same "bound the work"
 * discipline.
 *
 * Input layout: NONE for DER. The input IS the blob, fed to every decoder.
 *
 * No mode-selector byte (unlike lz4_read.c): the DER mutators are gated on
 *
 *   core/operator_registry.py: _sniff_der(d) — SEQUENCE/SET tag at d[0]
 *
 * A prefix byte would shift the tag to offset 1, the sniffer would never
 * fire, and certificates would be mutated as flat bytes. Each decoder
 * rejects foreign structures in a few bytes, so trying all of them costs
 * little and lets one corpus cover every surface.
 *
 * Contract under test: d2i_* return NULL on malformed input; printers and
 * i2d_* handle any object d2i_* accepted. A SIGSEGV or ASAN report here is
 * a library bug; a NULL return is a pass.
 *
 * Bounds (direct_lite runs in-process: a leak or hang kills the campaign):
 *   - input capped at OPENSSL_FUZZ_MAX_IN
 *   - every decoded object freed on every path
 *   - error queue cleared per exec (it grows per failed decode otherwise)
 *   - printers write to a null BIO: no I/O, no buffer growth
 *
 * Vendor the sources first (extracts to vendor/openssl/):
 *   tools/vendor_openssl.sh
 *
 * Then build via the normal path, which configures libcrypto.a out of tree
 * under $FUZZ_BUILD_ROOT/openssl/build<suffix>/ and handles ASAN/cmplog:
 *   tools/build_targets.sh
 *
 * NOTE: `-include afl_shim.c` applies to EVERY .c on the command line, so
 * libcrypto is built in its own pass, without the shim (see lz4_read.c).
 */
#define OPENSSL_SUPPRESS_DEPRECATED /* RSA_* */
#include <stddef.h>
#include <stdint.h>

#include <openssl/bio.h>
#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pkcs7.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

/* AFL edge coverage — provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

/* Certificates and chains rarely exceed this; bounds bignum print cost. */
#define OPENSSL_FUZZ_MAX_IN (16u * 1024u)

/* IJON (--ijon): element counts are not coverage -- a certificate with 3
 * or 30 extensions walks the same decoder edges. One max slot per count,
 * direct (no hashing, no aliasing in 512 slots), value min(n, CAP) + 1:
 * bounded (no reward for bloat past CAP), and n = 0 still registers.
 * A negative n (absent stack: unsigned PKCS#7, CRL without revoked list)
 * is not a count and sets nothing. Inert without --ijon; compiled out
 * without the shim; the helper adds no guard sites. */
enum ossl_ijon_slot {
    OSSL_IJON_CERT_EXT = 0,
    OSSL_IJON_CERT_SUBJ,
    OSSL_IJON_CERT_ISS,
    OSSL_IJON_CRL_REV,
    OSSL_IJON_CRL_EXT,
    OSSL_IJON_REQ_ATTR,
    OSSL_IJON_REQ_SUBJ,
    OSSL_IJON_P7_SIGNERS,
    OSSL_IJON_KEY_BITS, /* bits / 64 */
    OSSL_IJON_CHAIN,
    OSSL_IJON_CMS_SIGNERS,
    OSSL_IJON_CMS_RECIPS,
    OSSL_IJON_P12_BAGS,
    OSSL_IJON_OCSP_RESP,
    OSSL_IJON_ASN1_DEPTH,
    OSSL_IJON_TLS_MSGS,
    OSSL_IJON_CONF_VALUES,
    OSSL_IJON_QUIC_STREAMS,
};
#define OSSL_IJON_CAP 256
#if defined(__AFL_EDGE) && __AFL_EDGE
__AFL_NO_COV static void ossl_ijon(enum ossl_ijon_slot slot, int n) {
    if (n < 0) return;
    ijon_max((uint32_t)slot, (uint64_t)(n < OSSL_IJON_CAP ? n : OSSL_IJON_CAP) + 1u);
}
#else
#define ossl_ijon(slot, n) ((void)(n))
#define __AFL_NO_COV
#endif

/* Shared sink for all printers; created once in openssl_init(). */
static BIO *g_null_bio;

static void deep_init(void);

static int openssl_init(void) {
    if (g_null_bio) return 1;

    /* No config file: the fuzzer's environment must not steer the target. */
    OPENSSL_init_crypto(OPENSSL_INIT_NO_LOAD_CONFIG, NULL);
    deep_init(); /* before any decode: a parsed key would seed the real RNG */
    g_null_bio = BIO_new(BIO_s_null());
    return g_null_bio != NULL;
}

/* Re-encode a decoded object; i2d must accept anything d2i accepted. */
#define ROUND_TRIP(i2d_fn, obj, edge)                 \
    do {                                              \
        unsigned char *der_out = NULL;                \
        int n = i2d_fn((obj), &der_out);              \
        __afl_map_edge((edge) + (n > 0 ? 1u : 0u));   \
        OPENSSL_free(der_out);                        \
    } while (0)

/* ── X.509 certificate ───────────────────────────────────────────── */
static void fuzz_x509(const unsigned char *buf, size_t size) {
    const unsigned char *p = buf;
    X509 *x = d2i_X509(NULL, &p, (long)size);
    if (!x) { __afl_map_edge(0x6100); return; }
    __afl_map_edge(0x6101);
    ossl_ijon(OSSL_IJON_CERT_EXT, X509_get_ext_count(x));
    ossl_ijon(OSSL_IJON_CERT_SUBJ, X509_NAME_entry_count(X509_get_subject_name(x)));
    ossl_ijon(OSSL_IJON_CERT_ISS, X509_NAME_entry_count(X509_get_issuer_name(x)));

    X509_print(g_null_bio, x);
    ROUND_TRIP(i2d_X509, x, 0x6102);

    /* Public key decode: SPKI algorithm dispatch (RSA/EC/DSA/ED*...). */
    EVP_PKEY *pk = X509_get_pubkey(x);
    __afl_map_edge(0x6104 + (pk ? 1u : 0u));
    EVP_PKEY_free(pk);

    /* Extension cache: basicConstraints, keyUsage, SKID/AKID, policies. */
    __afl_map_edge(0x6106 + (X509_check_ca(x) > 0 ? 1u : 0u));
    X509_free(x);
}

/* ── X.509 CRL ───────────────────────────────────────────────────── */
static void fuzz_crl(const unsigned char *buf, size_t size) {
    const unsigned char *p = buf;
    X509_CRL *crl = d2i_X509_CRL(NULL, &p, (long)size);
    if (!crl) { __afl_map_edge(0x6200); return; }
    __afl_map_edge(0x6201);
    ossl_ijon(OSSL_IJON_CRL_REV, sk_X509_REVOKED_num(X509_CRL_get_REVOKED(crl)));
    ossl_ijon(OSSL_IJON_CRL_EXT, X509_CRL_get_ext_count(crl));

    X509_CRL_print(g_null_bio, crl);
    ROUND_TRIP(i2d_X509_CRL, crl, 0x6202);
    X509_CRL_free(crl);
}

/* ── PKCS#10 certificate request ─────────────────────────────────── */
static void fuzz_req(const unsigned char *buf, size_t size) {
    const unsigned char *p = buf;
    X509_REQ *req = d2i_X509_REQ(NULL, &p, (long)size);
    if (!req) { __afl_map_edge(0x6300); return; }
    __afl_map_edge(0x6301);
    ossl_ijon(OSSL_IJON_REQ_ATTR, X509_REQ_get_attr_count(req));
    ossl_ijon(OSSL_IJON_REQ_SUBJ, X509_NAME_entry_count(X509_REQ_get_subject_name(req)));

    X509_REQ_print(g_null_bio, req);
    ROUND_TRIP(i2d_X509_REQ, req, 0x6302);
    X509_REQ_free(req);
}

/* ── PKCS#7 / CMS-like container ─────────────────────────────────── */
static void fuzz_pkcs7(const unsigned char *buf, size_t size) {
    const unsigned char *p = buf;
    PKCS7 *p7 = d2i_PKCS7(NULL, &p, (long)size);
    if (!p7) { __afl_map_edge(0x6400); return; }
    __afl_map_edge(0x6401);
    ossl_ijon(OSSL_IJON_P7_SIGNERS, sk_PKCS7_SIGNER_INFO_num(PKCS7_get_signer_info(p7)));

    PKCS7_print_ctx(g_null_bio, p7, 0, NULL);
    ROUND_TRIP(i2d_PKCS7, p7, 0x6402);
    PKCS7_free(p7);
}

/* ── Keys: PKCS#8 / traditional private, SPKI public ─────────────── */
static void fuzz_keys(const unsigned char *buf, size_t size) {
    const unsigned char *p = buf;
    EVP_PKEY *priv = d2i_AutoPrivateKey(NULL, &p, (long)size);
    __afl_map_edge(0x6500 + (priv ? 1u : 0u));
    EVP_PKEY_free(priv);

    p = buf;
    EVP_PKEY *pub = d2i_PUBKEY(NULL, &p, (long)size);
    __afl_map_edge(0x6502 + (pub ? 1u : 0u));
    EVP_PKEY_free(pub);
}

/* ══ Deep surfaces ═══════════════════════════════════════════════════
 * What lies behind the decoders: verify, decrypt, sign, key ops, text
 * formats, raw crypto, TLS. Routing is by content; DER is never prefixed:
 *
 *   data[0]      surface
 *   '0' '1'      DER stream: object, then optional certs / CRLs / key
 *   printable    text: PEM, conf, S/MIME
 *   14-17 03/fe  TLS / DTLS records -> OpenSSL's own client + server
 *   other        g_binary[(data[0] & 0x7f) % N], payload = data + 1
 *
 * Breadth comes from OpenSSL's fuzz/ harnesses, compiled from the vendored
 * tree with FuzzerTestOneInput renamed to ossl_h_<name>. References are
 * weak: a harness missing from an older release is skipped.
 *
 * Link with -Wl,--wrap for each __wrap_* below: they stop input from
 * opening files (.include /dev/zero), setting KDF cost (2^31 PBKDF2
 * rounds), and reading the wall clock.
 *
 * -DOSSL_DECODERS_ONLY drops this half (tests/test_openssl_ijon.py links
 * a fake libcrypto that has only the decoders). */
#ifndef OSSL_DECODERS_ONLY
#include <string.h>
#include <time.h>

#include <openssl/asn1.h>
#include <openssl/bn.h>
#include <openssl/cms.h>
#include <openssl/conf.h>
#include <openssl/core_names.h>
#include <openssl/ec.h>
#include <openssl/encoder.h>
#include <openssl/hpke.h>
#include <openssl/http.h>
#include <openssl/kdf.h>
#include <openssl/ocsp.h>
#include <openssl/pem.h>
#include <openssl/pkcs12.h>
#include <openssl/provider.h>
#include <openssl/rand.h>
#include <openssl/rsa.h>
#include <openssl/srp.h>
#include <openssl/ssl.h>
#include <openssl/store.h>
#include <openssl/ts.h>
#include <openssl/ui.h>
#if __has_include(<openssl/ech.h>) /* 4.0+ */
#include <openssl/ech.h>
#define HAVE_ECH 1
#endif
#include <netinet/in.h>

/* Work bounds: in-process, a slow input stalls the campaign. */
#define KEY_BITS_UNIT 64
#define MAX_CHECK_BITS 512   /* primality tests behind EVP_PKEY_*_check */
#define MAX_PRIV_BITS 2048   /* private-key operations */
#define MAX_KDF_ITER 4096    /* PBKDF2 / PKCS#12 rounds, Argon2 KiB */
#define MAX_SCRYPT_N 1024
#define MAX_SCRYPT_RP 8
#define MAX_STREAM 8         /* trailing DER objects */
#define MAX_ASN1_DEPTH 64
#define MAX_PEM_BLOCKS 8
#define MAX_CONF_EXTS 64
#define MAX_BN_BYTES 128
#define MAX_FLIGHTS 64

#define FIXED_TIME 1485898104 /* 2017-01-31, same as OpenSSL's fuzz/ */
#define PASS "password"

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

/* ── Link-time guards ────────────────────────────────────────────── */
BIO *__wrap_BIO_new_file(const char *name, const char *mode) {
    (void)name;
    (void)mode;
    return NULL;
}

time_t __wrap_time(time_t *t) {
    if (t) *t = FIXED_TIME;
    return FIXED_TIME;
}

/* 1 if every cost parameter present is affordable. */
static int kdf_cost_ok(const OSSL_PARAM *params) {
    static const struct { const char *key; uint64_t max; } caps[] = {
        { OSSL_KDF_PARAM_ITER, MAX_KDF_ITER },
        { OSSL_KDF_PARAM_SCRYPT_N, MAX_SCRYPT_N },
        { OSSL_KDF_PARAM_SCRYPT_R, MAX_SCRYPT_RP },
        { OSSL_KDF_PARAM_SCRYPT_P, MAX_SCRYPT_RP },
        { OSSL_KDF_PARAM_ARGON2_MEMCOST, MAX_KDF_ITER },
        { OSSL_KDF_PARAM_ARGON2_LANES, MAX_SCRYPT_RP },
    };
    if (!params) return 1;

    for (size_t i = 0; i < COUNT(caps); i++) {
        const OSSL_PARAM *p = OSSL_PARAM_locate_const(params, caps[i].key);
        uint64_t v;
        if (p && OSSL_PARAM_get_uint64(p, &v) && v > caps[i].max) return 0;
    }
    return 1;
}

int __real_EVP_KDF_derive(EVP_KDF_CTX *, unsigned char *, size_t, const OSSL_PARAM *);
int __wrap_EVP_KDF_derive(EVP_KDF_CTX *c, unsigned char *out, size_t n, const OSSL_PARAM *p) {
    return kdf_cost_ok(p) ? __real_EVP_KDF_derive(c, out, n, p) : 0;
}

int __real_EVP_KDF_CTX_set_params(EVP_KDF_CTX *, const OSSL_PARAM *);
int __wrap_EVP_KDF_CTX_set_params(EVP_KDF_CTX *c, const OSSL_PARAM *p) {
    return kdf_cost_ok(p) ? __real_EVP_KDF_CTX_set_params(c, p) : 0;
}

/* Primality of a 3072-bit DSA prime alone takes seconds. EC and ECX keys
 * are always under the limit. */
#define CHECK_CAPPED(fn)                                                      \
    int __real_##fn(EVP_PKEY_CTX *);                                          \
    int __wrap_##fn(EVP_PKEY_CTX *c) {                                        \
        EVP_PKEY *pk = EVP_PKEY_CTX_get0_pkey(c);                             \
        return pk && EVP_PKEY_get_bits(pk) <= MAX_CHECK_BITS ? __real_##fn(c) : 0; \
    }
CHECK_CAPPED(EVP_PKEY_param_check)
CHECK_CAPPED(EVP_PKEY_public_check)
CHECK_CAPPED(EVP_PKEY_private_check)
CHECK_CAPPED(EVP_PKEY_pairwise_check)

/* ── OpenSSL's fuzz/ harnesses ───────────────────────────────────── */
typedef int (*harness_fn)(const uint8_t *, size_t);

#define HARNESS(name)                                                         \
    extern int ossl_h_##name(const uint8_t *, size_t) __attribute__((weak));  \
    extern int ossl_hinit_##name(int *, char ***) __attribute__((weak));
#define ALL_HARNESSES(X)                                                      \
    X(acert) X(asn1) X(asn1parse) X(bignum) X(bndiv) X(client) X(cmp)         \
    X(ct) X(decoder) X(dtlsclient) X(dtlsserver) X(echconfiglist_parser)      \
    X(ml_dsa) X(ml_kem) X(pem) X(provider) X(punycode) X(quic_client)         \
    X(quic_lcidm) X(quic_rcidm) X(quic_server) X(quic_srtm) X(server)         \
    X(slh_dsa) X(smime) X(v3name) X(x509) X(x509v3) X(pkcs7_verify)
ALL_HARNESSES(HARNESS)

/* Replayable RNG: splitmix64, reseeded per exec. Not fuzz_rand.c: it returns
 * 1, 2, 3... on every call, so QUIC connection IDs collide and prime
 * searches never end. */
#define RNG_SEED 0x66757a7aULL
static uint64_t g_rng;

static int rng_bytes(unsigned char *out, int n) {
    for (int i = 0; i < n; i++) {
        if (i % 8 == 0) g_rng += 0x9E3779B97F4A7C15ULL;
        uint64_t z = (g_rng ^ (g_rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        out[i] = (unsigned char)((z ^ (z >> 31)) >> (i % 8 * 8));
    }
    return 1;
}

static int rng_status(void) {
    return 1;
}

/* Called by every harness's init. */
void FuzzerSetRand(void) {
    static const RAND_METHOD meth = { .bytes = rng_bytes, .pseudorand = rng_bytes, .status = rng_status };
    RAND_set_rand_method(&meth);
}

void FuzzerClearRand(void) {}

static void call(harness_fn fn, const uint8_t *d, size_t n) {
    if (!fn) return;
    fn(d, n);
    ERR_clear_error();
}

/* ── Init: providers, fixed keys, certificates ───────────────────── */
enum cert_kind { CERT_EC, CERT_RSA, CERT_ED25519, CERT_ML_DSA, CERT_KINDS };

static BIO *g_null;
static EVP_PKEY *g_key[CERT_KINDS];
static X509 *g_cert[CERT_KINDS];
static SSL_CTX *g_tls, *g_dtls, *g_quic_c, *g_quic_s;
#ifdef HAVE_ECH
static OSSL_ECHSTORE *g_ech;
#endif

/* RSA-2048 from fixed primes: instrumented keygen would stall start-up.
 * p = 3 * 2^1022 + 1037, q = 7 * 2^1021 + 309. */
static EVP_PKEY *fixed_rsa(void) {
    BN_CTX *bc = BN_CTX_new();
    BIGNUM *p = BN_new(), *q = BN_new(), *n = BN_new(), *e = BN_new(), *d = BN_new();
    BIGNUM *p1 = BN_new(), *q1 = BN_new(), *phi = BN_new();
    BN_set_word(p, 3);
    BN_lshift(p, p, 1022);
    BN_add_word(p, 1037);
    BN_set_word(q, 7);
    BN_lshift(q, q, 1021);
    BN_add_word(q, 309);

    BN_set_word(e, 65537);
    BN_mul(n, p, q, bc);
    BN_sub(p1, p, BN_value_one());
    BN_sub(q1, q, BN_value_one());
    BN_mul(phi, p1, q1, bc);
    BN_mod_inverse(d, e, phi, bc);

    /* Legacy setters derive nothing, so give the CRT values too. */
    BIGNUM *dp = BN_new(), *dq = BN_new(), *qi = BN_new();
    BN_mod(dp, d, p1, bc);
    BN_mod(dq, d, q1, bc);
    BN_mod_inverse(qi, q, p, bc);

    RSA *rsa = RSA_new();
    RSA_set0_key(rsa, n, e, d);
    RSA_set0_factors(rsa, p, q);
    RSA_set0_crt_params(rsa, dp, dq, qi);
    EVP_PKEY *pk = EVP_PKEY_new();
    EVP_PKEY_assign_RSA(pk, rsa);

    BN_free(p1);
    BN_free(q1);
    BN_free(phi);
    BN_CTX_free(bc);
    return pk;
}

static const EVP_MD *sign_md(EVP_PKEY *pk) {
    int one_shot = EVP_PKEY_is_a(pk, "ED25519") || EVP_PKEY_is_a(pk, "ED448")
        || !strncmp(EVP_PKEY_get0_type_name(pk), "ML-DSA", 6)
        || !strncmp(EVP_PKEY_get0_type_name(pk), "SLH-DSA", 7);
    return one_shot ? NULL : EVP_sha256();
}

static void add_ext(X509 *x, int nid, const char *value) {
    X509V3_CTX ctx;
    X509V3_set_ctx(&ctx, x, x, NULL, NULL, 0);
    X509_EXTENSION *ext = X509V3_EXT_conf_nid(NULL, &ctx, nid, value);
    if (ext) X509_add_ext(x, ext, -1);
    X509_EXTENSION_free(ext);
}

static X509 *self_signed(EVP_PKEY *pk) {
    X509 *x = X509_new();
    X509_set_version(x, X509_VERSION_3);
    ASN1_INTEGER_set(X509_get_serialNumber(x), 1);
    X509_time_adj_ex(X509_getm_notBefore(x), -1, 0, NULL);
    X509_time_adj_ex(X509_getm_notAfter(x), 3650, 0, NULL);

    X509_NAME *name = X509_NAME_new();
    X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC, (const unsigned char *)"localhost", -1, -1, 0);
    X509_set_subject_name(x, name);
    X509_set_issuer_name(x, name);
    X509_NAME_free(name);

    X509_set_pubkey(x, pk);
    add_ext(x, NID_basic_constraints, "CA:TRUE");
    add_ext(x, NID_subject_key_identifier, "hash");
    add_ext(x, NID_subject_alt_name, "DNS:localhost,IP:127.0.0.1");
    X509_sign(x, pk, sign_md(pk));
    return x;
}

static SSL_CTX *make_ctx(const SSL_METHOD *method);

#define INIT(name) if (ossl_hinit_##name) ossl_hinit_##name(NULL, NULL);

static void deep_init(void) {
    if (g_null) return;

    ALL_HARNESSES(INIT)
    FuzzerSetRand();
    UI_set_default_method(UI_null()); /* never prompt on /dev/tty */
    OSSL_PROVIDER_load(NULL, "default");
    OSSL_PROVIDER_load(NULL, "legacy"); /* RC2, DES, MD4...: PKCS#12, PEM */

    g_key[CERT_EC] = EVP_EC_gen("P-256");
    g_key[CERT_RSA] = fixed_rsa();
    g_key[CERT_ED25519] = EVP_PKEY_Q_keygen(NULL, NULL, "ED25519");
    g_key[CERT_ML_DSA] = EVP_PKEY_Q_keygen(NULL, NULL, "ML-DSA-44");
    for (int i = 0; i < CERT_KINDS; i++)
        if (g_key[i]) g_cert[i] = self_signed(g_key[i]);

    g_tls = make_ctx(TLS_method());
    SSL_CTX_set_max_early_data(g_tls, 1024); /* QUIC accepts only its own value */
    g_dtls = make_ctx(DTLS_method());
    g_quic_c = make_ctx(OSSL_QUIC_client_method());
    g_quic_s = make_ctx(OSSL_QUIC_server_method());
    if (g_quic_s) {
        SSL_CTX_use_certificate(g_quic_s, g_cert[CERT_EC]);
        SSL_CTX_use_PrivateKey(g_quic_s, g_key[CERT_EC]);
    }
#ifdef HAVE_ECH
    OSSL_HPKE_SUITE suite = OSSL_HPKE_SUITE_DEFAULT;
    g_ech = OSSL_ECHSTORE_new(NULL, NULL);
    OSSL_ECHSTORE_new_config(g_ech, OSSL_ECH_CURRENT_VERSION, 0, "public.example", suite);
#endif
    g_null = BIO_new(BIO_s_null());
    ERR_clear_error();
}

/* ── Key operations ──────────────────────────────────────────────── */
static void key_sign(EVP_PKEY *pk, int rsa_pad) {
    static const unsigned char msg[] = "fuzz";
    unsigned char *sig = NULL;
    size_t len = 0;
    EVP_PKEY_CTX *pc;
    EVP_MD_CTX *mc = EVP_MD_CTX_new();
    if (EVP_DigestSignInit(mc, &pc, sign_md(pk), NULL, pk) > 0
        && (!rsa_pad || EVP_PKEY_CTX_set_rsa_padding(pc, rsa_pad) > 0)
        && EVP_DigestSign(mc, NULL, &len, msg, sizeof msg) > 0
        && (sig = OPENSSL_malloc(len)) != NULL
        && EVP_DigestSign(mc, sig, &len, msg, sizeof msg) > 0) {
        EVP_MD_CTX_reset(mc);
        if (EVP_DigestVerifyInit(mc, &pc, sign_md(pk), NULL, pk) > 0
            && (!rsa_pad || EVP_PKEY_CTX_set_rsa_padding(pc, rsa_pad) > 0))
            EVP_DigestVerify(mc, sig, len, msg, sizeof msg);
    }
    OPENSSL_free(sig);
    EVP_MD_CTX_free(mc);
}

/* RSA padding modes; other types reject the padding control. */
static void key_crypt(EVP_PKEY *pk) {
    static const int pads[] = { RSA_PKCS1_PADDING, RSA_PKCS1_OAEP_PADDING };
    static const unsigned char msg[] = "fuzz";
    for (size_t i = 0; i < COUNT(pads); i++) {
        EVP_PKEY_CTX *c = EVP_PKEY_CTX_new(pk, NULL);
        unsigned char ct[MAX_PRIV_BITS / 8 + 64], pt[sizeof ct];
        size_t ctl = sizeof ct, ptl = sizeof pt;
        if (c && EVP_PKEY_encrypt_init(c) > 0) {
            EVP_PKEY_CTX_set_rsa_padding(c, pads[i]);
            if (EVP_PKEY_encrypt(c, ct, &ctl, msg, sizeof msg) > 0
                && EVP_PKEY_decrypt_init(c) > 0) {
                EVP_PKEY_CTX_set_rsa_padding(c, pads[i]);
                EVP_PKEY_decrypt(c, pt, &ptl, ct, ctl);
            }
        }
        EVP_PKEY_CTX_free(c);
    }
}

static void key_exchange(EVP_PKEY *pk) {
    unsigned char out[1024];
    size_t len = sizeof out;
    EVP_PKEY_CTX *c = EVP_PKEY_CTX_new(pk, NULL);
    if (c && EVP_PKEY_derive_init(c) > 0 && EVP_PKEY_derive_set_peer(c, pk) > 0)
        EVP_PKEY_derive(c, out, &len);
    EVP_PKEY_CTX_free(c);

    /* Sizes come from the library: RSASVE ignores *secretlen and writes a
     * full modulus (rsa_kem.c, rsasve_generate, 4.1.0), so a fixed buffer
     * overflows for any key wider than it. */
    unsigned char *wrapped = NULL, *secret = NULL;
    size_t wl = 0, sl = 0;
    c = EVP_PKEY_CTX_new(pk, NULL);
    if (c && EVP_PKEY_encapsulate_init(c, NULL) > 0
        && EVP_PKEY_encapsulate(c, NULL, &wl, NULL, &sl) > 0
        && (wrapped = OPENSSL_malloc(wl)) && (secret = OPENSSL_malloc(sl))
        && EVP_PKEY_encapsulate(c, wrapped, &wl, secret, &sl) > 0
        && EVP_PKEY_decapsulate_init(c, NULL) > 0)
        EVP_PKEY_decapsulate(c, secret, &sl, wrapped, wl);
    OPENSSL_free(wrapped);
    OPENSSL_free(secret);
    EVP_PKEY_CTX_free(c);
}

static void key_encode(EVP_PKEY *pk, int selection) {
    static const char *const forms[][2] = {
        { "PEM", NULL }, { "DER", "type-specific" }, { "TEXT", NULL },
        { "MSBLOB", NULL }, { "PVK", NULL },
    };
    for (size_t i = 0; i < COUNT(forms); i++) {
        OSSL_ENCODER_CTX *e =
            OSSL_ENCODER_CTX_new_for_pkey(pk, selection, forms[i][0], forms[i][1], NULL);
        if (e) OSSL_ENCODER_to_bio(e, g_null);
        OSSL_ENCODER_CTX_free(e);
    }
}

/* SLH-DSA signing takes seconds; its harness covers it. */
static int slow_signer(EVP_PKEY *pk) {
    const char *type = EVP_PKEY_get0_type_name(pk);
    return !type || !strncmp(type, "SLH-DSA", 7);
}

static void key_ops(EVP_PKEY *pk, int is_private) {
    int bits = EVP_PKEY_get_bits(pk);
    ossl_ijon(OSSL_IJON_KEY_BITS, bits / KEY_BITS_UNIT);
    if (bits > MAX_PRIV_BITS) return;

    key_encode(pk, is_private ? EVP_PKEY_KEYPAIR : EVP_PKEY_PUBLIC_KEY);
    key_crypt(pk);
    key_exchange(pk);

    if (!is_private || slow_signer(pk)) return;
    key_sign(pk, 0);
    if (EVP_PKEY_is_a(pk, "RSA")) {
        key_sign(pk, RSA_PKCS1_PSS_PADDING);
        key_sign(pk, RSA_X931_PADDING);
    }
}

/* ── DER stream ──────────────────────────────────────────────────── */
struct stream {
    X509 *leaf;          /* first cert, borrowed from certs */
    STACK_OF(X509) *certs;
    STACK_OF(X509_CRL) *crls;
    EVP_PKEY *key;
};

/* Next top-level TLV length, 0 if malformed (indefinite length included). */
static size_t tlv_len(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    long len;
    int tag, cls;
    int rc = ASN1_get_object(&p, &len, &tag, &cls, (long)n);
    if ((rc & 0x80) || (rc & 1)) return 0;
    return (size_t)(p - d) + (size_t)len;
}

/* cert || cert || CRL || key, in any order: chains, recipients, signers. */
static void stream_parse(struct stream *s, const uint8_t *d, size_t n) {
    memset(s, 0, sizeof *s);
    s->certs = sk_X509_new_null();
    s->crls = sk_X509_CRL_new_null();

    for (int i = 0; n && i < MAX_STREAM; i++) {
        size_t len = tlv_len(d, n);
        if (!len) break;

        const unsigned char *p = d;
        X509 *x = d2i_X509(NULL, &p, (long)len);
        p = d;
        X509_CRL *crl = x ? NULL : d2i_X509_CRL(NULL, &p, (long)len);
        p = d;
        if (x) sk_X509_push(s->certs, x);
        else if (crl) sk_X509_CRL_push(s->crls, crl);
        else if (!s->key) s->key = d2i_AutoPrivateKey(NULL, &p, (long)len);

        d += len;
        n -= len;
    }
    s->leaf = sk_X509_value(s->certs, 0);
}

static void stream_free(struct stream *s) {
    OSSL_STACK_OF_X509_free(s->certs);
    sk_X509_CRL_pop_free(s->crls, X509_CRL_free);
    EVP_PKEY_free(s->key);
}

/* Keep walking past errors: later checks are paths too. */
static int verify_continue(int ok, X509_STORE_CTX *ctx) {
    (void)ok;
    (void)ctx;
    return 1;
}

static X509_STORE *store_of(struct stream *s, unsigned long flags) {
    X509_STORE *st = X509_STORE_new();
    X509 *root = sk_X509_value(s->certs, sk_X509_num(s->certs) - 1);
    if (root) X509_STORE_add_cert(st, root);
    for (int i = 0; i < sk_X509_CRL_num(s->crls); i++)
        X509_STORE_add_crl(st, sk_X509_CRL_value(s->crls, i));
    X509_STORE_set_flags(st, flags);
    X509_STORE_set_verify_cb(st, verify_continue);
    return st;
}

static void chain_verify(struct stream *s) {
    static const unsigned long flags[] = {
        X509_V_FLAG_PARTIAL_CHAIN,
        X509_V_FLAG_X509_STRICT | X509_V_FLAG_CHECK_SS_SIGNATURE | X509_V_FLAG_POLICY_CHECK
            | X509_V_FLAG_EXPLICIT_POLICY | X509_V_FLAG_NOTIFY_POLICY | X509_V_FLAG_ALLOW_PROXY_CERTS
            | X509_V_FLAG_CRL_CHECK | X509_V_FLAG_CRL_CHECK_ALL | X509_V_FLAG_EXTENDED_CRL_SUPPORT
            | X509_V_FLAG_USE_DELTAS,
    };
    for (size_t i = 0; i < COUNT(flags); i++) {
        X509_STORE *st = store_of(s, flags[i]);
        X509_STORE_CTX *ctx = X509_STORE_CTX_new();
        if (X509_STORE_CTX_init(ctx, st, s->leaf, s->certs)) {
            X509_STORE_CTX_set_purpose(ctx, X509_PURPOSE_SSL_SERVER);
            X509_VERIFY_PARAM_set1_host(X509_STORE_CTX_get0_param(ctx), "localhost", 0);
            X509_verify_cert(ctx);
            ossl_ijon(OSSL_IJON_CHAIN, sk_X509_num(X509_STORE_CTX_get0_chain(ctx)));
        }
        X509_STORE_CTX_free(ctx);
        X509_STORE_free(st);
    }
}

static void cert_queries(X509 *x) {
    for (int i = 0; i < X509_PURPOSE_get_count(); i++)
        X509_check_purpose(x, X509_PURPOSE_get_id(X509_PURPOSE_get0(i)), i & 1);
    X509_check_host(x, "www.example.com", 0, X509_CHECK_FLAG_MULTI_LABEL_WILDCARDS, NULL);
    X509_check_email(x, "a@example.com", 0, 0);
    X509_check_ip_asc(x, "127.0.0.1", 0);
    X509_check_ip_asc(x, "::1", 0);
    X509_email_free(X509_get1_email(x));
    X509_email_free(X509_get1_ocsp(x));

    X509_print_ex(g_null, x, XN_FLAG_MULTILINE | ASN1_STRFLGS_ESC_MSB, 0);
    PEM_write_bio_X509(g_null, x);
#ifndef OPENSSL_NO_RFC3779
    IPAddrBlocks *addr = X509_get_ext_d2i(x, NID_sbgp_ipAddrBlock, NULL, NULL);
    ASIdentifiers *asid = X509_get_ext_d2i(x, NID_sbgp_autonomousSysNum, NULL, NULL);
    if (addr && X509v3_addr_canonize(addr)) X509v3_addr_subset(addr, addr);
    if (asid && X509v3_asid_canonize(asid)) X509v3_asid_subset(asid, asid);
    sk_IPAddressFamily_pop_free(addr, IPAddressFamily_free);
    ASIdentifiers_free(asid);
#endif

    EVP_PKEY *pk = X509_get0_pubkey(x);
    if (!pk) return;

    if (EVP_PKEY_get_bits(pk) <= MAX_PRIV_BITS) X509_verify(x, pk);
    key_ops(pk, 0);
}

/* Produce with the stream's key, consume the result: both directions. */
static void produce_cms(struct stream *s) {
    static const char msg[] = "fuzz";
    BIO *in = BIO_new_mem_buf(msg, sizeof msg);
    CMS_ContentInfo *cms = CMS_sign(s->leaf, s->key, s->certs, in, CMS_BINARY);
    X509_STORE *st = store_of(s, X509_V_FLAG_PARTIAL_CHAIN);
    if (cms) CMS_verify(cms, s->certs, st, NULL, g_null, CMS_BINARY);
    CMS_ContentInfo_free(cms);

    BIO_reset(in);
    STACK_OF(X509) *to = sk_X509_new_null();
    sk_X509_push(to, s->leaf);
    cms = CMS_encrypt(to, in, EVP_aes_128_gcm(), CMS_BINARY);
    if (cms) CMS_decrypt(cms, s->key, s->leaf, NULL, g_null, CMS_BINARY);
    CMS_ContentInfo_free(cms);

    BIO_reset(in);
    PKCS7 *p7 = PKCS7_encrypt(to, in, EVP_aes_128_cbc(), PKCS7_BINARY);
    if (p7) PKCS7_decrypt(p7, s->key, s->leaf, g_null, PKCS7_BINARY);
    PKCS7_free(p7);
    sk_X509_free(to);

    BIO_reset(in);
    p7 = PKCS7_sign(s->leaf, s->key, s->certs, in, PKCS7_BINARY);
    if (p7) PKCS7_verify(p7, s->certs, st, NULL, g_null, PKCS7_BINARY);
    if (p7) SMIME_write_PKCS7(g_null, p7, NULL, 0);
    PKCS7_free(p7);
    X509_STORE_free(st);
    BIO_free(in);

    PKCS12 *p12 = PKCS12_create(PASS, "fuzz", s->key, s->leaf, s->certs, 0, 0, 1, 1, 0);
    EVP_PKEY *k = NULL;
    X509 *x = NULL;
    if (p12) PKCS12_parse(p12, PASS, &k, &x, NULL);
    EVP_PKEY_free(k);
    X509_free(x);
    PKCS12_free(p12);
}

static void produce_ocsp(struct stream *s) {
    X509 *issuer = sk_X509_value(s->certs, sk_X509_num(s->certs) - 1);
    OCSP_CERTID *id = OCSP_cert_to_id(NULL, s->leaf, issuer);
    OCSP_BASICRESP *bs = OCSP_BASICRESP_new();
    ASN1_TIME *now = X509_gmtime_adj(NULL, 0);
    X509_STORE *st = store_of(s, X509_V_FLAG_PARTIAL_CHAIN);
    if (id && OCSP_basic_add1_status(bs, id, V_OCSP_CERTSTATUS_REVOKED,
                                     OCSP_REVOKED_STATUS_KEYCOMPROMISE, now, now, now)
        && OCSP_basic_sign(bs, s->leaf, s->key, sign_md(s->key), NULL, 0)) {
        OCSP_basic_verify(bs, s->certs, st, 0);
        OCSP_RESPONSE *r = OCSP_response_create(OCSP_RESPONSE_STATUS_SUCCESSFUL, bs);
        OCSP_RESPONSE_print(g_null, r, 0);
        OCSP_RESPONSE_free(r);
    }
    X509_STORE_free(st);
    ASN1_TIME_free(now);
    OCSP_BASICRESP_free(bs);
    OCSP_CERTID_free(id);
}

static void produce_req(struct stream *s) {
    X509_REQ *req = X509_to_X509_REQ(s->leaf, s->key, sign_md(s->key));
    if (req) X509_REQ_verify(req, s->key);
    X509_REQ_free(req);

    X509_CRL *crl = X509_CRL_new();
    ASN1_TIME *now = X509_gmtime_adj(NULL, 0);
    X509_CRL_set_issuer_name(crl, X509_get_subject_name(s->leaf));
    X509_CRL_set1_lastUpdate(crl, now);
    if (X509_CRL_sign(crl, s->key, sign_md(s->key))) X509_CRL_verify(crl, s->key);
    ASN1_TIME_free(now);
    X509_CRL_free(crl);
}

static void der_certs(struct stream *s) {
    if (!s->leaf) return;
    cert_queries(s->leaf);
    chain_verify(s);

    if (!s->key || EVP_PKEY_get_bits(s->key) > MAX_PRIV_BITS) return;
    if (!X509_check_private_key(s->leaf, s->key)) return;
    if (slow_signer(s->key)) return;
    produce_cms(s);
    produce_ocsp(s);
    produce_req(s);
}

static void der_cms(struct stream *s, const uint8_t *d, size_t n) {
    static unsigned char secret[16];
    const unsigned char *p = d;
    CMS_ContentInfo *cms = d2i_CMS_ContentInfo(NULL, &p, (long)n);
    if (!cms) return;
    ossl_ijon(OSSL_IJON_CMS_SIGNERS, sk_CMS_SignerInfo_num(CMS_get0_SignerInfos(cms)));
    ossl_ijon(OSSL_IJON_CMS_RECIPS, sk_CMS_RecipientInfo_num(CMS_get0_RecipientInfos(cms)));

    CMS_ContentInfo_print_ctx(g_null, cms, 0, NULL);
    X509_STORE *st = store_of(s, X509_V_FLAG_PARTIAL_CHAIN);
    CMS_verify(cms, s->certs, st, NULL, g_null, CMS_BINARY);
    CMS_verify(cms, s->certs, st, NULL, g_null, CMS_NO_SIGNER_CERT_VERIFY | CMS_CADES);
    X509_STORE_free(st);

    if (s->key) CMS_decrypt(cms, s->key, s->leaf, NULL, g_null, 0);
    CMS_decrypt_set1_password(cms, (unsigned char *)PASS, -1);
    CMS_decrypt_set1_key(cms, secret, sizeof secret, NULL, 0);
    CMS_decrypt(cms, NULL, NULL, NULL, g_null, 0);
    CMS_digest_verify(cms, NULL, g_null, 0);
    CMS_uncompress(cms, NULL, g_null, 0);
    CMS_data(cms, g_null, 0);

    CMS_ReceiptRequest *rr = NULL;
    for (int i = 0; i < sk_CMS_SignerInfo_num(CMS_get0_SignerInfos(cms)); i++) {
        CMS_get1_ReceiptRequest(sk_CMS_SignerInfo_value(CMS_get0_SignerInfos(cms), i), &rr);
        CMS_ReceiptRequest_free(rr);
        rr = NULL;
    }
    CMS_ContentInfo_free(cms);
}

static void der_pkcs7(struct stream *s, const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    PKCS7 *p7 = d2i_PKCS7(NULL, &p, (long)n);
    if (!p7) return;

    X509_STORE *st = store_of(s, X509_V_FLAG_PARTIAL_CHAIN);
    if (PKCS7_type_is_signed(p7)) {
        PKCS7_verify(p7, s->certs, st, NULL, g_null, 0);
        PKCS7_verify(p7, s->certs, st, NULL, g_null, PKCS7_NOVERIFY);
        sk_X509_free(PKCS7_get0_signers(p7, s->certs, 0));
    }
    X509_STORE_free(st);
    if (s->key && PKCS7_type_is_enveloped(p7)) PKCS7_decrypt(p7, s->key, s->leaf, g_null, 0);
    PKCS7_free(p7);
}

static int p12_bags(PKCS12 *p12) {
    STACK_OF(PKCS7) *safes = PKCS12_unpack_authsafes(p12);
    int total = 0;
    for (int i = 0; i < sk_PKCS7_num(safes); i++) {
        PKCS7 *p7 = sk_PKCS7_value(safes, i);
        STACK_OF(PKCS12_SAFEBAG) *bags = PKCS7_type_is_encrypted(p7)
            ? PKCS12_unpack_p7encdata(p7, PASS, -1)
            : PKCS7_type_is_data(p7) ? PKCS12_unpack_p7data(p7) : NULL;
        if (bags) total += sk_PKCS12_SAFEBAG_num(bags);
        sk_PKCS12_SAFEBAG_pop_free(bags, PKCS12_SAFEBAG_free);
    }
    sk_PKCS7_pop_free(safes, PKCS7_free);
    return total;
}

static void der_pkcs12(const uint8_t *d, size_t n) {
    static const char *const passes[] = { PASS, "", NULL };
    const unsigned char *p = d;
    PKCS12 *p12 = d2i_PKCS12(NULL, &p, (long)n);
    if (!p12) return;
    ossl_ijon(OSSL_IJON_P12_BAGS, p12_bags(p12));

    for (size_t i = 0; i < COUNT(passes); i++) {
        EVP_PKEY *k = NULL;
        X509 *x = NULL;
        STACK_OF(X509) *ca = NULL;
        if (PKCS12_parse(p12, passes[i], &k, &x, &ca) && k) key_ops(k, 1);
        EVP_PKEY_free(k);
        X509_free(x);
        OSSL_STACK_OF_X509_free(ca);
    }
    PKCS12_free(p12);
}

static void der_keys(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    EVP_PKEY *k = d2i_AutoPrivateKey(NULL, &p, (long)n);
    if (k) key_ops(k, 1);
    EVP_PKEY_free(k);

    p = d;
    k = d2i_PUBKEY(NULL, &p, (long)n);
    if (k) key_ops(k, 0);
    EVP_PKEY_free(k);

    p = d;
    X509_SIG *enc = d2i_X509_SIG(NULL, &p, (long)n);
    PKCS8_PRIV_KEY_INFO *p8 = enc ? PKCS8_decrypt(enc, PASS, -1) : NULL;
    k = p8 ? EVP_PKCS82PKEY(p8) : NULL;
    if (k) key_ops(k, 1);
    EVP_PKEY_free(k);
    PKCS8_PRIV_KEY_INFO_free(p8);
    X509_SIG_free(enc);
}

static void der_ocsp(struct stream *s, const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    X509_STORE *st = store_of(s, X509_V_FLAG_PARTIAL_CHAIN);
    OCSP_RESPONSE *r = d2i_OCSP_RESPONSE(NULL, &p, (long)n);
    if (r) OCSP_RESPONSE_print(g_null, r, 0);
    OCSP_BASICRESP *bs = r ? OCSP_response_get1_basic(r) : NULL;
    if (bs) {
        ossl_ijon(OSSL_IJON_OCSP_RESP, OCSP_resp_count(bs));
        OCSP_basic_verify(bs, s->certs, st, OCSP_PARTIAL_CHAIN);
        for (int i = 0; i < OCSP_resp_count(bs) && i < MAX_STREAM; i++) {
            ASN1_GENERALIZEDTIME *thisupd = NULL, *nextupd = NULL;
            OCSP_single_get0_status(OCSP_resp_get0(bs, i), NULL, NULL, &thisupd, &nextupd);
            OCSP_check_validity(thisupd, nextupd, 0, -1);
        }
    }
    OCSP_BASICRESP_free(bs);
    OCSP_RESPONSE_free(r);

    p = d;
    OCSP_REQUEST *q = d2i_OCSP_REQUEST(NULL, &p, (long)n);
    if (q) {
        OCSP_REQUEST_print(g_null, q, 0);
        if (OCSP_request_is_signed(q)) OCSP_request_verify(q, s->certs, st, 0);
    }
    OCSP_REQUEST_free(q);
    X509_STORE_free(st);
}

static ASN1_INTEGER *ts_serial(TS_RESP_CTX *ctx, void *arg) {
    (void)ctx;
    (void)arg;
    ASN1_INTEGER *n = ASN1_INTEGER_new();
    ASN1_INTEGER_set(n, 1);
    return n;
}

/* TS response, checked against itself; TS request, answered by the stream. */
static void der_ts(struct stream *s, const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    TS_RESP *r = d2i_TS_RESP(NULL, &p, (long)n);
    if (r && TS_RESP_get_token(r)) {
        TS_VERIFY_CTX *v = TS_VERIFY_CTX_new();
        TS_VERIFY_CTX_set_flags(v, TS_VFY_VERSION | TS_VFY_SIGNATURE | TS_VFY_SIGNER);
        TS_VERIFY_CTX_set0_store(v, store_of(s, X509_V_FLAG_PARTIAL_CHAIN));
        TS_RESP_verify_response(v, r);
        TS_VERIFY_CTX_free(v);
    }
    TS_RESP_free(r);

    p = d;
    TS_REQ *q = d2i_TS_REQ(NULL, &p, (long)n);
    X509 *signer = s->leaf ? s->leaf : g_cert[CERT_EC];
    EVP_PKEY *key = s->key ? s->key : g_key[CERT_EC];
    if (q && signer && X509_check_private_key(signer, key)) {
        BIO *in = BIO_new_mem_buf(d, (int)n);
        TS_RESP_CTX *c = TS_RESP_CTX_new();
        ASN1_OBJECT *policy = OBJ_txt2obj("1.2.3.4", 1);
        TS_RESP_CTX_set_signer_cert(c, signer);
        TS_RESP_CTX_set_signer_key(c, key);
        TS_RESP_CTX_set_signer_digest(c, EVP_sha256());
        TS_RESP_CTX_set_def_policy(c, policy);
        TS_RESP_CTX_add_md(c, EVP_sha256());
        TS_RESP_CTX_add_md(c, EVP_sha1());
        TS_RESP_CTX_set_serial_cb(c, ts_serial, NULL);
        TS_RESP_free(TS_RESP_create_response(c, in));
        ASN1_OBJECT_free(policy);
        TS_RESP_CTX_free(c);
        BIO_free(in);
    }
    TS_REQ_free(q);
}

/* Deepest constructed nesting, iterative: 30 .. 30 .. 05 00 -> 3. */
__AFL_NO_COV static int asn1_depth(const uint8_t *d, size_t n) {
    const uint8_t *end[MAX_ASN1_DEPTH];
    const unsigned char *p = d;
    int depth = 0, best = 0;
    end[0] = d + n;

    while (p < end[depth]) {
        long len;
        int tag, cls;
        int rc = ASN1_get_object(&p, &len, &tag, &cls, end[depth] - p);
        if ((rc & 0x80) || (rc & 1)) break;
        if (depth + 1 > best) best = depth + 1;

        if ((rc & V_ASN1_CONSTRUCTED) && len && depth + 1 < MAX_ASN1_DEPTH) end[++depth] = p + len;
        else p += len;
        while (depth && p >= end[depth]) depth--;
    }
    return best;
}

static int fixed_pass(char *buf, int size, int rw, void *arg) {
    (void)rw;
    (void)arg;
    return (int)OPENSSL_strlcpy(buf, PASS, (size_t)size);
}

/* OSSL_STORE over memory: "file" names the loader, nothing is opened. */
static void run_store(const uint8_t *d, size_t n) {
    static UI_METHOD *ui;
    if (!ui) ui = UI_UTIL_wrap_read_pem_callback(fixed_pass, 0);
    BIO *in = BIO_new_mem_buf(d, (int)n);
    OSSL_STORE_CTX *st = OSSL_STORE_attach(in, "file", NULL, NULL, ui, NULL, NULL, NULL, NULL);
    for (int i = 0; st && i < MAX_STREAM && !OSSL_STORE_eof(st); i++)
        OSSL_STORE_INFO_free(OSSL_STORE_load(st));
    OSSL_STORE_close(st);
    BIO_free(in);
    ERR_clear_error();
}

static void run_der(const uint8_t *d, size_t n) {
    ossl_ijon(OSSL_IJON_ASN1_DEPTH, asn1_depth(d, n));

    struct stream s;
    stream_parse(&s, d, n);
    der_certs(&s);
    der_cms(&s, d, n);
    der_pkcs7(&s, d, n);
    der_pkcs12(d, n);
    der_ocsp(&s, d, n);
    der_ts(&s, d, n);
    /* Key decoders cost more than the rest together; a certificate or CRL
     * is not a key, so skip them there. */
    int maybe_key = !s.leaf && !sk_X509_CRL_num(s.crls);
    if (maybe_key) der_keys(d, n);
    stream_free(&s);
    ERR_clear_error();

    call(ossl_h_asn1, d, n);
    call(ossl_h_asn1parse, d, n);
    call(ossl_h_cmp, d, n);
    if (maybe_key) call(ossl_h_decoder, d, n);
    call(ossl_h_acert, d, n);
    call(ossl_h_x509, d, n);
    call(ossl_h_pkcs7_verify, d, n);
}

/* ── Text ────────────────────────────────────────────────────────── */
/* Every block goes to the DER surfaces; encrypted ones to the readers. */
static void text_pem(const uint8_t *d, size_t n) {
    BIO *in = BIO_new_mem_buf(d, (int)n);
    char *name = NULL, *hdr = NULL;
    unsigned char *der = NULL;
    long len;
    for (int i = 0; i < MAX_PEM_BLOCKS && PEM_read_bio(in, &name, &hdr, &der, &len) > 0; i++) {
        EVP_CIPHER_INFO ci;
        if (PEM_get_EVP_CIPHER_INFO(hdr, &ci)) PEM_do_header(&ci, der, &len, NULL, PASS);
        if (len > 0) run_der(der, (size_t)len);
        OPENSSL_free(name);
        OPENSSL_free(hdr);
        OPENSSL_free(der);
    }
    BIO_free(in);

    in = BIO_new_mem_buf(d, (int)n);
    sk_X509_INFO_pop_free(PEM_X509_INFO_read_bio(in, NULL, NULL, PASS), X509_INFO_free);
    BIO_free(in);

    in = BIO_new_mem_buf(d, (int)n);
    EVP_PKEY_free(PEM_read_bio_Parameters(in, NULL));
    BIO_free(in);
}

/* name = value: an extension, an ASN.1 template, an OID and a number. */
static void conf_value(CONF *conf, const CONF_VALUE *cv) {
    X509V3_CTX ctx;
    X509V3_set_ctx(&ctx, g_cert[CERT_EC], g_cert[CERT_EC], NULL, NULL, 0);
    X509V3_set_nconf(&ctx, conf);
    X509_EXTENSION *ext = X509V3_EXT_nconf(conf, &ctx, cv->name, cv->value);
    if (ext) X509V3_EXT_print(g_null, ext, X509V3_EXT_DUMP_UNKNOWN, 0);
    X509_EXTENSION_free(ext);

    ASN1_TYPE_free(ASN1_generate_nconf(cv->value, conf));
    ASN1_OBJECT_free(OBJ_txt2obj(cv->value, 0));
    ASN1_OCTET_STRING_free(a2i_IPADDRESS_NC(cv->value));
    if (strlen(cv->value) > MAX_BN_BYTES) return;

    BIGNUM *b = NULL;
    BN_asc2bn(&b, cv->value);
    BN_free(b);
}

static void text_conf(const uint8_t *d, size_t n) {
    CONF *conf = NCONF_new(NULL);
    BIO *in = BIO_new_mem_buf(d, (int)n);
    long line;
    int total = 0;
    STACK_OF(OPENSSL_CSTRING) *names =
        NCONF_load_bio(conf, in, &line) > 0 ? NCONF_get_section_names(conf) : NULL;

    for (int i = 0; i < sk_OPENSSL_CSTRING_num(names); i++) {
        STACK_OF(CONF_VALUE) *sec = NCONF_get_section(conf, sk_OPENSSL_CSTRING_value(names, i));
        for (int j = 0; j < sk_CONF_VALUE_num(sec); j++)
            if (total++ < MAX_CONF_EXTS) conf_value(conf, sk_CONF_VALUE_value(sec, j));
    }
    if (total) ossl_ijon(OSSL_IJON_CONF_VALUES, total);
    sk_OPENSSL_CSTRING_free(names);
    BIO_free(in);
    NCONF_free(conf);
}

static void text_smime(const uint8_t *d, size_t n) {
    BIO *in = BIO_new_mem_buf(d, (int)n), *body = NULL;
    CMS_ContentInfo *cms = SMIME_read_CMS(in, &body);
    if (cms) CMS_verify(cms, NULL, NULL, body, g_null, CMS_NO_SIGNER_CERT_VERIFY);
    unsigned char *der = NULL;
    int len = cms ? i2d_CMS_ContentInfo(cms, &der) : 0;
    if (len > 0) run_der(der, (size_t)len);
    OPENSSL_free(der);
    CMS_ContentInfo_free(cms);
    BIO_free(body);
    BIO_free(in);

    in = BIO_new_mem_buf(d, (int)n);
    SMIME_text(in, g_null);
    BIO_free(in);
}

static void run_text(const uint8_t *d, size_t n) {
    text_pem(d, n);
    text_conf(d, n);
    text_smime(d, n);
    ERR_clear_error();
    run_store(d, n);
    call(ossl_h_smime, d, n);
}

/* ── TLS loopback ────────────────────────────────────────────────── */
/* Client and server in one process, joined by memory BIOs. Payload:
 *   [proto][cert][ciphers][group][flags][ech][reserved] ([flight][off16][xor])*
 * The tuples corrupt chosen bytes in flight; none = clean handshake. */
#define TLS_HDR 7
#define TLS_MUT 4

enum tls_flag {
    TLS_F_CLIENT_AUTH = 1,
    TLS_F_ALPN = 2,
    TLS_F_PSK = 4,
    TLS_F_RESUME = 8,
    TLS_F_REKEY = 16,
    TLS_F_OCSP = 32,
    TLS_F_ETM_OFF = 64,
    TLS_F_EARLY = 128,
};

struct tls_run {
    const uint8_t *mut; /* corruption tuples */
    size_t n_mut;
    int flights;
    int msgs;
};

static void tls_count(int out, int ver, int type, const void *b, size_t n, SSL *ssl, void *arg) {
    (void)out;
    (void)ver;
    (void)b;
    (void)n;
    (void)ssl;
    if (type == SSL3_RT_HANDSHAKE) ((struct tls_run *)arg)->msgs++;
}

static unsigned int psk_client(SSL *s, const char *hint, char *id, unsigned int idn,
                               unsigned char *psk, unsigned int pskn) {
    (void)s;
    (void)hint;
    (void)pskn;
    OPENSSL_strlcpy(id, "fuzz", idn);
    memset(psk, 1, 16);
    return 16;
}

static unsigned int psk_server(SSL *s, const char *id, unsigned char *psk, unsigned int pskn) {
    (void)s;
    (void)id;
    (void)pskn;
    memset(psk, 1, 16);
    return 16;
}

static int alpn_pick(SSL *s, const unsigned char **out, unsigned char *outn,
                     const unsigned char *in, unsigned int n, void *arg) {
    static const unsigned char protos[] = "\x02h2\x08http/1.1";
    (void)s;
    (void)arg;
    int rc = SSL_select_next_proto((unsigned char **)out, outn, protos, sizeof protos - 1, in, n);
    return rc == OPENSSL_NPN_NEGOTIATED ? SSL_TLSEXT_ERR_OK : SSL_TLSEXT_ERR_NOACK;
}

static int ocsp_staple(SSL *s, void *arg) {
    (void)arg;
    SSL_set_tlsext_status_ocsp_resp(s, OPENSSL_memdup("\x30\x03\x0a\x01\x01", 5), 5);
    return SSL_TLSEXT_ERR_OK;
}

static int accept_any(int ok, X509_STORE_CTX *ctx) {
    (void)ok;
    (void)ctx;
    return 1;
}

static int dtls_cookie(SSL *s, unsigned char *c, unsigned int *n) {
    (void)s;
    memset(c, 7, *n = 16);
    return 1;
}

static int dtls_cookie_ok(SSL *s, const unsigned char *c, unsigned int n) {
    (void)s;
    return n == 16 && c[0] == 7;
}

#ifndef OPENSSL_NO_SRP
static int srp_verifier(SSL *s, int *alert, void *arg) {
    BIGNUM *salt = NULL, *v = NULL;
    SRP_gN *gn = SRP_get_default_gN("1024");
    (void)alert;
    (void)arg;
    if (SRP_create_verifier_BN("fuzz", PASS, &salt, &v, gn->N, gn->g))
        SSL_set_srp_server_param(s, gn->N, gn->g, salt, v, NULL);
    BN_free(salt);
    BN_free(v);
    return SSL_ERROR_NONE;
}
#endif

static SSL_CTX *make_ctx(const SSL_METHOD *method) {
    static const unsigned char sid[] = "fuzz";
    SSL_CTX *c = SSL_CTX_new(method);
    if (!c) return NULL;
    SSL_CTX_set_security_level(c, 0);
    SSL_CTX_set_min_proto_version(c, 0);
    SSL_CTX_set_session_cache_mode(c, SSL_SESS_CACHE_OFF); /* no growth */
    SSL_CTX_set_session_id_context(c, sid, sizeof sid);
    SSL_CTX_set_alpn_select_cb(c, alpn_pick, NULL);
    SSL_CTX_set_tlsext_status_cb(c, ocsp_staple);
    SSL_CTX_set_cookie_generate_cb(c, dtls_cookie);
    SSL_CTX_set_cookie_verify_cb(c, dtls_cookie_ok);
    SSL_CTX_set_dh_auto(c, 1);
#ifndef OPENSSL_NO_SRP
    SSL_CTX_set_srp_username(c, "fuzz");
    SSL_CTX_set_srp_password(c, PASS);
    SSL_CTX_set_srp_username_callback(c, srp_verifier);
#endif
    return c;
}

/* Move one flight, corrupting the bytes its tuples name. */
static int tls_flight(struct tls_run *run, SSL *from, SSL *to) {
    unsigned char buf[4096];
    int n, moved = 0;
    while ((n = BIO_read(SSL_get_wbio(from), buf, sizeof buf)) > 0) {
        for (size_t i = 0; i < run->n_mut; i++) {
            const uint8_t *m = run->mut + i * TLS_MUT;
            if (m[0] == run->flights) buf[((size_t)m[1] << 8 | m[2]) % (size_t)n] ^= m[3];
        }
        BIO_write(SSL_get_rbio(to), buf, n);
        run->flights++;
        moved = 1;
    }
    return moved;
}

static void tls_drain(SSL *s) {
    unsigned char buf[2048];
    for (int i = 0; i < MAX_STREAM && SSL_read(s, buf, sizeof buf) > 0; i++) {}
}

static void tls_pump(struct tls_run *run, SSL *c, SSL *s) {
    while (run->flights < MAX_FLIGHTS) {
        if (SSL_is_init_finished(c)) tls_drain(c);
        else SSL_do_handshake(c);
        int moved = tls_flight(run, c, s);

        if (SSL_is_init_finished(s)) tls_drain(s);
        else SSL_do_handshake(s);
        if (!(moved | tls_flight(run, s, c))) return;
    }
}

static SSL *tls_end(SSL_CTX *ctx, const uint8_t *h, struct tls_run *run) {
    static const int vers[] = { TLS1_3_VERSION, TLS1_2_VERSION, TLS1_1_VERSION, TLS1_VERSION };
    static const char *const ciphers[] = {
        "ALL:eNULL", "ECDHE+AESGCM", "ECDHE+CHACHA20", "DHE", "kRSA", "PSK", "aNULL",
        "eNULL", "AESCCM", "CAMELLIA:ARIA", "ECDHE+SHA1", "SHA384+CBC:SHA384", "RC4:3DES",
        "kRSAPSK", "kDHEPSK", "kECDHEPSK", "SRP",
    };
    static const char *const groups[] = {
        "X25519", "P-256", "P-384", "P-521", "X448", "ffdhe2048", "X25519MLKEM768",
        "MLKEM512", "SecP256r1MLKEM768", "brainpoolP256r1", "P-224", "MLKEM1024",
    };
    static const char *const suites[] = {
        "TLS_AES_128_GCM_SHA256", "TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256",
        "TLS_AES_128_CCM_SHA256", "TLS_AES_128_CCM_8_SHA256",
    };
    int dtls = h[0] & 4;
    SSL *s = SSL_new(ctx);
    if (!s) return NULL;

    if (!dtls) SSL_set_max_proto_version(s, vers[h[0] & 3]);
    else SSL_set_max_proto_version(s, h[0] & 1 ? DTLS1_VERSION : DTLS1_2_VERSION);
    SSL_set_cipher_list(s, ciphers[h[2] % COUNT(ciphers)]);
    SSL_set_ciphersuites(s, suites[h[2] % COUNT(suites)]);
    SSL_set1_groups_list(s, groups[h[3] % COUNT(groups)]);

    if (h[4] & TLS_F_ETM_OFF) SSL_set_options(s, SSL_OP_NO_ENCRYPT_THEN_MAC | SSL_OP_NO_EXTENDED_MASTER_SECRET);
    if (h[4] & TLS_F_PSK) {
        SSL_set_psk_client_callback(s, psk_client);
        SSL_set_psk_server_callback(s, psk_server);
    }
    SSL_set_options(s, SSL_OP_ALLOW_CLIENT_RENEGOTIATION | SSL_OP_LEGACY_SERVER_CONNECT);
    SSL_set_msg_callback(s, tls_count);
    SSL_set_msg_callback_arg(s, run);

    const BIO_METHOD *m = dtls ? BIO_s_dgram_mem() : BIO_s_mem();
    SSL_set_bio(s, BIO_new(m), BIO_new(m));
    BIO_set_mem_eof_return(SSL_get_rbio(s), -1);
    return s;
}

static void tls_use_cert(SSL *s, enum cert_kind kind) {
    if (!g_cert[kind]) return;
    SSL_use_certificate(s, g_cert[kind]);
    SSL_use_PrivateKey(s, g_key[kind]);
}

/* One connection; returns a resumable session if the peer issued one. */
static SSL_SESSION *tls_once(const uint8_t *h, struct tls_run *run, SSL_SESSION *resume) {
    SSL_CTX *ctx = h[0] & 4 ? g_dtls : g_tls;
    enum cert_kind kind = (enum cert_kind)(h[1] % CERT_KINDS);
    SSL *c = tls_end(ctx, h, run), *s = tls_end(ctx, h, run);
    SSL_SESSION *sess = NULL;
    if (!c || !s) goto done;

    SSL_set_connect_state(c);
    SSL_set_accept_state(s);
    SSL_set_tlsext_host_name(c, "localhost");
    tls_use_cert(s, kind);
    if (h[4] & TLS_F_CLIENT_AUTH) {
        tls_use_cert(c, kind);
        SSL_set_verify(s, SSL_VERIFY_PEER, accept_any);
        SSL_set_post_handshake_auth(c, 1);
    }
    if (h[4] & TLS_F_ALPN) SSL_set_alpn_protos(c, (const unsigned char *)"\x02h2", 3);
    if (h[4] & TLS_F_OCSP) SSL_set_tlsext_status_type(c, TLSEXT_STATUSTYPE_ocsp);
    if (h[0] & 4 && h[4] & TLS_F_ETM_OFF) SSL_set_options(s, SSL_OP_COOKIE_EXCHANGE);

#ifdef HAVE_ECH
    if (h[5] & 1) {
        SSL_set1_echstore(s, g_ech);
        SSL_set1_echstore(c, g_ech);
    }
    if (h[5] & 2) SSL_set_options(c, SSL_OP_ECH_GREASE);
#endif

    if (resume) SSL_set_session(c, resume);
    if (resume && h[4] & TLS_F_EARLY) {
        unsigned char early[64];
        size_t len;
        SSL_write_early_data(c, "early", 5, &len);
        tls_flight(run, c, s);
        SSL_read_early_data(s, early, sizeof early, &len);
    }
    tls_pump(run, c, s);

    if (SSL_is_init_finished(c) && SSL_is_init_finished(s)) {
        SSL_write(c, "ping", 4);
        SSL_write(s, "pong", 4);
        tls_pump(run, c, s);
        if (h[4] & TLS_F_REKEY) {
            if (SSL_version(c) == TLS1_3_VERSION) {
                SSL_key_update(c, SSL_KEY_UPDATE_REQUESTED);
                SSL_verify_client_post_handshake(s);
                SSL_do_handshake(s);
            } else {
                SSL_renegotiate(c);
            }
            SSL_do_handshake(c);
            tls_pump(run, c, s);
        }
        sess = SSL_get1_session(c);
        SSL_shutdown(c);
        SSL_shutdown(s);
        tls_pump(run, c, s);
    }
done:
    SSL_free(c);
    SSL_free(s);
    return sess;
}

static int run_tls_loop(const uint8_t *d, size_t n) {
    if (n < TLS_HDR || !g_tls || !g_dtls) return 0;
    struct tls_run run = { d + TLS_HDR, (n - TLS_HDR) / TLS_MUT, 0, 0 };

    SSL_SESSION *sess = tls_once(d, &run, NULL);
    if (sess && d[4] & TLS_F_RESUME) {
        run.flights = 0;
        SSL_SESSION *again = tls_once(d, &run, sess);
        SSL_SESSION_print(g_null, sess);
        SSL_SESSION_free(again);
    }
    SSL_SESSION_free(sess);
    ossl_ijon(OSSL_IJON_TLS_MSGS, run.msgs);
    return 0;
}

/* ── QUIC loopback ───────────────────────────────────────────────── */
/* [streams][ops] data: client opens streams with data, server echoes.
 * QUIC reads the monotonic clock through a private hook, not time(). */
#define QUIC_ROUNDS 24
#define QUIC_STEP_MS 10
#define QUIC_MAX_STREAMS 8
#define TICKS_PER_MS 1000000u

enum quic_op { QUIC_REKEY = 1, QUIC_RESET = 2, QUIC_UNI = 4, QUIC_ABORT = 8, QUIC_RETRY = 16 };

typedef struct { uint64_t t; } quic_time; /* OSSL_TIME */
extern int ossl_quic_set_override_now_cb(SSL *, quic_time (*)(void *), void *) __attribute__((weak));

static quic_time quic_now(void *arg) {
    return *(quic_time *)arg;
}

static int quic_ready(SSL *c, SSL *l, quic_time *now) {
    BIO *cb = NULL, *lb = NULL;
    if (!BIO_new_bio_dgram_pair(&cb, 0, &lb, 0)) return 0;
    BIO_dgram_set_caps(cb, BIO_DGRAM_CAP_HANDLES_DST_ADDR);
    BIO_dgram_set_caps(lb, BIO_DGRAM_CAP_HANDLES_DST_ADDR);
    SSL_set_bio(c, cb, cb);
    SSL_set_bio(l, lb, lb);

    struct in_addr ip = { htonl(INADDR_LOOPBACK) };
    BIO_ADDR *addr = BIO_ADDR_new();
    BIO_ADDR_rawmake(addr, AF_INET, &ip, sizeof ip, htons(443));
    int ok = SSL_set1_initial_peer_addr(c, addr);
    BIO_ADDR_free(addr);

    SSL_set_alpn_protos(c, (const unsigned char *)"\x02h2", 3);
    SSL_set_blocking_mode(c, 0);
    SSL_set_blocking_mode(l, 0);
    return ok && ossl_quic_set_override_now_cb(c, quic_now, now)
        && ossl_quic_set_override_now_cb(l, quic_now, now) && SSL_listen(l);
}

static void quic_echo(SSL *st) {
    unsigned char buf[512];
    size_t got, put;
    while (SSL_read_ex(st, buf, sizeof buf, &got))
        SSL_write_ex(st, buf, got, &put);
    SSL_stream_conclude(st, 0);
}

static int run_quic_loop(const uint8_t *d, size_t n) {
    if (n < 2 || !g_quic_c || !g_quic_s || !ossl_quic_set_override_now_cb) return 0;
    int want = d[0] % (QUIC_MAX_STREAMS + 1), ops = d[1], opened = 0, accepted = 0;
    quic_time now = { TICKS_PER_MS };
    SSL *c = SSL_new(g_quic_c), *l = SSL_new_listener(g_quic_s, ops & QUIC_RETRY ? 0 : SSL_LISTENER_FLAG_NO_VALIDATE), *s = NULL;
    SSL *st[QUIC_MAX_STREAMS] = { 0 };
    if (!c || !l || !quic_ready(c, l, &now)) goto done;
    SSL_set_default_stream_mode(c, SSL_DEFAULT_STREAM_MODE_NONE);

    for (int round = 0; round < QUIC_ROUNDS; round++) {
        now.t += (uint64_t)QUIC_STEP_MS * TICKS_PER_MS;
        if (!SSL_is_init_finished(c)) SSL_connect(c);
        SSL_handle_events(c);
        SSL_handle_events(l);
        if (!s && (s = SSL_accept_connection(l, SSL_ACCEPT_CONNECTION_NO_BLOCK))) {
            SSL_set_default_stream_mode(s, SSL_DEFAULT_STREAM_MODE_NONE);
            SSL_set_incoming_stream_policy(s, SSL_INCOMING_STREAM_POLICY_ACCEPT, 0);
        }
        if (!s || !SSL_is_init_finished(c)) continue;

        if (opened < want) {
            size_t put;
            SSL *x = SSL_new_stream(c, ops & QUIC_UNI ? SSL_STREAM_FLAG_UNI : 0);
            if (x) SSL_write_ex(x, d + 2, n - 2, &put);
            if (x && ops & QUIC_RESET) SSL_stream_reset(x, NULL, 0);
            else if (x) SSL_stream_conclude(x, 0);
            st[opened++] = x;
            if (ops & QUIC_REKEY) SSL_key_update(c, SSL_KEY_UPDATE_REQUESTED);
        }

        SSL_handle_events(s);
        SSL *in = SSL_accept_stream(s, SSL_ACCEPT_STREAM_NO_BLOCK);
        if (in) {
            accepted++;
            quic_echo(in);
        }
        SSL_free(in);
        for (int i = 0; i < opened; i++) {
            unsigned char buf[512];
            size_t got;
            if (st[i]) SSL_read_ex(st[i], buf, sizeof buf, &got);
        }
    }
    if (s) ossl_ijon(OSSL_IJON_QUIC_STREAMS, accepted);

    SSL_SHUTDOWN_EX_ARGS args = { 7, "fuzz" };
    uint64_t how = SSL_SHUTDOWN_FLAG_NO_BLOCK | (ops & QUIC_ABORT ? SSL_SHUTDOWN_FLAG_RAPID : 0);
    for (int i = 0; i < 4; i++) {
        now.t += (uint64_t)QUIC_STEP_MS * TICKS_PER_MS;
        SSL_shutdown_ex(c, how, &args, sizeof args);
        SSL_handle_events(l);
    }
done:
    for (int i = 0; i < opened; i++) SSL_free(st[i]);
    SSL_free(s);
    SSL_free(c);
    SSL_free(l);
    return 0;
}

/* ── Symmetric primitives ────────────────────────────────────────── */
/* [kind][index][flags] data; for a KDF, flags = output length. Lists are fetched once: every provided
 * algorithm, legacy provider included. */
#define ALG_LIST(T, name)                                                     \
    static T *name[256];                                                      \
    static int n_##name;                                                      \
    static void collect_##name(T *a, void *arg) {                             \
        (void)arg;                                                            \
        if (n_##name < (int)COUNT(name) && T##_up_ref(a)) name[n_##name++] = a; \
    }
ALG_LIST(EVP_CIPHER, g_ciphers)
ALG_LIST(EVP_MD, g_mds)
ALG_LIST(EVP_MAC, g_macs)
ALG_LIST(EVP_KDF, g_kdfs)

static void alg_init(void) {
    if (n_g_ciphers) return;
    EVP_CIPHER_do_all_provided(NULL, collect_g_ciphers, NULL);
    EVP_MD_do_all_provided(NULL, collect_g_mds, NULL);
    EVP_MAC_do_all_provided(NULL, collect_g_macs, NULL);
    EVP_KDF_do_all_provided(NULL, collect_g_kdfs, NULL);
}

static const uint8_t g_fixed[256] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+/";

/* Encrypt in two chunks, decrypt the result, with AAD and tag for AEADs. */
static void sym_cipher(const EVP_CIPHER *alg, int flags, const uint8_t *d, size_t n) {
    static const size_t chunk = 512;
    unsigned char ct[1024 + EVP_MAX_BLOCK_LENGTH * 4], pt[sizeof ct + EVP_MAX_BLOCK_LENGTH], tag[16];
    int len, total = 0;
    int aead = (EVP_CIPHER_get_flags(alg) & EVP_CIPH_FLAG_AEAD_CIPHER) != 0;
    int ccm = EVP_CIPHER_get_mode(alg) == EVP_CIPH_CCM_MODE;
    /* AES-CBC-HMAC-*, RC4-HMAC-MD5: TLS record ciphers, AAD by ctrl only. */
    int composite = strstr(EVP_CIPHER_get0_name(alg), "HMAC") != NULL;
    if (composite) aead = 0;
    if (n > chunk) n = chunk;

    EVP_CIPHER_CTX *c = EVP_CIPHER_CTX_new();
    EVP_CIPHER_CTX_set_flags(c, EVP_CIPHER_CTX_FLAG_WRAP_ALLOW);
    if (!EVP_EncryptInit_ex2(c, alg, g_fixed, g_fixed + 64, NULL)) goto done;
    if (flags & 1) EVP_CIPHER_CTX_set_padding(c, 0);
    if (ccm) EVP_EncryptUpdate(c, NULL, &len, NULL, (int)n);
    if (aead) EVP_EncryptUpdate(c, NULL, &len, g_fixed, 13);

    if (composite) {
        EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_SET_MAC_KEY, 16, (void *)g_fixed);
        if (flags & 4) EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_TLS1_AAD, EVP_AEAD_TLS1_AAD_LEN, (void *)g_fixed);
    }

    size_t head = ccm || !(flags & 2) ? n : n / 3;
    if (!EVP_EncryptUpdate(c, ct, &len, d, (int)head)) goto done;
    total = len;
    if (head < n && EVP_EncryptUpdate(c, ct + total, &len, d + head, (int)(n - head))) total += len;
    if (EVP_EncryptFinal_ex(c, ct + total, &len)) total += len;
    if (aead) EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_GET_TAG, sizeof tag, tag);

    EVP_CIPHER_CTX_reset(c);
    EVP_CIPHER_CTX_set_flags(c, EVP_CIPHER_CTX_FLAG_WRAP_ALLOW);
    if (!EVP_DecryptInit_ex2(c, alg, g_fixed, g_fixed + 64, NULL)) goto done;
    if (flags & 1) EVP_CIPHER_CTX_set_padding(c, 0);
    if (aead) EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_SET_TAG, sizeof tag, tag);
    if (ccm) EVP_DecryptUpdate(c, NULL, &len, NULL, total);
    if (aead) EVP_DecryptUpdate(c, NULL, &len, g_fixed, 13);
    if (EVP_DecryptUpdate(c, pt, &len, ct, total)) EVP_DecryptFinal_ex(c, pt + len, &len);
done:
    EVP_CIPHER_CTX_free(c);
}

static void sym_digest(const EVP_MD *alg, int flags, const uint8_t *d, size_t n) {
    unsigned char out[EVP_MAX_MD_SIZE];
    EVP_MD_CTX *c = EVP_MD_CTX_new(), *dup = EVP_MD_CTX_new();
    if (EVP_DigestInit_ex2(c, alg, NULL)) {
        EVP_DigestUpdate(c, d, n / 2);
        EVP_MD_CTX_copy_ex(dup, c);
        EVP_DigestUpdate(c, d + n / 2, n - n / 2);
        if (flags & 1) EVP_DigestFinalXOF(c, out, sizeof out);
        else if (EVP_MD_get_size(alg) > 0) EVP_DigestFinal_ex(c, out, NULL);
    }
    EVP_MD_CTX_free(dup);
    EVP_MD_CTX_free(c);
}

static void sym_mac(EVP_MAC *alg, int flags, const uint8_t *d, size_t n) {
    static const size_t keys[] = { 16, 32, 24, 64 };
    unsigned char out[256];
    size_t len;
    OSSL_PARAM ps[] = {
        OSSL_PARAM_utf8_string(OSSL_MAC_PARAM_DIGEST, flags & 4 ? "SHA3-256" : "SHA256", 0),
        OSSL_PARAM_utf8_string(OSSL_MAC_PARAM_CIPHER,
                               EVP_MAC_is_a(alg, "GMAC") ? "AES-128-GCM" : "AES-128-CBC", 0),
        OSSL_PARAM_octet_string(OSSL_MAC_PARAM_IV, (void *)g_fixed, 12),
        OSSL_PARAM_END,
    };
    EVP_MAC_CTX *c = EVP_MAC_CTX_new(alg);
    if (c && EVP_MAC_init(c, g_fixed, keys[flags & 3], ps) && EVP_MAC_update(c, d, n))
        EVP_MAC_final(c, out, &len, sizeof out);
    EVP_MAC_CTX_free(c);
}

/* Text: algorithm name, then one key:value parameter per line, the form of
 * OpenSSL's evpkdf_*.txt vectors. HKDF\ndigest:SHA256\nhexkey:00ff\n */
#define MAX_KDF_PARAMS 16

static void sym_kdf(int outlen, const uint8_t *d, size_t n) {
    OSSL_PARAM ps[MAX_KDF_PARAMS + 1];
    unsigned char out[256];
    char *text = OPENSSL_strndup((const char *)d, n), *save = NULL;
    const char *name = strtok_r(text, "\n", &save);
    EVP_KDF *alg = NULL;
    int used = 0;
    for (int i = 0; name && i < n_g_kdfs && !alg; i++)
        if (EVP_KDF_is_a(g_kdfs[i], name)) alg = g_kdfs[i];

    EVP_KDF_CTX *c = alg ? EVP_KDF_CTX_new(alg) : NULL;
    const OSSL_PARAM *known = c ? EVP_KDF_settable_ctx_params(alg) : NULL;
    char *key;
    while (known && used < MAX_KDF_PARAMS && (key = strtok_r(NULL, "\n", &save))) {
        char *value = strchr(key, ':');
        if (!value) continue;
        *value++ = 0;
        if (OSSL_PARAM_allocate_from_text(&ps[used], known, key, value, strlen(value), NULL)) used++;
    }
    ps[used] = OSSL_PARAM_construct_end();
    if (c) EVP_KDF_derive(c, out, (size_t)outlen, ps);

    while (used--) OPENSSL_free(ps[used].data);
    EVP_KDF_CTX_free(c);
    OPENSSL_free(text);
}

static int run_sym(const uint8_t *d, size_t n) {
    if (n < 3) return 0;
    alg_init();
    int idx = d[1], flags = d[2];
    const uint8_t *in = d + 3;
    n -= 3;
    switch (d[0] & 3) {
    case 0: if (n_g_ciphers) sym_cipher(g_ciphers[idx % n_g_ciphers], flags, in, n); break;
    case 1: if (n_g_mds) sym_digest(g_mds[idx % n_g_mds], flags, in, n); break;
    case 2: if (n_g_macs) sym_mac(g_macs[idx % n_g_macs], flags, in, n); break;
    case 3: sym_kdf(flags, in, n); break;
    }
    return 0;
}

/* ── Curves, bignums, HPKE, DRBGs, BIO filters ───────────────────── */
/* [curve] scalar || point: every built-in curve, prime and binary. */
static int run_curve(const uint8_t *d, size_t n) {
    static EC_builtin_curve curves[128];
    static size_t total;
    if (!total) total = EC_get_builtin_curves(curves, COUNT(curves));
    if (n < 2 || !total) return 0;
    EC_GROUP *g = EC_GROUP_new_by_curve_name(curves[d[0] % total].nid);
    if (!g) return 0;

    BN_CTX *bc = BN_CTX_new();
    size_t klen = (size_t)(EC_GROUP_order_bits(g) + 7) / 8;
    if (klen > n - 1) klen = n - 1;
    BIGNUM *k = BN_bin2bn(d + 1, (int)klen, NULL);
    EC_POINT *p = EC_POINT_new(g), *q = EC_POINT_new(g);
    if (!EC_POINT_oct2point(g, p, d + 1 + klen, n - 1 - klen, bc)) {
        ERR_clear_error();
        EC_POINT_copy(p, EC_GROUP_get0_generator(g));
    }
    EC_POINT_mul(g, q, k, p, k, bc);
    EC_POINT_mul(g, q, NULL, p, k, bc);
    EC_POINT_add(g, q, q, p, bc);
    EC_POINT_dbl(g, q, q, bc);
    EC_POINT_invert(g, q, bc);
    EC_POINT_cmp(g, p, q, bc);

    unsigned char oct[256];
    size_t len = EC_POINT_point2oct(g, q, POINT_CONVERSION_COMPRESSED, oct, sizeof oct, bc);
    if (len) EC_POINT_oct2point(g, p, oct, len, bc);
    EC_GROUP_check(g, bc);
    EC_POINT_free(p);
    EC_POINT_free(q);
    BN_free(k);
    BN_CTX_free(bc);
    EC_GROUP_free(g);
    return 0;
}

/* Input split in three equal numbers a, b, m. */
static int run_bn(const uint8_t *d, size_t n) {
    size_t w = n / 3;
    if (!w) return 0;
    if (w > MAX_BN_BYTES) w = MAX_BN_BYTES;
    BN_CTX *bc = BN_CTX_new();
    BIGNUM *a = BN_bin2bn(d, (int)w, NULL), *b = BN_bin2bn(d + w, (int)w, NULL);
    BIGNUM *m = BN_bin2bn(d + 2 * w, (int)w, NULL), *r = BN_new();
    BN_gcd(r, a, b, bc);
    BN_kronecker(a, m, bc);
    BN_mod_inverse(r, a, m, bc);
    BN_mod_sqrt(r, a, m, bc);
    BN_sqr(r, a, bc);
    BN_lshift(r, r, (int)(d[0] & 63));
    BN_rshift(r, r, (int)(d[0] & 31));
    if (!BN_is_zero(m)) {
        BN_mod_exp(r, a, b, m, bc);
        BN_mod_mul(r, a, b, m, bc);
        if (BN_is_odd(m)) BN_mod_exp_mont_consttime(r, a, b, m, bc, NULL);
        BN_mod_exp_recp(r, a, b, m, bc);
        BN_GF2m_mod_mul(r, a, b, m, bc);
        BN_GF2m_mod_inv(r, a, m, bc);
    }
    if (w <= 64) BN_check_prime(m, bc, NULL);

    OPENSSL_free(BN_bn2dec(a));
    OPENSSL_free(BN_bn2hex(b));
    BN_free(a);
    BN_free(b);
    BN_free(m);
    BN_free(r);
    BN_CTX_free(bc);
    return 0;
}

/* [kem][kdf][aead] plaintext: seal, then open. */
static int run_hpke(const uint8_t *d, size_t n) {
    static const uint16_t kems[] = { OSSL_HPKE_KEM_ID_X25519, OSSL_HPKE_KEM_ID_P256,
        OSSL_HPKE_KEM_ID_P384, OSSL_HPKE_KEM_ID_P521, OSSL_HPKE_KEM_ID_X448 };
    static const uint16_t aeads[] = { OSSL_HPKE_AEAD_ID_AES_GCM_128, OSSL_HPKE_AEAD_ID_AES_GCM_256,
        OSSL_HPKE_AEAD_ID_CHACHA_POLY1305 };
    if (n < 4) return 0;
    OSSL_HPKE_SUITE suite = { kems[d[0] % COUNT(kems)], (uint16_t)(1 + d[1] % 3), aeads[d[2] % COUNT(aeads)] };
    d += 3;
    n = n - 3 > 256 ? 256 : n - 3;

    unsigned char pub[256], enc[256], ct[512], pt[512];
    size_t publ = sizeof pub, encl = sizeof enc, ctl = sizeof ct, ptl = sizeof pt;
    EVP_PKEY *key = NULL;
    OSSL_HPKE_CTX *tx = OSSL_HPKE_CTX_new(OSSL_HPKE_MODE_BASE, suite, OSSL_HPKE_ROLE_SENDER, NULL, NULL);
    OSSL_HPKE_CTX *rx = OSSL_HPKE_CTX_new(OSSL_HPKE_MODE_BASE, suite, OSSL_HPKE_ROLE_RECEIVER, NULL, NULL);
    if (tx && rx && OSSL_HPKE_keygen(suite, pub, &publ, &key, g_fixed, 66, NULL, NULL)
        && OSSL_HPKE_encap(tx, enc, &encl, pub, publ, d, n)
        && OSSL_HPKE_seal(tx, ct, &ctl, d, n, d, n)
        && OSSL_HPKE_decap(rx, enc, encl, key, d, n))
        OSSL_HPKE_open(rx, pt, &ptl, d, n, ct, ctl);
    OSSL_HPKE_CTX_free(tx);
    OSSL_HPKE_CTX_free(rx);
    EVP_PKEY_free(key);
    return 0;
}

/* [type] entropy: a DRBG seeded from the input through TEST-RAND. */
static int run_drbg(const uint8_t *d, size_t n) {
    static const char *const types[] = { "CTR-DRBG", "HASH-DRBG", "HMAC-DRBG" };
    if (n < 2) return 0;
    EVP_RAND *ta = EVP_RAND_fetch(NULL, "TEST-RAND", NULL);
    EVP_RAND *da = EVP_RAND_fetch(NULL, types[d[0] % COUNT(types)], NULL);
    EVP_RAND_CTX *parent = ta ? EVP_RAND_CTX_new(ta, NULL) : NULL;
    EVP_RAND_CTX *c = da && parent ? EVP_RAND_CTX_new(da, parent) : NULL;

    unsigned int strength = 256;
    unsigned char out[128];
    OSSL_PARAM seed[] = {
        OSSL_PARAM_uint(OSSL_RAND_PARAM_STRENGTH, &strength),
        OSSL_PARAM_octet_string(OSSL_RAND_PARAM_TEST_ENTROPY, (void *)g_fixed, 128),
        OSSL_PARAM_octet_string(OSSL_RAND_PARAM_TEST_NONCE, (void *)g_fixed, 32),
        OSSL_PARAM_END,
    };
    OSSL_PARAM cfg[] = {
        OSSL_PARAM_utf8_string(OSSL_DRBG_PARAM_CIPHER, d[0] & 8 ? "AES-128-CTR" : "AES-256-CTR", 0),
        OSSL_PARAM_utf8_string(OSSL_DRBG_PARAM_DIGEST, d[0] & 8 ? "SHA512" : "SHA256", 0),
        OSSL_PARAM_utf8_string(OSSL_DRBG_PARAM_MAC, "HMAC", 0),
        OSSL_PARAM_END,
    };
    if (c && EVP_RAND_instantiate(parent, strength, 0, NULL, 0, seed)
        && EVP_RAND_instantiate(c, 128, 0, d, n, cfg)) {
        EVP_RAND_generate(c, out, sizeof out, 128, 0, d, n);
        EVP_RAND_reseed(c, 0, d, n, NULL, 0);
        EVP_RAND_generate(c, out, sizeof out, 128, 0, NULL, 0);
        EVP_RAND_uninstantiate(c);
    }
    EVP_RAND_CTX_free(c);
    EVP_RAND_CTX_free(parent);
    EVP_RAND_free(da);
    EVP_RAND_free(ta);
    return 0;
}

/* Write through md | cipher | base64 | buffer, then read raw base64. */
static int run_bio(const uint8_t *d, size_t n) {
    BIO *md = BIO_new(BIO_f_md()), *enc = BIO_new(BIO_f_cipher());
    BIO *b64 = BIO_new(BIO_f_base64()), *line = BIO_new(BIO_f_linebuffer());
    BIO *mem = BIO_new(BIO_s_mem());
    BIO_set_md(md, EVP_sha256());
    BIO_set_cipher(enc, EVP_aes_128_cbc(), g_fixed, g_fixed + 16, 1);
    BIO_push(md, BIO_push(enc, BIO_push(b64, BIO_push(line, mem))));
    BIO_write(md, d, (int)n);
    BIO_flush(md);
    BIO_free_all(md);

    unsigned char out[1024];
    BIO *chain = BIO_push(BIO_new(BIO_f_readbuffer()), BIO_new_mem_buf(d, (int)n));
    chain = BIO_push(BIO_new(BIO_f_base64()), chain);
    while (BIO_read(chain, out, sizeof out) > 0) {}
    BIO_free_all(chain);
    BIO_dump(g_null, d, (int)(n > 256 ? 256 : n));
    return 0;
}

/* [type]: a fresh key, then every key operation. */
#define KEYGEN_RSA_BITS 512
static int run_keygen(const uint8_t *d, size_t n) {
    static const char *const types[][2] = {
        { "EC", "P-256" }, { "EC", "P-384" }, { "EC", "P-521" }, { "EC", "secp256k1" },
        { "EC", "sect283k1" }, { "EC", "sect283r1" }, { "EC", "brainpoolP256r1" }, { "SM2", NULL },
        { "X25519", NULL }, { "X448", NULL }, { "ED25519", NULL }, { "ED448", NULL },
        { "ML-DSA-44", NULL }, { "ML-DSA-65", NULL }, { "ML-DSA-87", NULL },
        { "ML-KEM-512", NULL }, { "ML-KEM-768", NULL }, { "ML-KEM-1024", NULL },
        { "SLH-DSA-SHA2-128f", NULL }, { "SLH-DSA-SHAKE-128f", NULL },
        { "DH", "ffdhe2048" }, { "DHX", "dh_2048_256" },
        { "X25519MLKEM768", NULL }, { "SecP256r1MLKEM768", NULL }, { "RSA", NULL }, { "RSA-PSS", NULL },
    };
    if (!n) return 0;
    const char *const *t = types[d[0] % COUNT(types)];
    EVP_PKEY_CTX *c = EVP_PKEY_CTX_new_from_name(NULL, t[0], NULL);
    EVP_PKEY *pk = NULL;
    if (c && EVP_PKEY_keygen_init(c) > 0 && (!t[1] || EVP_PKEY_CTX_set_group_name(c, t[1]) > 0)
        && (strncmp(t[0], "RSA", 3) || EVP_PKEY_CTX_set_rsa_keygen_bits(c, KEYGEN_RSA_BITS) > 0)
        && EVP_PKEY_generate(c, &pk) > 0)
        key_ops(pk, 1);
    EVP_PKEY_free(pk);
    EVP_PKEY_CTX_free(c);
    return 0;
}

/* [flags] response, or a URL. End of input = connection closed. */
static int run_http(const uint8_t *d, size_t n) {
    if (n < 2) return 0;
    int flags = d[0];
    char *url = OPENSSL_strndup((const char *)d + 1, n - 1);
    char *user = NULL, *host = NULL, *port = NULL, *path = NULL, *query = NULL, *frag = NULL;
    int num, ssl;
    if (OSSL_HTTP_parse_url(url, &ssl, &user, &host, &port, &num, &path, &query, &frag)) {
        OPENSSL_free(user);
        OPENSSL_free(host);
        OPENSSL_free(port);
        OPENSSL_free(path);
        OPENSSL_free(query);
        OPENSSL_free(frag);
    }
    OPENSSL_free(url);

    BIO *in = BIO_new_mem_buf(d + 1, (int)(n - 1));
    BIO_set_mem_eof_return(in, 0);
    OSSL_HTTP_REQ_CTX *c = OSSL_HTTP_REQ_CTX_new(g_null, in, 0);
    OSSL_HTTP_REQ_CTX_set_max_response_length(c, OPENSSL_FUZZ_MAX_IN);
    if (OSSL_HTTP_REQ_CTX_set_request_line(c, 0, "localhost", "80", "/")
        && OSSL_HTTP_REQ_CTX_set_expected(c, NULL, flags & 1, 0, flags >> 1 & 1))
        OSSL_HTTP_REQ_CTX_exchange(c);
    OSSL_HTTP_REQ_CTX_free(c);
    BIO_free(in);
    return 0;
}

/* ── Dispatch ────────────────────────────────────────────────────── */
static int run_tls_records(const uint8_t *d, size_t n) {
    call(ossl_h_server, d, n);
    call(ossl_h_client, d, n);
    return 0;
}

static int run_dtls_records(const uint8_t *d, size_t n) {
    call(ossl_h_dtlsserver, d, n);
    call(ossl_h_dtlsclient, d, n);
    return 0;
}

/* Append only: an index is part of the corpus format. */
static const harness_fn g_binary[] = {
    run_tls_loop,                /* 0x80 */
    run_sym,
    run_curve,
    run_bn,
    run_hpke,                    /* 0x84 */
    run_drbg,
    run_bio,
    run_tls_records,
    run_dtls_records,            /* 0x88 */
    ossl_h_bignum,
    ossl_h_bndiv,
    ossl_h_ct,
    ossl_h_echconfiglist_parser, /* 0x8c */
    ossl_h_ml_dsa,
    ossl_h_ml_kem,
    ossl_h_slh_dsa,
    ossl_h_pem,                  /* 0x90 */
    ossl_h_provider,
    ossl_h_punycode,
    ossl_h_quic_client,
    ossl_h_quic_server,          /* 0x94 */
    ossl_h_quic_lcidm,
    ossl_h_quic_rcidm,
    ossl_h_quic_srtm,
    ossl_h_v3name,               /* 0x98 */
    ossl_h_x509v3,
    run_quic_loop,
    run_keygen,
    run_http,                    /* 0x9c */
};

static int is_text(uint8_t c) {
    return (c >= 0x20 && c < 0x7f) || c == '\n' || c == '\r' || c == '\t';
}

static void fuzz_deep(const unsigned char *data, size_t n) {
    g_rng = RNG_SEED;
    if (data[0] == 0x30 || data[0] == 0x31) run_der(data, n);
    else if (is_text(data[0])) run_text(data, n);
    else if (n > 2 && data[0] >= 0x14 && data[0] <= 0x17 && data[1] == 0x03) run_tls_records(data, n);
    else if (n > 2 && data[0] >= 0x14 && data[0] <= 0x17 && data[1] == 0xfe) run_dtls_records(data, n);
    else call(g_binary[(data[0] & 0x7f) % COUNT(g_binary)], data + 1, n - 1);

    ERR_clear_error();
}
#else
#define fuzz_deep(data, n) ((void)0)
static void deep_init(void) {}
#endif /* OSSL_DECODERS_ONLY */

static int fuzz_openssl(const unsigned char *buf, size_t size) {
    __afl_map_edge(0x6000);
    if (size == 0 || size > OPENSSL_FUZZ_MAX_IN) { __afl_map_edge(0x6001); return 0; }
    if (!openssl_init()) { __afl_map_edge(0x6002); return 0; }

    fuzz_x509(buf, size);
    fuzz_crl(buf, size);
    fuzz_req(buf, size);
    fuzz_pkcs7(buf, size);
    fuzz_keys(buf, size);
    fuzz_deep(buf, size);

    ERR_clear_error();
    return 0;
}

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) {
    return fuzz_openssl(buf, size);
}
