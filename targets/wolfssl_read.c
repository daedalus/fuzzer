/* Fuzz target for wolfSSL (vendored, 5.9.x): wolfCrypt's own parsers, the
 * OpenSSL compatibility layer over them, and TLS / DTLS / QUIC. Same scheme
 * as openssl_read.c and libressl_read.c, one file.
 *
 * Input layout: NONE for DER. The input IS the blob; routing is by content:
 *
 *   '0' '1'      DER stream: object, then optional certs / CRLs / key
 *   printable    text: PEM, conf, S/MIME
 *   14-17 03/fe  TLS / DTLS records, to a server and to a client
 *   other        g_binary[(data[0] & 0x7f) % N], payload = data + 1
 *
 * No mode byte on DER: _sniff_der (core/operator_registry.py) wants the
 * SEQUENCE/SET tag at offset 0, else certificates mutate as flat bytes.
 *
 * Contract under test: malformed input is an error return; anything a
 * decoder accepts can be printed, re-encoded, verified and used. A SIGSEGV
 * or ASAN report here is a library bug.
 *
 * Bounds (direct_lite runs in-process: a leak or hang kills the campaign):
 *   - input capped at WOLFSSL_FUZZ_MAX_IN
 *   - KDF rounds capped with wolfSSL's own limit, MAX_KDF_ITER
 *   - private-key operations only up to MAX_PRIV_BITS
 *   - fixed clock and RNG: an input replays identically
 *
 * Decoders that write into their input (PKCS#7, PKCS#8) get a heap copy, so
 * ASAN sees its exact end.
 *
 * Link with -Wl,--wrap for each __wrap_* below (tools/build_targets.sh).
 * Vendor first: tools/vendor_wolfssl.sh
 */
#include <wolfssl/options.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

#include <wolfssl/ssl.h>
#include <wolfssl/ocsp.h>
#include <wolfssl/openssl/conf.h>
#include <wolfssl/openssl/evp.h>
#include <wolfssl/openssl/pem.h>
#include <wolfssl/openssl/pkcs7.h>
#include <wolfssl/openssl/ts.h>
#include <wolfssl/wolfcrypt/blake2.h>
#include <wolfssl/wolfcrypt/md2.h>
#include <wolfssl/wolfcrypt/md4.h>
#include <wolfssl/openssl/ssl.h>
#include <wolfssl/openssl/x509v3.h>
#include <wolfssl/quic.h>
#include <wolfssl/wolfcrypt/aes.h>
#include <wolfssl/wolfcrypt/asn.h>
#include <wolfssl/wolfcrypt/chacha20_poly1305.h>
#include <wolfssl/wolfcrypt/curve25519.h>
#include <wolfssl/wolfcrypt/curve448.h>
#include <wolfssl/wolfcrypt/ecc.h>
#include <wolfssl/wolfcrypt/ed25519.h>
#include <wolfssl/wolfcrypt/ed448.h>
#include <wolfssl/wolfcrypt/hpke.h>
#include <wolfssl/wolfcrypt/pkcs12.h>
#include <wolfssl/wolfcrypt/pkcs7.h>
#include <wolfssl/wolfcrypt/pwdbased.h>
#include <wolfssl/wolfcrypt/srp.h>
#include <wolfssl/wolfcrypt/tsp.h>
#include <wolfssl/wolfcrypt/wc_lms.h>
#include <wolfssl/wolfcrypt/wc_mldsa.h>
#include <wolfssl/wolfcrypt/wc_mlkem.h>
#include <wolfssl/wolfcrypt/wc_slhdsa.h>
#include <wolfssl/wolfcrypt/wc_xmss.h>

/* wolfSSL's own test keys and certificates. */
#define USE_CERT_BUFFERS_2048
#define USE_CERT_BUFFERS_256
#define USE_CERT_BUFFERS_25519
#include <wolfssl/certs_test.h>

/* AFL edge coverage — provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

#define WOLFSSL_FUZZ_MAX_IN (16u * 1024u)

/* Work bounds: in-process, a slow input stalls the campaign. */
#define KEY_BITS_UNIT 64
#define MAX_PRIV_BITS 2048 /* key operations */
#define MAX_KDF_ITER 2048  /* PBKDF1, PBKDF2, PKCS#12 rounds */
#define MAX_STREAM 8       /* trailing DER objects */
#define MAX_ASN1_DEPTH 64
#define MAX_PEM_BLOCKS 8
#define MAX_CONF_EXTS 64
#define MAX_EXTS 64
#define MAX_BN_BYTES 128
#define MAX_FLIGHTS 64
#define OUT_CAP (2u * WOLFSSL_FUZZ_MAX_IN)

#define FIXED_TIME 1811808000 /* 2027-06-01: certs_test.h is valid */
#define RNG_SEED 0x9e3779b97f4a7c15ull
#define PASS "wolfssl test" /* password of the vendored encrypted keys */
#define CONF_NAME "fuzz.cnf"

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

/* IJON (--ijon): element counts are not coverage. One max slot per count,
 * value min(n, CAP) + 1, so n = 0 registers; n < 0 is not a count. */
enum wolf_ijon_slot {
    WOLF_IJON_CERT_EXT = 0,
    WOLF_IJON_CERT_SUBJ,
    WOLF_IJON_CRL_REV,
    WOLF_IJON_REQ_ATTR,
    WOLF_IJON_P7_SIGNERS,
    WOLF_IJON_P7_CERTS,
    WOLF_IJON_P12_CERTS,
    WOLF_IJON_OCSP_RESP,
    WOLF_IJON_CHAIN,
    WOLF_IJON_KEY_BITS, /* bits / 64 */
    WOLF_IJON_ASN1_DEPTH,
    WOLF_IJON_TLS_FLIGHTS, /* sends: the message callback skips encrypted ones */
    WOLF_IJON_CONF_VALUES,
};
#define WOLF_IJON_CAP 256
#if defined(__AFL_EDGE) && __AFL_EDGE
__AFL_NO_COV static void wolf_ijon(enum wolf_ijon_slot slot, int n) {
    if (n < 0) return;
    ijon_max((uint32_t)slot, (uint64_t)(n < WOLF_IJON_CAP ? n : WOLF_IJON_CAP) + 1u);
}
#else
#define wolf_ijon(slot, n) ((void)(n))
#define __AFL_NO_COV
#endif

/* ── Link-time guards ────────────────────────────────────────────── */
static uint64_t g_rng = RNG_SEED;
static const uint8_t *g_conf; /* what fopen(CONF_NAME) reads */
static size_t g_conf_n;

/* NCONF reads files only: one name maps to the input, the rest is absent. */
FILE *__wrap_fopen(const char *name, const char *mode) {
    (void)mode;
    if (!g_conf || strcmp(name, CONF_NAME)) return NULL;
    return fmemopen((void *)g_conf, g_conf_n, "rb");
}

time_t __wrap_time(time_t *t) {
    if (t) *t = FIXED_TIME;
    return FIXED_TIME;
}

int __wrap_gettimeofday(struct timeval *tv, void *tz) {
    (void)tz;
    tv->tv_sec = FIXED_TIME;
    tv->tv_usec = 0;
    return 0;
}

/* splitmix64, reseeded per exec. */
__AFL_NO_COV static void rng_fill(void *buf, size_t n) {
    unsigned char *p = buf;
    while (n) {
        uint64_t z = (g_rng += RNG_SEED);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        size_t k = n < sizeof z ? n : sizeof z;
        memcpy(p, &z, k);
        p += k;
        n -= k;
    }
}

ssize_t __wrap_getrandom(void *buf, size_t n, unsigned flags) {
    (void)flags;
    rng_fill(buf, n);
    return (ssize_t)n;
}

int __wrap_wc_RNG_GenerateBlock(WC_RNG *rng, byte *out, word32 n) {
    if (!rng || !out) return BAD_FUNC_ARG;
    rng_fill(out, n);
    return 0;
}

int __wrap_wc_RNG_GenerateByte(WC_RNG *rng, byte *out) {
    return __wrap_wc_RNG_GenerateBlock(rng, out, 1);
}

/* ── Fixed keys, certificates, contexts ──────────────────────────── */
enum cert_kind { CERT_RSA, CERT_EC, CERT_ED25519, CERT_KINDS };

static const struct {
    const unsigned char *cert, *key, *ca;
    int cert_n, key_n, ca_n;
} g_id[CERT_KINDS] = {
    { server_cert_der_2048, server_key_der_2048, ca_cert_der_2048,
      sizeof server_cert_der_2048, sizeof server_key_der_2048, sizeof ca_cert_der_2048 },
    { serv_ecc_der_256, ecc_key_der_256, ca_ecc_cert_der_256,
      sizeof serv_ecc_der_256, sizeof ecc_key_der_256, sizeof ca_ecc_cert_der_256 },
    { server_ed25519_cert, server_ed25519_key, ca_ed25519_cert,
      sizeof server_ed25519_cert, sizeof server_ed25519_key, sizeof ca_ed25519_cert },
};

static WOLFSSL_BIO *g_null; /* sink for all printers */
static WOLFSSL_CTX *g_tls, *g_dtls, *g_quic;
static WC_RNG g_wc_rng;
static byte g_ech[512];
static word32 g_ech_n;

static WOLFSSL_CTX *make_ctx(WOLFSSL_METHOD *method, int min_version);
static void ech_init(void);

static int wolfssl_init(void) {
    if (g_null) return 1;
    if (wolfSSL_Init() != WOLFSSL_SUCCESS || wc_InitRng(&g_wc_rng)) return 0;

    wc_PBKDF_max_iterations_set(MAX_KDF_ITER);
    g_tls = make_ctx(wolfSSLv23_method(), WOLFSSL_TLSV1);
    g_dtls = make_ctx(wolfDTLS_method(), WOLFSSL_DTLSV1);
    g_quic = make_ctx(wolfSSLv23_method(), WOLFSSL_TLSV1_3); /* set_quic_method wants 1.3 only */
    ech_init();
    g_null = wolfSSL_BIO_new(wolfSSL_BIO_s_null());
    wolfSSL_ERR_clear_error();
    return g_null != NULL;
}

/* Heap copy: exact bounds for ASAN, writable for in-place decoders. */
static byte *dup_in(const uint8_t *d, size_t n) {
    byte *p = malloc(n ? n : 1);
    if (p) memcpy(p, d, n);
    return p;
}

/* Re-encode a decoded object; i2d must accept anything d2i accepted. */
#define ROUND_TRIP(i2d_fn, obj, edge)                   \
    do {                                                \
        unsigned char *der_out = NULL;                  \
        int der_n = i2d_fn((obj), &der_out);            \
        __afl_map_edge((edge) + (der_n > 0 ? 1u : 0u)); \
        XFREE(der_out, NULL, DYNAMIC_TYPE_OPENSSL);     \
    } while (0)

/* ── Key operations ──────────────────────────────────────────────── */
static void key_sign(WOLFSSL_EVP_PKEY *pk, int is_private) {
    static const unsigned char msg[] = "fuzz";
    unsigned char sig[MAX_PRIV_BITS / 8 + 64] = { 0 };
    size_t len = sizeof sig;
    WOLFSSL_EVP_MD_CTX *mc = wolfSSL_EVP_MD_CTX_new();
    if (!mc) return;
    if (is_private && wolfSSL_EVP_DigestSignInit(mc, NULL, wolfSSL_EVP_sha256(), NULL, pk) == 1
        && wolfSSL_EVP_DigestSignUpdate(mc, msg, sizeof msg) == 1)
        wolfSSL_EVP_DigestSignFinal(mc, sig, &len);
    wolfSSL_EVP_MD_CTX_cleanup(mc);
    wolfSSL_EVP_MD_CTX_init(mc);
    if (wolfSSL_EVP_DigestVerifyInit(mc, NULL, wolfSSL_EVP_sha256(), NULL, pk) == 1
        && wolfSSL_EVP_DigestVerifyUpdate(mc, msg, sizeof msg) == 1)
        wolfSSL_EVP_DigestVerifyFinal(mc, sig, len <= sizeof sig ? len : sizeof sig);
    wolfSSL_EVP_MD_CTX_free(mc);
}

static void key_crypt(WOLFSSL_EVP_PKEY *pk, int is_private) {
    static const int pads[] = { WC_RSA_PKCS1_PADDING, WC_RSA_PKCS1_OAEP_PADDING };
    static const unsigned char msg[] = "fuzz";
    for (size_t i = 0; i < COUNT(pads); i++) {
        unsigned char ct[MAX_PRIV_BITS / 8 + 64], pt[sizeof ct];
        size_t ctl = sizeof ct, ptl = sizeof pt;
        WOLFSSL_EVP_PKEY_CTX *c = wolfSSL_EVP_PKEY_CTX_new(pk, NULL);
        if (c && wolfSSL_EVP_PKEY_encrypt_init(c) == 1
            && wolfSSL_EVP_PKEY_CTX_set_rsa_padding(c, pads[i]) == 1
            && wolfSSL_EVP_PKEY_encrypt(c, ct, &ctl, msg, sizeof msg) == 1
            && is_private && wolfSSL_EVP_PKEY_decrypt_init(c) == 1
            && wolfSSL_EVP_PKEY_CTX_set_rsa_padding(c, pads[i]) == 1)
            wolfSSL_EVP_PKEY_decrypt(c, pt, &ptl, ct, ctl);
        wolfSSL_EVP_PKEY_CTX_free(c);
    }
}

static void key_exchange(WOLFSSL_EVP_PKEY *pk) {
    size_t len = 0;
    unsigned char *out = NULL;
    WOLFSSL_EVP_PKEY_CTX *c = wolfSSL_EVP_PKEY_CTX_new(pk, NULL);
    if (c && wolfSSL_EVP_PKEY_derive_init(c) == 1 && wolfSSL_EVP_PKEY_derive_set_peer(c, pk) == 1
        && wolfSSL_EVP_PKEY_derive(c, NULL, &len) == 1 && (out = malloc(len ? len : 1)))
        wolfSSL_EVP_PKEY_derive(c, out, &len);
    free(out);
    wolfSSL_EVP_PKEY_CTX_free(c);
}

static void key_ops(WOLFSSL_EVP_PKEY *pk, int is_private) {
    int bits = wolfSSL_EVP_PKEY_bits(pk);
    wolf_ijon(WOLF_IJON_KEY_BITS, bits / KEY_BITS_UNIT);
    if (bits > MAX_PRIV_BITS) return;

    wolfSSL_EVP_PKEY_print_public(g_null, pk, 0, NULL);
    wolfSSL_PEM_write_bio_PUBKEY(g_null, pk);
    ROUND_TRIP(wolfSSL_i2d_PUBKEY, pk, 0x6504);
    key_crypt(pk, is_private);
    key_sign(pk, is_private);
    if (!is_private) return;

    ROUND_TRIP(wolfSSL_i2d_PrivateKey, pk, 0x6506);
    wolfSSL_PEM_write_bio_PrivateKey(g_null, pk, wolfSSL_EVP_aes_128_cbc(), NULL, 0, NULL, PASS);
    wolfSSL_PEM_write_bio_PKCS8PrivateKey(g_null, pk, wolfSSL_EVP_aes_256_cbc(), PASS,
                                          sizeof PASS - 1, NULL, NULL);
    key_exchange(pk);
}

/* wolfCrypt's key decoders, one struct per algorithm. */
#define DECODE_KEY(type, init, decode, release) \
    do {                                        \
        type *k = calloc(1, sizeof *k);         \
        word32 idx = 0;                         \
        if (k && !(init)) {                     \
            __afl_map_edge(0x6510 + ((decode) == 0)); \
            release;                            \
        }                                       \
        free(k);                                \
    } while (0)

static void native_keys(const uint8_t *d, word32 n) {
    DECODE_KEY(RsaKey, wc_InitRsaKey(k, NULL), wc_RsaPrivateKeyDecode(d, &idx, k, n), wc_FreeRsaKey(k));
    DECODE_KEY(RsaKey, wc_InitRsaKey(k, NULL), wc_RsaPublicKeyDecode(d, &idx, k, n), wc_FreeRsaKey(k));
    DECODE_KEY(ecc_key, wc_ecc_init(k), wc_EccPrivateKeyDecode(d, &idx, k, n), wc_ecc_free(k));
    DECODE_KEY(ecc_key, wc_ecc_init(k), wc_EccPublicKeyDecode(d, &idx, k, n), wc_ecc_free(k));
    DECODE_KEY(DsaKey, wc_InitDsaKey(k), wc_DsaPrivateKeyDecode(d, &idx, k, n), wc_FreeDsaKey(k));
    DECODE_KEY(DsaKey, wc_InitDsaKey(k), wc_DsaPublicKeyDecode(d, &idx, k, n), wc_FreeDsaKey(k));
    DECODE_KEY(DhKey, wc_InitDhKey(k), wc_DhKeyDecode(d, &idx, k, n), wc_FreeDhKey(k));
    DECODE_KEY(ed25519_key, wc_ed25519_init(k), wc_Ed25519PrivateKeyDecode(d, &idx, k, n), wc_ed25519_free(k));
    DECODE_KEY(ed25519_key, wc_ed25519_init(k), wc_Ed25519PublicKeyDecode(d, &idx, k, n), wc_ed25519_free(k));
    DECODE_KEY(ed448_key, wc_ed448_init(k), wc_Ed448PrivateKeyDecode(d, &idx, k, n), wc_ed448_free(k));
    DECODE_KEY(ed448_key, wc_ed448_init(k), wc_Ed448PublicKeyDecode(d, &idx, k, n), wc_ed448_free(k));
    DECODE_KEY(curve25519_key, wc_curve25519_init(k), wc_Curve25519KeyDecode(d, &idx, k, n), wc_curve25519_free(k));
    DECODE_KEY(curve448_key, wc_curve448_init(k), wc_Curve448PublicKeyDecode(d, &idx, k, n), wc_curve448_free(k));
    DECODE_KEY(wc_MlDsaKey, wc_MlDsaKey_Init(k, NULL, INVALID_DEVID), wc_MlDsaKey_PrivateKeyDecode(k, d, n, &idx), wc_MlDsaKey_Free(k));
    DECODE_KEY(wc_MlDsaKey, wc_MlDsaKey_Init(k, NULL, INVALID_DEVID), wc_MlDsaKey_PublicKeyDecode(k, d, n, &idx), wc_MlDsaKey_Free(k));
    DECODE_KEY(MlKemKey, wc_MlKemKey_Init(k, WC_ML_KEM_768, NULL, INVALID_DEVID), wc_MlKemKey_PrivateKeyDecode(k, d, n, &idx), wc_MlKemKey_Free(k));
    DECODE_KEY(MlKemKey, wc_MlKemKey_Init(k, WC_ML_KEM_768, NULL, INVALID_DEVID), wc_MlKemKey_PublicKeyDecode(k, d, n, &idx), wc_MlKemKey_Free(k));
    DECODE_KEY(SlhDsaKey, wc_SlhDsaKey_Init(k, SLHDSA_SHAKE128F, NULL, INVALID_DEVID), wc_SlhDsaKey_PrivateKeyDecode(d, &idx, k, n), wc_SlhDsaKey_Free(k));
    DECODE_KEY(SlhDsaKey, wc_SlhDsaKey_Init(k, SLHDSA_SHAKE128F, NULL, INVALID_DEVID), wc_SlhDsaKey_PublicKeyDecode(d, &idx, k, n), wc_SlhDsaKey_Free(k));
}

/* ── DER stream ──────────────────────────────────────────────────── */
struct blob {
    const uint8_t *p;
    size_t n;
};

struct stream {
    WOLFSSL_X509 *leaf;
    struct blob certs[MAX_STREAM], crls[MAX_STREAM], key;
    int n_certs, n_crls;
};

/* Definite TLV: header length, 0 if malformed; *len = content length. */
__AFL_NO_COV static size_t tlv_head(const uint8_t *d, size_t n, size_t *len) {
    if (n < 2) return 0;
    size_t head = 2;
    *len = d[1];
    if (d[1] & 0x80) {
        size_t k = d[1] & 0x7f;
        if (!k || k > 4 || n < 2 + k) return 0;
        for (*len = 0; head < 2 + k; head++) *len = *len << 8 | d[head];
    }
    return *len <= n - head ? head : 0;
}

/* cert || cert || CRL || key, in any order: chains, recipients, signers. */
static void stream_parse(struct stream *s, const uint8_t *d, size_t n) {
    memset(s, 0, sizeof *s);
    for (int i = 0; n && i < MAX_STREAM; i++) {
        size_t len, head = tlv_head(d, n, &len);
        if (!head) break;

        struct blob b = { d, head + len };
        const unsigned char *p = d;
        WOLFSSL_X509 *x = wolfSSL_d2i_X509(NULL, &p, (int)b.n);
        WOLFSSL_X509_CRL *crl = x ? NULL : wolfSSL_d2i_X509_CRL(NULL, d, (int)b.n);
        if (x) s->certs[s->n_certs++] = b;
        else if (crl) s->crls[s->n_crls++] = b;
        else if (!s->key.p) s->key = b;

        if (x && !s->leaf) s->leaf = x;
        else wolfSSL_X509_free(x);
        wolfSSL_X509_CRL_free(crl);
        d += b.n;
        n -= b.n;
    }
}

static WOLFSSL_EVP_PKEY *stream_key(const struct stream *s) {
    const unsigned char *p = s->key.p;
    return p ? wolfSSL_d2i_AutoPrivateKey(NULL, &p, (long)s->key.n) : NULL;
}

/* Keep walking past errors: later checks are paths too. */
static int verify_continue(int ok, WOLFSSL_X509_STORE_CTX *ctx) {
    (void)ok;
    (void)ctx;
    return 1;
}

/* Trust anchor = last certificate of the stream, itself if alone. */
static WOLFSSL_CERT_MANAGER *manager_of(const struct stream *s) {
    WOLFSSL_CERT_MANAGER *cm = wolfSSL_CertManagerNew();
    if (!cm || !s->n_certs) return cm;
    const struct blob *root = &s->certs[s->n_certs - 1];
    wolfSSL_CertManagerLoadCABuffer(cm, root->p, (long)root->n, WOLFSSL_FILETYPE_ASN1);
    return cm;
}

/* wolfCrypt path: DecodedCert, then the certificate manager. */
static void chain_native(const struct stream *s) {
    WOLFSSL_CERT_MANAGER *cm = manager_of(s);
    if (!cm) return;
    DecodedCert dc;
    wc_InitDecodedCert(&dc, s->certs[0].p, (word32)s->certs[0].n, NULL);
    __afl_map_edge(0x6110 + (wc_ParseCert(&dc, CERT_TYPE, VERIFY, cm) == 0));
    wc_FreeDecodedCert(&dc);

    for (int i = s->n_certs - 1; i >= 0; i--)
        wolfSSL_CertManagerVerifyBuffer(cm, s->certs[i].p, (long)s->certs[i].n, WOLFSSL_FILETYPE_ASN1);
    if (s->n_crls) {
        wolfSSL_CertManagerEnableCRL(cm, WOLFSSL_CRL_CHECKALL);
        for (int i = 0; i < s->n_crls; i++)
            wolfSSL_CertManagerLoadCRLBuffer(cm, s->crls[i].p, (long)s->crls[i].n, WOLFSSL_FILETYPE_ASN1);
        wolfSSL_CertManagerCheckCRL(cm, s->certs[0].p, (int)s->certs[0].n);
    }
    wolfSSL_CertManagerFree(cm);
}

/* Compatibility path: X509_STORE. */
static void chain_compat(const struct stream *s) {
    WOLFSSL_X509_STORE *st = wolfSSL_X509_STORE_new();
    WOLFSSL_X509_STORE_CTX *ctx = wolfSSL_X509_STORE_CTX_new();
    WOLFSSL_STACK *chain = wolfSSL_sk_X509_new_null();
    for (int i = 1; i < s->n_certs; i++) {
        const unsigned char *p = s->certs[i].p;
        WOLFSSL_X509 *x = wolfSSL_d2i_X509(NULL, &p, (int)s->certs[i].n);
        if (x && wolfSSL_sk_X509_push(chain, x) <= 0) wolfSSL_X509_free(x);
    }
    const unsigned char *p = s->certs[s->n_certs - 1].p;
    WOLFSSL_X509 *root = wolfSSL_d2i_X509(NULL, &p, (int)s->certs[s->n_certs - 1].n);
    if (root) wolfSSL_X509_STORE_add_cert(st, root);
    wolfSSL_X509_STORE_set_verify_cb(st, verify_continue);

    if (wolfSSL_X509_STORE_CTX_init(ctx, st, s->leaf, chain) == WOLFSSL_SUCCESS) {
        wolfSSL_X509_verify_cert(ctx);
        WOLFSSL_STACK *built = wolfSSL_X509_STORE_CTX_get_chain(ctx);
        wolf_ijon(WOLF_IJON_CHAIN, built ? wolfSSL_sk_X509_num(built) : -1);
    }
    wolfSSL_X509_STORE_CTX_free(ctx);
    wolfSSL_X509_STORE_free(st);
    wolfSSL_X509_free(root);
    wolfSSL_sk_X509_pop_free(chain, wolfSSL_X509_free);
}

static void cert_exts(WOLFSSL_X509 *x) {
    int n = wolfSSL_X509_get_ext_count(x);
    wolf_ijon(WOLF_IJON_CERT_EXT, n);
    for (int i = 0; i < n && i < MAX_EXTS; i++) {
        WOLFSSL_X509_EXTENSION *ext = wolfSSL_X509_get_ext(x, i);
        if (ext) wolfSSL_X509V3_EXT_print(g_null, ext, 0, 0);
    }

    wolfSSL_GENERAL_NAMES_free(wolfSSL_X509_get_ext_d2i(x, WC_NID_subject_alt_name, NULL, NULL));
    wolfSSL_BASIC_CONSTRAINTS_free(wolfSSL_X509_get_ext_d2i(x, WC_NID_basic_constraints, NULL, NULL));
    wolfSSL_AUTHORITY_KEYID_free(wolfSSL_X509_get_ext_d2i(x, WC_NID_authority_key_identifier, NULL, NULL));
    wolfSSL_sk_DIST_POINT_pop_free(wolfSSL_X509_get_ext_d2i(x, WC_NID_crl_distribution_points, NULL, NULL), NULL);
    while (wolfSSL_X509_get_next_altname(x)) {}
}

static void cert_queries(const struct stream *s) {
    WOLFSSL_X509 *x = s->leaf;
    cert_exts(x);
    wolf_ijon(WOLF_IJON_CERT_SUBJ, wolfSSL_X509_NAME_entry_count(wolfSSL_X509_get_subject_name(x)));

    wolfSSL_X509_print(g_null, x);
    wolfSSL_X509_NAME_print_ex(g_null, wolfSSL_X509_get_issuer_name(x), 0, WOLFSSL_XN_FLAG_RFC2253);
    wolfSSL_PEM_write_bio_X509(g_null, x);
    ROUND_TRIP(wolfSSL_i2d_X509, x, 0x6102);
    wolfSSL_X509_check_ca(x);
    wolfSSL_X509_check_host(x, "www.example.com", 0, 0, NULL);
    wolfSSL_X509_check_ip_asc(x, "127.0.0.1", 0);
    wolfSSL_X509_check_issued(x, x);

    WOLFSSL_EVP_PKEY *pk = wolfSSL_X509_get_pubkey(x);
    __afl_map_edge(0x6104 + (pk ? 1u : 0u));
    if (pk && wolfSSL_EVP_PKEY_bits(pk) <= MAX_PRIV_BITS) wolfSSL_X509_verify(x, pk);
    if (pk) key_ops(pk, 0);
    wolfSSL_EVP_PKEY_free(pk);
}

/* PKCS#7 whole, then in chunks: the streaming decoder is separate state. */
typedef int (*p7_decode)(wc_PKCS7 *, byte *, word32, byte *, word32);

static int p7_verify(wc_PKCS7 *p7, byte *in, word32 n, byte *out, word32 cap) {
    (void)out;
    (void)cap;
    return wc_PKCS7_VerifySignedData(p7, in, n);
}

static void p7_run(const struct stream *s, p7_decode fn, const uint8_t *d, size_t n, size_t chunk) {
    static byte secret[32];
    wc_PKCS7 *p7 = wc_PKCS7_New(NULL, INVALID_DEVID);
    byte *in = dup_in(d, n), *out = malloc(OUT_CAP);
    byte *cert = s->n_certs ? dup_in(s->certs[0].p, s->certs[0].n) : NULL;
    byte *key = s->key.p ? dup_in(s->key.p, s->key.n) : NULL;
    if (!p7 || !in || !out) goto done;

    wc_PKCS7_InitWithCert(p7, cert, cert ? (word32)s->certs[0].n : 0);
    if (key) {
        p7->privateKey = key;
        p7->privateKeySz = (word32)s->key.n;
    }
    p7->rng = &g_wc_rng;
    p7->encryptionKey = secret;
    p7->encryptionKeySz = sizeof secret;
    wc_PKCS7_SetKey(p7, secret, sizeof secret);
    wc_PKCS7_SetPassword(p7, (byte *)PASS, sizeof PASS - 1);

    int rc = WC_PKCS7_WANT_READ_E;
    for (size_t off = 0; off < n && rc == WC_PKCS7_WANT_READ_E; off += chunk) {
        size_t k = n - off < chunk ? n - off : chunk;
        rc = fn(p7, in + off, (word32)k, out, OUT_CAP);
    }
    __afl_map_edge(0x6410 + (rc >= 0 ? 1u : 0u));
    if (fn != p7_verify || rc < 0) goto done;

    int certs = 0;
    for (size_t i = 0; i < COUNT(p7->cert); i++) certs += p7->certSz[i] > 0;
    wolf_ijon(WOLF_IJON_P7_CERTS, certs);
done:
    wc_PKCS7_Free(p7);
    free(in);
    free(out);
    free(cert);
    free(key);
}

static void der_pkcs7(const struct stream *s, const uint8_t *d, size_t n) {
    static const p7_decode fns[] = {
        p7_verify, wc_PKCS7_DecodeEnvelopedData, wc_PKCS7_DecodeAuthEnvelopedData,
        wc_PKCS7_DecodeEncryptedData,
    };
    for (size_t i = 0; i < COUNT(fns); i++) {
        p7_run(s, fns[i], d, n, n);
        p7_run(s, fns[i], d, n, n / 4 + 1);
    }

    const unsigned char *p = d;
    PKCS7 *p7 = wolfSSL_d2i_PKCS7(NULL, &p, (int)n);
    __afl_map_edge(0x6400 + (p7 ? 1u : 0u));
    if (!p7) return;
    WOLFSSL_X509_STORE *st = wolfSSL_X509_STORE_new();
    WOLFSSL_STACK *signers = wolfSSL_PKCS7_get0_signers(p7, NULL, 0);
    wolf_ijon(WOLF_IJON_P7_SIGNERS, signers ? wolfSSL_sk_X509_num(signers) : -1);
    wolfSSL_sk_X509_pop_free(signers, NULL);
    wolfSSL_PKCS7_verify(p7, NULL, st, NULL, g_null, PKCS7_NOVERIFY);
    ROUND_TRIP(wolfSSL_i2d_PKCS7, p7, 0x6402);
    wolfSSL_PKCS7_free(p7);
    wolfSSL_X509_STORE_free(st);
}

/* Produce with the stream's key, consume the result: both directions. */
static void produce_pkcs7(const struct stream *s) {
    typedef int (*p7_encode)(wc_PKCS7 *, byte *, word32);
    static const struct { p7_encode enc; p7_decode dec; int cipher; } ways[] = {
        { wc_PKCS7_EncodeSignedData, p7_verify, 0 },
        { wc_PKCS7_EncodeEnvelopedData, wc_PKCS7_DecodeEnvelopedData, AES256CBCb },
        { wc_PKCS7_EncodeAuthEnvelopedData, wc_PKCS7_DecodeAuthEnvelopedData, AES256GCMb },
    };
    for (size_t i = 0; i < COUNT(ways); i++) {
        wc_PKCS7 *p7 = wc_PKCS7_New(NULL, INVALID_DEVID);
        byte *out = malloc(OUT_CAP), *cert = dup_in(s->certs[0].p, s->certs[0].n);
        byte *key = dup_in(s->key.p, s->key.n);
        if (p7 && out && cert && key && !wc_PKCS7_InitWithCert(p7, cert, (word32)s->certs[0].n)) {
            p7->rng = &g_wc_rng;
            p7->content = (byte *)"fuzz";
            p7->contentSz = 4;
            p7->contentOID = DATA;
            p7->encryptOID = ways[i].cipher;
            p7->hashOID = SHA256h;
            p7->privateKey = key;
            p7->privateKeySz = (word32)s->key.n;
            int len = ways[i].enc(p7, out, OUT_CAP);
            if (len > 0) p7_run(s, ways[i].dec, out, (size_t)len, (size_t)len);
        }
        wc_PKCS7_Free(p7);
        free(out);
        free(cert);
        free(key);
    }
}

static void der_certs(const struct stream *s) {
    __afl_map_edge(0x6100 + (s->leaf ? 1u : 0u));
    if (!s->leaf) return;
    cert_queries(s);
    chain_native(s);
    chain_compat(s);

    WOLFSSL_EVP_PKEY *key = stream_key(s);
    if (key && wolfSSL_EVP_PKEY_bits(key) <= MAX_PRIV_BITS
        && wolfSSL_X509_check_private_key(s->leaf, key) == WOLFSSL_SUCCESS)
        produce_pkcs7(s);
    wolfSSL_EVP_PKEY_free(key);
}

static void der_crl(const struct stream *s) {
    __afl_map_edge(0x6200 + (s->n_crls ? 1u : 0u));
    if (!s->n_crls) return;
    WOLFSSL_X509_CRL *crl = wolfSSL_d2i_X509_CRL(NULL, s->crls[0].p, (int)s->crls[0].n);
    if (!crl) return;

    WOLFSSL_STACK *rev = wolfSSL_X509_CRL_get_REVOKED(crl);
    wolf_ijon(WOLF_IJON_CRL_REV, rev ? wolfSSL_sk_X509_REVOKED_num(rev) : -1);
    wolfSSL_X509_CRL_print(g_null, crl);
    WOLFSSL_EVP_PKEY *pk = s->leaf ? wolfSSL_X509_get_pubkey(s->leaf) : NULL;
    if (pk && wolfSSL_EVP_PKEY_bits(pk) <= MAX_PRIV_BITS) wolfSSL_X509_CRL_verify(crl, pk);
    wolfSSL_EVP_PKEY_free(pk);
    wolfSSL_X509_CRL_free(crl);
}

static void der_req(const uint8_t *d, size_t n) {
    WOLFSSL_X509 *req = wolfSSL_X509_REQ_d2i(NULL, d, (int)n);
    __afl_map_edge(0x6300 + (req ? 1u : 0u));
    if (!req) return;
    wolf_ijon(WOLF_IJON_REQ_ATTR, wolfSSL_X509_REQ_get_attr_count(req));

    wolfSSL_X509_REQ_print(g_null, req);
    ROUND_TRIP(wolfSSL_i2d_X509_REQ, req, 0x6302);
    WOLFSSL_EVP_PKEY *pk = wolfSSL_X509_get_pubkey(req);
    if (pk && wolfSSL_EVP_PKEY_bits(pk) <= MAX_PRIV_BITS) wolfSSL_X509_REQ_verify(req, pk);
    wolfSSL_EVP_PKEY_free(pk);
    wolfSSL_X509_free(req);
}

/* Attribute certificate (RFC 5755). */
static void der_acert(const struct stream *s, const uint8_t *d, size_t n) {
    WOLFSSL_X509_ACERT *a = wolfSSL_X509_ACERT_load_certificate_buffer(d, (int)n, WOLFSSL_FILETYPE_ASN1);
    __afl_map_edge(0x6800 + (a ? 1u : 0u));
    if (!a) return;
    wolfSSL_X509_ACERT_print(g_null, a);
    WOLFSSL_EVP_PKEY *pk = s->leaf ? wolfSSL_X509_get_pubkey(s->leaf) : NULL;
    if (pk) wolfSSL_X509_ACERT_verify(a, pk);
    wolfSSL_EVP_PKEY_free(pk);
    wolfSSL_X509_ACERT_free(a);
}

static void der_pkcs12(const uint8_t *d, size_t n) {
    static const char *const passes[] = { PASS, "" };
    for (size_t i = 0; i < COUNT(passes); i++) {
        WC_PKCS12 *p12 = wc_PKCS12_new();
        if (!p12) return;
        byte *key = NULL, *cert = NULL;
        word32 key_n = 0, cert_n = 0;
        WC_DerCertList *ca = NULL;
        int ok = wc_d2i_PKCS12(d, (word32)n, p12) == 0;
        __afl_map_edge(0x6600 + (ok ? 1u : 0u));
        if (ok && wc_PKCS12_parse(p12, passes[i], &key, &key_n, &cert, &cert_n, &ca) == 0) {
            int total = cert != NULL;
            for (WC_DerCertList *c = ca; c; c = c->next) total++;
            wolf_ijon(WOLF_IJON_P12_CERTS, total);
            if (key) native_keys(key, key_n);
        }
        XFREE(key, NULL, DYNAMIC_TYPE_PUBLIC_KEY);
        XFREE(cert, NULL, DYNAMIC_TYPE_PKCS);
        wc_FreeCertList(ca, NULL);
        wc_PKCS12_free(p12);
        if (!ok) return;
    }
}

static void der_keys(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    WOLFSSL_EVP_PKEY *k = wolfSSL_d2i_AutoPrivateKey(NULL, &p, (long)n);
    __afl_map_edge(0x6500 + (k ? 1u : 0u));
    if (k) key_ops(k, 1);
    wolfSSL_EVP_PKEY_free(k);

    p = d;
    k = wolfSSL_d2i_PUBKEY(NULL, &p, (long)n);
    __afl_map_edge(0x6502 + (k ? 1u : 0u));
    if (k) key_ops(k, 0);
    wolfSSL_EVP_PKEY_free(k);
    native_keys(d, (word32)n);

    byte *enc = dup_in(d, n);
    int len = enc ? wc_DecryptPKCS8Key(enc, (word32)n, PASS, sizeof PASS - 1) : -1;
    if (len > 0) native_keys(enc, (word32)len);
    free(enc);
}

static void der_ocsp(const struct stream *s, const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    OcspResponse *r = wolfSSL_d2i_OCSP_RESPONSE(NULL, &p, (int)n);
    __afl_map_edge(0x6900 + (r ? 1u : 0u));
    WOLFSSL_OCSP_BASICRESP *bs = r ? wolfSSL_OCSP_response_get1_basic(r) : NULL;
    if (bs) {
        WOLFSSL_X509_STORE *st = wolfSSL_X509_STORE_new();
        wolf_ijon(WOLF_IJON_OCSP_RESP, wolfSSL_OCSP_resp_count(bs));
        wolfSSL_OCSP_basic_verify(bs, NULL, st, 0);
        wolfSSL_X509_STORE_free(st);
    }
    wolfSSL_OCSP_BASICRESP_free(bs);
    wolfSSL_OCSP_RESPONSE_free(r);

    WOLFSSL_CERT_MANAGER *cm = r ? manager_of(s) : NULL;
    byte *in = cm ? dup_in(d, n) : NULL;
    if (in && wolfSSL_CertManagerEnableOCSP(cm, 0) == WOLFSSL_SUCCESS)
        wolfSSL_CertManagerCheckOCSPResponse(cm, in, (int)n, NULL, NULL, NULL, NULL);
    free(in);
    wolfSSL_CertManagerFree(cm);

    /* As a request: the responder answers for the test CA. */
    OcspResponder *rsp = wc_OcspResponder_new(NULL, 1);
    byte out[4096];
    word32 out_n = sizeof out;
    if (rsp && wc_OcspResponder_AddSigner(rsp, ca_cert_der_2048, sizeof ca_cert_der_2048,
                                          ca_key_der_2048, sizeof ca_key_der_2048, NULL, 0) == 0)
        wc_OcspResponder_WriteResponse(rsp, d, (word32)n, out, &out_n);
    wc_OcspResponder_free(rsp);
}

/* RFC 3161: request, response, and the token's TSTInfo. */
static void der_tsp(const struct stream *s, const uint8_t *d, size_t n) {
    TspRequest req;
    if (!wc_TspRequest_Init(&req) && !wc_TspRequest_Decode(&req, d, (word32)n)) {
        byte out[1024];
        word32 len = sizeof out;
        __afl_map_edge(0x6a00);
        wc_TspRequest_Encode(&req, out, &len);
    }

    TspTstInfo info;
    if (!wc_TspTstInfo_Init(&info) && !wc_TspTstInfo_Decode(&info, d, (word32)n)) __afl_map_edge(0x6a01);
    TspResponse resp;
    if (wc_TspResponse_Init(&resp) || wc_TspResponse_Decode(&resp, d, (word32)n)) return;
    __afl_map_edge(0x6a02);
    wc_TspTstInfo_Init(&info);
    wc_TspResponse_Verify(&resp, s->n_certs ? s->certs[0].p : NULL,
                          s->n_certs ? (word32)s->certs[0].n : 0, &info);
}

static WOLFSSL_ASN1_INTEGER *ts_serial(WOLFSSL_TS_RESP_CTX *ctx, void *arg) {
    (void)ctx;
    (void)arg;
    WOLFSSL_ASN1_INTEGER *n = wolfSSL_ASN1_INTEGER_new();
    if (n) wolfSSL_ASN1_INTEGER_set(n, 1);
    return n;
}

static WOLFSSL_TS_RESP *ts_answer(const uint8_t *d, size_t n) {
    const unsigned char *kp = tsa_key_der_2048;
    WOLFSSL_EVP_PKEY *key = wolfSSL_d2i_AutoPrivateKey(NULL, &kp, sizeof tsa_key_der_2048);
    WOLFSSL_X509 *cert = wolfSSL_X509_d2i(NULL, tsa_cert_der_2048, sizeof tsa_cert_der_2048);
    WOLFSSL_ASN1_OBJECT *policy = wolfSSL_OBJ_txt2obj("1.2.3.4", 1);
    WOLFSSL_TS_RESP_CTX *c = wolfSSL_TS_RESP_CTX_new();
    WOLFSSL_BIO *in = wolfSSL_BIO_new_mem_buf(d, (int)n);
    WOLFSSL_TS_RESP *r = NULL;
    if (c && in && wolfSSL_TS_RESP_CTX_set_signer_cert(c, cert) == 1
        && wolfSSL_TS_RESP_CTX_set_signer_key(c, key) == 1
        && wolfSSL_TS_RESP_CTX_set_def_policy(c, policy) == 1) {
        wolfSSL_TS_RESP_CTX_set_signer_digest(c, wolfSSL_EVP_sha256());
        wolfSSL_TS_RESP_CTX_set_serial_cb(c, ts_serial, NULL);
        wolfSSL_TS_RESP_CTX_set_accuracy(c, 1, 2, 3);
        r = wolfSSL_TS_RESP_create_response(c, in);
    }
    wolfSSL_BIO_free(in);
    wolfSSL_TS_RESP_CTX_free(c);
    wolfSSL_ASN1_OBJECT_free(policy);
    wolfSSL_X509_free(cert);
    wolfSSL_EVP_PKEY_free(key);
    return r;
}

static void ts_verify(WOLFSSL_TS_REQ *q, WOLFSSL_TS_RESP *r) {
    WOLFSSL_TS_VERIFY_CTX *v = q ? wolfSSL_TS_REQ_to_TS_VERIFY_CTX(q, NULL) : wolfSSL_TS_VERIFY_CTX_new();
    if (!v) return;
    WOLFSSL_X509 *ca = wolfSSL_X509_d2i(NULL, ca_cert_der_2048, sizeof ca_cert_der_2048);
    WOLFSSL_X509_STORE *st = wolfSSL_X509_STORE_new();
    wolfSSL_X509_STORE_add_cert(st, ca);
    wolfSSL_TS_VERIFY_CTX_add_flags(v, TS_VFY_VERSION | TS_VFY_SIGNATURE);
    wolfSSL_TS_VERIFY_CTX_set_store(v, st); /* owns st */
    __afl_map_edge(0x6a10 + (wolfSSL_TS_RESP_verify_response(v, r) == 1 ? 1u : 0u));
    wolfSSL_TS_VERIFY_CTX_free(v);
    wolfSSL_X509_free(ca);
}

/* The OpenSSL-compatible TS_* layer: answer a request, check a response. */
static void der_ts(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    WOLFSSL_TS_RESP *r = wolfSSL_d2i_TS_RESP(NULL, &p, (long)n);
    if (r) {
        ts_verify(NULL, r);
        ROUND_TRIP(wolfSSL_i2d_TS_RESP, r, 0x6a12);
    }
    wolfSSL_TS_RESP_free(r);

    p = d;
    WOLFSSL_TS_REQ *q = wolfSSL_d2i_TS_REQ(NULL, &p, (long)n);
    if (!q) return;
    ROUND_TRIP(wolfSSL_i2d_TS_REQ, q, 0x6a14);
    r = ts_answer(d, n);
    if (r) ts_verify(q, r);
    WOLFSSL_TS_TST_INFO *info = r ? wolfSSL_TS_RESP_get_tst_info(r) : NULL;
    if (info) {
        wolfSSL_TS_TST_INFO_get_policy_id(info);
        wolfSSL_TS_TST_INFO_get_accuracy(info);
        wolfSSL_TS_TST_INFO_get_tsa(info);
        ROUND_TRIP(wolfSSL_i2d_TS_TST_INFO, info, 0x6a16);
    }
    wolfSSL_TS_RESP_free(r);
    wolfSSL_TS_REQ_free(q);
}

/* Deepest constructed nesting, iterative: 30 .. 30 .. 05 00 -> 3. */
__AFL_NO_COV static int asn1_depth(const uint8_t *d, size_t n) {
    const uint8_t *end[MAX_ASN1_DEPTH], *p = d;
    int depth = 0, best = 0;
    end[0] = d + n;

    while (p < end[depth]) {
        size_t len, head = tlv_head(p, (size_t)(end[depth] - p), &len);
        if (!head) break;
        if (depth + 1 > best) best = depth + 1;

        int nested = (p[0] & ASN_CONSTRUCTED) && len && depth + 1 < MAX_ASN1_DEPTH;
        p += head;
        if (nested) end[++depth] = p + len;
        else p += len;
        while (depth && p >= end[depth]) depth--;
    }
    return best;
}

static void run_der(const uint8_t *d, size_t n) {
    wolf_ijon(WOLF_IJON_ASN1_DEPTH, asn1_depth(d, n));

    struct stream s;
    stream_parse(&s, d, n);
    der_certs(&s);
    der_crl(&s);
    der_pkcs7(&s, d, n);
    der_ocsp(&s, d, n);
    der_tsp(&s, d, n);
    der_ts(d, n);
    der_acert(&s, d, n);
    if (!s.leaf && !s.n_crls) {
        der_req(d, n);
        der_pkcs12(d, n);
        der_keys(d, n);
    }
    wolfSSL_X509_free(s.leaf);
    wolfSSL_ERR_clear_error();
}

/* ── Text ────────────────────────────────────────────────────────── */
static WOLFSSL_BIO *mem_bio(const uint8_t *d, size_t n) {
    return wolfSSL_BIO_new_mem_buf(d, (int)n);
}

/* Every block goes to the DER surfaces; encrypted ones to the readers. */
static void text_pem(const uint8_t *d, size_t n) {
    static const int types[] = { CERT_TYPE, CRL_TYPE, CERTREQ_TYPE, PRIVATEKEY_TYPE, PUBLICKEY_TYPE, DH_PARAM_TYPE };
    WOLFSSL_BIO *in = mem_bio(d, n);
    char *name = NULL, *hdr = NULL;
    unsigned char *der = NULL;
    long len;
    for (int i = 0; i < MAX_PEM_BLOCKS && wolfSSL_PEM_read_bio(in, &name, &hdr, &der, &len) == 1; i++) {
        if (len > 0) run_der(der, (size_t)len);
        XFREE(name, NULL, DYNAMIC_TYPE_TMP_BUFFER);
        XFREE(hdr, NULL, DYNAMIC_TYPE_TMP_BUFFER);
        XFREE(der, NULL, DYNAMIC_TYPE_TMP_BUFFER);
        name = hdr = NULL;
        der = NULL;
    }
    wolfSSL_BIO_free(in);

    for (size_t i = 0; i < COUNT(types); i++) {
        DerBuffer *out = NULL;
        EncryptedInfo info;
        int is_ecc = 0;
        memset(&info, 0, sizeof info);
        wc_PemToDer(d, (long)n, types[i], &out, NULL, &info, &is_ecc);
        wc_FreeDer(&out);
    }
    byte *key = malloc(n);
    int key_n = key ? wc_KeyPemToDer(d, (int)n, key, (int)n, PASS) : -1;
    if (key_n > 0) native_keys(key, (word32)key_n);
    free(key);

    in = mem_bio(d, n);
    wolfSSL_EVP_PKEY_free(wolfSSL_PEM_read_bio_PrivateKey(in, NULL, NULL, PASS));
    wolfSSL_BIO_free(in);
    in = mem_bio(d, n);
    wolfSSL_sk_X509_INFO_pop_free(wolfSSL_PEM_X509_INFO_read_bio(in, NULL, NULL, PASS), wolfSSL_X509_INFO_free);
    wolfSSL_BIO_free(in);
}

/* name = value: an extension, an OID, a number and a time. */
static void conf_value(WOLFSSL_CONF *conf, const WOLFSSL_CONF_VALUE *cv) {
    WOLFSSL_X509V3_CTX ctx;
    memset(&ctx, 0, sizeof ctx);
    WOLFSSL_X509_EXTENSION *ext = wolfSSL_X509V3_EXT_nconf(conf, &ctx, cv->name, cv->value);
    if (ext) wolfSSL_X509V3_EXT_print(g_null, ext, 0, 0);
    wolfSSL_X509_EXTENSION_free(ext);
    wolfSSL_ASN1_OBJECT_free(wolfSSL_OBJ_txt2obj(cv->value, 0));

    WOLFSSL_ASN1_TIME *t = wolfSSL_ASN1_TIME_new();
    if (t && wolfSSL_ASN1_TIME_set_string(t, cv->value) == 1) wolfSSL_ASN1_TIME_print(g_null, t);
    wolfSSL_ASN1_TIME_free(t);
    if (strlen(cv->value) > MAX_BN_BYTES) return;

    WOLFSSL_BIGNUM *b = NULL;
    wolfSSL_BN_hex2bn(&b, cv->value);
    wolfSSL_BN_dec2bn(&b, cv->value);
    wolfSSL_BN_free(b);
}

/* The section list is private; "default" and each [name] are not. */
static void text_conf(const uint8_t *d, size_t n) {
    WOLFSSL_CONF *conf = wolfSSL_NCONF_new(NULL);
    long line;
    g_conf = d;
    g_conf_n = n;
    int total = 0, ok = wolfSSL_NCONF_load(conf, CONF_NAME, &line) == WOLFSSL_SUCCESS;
    g_conf = NULL;
    const char *p = (const char *)d, *end = p + n;
    char sec[64] = "default";

    for (int i = 0; ok && i < MAX_STREAM; i++) {
        WOLFSSL_STACK *vals = wolfSSL_NCONF_get_section(conf, sec);
        for (int j = 0; j < wolfSSL_sk_CONF_VALUE_num(vals); j++) {
            const WOLFSSL_CONF_VALUE *cv = wolfSSL_sk_CONF_VALUE_value(vals, j);
            if (cv && cv->name && cv->value && total++ < MAX_CONF_EXTS) conf_value(conf, cv);
        }

        size_t len = 0;
        p = memchr(p, '[', (size_t)(end - p));
        if (!p) break;
        for (p++; p < end && *p == ' '; p++) {}
        for (; p < end && *p != ' ' && *p != ']' && len + 1 < sizeof sec; p++) sec[len++] = *p;
        sec[len] = 0;
    }
    if (total) wolf_ijon(WOLF_IJON_CONF_VALUES, total);
    wolfSSL_NCONF_free(conf);
}

static void text_smime(const uint8_t *d, size_t n) {
    WOLFSSL_BIO *in = mem_bio(d, n), *body = NULL;
    PKCS7 *p7 = wolfSSL_SMIME_read_PKCS7(in, &body);
    if (p7) wolfSSL_PKCS7_verify(p7, NULL, NULL, body, g_null, PKCS7_NOVERIFY);
    wolfSSL_PKCS7_free(p7);
    wolfSSL_BIO_free(body);
    wolfSSL_BIO_free(in);
}

static void run_text(const uint8_t *d, size_t n) {
    text_pem(d, n);
    text_conf(d, n);
    text_smime(d, n);
}

/* ── TLS loopback ────────────────────────────────────────────────── */
/* Client and server in one process, joined by two wires. Payload:
 *   [proto][cert][cipher][group][flags][flags2][reserved] ([flight][off16][xor])*
 * The tuples corrupt chosen bytes in flight; none = clean handshake.
 * proto: 0-3 TLS 1.3 1.2 1.1 1.0, 4-6 DTLS 1.3 1.2 1.0, +8 QUIC: the same
 * messages without records. cipher: 0 = default list, else one suite. */
#define TLS_HDR 7
#define TLS_MUT 4
#define PROTO_DTLS 4
#define PROTO_QUIC 8

enum tls_flag {
    TLS_F_CLIENT_AUTH = 1,
    TLS_F_ALPN = 2,
    TLS_F_PSK = 4,
    TLS_F_RESUME = 8,
    TLS_F_REKEY = 16,
    TLS_F_OCSP = 32,
    TLS_F_ECH = 64,
    TLS_F_EARLY = 128,
};

enum tls_flag2 {
    TLS_F2_MFL = 1,
    TLS_F2_CID = 2,
    TLS_F2_HRR = 4, /* client offers no key share */
    TLS_F2_TRUNC_HMAC = 8,
    TLS_F2_SRTP = 16,
    TLS_F2_POST_AUTH = 32,
};

/* One direction. A segment is one send: a datagram for DTLS, a QUIC CRYPTO
 * chunk with its level for QUIC. */
struct wire {
    struct tls_run *run;
    size_t n, off;       /* bytes stored, bytes of seg[at] consumed */
    int segs, at, dgram;
    size_t len[MAX_FLIGHTS];
    WOLFSSL_ENCRYPTION_LEVEL level[MAX_FLIGHTS];
    size_t pos[MAX_FLIGHTS];
    byte buf[4 * WOLFSSL_FUZZ_MAX_IN];
};

struct tls_run {
    const uint8_t *mut; /* corruption tuples */
    size_t n_mut;
    int flights;
};

static struct wire g_wire[2]; /* [0] is read by the client, [1] by the server */

static int wire_put(struct wire *w, WOLFSSL_ENCRYPTION_LEVEL level, const void *d, size_t n) {
    if (w->at == w->segs) w->at = w->segs = 0, w->n = w->off = 0;
    if (w->segs == MAX_FLIGHTS || n > sizeof w->buf - w->n) return 0;
    byte *p = w->buf + w->n;
    memcpy(p, d, n);
    for (size_t i = 0; n && i < w->run->n_mut; i++) {
        const uint8_t *m = w->run->mut + i * TLS_MUT;
        if (m[0] == w->run->flights) p[((size_t)m[1] << 8 | m[2]) % n] ^= m[3];
    }
    w->run->flights++;
    w->level[w->segs] = level;
    w->pos[w->segs] = w->n;
    w->len[w->segs++] = n;
    w->n += n;
    return 1;
}

static int wire_send(WOLFSSL *ssl, char *buf, int n, void *ctx) {
    (void)ssl;
    return wire_put(ctx, wolfssl_encryption_initial, buf, (size_t)n) ? n : WOLFSSL_CBIO_ERR_GENERAL;
}

static int wire_recv(WOLFSSL *ssl, char *buf, int n, void *ctx) {
    struct wire *w = ctx;
    (void)ssl;
    if (w->at == w->segs) return WOLFSSL_CBIO_ERR_WANT_READ;
    size_t left = w->len[w->at] - w->off, k = (size_t)n < left ? (size_t)n : left;
    memcpy(buf, w->buf + w->pos[w->at] + w->off, k);
    w->off += k;
    if (w->dgram || w->off == w->len[w->at]) w->at++, w->off = 0;
    return (int)k;
}

static unsigned int psk_client(WOLFSSL *s, const char *hint, char *id, unsigned int idn,
                               unsigned char *psk, unsigned int pskn) {
    (void)s;
    (void)hint;
    (void)pskn;
    snprintf(id, idn, "fuzz");
    memset(psk, 1, 32);
    return 32;
}

static unsigned int psk_server(WOLFSSL *s, const char *id, unsigned char *psk, unsigned int pskn) {
    (void)s;
    (void)id;
    (void)pskn;
    memset(psk, 1, 32);
    return 32;
}

static int ocsp_staple(WOLFSSL *s, void *arg) {
    static const unsigned char try_later[] = { 0x30, 0x03, 0x0a, 0x01, 0x03 };
    (void)arg;
    unsigned char *r = XMALLOC(sizeof try_later, NULL, DYNAMIC_TYPE_OPENSSL);
    if (!r) return WOLFSSL_OCSP_STATUS_CB_NOACK;
    memcpy(r, try_later, sizeof try_later);
    wolfSSL_set_tlsext_status_ocsp_resp(s, r, sizeof try_later);
    return WOLFSSL_OCSP_STATUS_CB_OK;
}

static WOLFSSL_CTX *make_ctx(WOLFSSL_METHOD *method, int min_version) {
    static const unsigned char ticket_keys[WOLFSSL_TICKET_KEYS_SZ] = { 1 };
    WOLFSSL_CTX *c = wolfSSL_CTX_new(method);
    if (!c) return NULL;
    wolfSSL_CTX_SetMinVersion(c, min_version);
    wolfSSL_CTX_set_session_cache_mode(c, WOLFSSL_SESS_CACHE_OFF);
    wolfSSL_CTX_set_tlsext_ticket_keys(c, ticket_keys, sizeof ticket_keys);
    wolfSSL_CTX_set_tlsext_status_cb(c, ocsp_staple);
    wolfSSL_CTX_set_max_early_data(c, 1024);
    wolfSSL_CTX_SetTmpDH_buffer(c, dh_key_der_2048, sizeof dh_key_der_2048, WOLFSSL_FILETYPE_ASN1);
    wolfSSL_CTX_SetIORecv(c, wire_recv);
    wolfSSL_CTX_SetIOSend(c, wire_send);
    for (size_t i = 0; i < CERT_KINDS; i++)
        wolfSSL_CTX_load_verify_buffer(c, g_id[i].ca, g_id[i].ca_n, WOLFSSL_FILETYPE_ASN1);
    return c;
}

static void ech_init(void) {
    if (!g_tls || wolfSSL_CTX_GenerateEchConfig(g_tls, "public.example", 0, 0, 0) != WOLFSSL_SUCCESS) return;
    g_ech_n = sizeof g_ech;
    if (wolfSSL_CTX_GetEchConfigs(g_tls, g_ech, &g_ech_n) != WOLFSSL_SUCCESS) g_ech_n = 0;
}

static int cipher_count(void) {
    static int n;
    while (wolfSSL_get_cipher_list(n)) n++;
    return n;
}

static WOLFSSL_CTX *ctx_of(uint8_t proto) {
    if (proto & PROTO_QUIC) return g_quic;
    return proto & PROTO_DTLS ? g_dtls : g_tls;
}

static void tls_version(WOLFSSL *s, uint8_t proto) {
    static const int vers[] = {
        TLS1_3_VERSION, TLS1_2_VERSION, TLS1_1_VERSION, TLS1_VERSION,
        DTLS1_3_VERSION, DTLS1_2_VERSION, DTLS1_VERSION, DTLS1_2_VERSION,
    };
    if (proto & PROTO_QUIC) return;
    wolfSSL_set_max_proto_version(s, vers[proto & 7]);
    if (!(proto & PROTO_DTLS)) return;
    wolfSSL_dtls_set_using_nonblock(s, 1);
    if (!(proto & 3)) wolfSSL_dtls13_allow_ch_frag(s, 1);
}

static void tls_use_cert(WOLFSSL *s, int kind) {
    kind %= CERT_KINDS;
    wolfSSL_use_certificate_buffer(s, g_id[kind].cert, g_id[kind].cert_n, WOLFSSL_FILETYPE_ASN1);
    wolfSSL_use_PrivateKey_buffer(s, g_id[kind].key, g_id[kind].key_n, WOLFSSL_FILETYPE_ASN1);
}

/* Both ends: role, version, suite, extensions. */
static WOLFSSL *tls_end(const uint8_t *h, int server, struct tls_run *run) {
    static const word16 groups[] = {
        WOLFSSL_ECC_X25519, WOLFSSL_ECC_SECP256R1, WOLFSSL_ECC_SECP384R1, WOLFSSL_ECC_SECP521R1,
        WOLFSSL_ECC_X448, WOLFSSL_FFDHE_2048, WOLFSSL_X25519MLKEM768, WOLFSSL_SECP256R1MLKEM768,
        WOLFSSL_ML_KEM_512, WOLFSSL_ML_KEM_1024, WOLFSSL_ECC_BRAINPOOLP256R1,
    };
    WOLFSSL *s = wolfSSL_new(ctx_of(h[0]));
    if (!s) return NULL;
    if (server) wolfSSL_set_accept_state(s);
    else wolfSSL_set_connect_state(s);

    g_wire[server] = (struct wire){ 0 };
    g_wire[server].run = run;
    g_wire[server].dgram = h[0] & PROTO_DTLS;
    wolfSSL_SetIOReadCtx(s, &g_wire[server]);
    wolfSSL_SetIOWriteCtx(s, &g_wire[!server]);
    tls_version(s, h[0]);

    if (h[2]) wolfSSL_set_cipher_list(s, wolfSSL_get_cipher_list(h[2] % cipher_count()));
    word16 group = groups[h[3] % COUNT(groups)];
    if (h[3]) wolfSSL_UseSupportedCurve(s, group);
    if (h[3] && !server && !(h[5] & TLS_F2_HRR)) wolfSSL_UseKeyShare(s, group);
    if (!server && h[5] & TLS_F2_HRR) wolfSSL_NoKeyShares(s);
    if (h[4] & TLS_F_PSK) {
        wolfSSL_set_psk_client_callback(s, psk_client);
        wolfSSL_set_psk_server_callback(s, psk_server);
    }
    if (h[4] & TLS_F_ALPN) wolfSSL_UseALPN(s, "h2,http/1.1", 11, WOLFSSL_ALPN_CONTINUE_ON_MISMATCH);
    wolfSSL_UseSecureRenegotiation(s);
    if (h[5] & TLS_F2_CID) wolfSSL_dtls_cid_use(s);
    if (h[5] & TLS_F2_CID) wolfSSL_dtls_cid_set(s, (unsigned char *)"cid", 3);
    if (h[5] & TLS_F2_SRTP) wolfSSL_set_tlsext_use_srtp(s, "SRTP_AES128_CM_SHA1_80:SRTP_AEAD_AES_128_GCM");
    return s;
}

static void tls_client_config(WOLFSSL *c, const uint8_t *h) {
    wolfSSL_UseSNI(c, WOLFSSL_SNI_HOST_NAME, "localhost", 9);
    wolfSSL_set_verify(c, WOLFSSL_VERIFY_PEER, verify_continue);
    wolfSSL_UseSessionTicket(c);
    if (h[4] & TLS_F_CLIENT_AUTH) tls_use_cert(c, h[1]);
    if (h[4] & TLS_F_OCSP) wolfSSL_UseOCSPStapling(c, WOLFSSL_CSR_OCSP, 0);
    if (h[4] & TLS_F_ECH && g_ech_n) wolfSSL_SetEchConfigs(c, g_ech, g_ech_n);
    if (h[5] & TLS_F2_MFL) wolfSSL_UseMaxFragment(c, WOLFSSL_MFL_2_9);
    if (h[5] & TLS_F2_TRUNC_HMAC) wolfSSL_UseTruncatedHMAC(c);
    if (h[5] & TLS_F2_POST_AUTH) wolfSSL_allow_post_handshake_auth(c);
}

static void tls_server_config(WOLFSSL *s, const uint8_t *h) {
    tls_use_cert(s, h[1]);
    if (h[4] & TLS_F_CLIENT_AUTH) wolfSSL_set_verify(s, WOLFSSL_VERIFY_PEER, verify_continue);
    if (h[0] == PROTO_DTLS) wolfSSL_send_hrr_cookie(s, (const unsigned char *)"fuzz", 4);
}

static void tls_step(WOLFSSL *s) {
    unsigned char buf[2048];
    if (!wolfSSL_is_init_finished(s)) wolfSSL_SSL_do_handshake(s);
    else for (int i = 0; i < MAX_STREAM && wolfSSL_read(s, buf, sizeof buf) > 0; i++) {}
}

/* Until a whole round moves no bytes. */
static void tls_pump(struct tls_run *run, WOLFSSL *c, WOLFSSL *s) {
    while (run->flights < MAX_FLIGHTS) {
        int before = run->flights;
        tls_step(c);
        tls_step(s);
        if (run->flights == before) return;
    }
}

static void tls_rekey(struct tls_run *run, WOLFSSL *c, WOLFSSL *s, const uint8_t *h) {
    if (wolfSSL_version(c) == TLS1_3_VERSION || wolfSSL_version(c) == DTLS1_3_VERSION) {
        wolfSSL_update_keys(c);
        if (h[5] & TLS_F2_POST_AUTH) wolfSSL_request_certificate(s);
    } else {
        wolfSSL_Rehandshake(c);
    }
    tls_pump(run, c, s);
}

/* One connection; returns a resumable session if the peer issued one. */
static WOLFSSL_SESSION *tls_once(const uint8_t *h, struct tls_run *run, WOLFSSL_SESSION *resume) {
    WOLFSSL *c = tls_end(h, 0, run), *s = tls_end(h, 1, run);
    WOLFSSL_SESSION *sess = NULL;
    if (!c || !s) goto done;

    tls_client_config(c, h);
    tls_server_config(s, h);
    if (resume) wolfSSL_set_session(c, resume);
    if (resume && h[4] & TLS_F_EARLY) {
        unsigned char early[64];
        int len;
        wolfSSL_write_early_data(c, "early", 5, &len);
        wolfSSL_read_early_data(s, early, sizeof early, &len);
    }
    tls_pump(run, c, s);

    if (wolfSSL_is_init_finished(c) && wolfSSL_is_init_finished(s)) {
        wolfSSL_write(c, "ping", 4);
        wolfSSL_write(s, "pong", 4);
        tls_pump(run, c, s);
        if (h[4] & TLS_F_REKEY) tls_rekey(run, c, s, h);
        sess = wolfSSL_get1_session(c);
        wolfSSL_shutdown(c);
        wolfSSL_shutdown(s);
        wolfSSL_shutdown(c);
    }
done:
    wolfSSL_free(c);
    wolfSSL_free(s);
    return sess;
}

/* QUIC: handshake bytes go straight from one side to the other. */
static int quic_secrets(WOLFSSL *s, WOLFSSL_ENCRYPTION_LEVEL level, const uint8_t *rd,
                        const uint8_t *wr, size_t n) {
    (void)s;
    (void)level;
    (void)rd;
    (void)wr;
    (void)n;
    return 1;
}

static int quic_add(WOLFSSL *s, WOLFSSL_ENCRYPTION_LEVEL level, const uint8_t *d, size_t n) {
    struct wire *w = wolfSSL_get_app_data(s);
    return wire_put(w, level, d, n);
}

static int quic_flush(WOLFSSL *s) {
    (void)s;
    return 1;
}

static int quic_alert(WOLFSSL *s, WOLFSSL_ENCRYPTION_LEVEL level, uint8_t alert) {
    (void)s;
    (void)level;
    (void)alert;
    return 1;
}

static void quic_step(WOLFSSL *s, struct wire *in) {
    for (; in->at < in->segs; in->at++)
        wolfSSL_provide_quic_data(s, in->level[in->at], in->buf + in->pos[in->at], in->len[in->at]);
    if (!wolfSSL_is_init_finished(s)) wolfSSL_SSL_do_handshake(s);
    else wolfSSL_process_quic_post_handshake(s);
}

static void quic_once(const uint8_t *h, struct tls_run *run) {
    static const WOLFSSL_QUIC_METHOD method = {
        .set_encryption_secrets = quic_secrets,
        .add_handshake_data = quic_add,
        .flush_flight = quic_flush,
        .send_alert = quic_alert,
    };
    static const uint8_t params[] = { 0x01, 0x02, 0x40, 0x64 }; /* max_idle_timeout */
    const uint8_t hdr[TLS_HDR] = { PROTO_QUIC, h[1], h[2], h[3], h[4] | TLS_F_ALPN, h[5], 0 };
    WOLFSSL *end[2] = { tls_end(hdr, 0, run), tls_end(hdr, 1, run) };
    if (!end[0] || !end[1]) goto done;

    tls_client_config(end[0], hdr);
    tls_server_config(end[1], hdr);
    for (int i = 0; i < 2; i++) {
        wolfSSL_set_app_data(end[i], &g_wire[!i]);
        wolfSSL_set_quic_method(end[i], &method);
        wolfSSL_set_quic_transport_params(end[i], params, sizeof params);
    }
    while (run->flights < MAX_FLIGHTS) {
        int before = run->flights;
        quic_step(end[0], &g_wire[0]);
        quic_step(end[1], &g_wire[1]);
        if (run->flights == before) break;
    }
done:
    wolfSSL_free(end[0]);
    wolfSSL_free(end[1]);
}

static int run_tls_loop(const uint8_t *d, size_t n) {
    if (n < TLS_HDR || !g_tls || !g_dtls) return 0;
    struct tls_run run = { d + TLS_HDR, (n - TLS_HDR) / TLS_MUT, 0 };

    if (d[0] & PROTO_QUIC) {
        quic_once(d, &run);
        wolf_ijon(WOLF_IJON_TLS_FLIGHTS, run.flights);
        return 0;
    }
    WOLFSSL_SESSION *sess = tls_once(d, &run, NULL);
    wolf_ijon(WOLF_IJON_TLS_FLIGHTS, run.flights);
    if (sess && d[4] & TLS_F_RESUME) {
        run.flights = 0;
        wolfSSL_SESSION_print(g_null, sess);
        ROUND_TRIP(wolfSSL_i2d_SSL_SESSION, sess, 0x6700);
        wolfSSL_SESSION_free(tls_once(d, &run, sess));
    }
    wolfSSL_SESSION_free(sess);
    return 0;
}

/* Raw records: the peer is the input, once per role. */
static void records(uint8_t proto, const uint8_t *d, size_t n) {
    for (int server = 0; server < 2; server++) {
        const uint8_t h[TLS_HDR] = { proto, 0, 0, 0, TLS_F_CLIENT_AUTH, 0, 0 };
        struct tls_run run = { 0 };
        g_wire[!server].run = &run; /* the peer that does not exist */
        g_wire[!server].segs = g_wire[!server].at = 0;
        WOLFSSL *s = tls_end(h, server, &run);
        if (!s) return;
        if (server) tls_server_config(s, h);
        else tls_client_config(s, h);
        if (!server) wolfSSL_SSL_do_handshake(s);
        wire_put(&g_wire[server], wolfssl_encryption_initial, d, n);
        for (int i = 0; i < MAX_STREAM; i++) tls_step(s);
        wolfSSL_free(s);
    }
}

static int run_tls_records(const uint8_t *d, size_t n) {
    records(0, d, n);
    return 0;
}

/* Version 1.3 and 1.2 have separate record layers. */
static int run_dtls_records(const uint8_t *d, size_t n) {
    records(PROTO_DTLS, d, n);
    records(PROTO_DTLS | 1, d, n);
    return 0;
}

/* ── Symmetric primitives ────────────────────────────────────────── */
/* Fixed bytes stand in for keys and IVs the input is too short to give. */
static const uint8_t g_fixed[64] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+";

static void sym_cipher(int which, int enc, const uint8_t *d, size_t n) {
    static const char *const names[] = {
        "AES-128-CBC", "AES-192-CBC", "AES-256-CBC", "AES-128-CTR", "AES-192-CTR", "AES-256-CTR",
        "AES-128-ECB", "AES-192-ECB", "AES-256-ECB", "AES-128-CFB1", "AES-192-CFB1", "AES-256-CFB1",
        "AES-128-CFB8", "AES-192-CFB8", "AES-256-CFB8", "AES-128-CFB128", "AES-192-CFB128",
        "AES-256-CFB128", "AES-128-OFB", "AES-192-OFB", "AES-256-OFB", "AES-128-XTS", "AES-256-XTS",
        "AES-128-GCM", "AES-192-GCM", "AES-256-GCM", "AES-128-CCM", "AES-192-CCM", "AES-256-CCM",
        "ARIA-128-GCM", "ARIA-192-GCM", "ARIA-256-GCM", "DES-CBC", "DES-ECB", "DES-EDE3-CBC",
        "DES-EDE3-ECB", "ARC4", "CHACHA20", "CHACHA20-POLY1305", "NULL",
    };
    const WOLFSSL_EVP_CIPHER *alg = wolfSSL_EVP_get_cipherbyname(names[(size_t)which % COUNT(names)]);
    WOLFSSL_EVP_CIPHER_CTX *c = alg ? wolfSSL_EVP_CIPHER_CTX_new() : NULL;
    uint8_t *out = malloc(n + 64);
    int len = 0, more = 0;
    size_t head = n / 3; /* two updates: partial-block buffering */
    if (c && out && wolfSSL_EVP_CipherInit_ex(c, alg, NULL, g_fixed, g_fixed + 32, enc & 1) == 1) {
        wolfSSL_EVP_CIPHER_CTX_set_padding(c, enc >> 1 & 1);
        if (wolfSSL_EVP_CipherUpdate(c, out, &len, d, (int)head) == 1
            && wolfSSL_EVP_CipherUpdate(c, out + len, &more, d + head, (int)(n - head)) == 1)
            wolfSSL_EVP_CipherFinal(c, out + len + more, &more);
    }
    free(out);
    wolfSSL_EVP_CIPHER_CTX_free(c);
}

/* [tag 16] [ad 8] ciphertext, for every AEAD wolfCrypt has. */
static void sym_aead(int which, const uint8_t *d, size_t n) {
    if (n < 25) return;
    const byte *tag = d, *ad = d + 16, *ct = d + 24;
    word32 len = (word32)(n - 24);
    byte *out = malloc(len + 16), siv[16];
    if (!out) return;
    Aes aes;
    memcpy(siv, tag, sizeof siv);
    switch (which % 7) {
    case 0:
    case 1:
        if (wc_AesInit(&aes, NULL, INVALID_DEVID)) break;
        if (which % 7 && !wc_AesCcmSetKey(&aes, g_fixed, 16))
            (void)!wc_AesCcmDecrypt(&aes, out, ct, len, g_fixed, 12, tag, 16, ad, 8);
        else if (!wc_AesGcmSetKey(&aes, g_fixed, 32))
            (void)!wc_AesGcmDecrypt(&aes, out, ct, len, g_fixed, 1 + d[0] % 32, tag, 16, ad, 8);
        wc_AesFree(&aes);
        break;
    case 2: (void)!wc_ChaCha20Poly1305_Decrypt(g_fixed, g_fixed, ad, 8, ct, len, tag, out); break;
    case 3: (void)!wc_AesSivDecrypt(g_fixed, 32, ad, 8, g_fixed, 12, ct, len, siv, out); break;
    case 4: (void)!wc_AesEaxDecryptAuth(g_fixed, 16, out, ct, len, g_fixed, 12, tag, 16, ad, 8); break;
    case 5: (void)!wc_XChaCha20Poly1305_Decrypt(out, len, ct, len, ad, 8, g_fixed, 24, g_fixed, 32); break;
    case 6: (void)!wc_AesKeyUnWrap(g_fixed, 16, ct, len, out, len, NULL); break;
    }
    free(out);
}

/* Digests wc_Hash does not dispatch. */
static void sym_old_digest(int which, const uint8_t *d, word32 n) {
    byte out[WC_MAX_DIGEST_SIZE];
    word32 half = n / 2; /* two updates: partial-block buffering */
    Blake2b b2b;
    Blake2s b2s;
    wc_Md4 md4;
    switch (which & 3) {
    case 0:
        if (wc_InitBlake2b_WithKey(&b2b, 64, g_fixed, 32)) break;
        wc_Blake2bUpdate(&b2b, d, half);
        wc_Blake2bUpdate(&b2b, d + half, n - half);
        wc_Blake2bFinal(&b2b, out, 64);
        break;
    case 1:
        if (wc_InitBlake2s(&b2s, 32)) break;
        wc_Blake2sUpdate(&b2s, d, half);
        wc_Blake2sUpdate(&b2s, d + half, n - half);
        wc_Blake2sFinal(&b2s, out, 32);
        break;
    case 2:
        wc_InitMd4(&md4);
        wc_Md4Update(&md4, d, half);
        wc_Md4Update(&md4, d + half, n - half);
        wc_Md4Final(&md4, out);
        break;
    default: wc_Md2Hash(d, n, out); break;
    }
}

static void sym_digest(int which, const uint8_t *d, size_t n) {
    static const enum wc_HashType types[] = {
        WC_HASH_TYPE_SHA256, WC_HASH_TYPE_SHA, WC_HASH_TYPE_MD5, WC_HASH_TYPE_SHA512,
        WC_HASH_TYPE_SHA3_256, WC_HASH_TYPE_SHA224, WC_HASH_TYPE_SHA384, WC_HASH_TYPE_SHA3_512,
        WC_HASH_TYPE_SHA3_224, WC_HASH_TYPE_SHA3_384, WC_HASH_TYPE_SHA512_256,
    };
    enum wc_HashType t = types[(size_t)which % COUNT(types)];
    byte out[WC_MAX_DIGEST_SIZE];
    int len = wc_HashGetDigestSize(t);
    if (len > 0) wc_Hash(t, d, (word32)n, out, (word32)len);

    Hmac h;
    if (!wc_HmacInit(&h, NULL, INVALID_DEVID) && !wc_HmacSetKey(&h, (int)t, g_fixed, 32)) {
        wc_HmacUpdate(&h, d, (word32)n);
        wc_HmacFinal(&h, out);
    }
    wc_HmacFree(&h);
    wc_PBKDF2(out, d, (int)n, g_fixed, 8, 8, 32, (int)t);
    sym_old_digest(which, d, (word32)n);
}

/* [kind][index] data */
static int run_sym(const uint8_t *d, size_t n) {
    if (n < 3) return 0;
    if (d[0] % 3 == 0) sym_cipher(d[1], d[0] / 3, d + 2, n - 2);
    if (d[0] % 3 == 1) sym_aead(d[1], d + 2, n - 2);
    if (d[0] % 3 == 2) sym_digest(d[1], d + 2, n - 2);
    return 0;
}

/* ── Curves, post-quantum, HPKE, SRP, bignums ────────────────────── */
/* [curve] point || signature, equal halves: import, check, verify, ECDH. */
static int run_ecc(const uint8_t *d, size_t n) {
    ecc_key pub, priv;
    byte out[MAX_ECC_BYTES];
    word32 len = sizeof out;
    int ok;
    if (n < 3 || !wc_ecc_is_valid_idx(d[0] % 32)) return 0;
    int curve = wc_ecc_get_curve_id(d[0] % 32), size = wc_ecc_get_curve_size_from_id(curve);
    word32 half = (word32)(n - 1) / 2;

    if (wc_ecc_init(&pub)) return 0;
    if (wc_ecc_init(&priv)) goto done;
    if (wc_ecc_import_x963_ex(d + 1, half, &pub, curve)) goto both;
    __afl_map_edge(0x6b00 + (wc_ecc_check_key(&pub) == 0));
    wc_ecc_verify_hash(d + 1 + half, (word32)(n - 1) - half, g_fixed, 32, &ok, &pub);
    if (size > 0 && !wc_ecc_make_key_ex(&g_wc_rng, size, &priv, curve)) {
        wc_ecc_set_rng(&priv, &g_wc_rng);
        wc_ecc_shared_secret(&priv, &pub, out, &len);
    }
both:
    wc_ecc_free(&priv);
done:
    wc_ecc_free(&pub);
    return 0;
}

/* point || signature || message for the RFC 7748 / 8032 curves. */
static int run_edwards(const uint8_t *d, size_t n) {
    int ok;
    byte out[CURVE448_KEY_SIZE];
    word32 len = sizeof out;
    if (n < ED25519_PUB_KEY_SIZE + ED25519_SIG_SIZE) return 0;

    ed25519_key e;
    wc_ed25519_init(&e);
    if (!wc_ed25519_import_public(d, ED25519_PUB_KEY_SIZE, &e))
        wc_ed25519_verify_msg(d + ED25519_PUB_KEY_SIZE, ED25519_SIG_SIZE, g_fixed, 32, &ok, &e);
    wc_ed25519_free(&e);

    curve25519_key a, b;
    wc_curve25519_init(&a);
    wc_curve25519_init(&b);
    wc_curve25519_set_rng(&a, &g_wc_rng);
    if (!wc_curve25519_make_key(&g_wc_rng, CURVE25519_KEYSIZE, &a)
        && !wc_curve25519_import_public(d, CURVE25519_KEYSIZE, &b))
        wc_curve25519_shared_secret(&a, &b, out, &len);
    wc_curve25519_free(&a);
    wc_curve25519_free(&b);

    if (n < ED448_PUB_KEY_SIZE + ED448_SIG_SIZE) return 0;
    ed448_key g;
    wc_ed448_init(&g);
    if (!wc_ed448_import_public(d, ED448_PUB_KEY_SIZE, &g))
        wc_ed448_verify_msg(d + ED448_PUB_KEY_SIZE, ED448_SIG_SIZE, g_fixed, 32, &ok, &g, NULL, 0);
    wc_ed448_free(&g);
    return 0;
}

static void pqc_mlkem(int which, const uint8_t *d, word32 n) {
    static const int types[] = { WC_ML_KEM_512, WC_ML_KEM_768, WC_ML_KEM_1024 };
    byte ss[64], *ct;
    word32 ctl = 0;
    MlKemKey *k = wc_MlKemKey_New(types[(size_t)which % COUNT(types)], NULL, INVALID_DEVID);
    if (!k) return;
    if (!wc_MlKemKey_DecodePublicKey(k, d, n) && !wc_MlKemKey_CipherTextSize(k, &ctl) && (ct = malloc(ctl))) {
        wc_MlKemKey_Encapsulate(k, ct, ss, &g_wc_rng);
        free(ct);
    }
    wc_MlKemKey_Delete(k, NULL);

    k = wc_MlKemKey_New(types[(size_t)which % COUNT(types)], NULL, INVALID_DEVID);
    if (k && !wc_MlKemKey_MakeKey(k, &g_wc_rng)) wc_MlKemKey_Decapsulate(k, ss, d, n);
    if (k) wc_MlKemKey_Delete(k, NULL);
}

/* public key || signature; the public size comes from the parameter set. */
static void pqc_mldsa(int which, const uint8_t *d, word32 n) {
    static const byte levels[] = { WC_ML_DSA_44, WC_ML_DSA_65, WC_ML_DSA_87 };
    int pub = 0, ok = 0;
    wc_MlDsaKey *k = calloc(1, sizeof *k);
    if (!k || wc_MlDsaKey_Init(k, NULL, INVALID_DEVID)) goto done;
    if (!wc_MlDsaKey_SetParams(k, levels[(size_t)which % COUNT(levels)])
        && !wc_MlDsaKey_GetPubLen(k, &pub) && n > (word32)pub
        && !wc_MlDsaKey_ImportPubRaw(k, d, (word32)pub))
        wc_MlDsaKey_VerifyCtx(k, d + pub, n - (word32)pub, NULL, 0, g_fixed, 32, &ok);
    wc_MlDsaKey_Free(k);
done:
    free(k);
}

static void pqc_slhdsa(int which, const uint8_t *d, word32 n) {
    SlhDsaKey *k = calloc(1, sizeof *k);
    if (!k || wc_SlhDsaKey_Init(k, (enum SlhDsaParam)(which % 6), NULL, INVALID_DEVID)) goto done;
    int pub = wc_SlhDsaKey_PublicSize(k);
    if (pub > 0 && n > (word32)pub && !wc_SlhDsaKey_ImportPublic(k, d, (word32)pub))
        wc_SlhDsaKey_Verify(k, NULL, 0, g_fixed, 32, d + pub, n - (word32)pub);
    wc_SlhDsaKey_Free(k);
done:
    free(k);
}

/* Stateful hash signatures: the public key names its parameters. */
static void pqc_stateful(const uint8_t *d, word32 n) {
    word32 pub = 0;
    LmsKey *l = calloc(1, sizeof *l);
    if (l && !wc_LmsKey_Init(l, NULL, INVALID_DEVID)) {
        if (!wc_LmsKey_SetParameters(l, 1, 10, 8) && !wc_LmsKey_GetPubLen(l, &pub) && n > pub
            && !wc_LmsKey_ImportPubRaw(l, d, pub))
            wc_LmsKey_Verify(l, d + pub, n - pub, g_fixed, 32);
        wc_LmsKey_Free(l);
    }
    free(l);

    XmssKey *x = calloc(1, sizeof *x);
    if (x && !wc_XmssKey_Init(x, NULL, INVALID_DEVID)) {
        if (!wc_XmssKey_SetParamStr(x, "XMSS-SHA2_10_256") && !wc_XmssKey_GetPubLen(x, &pub) && n > pub
            && !wc_XmssKey_ImportPubRaw(x, d, pub))
            wc_XmssKey_Verify(x, d + pub, n - pub, g_fixed, 32);
        wc_XmssKey_Free(x);
    }
    free(x);
}

/* [algorithm][parameter set] key and signature or ciphertext */
static int run_pqc(const uint8_t *d, size_t n) {
    if (n < 3) return 0;
    word32 len = (word32)n - 2;
    switch (d[0] % 4) {
    case 0: pqc_mlkem(d[1], d + 2, len); break;
    case 1: pqc_mldsa(d[1], d + 2, len); break;
    case 2: pqc_slhdsa(d[1], d + 2, len); break;
    case 3: pqc_stateful(d + 2, len); break;
    }
    return 0;
}

/* [kem][aead] encapsulated key || ciphertext; then ECH configs. */
static int run_hpke(const uint8_t *d, size_t n) {
    static const word16 kems[] = { DHKEM_X25519_HKDF_SHA256, DHKEM_P256_HKDF_SHA256, DHKEM_P384_HKDF_SHA384 };
    static const word32 enc_len[] = { 32, 65, 97 };
    if (n < 3) return 0;
    size_t kem = d[0] % COUNT(kems);
    word32 enc = enc_len[kem];
    void *key = NULL;
    Hpke hpke;
    if (!wc_HpkeInit(&hpke, kems[kem], HKDF_SHA256, d[1] & 1 ? HPKE_AES_256_GCM : HPKE_AES_128_GCM, NULL)
        && !wc_HpkeGenerateKeyPair(&hpke, &key, &g_wc_rng)) {
        byte *in = dup_in(d + 2, n - 2), *out = malloc(n);
        if (in && out && n - 2 > enc + 16)
            wc_HpkeOpenBase(&hpke, key, in, (word16)enc, (byte *)"info", 4, (byte *)"aad", 3,
                            in + enc, (word32)(n - 2 - enc - 16), out);
        free(in);
        free(out);
        wc_HpkeFreeKey(&hpke, kems[kem], key, NULL);
    }

    WOLFSSL *s = wolfSSL_new(g_tls);
    if (s) wolfSSL_SetEchConfigs(s, d + 2, (word32)n - 2);
    wolfSSL_free(s);
    return 0;
}

/* [side] peer public value, against a fixed account. */
static int run_srp(const uint8_t *d, size_t n) {
    static const byte g2[] = { 2 };
    byte ours[256], *peer;
    word32 len = sizeof ours;
    if (n < 2 || n - 1 > sizeof ours || !(peer = dup_in(d + 1, n - 1))) return 0;
    int client = d[0] & 1;
    Srp srp;
    if (!wc_SrpInit(&srp, SRP_TYPE_SHA256, client ? SRP_CLIENT_SIDE : SRP_SERVER_SIDE)) {
        int ok = !wc_SrpSetUsername(&srp, (const byte *)"fuzz", 4)
            && !wc_SrpSetParams(&srp, dh_p, sizeof dh_p, g2, sizeof g2, g_fixed, 16)
            && !(client ? wc_SrpSetPassword(&srp, (const byte *)PASS, sizeof PASS - 1)
                        : wc_SrpSetVerifier(&srp, g_fixed, 32))
            && !wc_SrpGetPublic(&srp, ours, &len);
        if (ok && !wc_SrpComputeKey(&srp, client ? ours : peer, client ? len : (word32)n - 1,
                                    client ? peer : ours, client ? (word32)n - 1 : len))
            wc_SrpVerifyPeersProof(&srp, peer, 32);
        wc_SrpTerm(&srp);
    }
    free(peer);
    return 0;
}

/* a || b || m, equal thirds. */
static int run_bn(const uint8_t *d, size_t n) {
    int len = (int)(n / 3 > MAX_BN_BYTES ? MAX_BN_BYTES : n / 3);
    if (!len) return 0;
    WOLFSSL_BN_CTX *bc = wolfSSL_BN_CTX_new();
    WOLFSSL_BIGNUM *a = wolfSSL_BN_bin2bn(d, len, NULL), *b = wolfSSL_BN_bin2bn(d + len, len, NULL);
    WOLFSSL_BIGNUM *m = wolfSSL_BN_bin2bn(d + 2 * len, len, NULL);
    WOLFSSL_BIGNUM *r = wolfSSL_BN_new(), *q = wolfSSL_BN_new();
    wolfSSL_BN_mul(r, a, b, bc);
    wolfSSL_BN_gcd(r, a, b, bc);
    if (!wolfSSL_BN_is_zero(m)) {
        wolfSSL_BN_div(q, r, a, m, bc);
        wolfSSL_BN_mod_mul(r, a, b, m, bc);
        wolfSSL_BN_mod_exp(r, a, b, m, bc);
        wolfSSL_BN_free(wolfSSL_BN_mod_inverse(NULL, a, m, bc));
    }
    char *s = wolfSSL_BN_bn2dec(a);
    if (s) wolfSSL_BN_dec2bn(&q, s);
    XFREE(s, NULL, DYNAMIC_TYPE_OPENSSL);
    wolfSSL_BN_free(a);
    wolfSSL_BN_free(b);
    wolfSSL_BN_free(m);
    wolfSSL_BN_free(r);
    wolfSSL_BN_free(q);
    wolfSSL_BN_CTX_free(bc);
    return 0;
}

/* Serialized session, then the base64 and hex decoders. */
static int run_coding(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    WOLFSSL_SESSION *sess = wolfSSL_d2i_SSL_SESSION(NULL, &p, (long)n);
    if (sess) wolfSSL_SESSION_print(g_null, sess);
    wolfSSL_SESSION_free(sess);

    byte *out = malloc(n + 1);
    word32 len = (word32)n;
    if (out) Base64_Decode(d, (word32)n, out, &len);
    len = (word32)n;
    if (out) Base16_Decode(d, (word32)n, out, &len);
    free(out);
    return 0;
}

/* ── Dispatch ────────────────────────────────────────────────────── */
typedef int (*surface_fn)(const uint8_t *, size_t);

/* Append only: an index is part of the corpus format. */
static const surface_fn g_binary[] = {
    run_tls_loop,     /* 0x80 */
    run_tls_records,
    run_dtls_records,
    run_sym,
    run_ecc,          /* 0x84 */
    run_edwards,
    run_pqc,
    run_hpke,
    run_srp,          /* 0x88 */
    run_bn,
    run_coding,
};

static int is_text(uint8_t c) {
    return (c >= 0x20 && c < 0x7f) || c == '\n' || c == '\r' || c == '\t';
}

static int is_record(const uint8_t *d, size_t n, uint8_t major) {
    return n > 2 && d[0] >= 0x14 && d[0] <= 0x17 && d[1] == major;
}

static int fuzz_wolfssl(const unsigned char *buf, size_t size) {
    __afl_map_edge(0x6000);
    if (size == 0 || size > WOLFSSL_FUZZ_MAX_IN) { __afl_map_edge(0x6001); return 0; }
    g_rng = RNG_SEED;
    if (!wolfssl_init()) { __afl_map_edge(0x6002); return 0; }
    g_rng = RNG_SEED;

    if (buf[0] == 0x30 || buf[0] == 0x31) run_der(buf, size);
    else if (is_text(buf[0])) run_text(buf, size);
    else if (is_record(buf, size, 0x03)) run_tls_records(buf, size);
    else if (is_record(buf, size, 0xfe)) run_dtls_records(buf, size);
    else g_binary[(buf[0] & 0x7f) % COUNT(g_binary)](&buf[1], size - 1);

    wolfSSL_ERR_clear_error();
    return 0;
}

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) {
    return fuzz_wolfssl(buf, size);
}
