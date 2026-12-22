/* Fuzz target for LibreSSL libcrypto + libssl (vendored, 4.4.x). Same
 * scheme as openssl_read.c, one file, public API only.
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
 *   - input capped at LIBRESSL_FUZZ_MAX_IN
 *   - digest finals per exec capped: one cap on every KDF's rounds
 *   - private-key operations only up to MAX_PRIV_BITS
 *   - fixed clock and RNG: an input replays identically
 *
 * Link with -Wl,--wrap for each __wrap_* below (tools/build_targets.sh).
 * Vendor first: tools/vendor_libressl.sh
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include <openssl/asn1.h>
#include <openssl/bio.h>
#include <openssl/bn.h>
#include <openssl/cmac.h>
#include <openssl/cms.h>
#include <openssl/conf.h>
#include <openssl/crypto.h>
#include <openssl/ct.h>
#include <openssl/curve25519.h>
#include <openssl/ec.h>
#include <openssl/ecdsa.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/hkdf.h>
#include <openssl/hmac.h>
#include <openssl/kdf.h>
#include <openssl/mlkem.h>
#include <openssl/ocsp.h>
#include <openssl/pem.h>
#include <openssl/pkcs12.h>
#include <openssl/pkcs7.h>
#include <openssl/rsa.h>
#include <openssl/ssl.h>
#include <openssl/ts.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

/* AFL edge coverage — provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

#define LIBRESSL_FUZZ_MAX_IN (16u * 1024u)

/* Work bounds: in-process, a slow input stalls the campaign. */
#define KEY_BITS_UNIT 64
#define MAX_CHECK_BITS 512   /* RSA_check_key: primality tests */
#define MAX_PRIV_BITS 2048   /* key operations */
#define MAX_FINALS 40000     /* digest finals per exec, all KDFs */
#define MAX_STREAM 8         /* trailing DER objects */
#define MAX_ASN1_DEPTH 64
#define MAX_PEM_BLOCKS 8
#define MAX_CONF_EXTS 64
#define MAX_BN_BYTES 128
#define MAX_FLIGHTS 64
#define DTLS_MTU 1400

#define FIXED_TIME 1485898104 /* 2017-01-31, as in openssl_read.c */
#define RNG_SEED 0x9e3779b97f4a7c15ull
#define PASS "password"

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

/* IJON (--ijon): element counts are not coverage. One max slot per count,
 * value min(n, CAP) + 1, so n = 0 registers; n < 0 is not a count. */
enum lssl_ijon_slot {
    LSSL_IJON_CERT_EXT = 0,
    LSSL_IJON_CERT_SUBJ,
    LSSL_IJON_CRL_REV,
    LSSL_IJON_REQ_ATTR,
    LSSL_IJON_P7_SIGNERS,
    LSSL_IJON_CMS_RECIPS,
    LSSL_IJON_P12_BAGS,
    LSSL_IJON_OCSP_RESP,
    LSSL_IJON_CHAIN,
    LSSL_IJON_KEY_BITS, /* bits / 64 */
    LSSL_IJON_ASN1_DEPTH,
    LSSL_IJON_TLS_MSGS,
    LSSL_IJON_CONF_VALUES,
};
#define LSSL_IJON_CAP 256
#if defined(__AFL_EDGE) && __AFL_EDGE
__AFL_NO_COV static void lssl_ijon(enum lssl_ijon_slot slot, int n) {
    if (n < 0) return;
    ijon_max((uint32_t)slot, (uint64_t)(n < LSSL_IJON_CAP ? n : LSSL_IJON_CAP) + 1u);
}
#else
#define lssl_ijon(slot, n) ((void)(n))
#define __AFL_NO_COV
#endif

/* ── Link-time guards ────────────────────────────────────────────── */
static uint64_t g_rng = RNG_SEED;
static unsigned g_finals;

/* No input may open a file (.include /dev/zero). */
BIO *__wrap_BIO_new_file(const char *name, const char *mode) {
    (void)name;
    (void)mode;
    return NULL;
}

time_t __wrap_time(time_t *t) {
    if (t) *t = FIXED_TIME;
    return FIXED_TIME;
}

/* splitmix64, reseeded per exec. */
__AFL_NO_COV static uint64_t rng_next(void) {
    uint64_t z = (g_rng += RNG_SEED);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

__AFL_NO_COV void __wrap_arc4random_buf(void *buf, size_t n) {
    unsigned char *p = buf;
    while (n) {
        uint64_t v = rng_next();
        size_t k = n < sizeof v ? n : sizeof v;
        memcpy(p, &v, k);
        p += k;
        n -= k;
    }
}

uint32_t __wrap_arc4random(void) {
    return (uint32_t)rng_next();
}

uint32_t __wrap_arc4random_uniform(uint32_t bound) {
    return bound ? (uint32_t)(rng_next() % bound) : 0;
}

/* PBKDF1, PBKDF2 (through HMAC) and the PKCS#12 KDF all finish one digest
 * per round, so 2^31 rounds stop here with an ordinary error. */
int __real_EVP_DigestFinal_ex(EVP_MD_CTX *, unsigned char *, unsigned int *);
int __wrap_EVP_DigestFinal_ex(EVP_MD_CTX *c, unsigned char *md, unsigned int *n) {
    return ++g_finals <= MAX_FINALS ? __real_EVP_DigestFinal_ex(c, md, n) : 0;
}

/* ── Fixed keys, certificates, contexts ──────────────────────────── */
enum cert_kind { CERT_EC, CERT_RSA, CERT_P384, CERT_KINDS };

static BIO *g_null; /* sink for all printers */
static EVP_PKEY *g_key[CERT_KINDS];
static X509 *g_cert[CERT_KINDS];
static X509 *g_tsa; /* EC key, timeStamping only */
static SSL_CTX *g_tls, *g_dtls;

static EVP_PKEY *gen_ec(int nid) {
    EC_KEY *ec = EC_KEY_new_by_curve_name(nid);
    EVP_PKEY *pk = EVP_PKEY_new();
    EC_KEY_set_asn1_flag(ec, OPENSSL_EC_NAMED_CURVE);
    EC_KEY_generate_key(ec);
    EVP_PKEY_assign_EC_KEY(pk, ec);
    return pk;
}

static EVP_PKEY *gen_rsa(int bits) {
    RSA *rsa = RSA_new();
    BIGNUM *e = BN_new();
    EVP_PKEY *pk = EVP_PKEY_new();
    BN_set_word(e, RSA_F4);
    RSA_generate_key_ex(rsa, bits, e, NULL);
    EVP_PKEY_assign_RSA(pk, rsa);
    BN_free(e);
    return pk;
}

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

/* Ed25519 signs messages, not digests. */
static const EVP_MD *sign_md(EVP_PKEY *pk) {
    return EVP_PKEY_id(pk) == EVP_PKEY_ED25519 ? NULL : EVP_sha256();
}

static void add_ext(X509 *x, int nid, const char *value) {
    X509V3_CTX ctx;
    X509V3_set_ctx(&ctx, x, x, NULL, NULL, 0);
    X509_EXTENSION *ext = X509V3_EXT_conf_nid(NULL, &ctx, nid, value);
    if (ext) X509_add_ext(x, ext, -1);
    X509_EXTENSION_free(ext);
}

static X509 *self_signed(EVP_PKEY *pk, const char *eku) {
    X509 *x = X509_new();
    X509_set_version(x, 2);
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
    if (eku) add_ext(x, NID_ext_key_usage, eku);
    X509_sign(x, pk, sign_md(pk));
    return x;
}

static SSL_CTX *make_ctx(const SSL_METHOD *method);

static int libressl_init(void) {
    if (g_null) return 1;

    /* No config file: the environment must not steer the target. */
    OPENSSL_init_crypto(OPENSSL_INIT_NO_LOAD_CONFIG, NULL);
    OPENSSL_init_ssl(OPENSSL_INIT_NO_LOAD_CONFIG, NULL);
    g_key[CERT_EC] = gen_ec(NID_X9_62_prime256v1);
    g_key[CERT_RSA] = fixed_rsa();
    g_key[CERT_P384] = gen_ec(NID_secp384r1);
    for (int i = 0; i < CERT_KINDS; i++) g_cert[i] = self_signed(g_key[i], NULL);
    g_tsa = self_signed(g_key[CERT_EC], "critical,timeStamping");

    g_tls = make_ctx(TLS_method());
    g_dtls = make_ctx(DTLS_method());
    g_null = BIO_new(BIO_s_null());
    ERR_clear_error();
    return g_null != NULL;
}

/* Re-encode a decoded object; i2d must accept anything d2i accepted. */
#define ROUND_TRIP(i2d_fn, obj, edge)                 \
    do {                                              \
        unsigned char *der_out = NULL;                \
        int der_n = i2d_fn((obj), &der_out);          \
        __afl_map_edge((edge) + (der_n > 0 ? 1u : 0u)); \
        OPENSSL_free(der_out);                        \
    } while (0)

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
        && (sig = calloc(1, len ? len : 1)) != NULL
        && EVP_DigestSign(mc, sig, &len, msg, sizeof msg) > 0) {
        EVP_MD_CTX_reset(mc);
        if (EVP_DigestVerifyInit(mc, &pc, sign_md(pk), NULL, pk) > 0
            && (!rsa_pad || EVP_PKEY_CTX_set_rsa_padding(pc, rsa_pad) > 0))
            EVP_DigestVerify(mc, sig, len, msg, sizeof msg);
    }
    free(sig);
    EVP_MD_CTX_free(mc);
}

/* RSA padding modes; other types reject the padding control. RSA private
 * operations assume d is set (rsa_eay.c), so is_private gates them. */
static void key_crypt(EVP_PKEY *pk, int is_private) {
    static const int pads[] = { RSA_PKCS1_PADDING, RSA_PKCS1_OAEP_PADDING };
    static const unsigned char msg[] = "fuzz";
    for (size_t i = 0; i < COUNT(pads); i++) {
        EVP_PKEY_CTX *c = EVP_PKEY_CTX_new(pk, NULL);
        unsigned char ct[MAX_PRIV_BITS / 8 + 64], pt[sizeof ct];
        size_t ctl = sizeof ct, ptl = sizeof pt;
        if (c && EVP_PKEY_encrypt_init(c) > 0
            && EVP_PKEY_CTX_set_rsa_padding(c, pads[i]) > 0
            && EVP_PKEY_encrypt(c, ct, &ctl, msg, sizeof msg) > 0
            && is_private && EVP_PKEY_decrypt_init(c) > 0
            && EVP_PKEY_CTX_set_rsa_padding(c, pads[i]) > 0)
            EVP_PKEY_decrypt(c, pt, &ptl, ct, ctl);
        EVP_PKEY_CTX_free(c);
    }
}

static void key_exchange(EVP_PKEY *pk) {
    size_t len = 0;
    unsigned char *out = NULL;
    EVP_PKEY_CTX *c = EVP_PKEY_CTX_new(pk, NULL);
    if (c && EVP_PKEY_derive_init(c) > 0 && EVP_PKEY_derive_set_peer(c, pk) > 0
        && EVP_PKEY_derive(c, NULL, &len) > 0 && (out = malloc(len ? len : 1)))
        EVP_PKEY_derive(c, out, &len);
    free(out);
    EVP_PKEY_CTX_free(c);
}

static void key_check(EVP_PKEY *pk) {
    const RSA *rsa = EVP_PKEY_get0_RSA(pk);
    if (rsa && EVP_PKEY_bits(pk) <= MAX_CHECK_BITS) RSA_check_key(rsa);
    const EC_KEY *ec = EVP_PKEY_get0_EC_KEY(pk);
    if (ec) EC_KEY_check_key(ec);
}

static void key_ops(EVP_PKEY *pk, int is_private) {
    int bits = EVP_PKEY_bits(pk);
    lssl_ijon(LSSL_IJON_KEY_BITS, bits / KEY_BITS_UNIT);
    if (bits > MAX_PRIV_BITS) return;

    EVP_PKEY_print_public(g_null, pk, 0, NULL);
    EVP_PKEY_print_params(g_null, pk, 0, NULL);
    PEM_write_bio_PUBKEY(g_null, pk);
    key_check(pk);
    key_crypt(pk, is_private);
    if (!is_private) return;

    EVP_PKEY_print_private(g_null, pk, 0, NULL);
    PEM_write_bio_PrivateKey(g_null, pk, EVP_aes_128_cbc(), NULL, 0, NULL, PASS);
    PEM_write_bio_PKCS8PrivateKey(g_null, pk, EVP_aes_128_cbc(), NULL, 0, NULL, PASS);
    key_exchange(pk);
    key_sign(pk, 0);
    if (EVP_PKEY_id(pk) == EVP_PKEY_RSA) key_sign(pk, RSA_PKCS1_PSS_PADDING);
}

/* ── DER stream ──────────────────────────────────────────────────── */
struct stream {
    X509 *leaf; /* first cert, borrowed from certs */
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
    sk_X509_pop_free(s->certs, X509_free);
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

/* LEGACY_VERIFY selects the pre-3.x verifier; both ship. */
static void chain_verify(struct stream *s) {
    static const unsigned long flags[] = {
        X509_V_FLAG_PARTIAL_CHAIN,
        X509_V_FLAG_LEGACY_VERIFY | X509_V_FLAG_PARTIAL_CHAIN,
        X509_V_FLAG_LEGACY_VERIFY | X509_V_FLAG_X509_STRICT | X509_V_FLAG_CHECK_SS_SIGNATURE
            | X509_V_FLAG_POLICY_CHECK | X509_V_FLAG_EXPLICIT_POLICY | X509_V_FLAG_CRL_CHECK
            | X509_V_FLAG_CRL_CHECK_ALL | X509_V_FLAG_EXTENDED_CRL_SUPPORT | X509_V_FLAG_USE_DELTAS,
        X509_V_FLAG_CRL_CHECK | X509_V_FLAG_CRL_CHECK_ALL,
    };
    for (size_t i = 0; i < COUNT(flags); i++) {
        X509_STORE *st = store_of(s, flags[i]);
        X509_STORE_CTX *ctx = X509_STORE_CTX_new();
        if (X509_STORE_CTX_init(ctx, st, s->leaf, s->certs)) {
            X509_STORE_CTX_set_purpose(ctx, X509_PURPOSE_SSL_SERVER);
            X509_VERIFY_PARAM_set1_host(X509_STORE_CTX_get0_param(ctx), "localhost", 0);
            X509_verify_cert(ctx);
            lssl_ijon(LSSL_IJON_CHAIN, sk_X509_num(X509_STORE_CTX_get0_chain(ctx)));
        }
        X509_STORE_CTX_free(ctx);
        X509_STORE_free(st);
    }
}

/* Every extension with a decoder, by NID: names, policies, RFC 3779, SCTs. */
static void cert_exts(X509 *x) {
    for (int i = 0; i < X509_get_ext_count(x) && i < MAX_CONF_EXTS; i++) {
        X509_EXTENSION *ext = X509_get_ext(x, i);
        X509V3_EXT_print(g_null, ext, X509V3_EXT_PARSE_UNKNOWN, 0);
        const X509V3_EXT_METHOD *m = X509V3_EXT_get(ext);
        void *obj = X509V3_EXT_d2i(ext);
        if (obj && m && m->it) ASN1_item_free(obj, ASN1_ITEM_ptr(m->it));
        else if (obj && m && m->ext_free) m->ext_free(obj);
    }
#ifndef OPENSSL_NO_RFC3779
    IPAddrBlocks *addr = X509_get_ext_d2i(x, NID_sbgp_ipAddrBlock, NULL, NULL);
    ASIdentifiers *asid = X509_get_ext_d2i(x, NID_sbgp_autonomousSysNum, NULL, NULL);
    if (addr && X509v3_addr_canonize(addr)) X509v3_addr_subset(addr, addr);
    if (asid && X509v3_asid_canonize(asid)) X509v3_asid_subset(asid, asid);
    sk_IPAddressFamily_pop_free(addr, IPAddressFamily_free);
    ASIdentifiers_free(asid);
#endif
}

static void cert_queries(X509 *x) {
    lssl_ijon(LSSL_IJON_CERT_EXT, X509_get_ext_count(x));
    lssl_ijon(LSSL_IJON_CERT_SUBJ, X509_NAME_entry_count(X509_get_subject_name(x)));

    X509_print_ex(g_null, x, XN_FLAG_MULTILINE | ASN1_STRFLGS_ESC_MSB, 0);
    X509_print(g_null, x);
    PEM_write_bio_X509(g_null, x);
    ROUND_TRIP(i2d_X509, x, 0x6102);

    for (int i = 0; i < X509_PURPOSE_get_count(); i++)
        X509_check_purpose(x, X509_PURPOSE_get_id(X509_PURPOSE_get0(i)), i & 1);
    X509_check_host(x, "www.example.com", 0, X509_CHECK_FLAG_MULTI_LABEL_WILDCARDS, NULL);
    X509_check_email(x, "a@example.com", 0, 0);
    X509_check_ip_asc(x, "127.0.0.1", 0);
    X509_check_ip_asc(x, "::1", 0);
    X509_email_free(X509_get1_email(x));
    X509_email_free(X509_get1_ocsp(x));
    cert_exts(x);

    EVP_PKEY *pk = X509_get0_pubkey(x);
    __afl_map_edge(0x6104 + (pk ? 1u : 0u));
    if (!pk) return;
    if (EVP_PKEY_bits(pk) <= MAX_PRIV_BITS) X509_verify(x, pk);
    key_ops(pk, 0);
}

/* Password recipient, then a signed receipt request (RFC 2634). */
static void produce_cms_rest(struct stream *s, BIO *in) {
    (void)BIO_reset(in);
    CMS_ContentInfo *cms = CMS_encrypt(NULL, in, EVP_aes_128_cbc(), CMS_BINARY | CMS_PARTIAL);
    unsigned char *pass = (unsigned char *)strdup(PASS); /* the message owns it */
    int ok = cms && CMS_add0_recipient_password(cms, -1, NID_undef, NID_undef, pass, -1, NULL);
    if (!ok) free(pass);

    unsigned char *out = NULL;
    int len = ok && CMS_final(cms, in, NULL, CMS_BINARY) ? i2d_CMS_ContentInfo(cms, &out) : 0;
    const unsigned char *p = out;
    CMS_ContentInfo_free(cms);
    cms = len > 0 ? d2i_CMS_ContentInfo(NULL, &p, len) : NULL;
    if (cms && CMS_decrypt_set1_password(cms, (unsigned char *)PASS, -1))
        CMS_decrypt(cms, NULL, NULL, NULL, g_null, CMS_BINARY);
    CMS_ContentInfo_free(cms);
    free(out);

    (void)BIO_reset(in);
    cms = CMS_sign(NULL, NULL, NULL, in, CMS_BINARY | CMS_PARTIAL);
    CMS_SignerInfo *si = cms ? CMS_add1_signer(cms, s->leaf, s->key, sign_md(s->key), CMS_PARTIAL) : NULL;
    CMS_ReceiptRequest *rr = CMS_ReceiptRequest_create0(NULL, -1, 0, NULL, sk_GENERAL_NAMES_new_null());
    if (si && rr) CMS_add1_ReceiptRequest(si, rr);
    if (si && CMS_final(cms, in, NULL, CMS_BINARY)) CMS_ContentInfo_print_ctx(g_null, cms, 0, NULL);
    CMS_ReceiptRequest_free(rr);
    CMS_ContentInfo_free(cms);
}

/* Produce with the stream's key, consume the result: both directions. */
static void produce_cms(struct stream *s, X509_STORE *st) {
    static const char msg[] = "fuzz";
    BIO *in = BIO_new_mem_buf(msg, sizeof msg);
    STACK_OF(X509) *to = sk_X509_new_null();
    sk_X509_push(to, s->leaf);

    CMS_ContentInfo *cms = CMS_sign(s->leaf, s->key, s->certs, in, CMS_BINARY);
    if (cms) CMS_verify(cms, s->certs, st, NULL, g_null, CMS_BINARY);
    CMS_ContentInfo_free(cms);

    (void)BIO_reset(in);
    cms = CMS_encrypt(to, in, EVP_aes_128_cbc(), CMS_BINARY);
    if (cms) CMS_decrypt(cms, s->key, s->leaf, NULL, g_null, CMS_BINARY);
    CMS_ContentInfo_free(cms);

    (void)BIO_reset(in);
    PKCS7 *p7 = PKCS7_encrypt(to, in, EVP_aes_128_cbc(), PKCS7_BINARY);
    if (p7) PKCS7_decrypt(p7, s->key, s->leaf, g_null, PKCS7_BINARY);
    PKCS7_free(p7);

    (void)BIO_reset(in);
    p7 = PKCS7_sign(s->leaf, s->key, s->certs, in, PKCS7_BINARY);
    if (p7) PKCS7_verify(p7, s->certs, st, NULL, g_null, PKCS7_BINARY);
    if (p7) SMIME_write_PKCS7(g_null, p7, NULL, 0);
    PKCS7_free(p7);
    sk_X509_free(to);
    produce_cms_rest(s, in);
    BIO_free(in);
}

static void produce_ocsp(struct stream *s, X509_STORE *st) {
    X509 *issuer = sk_X509_value(s->certs, sk_X509_num(s->certs) - 1);
    OCSP_CERTID *id = OCSP_cert_to_id(NULL, s->leaf, issuer);
    OCSP_BASICRESP *bs = OCSP_BASICRESP_new();
    ASN1_TIME *now = X509_gmtime_adj(NULL, 0);
    if (id && OCSP_basic_add1_status(bs, id, V_OCSP_CERTSTATUS_REVOKED,
                                     OCSP_REVOKED_STATUS_KEYCOMPROMISE, now, now, now)
        && OCSP_basic_sign(bs, s->leaf, s->key, sign_md(s->key), NULL, 0)) {
        OCSP_basic_verify(bs, s->certs, st, 0);
        OCSP_RESPONSE *r = OCSP_response_create(OCSP_RESPONSE_STATUS_SUCCESSFUL, bs);
        OCSP_RESPONSE_print(g_null, r, 0);
        OCSP_RESPONSE_free(r);
    }
    ASN1_TIME_free(now);
    OCSP_BASICRESP_free(bs);
    OCSP_CERTID_free(id);
}

static void produce_rest(struct stream *s) {
    X509_REQ *req = X509_to_X509_REQ(s->leaf, s->key, sign_md(s->key));
    if (req) X509_REQ_verify(req, s->key);
    X509_REQ_free(req);

    X509_CRL *crl = X509_CRL_new();
    ASN1_TIME *now = X509_gmtime_adj(NULL, 0);
    X509_CRL_set_issuer_name(crl, X509_get_subject_name(s->leaf));
    X509_CRL_set_lastUpdate(crl, now);
    if (X509_CRL_sign(crl, s->key, sign_md(s->key))) X509_CRL_verify(crl, s->key);
    ASN1_TIME_free(now);
    X509_CRL_free(crl);

    PKCS12 *p12 = PKCS12_create(PASS, "fuzz", s->key, s->leaf, s->certs, 0, 0, 1, 1, 0);
    EVP_PKEY *k = NULL;
    X509 *x = NULL;
    if (p12) PKCS12_parse(p12, PASS, &k, &x, NULL);
    EVP_PKEY_free(k);
    X509_free(x);
    PKCS12_free(p12);
}

static void der_certs(struct stream *s) {
    __afl_map_edge(0x6100 + (s->leaf ? 1u : 0u));
    if (!s->leaf) return;
    cert_queries(s->leaf);
    chain_verify(s);

    if (!s->key || EVP_PKEY_bits(s->key) > MAX_PRIV_BITS) return;
    if (!X509_check_private_key(s->leaf, s->key)) return;
    X509_STORE *st = store_of(s, X509_V_FLAG_PARTIAL_CHAIN);
    produce_cms(s, st);
    produce_ocsp(s, st);
    produce_rest(s);
    X509_STORE_free(st);
}

static void der_crl(struct stream *s) {
    X509_CRL *crl = sk_X509_CRL_value(s->crls, 0);
    __afl_map_edge(0x6200 + (crl ? 1u : 0u));
    if (!crl) return;
    lssl_ijon(LSSL_IJON_CRL_REV, sk_X509_REVOKED_num(X509_CRL_get_REVOKED(crl)));

    X509_CRL_print(g_null, crl);
    ROUND_TRIP(i2d_X509_CRL, crl, 0x6202);
    X509_REVOKED *rev = NULL;
    if (s->leaf) X509_CRL_get0_by_cert(crl, &rev, s->leaf);
    EVP_PKEY *pk = s->leaf ? X509_get0_pubkey(s->leaf) : NULL;
    if (pk && EVP_PKEY_bits(pk) <= MAX_PRIV_BITS) X509_CRL_verify(crl, pk);
}

static void der_req(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    X509_REQ *req = d2i_X509_REQ(NULL, &p, (long)n);
    __afl_map_edge(0x6300 + (req ? 1u : 0u));
    if (!req) return;
    lssl_ijon(LSSL_IJON_REQ_ATTR, X509_REQ_get_attr_count(req));

    X509_REQ_print(g_null, req);
    ROUND_TRIP(i2d_X509_REQ, req, 0x6302);
    X509_email_free(X509_REQ_get1_email(req));
    sk_X509_EXTENSION_pop_free(X509_REQ_get_extensions(req), X509_EXTENSION_free);
    EVP_PKEY *pk = X509_REQ_get0_pubkey(req);
    if (pk && EVP_PKEY_bits(pk) <= MAX_PRIV_BITS) X509_REQ_verify(req, pk);
    X509_REQ_free(req);
}

static void der_pkcs7(struct stream *s, X509_STORE *st, const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    PKCS7 *p7 = d2i_PKCS7(NULL, &p, (long)n);
    __afl_map_edge(0x6400 + (p7 ? 1u : 0u));
    if (!p7) return;
    STACK_OF(PKCS7_SIGNER_INFO) *si = PKCS7_get_signer_info(p7);
    lssl_ijon(LSSL_IJON_P7_SIGNERS, si ? sk_PKCS7_SIGNER_INFO_num(si) : -1);

    PKCS7_print_ctx(g_null, p7, 0, NULL);
    ROUND_TRIP(i2d_PKCS7, p7, 0x6402);
    if (PKCS7_type_is_signed(p7)) {
        PKCS7_verify(p7, s->certs, st, NULL, g_null, 0);
        PKCS7_verify(p7, s->certs, st, NULL, g_null, PKCS7_NOVERIFY);
        sk_X509_free(PKCS7_get0_signers(p7, s->certs, 0));
    }
    if (s->key && PKCS7_type_is_enveloped(p7)) PKCS7_decrypt(p7, s->key, s->leaf, g_null, 0);
    PKCS7_free(p7);
}

static void der_cms(struct stream *s, X509_STORE *st, const uint8_t *d, size_t n) {
    static unsigned char secret[16];
    const unsigned char *p = d;
    CMS_ContentInfo *cms = d2i_CMS_ContentInfo(NULL, &p, (long)n);
    if (!cms) return;
    STACK_OF(CMS_RecipientInfo) *ri = CMS_get0_RecipientInfos(cms);
    lssl_ijon(LSSL_IJON_CMS_RECIPS, ri ? sk_CMS_RecipientInfo_num(ri) : -1);

    CMS_ContentInfo_print_ctx(g_null, cms, 0, NULL);
    CMS_verify(cms, s->certs, st, NULL, g_null, CMS_BINARY);
    CMS_verify(cms, s->certs, st, NULL, g_null, CMS_NO_SIGNER_CERT_VERIFY);
    if (s->key) CMS_decrypt(cms, s->key, s->leaf, NULL, g_null, 0);
    CMS_decrypt_set1_password(cms, (unsigned char *)PASS, -1);
    CMS_decrypt_set1_key(cms, secret, sizeof secret, NULL, 0);
    CMS_decrypt(cms, NULL, NULL, NULL, g_null, 0);
    CMS_digest_verify(cms, NULL, g_null, 0);
    CMS_uncompress(cms, NULL, g_null, 0);
    CMS_data(cms, g_null, 0);

    STACK_OF(CMS_SignerInfo) *si = CMS_get0_SignerInfos(cms);
    for (int i = 0; i < sk_CMS_SignerInfo_num(si); i++) {
        CMS_ReceiptRequest *rr = NULL;
        CMS_get1_ReceiptRequest(sk_CMS_SignerInfo_value(si, i), &rr);
        CMS_ReceiptRequest_free(rr);
    }
    CMS_ContentInfo_free(cms);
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
    __afl_map_edge(0x6600 + (p12 ? 1u : 0u));
    if (!p12) return;
    lssl_ijon(LSSL_IJON_P12_BAGS, p12_bags(p12));

    for (size_t i = 0; i < COUNT(passes); i++) {
        EVP_PKEY *k = NULL;
        X509 *x = NULL;
        STACK_OF(X509) *ca = NULL;
        g_finals = 0;
        if (PKCS12_parse(p12, passes[i], &k, &x, &ca) && k) key_ops(k, 1);
        EVP_PKEY_free(k);
        X509_free(x);
        sk_X509_pop_free(ca, X509_free);
    }
    PKCS12_free(p12);
}

static void der_keys(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    EVP_PKEY *k = d2i_AutoPrivateKey(NULL, &p, (long)n);
    __afl_map_edge(0x6500 + (k ? 1u : 0u));
    if (k) key_ops(k, 1);
    EVP_PKEY_free(k);

    p = d;
    k = d2i_PUBKEY(NULL, &p, (long)n);
    __afl_map_edge(0x6502 + (k ? 1u : 0u));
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

    p = d;
    EC_GROUP *g = d2i_ECPKParameters(NULL, &p, (long)n);
    if (g) ECPKParameters_print(g_null, g, 0);
    EC_GROUP_free(g);
    p = d;
    DH *dh = d2i_DHparams(NULL, &p, (long)n);
    int codes;
    if (dh && DH_bits(dh) <= MAX_CHECK_BITS) DH_check(dh, &codes);
    DH_free(dh);
}

static void der_ocsp(struct stream *s, X509_STORE *st, const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    OCSP_RESPONSE *r = d2i_OCSP_RESPONSE(NULL, &p, (long)n);
    if (r) OCSP_RESPONSE_print(g_null, r, 0);
    OCSP_BASICRESP *bs = r ? OCSP_response_get1_basic(r) : NULL;
    if (bs) {
        lssl_ijon(LSSL_IJON_OCSP_RESP, OCSP_resp_count(bs));
        OCSP_basic_verify(bs, s->certs, st, 0);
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
}

static ASN1_INTEGER *ts_serial(TS_RESP_CTX *ctx, void *arg) {
    (void)ctx;
    (void)arg;
    ASN1_INTEGER *n = ASN1_INTEGER_new();
    ASN1_INTEGER_set(n, 1);
    return n;
}

/* Our own answer must verify against the request; frees r. */
static void ts_check(TS_REQ *q, TS_RESP *r) {
    TS_VERIFY_CTX *v = r ? TS_REQ_to_TS_VERIFY_CTX(q, NULL) : NULL;
    if (r) TS_RESP_print_bio(g_null, r);
    if (v) {
        X509_STORE *st = X509_STORE_new();
        X509_STORE_add_cert(st, g_tsa);
        TS_VERIFY_CTX_set_store(v, st);
        __afl_map_edge(0x6a10 + (TS_RESP_verify_response(v, r) > 0 ? 1u : 0u));
    }
    TS_VERIFY_CTX_free(v);
    TS_RESP_free(r);
}

/* TS response, checked against itself; TS request, answered. */
static void der_ts(struct stream *s, const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    TS_RESP *r = d2i_TS_RESP(NULL, &p, (long)n);
    if (r) TS_RESP_print_bio(g_null, r);
    if (r && TS_RESP_get_token(r)) {
        TS_VERIFY_CTX *v = TS_VERIFY_CTX_new();
        TS_VERIFY_CTX_set_flags(v, TS_VFY_VERSION | TS_VFY_SIGNATURE | TS_VFY_SIGNER);
        TS_VERIFY_CTX_set_store(v, store_of(s, X509_V_FLAG_PARTIAL_CHAIN));
        TS_RESP_verify_response(v, r);
        TS_VERIFY_CTX_free(v);
    }
    TS_RESP_free(r);

    p = d;
    TS_REQ *q = d2i_TS_REQ(NULL, &p, (long)n);
    if (q) {
        TS_REQ_print_bio(g_null, q);
        BIO *in = BIO_new_mem_buf(d, (int)n);
        TS_RESP_CTX *c = TS_RESP_CTX_new();
        ASN1_OBJECT *policy = OBJ_txt2obj("1.2.3.4", 1);
        TS_RESP_CTX_set_signer_cert(c, g_tsa);
        TS_RESP_CTX_set_signer_key(c, g_key[CERT_EC]);
        TS_RESP_CTX_set_def_policy(c, policy);
        TS_RESP_CTX_add_md(c, EVP_sha256());
        TS_RESP_CTX_add_md(c, EVP_sha1());
        TS_RESP_CTX_set_serial_cb(c, ts_serial, NULL);
        ts_check(q, TS_RESP_create_response(c, in));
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

static void run_der(const uint8_t *d, size_t n) {
    lssl_ijon(LSSL_IJON_ASN1_DEPTH, asn1_depth(d, n));

    struct stream s;
    stream_parse(&s, d, n);
    X509_STORE *st = store_of(&s, X509_V_FLAG_PARTIAL_CHAIN);
    der_certs(&s);
    der_crl(&s);
    der_req(d, n);
    der_pkcs7(&s, st, d, n);
    der_cms(&s, st, d, n);
    der_pkcs12(d, n);
    der_ocsp(&s, st, d, n);
    der_ts(&s, d, n);
    if (!s.leaf && !sk_X509_CRL_num(s.crls)) der_keys(d, n);

    ASN1_parse_dump(g_null, d, (long)n, 0, 0);
    X509_STORE_free(st);
    stream_free(&s);
    ERR_clear_error();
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
}

/* name = value: an extension, an ASN.1 template, an OID and a number. */
static void conf_value(CONF *conf, const CONF_VALUE *cv) {
    X509V3_CTX ctx;
    if (!cv->name || !cv->value) return;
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
    ASN1_TIME *t = ASN1_TIME_new();
    if (ASN1_TIME_set_string_X509(t, cv->value)) ASN1_TIME_print(g_null, t);
    ASN1_TIME_free(t);
}

/* The section list is private; "default" and the first [name] are not. */
static void text_conf(const uint8_t *d, size_t n) {
    CONF *conf = NCONF_new(NULL);
    BIO *in = BIO_new_mem_buf(d, (int)n);
    long line;
    int total = 0, ok = NCONF_load_bio(conf, in, &line) > 0;
    const char *p = (const char *)d, *end = p + n;
    char sec[64] = "default";

    for (int i = 0; ok && i < MAX_STREAM; i++) {
        STACK_OF(CONF_VALUE) *vals = NCONF_get_section(conf, sec);
        for (int j = 0; j < sk_CONF_VALUE_num(vals); j++)
            if (total++ < MAX_CONF_EXTS) conf_value(conf, sk_CONF_VALUE_value(vals, j));

        size_t len = 0;
        p = memchr(p, '[', (size_t)(end - p));
        if (!p) break;
        for (p++; p < end && *p == ' '; p++) {}
        for (; p < end && *p != ' ' && *p != ']' && len + 1 < sizeof sec; p++) sec[len++] = *p;
        sec[len] = 0;
    }
    if (total) lssl_ijon(LSSL_IJON_CONF_VALUES, total);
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
    NETSCAPE_SPKI *spki = NETSCAPE_SPKI_b64_decode((const char *)d, (int)n);
    if (spki) NETSCAPE_SPKI_print(g_null, spki);
    NETSCAPE_SPKI_free(spki);
}

/* ── TLS loopback ────────────────────────────────────────────────── */
/* Client and server in one process, joined by memory BIOs. Payload:
 *   [proto][cert][ciphers][group][flags][reserved x2] ([flight][off16][xor])*
 * The tuples corrupt chosen bytes in flight; none = clean handshake.
 * proto: 0 TLS 1.3, 1 TLS 1.2, 2 3 the same with the server on the other
 * version, 4-7 DTLS 1.2, +8 QUIC: the same messages without records.
 * LibreSSL 4 refuses TLS 1.0 / 1.1 and DTLS 1.0. */
#define TLS_HDR 7
#define TLS_MUT 4
#define PROTO_DTLS 4
#define PROTO_QUIC 8

enum tls_flag {
    TLS_F_CLIENT_AUTH = 1,
    TLS_F_ALPN = 2,
    TLS_F_RESUME = 4,
    TLS_F_REKEY = 8,
    TLS_F_OCSP = 16,
    TLS_F_COOKIE = 32,
    TLS_F_SRTP = 64,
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

static int alpn_pick(SSL *s, const unsigned char **out, unsigned char *outn,
                     const unsigned char *in, unsigned int n, void *arg) {
    static const unsigned char protos[] = "\x02h2\x08http/1.1";
    (void)s;
    (void)arg;
    int rc = SSL_select_next_proto((unsigned char **)out, outn, protos, sizeof protos - 1, in, n);
    return rc == OPENSSL_NPN_NEGOTIATED ? SSL_TLSEXT_ERR_OK : SSL_TLSEXT_ERR_NOACK;
}

static int ocsp_staple(SSL *s, void *arg) {
    static const unsigned char try_later[] = { 0x30, 0x03, 0x0a, 0x01, 0x03 };
    (void)arg;
    unsigned char *r = malloc(sizeof try_later);
    if (!r) return SSL_TLSEXT_ERR_NOACK;
    memcpy(r, try_later, sizeof try_later);
    SSL_set_tlsext_status_ocsp_resp(s, r, sizeof try_later);
    return SSL_TLSEXT_ERR_OK;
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
    return c;
}

static void corrupt(struct tls_run *run, unsigned char *buf, size_t n) {
    for (size_t i = 0; n && i < run->n_mut; i++) {
        const uint8_t *m = run->mut + i * TLS_MUT;
        if (m[0] == run->flights) buf[((size_t)m[1] << 8 | m[2]) % n] ^= m[3];
    }
    run->flights++;
}

static int tls_flight(struct tls_run *run, SSL *from, SSL *to) {
    unsigned char buf[4096];
    int n, moved = 0;
    while ((n = BIO_read(SSL_get_wbio(from), buf, sizeof buf)) > 0) {
        corrupt(run, buf, (size_t)n);
        BIO_write(SSL_get_rbio(to), buf, n);
        moved = 1;
    }
    return moved;
}

static void tls_step(SSL *s) {
    unsigned char buf[2048];
    if (!SSL_is_init_finished(s)) SSL_do_handshake(s);
    else for (int i = 0; i < MAX_STREAM && SSL_read(s, buf, sizeof buf) > 0; i++) {}
}

static void tls_pump(struct tls_run *run, SSL *c, SSL *s) {
    while (run->flights < MAX_FLIGHTS) {
        tls_step(c);
        int moved = tls_flight(run, c, s);
        tls_step(s);
        if (!(moved | tls_flight(run, s, c))) return;
    }
}

static SSL *tls_end(SSL_CTX *ctx, const uint8_t *h, int server, struct tls_run *run) {
    static const uint16_t vers[] = { TLS1_3_VERSION, TLS1_2_VERSION };
    static const char *const ciphers[] = {
        "ALL:eNULL", "ECDHE+AESGCM", "ECDHE+CHACHA20", "DHE", "kRSA", "aNULL", "eNULL",
        "CAMELLIA", "ECDHE+SHA1", "SHA384", "RC4:3DES", "AES256-SHA256",
    };
    static const char *const groups[] = {
        "X25519", "P-256", "P-384", "P-521", "X25519MLKEM768", "X25519:P-256",
    };
    static const char *const suites[] = {
        "TLS_AES_128_GCM_SHA256", "TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256",
    };
    int dtls = h[0] & PROTO_DTLS;
    SSL *s = SSL_new(ctx);
    if (!s) return NULL;

    if (!dtls) SSL_set_max_proto_version(s, vers[(h[0] ^ (h[0] >> 1 & server)) & 1]);
    SSL_set_cipher_list(s, ciphers[h[2] % COUNT(ciphers)]);
    SSL_set_ciphersuites(s, suites[h[2] % COUNT(suites)]);
    SSL_set1_groups_list(s, groups[h[3] % COUNT(groups)]);
    SSL_set_options(s, SSL_OP_ALLOW_CLIENT_RENEGOTIATION | SSL_OP_LEGACY_SERVER_CONNECT);
    SSL_set_msg_callback(s, tls_count);
    SSL_set_msg_callback_arg(s, run);

    /* A memory BIO knows no MTU and joins datagrams; records self-delimit. */
    if (dtls) {
        SSL_set_options(s, SSL_OP_NO_QUERY_MTU);
        SSL_set_mtu(s, DTLS_MTU);
    }
    SSL_set_bio(s, BIO_new(BIO_s_mem()), BIO_new(BIO_s_mem()));
    BIO_set_mem_eof_return(SSL_get_rbio(s), -1);
    return s;
}

static void tls_use_cert(SSL *s, int kind) {
    SSL_use_certificate(s, g_cert[kind % CERT_KINDS]);
    SSL_use_PrivateKey(s, g_key[kind % CERT_KINDS]);
}

static void tls_config(SSL *c, SSL *s, const uint8_t *h) {
    SSL_set_connect_state(c);
    SSL_set_accept_state(s);
    SSL_set_tlsext_host_name(c, "localhost");
    tls_use_cert(s, h[1]);
    if (h[4] & TLS_F_CLIENT_AUTH) {
        tls_use_cert(c, h[1]);
        SSL_set_verify(s, SSL_VERIFY_PEER, verify_continue);
    }
    if (h[4] & TLS_F_ALPN) SSL_set_alpn_protos(c, (const unsigned char *)"\x02h2", 3);
    if (h[4] & TLS_F_OCSP) SSL_set_tlsext_status_type(c, TLSEXT_STATUSTYPE_ocsp);
    if (!(h[0] & PROTO_DTLS)) return;

    if (h[4] & TLS_F_COOKIE) SSL_set_options(s, SSL_OP_COOKIE_EXCHANGE);
    if (h[4] & TLS_F_SRTP) {
        SSL_set_tlsext_use_srtp(c, "SRTP_AEAD_AES_128_GCM:SRTP_AES128_CM_SHA1_80");
        SSL_set_tlsext_use_srtp(s, "SRTP_AES128_CM_SHA1_80");
    }
}

/* One connection; returns a resumable session if the peer issued one. */
static SSL_SESSION *tls_once(const uint8_t *h, struct tls_run *run, SSL_SESSION *resume) {
    SSL_CTX *ctx = h[0] & PROTO_DTLS ? g_dtls : g_tls;
    SSL *c = tls_end(ctx, h, 0, run), *s = tls_end(ctx, h, 1, run);
    SSL_SESSION *sess = NULL;
    if (!c || !s) goto done;

    tls_config(c, s, h);
    if (resume) SSL_set_session(c, resume);
    tls_pump(run, c, s);

    if (SSL_is_init_finished(c) && SSL_is_init_finished(s)) {
        SSL_write(c, "ping", 4);
        SSL_write(s, "pong", 4);
        tls_pump(run, c, s);
        if (h[4] & TLS_F_REKEY) {
            SSL_renegotiate(c); /* TLS 1.3: error path */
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

/* QUIC: handshake bytes go straight from one side to the other. */
struct quic_out {
    size_t n;
    struct tls_run *run;
    struct { enum ssl_encryption_level_t level; size_t len; } seg[MAX_FLIGHTS];
    size_t segs;
    unsigned char buf[2 * LIBRESSL_FUZZ_MAX_IN];
};

static int quic_secret(SSL *s, enum ssl_encryption_level_t level, const SSL_CIPHER *c,
                       const uint8_t *secret, size_t n) {
    (void)s;
    (void)level;
    (void)c;
    (void)secret;
    (void)n;
    return 1;
}

static int quic_add(SSL *s, enum ssl_encryption_level_t level, const uint8_t *d, size_t n) {
    struct quic_out *o = SSL_get_app_data(s);
    if (o->segs == COUNT(o->seg) || n > sizeof o->buf - o->n) return 0;
    memcpy(o->buf + o->n, d, n);
    o->n += n;
    o->seg[o->segs].level = level;
    o->seg[o->segs++].len = n;
    o->run->msgs++;
    return 1;
}

static int quic_flush(SSL *s) {
    (void)s;
    return 1;
}

static int quic_alert(SSL *s, enum ssl_encryption_level_t level, uint8_t alert) {
    (void)s;
    (void)level;
    (void)alert;
    return 1;
}

static int quic_flight(SSL *from, SSL *to) {
    struct quic_out *o = SSL_get_app_data(from);
    unsigned char *p = o->buf;
    int moved = o->segs > 0;
    for (size_t i = 0; i < o->segs; p += o->seg[i++].len) {
        corrupt(o->run, p, o->seg[i].len);
        SSL_provide_quic_data(to, o->seg[i].level, p, o->seg[i].len);
    }
    o->n = o->segs = 0;
    return moved;
}

static void quic_once(const uint8_t *h, struct tls_run *run) {
    static const SSL_QUIC_METHOD method = {
        .add_handshake_data = quic_add,
        .flush_flight = quic_flush,
        .send_alert = quic_alert,
        .set_read_secret = quic_secret,
        .set_write_secret = quic_secret,
    };
    static const uint8_t params[] = { 0x01, 0x02, 0x40, 0x64 }; /* max_idle_timeout */
    static struct quic_out out[2];
    const uint8_t hdr[TLS_HDR] = { 0, h[1], h[2], h[3], h[4], 0, 0 };
    SSL *end[2] = { tls_end(g_tls, hdr, 0, run), tls_end(g_tls, hdr, 1, run) };
    if (!end[0] || !end[1]) goto done;

    tls_config(end[0], end[1], hdr);
    SSL_set_alpn_protos(end[0], (const unsigned char *)"\x02h2", 3);
    for (int i = 0; i < 2; i++) {
        out[i].n = out[i].segs = 0;
        out[i].run = run;
        SSL_set_app_data(end[i], &out[i]);
        SSL_set_quic_method(end[i], &method);
        SSL_set_quic_transport_params(end[i], params, sizeof params);
    }
    while (run->flights < MAX_FLIGHTS) {
        for (int i = 0; i < 2; i++) {
            if (!SSL_is_init_finished(end[i])) SSL_do_handshake(end[i]);
            else SSL_process_quic_post_handshake(end[i]);
        }
        if (!(quic_flight(end[0], end[1]) | quic_flight(end[1], end[0]))) break;
    }
done:
    SSL_free(end[0]);
    SSL_free(end[1]);
}

static int run_tls_loop(const uint8_t *d, size_t n) {
    if (n < TLS_HDR || !g_tls || !g_dtls) return 0;
    struct tls_run run = { d + TLS_HDR, (n - TLS_HDR) / TLS_MUT, 0, 0 };

    if (d[0] & PROTO_QUIC) {
        quic_once(d, &run);
        lssl_ijon(LSSL_IJON_TLS_MSGS, run.msgs);
        return 0;
    }
    SSL_SESSION *sess = tls_once(d, &run, NULL);
    if (sess && d[4] & TLS_F_RESUME) {
        run.flights = 0;
        SSL_SESSION_print(g_null, sess);
        ROUND_TRIP(i2d_SSL_SESSION, sess, 0x6700);
        SSL_SESSION_free(tls_once(d, &run, sess));
    }
    SSL_SESSION_free(sess);
    lssl_ijon(LSSL_IJON_TLS_MSGS, run.msgs);
    return 0;
}

/* Raw records: the peer is the input, once per role. */
static void records(SSL_CTX *ctx, uint8_t proto, const uint8_t *d, size_t n) {
    for (int client = 0; client < 2; client++) {
        const uint8_t h[TLS_HDR] = { proto, 0, 0, 0, TLS_F_CLIENT_AUTH, 0, 0 };
        struct tls_run run = { 0 };
        SSL *s = tls_end(ctx, h, !client, &run);
        if (!s) return;
        tls_use_cert(s, CERT_RSA);
        SSL_set_verify(s, SSL_VERIFY_PEER, verify_continue);
        if (client) SSL_set_connect_state(s);
        else SSL_set_accept_state(s);
        if (client) SSL_do_handshake(s);
        BIO_write(SSL_get_rbio(s), d, (int)n);
        for (int i = 0; i < MAX_STREAM; i++) tls_step(s);
        SSL_free(s);
    }
}

static int run_tls_records(const uint8_t *d, size_t n) {
    records(g_tls, 0, d, n);
    return 0;
}

static int run_dtls_records(const uint8_t *d, size_t n) {
    records(g_dtls, PROTO_DTLS, d, n);
    return 0;
}

/* ── Symmetric primitives ────────────────────────────────────────── */
static const EVP_CIPHER *g_ciphers[256];
static const EVP_MD *g_mds[64];
static size_t g_nciphers, g_nmds;

static void take_cipher(const EVP_CIPHER *c, const char *from, const char *to, void *arg) {
    (void)from;
    (void)to;
    (void)arg;
    if (c && g_nciphers < COUNT(g_ciphers)) g_ciphers[g_nciphers++] = c;
}

static void take_md(const EVP_MD *m, const char *from, const char *to, void *arg) {
    (void)from;
    (void)to;
    (void)arg;
    if (m && g_nmds < COUNT(g_mds)) g_mds[g_nmds++] = m;
}

/* Fixed bytes stand in for keys and IVs the input is too short to give. */
static const uint8_t g_fixed[64] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+";

static void sym_cipher(const EVP_CIPHER *alg, int enc, const uint8_t *d, size_t n) {
    EVP_CIPHER_CTX *c = EVP_CIPHER_CTX_new();
    uint8_t *out = malloc(n + EVP_MAX_BLOCK_LENGTH * 2);
    int len = 0;
    if (c && out && EVP_CipherInit_ex(c, alg, NULL, g_fixed, g_fixed + 32, enc & 1) > 0) {
        EVP_CIPHER_CTX_set_padding(c, enc >> 1 & 1);
        if (EVP_CIPHER_mode(alg) == EVP_CIPH_CCM_MODE) EVP_CipherUpdate(c, NULL, &len, NULL, (int)n);
        else if (EVP_CIPHER_flags(alg) & EVP_CIPH_FLAG_AEAD_CIPHER)
            EVP_CipherUpdate(c, NULL, &len, g_fixed, 13);
        size_t head = n / 3; /* two updates: partial-block buffering */
        if (EVP_CipherUpdate(c, out, &len, d, (int)head) > 0) {
            int more = 0;
            if (EVP_CipherUpdate(c, out + len, &more, d + head, (int)(n - head)) > 0)
                EVP_CipherFinal_ex(c, out + len + more, &more);
        }
    }
    free(out);
    EVP_CIPHER_CTX_free(c);
}

/* [taglen] [ad 8] ciphertext: open, then seal and open again. */
static void sym_aead(int which, const uint8_t *d, size_t n) {
    const EVP_AEAD *all[] = {
        EVP_aead_aes_128_gcm(), EVP_aead_aes_256_gcm(), EVP_aead_chacha20_poly1305(),
        EVP_aead_xchacha20_poly1305(),
    };
    const EVP_AEAD *a = all[(size_t)which % COUNT(all)];
    if (n < 9) return;
    size_t cap = n + EVP_AEAD_max_overhead(a), len;
    uint8_t *ct = malloc(cap), *pt = malloc(cap);
    EVP_AEAD_CTX *c = EVP_AEAD_CTX_new();
    if (ct && pt && c && EVP_AEAD_CTX_init(c, a, g_fixed, EVP_AEAD_key_length(a), d[0] % 17, NULL)) {
        size_t nonce = EVP_AEAD_nonce_length(a);
        EVP_AEAD_CTX_open(c, pt, &len, cap, g_fixed, nonce, d + 9, n - 9, d + 1, 8);
        if (EVP_AEAD_CTX_seal(c, ct, &len, cap, g_fixed, nonce, d + 9, n - 9, d + 1, 8))
            EVP_AEAD_CTX_open(c, pt, &len, cap, g_fixed, nonce, ct, len, d + 1, 8);
        EVP_AEAD_CTX_cleanup(c);
    }
    EVP_AEAD_CTX_free(c);
    free(ct);
    free(pt);
}

/* HKDF and the TLS 1 PRF as EVP_PKEY methods: input is key, salt, info. */
static void sym_pkey_kdf(int id, const EVP_MD *md, const uint8_t *d, size_t n) {
    unsigned char out[EVP_MAX_MD_SIZE];
    size_t len = sizeof out;
    int half = (int)(n / 2);
    EVP_PKEY_CTX *c = EVP_PKEY_CTX_new_id(id, NULL);
    if (!c || EVP_PKEY_derive_init(c) <= 0) goto done;

    int ok = id == EVP_PKEY_HKDF
        ? EVP_PKEY_CTX_set_hkdf_md(c, md) > 0 && EVP_PKEY_CTX_set1_hkdf_salt(c, g_fixed, 8) > 0
            && EVP_PKEY_CTX_set1_hkdf_key(c, d, half) > 0
            && EVP_PKEY_CTX_add1_hkdf_info(c, d + half, (int)n - half) > 0
        : EVP_PKEY_CTX_set_tls1_prf_md(c, md) > 0
            && EVP_PKEY_CTX_set1_tls1_prf_secret(c, d, half) > 0
            && EVP_PKEY_CTX_add1_tls1_prf_seed(c, d + half, (int)n - half) > 0;
    if (ok) EVP_PKEY_derive(c, out, &len);
done:
    EVP_PKEY_CTX_free(c);
}

static void sym_cmac(const uint8_t *d, size_t n) {
    unsigned char out[EVP_MAX_BLOCK_LENGTH];
    size_t len = sizeof out;
    CMAC_CTX *c = CMAC_CTX_new();
    if (c && CMAC_Init(c, g_fixed, 16, EVP_aes_128_cbc(), NULL) && CMAC_Update(c, d, n))
        CMAC_Final(c, out, &len);
    CMAC_CTX_free(c);
}

static void sym_mac(const EVP_MD *md, const uint8_t *d, size_t n) {
    unsigned char out[EVP_MAX_MD_SIZE];
    unsigned int len;
    EVP_Digest(d, n, out, &len, md, NULL);
    HMAC(md, g_fixed, 32, d, n, out, &len);

    size_t half = n / 2;
    HKDF(out, 32, md, d, half, g_fixed, 8, d + half, n - half);
    PKCS5_PBKDF2_HMAC((const char *)d, (int)n, g_fixed, 8, 8, md, sizeof out, out);
    sym_pkey_kdf(EVP_PKEY_HKDF, md, d, n);
    sym_pkey_kdf(EVP_PKEY_TLS1_PRF, md, d, n);
    sym_cmac(d, n);
}

/* [kind][index] data */
static int run_sym(const uint8_t *d, size_t n) {
    if (n < 3) return 0;
    if (!g_nciphers) {
        EVP_CIPHER_do_all(take_cipher, NULL);
        EVP_MD_do_all(take_md, NULL);
    }
    if (d[0] % 3 == 0 && g_nciphers) sym_cipher(g_ciphers[d[1] % g_nciphers], d[0] / 3, d + 2, n - 2);
    if (d[0] % 3 == 1) sym_aead(d[1], d + 2, n - 2);
    if (d[0] % 3 == 2 && g_nmds) sym_mac(g_mds[d[1] % g_nmds], d + 2, n - 2);
    return 0;
}

/* ── Curves, bignums, ML-KEM, SCTs, BIO filters ──────────────────── */
/* [curve] scalar || point: decode, multiply, ECDSA verify, ECDH. */
static int run_curve(const uint8_t *d, size_t n) {
    static EC_builtin_curve curves[64];
    static size_t count;
    if (!count) count = EC_get_builtin_curves(curves, COUNT(curves));
    if (n < 2 || !count) return 0;

    size_t half = n / 2;
    ECDSA_SIG *sig = NULL;
    BN_CTX *bc = BN_CTX_new();
    BIGNUM *k = BN_bin2bn(d + 1, (int)(half > MAX_BN_BYTES ? MAX_BN_BYTES : half), NULL);
    EC_KEY *key = EC_KEY_new_by_curve_name(curves[d[0] % count].nid);
    const EC_GROUP *g = key ? EC_KEY_get0_group(key) : NULL;
    EC_POINT *p = g ? EC_POINT_new(g) : NULL, *r = g ? EC_POINT_new(g) : NULL;
    if (r && EC_POINT_mul(g, r, k, NULL, NULL, bc)) EC_KEY_set_public_key(key, r);
    if (r && EC_POINT_oct2point(g, p, d + 1 + half, n - 1 - half, bc)) {
        unsigned char out[EVP_MAX_MD_SIZE * 2];
        EC_POINT_mul(g, r, k, p, k, bc);
        EC_POINT_is_on_curve(g, r, bc);
        if (EC_KEY_set_private_key(key, k)) ECDH_compute_key(out, sizeof out, p, key, NULL);
    }
    if (key) {
        const unsigned char *q = d + 1;
        sig = d2i_ECDSA_SIG(NULL, &q, (long)(n - 1));
        if (sig && EC_KEY_get0_public_key(key)) ECDSA_do_verify(g_fixed, 32, sig, key);
    }
    ECDSA_SIG_free(sig);
    EC_POINT_free(p);
    EC_POINT_free(r);
    EC_KEY_free(key);
    BN_free(k);
    BN_CTX_free(bc);

    if (n < 1 + 96) return 0;
    uint8_t shared[32];
    X25519(shared, d + 1, d + 33);
    ED25519_verify(g_fixed, sizeof g_fixed, d + 1, d + 33);
    return 0;
}

/* a || b || m, equal thirds. */
static int run_bn(const uint8_t *d, size_t n) {
    size_t len = n / 3 > MAX_BN_BYTES ? MAX_BN_BYTES : n / 3;
    if (!len) return 0;
    BN_CTX *bc = BN_CTX_new();
    BIGNUM *a = BN_bin2bn(d, (int)len, NULL), *b = BN_bin2bn(d + len, (int)len, NULL);
    BIGNUM *m = BN_bin2bn(d + 2 * len, (int)len, NULL), *r = BN_new(), *q = BN_new();
    BN_mul(r, a, b, bc);
    BN_sqr(r, a, bc);
    BN_gcd(r, a, b, bc);
    if (!BN_is_zero(m)) {
        BN_div(q, r, a, m, bc);
        BN_mod_mul(r, a, b, m, bc);
        BN_mod_exp(r, a, b, m, bc);
        BIGNUM *inv = BN_mod_inverse(NULL, a, m, bc);
        BN_free(inv);
        if (BN_num_bits(m) <= MAX_CHECK_BITS / 2 && BN_is_prime_ex(m, 2, bc, NULL) > 0)
            BN_mod_sqrt(r, a, m, bc);
    }
    char *s = BN_bn2dec(a);
    if (s) BN_dec2bn(&q, s);
    OPENSSL_free(s);
    BN_free(a);
    BN_free(b);
    BN_free(m);
    BN_free(r);
    BN_free(q);
    BN_CTX_free(bc);
    return 0;
}

/* [rank] bytes: as a public key, and as a ciphertext to a fixed key. */
static int run_mlkem(const uint8_t *d, size_t n) {
    if (n < 2) return 0;
    int rank = d[0] & 1 ? MLKEM1024_RANK : MLKEM768_RANK;
    MLKEM_public_key *pub = MLKEM_public_key_new(rank);
    MLKEM_private_key *priv = MLKEM_private_key_new(rank);
    uint8_t *ct = NULL, *ss = NULL, *ss2 = NULL;
    size_t ctl, sl;
    if (pub && MLKEM_parse_public_key(pub, d + 1, n - 1)) MLKEM_encap(pub, &ct, &ctl, &ss, &sl);
    if (priv && MLKEM_private_key_from_seed(priv, g_fixed, sizeof g_fixed))
        MLKEM_decap(priv, d + 1, n - 1, &ss2, &sl);
    free(ct);
    free(ss);
    free(ss2);
    MLKEM_public_key_free(pub);
    MLKEM_private_key_free(priv);
    return 0;
}

static int run_ct(const uint8_t *d, size_t n) {
    const unsigned char *p = d;
    STACK_OF(SCT) *list = d2i_SCT_LIST(NULL, &p, (long)n);
    if (list) SCT_LIST_print(list, g_null, 0, "\n", NULL);
    SCT_LIST_free(list);

    p = d;
    SCT *sct = o2i_SCT(NULL, &p, n);
    if (sct) SCT_print(sct, g_null, 0, NULL);
    SCT_free(sct);
    return 0;
}

/* [filter] bytes through base64, cipher and digest BIOs. */
static int run_bio(const uint8_t *d, size_t n) {
    unsigned char buf[256];
    if (n < 2) return 0;
    BIO *f = BIO_new(d[0] & 1 ? BIO_f_base64() : BIO_f_buffer());
    BIO *enc = BIO_new(BIO_f_cipher()), *md = BIO_new(BIO_f_md());
    BIO *in = BIO_new_mem_buf(d + 1, (int)(n - 1));
    if (d[0] & 2) BIO_set_flags(f, BIO_FLAGS_BASE64_NO_NL);
    BIO_set_cipher(enc, EVP_aes_128_cbc(), g_fixed, g_fixed, d[0] >> 2 & 1);
    BIO_set_md(md, EVP_sha256());
    BIO_push(md, BIO_push(enc, BIO_push(f, in)));
    while (BIO_read(md, buf, sizeof buf) > 0) {}
    BIO_free_all(md);
    return 0;
}

/* [type] one fresh key of each kind through every key operation. */
static int run_keygen(const uint8_t *d, size_t n) {
    static const int curves[] = { NID_X9_62_prime256v1, NID_secp384r1, NID_secp521r1, NID_secp256k1 };
    static const int raw[] = { EVP_PKEY_ED25519, EVP_PKEY_X25519 };
    if (!n) return 0;
    size_t kind = d[0] % (COUNT(curves) + COUNT(raw) + 1);
    EVP_PKEY *pk;
    if (kind < COUNT(curves)) pk = gen_ec(curves[kind]);
    else if (kind < COUNT(curves) + COUNT(raw))
        pk = EVP_PKEY_new_raw_private_key(raw[kind - COUNT(curves)], NULL, g_fixed, 32);
    else pk = gen_rsa(MAX_CHECK_BITS);
    if (pk) key_ops(pk, 1);
    EVP_PKEY_free(pk);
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
    run_curve,        /* 0x84 */
    run_bn,
    run_mlkem,
    run_ct,
    run_bio,          /* 0x88 */
    run_keygen,
};

static int is_text(uint8_t c) {
    return (c >= 0x20 && c < 0x7f) || c == '\n' || c == '\r' || c == '\t';
}

static int is_record(const uint8_t *d, size_t n, uint8_t major) {
    return n > 2 && d[0] >= 0x14 && d[0] <= 0x17 && d[1] == major;
}

static int fuzz_libressl(const unsigned char *buf, size_t size) {
    __afl_map_edge(0x6000);
    if (size == 0 || size > LIBRESSL_FUZZ_MAX_IN) { __afl_map_edge(0x6001); return 0; }
    g_rng = RNG_SEED;
    g_finals = 0;
    if (!libressl_init()) { __afl_map_edge(0x6002); return 0; }
    g_rng = RNG_SEED;
    g_finals = 0;

    if (buf[0] == 0x30 || buf[0] == 0x31) run_der(buf, size);
    else if (is_text(buf[0])) run_text(buf, size);
    else if (is_record(buf, size, 0x03)) run_tls_records(buf, size);
    else if (is_record(buf, size, 0xfe)) run_dtls_records(buf, size);
    else g_binary[(buf[0] & 0x7f) % COUNT(g_binary)](&buf[1], size - 1);

    ERR_clear_error();
    return 0;
}

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) {
    return fuzz_libressl(buf, size);
}
