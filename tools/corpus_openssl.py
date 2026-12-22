#!/usr/bin/env python3
"""Generate the openssl_read seed corpus from the vendored OpenSSL tree.

DER and text seeds come from OpenSSL's own test/ files; binary surfaces
(TLS loopback, ciphers, curves, ...) get one seed per configuration. A
file holding a certificate and its key becomes cert || key, the stream
form that unlocks sign, decrypt and verify in targets/openssl_read.c.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import os
import re
from itertools import product
from pathlib import Path

VENDOR_ROOT = os.environ.get("FUZZ_VENDOR_ROOT", os.path.expanduser("~/fuzzing/vendoring"))
DEFAULT_OUT = os.path.expanduser("~/fuzzing/corpus_openssl")

MAX_IN = 16 * 1024  # OPENSSL_FUZZ_MAX_IN
MAX_PER_KDF = 24
SELECTOR_BASE = 0x80

# g_binary[] of targets/openssl_read.c, same order.
SURFACES = [
    "tls_loop", "sym", "curve", "bn", "hpke", "drbg", "bio", "tls_records", "dtls_records",
    "bignum", "bndiv", "ct", "echconfiglist_parser", "ml_dsa", "ml_kem", "slh_dsa", "pem",
    "provider", "punycode", "quic_client", "quic_server", "quic_lcidm", "quic_rcidm",
    "quic_srtm", "v3name", "x509v3", "quic_loop", "keygen", "http",
]  # fmt: skip

DER_SUFFIXES = {".der", ".p12", ".pfx", ".cms", ".tsq", ".tsr", ".crt", ".crl", ".p7"}
TEXT_SUFFIXES = {".pem", ".cnf", ".eml", ".msg"}
DER_TAGS = (0x30, 0x31)

_PEM = re.compile(rb"-----BEGIN ([A-Z0-9 ]+)-----\s(.*?)-----END \1-----", re.S)
_FILLER = bytes(range(1, 97))

# Issuer chains in test/certs, leaf first.
CHAINS = [
    ["ee-cert", "ca-cert", "root-cert"],
    ["ee-cert-policies", "ca-pol-cert", "root-cert"],
    ["alt1-cert", "ncca1-cert", "root-cert"],
    ["badalt1-cert", "ncca1-cert", "root-cert"],
    ["pc1-cert", "ee-client", "ca-cert", "root-cert"],
    ["ee-pss-sha256-cert", "ca-cert", "root-cert"],
]


def pem_blocks(text: bytes) -> list[tuple[bytes, bytes]]:
    """(label, der) of every unencrypted PEM block."""
    blocks = []
    for label, body in _PEM.findall(text):
        if b"ENCRYPTED\n" in body or b":" in body:
            continue
        try:
            blocks.append((label, base64.b64decode(body)))
        except binascii.Error:
            continue
    return blocks


def pem_seeds(text: bytes) -> list[bytes]:
    blocks = pem_blocks(text)
    seeds = [der for _, der in blocks]

    certs = [der for label, der in blocks if label.endswith(b"CERTIFICATE")]
    keys = [der for label, der in blocks if label.endswith(b"PRIVATE KEY")]
    if certs and keys:
        seeds.append(b"".join(certs) + keys[0])
    return seeds


def chain_seeds(certs: Path) -> list[bytes]:
    out = []
    for names in CHAINS:
        ders = []
        for name in names:
            path = certs / f"{name}.pem"
            ders += [d for _, d in pem_blocks(path.read_bytes())[:1]] if path.is_file() else []
        if len(ders) == len(names):
            out.append(b"".join(ders))
    return out


def kdf_seeds(vectors: Path) -> list[bytes]:
    """sym surface, kind 3: one evpkdf_*.txt stanza each, varied by shape."""
    out, count = [], {}
    for path in sorted(vectors.glob("evpkdf_*.txt")):
        for stanza in path.read_text(errors="replace").split("\n\n"):
            name = re.search(r"^KDF = (\S+)", stanza, re.M)
            ctrls = re.findall(r"^Ctrl\.\S+ = (\S+:.*)$", stanza, re.M)
            output = re.search(r"^Output = ([0-9a-fA-F]+)", stanza, re.M)
            if not name or not ctrls or not output:
                continue
            # Text values pick code; hex ones only size it.
            shape = (name[1], *sorted(c for c in ctrls if not c.startswith("hex")))
            if shape in count or sum(k[0] == name[1] for k in count) >= MAX_PER_KDF:
                continue
            count[shape] = 1
            size = min(len(output[1]) // 2, 0xFF)
            out.append(bytes((3, 0, size)) + "\n".join([name[1], *ctrls]).encode())
    return out


# Axis values worth a seed: stream protocols and datagram ones, flag mixes.
_TLS_MAIN = (0, 1, 4)
_TLS_SRP = 16  # g_ciphers index


def _tls(proto=0, cert=0, cipher=0, group=0, flags=0, ech=0) -> bytes:
    return bytes((proto, cert, cipher, group, flags, ech, 0))


def tls_configs() -> list[bytes]:
    """[proto][cert][cipher][group][flags][ech][reserved]: one axis at a time."""
    configs = [_tls(p, c) for p, c in product(range(8), range(4))]
    configs += [_tls(p, 1, k, 1) for p, k in product((0, 1, 3, 4), range(16))]
    configs += [_tls(p, 1, 0, g) for p, g in product((0, 1), range(12))]
    configs += [_tls(p, flags=1 << f) for p, f in product(_TLS_MAIN, range(8))]
    configs += [_tls(p, 1, _TLS_SRP, 1) for p in range(8)]
    configs += [_tls(flags=f, ech=e) for e, f in product((1, 2, 3), (0, 8, 0x88))]
    configs += [
        _tls(p, 1, 5 * k, 0, f) for p, k, f in product(_TLS_MAIN, (0, 1), (0xFF, 0x18, 0x88))
    ]
    # [flight][off16][xor]: one tampered byte per flight.
    configs += [_tls(p) + bytes((f, 0, 9, 1)) for p, f in product(_TLS_MAIN, range(4))]
    return configs


HTTP = [
    b"\x00HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 4\r\n\r\nbody",
    b"\x01HTTP/1.0 200 OK\r\nContent-Type: application/ocsp-response\r\n\r\n\x30\x03\x0a\x01\x06",
    b"\x02HTTP/1.1 200 OK\r\nConnection: keep-alive\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nbody\r\n0\r\n\r\n",
    b"\x00HTTP/1.1 302 Found\r\nLocation: http://example.com/x\r\n\r\n",
    b"\x00HTTP/1.1 404 Not Found\r\n\r\n",
    b"\x00https://user:pw@[::1]:8443/path?q=1#frag",
]

# One line per X.509v3 extension writer, then ASN1_generate templates.
CONF_ALL = b"""[ext]
basicConstraints = critical,CA:TRUE,pathlen:3
keyUsage = critical,keyCertSign,cRLSign
extendedKeyUsage = serverAuth,1.2.3.4
subjectAltName = DNS:a.example,IP:10.0.0.1,IP:::1,email:a@b.c,URI:http://x/,RID:1.2.3,otherName:1.2.3;UTF8:z,dirName:dn
issuerAltName = issuer:copy
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always,issuer:always
authorityInfoAccess = OCSP;URI:http://o/,caIssuers;URI:http://c/
crlDistributionPoints = dp
issuingDistributionPoint = critical,@idp
certificatePolicies = 1.2.3.4,@pol
policyConstraints = requireExplicitPolicy:3,inhibitPolicyMapping:1
policyMappings = 1.2.3:1.2.4
inhibitAnyPolicy = 2
nameConstraints = permitted;IP:10.0.0.0/255.0.0.0,excluded;email:.b.c,permitted;DNS:x
noCheck = ignored
tlsfeature = status_request
sbgp-ipAddrBlock = critical,IPv4:10.0.0.0/8,IPv4:11.0.0.1-11.0.0.9,IPv6:2001::/16
sbgp-autonomousSysNum = critical,AS:64496-64511,AS:65551,RDI:inherit
proxyCertInfo = critical,language:id-ppl-anyLanguage,pathlen:1,policy:text:p
nsCertType = client
nsComment = x
sxnet = 1:zone
[dp]
fullname = URI:http://crl/
CRLissuer = dirName:dn
reasons = keyCompromise
[idp]
fullname = URI:http://crl/
onlysomereasons = keyCompromise,CACompromise
[pol]
policyIdentifier = 1.3.5.8
CPS.1 = http://cps/
userNotice.1 = @note
[note]
explicitText = UTF8:text
organization = Org
noticeNumbers = 1,2
[dn]
C = UK
CN = name
[asn1]
a = SEQUENCE:dn2
b = EXPLICIT:0,IMPLICIT:1,OCTWRAP,SEQWRAP,INTEGER:0x1234
c = FORMAT:HEX,BITSTRING:0102
d = FORMAT:BITLIST,BITSTRING:1,5
e = UTCTIME:200101000000Z
[dn2]
f = OID:1.2.3
g = SET:dn3
[dn3]
h = BOOLEAN:TRUE
i = NULL
"""


# (type, data) of the extensions both versions need, then TLS 1.3's.
_EXTS_12 = [
    (0, b"\x00\x0c\x00\x00\x09localhost"),
    (10, b"\x00\x04\x00\x1d\x00\x17"),
    (11, b"\x01\x00"),
    (13, b"\x00\x08\x04\x03\x08\x04\x04\x01\x08\x07"),
    (16, b"\x00\x03\x02h2"),
    (22, b""),
    (23, b""),
    (35, b""),
]
_EXTS_13 = [
    (43, b"\x02\x03\x04"),
    (45, b"\x01\x01"),
    (51, b"\x00\x24\x00\x1d\x00\x20" + _FILLER[:32]),
]
_SUITES = bytes.fromhex("130113021303c02bc02fc013009e009c002f00ff")
_CLIENT_HELLO, _SERVER_HELLO = 1, 2


def _vec(data: bytes, width: int) -> bytes:
    return len(data).to_bytes(width, "big") + data


def _hello_record(kind: int, exts: list[tuple[int, bytes]], suite: bytes, dtls: bool) -> bytes:
    """One record with one ClientHello (suite list) or ServerHello (one suite)."""
    msg = (b"\xfe\xfd" if dtls else b"\x03\x03") + _FILLER[:32] + _vec(b"", 1)
    if kind == _CLIENT_HELLO:
        msg += (_vec(b"", 1) if dtls else b"") + _vec(suite, 2) + _vec(b"\x00", 1)
    else:
        msg += suite + b"\x00"
    msg += _vec(b"".join(t.to_bytes(2, "big") + _vec(d, 2) for t, d in exts), 2)

    size = len(msg).to_bytes(3, "big")
    frag = bytes(5) + size if dtls else b""  # message_seq, offset, fragment length
    head = b"\x16\xfe\xfd" + bytes(8) if dtls else b"\x16\x03\x01"
    return head + _vec(bytes((kind,)) + size + frag + msg, 2)


def tls_record_seeds() -> list[bytes]:
    """Hellos for the client and server harnesses; tls_record_mutate needs one."""
    server_13 = [(43, b"\x03\x04"), (51, b"\x00\x1d\x00\x20" + _FILLER[:32])]
    ccs = b"\x14\x03\x03\x00\x01\x01"
    return [
        _hello_record(_CLIENT_HELLO, _EXTS_12, _SUITES, False),
        _hello_record(_CLIENT_HELLO, _EXTS_12 + _EXTS_13, _SUITES, False),
        _hello_record(_CLIENT_HELLO, _EXTS_12, _SUITES, True),
        _hello_record(_SERVER_HELLO, [(23, b""), (0xFF01, b"\x00")], b"\xc0\x2f", False),
        _hello_record(_SERVER_HELLO, server_13, b"\x13\x01", False) + ccs,
        _hello_record(_SERVER_HELLO, [(23, b""), (0xFF01, b"\x00")], b"\xc0\x2f", True),
    ]


def _sym_payloads() -> list[bytes]:
    ciphers = [bytes((0, i, i & 3)) + _FILLER[:64] for i in range(200)]
    return ciphers + [
        bytes((k, i, f)) + _FILLER[:32] for k, i, f in product((1, 2), range(48), (0, 5))
    ]


def _provider_payloads() -> list[bytes]:
    pairs = product(range(10), range(0, 60, 3))
    return [bytes((op,)) + bytes(7) + bytes((i,)) + bytes(7) + _FILLER for op, i in pairs]


def _quic_payloads() -> list[bytes]:
    return [bytes((k, f)) + _FILLER for k, f in product((1, 3, 8), (0, 1, 2, 4, 8, 16))]


def _ech_payloads() -> list[bytes]:
    head, tail = bytes.fromhex("0100200020"), bytes.fromhex("000400010001")
    body = head + _FILLER[:32] + tail + b"\x00\x01a\x00\x00"
    config = b"\xfe\x0d" + len(body).to_bytes(2, "big") + body
    return [len(config).to_bytes(2, "big") + config]


def _op_payloads() -> list[bytes]:
    return [bytes((op,)) + _FILLER for op in range(12)]


def _index_payloads() -> list[bytes]:
    return [bytes((i, i, i)) + _FILLER for i in range(16)]


_PAYLOADS = {
    "tls_loop": tls_configs,
    "sym": _sym_payloads,
    "curve": lambda: [bytes((i,)) + _FILLER[:72] for i in range(90)],
    "provider": _provider_payloads,
    "ml_dsa": _op_payloads,
    "ml_kem": _op_payloads,
    "slh_dsa": _op_payloads,
    "quic_loop": _quic_payloads,
    "keygen": lambda: [bytes((i,)) for i in range(26)],
    "http": lambda: HTTP,
    "hpke": _index_payloads,
    "drbg": _index_payloads,
    "echconfiglist_parser": _ech_payloads,
    "quic_server": lambda: [
        b"\x00\x00\x20\x00" + _FILLER[:32],
        b"\x01\x00\x40\x00\xc0\x00\x00\x00\x01\x08" + _FILLER,
    ],
}


def payloads(surface: str) -> list[bytes]:
    """Payloads that select every configuration of one binary surface."""
    make = _PAYLOADS.get(surface, lambda: [_FILLER, bytes(48), b"\xff" * 48])
    return make()


def file_seeds(path: Path) -> list[bytes]:
    data = path.read_bytes()
    if path.suffix in DER_SUFFIXES and data[:1] and data[0] in DER_TAGS:
        return [data]
    return [data, *pem_seeds(data)]


def build_seeds(openssl: Path) -> dict[str, bytes]:
    """name -> bytes, unique, within the target's input cap."""
    tests = Path(openssl) / "test"
    if not tests.is_dir():
        raise FileNotFoundError(f"{tests}: run tools/vendor_openssl.sh")

    named: list[tuple[str, bytes]] = []
    for path in sorted(tests.rglob("*")):
        if path.suffix in DER_SUFFIXES | TEXT_SUFFIXES and path.is_file():
            named += [(path.stem, seed) for seed in file_seeds(path)]
    named += [("chain", seed) for seed in chain_seeds(tests / "certs")]
    named.append(("conf_all", CONF_ALL))
    sym = bytes((SELECTOR_BASE + SURFACES.index("sym"),))
    named += [("kdf", sym + s) for s in kdf_seeds(tests / "recipes" / "30-test_evp_data")]
    named += [("tls_record", s) for s in tls_record_seeds()]
    for i, surface in enumerate(SURFACES):
        named += [(surface, bytes((SELECTOR_BASE + i,)) + p) for p in payloads(surface)]

    seeds: dict[str, bytes] = {}
    seen: set[bytes] = set()
    for stem, data in named:
        if not data or len(data) > MAX_IN or data in seen:
            continue
        seen.add(data)
        seeds[f"{len(seeds):04d}_{stem}"] = data
    return seeds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--openssl", default=os.path.join(VENDOR_ROOT, "openssl"), help="vendored tree")
    ap.add_argument(
        "--out", default=DEFAULT_OUT, help="seeds go to <out>/seeds/ (default: %(default)s)"
    )
    args = ap.parse_args()

    out = Path(args.out) / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    seeds = build_seeds(Path(args.openssl))
    for name, data in seeds.items():
        (out / name).write_bytes(data)
    print(f"{len(seeds)} seeds -> {out}")


if __name__ == "__main__":
    main()
