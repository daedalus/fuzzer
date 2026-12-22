#!/usr/bin/env python3
"""Generate the libressl_read / wolfssl_read seed corpus from a vendored tree.

DER and text seeds come from the library's own test files; each binary
surface gets one seed per configuration. File handling is shared with
corpus_openssl.py.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus_openssl import (  # noqa: E402
    CONF_ALL,
    DER_SUFFIXES,
    DER_TAGS,
    MAX_IN,
    SELECTOR_BASE,
    TEXT_SUFFIXES,
    VENDOR_ROOT,
    file_seeds,
)

# g_binary[] of targets/<lib>_read.c, same order.
SURFACES = {
    "libressl": [
        "tls_loop", "tls_records", "dtls_records", "sym", "curve", "bn", "mlkem", "ct", "bio",
        "keygen",
    ],
    "wolfssl": [
        "tls_loop", "tls_records", "dtls_records", "sym", "ecc", "edwards", "pqc", "hpke", "srp",
        "bn", "coding",
    ],
}  # fmt: skip

SEED_DIRS = {"libressl": ("tests",), "wolfssl": ("certs", "tests")}
WOLF_ARRAYS = "wolfssl/certs_test.h"

_FILLER = bytes(range(1, 97))
_N_CIPHERS = 160  # LibreSSL lists 132 with aliases
_N_PROTOS = 16  # 0-7 TLS / DTLS versions, +8 QUIC
_MAIN_PROTOS = (0, 1, 4, 5, 8)

# Raw public key and signature sizes, by parameter set.
_MLKEM_PUB = (800, 1184, 1568)
_MLKEM_CT = (768, 1088, 1568)
_MLDSA = ((1312, 2420), (1952, 3309), (2592, 4627))
_SLHDSA_128S = (32, 7856)


def _tls(proto=0, cert=0, cipher=0, group=0, flags=0, flags2=0) -> bytes:
    return bytes((proto, cert, cipher, group, flags, flags2, 0))


def tls_configs() -> list[bytes]:
    """[proto][cert][cipher][group][flags][flags2][reserved]: one axis at a time."""
    configs = [_tls(p, c) for p, c in product(range(_N_PROTOS), range(3))]
    configs += [_tls(p, c, k) for p, c, k in product((0, 1), (0, 1), range(1, 128))]
    configs += [_tls(p, 1, 0, g) for p, g in product(_MAIN_PROTOS, range(1, 12))]
    configs += [_tls(p, flags=1 << f) for p, f in product(_MAIN_PROTOS, range(8))]
    configs += [_tls(p, flags2=1 << f, flags=1) for p, f in product(_MAIN_PROTOS, range(6))]
    configs += [_tls(p, 1, 0, 0, f) for p, f in product(_MAIN_PROTOS, (0x9F, 0x88, 0x18, 0x0C))]
    # [flight][off16][xor]: one tampered byte per flight.
    configs += [_tls(p) + bytes((f, 0, 9, 1)) for p, f in product(_MAIN_PROTOS, range(6))]
    return configs


# ── DER ───────────────────────────────────────────────────────────
def der(tag: int, body: bytes) -> bytes:
    if len(body) < 0x80:
        return bytes((tag, len(body))) + body
    size = (len(body).bit_length() + 7) // 8
    return bytes((tag, 0x80 | size)) + len(body).to_bytes(size, "big") + body


def integer(n: int) -> bytes:
    return der(0x02, n.to_bytes(n.bit_length() // 8 + 1, "big"))


def _oid(hexed: str) -> bytes:
    return der(0x06, bytes.fromhex(hexed))


def tlv(d: bytes) -> tuple[int, int, int] | None:
    """(tag, header length, whole length); None if malformed or indefinite."""
    if len(d) < 2:
        return None
    head, size = 2, d[1]
    if size & 0x80:
        head += size & 0x7F
        if head == 2 or len(d) < head:
            return None
        size = int.from_bytes(d[2:head], "big")
    return (d[0], head, head + size) if head + size <= len(d) else None


def children(d: bytes) -> list[bytes]:
    """The TLVs inside one constructed TLV."""
    outer = tlv(d)
    if not outer:
        return []
    rest, out = d[outer[1] : outer[2]], []
    while inner := tlv(rest):
        out.append(rest[: inner[2]])
        rest = rest[inner[2] :]
    return out


_NAME_ISSUER, _NAME_SUBJECT = 2, 4  # tbsCertificate fields after [0] version


def _names(cert: bytes) -> tuple[bytes, bytes] | None:
    fields = children(next(iter(children(cert)), b""))
    if not fields or fields[0][0] != 0xA0 or len(fields) <= _NAME_SUBJECT + 1:
        return None
    return fields[_NAME_ISSUER + 1], fields[_NAME_SUBJECT + 1]


def chains(certs: list[bytes]) -> list[bytes]:
    """leaf || issuer || ... || root for every cert whose issuer is known."""
    names = {c: n for c in certs if (n := _names(c))}
    by_subject: dict[bytes, bytes] = {}
    for cert, (_, subject) in names.items():
        by_subject.setdefault(subject, cert)

    out = []
    for leaf in names:
        chain = [leaf]
        while (up := by_subject.get(names[chain[-1]][0])) and up not in chain:
            chain.append(up)
        if len(chain) > 1:
            out.append(b"".join(chain))
    return out


_NULL = b"\x05\x00"
_SHA256 = der(0x30, _oid("608648016503040201") + _NULL)
_SHA1 = der(0x30, _oid("2b0e03021a") + _NULL)


def ts_requests() -> list[bytes]:
    """RFC 3161: bare, with every optional field, SHA-1, wrong digest size."""
    sha256 = der(0x30, _SHA256 + der(0x04, _FILLER[:32]))
    extras = _oid("2a0304") + integer(0x1234) + der(0x01, b"\xff")
    imprints = (sha256, sha256 + extras, der(0x30, _SHA1 + der(0x04, _FILLER[:20])))
    short = der(0x30, _SHA256 + der(0x04, _FILLER[:8]))
    return [der(0x30, integer(1) + body) for body in (*imprints, short)]


# Small groups: DSA-512/160 with p = kq + 1; DH over a safe prime.
_DSA_Q = 2**159 + 299
_DSA_P = (2**352 + 452) * _DSA_Q + 1
_DSA_G = pow(2, 2**352 + 452, _DSA_P)
_DH_P = 2**511 + 1299
_KEY_X = 0x123456789ABCDEF


def finite_field_keys() -> list[bytes]:
    """DSA and DH: PKCS#8, SPKI and the bare parameter forms."""
    dsa = der(0x30, integer(_DSA_P) + integer(_DSA_Q) + integer(_DSA_G))
    dh = der(0x30, integer(_DH_P) + integer(2))
    out = [dsa, dh]
    for oid, params, y in (
        ("2a8648ce380401", dsa, pow(_DSA_G, _KEY_X, _DSA_P)),
        ("2a864886f70d010301", dh, pow(2, _KEY_X, _DH_P)),
    ):
        algorithm = der(0x30, _oid(oid) + params)
        out.append(der(0x30, integer(0) + algorithm + der(0x04, integer(_KEY_X))))
        out.append(der(0x30, algorithm + der(0x03, b"\x00" + integer(y))))
    values = (0, _DSA_P, _DSA_Q, _DSA_G, pow(_DSA_G, _KEY_X, _DSA_P), _KEY_X)
    return [*out, der(0x30, b"".join(map(integer, values)))]


# ── Surface payloads ──────────────────────────────────────────────
def _vec(size: int, body: bytes) -> bytes:
    return len(body).to_bytes(size, "big") + body


def client_hello(versions: tuple[int, ...], dtls: bool = False) -> bytes:
    """One record holding a ClientHello with the common extensions."""
    ext = {
        0: _vec(2, b"\x00" + _vec(2, b"localhost")),
        10: _vec(2, bytes.fromhex("001d00170018")),
        13: _vec(2, bytes.fromhex("0403080404010503")),
        43: _vec(1, b"".join(v.to_bytes(2, "big") for v in versions)),
        45: _vec(1, b"\x01"),
        51: _vec(2, b"\x00\x1d" + _vec(2, b"\x09" + bytes(31))),
    }
    exts = b"".join(t.to_bytes(2, "big") + _vec(2, body) for t, body in ext.items())
    legacy = b"\xfe\xfd" if dtls else b"\x03\x03"
    suites = bytes.fromhex("130113021303c02bc02fc030009c002f00ff")
    body = legacy + _FILLER[:32] + _vec(1, b"") + (_vec(1, b"") if dtls else b"")
    body += _vec(2, suites) + b"\x01\x00" + _vec(2, exts)
    if not dtls:
        return b"\x16\x03\x01" + _vec(2, b"\x01" + _vec(3, body))
    # [msg_seq][frag_off][frag_len], then [epoch][seq] in the record header.
    frag = b"\x01" + len(body).to_bytes(3, "big") + bytes(5) + _vec(3, body)
    return b"\x16\xfe\xfd" + bytes(8) + _vec(2, frag)


def server_hello() -> bytes:
    body = b"\x03\x03" + _FILLER[:32] + b"\x00\xc0\x2f\x00" + _vec(2, b"\xff\x01\x00\x01\x00")
    return b"\x16\x03\x03" + _vec(2, b"\x02" + _vec(3, body))


def _tls_records() -> list[bytes]:
    alert = b"\x15\x03\x03\x00\x02\x01\x00"
    hellos = [client_hello((0x0304, 0x0303)), client_hello((0x0303,)), server_hello()]
    return [*hellos, *(h + alert for h in hellos), alert]


def _dtls_records() -> list[bytes]:
    return [client_hello((0xFEFC, 0xFEFD), dtls=True), client_hello((0xFEFD,), dtls=True)]


def _mlkem() -> list[bytes]:
    return [bytes((rank,)) + bytes(n) for rank in (0, 1) for n in _MLKEM_PUB + _MLKEM_CT]


def _pqc() -> list[bytes]:
    out = [bytes((0, i)) + bytes(n) for i in range(3) for n in (_MLKEM_PUB[i], _MLKEM_CT[i])]
    out += [bytes((1, i)) + bytes(pub + sig) for i, (pub, sig) in enumerate(_MLDSA)]
    return [*out, bytes((2, 0)) + bytes(sum(_SLHDSA_128S))]


def _indexed(first: int, second: int, fill: bytes = _FILLER) -> list[bytes]:
    return [bytes(p) + fill for p in product(range(first), range(second))]


def _sym() -> list[bytes]:
    """[direction * 3 + kind][index]; kind 0 has the longest list."""
    ciphers = [bytes((k, i)) + _FILLER for i in range(_N_CIPHERS) for k in (0, 3)]
    return ciphers + _indexed(12, 48)


def _curve() -> list[bytes]:
    """Random scalars, then compressed points: x = 5 at each field size."""
    points = product(range(64), (20, 28, 32, 48, 66))
    out = [bytes((i,)) + _FILLER[:72] for i in range(64)]
    return out + [bytes((i, 2)) + bytes(size - 1) + b"\x05" for i, size in points]


_PAYLOADS: dict[str, Callable[[], list[bytes]]] = {
    "tls_loop": tls_configs,
    "tls_records": _tls_records,
    "dtls_records": _dtls_records,
    "sym": _sym,
    "curve": _curve,
    "ecc": lambda: [bytes((i,)) + b"\x04" + _FILLER for i in range(32)],
    "edwards": lambda: [_FILLER * 2, bytes(192)],
    "mlkem": _mlkem,
    "pqc": _pqc,
    "hpke": lambda: _indexed(3, 2),
    "keygen": lambda: [bytes((i,)) for i in range(7)],
    "bio": lambda: [bytes((i,)) + b"Zm9vYmFyZm9vYmFy\n" * 4 for i in range(8)],
    "srp": lambda: [bytes((i,)) + _FILLER for i in range(2)],
    "coding": lambda: [b"Zm9vYmFy\n" * 8, b"0123456789abcdef" * 4],
}


def payloads(surface: str) -> list[bytes]:
    """Payloads that select every configuration of one binary surface."""
    make = _PAYLOADS.get(surface, lambda: [_FILLER, bytes(48), b"\xff" * 48])
    return make()


def wolf_vectors(tree: Path) -> list[bytes]:
    """LMS, XMSS and SLH-DSA public key || signature arrays of certs_test.h."""
    path = tree / WOLF_ARRAYS
    if not path.is_file():
        return []
    found = re.findall(
        r"bench_(\w+)_(pub|sig)\[\]\s*=\s*\{(.*?)\}", path.read_text(errors="replace"), re.S
    )
    arrays = {(n, k): bytes(int(x, 16) for x in re.findall(r"0x(\w+)", b)) for n, k, b in found}
    out = []
    for (name, kind), pub in arrays.items():
        if kind != "pub" or (name, "sig") not in arrays:
            continue
        algorithm = 2 if name.startswith("slhdsa") else 3
        out.append(bytes((algorithm, 0)) + pub + arrays[name, "sig"])
    return out


def _tree_seeds(lib: str, tree: Path) -> Iterator[tuple[str, bytes]]:
    roots = [tree / d for d in SEED_DIRS[lib] if (tree / d).is_dir()]
    if not roots:
        raise FileNotFoundError(f"{tree}: run tools/vendor_{lib}.sh")
    for path in sorted(p for root in roots for p in root.rglob("*")):
        if path.suffix not in DER_SUFFIXES | TEXT_SUFFIXES | {".p7b", ".p7s"} or not path.is_file():
            continue
        for seed in file_seeds(path):
            if path.suffix in TEXT_SUFFIXES or seed[:1] and seed[0] in DER_TAGS:
                yield path.stem, seed


def build_seeds(lib: str, tree: Path) -> dict[str, bytes]:
    """name -> bytes, unique, within the target's input cap."""
    named = [*_tree_seeds(lib, tree), ("conf_all", CONF_ALL)]
    named += [("chain", c) for c in chains([d for _, d in named])]
    named += [("ts_req", d) for d in ts_requests()] + [("ff_key", d) for d in finite_field_keys()]
    for i, surface in enumerate(SURFACES[lib]):
        extra = wolf_vectors(tree) if surface == "pqc" else []
        named += [(surface, bytes((SELECTOR_BASE + i,)) + p) for p in payloads(surface) + extra]

    unique: dict[bytes, str] = {}
    for stem, data in named:
        if data and len(data) <= MAX_IN:
            unique.setdefault(data, stem)
    return {f"{i:04d}_{stem}": data for i, (data, stem) in enumerate(unique.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("lib", choices=sorted(SURFACES))
    ap.add_argument("--tree", help="vendored tree (default: $FUZZ_VENDOR_ROOT/<lib>)")
    ap.add_argument("--out", help="seeds go to <out>/seeds/ (default: ~/fuzzing/corpus_<lib>)")
    args = ap.parse_args()

    tree = Path(args.tree or os.path.join(VENDOR_ROOT, args.lib))
    out = Path(args.out or os.path.expanduser(f"~/fuzzing/corpus_{args.lib}")) / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    seeds = build_seeds(args.lib, tree)
    for name, data in seeds.items():
        (out / name).write_bytes(data)
    print(f"{len(seeds)} seeds -> {out}")


if __name__ == "__main__":
    main()
