"""Swap an OID for another of the same family (``openssl_read.c``).

``x509_field_mutate`` draws any OID, so most swaps die in the first type
check. Here a digest becomes another digest, a cipher another cipher: the
lookup succeeds and the consumer runs with an algorithm the object was not
built for (CMS, PKCS#7, PKCS#12, OCSP, TS, keys).

Families share a prefix and differ in the last arc, so the edit is one byte:

    06 09 | 60 86 48 01 65 03 04 02 | 01    sha256
                                      03    sha512

No length changes and no tree: OIDs inside OCTET STRINGs (PKCS#12 bags,
extension values) are reached too.
"""

from __future__ import annotations

import re
from typing import Any

_TAG_OID = 0x06

# Family prefix (hex) -> known last arcs.
_FAMILIES_HEX: dict[str, tuple[int, ...]] = {
    "2a864886f70d0101": tuple(range(1, 17)),  # PKCS#1: rsaEncryption, *WithRSA, OAEP, PSS
    "2a864886f70d0105": (1, 3, 4, 6, 10, 11, 12, 13, 14),  # PKCS#5: PBE, PBKDF2, PBES2
    "2a864886f70d0107": (1, 2, 3, 4, 5, 6),  # PKCS#7 content types
    "2a864886f70d0109": (1, 2, 3, 4, 5, 6, 7, 14, 15, 20, 21, 52),  # PKCS#9 attributes
    "2a864886f70d01091001": (1, 2, 4, 6, 9, 19, 23, 24, 26, 27, 28),  # S/MIME content types
    "2a864886f70d01091003": (6, 7, 8, 9, 17, 18, 28, 29, 30),  # CMS key wrap, KEM, HKDF
    "2a864886f70d010c01": (1, 2, 3, 4, 5, 6),  # PKCS#12 PBE
    "2a864886f70d010c0a01": (1, 2, 3, 4, 5, 6),  # PKCS#12 bag types
    "2a864886f70d02": (2, 5, 7, 8, 9, 10, 11, 12, 13),  # RSADSI digests, HMACs
    "6086480165030401": (*range(1, 9), *range(21, 29), *range(41, 49)),  # AES modes
    "6086480165030402": tuple(range(1, 13)),  # SHA-2, SHA-3, SHAKE
    "6086480165030403": tuple(range(1, 32)),  # DSA/ECDSA/RSA + hash, ML-DSA, SLH-DSA
    "6086480165030404": (1, 2, 3),  # ML-KEM
    "2a8648ce3d01": (1, 2),  # EC field type: prime, binary
    "2a8648ce3d0301": tuple(range(1, 8)),  # X9.62 prime curves
    "2a8648ce3d0403": (1, 2, 3, 4),  # ecdsa-with-SHA2
    "2b810400": (*range(1, 11), *range(15, 18), *range(22, 40)),  # SECG curves
    "2b24030302080101": tuple(range(1, 15)),  # brainpool curves
    "2b65": (110, 111, 112, 113),  # X25519, X448, Ed25519, Ed448
    "551d": (9, *range(14, 22), 23, 24, *range(27, 34), 35, 36, 37, 46, 54, 55, 56),  # extensions
    "5504": (*range(3, 14), 17, *range(41, 47), 65, 72),  # name attributes
    "2b060105050701": (1, 3, 7, 8, 11, 14, 24, 28, 29),  # PKIX extensions
    "2b060105050702": (1, 2),  # policy qualifiers
    "2b060105050703": (*range(1, 10), 17, 21, 22, 27, 28),  # extended key usages
    "2b060105050704": tuple(range(1, 20)),  # CMP general info types
    "2b060105050730": (1, 2, 3, 5),  # access methods
    "2b06010505073001": tuple(range(1, 10)),  # OCSP response type, nonce, ...
}

FAMILIES = {bytes.fromhex(k): v for k, v in _FAMILIES_HEX.items()}


def _header(prefix: bytes) -> bytes:
    """TLV head of a family member: ``55 1d`` -> ``06 03 55 1d``."""
    return bytes((_TAG_OID, len(prefix) + 1)) + prefix


_ARCS = {_header(prefix): arcs for prefix, arcs in FAMILIES.items()}
_SITE = re.compile(b"(" + b"|".join(map(re.escape, _ARCS)) + b").", re.S)


def sniff_oid(data: bytes) -> bool:
    """True when *data* holds an OID of a known family, at any offset."""
    return _SITE.search(data) is not None


def oid_sibling_mutate(data: bytes, rng: Any, max_len: int) -> bytes | None:
    """Replace one known OID by a sibling; None when there is none."""
    if len(data) > max_len:
        return None
    sites = [(m.group(1), m.end() - 1) for m in _SITE.finditer(data)]
    if not sites:
        return None

    head, pos = rng.choice(sites)
    arcs = [a for a in _ARCS[head] if a != data[pos]]
    return data[:pos] + bytes((rng.choice(arcs),)) + data[pos + 1 :]
