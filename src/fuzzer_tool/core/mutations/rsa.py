"""RSA key (PKCS#1 DER) and PKCS#1 v1.5 padding edits.

Layout-free: sites are found anywhere in the input.

    RSAPublicKey  (RFC 8017 A.1.1):  30 L | 02 n | 02 e
    RSAPrivateKey (RFC 8017 A.1.2):  30 L | 02 0 | n e d p q dp dq qinv
    EMSA-PKCS1-v1_5 (9.2):           00 01 | FF.. (>= 8) | 00 | DigestInfo
    RSAES-PKCS1-v1_5 (7.2):          00 02 | nonzero (>= 8) | 00 | M   (offset 0 only)

    edit                                   check it hits
    -------------------------------------  ---------------------------------
    n := 0, 1, -1, n +- 1, 2n, 15          modulus sign, parity, size
    n := n with top bit cleared            key-size accounting
    e := 0, 1, 2, 3, -1, n, n + 2, 2^64+1  exponent range, parity, e < n
    version := 1, 2, -1                    two-prime only (multi-prime)
    d..qinv := 0, 1, -1, v +- 1, n         CRT fault paths
    block type := 00, 01, 02, FF           BT check
    PS := 0, 1, 7, 8 bytes, rest as 00     Bleichenbacher 2006 e=3 forgery
      after DigestInfo                       (length kept)
    PS byte := 00, FE                      PS scan
    separator := FF                        missing 00
    DigestInfo OID swap / NULL / digest-1  DigestInfo parse and compare

Mutators return None to decline: no site, or the output exceeds max_len.
"""

import re
from collections.abc import Callable
from typing import NamedTuple, cast

from fuzzer_tool.core.mutations.der import encode_tlv
from fuzzer_tool.core.rand_pool import RandPool

_SEQ, _INT, _OID, _NULL, _OCTETS = 0x30, 0x02, 0x06, 0x05, 0x04
_PUB_INTS, _PRIV_INTS = 2, 9
_MIN_BITS = 512
_MIN_E = 3
_LONG = 0x80
_MAX_LEN_BYTES = 2  # long-form length octets: keys up to 64 KiB

# C-speed prefilter: SEQUENCE (length >= 69: short, 0x81 nn, 0x82 nnnn), then
# version 0 or an INTEGER of >= 64 bytes (n). Runs of 30 06 02 cost 0.57 ms per
# 4 KiB through the Python parse without it. Lookahead: overlapping.
_KEY_HEAD = re.compile(
    rb"\x30(?=(?:[\x45-\x7f]|\x81[\x80-\xff]|\x82[\x00-\xff]{2})"
    rb"\x02(?:\x01\x00\x02|[\x40-\x7f]|\x81|\x82))"
)

# Python parses per call: survivors of the prefilter are still parsed in full.
_MAX_KEY_PROBES = 64

_PS_MIN = 8
_BT_SIGN, _BT_CRYPT = 0x01, 0x02
_SIGN_BLOCK = re.compile(rb"\x00\x01\xff{8,}\x00")

_BT_EDITS = (0x00, 0x01, 0x02, 0xFF)
_PS_EDITS = (0, 1, 7, 8)
_PS_BYTE_EDITS = (0x00, 0xFE)
_SEP_EDIT = 0xFF
_PS_FILL = b"\xff"
_NULL_TLV = bytes((_NULL, 0))

# Digest OIDs: md5, sha1, sha224, sha256, sha384, sha512.
_DIGEST_OIDS = tuple(
    bytes.fromhex(h)
    for h in (
        "2a864886f70d0205",
        "2b0e03021a",
        "608648016503040204",
        "608648016503040201",
        "608648016503040202",
        "608648016503040203",
    )
)


# ── DER helpers ───────────────────────────────────────────────────────


def _tlv_at(data: bytes, i: int, end: int) -> tuple[int, int] | None:
    """(value start, value end) of the TLV at *i*, inside *end*."""
    if i + 2 > end:
        return None
    ln, j = data[i + 1], i + 2
    if ln & _LONG:
        k = ln & 0x7F
        if not 1 <= k <= _MAX_LEN_BYTES or j + k > end:
            return None
        ln, j = int.from_bytes(data[j : j + k], "big"), j + k
    if j + ln > end:
        return None
    return j, j + ln


def _int_tlv(v: int) -> bytes:
    """Minimal two's-complement DER INTEGER."""
    width = max(1, ((v if v >= 0 else ~v).bit_length() + 8) // 8)
    return encode_tlv(bytes((_INT,)), v.to_bytes(width, "big", signed=True))


# ── RSA keys ──────────────────────────────────────────────────────────


class _Key(NamedTuple):
    start: int
    end: int
    tlvs: tuple[bytes, ...]
    vals: tuple[int, ...]


def _seq_ints(data: bytes, i: int) -> _Key | None:
    """SEQUENCE at *i* filled exactly by 2 or 9 INTEGERs."""
    span = _tlv_at(data, i, len(data))
    if span is None:
        return None
    j, end = span
    tlvs: list[bytes] = []
    vals: list[int] = []
    while j < end and len(tlvs) < _PRIV_INTS:
        body = _tlv_at(data, j, end) if data[j] == _INT else None
        if body is None or body[0] == body[1]:
            return None
        tlvs.append(data[j : body[1]])
        vals.append(int.from_bytes(data[body[0] : body[1]], "big", signed=True))
        j = body[1]
    if j != end or len(tlvs) not in (_PUB_INTS, _PRIV_INTS):
        return None
    return _Key(i, end, tuple(tlvs), tuple(vals))


def _plausible(vals: tuple[int, ...]) -> bool:
    """n odd, >= 512 bits; e odd, >= 3; public e < n; private version 0."""
    if len(vals) == _PRIV_INTS:
        if vals[0] != 0:
            return False
        vals = vals[1:3]
    n, e = vals[0], vals[1]
    if n.bit_length() < _MIN_BITS or not n & 1:
        return False
    return bool(e & 1) and _MIN_E <= e < n


def _key_sites(data: bytes) -> list[_Key]:
    """Every PKCS#1 RSA key."""
    sites = []
    for probe, m in enumerate(_KEY_HEAD.finditer(data)):
        if probe == _MAX_KEY_PROBES:
            break
        key = _seq_ints(data, m.start())
        if key is not None and _plausible(key.vals):
            sites.append(key)
    return sites


def sniff_rsa_key(data: bytes) -> bool:
    """True when *data* holds a PKCS#1 RSAPublicKey or RSAPrivateKey."""
    return bool(_key_sites(data))


def _key_values(key: _Key, field: int) -> list[int]:
    """Edit candidates for INTEGER *field*, current value excluded."""
    priv = len(key.vals) == _PRIV_INTS
    n = key.vals[1] if priv else key.vals[0]
    v = key.vals[field]
    role = field - 1 if priv else field  # -1 version, 0 n, 1 e, 2+ CRT

    if role < 0:
        raw: tuple[int, ...] = (0, 1, 2, -1)
    elif role == 0:
        raw = (0, 1, -1, n - 1, n + 1, n ^ (1 << (n.bit_length() - 1)), 2 * n, 15)
    elif role == 1:
        raw = (0, 1, 2, 3, -1, 65537, n, n + 2, (1 << 64) + 1)
    else:
        raw = (0, 1, -1, v - 1, v + 1, n)
    return [x for x in dict.fromkeys(raw) if x != v]


def rsa_key_mutate(data: bytes, rng: RandPool, max_len: int) -> bytes | None:
    """Edit one INTEGER of one RSA key; the others keep their bytes."""
    sites = _key_sites(data)
    if not sites:
        return None

    key = cast(_Key, rng.choice(sites))
    field = rng.randint(0, len(key.vals) - 1)
    value = cast(int, rng.choice(_key_values(key, field)))

    tlvs = list(key.tlvs)
    tlvs[field] = _int_tlv(value)
    out = data[: key.start] + encode_tlv(bytes((_SEQ,)), b"".join(tlvs)) + data[key.end :]
    return out if len(out) <= max_len else None


# ── PKCS#1 v1.5 padding ───────────────────────────────────────────────


class _Pad(NamedTuple):
    start: int
    sep: int  # index of the 00 separator; PS is data[start + 2 : sep]


def _pad_sites(data: bytes) -> list[_Pad]:
    """Type-1 blocks anywhere; a type-2 block only at offset 0."""
    sites = [_Pad(m.start(), m.end() - 1) for m in _SIGN_BLOCK.finditer(data)]
    if data[:2] == bytes((0, _BT_CRYPT)):
        sep = data.find(b"\x00", 2)
        if sep - 2 >= _PS_MIN:
            sites.append(_Pad(0, sep))
    return sites


def sniff_pkcs1_pad(data: bytes) -> bool:
    """True when *data* holds a PKCS#1 v1.5 padding block."""
    return bool(_pad_sites(data))


class _Di(NamedTuple):
    end: int
    oid: bytes
    null: bool
    digest: bytes


def _digest_info(data: bytes, i: int) -> _Di | None:
    """DigestInfo at *i*: 30 { 30 { 06 oid [05 00] } 04 digest }."""
    n = len(data)
    if i >= n or data[i] != _SEQ or (outer := _tlv_at(data, i, n)) is None:
        return None
    j, end = outer
    # Empty nested SEQUENCE/TLV values are rejected first: indexing data[j]
    # with j == end crashed (IndexError) on malformed seeds like a DigestInfo
    # ending in 30 02 30 00 at the input tail (PR #569 review).
    if j >= end or data[j] != _SEQ or (alg := _tlv_at(data, j, end)) is None:
        return None
    if alg[0] >= alg[1] or data[alg[0]] != _OID or (oid := _tlv_at(data, alg[0], alg[1])) is None:
        return None
    rest = data[oid[1] : alg[1]]
    if rest not in (b"", _NULL_TLV):
        return None
    k = alg[1]
    if k >= end or data[k] != _OCTETS or (dig := _tlv_at(data, k, end)) is None or dig[1] != end:
        return None
    return _Di(end, data[oid[0] : oid[1]], bool(rest), data[dig[0] : dig[1]])


def _encode_di(oid: bytes, null: bool, digest: bytes) -> bytes:
    alg = encode_tlv(bytes((_OID,)), oid) + (_NULL_TLV if null else b"")
    body = encode_tlv(bytes((_SEQ,)), alg) + encode_tlv(bytes((_OCTETS,)), digest)
    return encode_tlv(bytes((_SEQ,)), body)


def _bt(data: bytes, s: _Pad, rng: RandPool) -> bytes | None:
    bt = cast(int, rng.choice([b for b in _BT_EDITS if b != data[s.start + 1]]))
    i = s.start + 1
    return data[:i] + bytes((bt,)) + data[i + 1 :]


def _ps_resize(data: bytes, s: _Pad, rng: RandPool) -> bytes | None:
    ps_len = s.sep - s.start - 2
    sizes = [x for x in _PS_EDITS if x < ps_len]
    if not sizes:
        return None
    new = cast(int, rng.choice(sizes))

    di = _digest_info(data, s.sep + 1)
    tail = di.end if di is not None else len(data)
    keep = s.start + 2 + new
    return data[:keep] + data[s.sep : tail] + bytes(ps_len - new) + data[tail:]


def _ps_byte(data: bytes, s: _Pad, rng: RandPool) -> bytes | None:
    b = cast(int, rng.choice(_PS_BYTE_EDITS))
    i = s.start + 2 + rng.randint(0, s.sep - s.start - 3)
    return data[:i] + bytes((b,)) + data[i + 1 :]


def _sep_drop(data: bytes, s: _Pad, _rng: RandPool) -> bytes | None:
    return data[: s.sep] + bytes((_SEP_EDIT,)) + data[s.sep + 1 :]


def _re_di(data: bytes, s: _Pad, di: _Di, new_di: bytes) -> bytes | None:
    """Swap the DigestInfo; PS absorbs the size change to keep the EM length."""
    old_len = di.end - s.sep - 1
    ps_len = s.sep - s.start - 2 - (len(new_di) - old_len)
    if ps_len < 0:
        return None
    ps = data[s.start + 2 : s.sep][:ps_len].ljust(ps_len, _PS_FILL)
    return data[: s.start + 2] + ps + b"\x00" + new_di + data[di.end :]


def _oid_swap(data: bytes, s: _Pad, rng: RandPool) -> bytes | None:
    di = _digest_info(data, s.sep + 1)
    if di is None:
        return None
    oid = cast(bytes, rng.choice([o for o in _DIGEST_OIDS if o != di.oid]))
    return _re_di(data, s, di, _encode_di(oid, di.null, di.digest))


def _null_toggle(data: bytes, s: _Pad, _rng: RandPool) -> bytes | None:
    di = _digest_info(data, s.sep + 1)
    if di is None:
        return None
    return _re_di(data, s, di, _encode_di(di.oid, not di.null, di.digest))


def _digest_trunc(data: bytes, s: _Pad, _rng: RandPool) -> bytes | None:
    di = _digest_info(data, s.sep + 1)
    if di is None or not di.digest:
        return None
    return _re_di(data, s, di, _encode_di(di.oid, di.null, di.digest[:-1]))


_PadMode = Callable[[bytes, _Pad, RandPool], bytes | None]
_PAD_MODES: tuple[_PadMode, ...] = (
    _bt,
    _ps_resize,
    _ps_byte,
    _sep_drop,
    _oid_swap,
    _null_toggle,
    _digest_trunc,
)


def rsa_pad_mutate(data: bytes, rng: RandPool, max_len: int) -> bytes | None:
    """Edit one PKCS#1 v1.5 block: type, PS, separator or DigestInfo."""
    sites = _pad_sites(data)
    if not sites:
        return None

    site = cast(_Pad, rng.choice(sites))
    mode = cast(_PadMode, rng.choice(_PAD_MODES))
    out = mode(data, site, rng)
    return out if out is not None and len(out) <= max_len else None
