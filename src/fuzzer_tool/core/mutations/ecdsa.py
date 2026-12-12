"""ECDSA signature and SEC1 point edits for secp256k1 and P-256 (secp256r1).

Layout-free: sites are found anywhere in the input.

    DER ECDSA-Sig-Value (X9.62):  30 L | 02 Lr r | 02 Ls s     r, s positive, 1..33 bytes
    SEC1 uncompressed point:      04 | X (32) | Y (32)         (X, Y) on one of the curves

``ecdsa_field_mutate`` covers the ``secp256k1_read.c`` layout; these work on
any input that carries a signature or a point (X.509, TLS, raw harnesses).

    edit                                   check it hits
    -------------------------------------  ---------------------------------
    r/s := 0, 1, n-1, n, n+1               r, s in [1, n)
    s := (n-1)/2, (n+1)/2, n - s           low-S normalization, malleability
    r := r + n, p - 1, p, 2^256 - 1        x-coordinate alias, field range
    Y := p - Y                             valid -P (sign handling)
    Y := Y ^ 1                             on-curve check (invalid-curve attack)
    X := p, p + 1, 2^256 - 1               x < p
    02/03 X, wrong parity                  decompression, sqrt sign
    06/07 hybrid, wrong parity             hybrid parity check
    00                                     point at infinity
    -G, 2G, other curve's G                key equal to / off the generator

Mutators return None to decline: no site, or the output exceeds max_len.
"""

import re
from collections.abc import Callable, Collection
from functools import cache
from typing import NamedTuple, cast

from fuzzer_tool.core.crypto_consts import CryptoAlgo
from fuzzer_tool.core.ec import CURVES, P256, SECP256K1, Curve, on_curve, point_mul
from fuzzer_tool.core.mutations.der import encode_tlv
from fuzzer_tool.core.rand_pool import RandPool

_SEQ, _INT = 0x30, 0x02
_INT_MAX = 33  # 256-bit value plus a sign byte
_FIELD = 32
_PT_LEN = 1 + 2 * _FIELD
_UNCOMPRESSED = 0x04
_U256 = 1 << 256

_ALGO_CURVES = {CryptoAlgo.SECP256K1: SECP256K1, CryptoAlgo.P256: P256}

# Signature head: SEQUENCE, length 6..70 (two INTEGERs of 1..33), INTEGER,
# length 1..33. A C-speed prefilter: a text run of '0' (0x30) cost 0.67 ms
# per 4 KiB through the Python loop, ~1 us with it. Lookahead: overlapping.
_SIG_HEAD = re.compile(rb"\x30(?=[\x06-\x46]\x02[\x01-\x21])")

# On-curve checks per call (~1.1 us each, two curves). A run of 0x04 bytes
# was 11 ms per 4 KiB: identical windows are skipped, distinct ones capped,
# and so are the 0x04 positions visited.
_MAX_PT_PROBES = 64
_MAX_PT_SCAN = 256


class _Sig(NamedTuple):
    start: int
    end: int
    r_tlv: bytes
    s_tlv: bytes


class _Pt(NamedTuple):
    off: int
    curve: Curve
    x: int
    y: int


def curves_for(algos: Collection[CryptoAlgo]) -> tuple[Curve, ...]:
    """Curves the target carries; both when none was detected."""
    found = tuple(c for a, c in _ALGO_CURVES.items() if a in algos)
    return found or CURVES


# ── site discovery ────────────────────────────────────────────────────


def _int_tlv(data: bytes, i: int, end: int) -> bytes | None:
    """Positive, nonzero DER INTEGER TLV at *i* ending by *end*."""
    if i + 2 > end or data[i] != _INT:
        return None
    ln = data[i + 1]
    if not 1 <= ln <= _INT_MAX or i + 2 + ln > end:
        return None
    body = data[i + 2 : i + 2 + ln]
    if body[0] & 0x80 or not any(body):
        return None
    return data[i : i + 2 + ln]


def _sig_sites(data: bytes) -> list[_Sig]:
    """Every DER ECDSA-Sig-Value: outer length matches both INTEGERs exactly."""
    sites: list[_Sig] = []
    n = len(data)
    for m in _SIG_HEAD.finditer(data):
        i = m.start()
        end = i + 2 + data[i + 1]
        if end > n:
            continue
        r = _int_tlv(data, i + 2, end)
        if r is None:
            continue
        s = _int_tlv(data, i + 2 + len(r), end)
        if s is None or i + 2 + len(r) + len(s) != end:
            continue
        sites.append(_Sig(i, end, r, s))
    return sites


def _point_sites(data: bytes, curves: tuple[Curve, ...] = CURVES) -> list[_Pt]:
    """Uncompressed points on *curves* among the first 0x04 positions.

    ``curves_for(algos)`` narrows to the target's detected curves so a
    secp256k1-only target does not spend its edits on P-256 points (and
    vice versa): points for unused curves used to be edited anyway (PR #569
    review). Probes stay capped as before.
    """
    sites: list[_Pt] = []
    last = len(data) - _PT_LEN
    seen: set[bytes] = set()
    i, visited = data.find(_UNCOMPRESSED), 0
    while i != -1 and i <= last and len(seen) < _MAX_PT_PROBES and visited < _MAX_PT_SCAN:
        visited += 1
        window = data[i + 1 : i + _PT_LEN]
        if window not in seen:
            seen.add(window)
            x = int.from_bytes(window[:_FIELD], "big")
            y = int.from_bytes(window[_FIELD:], "big")
            sites.extend(_Pt(i, c, x, y) for c in curves if on_curve(c, x, y))
        i = data.find(_UNCOMPRESSED, i + 1)
    return sites


def sniff_der_sig(data: bytes) -> bool:
    """True when *data* holds a DER ECDSA signature (r, s positive, nonzero)."""
    return bool(_sig_sites(data))


def sniff_ec_point(data: bytes) -> bool:
    """True when *data* holds an uncompressed secp256k1 / P-256 point."""
    return bool(_point_sites(data))


# ── signature edits ───────────────────────────────────────────────────


def _der_int(v: int) -> bytes:
    body = v.to_bytes(max(1, (v.bit_length() + 7) // 8), "big")
    if body[0] & 0x80:
        body = b"\x00" + body
    return encode_tlv(bytes((_INT,)), body)


def _sig_values(c: Curve, v: int) -> tuple[int, ...]:
    """Edits for one scalar, fixed order, minus *v* itself and >= 2^256."""
    n, p = c.n, c.p
    raw = (
        0,
        1,
        n - 1,
        n,
        n + 1,
        (n - 1) // 2,
        (n + 1) // 2,
        p - 1,
        p,
        _U256 - 1,
        (n - v) % n,
        v + n,
    )
    return tuple(x for x in dict.fromkeys(raw) if x != v and x < _U256)


def ecdsa_sig_mutate(
    data: bytes, rng: RandPool, curves: tuple[Curve, ...], max_len: int
) -> bytes | None:
    """Set r or s of one DER signature to a curve-order / field edge.

    The other INTEGER keeps its original bytes (BER padding included).
    """
    sites = _sig_sites(data)
    if not sites:
        return None

    site = cast(_Sig, rng.choice(sites))
    curve = cast(Curve, rng.choice(curves))
    field = rng.randint(0, 1)  # 0: r, 1: s
    tlv = (site.r_tlv, site.s_tlv)[field]
    cur = int.from_bytes(tlv[2:], "big")
    new = _der_int(cast(int, rng.choice(_sig_values(curve, cur))))

    body = new + site.s_tlv if field == 0 else site.r_tlv + new
    out = data[: site.start] + encode_tlv(bytes((_SEQ,)), body) + data[site.end :]
    return out if len(out) <= max_len else None


# ── point edits ───────────────────────────────────────────────────────


def _enc(x: int, y: int) -> bytes:
    return bytes((_UNCOMPRESSED,)) + x.to_bytes(_FIELD, "big") + y.to_bytes(_FIELD, "big")


@cache
def _known(c: Curve) -> tuple[tuple[int, int], ...]:
    """G, -G, 2G: valid points a key check may special-case."""
    two_g = cast(tuple[int, int], point_mul(c, 2, c.g))  # finite: n > 2
    return c.g, (c.gx, c.p - c.gy), two_g


def _negate(pt: _Pt, _rng: RandPool) -> bytes:
    return _enc(pt.x, pt.curve.p - pt.y)


def _off_curve(pt: _Pt, _rng: RandPool) -> bytes:
    return _enc(pt.x, pt.y ^ 1)


def _x_overflow(pt: _Pt, rng: RandPool) -> bytes:
    p = pt.curve.p
    return _enc(cast(int, rng.choice((p, p + 1, _U256 - 1))), pt.y)


def _compress(pt: _Pt, _rng: RandPool) -> bytes:
    return bytes((2 + (pt.y & 1),)) + pt.x.to_bytes(_FIELD, "big")


def _compress_flip(pt: _Pt, _rng: RandPool) -> bytes:
    return bytes((3 - (pt.y & 1),)) + pt.x.to_bytes(_FIELD, "big")


def _hybrid_flip(pt: _Pt, _rng: RandPool) -> bytes:
    return bytes((7 - (pt.y & 1),)) + _enc(pt.x, pt.y)[1:]


def _infinity(_pt: _Pt, _rng: RandPool) -> bytes:
    return b"\x00"


def _known_point(pt: _Pt, rng: RandPool) -> bytes:
    cands = tuple(q for q in _known(pt.curve) if q != (pt.x, pt.y))
    return _enc(*cast(tuple[int, int], rng.choice(cands)))


def _cross_curve(pt: _Pt, _rng: RandPool) -> bytes:
    other = next(c for c in CURVES if c is not pt.curve)
    return _enc(other.gx, other.gy)


_PointMode = Callable[[_Pt, RandPool], bytes]
_POINT_MODES: tuple[_PointMode, ...] = (
    _negate,
    _off_curve,
    _x_overflow,
    _compress,
    _compress_flip,
    _hybrid_flip,
    _infinity,
    _known_point,
    _cross_curve,
)


def ec_point_mutate(
    data: bytes, rng: RandPool, max_len: int, curves: tuple[Curve, ...] = CURVES
) -> bytes | None:
    """Re-encode one uncompressed point as an edge form (see module table)."""
    sites = _point_sites(data, curves)
    if not sites:
        return None

    pt = cast(_Pt, rng.choice(sites))
    repl = cast(_PointMode, rng.choice(_POINT_MODES))(pt, rng)
    out = data[: pt.off] + repl + data[pt.off + _PT_LEN :]
    return out if len(out) <= max_len else None
