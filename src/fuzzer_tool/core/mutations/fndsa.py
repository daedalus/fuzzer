"""FN-DSA (FIPS 206, Falcon) signature and public-key edits.

Encodings from the Falcon specification v1.2 (3.11), which the FIPS 206
draft keeps; logn = 9 (FN-DSA-512) or 10 (FN-DSA-1024):

    sig (tail):  0x30 + logn | nonce (40) | s2: per coefficient  sign | |v| & 127
                 (7 bits) | |v| >> 7 zeros | 1, MSB first; zero padding to
                 666 / 1280 bytes (padded) or to the byte (compressed)
    pk  (tail):  0x00 + logn | h: 14-bit coefficients, MSB first (897 / 1793)

    edit                                   check it hits
    -------------------------------------  ---------------------------------
    s2 coefficient := 0, +-1, +-2047        magnitude range
    |v| = 2048 (16 unary zeros)             decoder: |v| <= 2047
    "-0" (sign 1, |v| = 0)                  decoder: unique encoding
    padding bit after the last coefficient  decoder: zero padding
    every coefficient x 2 (clipped)         verify: norm bound
    header := other logn, CT 0x50, pk 0x00  header / format check
    h coefficient := 0, q-1, q, 2^14-1      pk decoder: h < q
    pk header := other logn, sig, 0x80      header check

Sniffed: a signature whose header sits where its size range allows
(617..666 / 1193..1280 bytes from the end) and whose s2 decodes canonically
to n coefficients plus zero bits; a public key ending the input with every
coefficient < q (not all zero). No fallback layout: unsniffed input
declines.
"""

import re
from collections.abc import Callable
from typing import NamedTuple, cast

import numpy as np

from fuzzer_tool.core.rand_pool import RandPool

Q = 12289
_NONCE = 40
_SIG_HDR, _CT_HDR, _PK_HDR, _HIGH_BIT = 0x30, 0x50, 0x00, 0x80
_LOGNS = (10, 9)
_SIG_MAX = {9: 666, 10: 1280}
_MAG_MAX = 2047  # 15 unary zeros at most
_OVERLONG = _MAG_MAX + 1
_SIG_EDGES = (0, 1, -1, _MAG_MAX, -_MAG_MAX)
_PK_BITS = 14
_PK_MASK = (1 << _PK_BITS) - 1
_PK_EDGES = (0, Q - 1, Q, _PK_MASK)
_MINUS_ZERO = "100000001"

# One canonical s2 token: not "-0", 8 bits, <= 15 zeros, a one. Each token
# parses one way only, so a failing match backtracks linearly.
_TOKEN = rf"(?:(?!{_MINUS_ZERO})[01]{{8}}0{{0,15}}1)"
_SIG_RE = {logn: re.compile(rf"{_TOKEN}{{{1 << logn}}}0*") for logn in _LOGNS}
_TOKEN_PARTS = re.compile(r"([01])([01]{7})(0*)1")

# Full s2 parses per size per call (~40 / 80 us each). A run of header bytes
# in the window cost 4.4 ms per 4 KiB uncapped.
_MAX_SIG_PROBES = 4


def _n(logn: int) -> int:
    return 1 << logn


def _sig_min(logn: int) -> int:
    """Header + nonce + n tokens of >= 9 bits."""
    return 1 + _NONCE + (9 * _n(logn) + 7) // 8


def _pk_len(logn: int) -> int:
    return 1 + _n(logn) * _PK_BITS // 8


class _Site(NamedTuple):
    off: int
    logn: int
    sig: bool


# ── site discovery ────────────────────────────────────────────────────


def _bits(raw: bytes) -> str:
    return format(int.from_bytes(raw, "big"), f"0{8 * len(raw)}b") if raw else ""


def _sig_at(data: bytes, logn: int) -> int | None:
    """Offset of a canonical signature header in the size window, else None."""
    n = len(data)
    hdr = bytes((_SIG_HDR + logn,))
    lo, hi = max(0, n - _SIG_MAX[logn]), n - _sig_min(logn)
    o = data.find(hdr, lo, hi + 1)
    if o == -1:
        return None

    # One bit string for the window; each candidate matches from its offset.
    bits = _bits(data[o + 1 + _NONCE :])
    base = o
    for _ in range(_MAX_SIG_PROBES):
        if _SIG_RE[logn].fullmatch(bits, 8 * (o - base)):
            return o
        o = data.find(hdr, o + 1, hi + 1)
        if o == -1:
            return None
    return None


def _pk_values(data: bytes, off: int, logn: int) -> np.ndarray:
    raw = np.frombuffer(data, np.uint8, _pk_len(logn) - 1, off + 1)
    bits = np.unpackbits(raw).reshape(-1, _PK_BITS).astype(np.uint16)
    return bits @ (1 << np.arange(_PK_BITS - 1, -1, -1, dtype=np.uint16))


def _pk_at(data: bytes, logn: int) -> int | None:
    off = len(data) - _pk_len(logn)
    if off < 0 or data[off] != _PK_HDR + logn:
        return None
    vals = _pk_values(data, off, logn)
    # Not all zero: unlike an ML-KEM ek (rho gates it), h has no seed, so
    # a 0x09 byte before 896 zero bytes would sniff. Real h = g/f is nonzero.
    return off if bool((vals < Q).all() and vals.any()) else None


def _find(data: bytes) -> _Site | None:
    # Public key first: its header test rejects in O(1).
    for logn in _LOGNS:
        off = _pk_at(data, logn)
        if off is not None:
            return _Site(off, logn, False)
    for logn in _LOGNS:
        off = _sig_at(data, logn)
        if off is not None:
            return _Site(off, logn, True)
    return None


def sniff_fndsa(data: bytes) -> bool:
    """True when *data* ends with an FN-DSA signature or public key."""
    return _find(data) is not None


# ── signature edits (on the s2 token list) ────────────────────────────


def _tok(v: int, mag: int | None = None) -> str:
    """Token for v; *mag* overrides |v| (overlong encodings)."""
    m = abs(v) if mag is None else mag
    return ("1" if v < 0 else "0") + format(m & 127, "07b") + "0" * (m >> 7) + "1"


def _parse(bits: str, n: int) -> list[int]:
    vals = []
    for m in _TOKEN_PARTS.finditer(bits):
        mag = int(m[2], 2) | len(m[3]) << 7
        vals.append(-mag if m[1] == "1" else mag)
        if len(vals) == n:
            break
    return vals


def _coeff_edge(vals: list[int], toks: list[str], rng: RandPool) -> None:
    i = rng.randint(0, len(toks) - 1)
    toks[i] = _tok(cast(int, rng.choice([v for v in _SIG_EDGES if v != vals[i]])))


def _overlong(vals: list[int], toks: list[str], rng: RandPool) -> None:
    i = rng.randint(0, len(toks) - 1)
    toks[i] = _tok(-1 if vals[i] < 0 else 1, _OVERLONG)


def _minus_zero(_vals: list[int], toks: list[str], rng: RandPool) -> None:
    toks[rng.randint(0, len(toks) - 1)] = _MINUS_ZERO


def _pad_bit(_vals: list[int], toks: list[str], _rng: RandPool) -> None:
    toks[-1] += "1"


def _scale(vals: list[int], toks: list[str], _rng: RandPool) -> None:
    toks[:] = [_tok(max(-_MAG_MAX, min(_MAG_MAX, 2 * v))) for v in vals]


_SigEdit = Callable[[list[int], list[str], RandPool], None]


def _s2_edit(edit: _SigEdit) -> "_Mode":
    """Lift a token-list edit to a mode: re-encode s2, keep its length if it fits."""

    def mode(data: bytes, s: _Site, rng: RandPool) -> bytes:
        start = s.off + 1 + _NONCE
        old = data[start:]
        vals = _parse(_bits(old), _n(s.logn))
        toks = [_tok(v) for v in vals]
        edit(vals, toks, rng)

        bits = "".join(toks)
        bits += "0" * (-len(bits) % 8)
        raw = int(bits, 2).to_bytes(len(bits) // 8, "big")
        return data[:start] + raw + bytes(max(0, len(old) - len(raw)))

    return mode


def _sig_header(data: bytes, s: _Site, rng: RandPool) -> bytes:
    other = _LOGNS[0] + _LOGNS[1] - s.logn
    cands = (_SIG_HDR + other, _CT_HDR + s.logn, _PK_HDR + s.logn)
    return data[: s.off] + bytes((cast(int, rng.choice(cands)),)) + data[s.off + 1 :]


# ── public-key edits ──────────────────────────────────────────────────


def _pk_edge(data: bytes, s: _Site, rng: RandPool) -> bytes:
    start, n = s.off + 1, _n(s.logn)
    h = int.from_bytes(data[start:], "big")
    i = rng.randint(0, n - 1)
    shift = (n - 1 - i) * _PK_BITS
    old = h >> shift & _PK_MASK
    new = cast(int, rng.choice([v for v in _PK_EDGES if v != old]))
    h = h & ~(_PK_MASK << shift) | new << shift
    return data[:start] + h.to_bytes(len(data) - start, "big")


def _pk_header(data: bytes, s: _Site, rng: RandPool) -> bytes:
    other = _LOGNS[0] + _LOGNS[1] - s.logn
    cands = (_PK_HDR + other, _SIG_HDR + s.logn, _HIGH_BIT + s.logn)
    return data[: s.off] + bytes((cast(int, rng.choice(cands)),)) + data[s.off + 1 :]


_Mode = Callable[[bytes, _Site, RandPool], bytes]
_SIG_MODES: tuple[_Mode, ...] = (
    _s2_edit(_coeff_edge),
    _s2_edit(_overlong),
    _s2_edit(_minus_zero),
    _s2_edit(_pad_bit),
    _s2_edit(_scale),
    _sig_header,
)
_PK_MODES: tuple[_Mode, ...] = (_pk_edge, _pk_header)


def fndsa_mutate(data: bytes, rng: RandPool, max_len: int) -> bytes | None:
    """Edit the FN-DSA signature or public key at the input tail."""
    site = _find(data)
    if site is None:
        return None

    mode = cast(_Mode, rng.choice(_SIG_MODES if site.sig else _PK_MODES))
    out = mode(data, site, rng)
    return out if len(out) <= max_len else None
