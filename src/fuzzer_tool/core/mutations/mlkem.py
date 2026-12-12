"""ML-KEM (FIPS 203) encapsulation / decapsulation key edits.

The key sits at the input tail, k = 2, 3, 4 (ML-KEM-512/768/1024):

    ek (384k + 32):   ByteEncode12(t_hat) | rho
    dk (768k + 96):   ByteEncode12(s_hat) | ek | H(ek) | z      H = SHA3-256

    ByteEncode12: two coefficients per 3 bytes, LE:  a[7:0] | b[3:0] a[11:8] | b[11:4]

    edit                                     check it hits
    ---------------------------------------  ----------------------------------
    coefficient := 0, q-1, q, 4095            ek modulus check (7.2): c < q
    H(ek) byte ^ 0xFF                         dk hash check (7.3)
    ek coefficient edit, H(ek) recomputed     ek decode inside decaps, past the
                                              hash check

Sniffed: dk when H(ek) matches; ek when every coefficient is < q, rho has
>= 16 distinct bytes and the coefficients are not all zero (zero and
constant fills are canonical). The largest match wins: smaller tails of a
canonical ek are canonical too. Unsniffed (armed) input: the tail is read
as the largest ek that fits.

``mlkem_key_mutate`` returns None to decline: input shorter than the
smallest ek, or output over max_len. Length-preserving.
"""

import hashlib
from collections.abc import Callable
from typing import NamedTuple, cast

import numpy as np

from fuzzer_tool.core.rand_pool import RandPool

Q = 3329
_N = 256
_COEFF_MAX = 0xFFF
_EDGES = (0, Q - 1, Q, _COEFF_MAX)
_SEED = 32  # rho, H(ek), z
_KS = (4, 3, 2)  # largest first
# FIPS 203 ByteEncode_12: two 12-bit coefficients per 3 bytes -> 384 bytes
# per polynomial (256 * 12 / 8). Named per AGENTS.md Hard Rule 28.
_POLY_BYTES = 384
_PROBE_TRIPLES = 8  # Python prefilter: random data fails ~97% of the time
# rho is 32 random bytes (~30 distinct); constant fills (0x01 runs are
# canonical) have 1.
_MIN_SEED_DISTINCT = 16


def _poly_bytes(k: int) -> int:
    return _POLY_BYTES * k


def _ek_len(k: int) -> int:
    return _poly_bytes(k) + _SEED


def _dk_len(k: int) -> int:
    return 2 * _poly_bytes(k) + 3 * _SEED


class _Site(NamedTuple):
    off: int  # key start
    k: int
    dk: bool


# ── site discovery ────────────────────────────────────────────────────


def _probe(data: bytes, off: int) -> bool:
    """First coefficients < q: cheap reject before the vector check."""
    for i in range(off, off + 3 * _PROBE_TRIPLES, 3):
        b0, b1, b2 = data[i], data[i + 1], data[i + 2]
        if (b0 | (b1 & 0xF) << 8) >= Q or (b1 >> 4 | b2 << 4) >= Q:
            return False
    return True


def _canonical(data: bytes, off: int, n: int) -> bool:
    """Every 12-bit coefficient in data[off : off + n] is < q."""
    if not _probe(data, off):
        return False
    t = np.frombuffer(data, np.uint8, n, off).reshape(-1, 3).astype(np.uint16)
    lo = t[:, 0] | (t[:, 1] & 0xF) << 8
    hi = t[:, 1] >> 4 | t[:, 2] << 4
    return bool((lo < Q).all() and (hi < Q).all())


def _is_ek(data: bytes, off: int, k: int) -> bool:
    poly = _poly_bytes(k)
    seed = data[off + poly : off + poly + _SEED]
    # rho still gates (all-zero rho is a constant fill, not a canonical ek),
    # but the coefficients no longer must be nonzero: a canonical ek whose
    # polynomials are all zero coefficients is valid and used to miss the
    # format mutator entirely (PR #570 review). The z bound check in
    # sniff_mldsa_sig covers the zero-fill case, not this gate.
    if len(set(seed)) < _MIN_SEED_DISTINCT:
        return False
    return _canonical(data, off, poly)


def _is_dk(data: bytes, off: int, k: int) -> bool:
    ek = off + _poly_bytes(k)
    h = ek + _ek_len(k)
    # No coefficient prefilter: _coeff_rehash output (ek coefficient >= q,
    # H refreshed) must stay a dk site.
    return hashlib.sha3_256(data[ek:h]).digest() == data[h : h + _SEED]


def _find(data: bytes) -> _Site | None:
    """Largest dk, else largest ek, ending at the input tail."""
    n = len(data)
    for k in _KS:
        if n >= _dk_len(k) and _is_dk(data, n - _dk_len(k), k):
            return _Site(n - _dk_len(k), k, True)
    for k in _KS:
        if n >= _ek_len(k) and _is_ek(data, n - _ek_len(k), k):
            return _Site(n - _ek_len(k), k, False)
    return None


def sniff_mlkem_key(data: bytes) -> bool:
    """True when *data* ends with an ML-KEM ek or dk."""
    return _find(data) is not None


def _fallback(data: bytes) -> _Site | None:
    """Largest ek that fits, read at the tail."""
    n = len(data)
    k = next((k for k in _KS if n >= _ek_len(k)), None)
    return None if k is None else _Site(n - _ek_len(k), k, False)


# ── edits ─────────────────────────────────────────────────────────────


def _get(buf: bytearray, off: int, i: int) -> int:
    j = off + 3 * (i >> 1)
    if i & 1:
        return buf[j + 1] >> 4 | buf[j + 2] << 4
    return buf[j] | (buf[j + 1] & 0xF) << 8


def _put(buf: bytearray, off: int, i: int, c: int) -> None:
    j = off + 3 * (i >> 1)
    if i & 1:
        buf[j + 1] = (buf[j + 1] & 0x0F) | (c & 0xF) << 4
        buf[j + 2] = c >> 4
    else:
        buf[j] = c & 0xFF
        buf[j + 1] = (buf[j + 1] & 0xF0) | c >> 8


def _edge(buf: bytearray, off: int, k: int, rng: RandPool) -> None:
    """One coefficient of the polynomial vector at *off* to a modulus edge."""
    i = rng.randint(0, _N * k - 1)
    old = _get(buf, off, i)
    _put(buf, off, i, cast(int, rng.choice([v for v in _EDGES if v != old])))


def _coeff_edge(buf: bytearray, s: _Site, rng: RandPool) -> None:
    regions = (s.off, s.off + _poly_bytes(s.k)) if s.dk else (s.off,)
    _edge(buf, cast(int, rng.choice(regions)), s.k, rng)


def _hash_break(buf: bytearray, s: _Site, rng: RandPool) -> None:
    h = s.off + _poly_bytes(s.k) + _ek_len(s.k)
    buf[h + rng.randint(0, _SEED - 1)] ^= 0xFF


def _coeff_rehash(buf: bytearray, s: _Site, rng: RandPool) -> None:
    ek = s.off + _poly_bytes(s.k)
    h = ek + _ek_len(s.k)
    _edge(buf, ek, s.k, rng)
    buf[h : h + _SEED] = hashlib.sha3_256(buf[ek:h]).digest()


_Mode = Callable[[bytearray, _Site, RandPool], None]
_EK_MODES: tuple[_Mode, ...] = (_coeff_edge,)
_DK_MODES: tuple[_Mode, ...] = (_coeff_edge, _hash_break, _coeff_rehash)


def mlkem_key_mutate(data: bytes, rng: RandPool, max_len: int) -> bytes | None:
    """Edit the ML-KEM key at the input tail (see module docstring)."""
    if len(data) > max_len:
        return None
    site = _find(data) or _fallback(data)
    if site is None:
        return None

    mode = cast(_Mode, rng.choice(_DK_MODES if site.dk else _EK_MODES))
    buf = bytearray(data)
    mode(buf, site, rng)
    return bytes(buf)
