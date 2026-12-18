"""SLH-DSA (FIPS 205, SPHINCS+) signature edits.

The signature sits at the input tail, after a header of at most 64 bytes:

    R (n) | SIG_FORS: k x (sk n | auth a*n) | SIG_HT: d x (WOTS+ len*n | auth h'*n)
    len = 2n + 3 (lg_w = 4), h' = h / d

Everything in it is a hash output: verify recomputes the whole tree and the
data-dependent paths are the length / parameter checks and the leaf and
tree indices derived from H_msg(R, ...). The edits aim there:

    edit                                 hits
    -----------------------------------  ----------------------------------
    R := random                          new digest: other FORS / tree /
                                         leaf indices and auth-path sides
    n-byte block := 0, or another block  chain / auth node handling
    swap two XMSS layers / FORS trees    layer and tree reuse
    length := S -+ n, S -+ 1, other      length and parameter-set checks
      sets' sizes with the same n

Sniffed by size (SHA2 and SHAKE sets share them; sizes differ by > 64)
plus entropy: >= 128 distinct bytes in the first 256. Armed, unsniffed
input reads the tail as the largest set that fits.

``slhdsa_sig_mutate`` returns None to decline: input shorter than the
smallest signature, or output over max_len.
"""

from collections.abc import Callable
from typing import NamedTuple, cast

from fuzzer_tool.core.rand_pool import RandPool

_MAX_HDR = 64
_ENTROPY_WINDOW = 256
_MIN_DISTINCT = 128  # random: ~162 of 256; text: < 64


class SlhParams(NamedTuple):
    """FIPS 205 table 2 row (lg_w = 4)."""

    name: str
    n: int
    h: int
    d: int
    a: int
    k: int

    @property
    def xmss_bytes(self) -> int:
        return ((2 * self.n + 3) + self.h // self.d) * self.n

    @property
    def fors_tree_bytes(self) -> int:
        return (1 + self.a) * self.n

    @property
    def sig_bytes(self) -> int:
        return self.n + self.k * self.fors_tree_bytes + self.d * self.xmss_bytes


PARAM_SETS = (
    SlhParams("128s", 16, 63, 7, 12, 14),
    SlhParams("128f", 16, 66, 22, 6, 33),
    SlhParams("192s", 24, 63, 7, 14, 17),
    SlhParams("192f", 24, 66, 22, 8, 33),
    SlhParams("256s", 32, 64, 8, 14, 22),
    SlhParams("256f", 32, 68, 17, 9, 35),
)
_BY_SIZE = sorted(PARAM_SETS, key=lambda p: p.sig_bytes, reverse=True)


class _Site(NamedTuple):
    off: int
    p: SlhParams


def _find(data: bytes) -> _Site | None:
    """Set whose size leaves a header of <= 64 bytes, signature high-entropy."""
    n = len(data)
    for p in _BY_SIZE:
        hdr = n - p.sig_bytes
        if 0 <= hdr <= _MAX_HDR:
            window = data[hdr : hdr + _ENTROPY_WINDOW]
            return _Site(hdr, p) if len(set(window)) >= _MIN_DISTINCT else None
    return None


def sniff_slhdsa_sig(data: bytes) -> bool:
    """True when *data* ends with a high-entropy SLH-DSA-sized signature."""
    return _find(data) is not None


def _fallback(data: bytes) -> _Site | None:
    p = next((p for p in _BY_SIZE if p.sig_bytes <= len(data)), None)
    return None if p is None else _Site(len(data) - p.sig_bytes, p)


# ── edits (site offset s.off; blocks counted after R) ─────────────────


def _two(rng: RandPool, count: int) -> tuple[int, int]:
    """Two distinct indices in [0, count)."""
    i = rng.randint(0, count - 1)
    j = rng.randint(0, count - 2)
    return i, j + (j >= i)


def _swap(buf: bytearray, base: int, size: int, i: int, j: int) -> None:
    a, b = base + i * size, base + j * size
    buf[a : a + size], buf[b : b + size] = buf[b : b + size], buf[a : a + size]


def _blocks(s: _Site) -> int:
    return s.p.sig_bytes // s.p.n - 1


def _reroll_r(buf: bytearray, s: _Site, rng: RandPool) -> bytearray | None:
    buf[s.off : s.off + s.p.n] = rng.randbytes(s.p.n)
    return buf


def _block_zero(buf: bytearray, s: _Site, rng: RandPool) -> bytearray | None:
    n = s.p.n
    at = s.off + n + rng.randint(0, _blocks(s) - 1) * n
    buf[at : at + n] = bytes(n)
    return buf


def _block_dup(buf: bytearray, s: _Site, rng: RandPool) -> bytearray | None:
    n, count = s.p.n, _blocks(s)
    src = rng.randint(0, count - 1)
    dst = rng.randint(0, count - 1)
    if dst == src:
        dst = (dst + 1) % count
    base = s.off + n
    buf[base + dst * n : base + (dst + 1) * n] = buf[base + src * n : base + (src + 1) * n]
    return buf


def _layer_swap(buf: bytearray, s: _Site, rng: RandPool) -> bytearray | None:
    p = s.p
    ht = s.off + p.n + p.k * p.fors_tree_bytes
    _swap(buf, ht, p.xmss_bytes, *_two(rng, p.d))
    return buf


def _fors_swap(buf: bytearray, s: _Site, rng: RandPool) -> bytearray | None:
    p = s.p
    _swap(buf, s.off + p.n, p.fors_tree_bytes, *_two(rng, p.k))
    return buf


def _len_edge(buf: bytearray, s: _Site, rng: RandPool, max_len: int) -> bytearray | None:
    """Length edge; growth candidates beyond *max_len* are dropped.

    Under the default 4 KiB cap (below the 7,856-byte smallest signature)
    every growth candidate was rejected afterwards, so the mode always
    declined and users saw no SLH-DSA mutations at all (PR #571 review).
    Shrinking candidates always fit and keep their share.
    """
    size, n = s.p.sig_bytes, s.p.n
    others = [q.sig_bytes for q in PARAM_SETS if q.n == n and q != s.p]
    cands = [
        x
        for x in (size - n, size - 1, size + 1, size + n, *others)
        if len(buf) + (x - size) <= max_len
    ]
    if not cands:
        return None
    new = cast(int, rng.choice(cands))
    end = s.off + size
    if new <= size:
        return buf[: s.off + new] + buf[end:]
    return buf[:end] + bytes(new - size) + buf[end:]


# ``_len_edge`` also takes max_len; dispatched by identity below.
_Mode = Callable[..., bytearray | None]
_MODES: tuple[_Mode, ...] = (
    _reroll_r,
    _block_zero,
    _block_dup,
    _layer_swap,
    _fors_swap,
    _len_edge,
)


def slhdsa_sig_mutate(data: bytes, rng: RandPool, max_len: int) -> bytes | None:
    """Edit the SLH-DSA signature at the input tail (see module docstring)."""
    site = _find(data) or _fallback(data)
    if site is None:
        return None

    mode = cast(_Mode, rng.choice(_MODES))
    if mode is _len_edge:
        out = _len_edge(bytearray(data), site, rng, max_len)
    else:
        out = mode(bytearray(data), site, rng)
    return bytes(out) if out is not None and len(out) <= max_len else None
