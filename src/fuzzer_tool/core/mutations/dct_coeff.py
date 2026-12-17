"""dct_coeff: edit a region in the DCT domain, write it back as bytes.

``spectral_peak`` (structured.py) *overwrites* a region with a fixed degenerate
signal.  This operator instead keeps the region's own content and edits its
transform coefficients: forward DCT-II, change a coefficient, inverse DCT,
round and clamp to a byte.  The mutant is the input plus a localised,
frequency-shaped perturbation (a ripple, a sign-flipped DC, a killed AC band)
rather than a replacement, and a coefficient pushed past the natural range
(``spike``) drives the decoder-side IDCT into its saturation / clamp path.

Blocks are 8 samples (1-D) or 8x8 = 64 samples (2-D, row-major), orthonormal
DCT-II, samples level-shifted by 128.  One edit is drawn per call and applied
to every block in the region, like a change to a quantisation table.

Modes (coefficient index ``i`` is ``u * 8 + v`` for 2-D blocks):

* ``spike``    set coefficient ``i`` to ``+-A`` (``A`` in 64 / 255 / 1023)
* ``zero``     clear coefficient ``i``
* ``negate``   flip the sign of coefficient ``i``
* ``swap``     exchange coefficients ``i`` and ``j``
* ``scale``    multiply coefficient ``i`` by 2..8
* ``zero_ac``  clear every AC coefficient (each block becomes flat)

Draw order, all through ``rng.randrange``: shape (only when the input holds a
full 2-D block), block count, offset, mode, then the mode's own draws as listed
above (``spike``: i, A, sign; ``swap``: i, j; ``scale``: i, factor).

Returns ``data`` itself when the input is too short or nothing changed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from fuzzer_tool.core.rand_pool import RandPool

MAX_REGION = 512
_N = 8
_AMPS = (64, 255, 1023)
_MODES = ("spike", "zero", "negate", "swap", "scale", "zero_ac")


def _basis() -> np.ndarray:
    k = np.arange(_N, dtype=np.float64)[:, None]
    n = np.arange(_N, dtype=np.float64)[None, :]
    c = np.cos((2.0 * n + 1.0) * k * np.pi / (2.0 * _N))
    c *= np.where(k == 0, np.sqrt(1.0 / _N), np.sqrt(2.0 / _N))
    return c


_C = _basis()
_CT = _C.T.copy()


def _fdct(samples: np.ndarray, two_d: bool) -> np.ndarray:
    """Forward DCT of ``(blocks, 8)`` or ``(blocks, 8, 8)`` level-shifted samples."""
    if two_d:
        return cast(np.ndarray, np.matmul(np.matmul(_C, samples), _CT))
    return cast(np.ndarray, samples @ _CT)


def _idct(coefs: np.ndarray, two_d: bool) -> np.ndarray:
    """Inverse of :func:`_fdct` (the basis is orthonormal, so its transpose)."""
    if two_d:
        return cast(np.ndarray, np.matmul(np.matmul(_CT, coefs), _C))
    return cast(np.ndarray, coefs @ _C)


def _to_bytes(samples: np.ndarray) -> bytes:
    out = np.clip(np.rint(samples + 128.0), 0, 255).astype(np.uint8)
    return cast(bytes, out.tobytes())


def _edit(flat: np.ndarray, mode: str, rng: RandPool) -> None:
    """Apply one drawn edit in place to ``(blocks, n)`` coefficients."""
    n = flat.shape[1]
    if mode == "zero_ac":
        flat[:, 1:] = 0.0
        return
    i = rng.randrange(n)
    if mode == "spike":
        amp = _AMPS[rng.randrange(len(_AMPS))]
        flat[:, i] = amp if rng.randrange(2) == 0 else -amp
    elif mode == "zero":
        flat[:, i] = 0.0
    elif mode == "negate":
        flat[:, i] = -flat[:, i]
    elif mode == "swap":
        j = rng.randrange(n - 1)
        j += j >= i
        flat[:, [i, j]] = flat[:, [j, i]]
    else:  # scale
        flat[:, i] *= 2 + rng.randrange(7)


def dct_coeff(data: bytes, rng: RandPool) -> bytes:
    """Edit one coefficient (or band) of a region's DCT; length-preserving."""
    if len(data) < _N:
        return data
    two_d = len(data) >= _N * _N and rng.randrange(2) == 1
    size = _N * _N if two_d else _N
    nb = 1 + rng.randrange(min(len(data), MAX_REGION) // size)
    off = rng.randrange(len(data) - nb * size + 1)
    mode = _MODES[rng.randrange(len(_MODES))]

    raw = np.frombuffer(data, dtype=np.uint8, count=nb * size, offset=off)
    shape = (nb, _N, _N) if two_d else (nb, _N)
    coefs = _fdct(raw.astype(np.float64).reshape(shape) - 128.0, two_d)
    _edit(coefs.reshape(nb, size), mode, rng)  # reshape of a contiguous array is a view
    block = _to_bytes(_idct(coefs, two_d))
    if block == data[off : off + nb * size]:
        return data
    return data[:off] + block + data[off + nb * size :]
