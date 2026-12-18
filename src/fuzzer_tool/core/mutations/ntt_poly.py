"""NTT-friendly modular polynomial mutator.

Finite-field counterpart of the complex FFT already used for structural
periodicity detection (``core/periodicity.py``).  Targets that implement
modular polynomial multiplication or an NTT (post-quantum schemes such as
Dilithium / Falcon / Kyber, custom finite-field DSP, etc.) almost never
see algebraically structured inputs under flat-byte mutation.  This
operator injects the classic NTT modulus / primitive root and, when the
buffer is long enough, rewrites a power-of-two coefficient region via the
NTT so the modular butterfly paths are exercised.

Parallel to ``montgomery_mutate`` (REDC / Barrett constant injection for
secp256k1 field arithmetic) and ``naf_scalar_mutate`` (NAF-weight extremes
for EC scalar ladders).
"""

from __future__ import annotations

from collections.abc import Collection
from typing import NamedTuple

from fuzzer_tool.core.crypto_consts import CryptoAlgo
from fuzzer_tool.core.mutations.structured import _region, _splice
from fuzzer_tool.core.ntt import DEFAULT_MOD, DEFAULT_ROOT, ntt


class _Field(NamedTuple):
    """An NTT field as targets store it.

    ``gen`` generates Z_q* (``ntt()`` derives each n-th root from it);
    ``root`` is the spec's root of unity, injected as a literal because that
    is the constant code compares against. ``max_log2``: 2^max_log2 is the
    largest power of two dividing q - 1, so the longest NTT the field has.
    """

    mod: int
    gen: int
    root: int
    width: int  # coefficient word, bytes
    max_log2: int


#: Fields, in ``rng.choice`` order. FIPS 204: q = 2^23 - 2^13 + 1, zeta = 1753
#: (512th root), q - 1 = 2^13 * 1023. FIPS 203: q = 3329, zeta = 17 (256th
#: root), q - 1 = 2^8 * 13, int16 coefficients. FIPS 206 (Falcon): q = 12289,
#: 7 a 2048th root (vrfy.c), q - 1 = 2^12 * 3, u16 coefficients.
_FIELDS = (
    _Field(DEFAULT_MOD, DEFAULT_ROOT, DEFAULT_ROOT, 4, 23),
    _Field(8380417, 10, 1753, 4, 13),
    _Field(3329, 3, 17, 2, 8),
    _Field(12289, 11, 7, 2, 12),
)

_FIELD_IDXS = tuple(range(len(_FIELDS)))

#: Scheme detected in the target (``crypto_consts``) -> its field index.
_ALGO_FIELDS = {CryptoAlgo.MLDSA: 1, CryptoAlgo.MLKEM: 2, CryptoAlgo.FNDSA: 3}

#: 4-byte big-endian encodings of the default NTT parameters.
_MOD_BE = DEFAULT_MOD.to_bytes(4, "big")
_MOD_LE = DEFAULT_MOD.to_bytes(4, "little")
_ROOT_BE = DEFAULT_ROOT.to_bytes(4, "big")
_ROOT_LE = DEFAULT_ROOT.to_bytes(4, "little")

#: Smallest useful NTT length (must be a power of two).
_MIN_NTT_LEN = 4

#: Per field: (modulus BE, modulus LE, root BE, root LE) in its word width.
_LITERALS = tuple(
    tuple(v.to_bytes(f.width, order) for v in (f.mod, f.root) for order in ("big", "little"))
    for f in _FIELDS
)


def _has(data: bytes, idx: int) -> bool:
    """Buffer embeds field *idx*'s modulus, either endianness."""
    lit = _LITERALS[idx]
    return lit[0] in data or lit[1] in data


def sniff_ntt_modulus(data: bytes) -> bool:
    """True when the seed already embeds a known NTT modulus."""
    return any(_has(data, i) for i in _FIELD_IDXS)


def _inject_constants(data: bytes, rng, idx: int) -> bytes:
    """Splice field *idx*'s modulus (and optionally its root) into an aligned slot."""
    width = _FIELDS[idx].width
    mod_be, mod_le, root_be, root_le = _LITERALS[idx]

    # _region's max_len rounds down to a multiple, it is not a cap: clamp here.
    offset, length = _region(len(data), rng, min_len=width, align=width)
    length = min(length, 2 * width)
    if length < width:
        # Buffer too short for an in-place splice: append the modulus.
        return data + mod_be
    block = mod_be if rng.randint(0, 1) == 0 else mod_le
    if length >= 2 * width and rng.randint(0, 1) == 0:
        root = root_be if rng.randint(0, 1) == 0 else root_le
        block = block + root
    return _splice(data, offset, block)


def _transform_region(data: bytes, rng, fld: _Field) -> bytes | None:
    """Apply a forward NTT to a power-of-two coefficient window, if space allows."""
    width = fld.width
    max_words = min(len(data) // width, 1 << fld.max_log2)
    if max_words < _MIN_NTT_LEN:
        return None

    # Largest power-of-two length that fits.
    n = _MIN_NTT_LEN
    while (n << 1) <= max_words:
        n <<= 1
    # Optionally use a smaller power of two so we do not always rewrite the
    # whole buffer.
    while n > _MIN_NTT_LEN and rng.randint(0, 1) == 0:
        n >>= 1
    byte_len = n * width
    offset, _ = _region(len(data), rng, min_len=byte_len, align=width)
    if offset + byte_len > len(data):
        offset = 0

    # Little-endian words, reduced mod q; one int.from_bytes per word.
    mod = fld.mod
    coeffs = [
        int.from_bytes(data[i : i + width], "little") % mod
        for i in range(offset, offset + byte_len, width)
    ]

    # Structured transform: forward NTT, then optionally scale one bin so
    # the inverse is non-trivial if a target ever round-trips the region.
    ntt(coeffs, invert=False, mod=mod, root=fld.gen)
    if rng.randint(0, 1) == 0:
        idx = rng.randint(0, n - 1)
        scale = 1 + rng.randint(1, 15)
        coeffs[idx] = coeffs[idx] * scale % mod
    block = b"".join(c.to_bytes(width, "little") for c in coeffs)
    return _splice(data, offset, block)


def fields_for(algos: Collection[CryptoAlgo]) -> tuple[int, ...]:
    """Field indices of the target's PQ schemes; all fields when none.

    Example: ``fields_for({CryptoAlgo.MLKEM}) == (2,)``.
    """
    found = tuple(i for a, i in _ALGO_FIELDS.items() if a in algos)
    return found or _FIELD_IDXS


def ntt_poly_mutate(data: bytes, rng, fields: tuple[int, ...] = _FIELD_IDXS) -> bytes:
    """Inject NTT constants or rewrite a coefficient region via the NTT.

    Fields: the default prime, ML-DSA (q = 8380417) and ML-KEM (q = 3329,
    16-bit words). One field is drawn per call: transformed when the buffer
    embeds its modulus, else its constants are injected. Drawing first keeps
    the scan at one field's two needles (6 needles: ~3.7x slower on 4 KiB).

    Args:
        data: Input buffer.
        rng: ``RandPool`` (or ScriptedRng in tests).
        fields: ``_FIELDS`` indices to draw from (``fields_for``).

    Returns:
        Mutated buffer.  Length is preserved when the transform path is
        taken; the inject path may grow a short buffer by a few bytes.
    """
    if not data:
        # Empty seed: consult fields first so a detected scheme's modulus
        # is injected, not the default field's (PR #570 review).
        idx = rng.choice(fields)
        return _LITERALS[idx][0]

    # Prefer the transform when the field is already present (so subsequent
    # coverage has a recognised field); otherwise inject it so later
    # selections can transform.
    idx = rng.choice(fields)
    if _has(data, idx):
        transformed = _transform_region(data, rng, _FIELDS[idx])
        if transformed is not None:
            return transformed
    return _inject_constants(data, rng, idx)
