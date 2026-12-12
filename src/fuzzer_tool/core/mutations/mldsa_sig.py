"""ML-DSA (FIPS 204) signature field edits.

sigEncode (alg. 26) lays a signature out as::

    c~ (32/48/64) | z: l*256 coeffs, (g1+1)-bit LE fields of gamma1 - z | hints: omega idx | k ends

The signature sits at the tail of the input (harness layout: header, key,
message, signature). Flat byte flips rarely reach the decode checks that
reject a malformed signature; each mode aims at one of them:

    mode           edit                                    check it hits
    -------------  --------------------------------------  -----------------------------
    z_edge         one z := +-(gamma1-beta), gamma1, ...    ||z||inf < gamma1 - beta
    hint_disorder  swap / duplicate two indices in a row    indices strictly increasing
    hint_pad       nonzero byte after the last index        padding must be zero
    hint_end       row end := 0, omega, omega+1, 0xff, < prev  ends nondecreasing, <= omega

Modes return None to decline when they have nothing to edit or the edit is
a no-op.
"""

from collections.abc import Callable
from typing import NamedTuple, cast

from fuzzer_tool.core.rand_pool import RandPool

N = 256  # coefficients per polynomial


class MldsaParams(NamedTuple):
    """FIPS 204 table 1 values the signature layout depends on."""

    name: str
    k: int
    l: int  # noqa: E741 - FIPS 204 symbol
    omega: int
    ctilde: int  # c~ bytes, lambda / 4
    g1_bits: int  # gamma1 = 2^g1_bits
    beta: int  # tau * eta

    @property
    def z_bits(self) -> int:
        return self.g1_bits + 1

    @property
    def gamma1(self) -> int:
        return 1 << self.g1_bits

    @property
    def hint_bytes(self) -> int:
        return self.omega + self.k

    @property
    def sig_bytes(self) -> int:
        return self.ctilde + self.l * N * self.z_bits // 8 + self.hint_bytes


PARAM_SETS = (
    MldsaParams("ML-DSA-44", k=4, l=4, omega=80, ctilde=32, g1_bits=17, beta=78),
    MldsaParams("ML-DSA-65", k=6, l=5, omega=55, ctilde=48, g1_bits=19, beta=196),
    MldsaParams("ML-DSA-87", k=8, l=7, omega=75, ctilde=64, g1_bits=19, beta=120),
)

# Loose fallback order: largest signature that fits first.
_BY_SIZE_DESC = tuple(sorted(PARAM_SETS, key=lambda p: p.sig_bytes, reverse=True))

# z coefficients the sniffer bound-checks: zero fill packs to z = gamma1.
_SNIFF_Z = 4


def _rows(block: bytes, p: MldsaParams) -> list[range]:
    """Index-byte span of each row; a row whose end is out of order is empty.

    Example: ends (2, 2, 3, 3) -> [range(0, 2), range(2, 2), range(2, 3), range(3, 3)].
    """
    rows, start = [], 0
    for end in block[p.omega :]:
        if start <= end <= p.omega:
            rows.append(range(start, end))
            start = end
            continue
        rows.append(range(start, start))
    return rows


def _canonical(block: bytes, p: MldsaParams) -> bool:
    """HintBitUnpack (alg. 21) accepts *block*.

    Zero-hint signatures (every row empty, all ends 0) are canonical per
    FIPS 204: the verifier computes its own hints, and none needed packing.
    Rejecting them (start > 0) made sniffing fail on valid signatures and
    edited the wrong parameter set (PR #569 review). The zero-*fill* case
    stays excluded by the z bound check, not by the hint gate.
    """
    start = 0
    for end in block[p.omega :]:
        if end < start or end > p.omega:
            return False
        row = block[start:end]
        if any(a >= b for a, b in zip(row, row[1:], strict=False)):
            return False
        start = end
    return not any(block[start : p.omega])


def _z_get(sig: bytes, p: MldsaParams, i: int) -> int:
    """Coefficient *i* of z (BitUnpack, alg. 19)."""
    pos = i * p.z_bits
    lo = p.ctilde + pos // 8
    hi = p.ctilde + (pos + p.z_bits + 7) // 8
    raw = int.from_bytes(sig[lo:hi], "little") >> (pos % 8)
    return p.gamma1 - (raw & ((1 << p.z_bits) - 1))


def _z_in_bound(sig: bytes, p: MldsaParams) -> bool:
    bound = p.gamma1 - p.beta
    return all(abs(_z_get(sig, p, i)) < bound for i in range(_SNIFF_Z))


def _tail_params(data: bytes) -> MldsaParams | None:
    """Set whose canonical signature ends *data*, if any."""
    for p in PARAM_SETS:
        if len(data) < p.sig_bytes:
            continue
        sig = data[-p.sig_bytes :]
        if _canonical(sig[-p.hint_bytes :], p) and _z_in_bound(sig, p):
            return p
    return None


def sniff_mldsa_sig(data: bytes) -> bool:
    """True when *data* ends with a well-formed ML-DSA signature.

    Checks the hint block exactly and the first z coefficients against the
    verify bound, so zero-filled or random tails do not match.
    """
    return _tail_params(data) is not None


def _pick(data: bytes) -> MldsaParams | None:
    """Canonical tail set, else the largest set that fits (crypto-armed inputs)."""
    p = _tail_params(data)
    if p is not None:
        return p
    return next((q for q in _BY_SIZE_DESC if q.sig_bytes <= len(data)), None)


def _z_edges(p: MldsaParams) -> tuple[int, ...]:
    """Accepted max, first rejected, their negatives, encodable extremes."""
    bound = p.gamma1 - p.beta
    return (bound - 1, bound, 1 - bound, -bound, p.gamma1, 1 - p.gamma1)


def z_edge(sig: bytes, p: MldsaParams, rng: RandPool) -> bytes | None:
    """Set one z coefficient to a norm-bound edge (BitPack, alg. 17)."""
    i = rng.randint(0, p.l * N - 1)
    z = cast(int, rng.choice(_z_edges(p)))
    if _z_get(sig, p, i) == z:
        return None

    # Rewrite the bytes spanning the field: one int, no per-bit loop.
    pos = i * p.z_bits
    lo = p.ctilde + pos // 8
    hi = p.ctilde + (pos + p.z_bits + 7) // 8
    shift = pos % 8
    mask = ((1 << p.z_bits) - 1) << shift
    word = int.from_bytes(sig[lo:hi], "little") & ~mask | (p.gamma1 - z) << shift
    return sig[:lo] + word.to_bytes(hi - lo, "little") + sig[hi:]


def hint_disorder(sig: bytes, p: MldsaParams, rng: RandPool) -> bytes | None:
    """Swap or duplicate adjacent indices inside one row.

    Example: row (1, 5) -> (5, 1) or (1, 1).
    """
    off = len(sig) - p.hint_bytes
    pairs = [j for row in _rows(sig[off:], p) for j in row[:-1]]
    if not pairs:
        return None

    j = cast(int, rng.choice(pairs))
    a, b = sig[off + j], sig[off + j + 1]
    pair = bytes((b, a)) if rng.randint(0, 1) == 0 else bytes((a, a))
    if pair == bytes((a, b)):
        return None
    return sig[: off + j] + pair + sig[off + j + 2 :]


def hint_pad(sig: bytes, p: MldsaParams, rng: RandPool) -> bytes | None:
    """Write a nonzero byte into the zero padding after the last index."""
    off = len(sig) - p.hint_bytes
    rows = _rows(sig[off:], p)
    used = max((r.stop for r in rows), default=0)
    slots = tuple(range(used, p.omega))
    if not slots:
        return None

    pos = off + cast(int, rng.choice(slots))
    return sig[:pos] + bytes((rng.randint(1, 0xFF),)) + sig[pos + 1 :]


def hint_end(sig: bytes, p: MldsaParams, rng: RandPool) -> bytes | None:
    """Set one row end to an edge: 0, omega, omega + 1, 0xff, or below the previous end."""
    ends = len(sig) - p.k
    i = rng.randint(0, p.k - 1)
    cur = sig[ends + i]

    edges = [0, p.omega, p.omega + 1, 0xFF]
    prev = sig[ends + i - 1] if i else 0
    if prev > 0:
        edges.append(prev - 1)  # decreasing ends
    cands = tuple(e for e in dict.fromkeys(edges) if e != cur)

    pos = ends + i
    return sig[:pos] + bytes((cast(int, rng.choice(cands)),)) + sig[pos + 1 :]


_Mode = Callable[[bytes, MldsaParams, RandPool], bytes | None]
_MODES: tuple[_Mode, ...] = (z_edge, hint_disorder, hint_pad, hint_end)


def mldsa_sig_mutate(data: bytes, rng: RandPool) -> bytes | None:
    """Edit one decode-checked field of the signature at the tail of *data*.

    Length-preserving. Returns None when *data* cannot hold a signature or
    the drawn mode declines.
    """
    p = _pick(data)
    if p is None:
        return None

    head = len(data) - p.sig_bytes
    out = cast(_Mode, rng.choice(_MODES))(data[head:], p, rng)
    if out is None:
        return None
    return data[:head] + out
