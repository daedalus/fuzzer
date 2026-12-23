"""Impossible differential cryptanalysis lab and certificate oracle.

A differential ``alpha -> beta`` over ``r`` rounds of a block cipher ``E_r`` is
*impossible* when

    for all x:  E_r(x) ^ E_r(x ^ alpha) != beta

The miss-in-the-middle construction (Biham, Biryukov, Shamir, FSE 1999) splits
the rounds at a middle state: propagate ``alpha`` forward ``r1`` rounds and
``beta`` backward ``r2`` rounds. If the two reachable difference sets are
disjoint, no middle state can join them and the differential is impossible.

Propagation rules for an SPN round ``Mix(S(state)) ^ round_key``:

* S-box: input diff 0 -> {0}; input diff d != 0 -> DDT support(d), a subset of
  the nonzero differences because the S-box is a bijection.
* Linear layer: exact GF(2)-linear map on difference values.
* Round key: cancels in a difference.

Exact sets are sound: if the (possibly over-approximated) sets are disjoint,
the real sets are too. Overlapping sets only mean "no contradiction found".

Built-in toy cipher (``ToySPN``): 16-bit block, four 4-bit words, the PRESENT
4-bit S-box, cyclic diffusion ``y_i = x_i ^ x_{i+1} ^ x_{i+2}`` (i mod 4) and
round key ``rotl_nibbles(master_key, r)``. Four rounds are enough for a real
key-recovery attack: a two-round impossible differential with one outer round on
each side, recovered by filtering chosen-plaintext pairs over the full
chosen-plaintext codebook.

The same constants are implemented in ``targets/idiff_read.c`` so the oracle
target and this module agree bit for bit.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from numpy.typing import NDArray

U16Array = NDArray[np.uint16]
U32Array = NDArray[np.uint32]

TOY_WORD_BITS = 4
TOY_WORDS = 4
TOY_BLOCK_BITS = TOY_WORD_BITS * TOY_WORDS
TOY_BLOCK_SIZE = 1 << TOY_BLOCK_BITS
TOY_KEY_BITS = 16
TOY_KEY_MASK = (1 << TOY_KEY_BITS) - 1
TOY_ROUNDS = 4
DEFAULT_MAX_DIFFS = 1 << 16

# PRESENT 4-bit S-box (Bogdanov et al., CHES 2007).
TOY_SBOX: tuple[int, ...] = (
    0xC,
    0x5,
    0x6,
    0xB,
    0x9,
    0x0,
    0xA,
    0xD,
    0x3,
    0xE,
    0xF,
    0x8,
    0x4,
    0x7,
    0x1,
    0x2,
)

# The middle two rounds of the four-round cipher. alpha is the difference after
# round 0 (reachable from plaintext difference 0x0001); beta is the difference
# before round 3. These four pairs are used by the C certificate oracle.
ATTACK_PLAINTEXT_DIFF = 0x0001
ATTACK_ALPHA = 0x9909
ATTACK_BETAS: tuple[int, ...] = (0x0001, 0x0010, 0x0100, 0x1000)


class DifferenceSetOverflow(RuntimeError):
    """An exact difference set grew past the caller's cap."""


class AttackFailed(RuntimeError):
    """The key-recovery filter did not produce a unique, verified key."""


# ---- word and state primitives ----


def split_words(value: int) -> tuple[int, ...]:
    """Split a 16-bit state into its four nibbles, least significant first."""
    return tuple((value >> (TOY_WORD_BITS * i)) & 0xF for i in range(TOY_WORDS))


def join_words(words: Sequence[int]) -> int:
    """Pack four nibbles into a 16-bit state."""
    value = 0
    for i, word in enumerate(words):
        value |= (word & 0xF) << (TOY_WORD_BITS * i)
    return value


def mix_words(x: Sequence[int]) -> tuple[int, ...]:
    """Cyclic diffusion: ``y_i = x_i ^ x_{i+1} ^ x_{i+2}`` (indices mod 4)."""
    return tuple(x[i] ^ x[(i + 1) % 4] ^ x[(i + 2) % 4] for i in range(TOY_WORDS))


def inv_mix_words(y: Sequence[int]) -> tuple[int, ...]:
    """Inverse of :func:`mix_words`."""
    total = y[0] ^ y[1] ^ y[2] ^ y[3]
    x = [0] * TOY_WORDS
    for i in range(TOY_WORDS):
        x[(i + 3) % TOY_WORDS] = total ^ y[i]
    return tuple(x)


def invert_sbox(sbox: Sequence[int]) -> tuple[int, ...]:
    """Inverse permutation of a bijective S-box."""
    inv = [0] * len(sbox)
    for value, mapped in enumerate(sbox):
        inv[mapped] = value
    return tuple(inv)


def ddt_support(sbox: Sequence[int]) -> tuple[int, ...]:
    """Input difference -> bitmask of output differences with DDT > 0."""
    size = len(sbox)
    out = [0] * size
    out[0] = 1  # zero input difference only gives zero output difference
    for x in range(size):
        for delta in range(1, size):
            out[delta] |= 1 << (sbox[x] ^ sbox[x ^ delta])
    return tuple(out)


def single_word_diffs() -> tuple[int, ...]:
    """Every nonzero difference active in exactly one word (60 states)."""
    return tuple(
        value << (TOY_WORD_BITS * pos)
        for pos in range(TOY_WORDS)
        for value in range(1, 1 << TOY_WORD_BITS)
    )


def rotl_nibbles(value: int, shift: int) -> int:
    """Rotate the four nibbles of a 16-bit key left by ``shift`` words."""
    shift %= TOY_WORDS
    value &= TOY_KEY_MASK
    if shift == 0:
        return value
    bits = TOY_WORD_BITS * shift
    return ((value << bits) | (value >> (TOY_KEY_BITS - bits))) & TOY_KEY_MASK


def rotr_nibbles(value: int, shift: int) -> int:
    """Inverse of :func:`rotl_nibbles`."""
    return rotl_nibbles(value, -shift)


# ---- cached lookup tables (lazy, so importing the module stays cheap) ----


@lru_cache(maxsize=1)
def _sbox_table() -> tuple[int, ...]:
    return tuple(
        join_words(tuple(TOY_SBOX[w] for w in split_words(value)))
        for value in range(TOY_BLOCK_SIZE)
    )


@lru_cache(maxsize=1)
def _inv_sbox_table() -> tuple[int, ...]:
    inv = invert_sbox(TOY_SBOX)
    return tuple(
        join_words(tuple(inv[w] for w in split_words(value))) for value in range(TOY_BLOCK_SIZE)
    )


@lru_cache(maxsize=1)
def _mix_table() -> tuple[int, ...]:
    return tuple(join_words(mix_words(split_words(value))) for value in range(TOY_BLOCK_SIZE))


@lru_cache(maxsize=1)
def _inv_mix_table() -> tuple[int, ...]:
    return tuple(join_words(inv_mix_words(split_words(value))) for value in range(TOY_BLOCK_SIZE))


@lru_cache(maxsize=1)
def _numpy_tables() -> tuple[U16Array, U16Array, U16Array, U16Array]:
    return (
        np.asarray(_sbox_table(), dtype=np.uint16),
        np.asarray(_mix_table(), dtype=np.uint16),
        np.asarray(_inv_sbox_table(), dtype=np.uint16),
        np.asarray(_inv_mix_table(), dtype=np.uint16),
    )


# ---- cipher ----


def round_keys(master_key: int, rounds: int = TOY_ROUNDS) -> tuple[int, ...]:
    """Round key ``r`` is ``rotl_nibbles(master_key, r)``."""
    return tuple(rotl_nibbles(master_key, r) for r in range(rounds))


def apply_round(state: int, round_key: int) -> int:
    """One SPN round: SubWords, Mix, AddRoundKey."""
    return _mix_table()[_sbox_table()[state]] ^ (round_key & TOY_KEY_MASK)


def encrypt_block(plaintext: int, master_key: int, rounds: int = TOY_ROUNDS) -> int:
    """Encrypt one 16-bit block."""
    state = plaintext & TOY_KEY_MASK
    for rk in round_keys(master_key, rounds):
        state = apply_round(state, rk)
    return state


def decrypt_block(ciphertext: int, master_key: int, rounds: int = TOY_ROUNDS) -> int:
    """Invert :func:`encrypt_block`."""
    state = ciphertext & TOY_KEY_MASK
    sbox_inv = _inv_sbox_table()
    mix_inv = _inv_mix_table()
    for rk in reversed(round_keys(master_key, rounds)):
        state = sbox_inv[mix_inv[state ^ rk]]
    return state


def _round_tables(master_key: int, rounds: int) -> tuple[list[int], ...]:
    """Per-round 65536-entry state tables for fast codebooks / witnesses."""
    sbox = _sbox_table()
    mix = _mix_table()
    return tuple(
        [mix[sbox[x]] ^ rk for x in range(TOY_BLOCK_SIZE)] for rk in round_keys(master_key, rounds)
    )


def _apply_tables(state: int, tables: Sequence[Sequence[int]]) -> int:
    for table in tables:
        state = table[state]
    return state


def build_codebook(master_key: int, rounds: int = TOY_ROUNDS) -> tuple[int, ...]:
    """Encrypt every plaintext under ``master_key``: the oracle's full data set."""
    tables = _round_tables(master_key, rounds)
    return tuple(_apply_tables(p, tables) for p in range(TOY_BLOCK_SIZE))


# ---- difference-set propagation ----


def _support_lists(sbox: Sequence[int]) -> tuple[list[list[int]], list[list[int]]]:
    support = ddt_support(sbox)
    size = len(sbox)
    outputs = [[v for v in range(size) if (support[d] >> v) & 1] for d in range(size)]
    inputs = [[d for d in range(size) if (support[d] >> v) & 1] for v in range(size)]
    return outputs, inputs


def forward_diffs(
    diffs: Iterable[int],
    rounds: int,
    sbox: Sequence[int] = TOY_SBOX,
    max_diffs: int = DEFAULT_MAX_DIFFS,
) -> frozenset[int]:
    """Exact set of differences reachable in ``rounds`` forward rounds."""
    outputs, _ = _support_lists(sbox)
    cur = frozenset(diffs)
    for _ in range(rounds):
        nxt: set[int] = set()
        for state in cur:
            options = [outputs[w] for w in split_words(state)]
            for out in product(*options):
                nxt.add(join_words(mix_words(out)))
                if len(nxt) > max_diffs:
                    raise DifferenceSetOverflow(f"forward set exceeds {max_diffs}")
        cur = frozenset(nxt)
    return cur


def backward_diffs(
    diffs: Iterable[int],
    rounds: int,
    sbox: Sequence[int] = TOY_SBOX,
    max_diffs: int = DEFAULT_MAX_DIFFS,
) -> frozenset[int]:
    """Exact set of differences that can reach ``diffs`` in ``rounds`` rounds."""
    _, inputs = _support_lists(sbox)
    cur = frozenset(diffs)
    for _ in range(rounds):
        nxt: set[int] = set()
        for state in cur:
            before_sbox = inv_mix_words(split_words(state))
            options = [inputs[w] for w in before_sbox]
            for out in product(*options):
                nxt.add(join_words(out))
                if len(nxt) > max_diffs:
                    raise DifferenceSetOverflow(f"backward set exceeds {max_diffs}")
        cur = frozenset(nxt)
    return cur


@dataclass(frozen=True)
class ImpossibleDifferential:
    """A differential proven impossible by disjoint miss-in-the-middle sets."""

    alpha: int
    beta: int
    r1: int
    r2: int
    forward_size: int
    backward_size: int

    @property
    def rounds(self) -> int:
        return self.r1 + self.r2


def search_impossible(
    rounds: int = 2,
    alphas: Iterable[int] | None = None,
    betas: Iterable[int] | None = None,
    sbox: Sequence[int] = TOY_SBOX,
    max_diffs: int = DEFAULT_MAX_DIFFS,
) -> list[ImpossibleDifferential]:
    """Find all ``(alpha, beta)`` pairs with disjoint mid-state reachable sets.

    Default boundary candidates are the 60 single-active-word differences.
    Over-approximation is sound for proving impossibility; a candidate whose
    exact set exceeds ``max_diffs`` is skipped, never reported impossible.
    """
    if rounds < 2:
        return []
    alpha_list = tuple(single_word_diffs() if alphas is None else alphas)
    beta_list = tuple(single_word_diffs() if betas is None else betas)
    results: list[ImpossibleDifferential] = []

    for r1 in range(1, rounds):
        r2 = rounds - r1
        fwd: dict[int, frozenset[int] | None] = {}
        bwd: dict[int, frozenset[int] | None] = {}

        for alpha in alpha_list:
            try:
                fwd[alpha] = forward_diffs({alpha}, r1, sbox, max_diffs)
            except DifferenceSetOverflow:
                fwd[alpha] = None
        for beta in beta_list:
            try:
                bwd[beta] = backward_diffs({beta}, r2, sbox, max_diffs)
            except DifferenceSetOverflow:
                bwd[beta] = None

        for alpha, fset in fwd.items():
            if fset is None:
                continue
            for beta, bset in bwd.items():
                if bset is None or not fset.isdisjoint(bset):
                    continue
                results.append(
                    ImpossibleDifferential(
                        alpha=alpha,
                        beta=beta,
                        r1=r1,
                        r2=r2,
                        forward_size=len(fset),
                        backward_size=len(bset),
                    )
                )
    return results


# ---- independent exhaustive oracle ----


def find_witness(
    rounds: int,
    master_key: int,
    plaintext_diff: int,
    alpha: int,
    beta: int,
    r_before: int,
    r_mid: int,
) -> tuple[int, int] | None:
    """Exhaustively look for a pair satisfying the claimed differential.

    ``alpha`` is checked at the state after ``r_before`` rounds, ``beta`` at the
    state after ``r_before + r_mid`` rounds. Returns ``(P, P ^ plaintext_diff)``
    for the first violating plaintext, or ``None`` when the differential is
    impossible for every plaintext under ``master_key``.
    """
    if plaintext_diff == 0:
        raise ValueError("plaintext_diff must be nonzero")
    if r_before < 0 or r_mid < 1 or r_before + r_mid > rounds:
        raise ValueError("need 0 <= r_before and 1 <= r_mid and r_before + r_mid <= rounds")

    tables = _round_tables(master_key, rounds)
    end = r_before + r_mid
    for p in range(TOY_BLOCK_SIZE):
        p2 = p ^ plaintext_diff
        if p > p2:
            continue
        s0 = p
        s1 = p2
        diff_before = plaintext_diff if r_before == 0 else None
        diff_mid = None
        for r in range(end):
            s0 = tables[r][s0]
            s1 = tables[r][s1]
            if r + 1 == r_before:
                diff_before = s0 ^ s1
            if r + 1 == end:
                diff_mid = s0 ^ s1
        if diff_before == alpha and diff_mid == beta:
            return p, p2
    return None


# ---- key-recovery attack ----


@dataclass(frozen=True)
class AttackResult:
    """Recovered key material from :func:`attack_key`."""

    master_key: int
    round_key: int
    candidates: tuple[tuple[int, ...], ...]
    pairs_checked: int
    differentials: int


@lru_cache(maxsize=4)
def _attack_differentials(rounds: int) -> dict[int, frozenset[int]]:
    """Map middle-input diff alpha -> impossible single-active middle-output betas."""
    if rounds < 3:
        raise ValueError("the attack needs at least 3 rounds")
    r_mid = rounds - 2  # one outer round on each side
    r1 = r_mid // 2
    r2 = r_mid - r1
    singles = single_word_diffs()

    alphas: set[int] = set()
    for gamma in singles:
        alphas.update(forward_diffs({gamma}, 1))

    fwd: dict[int, frozenset[int] | None] = {}
    for alpha in sorted(alphas):
        try:
            fwd[alpha] = forward_diffs({alpha}, r1)
        except DifferenceSetOverflow:
            fwd[alpha] = None
    bwd: dict[int, frozenset[int] | None] = {}
    for beta in singles:
        try:
            bwd[beta] = backward_diffs({beta}, r2)
        except DifferenceSetOverflow:
            bwd[beta] = None

    impossible: dict[int, frozenset[int]] = {}
    for alpha, fset in fwd.items():
        if fset is None:
            continue
        betas = {beta for beta, bset in bwd.items() if bset is not None and fset.isdisjoint(bset)}
        if betas:
            impossible[alpha] = frozenset(betas)
    return impossible


def _active_word(value: int) -> int:
    for i in range(TOY_WORDS):
        if (value >> (TOY_WORD_BITS * i)) & 0xF:
            return i
    raise ValueError(f"zero difference has no active word: {value:#06x}")


def _selected_pairs(
    enc: U16Array,
    imix_np: U16Array,
    allp: U32Array,
    gamma: int,
) -> tuple[U32Array, U32Array, U16Array, U16Array, U16Array, int]:
    """Unordered plaintext pairs for one single-active gamma that can hit a beta.

    Returns ``(p, p2, u, v, diff, pairs_checked)`` where ``u``/``v`` are the
    InvMix of the ciphertexts and ``diff = u ^ v`` has exactly one active word.
    """
    pos = _active_word(gamma)
    shift = TOY_WORD_BITS * pos
    gv = (gamma >> shift) & 0xF
    nibble = (allp >> shift) & 0xF
    p = allp[nibble < (nibble ^ gv)]
    p2 = p ^ gamma
    u = imix_np[enc[p]]
    v = imix_np[enc[p2]]
    diff = u ^ v

    nonzero = ((diff & 0xF) != 0).astype(np.uint8)
    for i in range(1, TOY_WORDS):
        nonzero += ((diff >> (TOY_WORD_BITS * i)) & 0xF) != 0
    selected = nonzero == 1
    return (
        p[selected],
        p2[selected],
        u[selected],
        v[selected],
        diff[selected],
        int(p.size),
    )


def _falsify_pair(
    u: int,
    v: int,
    pos: int,
    betas: frozenset[int],
    invs_np: U16Array,
    falsified: list[set[int]],
) -> None:
    """Record every effective key nibble that would make this pair satisfy the ID."""
    uj = (u >> (TOY_WORD_BITS * pos)) & 0xF
    vj = (v >> (TOY_WORD_BITS * pos)) & 0xF
    for guess in range(1 << TOY_WORD_BITS):
        out = int(invs_np[uj ^ guess]) ^ int(invs_np[vj ^ guess])
        if out and (out << (TOY_WORD_BITS * pos)) in betas:
            falsified[pos].add(guess)


def _scan_gamma(
    enc: U16Array,
    gamma: int,
    impossible: dict[int, frozenset[int]],
    tables: tuple[U16Array, U16Array, U16Array, U16Array],
    allp: U32Array,
    falsified: list[set[int]],
) -> int:
    """Process one single-active plaintext difference, return pairs checked."""
    sbox_np, mix_np, invs_np, imix_np = tables
    p, p2, u, v, diff, pairs = _selected_pairs(enc, imix_np, allp, gamma)
    for j in range(diff.shape[0]):
        # Difference after round 0 (round key cancels in a difference).
        diff_in = int(mix_np[sbox_np[p[j]]] ^ mix_np[sbox_np[p2[j]]])
        betas = impossible.get(diff_in)
        if not betas:
            continue
        pos = _active_word(int(diff[j]))
        _falsify_pair(int(u[j]), int(v[j]), pos, betas, invs_np, falsified)
    return pairs


def _recover_key(candidates: tuple[tuple[int, ...], ...], rounds: int) -> tuple[int, int]:
    """Rebuild (master_key, last_round_key) from unique effective key nibbles."""
    if any(len(cand) != 1 for cand in candidates):
        raise AttackFailed(f"key nibble not unique: {candidates}")
    inv_round_key = join_words(tuple(cand[0] for cand in candidates))
    round_key = _mix_table()[inv_round_key]
    return rotr_nibbles(round_key, rounds - 1), round_key


def attack_key(codebook: Sequence[int], rounds: int = TOY_ROUNDS) -> AttackResult:
    """Recover the master key from a full chosen-plaintext codebook.

    For every single-active-word plaintext difference and every pair, the
    pair is kept when one round later its difference is an ``alpha`` of an
    impossible differential and, one round before the end, all words but one
    already agree. Each kept pair falsifies the effective last-round key
    nibble(s) for which the full impossible differential would hold. The
    correct key is never falsified, so a unique surviving nibble per position
    reconstructs ``InvMix(last_round_key)``, hence the last round key and the
    master key. The recovered key is finally replay-checked against the whole
    codebook; a mismatch raises :class:`AttackFailed`.
    """
    if len(codebook) != TOY_BLOCK_SIZE:
        raise ValueError(f"codebook must have {TOY_BLOCK_SIZE} entries")
    if rounds < 3:
        raise ValueError("the attack needs at least 3 rounds")

    impossible = _attack_differentials(rounds)
    if not impossible:
        raise AttackFailed("no impossible differential for the middle rounds")

    tables = _numpy_tables()
    enc = np.asarray(codebook, dtype=np.uint16)
    allp = np.arange(TOY_BLOCK_SIZE, dtype=np.uint32)
    falsified: list[set[int]] = [set() for _ in range(TOY_WORDS)]
    pairs_checked = 0
    wrong_per_word = (1 << TOY_WORD_BITS) - 1

    for gamma in single_word_diffs():
        pairs_checked += _scan_gamma(enc, gamma, impossible, tables, allp, falsified)
        if all(len(bad) == wrong_per_word for bad in falsified):
            break

    candidates = tuple(
        tuple(k for k in range(1 << TOY_WORD_BITS) if k not in falsified[i])
        for i in range(TOY_WORDS)
    )
    master_key, round_key = _recover_key(candidates, rounds)

    verify_tables = _round_tables(master_key, rounds)
    if any(_apply_tables(p, verify_tables) != codebook[p] for p in range(TOY_BLOCK_SIZE)):
        raise AttackFailed(f"recovered key {master_key:#06x} does not match the codebook")

    return AttackResult(
        master_key=master_key,
        round_key=round_key,
        candidates=candidates,
        pairs_checked=pairs_checked,
        differentials=sum(len(betas) for betas in impossible.values()),
    )
