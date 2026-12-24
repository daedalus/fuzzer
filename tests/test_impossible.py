"""core/impossible.py: miss-in-the-middle pruning and the candidate sieve."""

from dataclasses import dataclass

import pytest

from fuzzer_tool.core.impossible import (
    SIEVE_MAX,
    CandidateSieve,
    Cause,
    disproved,
    doomed,
    locate,
)

# Input: magic "MAGI" at 0, a field "FLD1" at 8.
SEED = b"MAGI\x00\x00\x00\x00FLD1\x00\x00"
PIN = (b"MAGI", b"MAGI", 0)  # header check passed: pins 0..3
EQ = 0
LT = -1


@dataclass
class _Taint:
    start: int
    end: int  # inclusive, as colorization.TaintRegion


# ── locate ───────────────────────────────────────────────────────────


def test_locate_unique():
    assert locate(SEED, b"FLD1") == SEED.index(b"FLD1")


def test_locate_ambiguous_is_unknown():
    """Adversarial: a repeated (or self-overlapping) operand has no single offset."""
    assert locate(b"ABxxAB", b"AB") == -1
    assert locate(b"AAAAA", b"AAAA") == -1
    assert locate(SEED, b"nope") == -1


# ── doomed (miss-in-the-middle) ──────────────────────────────────────


def test_patch_on_pinned_bytes_is_doomed():
    """Header passed equal, then a later compare wants the header rewritten."""
    target = (b"MAGI", b"MAGX", LT)
    matches = [(0, b"MAGI", b"MAGX")]
    assert doomed(SEED, SEED, [PIN, target], matches) == [0]


def test_patch_off_pinned_bytes_survives():
    """Falsification: the patch touches only bytes no earlier compare pinned."""
    target = (b"FLD1", b"FLD2", LT)
    matches = [(8, b"FLD1", b"FLD2")]
    assert doomed(SEED, SEED, [PIN, target], matches) == []


def test_pin_after_target_does_not_doom():
    """Falsification: order matters; a pin set after the target cannot block it."""
    target = (b"MAGI", b"MAGX", LT)
    matches = [(0, b"MAGI", b"MAGX")]
    assert doomed(SEED, SEED, [target, PIN], matches) == []


def test_unchanged_pinned_byte_does_not_doom():
    """The patch keeps the pinned bytes it overlaps: no contradiction."""
    seed = b"ABCD\x00\x00"
    pin = (b"AB", b"AB", EQ)
    target = (b"ABCD", b"ABZZ", LT)
    assert doomed(seed, seed, [pin, target], [(0, b"ABCD", b"ABZZ")]) == []


def test_reversed_pair_orientation_matches():
    """The swapped redqueen pass stores (op_b, op_a); the compare is the same."""
    target = (b"MAGX", b"MAGI", LT)
    matches = [(0, b"MAGI", b"MAGX")]
    assert doomed(SEED, SEED, [PIN, target], matches) == [0]


def test_ambiguous_pin_is_ignored():
    """Adversarial: a pin operand found twice cannot be placed, so pins nothing."""
    seed = b"MAGI\x00MAGI\x00"
    target = (b"MAGI", b"MAGX", LT)
    assert doomed(seed, seed, [PIN, target], [(0, b"MAGI", b"MAGX")]) == []


def test_one_byte_pin_is_ignored():
    """Adversarial: one-byte operands recur by chance; they pin nothing."""
    seed = b"Q\x00\x00\x00"
    pin = (b"Q", b"Q", EQ)
    target = (b"Q\x00", b"R\x00", LT)
    assert doomed(seed, seed, [pin, target], [(0, b"Q\x00", b"R\x00")]) == []


def test_pin_inside_taint_is_ignored():
    """A pin in bytes colorization proved unread is a coincidence."""
    target = (b"MAGI", b"MAGX", LT)
    matches = [(0, b"MAGI", b"MAGX")]
    assert doomed(SEED, SEED, [PIN, target], matches, [_Taint(0, 3)]) == []


def test_pin_absent_from_parent_is_ignored():
    """The run diverged from the parent at the pin: no verdict for the parent."""
    run = SEED
    parent = b"MAGZ" + SEED[4:]
    target = (b"FLD1", b"FLD2", LT)
    pin = (b"MAGI", b"MAGI", EQ)
    # Patch rewrites byte 3 of the parent (Z -> X); the run pinned it as I.
    assert doomed(run, parent, [pin, target], [(0, b"MAGZ", b"MAGX")]) == []


def test_stale_match_gets_no_verdict():
    """Adversarial: a match whose needle no longer sits at its offset is skipped."""
    target = (b"MAGI", b"MAGX", LT)
    assert doomed(SEED, SEED, [PIN, target], [(1, b"MAGI", b"MAGX")]) == []
    assert doomed(SEED, SEED, [PIN, target], [(99, b"MAGI", b"MAGX")]) == []


def test_match_without_compare_gets_no_verdict():
    """Falsification: no record of the pair in this run, nothing is proven."""
    assert doomed(SEED, SEED, [PIN], [(0, b"MAGI", b"MAGX")]) == []


def test_empty_inputs():
    assert doomed(b"", b"", [], []) == []
    assert doomed(SEED, SEED, [], [(0, b"MAGI", b"MAGX")]) == []


def test_patch_past_end_is_clipped():
    """Bytes past the input end are dropped, as _rq_overwrite drops them."""
    seed = b"\x00\x00MAGI"
    pin = (b"MAGI", b"MAGI", EQ)
    target = (b"MAGI", b"MAGIXX", LT)
    # Patch writes MAGI over itself, XX falls off: nothing pinned changes.
    assert doomed(seed, seed, [pin, target], [(2, b"MAGI", b"MAGIXX")]) == []


# ── disproved ────────────────────────────────────────────────────────


def test_applied_patch_still_unequal_is_disproved():
    """The mutant carried repl at the offset, yet the compare still saw needle."""
    mutated = SEED[:8] + b"FLD2" + SEED[12:]
    conds = [(b"FLD1", b"FLD2", LT)]
    assert disproved(SEED, mutated, conds, [(8, b"FLD1", b"FLD2")]) == [0]


def test_unapplied_patch_is_not_disproved():
    """Falsification: the mutant did not carry repl, so nothing was tested."""
    conds = [(b"FLD1", b"FLD2", LT)]
    assert disproved(SEED, SEED, conds, [(8, b"FLD1", b"FLD2")]) == []


def test_patch_that_moved_the_compare_is_not_disproved():
    """Falsification: the compare no longer saw the old pair: the patch fed it."""
    mutated = SEED[:8] + b"FLD2" + SEED[12:]
    conds = [(b"FLD2", b"FLD2", EQ)]
    assert disproved(SEED, mutated, conds, [(8, b"FLD1", b"FLD2")]) == []


def test_resized_mutant_is_not_disproved():
    """Adversarial: offsets shift when the length changes; no verdict."""
    mutated = b"\x00" + SEED[:8] + b"FLD2" + SEED[12:]
    conds = [(b"FLD1", b"FLD2", LT)]
    assert disproved(SEED, mutated, conds, [(9, b"FLD1", b"FLD2")]) == []


# ── CandidateSieve ───────────────────────────────────────────────────


def test_sieve_eliminates_per_seed():
    sieve = CandidateSieve(b"build")
    m = (8, b"FLD1", b"FLD2")
    assert sieve.allows("s1", m)
    sieve.eliminate("s1", m, Cause.DOOMED)
    assert not sieve.allows("s1", m)
    assert sieve.allows("s2", m)  # another seed may reach it
    assert sieve.stats[Cause.DOOMED.value] == 1


def test_sieve_is_bounded():
    """Adversarial: a flood of eliminations keeps at most the cap, oldest out."""
    sieve = CandidateSieve(b"build", cap=4)
    for i in range(10):
        sieve.eliminate("s", (i, b"AA", b"BB"), Cause.DISPROVED)
    assert len(sieve) == 4
    assert sieve.allows("s", (0, b"AA", b"BB"))
    assert not sieve.allows("s", (9, b"AA", b"BB"))


def test_sieve_default_cap():
    assert CandidateSieve(b"build")._cap == SIEVE_MAX


def test_sieve_state_roundtrip():
    sieve = CandidateSieve(b"build")
    m = (8, b"FLD1", b"FLD2")
    sieve.eliminate("s1", m, Cause.DISPROVED)
    other = CandidateSieve(b"build")
    other.load_state_dict(sieve.state_dict())
    assert not other.allows("s1", m)


def test_sieve_ignores_state_of_another_build():
    """A rebuilt target takes other paths; old eliminations do not carry."""
    sieve = CandidateSieve(b"old")
    m = (8, b"FLD1", b"FLD2")
    sieve.eliminate("s1", m, Cause.DOOMED)
    rebuilt = CandidateSieve(b"new")
    rebuilt.load_state_dict(sieve.state_dict())
    assert rebuilt.allows("s1", m)


@pytest.mark.parametrize("state", [{}, {"identity": b"build"}, {"identity": b"build", "keys": [1]}])
def test_sieve_tolerates_bad_state(state):
    """Adversarial: malformed persisted state loads as empty."""
    sieve = CandidateSieve(b"build")
    sieve.load_state_dict(state)
    assert len(sieve) == 0


# ── oracle: lazy, screened pins == every pin placed eagerly ──────────


def _eager(run, parent, conds, matches):
    """Reference: place every pin as it is met, no laziness, no screen."""
    pins = bytearray(len(parent))
    out = []
    first: dict = {}
    for k, (op_a, op_b, result) in enumerate(conds):
        first.setdefault((op_a, op_b), (k, bytes(pins)))
        first.setdefault((op_b, op_a), (k, bytes(pins)))
        n = len(op_a)
        off = locate(run, op_a) if result == 0 and op_a == op_b and n >= 2 else -1
        if off >= 0 and parent[off : off + n] == op_a:
            pins[off : off + n] = b"\x01" * n
    for i, (idx, needle, repl) in enumerate(matches):
        if (needle, repl) not in first or parent[idx : idx + len(needle)] != needle:
            continue
        snap = first[(needle, repl)][1]
        hit = [
            idx + j for j, b in enumerate(repl) if idx + j < len(parent) and parent[idx + j] != b
        ]
        if any(snap[o] for o in hit):
            out.append(i)
    return out


def _random_case(rng, size: int, ncond: int):
    data = rng.randbytes(size)
    conds = []
    for k in range(ncond):
        off = rng.randint(0, size - 9)
        op = data[off : off + rng.choice((2, 4, 8))]
        conds.append((op, op, 0) if k % 3 == 0 else (op, rng.randbytes(len(op)), -1))
    picks = [conds[rng.randint(0, ncond - 1)] for _ in range(20)]
    matches = [(data.find(a), a, b) for a, b, r in picks if r]
    return data, conds, matches


@pytest.mark.parametrize("size,ncond", [(64, 600), (4096, 3000)])
def test_matches_eager_reference(size, ncond):
    """Control first (Hard Rule 46): the reference agrees with itself."""
    from fuzzer_tool.core.rand_pool import RandPool

    rng = RandPool(seed=size + ncond)
    for _ in range(10):
        data, conds, matches = _random_case(rng, size, ncond)
        ref = _eager(data, data, conds, matches)
        assert ref == _eager(data, data, conds, matches)
        assert doomed(data, data, conds, matches) == ref
