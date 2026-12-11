"""Hidden linear work in loops, found by quadfix and rewritten to one pass.

- ``CorpusManager._set_aside``: ``unique.remove(seed)`` per set-aside seed,
  corpus^2 bytes compares.
- ``png._place_chunks``: ``sum(by_type.values(), [])`` rebuilt per chunk.
- ``root_cause._quadfix_filter_notin``: list fallback dropped (ints hash).
- ``hash_len_ext._first_primes``: trial division, now a sieve (``quadfix --run``).

Each oracle is the code it replaced, copied verbatim, run on the same inputs;
the oracle is first run against itself (Hard Rule 46).
"""

import random
import tempfile
from pathlib import Path

import pytest

from fuzzer_tool.core.mutations.hash_len_ext import _first_primes
from fuzzer_tool.core.mutations.png import PngChunk, _place_chunks
from fuzzer_tool.core.root_cause import _quadfix_filter_notin
from fuzzer_tool.services.corpus_manager import CorpusManager
from tests.test_corpus_minimization import MockFuzzer

SEEDS = range(30)

# --- oracles: the code this change replaced ----------------------------------


def _old_set_aside(cm, unique):
    f = cm.f
    irreplaceable_seeds = []
    if f.irreplaceable_hashes:
        for seed in unique[:]:
            if cm.seed_key(seed) in f.irreplaceable_hashes:
                irreplaceable_seeds.append(seed)
                unique.remove(seed)
    fresh_seeds = []
    for seed in unique[:]:
        meta = f.seed_meta.get(seed)
        if meta and meta["fuzz_count"] == 0:
            fresh_seeds.append(seed)
            unique.remove(seed)
    return irreplaceable_seeds, fresh_seeds


def _old_place_chunks(chunks, new_order):
    by_type = {}
    for c in chunks:
        by_type.setdefault(c.chunk_type, []).append(c)
    reordered = []
    for tile_name in new_order:
        if tile_name is None:
            continue
        pool = by_type.get(tile_name, [])
        if pool:
            reordered.append(pool.pop(0))
    placed = {c for c in chunks if c not in sum(by_type.values(), [])}
    reordered.extend(c for c in chunks if c not in placed)
    return reordered


def _old_filter_notin(xs, ys):
    ys = list(ys)
    return [x for x in xs if x not in ys]


def _old_first_primes(count):
    primes = []
    n = 2
    while len(primes) < count:
        if all(n % p for p in primes if p * p <= n):
            primes.append(n)
        n += 1
    return primes


# --- fixtures ----------------------------------------------------------------


def _corpus_case(rng_seed: int, n: int = 80):
    """*unique* with equal-content twins, irreplaceable hashes and fresh metas."""
    rng = random.Random(rng_seed)
    f = MockFuzzer(Path(tempfile.mkdtemp()))
    base = [f"s{rng_seed}_{i}".encode() * rng.randrange(1, 4) for i in range(n)]
    unique = list(base)
    for _ in range(n // 8):  # equal bytes, distinct objects
        unique.insert(rng.randrange(len(unique) + 1), bytes(bytearray(rng.choice(base))))
    cm = CorpusManager(f)
    f.irreplaceable_hashes = {cm.seed_key(s) for s in base if rng.random() < 0.2}
    f.seed_meta = {s: {"fuzz_count": rng.choice((0, 0, 1, 7))} for s in base if rng.random() < 0.8}
    return cm, unique


_TYPES = (b"IHDR", b"PLTE", b"IDAT", b"tEXt", b"IEND")


def _png_case(rng_seed: int):
    rng = random.Random(rng_seed)
    chunks = [PngChunk(rng.choice(_TYPES), bytes([i])) for i in range(rng.randrange(0, 40))]
    order = [rng.choice((*_TYPES, None)) for _ in range(rng.randrange(0, 40))]
    return chunks, order


# --- control: oracle against itself -----------------------------------------


@pytest.mark.parametrize("rng_seed", SEEDS)
def test_control_oracles_match_themselves(rng_seed):
    cm_a, u_a = _corpus_case(rng_seed)
    cm_b, u_b = _corpus_case(rng_seed)
    assert _old_set_aside(cm_a, u_a) == _old_set_aside(cm_b, u_b) and u_a == u_b

    chunks, order = _png_case(rng_seed)
    assert _old_place_chunks(chunks, order) == _old_place_chunks(chunks, order)


# --- equivalence -------------------------------------------------------------


@pytest.mark.parametrize("rng_seed", SEEDS)
def test_set_aside_matches_list_oracle(rng_seed):
    cm_old, u_old = _corpus_case(rng_seed)
    cm_new, u_new = _corpus_case(rng_seed)
    assert cm_new._set_aside(u_new) == _old_set_aside(cm_old, u_old)
    assert u_new == u_old


def test_set_aside_keeps_list_identity():
    """Callers hold *unique*: it must shrink in place, not be rebound."""
    cm, unique = _corpus_case(0)
    alias = unique
    cm._set_aside(unique)
    assert alias is unique and len(unique) < len(_corpus_case(0)[1])


def test_set_aside_empty():
    cm, _ = _corpus_case(0)
    unique: list[bytes] = []
    assert cm._set_aside(unique) == ([], []) and unique == []


@pytest.mark.parametrize("rng_seed", SEEDS)
def test_place_chunks_matches_sum_oracle(rng_seed):
    chunks, order = _png_case(rng_seed)
    assert _place_chunks(chunks, order) == _old_place_chunks(chunks, order)


def test_place_chunks_identity_not_content():
    """Two equal-content chunks are distinct: both survive, in input order."""
    a, b = PngChunk(b"tEXt", b"x"), PngChunk(b"tEXt", b"x")
    out = _place_chunks([a, b], [])
    assert out[0] is a and out[1] is b


@pytest.mark.parametrize("rng_seed", SEEDS)
def test_filter_notin_matches_list_oracle(rng_seed):
    rng = random.Random(rng_seed)
    xs = [rng.randrange(20) for _ in range(rng.randrange(30))]
    ys = [rng.randrange(20) for _ in range(rng.randrange(30))]
    assert _quadfix_filter_notin(xs, ys) == _old_filter_notin(xs, ys)
    assert _quadfix_filter_notin(iter(xs), iter(ys)) == _old_filter_notin(xs, ys)


PRIME_COUNTS = range(-2, 400)


def test_control_first_primes_oracle():
    assert [_old_first_primes(c) for c in PRIME_COUNTS] == [
        _old_first_primes(c) for c in PRIME_COUNTS
    ]


def test_first_primes_matches_trial_division():
    for count in PRIME_COUNTS:
        assert _first_primes(count) == _old_first_primes(count), count


def test_first_primes_rosser_bound_needed():
    """Falsification: a sieve to n ln n (no ln ln n term) runs short, and the oracle sees it."""
    import math

    count = 50
    limit = int(count * math.log(count))
    short = [p for p in range(2, limit + 1) if all(p % q for q in range(2, math.isqrt(p) + 1))]
    assert short[:count] != _old_first_primes(count)


def test_first_primes_edges():
    assert _first_primes(-1) == [] and _first_primes(0) == []
    assert _first_primes(1) == [2] and _first_primes(5) == [2, 3, 5, 7, 11]
    assert _first_primes(6) == [2, 3, 5, 7, 11, 13]
