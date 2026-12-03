"""find_nearest_corpus scanned only corpus[:100], the oldest seeds.

A crash mutated from a later seed was attributed to the wrong parent, and
crash_explain / root_cause then diffed against that wrong baseline.
"""

from fuzzer_tool.core.crash_metadata import find_nearest_corpus
from fuzzer_tool.core.rand_pool import RandPool

_WINDOW = 100  # the old hardcoded scan limit


def test_regression_nearest_corpus_beyond_window():
    rng = RandPool(seed=17)
    corpus = [rng.randbytes(128) for _ in range(_WINDOW + 50)]
    parent = _WINDOW + 30
    crash = bytearray(corpus[parent])
    crash[10] ^= 0xFF

    label, sim, diffs, _ = find_nearest_corpus(bytes(crash), corpus)

    assert label == f"seed_{parent}"
    assert diffs == [10]
    assert sim > 0.9


def test_regression_nearest_corpus_explicit_cap_kept():
    """An explicit max_check still caps the scan (CLI back-compat)."""
    rng = RandPool(seed=18)
    corpus = [rng.randbytes(64) for _ in range(40)]
    label, _sim, _diffs, _ = find_nearest_corpus(corpus[30], corpus, max_check=10)
    assert int(label.rsplit("_", 1)[1]) < 10


def test_regression_nearest_corpus_reuses_empty_index():
    """An empty SketchIndex is falsy (__len__ == 0); it must still be the one used."""
    from fuzzer_tool.core.byte_sketch import SketchIndex

    index = SketchIndex()
    corpus = [b"seed-one", b"seed-two"]
    find_nearest_corpus(b"seed-two", corpus, index=index)
    assert len(index) == len(corpus)
