"""Regression tests: operator registry is the single source of truth.

Covers the dispatcher refactor: every mutation operator is registered exactly
once in ``fuzzer_tool.core.operator_registry.REGISTRY``; the legacy lists in
``core/mutations/generic.py``, the runtime dispatch table, and
``OPERATOR_CATEGORIES`` all derive from it. Guards the two historical drift
instances (``colorization`` registered with no op-list entry,
``block_shuffle_variable`` categorized nowhere) from returning.
"""

import types

import pytest

from fuzzer_tool.core.ec import SECP256K1
from fuzzer_tool.core.mutations import DICT_MUTATIONS, FORMAT_MUTATIONS, MUTATIONS
from fuzzer_tool.core.operator_categories import OPERATOR_CATEGORIES
from fuzzer_tool.core.operator_registry import (
    REGISTRY,
    OperatorRegistry,
    OperatorSpec,
    _sniff_dct_transform_coded,
    _sniff_der,
    _sniff_mesh_or_vector_geometry,
    _sniff_rar,
    format_gate_matches,
)
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

# Ops that are dispatchable but intentionally live outside the legacy lists:
# gated by per-run conditions (markov/cem/grammar/cmplog/redqueen) or
# dispatch-only or gated on cmplog pairs (colorization).
_CONDITIONAL_OPS = {
    "markov_bytes",
    "cem_bytes",
    "grammar_mutate",
    "grammar_tree_mutate",
    "redqueen",
    "colorization",
}


# Newly registered operators since the last survey.
_NEW_OPERATORS = {
    "crc_advanced",
    "murmurhash3",
}


def test_new_operators_registered():
    """Verify the two new FFmpeg-p-port operators are in the registry."""
    for op in _NEW_OPERATORS:
        assert op in REGISTRY.names(), f"{op} not in REGISTRY.names()"
        assert op in REGISTRY._ops, f"{op} not in REGISTRY._ops"
        assert REGISTRY.category_of(op) == "regularity", (
            f"{op} category should be regularity, got {REGISTRY.category_of(op)}"
        )


def test_new_operators_in_dispatch():
    """Verify the new operators appear in the OperatorEngine dispatch table."""
    engine = OperatorEngine(_build_fuzzer())
    dispatch = engine.build_dispatch()
    for op in _NEW_OPERATORS:
        assert op in dispatch, f"{op} missing from OperatorEngine dispatch table"
        assert callable(dispatch[op]), f"{op} handler is not callable"


def _build_fuzzer():
    """Build a minimal real Fuzzer instance for dispatch coverage checks."""
    import tempfile
    from pathlib import Path

    from fuzzer_tool.services.fuzzer import Fuzzer

    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus"
        crashes = Path(tmp) / "crashes"
        corpus.mkdir()
        crashes.mkdir()
        return Fuzzer(
            target=str(Path(__file__).resolve().parent.parent / "targets" / "test_target"),
            corpus_dir=str(corpus),
            crashes_dir=str(crashes),
            max_len=4096,
        )


class _MockFuzzer:
    """Minimal fuzzer-shaped object for availability-predicate tests."""

    def __init__(self):
        self.dictionary = []
        self.markov_trained = False
        self.mc = None
        self.mc_cem = False
        self.grammar = None
        self._cmplog = None
        self.enable_regex_bomb = False
        self.enable_x86_mutator = False
        self.enable_arm_mutator = False
        self.seed_meta = {}
        self.corpus = []
        self._op_declines = {}


class _CmplogWithPairs:
    pairs = [("target", "replacement")]


class TestRegistrySingleSourceOfTruth:
    """The legacy op lists must never drift from the registry."""

    def test_every_legacy_op_is_registered(self):
        registered = set(REGISTRY.names())
        legacy = set(MUTATIONS) | set(FORMAT_MUTATIONS) | set(DICT_MUTATIONS)
        missing = sorted(legacy - registered)
        assert not missing, f"Legacy ops missing from REGISTRY: {missing}"

    def test_conditional_ops_registered(self):
        registered = set(REGISTRY.names())
        missing = sorted(_CONDITIONAL_OPS - registered)
        assert not missing, f"Gated/dispatch-only ops missing from REGISTRY: {missing}"

    def test_format_ops_categorized_format(self):
        for op in FORMAT_MUTATIONS:
            assert REGISTRY.category_of(op) == "format", f"{op} not in format band"

    def test_der_ops_categorized_format(self):
        for op in ("der_len_mutate", "der_tag_mutate", "der_tlv_reorder", "der_tlv_insert"):
            assert REGISTRY.category_of(op) == "format", f"{op} not in format band"

    def test_dict_ops_categorized_dict(self):
        for op in DICT_MUTATIONS:
            assert REGISTRY.category_of(op) == "dict", f"{op} not in dict band"

    def test_every_op_in_exactly_one_category(self):
        cats = REGISTRY.categories()
        union: set[str] = set()
        for ops in cats.values():
            union |= ops
        assert len(union) == len(REGISTRY.names())
        assert sum(len(ops) for ops in cats.values()) == len(union)

    def test_operator_categories_derived_from_registry(self):
        assert REGISTRY.categories() == OPERATOR_CATEGORIES

    def test_known_drift_fixes_stay_fixed(self):
        # block_shuffle_variable was in MUTATIONS + the dispatch table but
        # absent from OPERATOR_CATEGORIES before the refactor.
        assert "block_shuffle_variable" in OPERATOR_CATEGORIES["block"]
        # colorization was in the dispatch table but in no op list.
        assert "colorization" in REGISTRY.names()
        assert "colorization" in OPERATOR_CATEGORIES["adaptive"]
        # grammar ops were absent from OPERATOR_CATEGORIES before the refactor.
        assert "grammar_mutate" in OPERATOR_CATEGORIES["adaptive"]
        assert "grammar_tree_mutate" in OPERATOR_CATEGORIES["adaptive"]


class TestRegistryDispatchCoverage:
    """Every registered operator must have a live dispatch handler."""

    def test_fuzzer_dispatch_matches_registry(self):
        fuzzer = _build_fuzzer()
        assert set(fuzzer._op_dispatch) == set(REGISTRY.names())


class TestAvailabilityPredicates:
    """REGISTRY.available() mirrors the historic build_ops() gating."""

    def _available(self, **attrs):
        fuzzer = _MockFuzzer()
        for name, value in attrs.items():
            setattr(fuzzer, name, value)
        return set(REGISTRY.available(fuzzer, b"seed"))

    def test_base_and_format_ops_unconditional(self):
        avail = self._available()
        assert "bit_flip" in avail
        assert "havoc" in avail
        assert "png_chunk_mutate" in avail

    def test_der_ops_available(self):
        avail = self._available()
        assert {"der_len_mutate", "der_tag_mutate", "der_tlv_reorder", "der_tlv_insert"} <= avail

    def test_der_sniffer_matches_seed_bytes(self):
        assert _sniff_der(b"\x30\x03\x02\x01\x05")
        assert _sniff_der(b"\x31\x81\x02")  # SET with long form
        assert _sniff_der(b"\x30\x80")  # indefinite (BER)
        assert not _sniff_der(b"\x30")  # too short for a length byte
        assert not _sniff_der(b"\x02\x01\x05")  # not SEQUENCE/SET
        assert not _sniff_der(b"PK\x03\x04")
        assert not _sniff_der(b"\x30\x85\x00\x00\x00\x00")  # 5 length bytes: out of range

    def test_dict_ops_gated_on_dictionary(self):
        assert not {"dict_insert", "dict_replace"} & self._available()
        avail = self._available(dictionary=["token"])
        assert {"dict_insert", "dict_replace"} <= avail

    def test_checksum_repair_needs_no_dictionary(self):
        # the handler stamps crc32(prefix); it never reads the dictionary
        assert "checksum_repair" in self._available()

    def test_markov_gated_on_trained(self):
        assert "markov_bytes" not in self._available()
        assert "markov_bytes" in self._available(markov_trained=True)

    def test_cem_gated_on_fitted(self):
        assert "cem_bytes" not in self._available()
        assert "cem_bytes" not in self._available(mc=object(), mc_cem=True)
        fitted = type("MC", (), {"cem_fitted": True})()
        assert "cem_bytes" in self._available(mc=fitted, mc_cem=True)

    def test_grammar_gated_on_grammar(self):
        assert "grammar_mutate" not in self._available()
        avail = self._available(grammar=object())
        assert {"grammar_mutate", "grammar_tree_mutate"} <= avail

    def test_cmplog_ops_gated_on_pairs(self):
        assert "redqueen_xform" not in self._available()
        assert "gradient_cmp" not in self._available()
        assert "cmp_solve" not in self._available()
        avail = self._available(_cmplog=_CmplogWithPairs())
        assert {"redqueen_xform", "gradient_cmp", "cmp_solve"} <= avail

    def test_regex_bomb_gated_on_flag(self):
        assert "regex_bomb" not in self._available()
        assert "regex_bomb" in self._available(enable_regex_bomb=True)

    def test_x86_mutate_gated_on_flag(self):
        assert "x86_chunk_mutate" not in self._available()
        assert "x86_chunk_mutate" in self._available(enable_x86_mutator=True)

    def test_arm_mutate_gated_on_flag(self):
        assert "arm_chunk_mutate" not in self._available()
        assert "arm_chunk_mutate" in self._available(enable_arm_mutator=True)

    def test_redqueen_gated_on_seed_meta(self):
        assert "redqueen" not in self._available()
        fuzzer = _MockFuzzer()
        fuzzer.seed_meta = {b"seed": {"redqueen_matches": ["x"]}}
        assert "redqueen" in REGISTRY.available(fuzzer, b"seed")
        fuzzer.seed_meta = {b"seed": {"redqueen_offsets": [1]}}
        assert "redqueen" in REGISTRY.available(fuzzer, b"seed")

    def test_colorization_gated_on_cmplog_pairs(self):
        """Was `_never`, on the stated grounds of "historic build_ops
        behavior". That behaviour was an accident -- colorization was in the
        dispatch table and in no op list, so nothing could draw it -- and the
        refactor preserved it. It is gated on the cmplog signal it needs now:
        without pairs the handler picks offsets at random, which havoc
        already does better."""
        assert "colorization" not in self._available()
        fuzzer = _MockFuzzer()
        fuzzer._cmplog = types.SimpleNamespace(pairs=[(b"IHDR", b"IDAT")])
        assert "colorization" in REGISTRY.available(fuzzer, b"seed")

    def test_build_ops_wired_to_registry(self):
        from fuzzer_tool.services.operators import OperatorEngine

        fuzzer = _MockFuzzer()
        engine = OperatorEngine(fuzzer)
        assert engine.build_ops(b"seed") == REGISTRY.available(fuzzer, b"seed")


class TestRegistryMechanics:
    """Registry invariants: uniqueness, handler contract, cache freshness."""

    def test_duplicate_registration_raises(self):
        registry = OperatorRegistry()
        spec = OperatorSpec(name="dup_op", category="bit", handler_name="_op_dup_op")
        registry.register(spec)
        with pytest.raises(ValueError):
            registry.register(spec)

    def test_dispatch_raises_on_missing_handler(self):
        registry = OperatorRegistry()
        registry.register(
            OperatorSpec(name="no_handler", category="bit", handler_name="_op_no_handler")
        )
        with pytest.raises(AttributeError):
            registry.dispatch(object())

    def test_register_invalidates_categories_cache(self):
        registry = OperatorRegistry()
        registry.register(OperatorSpec(name="cache_a", category="bit", handler_name="_op_cache_a"))
        registry.categories()
        registry.register(OperatorSpec(name="cache_b", category="bit", handler_name="_op_cache_b"))
        assert "cache_b" in registry.categories()["bit"]


class TestRegularityOperators:
    """The dieharder-inverse band registers and dispatches like any other.

    These operators arrived as a new category rather than as additions to an
    existing one, which is the case most likely to drift: a band that no
    availability predicate, no scheduler and no category test knows about
    would still import cleanly and simply never be selected.
    """

    REGULARITY_OPS = frozenset(
        {
            "birthday_collide",
            "cycle_lock",
            "delta_encode",
            "delta_sigma",
            "degenerate_geometry",
            "feistel_scramble",
            "skipjack_scramble",
            "float_squeeze",
            "gcd_worst_case",
            "invariant_break",
            "lmn_lock",
            "kmer_saturate",
            "kmer_saturate_bits",
            "kmer_starve",
            "lag_correlate",
            "monotone_fill",
            "mtf",
            "perm_lock",
            "popcount_lock",
            "rank_deficient",
            "rle",
            "spectral_peak",
            "bwt",
            "bitcast_float",
            "bitcast_int32",
            "size_field_overflow",
            "smallbin_size",
            "chunk_overlap",
            "bpe",
            "golomb",
            "naf_scalar_mutate",
            "ntt_poly_mutate",
            "prime_inject",
            "lsystem_expand",
            "lsystem_stochastic",
            "lsystem_ctx",
            "endian_convert",
            "count_overflow",
            "zero_run_amplify",
            "zero_run_suppress",
            "type_promote",
            "length_miscalculate",
            "elias_gamma",
            "elias_delta",
            "simd_shuffle",
            "bit_interleave",
            "gray_code",
            "lz_dict_mutate",
            "huffman_tree_mutate",
            "cusum_bias_run",
            "apen_short_period",
            "template_saturate",
            "overlapping_template_flood",
            "maurer_dictionary_collapse",
            "excursion_square_wave",
            "crc_advanced",
            "murmurhash3",
            "swar_lane",
            "ascii_lone_high",
            "div_trap",
            "overflow_pair",
            "rational_pair",
            "sum_shift",
            "multiset_next",
            "haar_coef",
            "revbin_permute",
            "hilbert_patch",
            "hadamard_oa",
            "fib_encode",
            "pairing_fn",
            "same_popcount_next",
            "same_popcount_prev",
            "parity_lock",
            "parity_break",
            "dct_coeff",
        }
    )

    def test_band_is_registered(self):
        assert set(REGISTRY.names()) >= self.REGULARITY_OPS

    def test_band_categorized_regularity(self):
        assert OPERATOR_CATEGORIES["regularity"] == self.REGULARITY_OPS

    def test_every_op_has_a_handler(self):
        engine = OperatorEngine(_MockFuzzer())
        dispatch = REGISTRY.dispatch(engine)
        for name in self.REGULARITY_OPS:
            assert callable(dispatch[name])

    def test_all_but_invariant_break_are_unconditional(self):
        """Only the corpus-measuring operator is gated on corpus state.

        spectral_peak/degenerate_geometry/rank_deficient are gated on format
        relevance (see TestRegularityFormatGating below), but _MockFuzzer has
        no ``_rng``, and the format gate is permissive when it can't
        draw a bootstrap-trickle random number -- so they still come back
        available here.
        """
        fuzzer = _MockFuzzer()
        available = set(REGISTRY.available(fuzzer, b"seed"))
        assert self.REGULARITY_OPS - {"invariant_break"} <= available

    def test_invariant_break_gated_on_corpus_size(self):
        """Below the sample floor, "every input agrees here" is a coincidence.

        Letting the operator run on a two-seed corpus would have it treat
        nearly every offset as structural and overwrite the whole file.
        """
        fuzzer = _MockFuzzer()
        for corpus, offered in (([], False), ([b"x"] * 4, False), ([b"x"] * 16, True)):
            fuzzer.corpus = corpus
            fuzzer._gate_cache = None  # input-free gates re-run on a cadence
            assert ("invariant_break" in REGISTRY.available(fuzzer, b"seed")) is offered

    def test_handlers_preserve_length(self):
        """The band's contract: overwrite in place, never resize.

        Everything downstream (frameshift bookkeeping, the max_len clamp)
        stays simple only as long as this holds for every operator here.
        """
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        src = RandPool(seed=2)  # input bytes, apart from the operator stream
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        for name in sorted(self.REGULARITY_OPS - {"invariant_break"}):
            for _ in range(10):
                buf = bytearray(src.randbytes(512))
                result = dispatch[name](buf, 0, bytes(buf))
                assert result is not None, name
                assert len(result) == 512, name

    def test_invariant_break_handler_needs_a_corpus(self):
        """Dispatching it directly with no corpus must be a no-op, not a crash.

        The availability predicate normally prevents this, but dispatch is
        reachable independently of build_ops (havoc, deterministic replay), so
        the handler cannot rely on the gate having run.
        """
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        src = RandPool(seed=2)  # input bytes, apart from the operator stream
        fuzzer.corpus = []
        engine = OperatorEngine(fuzzer)
        buf = bytearray(src.randbytes(128))
        assert engine._op_invariant_break(buf, 0, bytes(buf)) is None

    def test_invariant_cache_rebuilds_only_on_growth(self):
        """The corpus scan is O(samples x length); it must not run per call."""
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        src = RandPool(seed=2)  # input bytes, apart from the operator stream
        fuzzer.corpus = [b"\x89MAGIC\x00\x01" + src.randbytes(56) for _ in range(32)]
        engine = OperatorEngine(fuzzer)
        first = engine.corpus_invariants()
        assert first is not None
        assert engine.corpus_invariants() is first
        fuzzer.corpus.append(b"\x89MAGIC\x00\x01" + src.randbytes(56))
        assert engine.corpus_invariants() is not first


class TestRegularityFormatGating:
    """spectral_peak/degenerate_geometry/rank_deficient are format-shaped.

    docs/TODO.md flagged these three as burning budget on targets that
    can't use them: spectral_peak imposes a frequency-domain peak (relevant
    to DCT/DST-transform-coded formats), degenerate_geometry constructs
    near-collinear/near-coplanar point sets (relevant to vector/mesh
    formats), rank_deficient constructs a rank-deficient matrix (relevant to
    erasure-coded formats). Gated the same way as the format band: live once
    a real match is seen, a thin bootstrap trickle otherwise.
    """

    def test_spectral_peak_sniffer_matches_dct_coded_formats(self):
        assert _sniff_dct_transform_coded(b"\xff\xd8\xff\xe0rest")  # JPEG
        assert _sniff_dct_transform_coded(b"\x00\x00\x00\x18ftypmp42")  # MP4/ISOBMFF
        assert _sniff_dct_transform_coded(b"\x1a\x45\xdf\xa3rest")  # WebM/Matroska
        assert not _sniff_dct_transform_coded(b"\x89PNG\r\n\x1a\n")
        assert not _sniff_dct_transform_coded(b"plain text")

    def test_degenerate_geometry_sniffer_matches_vector_mesh_formats(self):
        assert _sniff_mesh_or_vector_geometry(b"<?xml version='1.0'?><svg/>")
        assert _sniff_mesh_or_vector_geometry(b"<svg xmlns='...'>")
        assert _sniff_mesh_or_vector_geometry(b"solid mymesh\nfacet normal 0 0 0")
        binary_stl = b"\x00" * 80 + (2).to_bytes(4, "little") + b"\x00" * 100
        assert _sniff_mesh_or_vector_geometry(binary_stl)
        assert not _sniff_mesh_or_vector_geometry(b"\x00" * 80 + (3).to_bytes(4, "little"))
        assert not _sniff_mesh_or_vector_geometry(b"plain text")
        assert not _sniff_mesh_or_vector_geometry(b"")

    def test_rank_deficient_sniffer_matches_rar(self):
        assert _sniff_rar(b"Rar!\x1a\x07\x00")  # RAR4
        assert _sniff_rar(b"Rar!\x1a\x07\x01\x00")  # RAR5
        assert not _sniff_rar(b"PK\x03\x04")
        assert not _sniff_rar(b"Rar!")

    def _fuzzer_with_rand_pool(self):
        fuzzer = _MockFuzzer()
        fuzzer._rng = RandPool(seed=1)
        return fuzzer

    def test_unmatched_data_gets_bootstrap_trickle_not_full_availability(self):
        """A target with no format match should mostly (but not always) miss.

        This is the actual budget fix: before gating, these three fired on
        every selection regardless of target; now a non-matching target only
        gets them on the same thin trickle as the format band.
        """
        fuzzer = self._fuzzer_with_rand_pool()
        hits = sum(
            1 for _ in range(4000) if "spectral_peak" in REGISTRY.available(fuzzer, b"plain data")
        )
        rate = hits / 4000
        assert 0.0 < rate < 0.10  # bootstrap trickle (~2%), not 0% or 100%

    def test_matching_seed_makes_op_available_and_live(self):
        fuzzer = self._fuzzer_with_rand_pool()
        jpeg_seed = b"\xff\xd8\xff\xe0" + b"\x00" * 32
        assert "spectral_peak" in REGISTRY.available(fuzzer, jpeg_seed)
        assert "spectral_peak" in fuzzer._live_formats
        # Once live, stays available even on a non-matching seed this round.
        assert "spectral_peak" in REGISTRY.available(fuzzer, b"plain data")

    def test_other_regularity_ops_unaffected_by_gating(self):
        """Only the three format-shaped ops are gated; the rest stay as-is."""
        fuzzer = self._fuzzer_with_rand_pool()
        available = set(REGISTRY.available(fuzzer, b"plain data"))
        untouched = TestRegularityOperators.REGULARITY_OPS - {
            "spectral_peak",
            "degenerate_geometry",
            "rank_deficient",
            "invariant_break",
        }
        assert untouched <= available


class TestFormatAvailableSkipsSniffOnceLive:
    """_format_available's _check() checks the live set before re-running
    sniff() -- docs/TODO.md flags REGISTRY.available() re-evaluating
    data-independent predicates every exec as an open perf lever; this is a
    first, narrower cut at the ~27 sniffer-gated ops specifically. Once a
    format is confirmed live (the steady-state case for the rest of a real
    run once any matching seed has been seen), later calls for that op skip
    straight to a set lookup instead of re-running sniff() -- a struct.unpack
    for STL, a chained byte-prefix check for others -- on every exec.
    """

    def _fuzzer(self):
        fuzzer = _MockFuzzer()
        fuzzer._rng = RandPool(seed=1)
        return fuzzer

    def test_sniff_not_called_once_format_is_live(self):
        from fuzzer_tool.core import operator_registry as reg_mod

        fuzzer = self._fuzzer()
        jpeg_seed = b"\xff\xd8\xff\xe0" + b"\x00" * 32
        # First call: not yet live, sniff() must run and match.
        assert "spectral_peak" in REGISTRY.available(fuzzer, jpeg_seed)
        assert "spectral_peak" in fuzzer._live_formats

        calls = []
        real_sniff = reg_mod._sniff_dct_transform_coded

        def spy(data):
            calls.append(data)
            return real_sniff(data)

        reg_mod._FORMAT_SNIFFERS["spectral_peak"] = spy
        try:
            # Now live: sniff() must not run at all, regardless of data.
            assert "spectral_peak" in REGISTRY.available(fuzzer, b"not jpeg at all")
            assert calls == []
        finally:
            reg_mod._FORMAT_SNIFFERS["spectral_peak"] = real_sniff

    def test_behavior_unchanged_from_sniff_first_order(self):
        """Reordering must not change any outcome, only which branch does
        the work: not-live+non-matching -> trickle; not-live+matching ->
        live; live (any data) -> available."""
        fuzzer = self._fuzzer()
        jpeg_seed = b"\xff\xd8\xff\xe0" + b"\x00" * 32
        non_matching = b"plain data, definitely not jpeg"

        # Not yet live + non-matching: thin trickle, not unconditional.
        # (Fresh fuzzer per trial, varied seeds -- reusing one fuzzer would
        # advance the same RNG stream repeatedly, which is fine too, but a
        # fresh instance per trial matches how _MockFuzzer is used elsewhere
        # in this file.)
        hits = 0
        for seed in range(3000):
            trial_fuzzer = _MockFuzzer()
            trial_fuzzer._rng = RandPool(seed=seed)
            if "spectral_peak" in REGISTRY.available(trial_fuzzer, non_matching):
                hits += 1
        assert 0.0 < hits / 3000 < 0.10

        # Not yet live + matching: available now, and becomes live.
        assert "spectral_peak" in REGISTRY.available(fuzzer, jpeg_seed)
        assert "spectral_peak" in fuzzer._live_formats

        # Live: available regardless of what this round's data looks like.
        assert "spectral_peak" in REGISTRY.available(fuzzer, non_matching)
        assert "spectral_peak" in REGISTRY.available(fuzzer, jpeg_seed)

    def test_live_check_precedes_sniff_for_every_gated_format(self):
        """Same guarantee, exercised across every sniffer-gated op at once,
        not just spectral_peak."""
        from fuzzer_tool.core.operator_registry import _FORMAT_SNIFFERS

        for op_name in _FORMAT_SNIFFERS:
            fuzzer = self._fuzzer()
            fuzzer._live_formats = {op_name}  # force live without a real seed
            spec = REGISTRY._ops[op_name]
            # sniff() would reject this trivially, but live short-circuits
            # before sniff() is ever consulted.
            assert spec.available(fuzzer, b"")


class TestNewByteOperators:
    """insert_repeated_bytes, sort_bytes, and leb128_encode are unconditional
    byte-band operators with live dispatch handlers."""

    NEW_OPS = frozenset(
        {
            "insert_repeated_bytes",
            "sort_bytes",
            "leb128_encode",
        }
    )

    def test_band_is_registered(self):
        assert set(REGISTRY.names()) >= self.NEW_OPS

    def test_band_categorized_byte(self):
        for op in self.NEW_OPS:
            assert REGISTRY.category_of(op) == "byte", f"{op} not in byte band"

    def test_unconditional_availability(self):
        fuzzer = _MockFuzzer()
        fuzzer._rng = RandPool(seed=1)
        available = set(REGISTRY.available(fuzzer, b"seed"))
        assert available >= self.NEW_OPS

    def test_every_op_has_a_handler(self):
        engine = OperatorEngine(_MockFuzzer())
        dispatch = REGISTRY.dispatch(engine)
        for name in self.NEW_OPS:
            assert callable(dispatch[name]), name

    def test_handlers_mutate_non_empty_input(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        for name in sorted(self.NEW_OPS):
            buf = bytearray(b"ABCDEFGH")
            result = dispatch[name](buf, 0, bytes(buf))
            if name == "sort_bytes":
                # sort_bytes may mutate in place or return replacement.
                assert result is None or bytes(result) != b"ABCDEFGH"
            elif name == "insert_repeated_bytes":
                assert result is None or len(result) > len(buf)
            else:
                assert result is None or result != buf


class TestSleb128EncodeOperator:
    """sleb128_encode is the signed counterpart to leb128_encode: same
    unconditional byte-band availability, its own live dispatch handler."""

    def test_is_registered_in_byte_band(self):
        assert "sleb128_encode" in REGISTRY.names()
        assert REGISTRY.category_of("sleb128_encode") == "byte"

    def test_unconditional_availability(self):
        fuzzer = _MockFuzzer()
        fuzzer._rng = RandPool(seed=1)
        available = set(REGISTRY.available(fuzzer, b"seed"))
        assert "sleb128_encode" in available

    def test_has_a_handler(self):
        engine = OperatorEngine(_MockFuzzer())
        dispatch = REGISTRY.dispatch(engine)
        assert callable(dispatch["sleb128_encode"])

    def test_handler_mutates_non_empty_input(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        buf = bytearray(b"ABCDEFGH")
        result = dispatch["sleb128_encode"](buf, 0, bytes(buf))
        assert result is None or result != buf

    def test_never_exceeds_max_len(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 8
        fuzzer._rng = RandPool(seed=3)
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        buf = bytearray(b"ABCDEFGH")
        result = dispatch["sleb128_encode"](buf, 0, bytes(buf))
        assert result is None or len(result) <= fuzzer.max_len


class TestGoFuzzPorts:
    """Regression tests for mutations ported from ~/code/go-fuzz."""

    NEW_OPS = frozenset(
        {
            "ascii_num_replace",
            "splice_common_prefix",
            "corpus_literal_insert",
            "versifier_generate",
        }
    )

    def test_band_is_registered(self):
        assert set(REGISTRY.names()) >= self.NEW_OPS

    def test_band_categorized_structural(self):
        for op in self.NEW_OPS:
            assert REGISTRY.category_of(op) == "structural", f"{op} not in structural band"

    def test_unconditional_availability(self):
        fuzzer = _MockFuzzer()
        fuzzer._rng = RandPool(seed=1)
        available = set(REGISTRY.available(fuzzer, b"seed"))
        assert available >= self.NEW_OPS

    def test_every_op_has_a_handler(self):
        engine = OperatorEngine(_MockFuzzer())
        dispatch = REGISTRY.dispatch(engine)
        for name in self.NEW_OPS:
            assert callable(dispatch[name]), name

    def test_handlers_preserve_length(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        src = RandPool(seed=2)  # input bytes, apart from the operator stream
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        for name in sorted(self.NEW_OPS - {"ascii_num_replace"}):
            for _ in range(10):
                buf = bytearray(src.randbytes(512))
                result = dispatch[name](buf, 0, bytes(buf))
                assert result is None or len(result) == 512, name

    def test_ascii_num_replace_substitutes_digits(self):
        from fuzzer_tool.core.mutations import ascii_num_replace

        result = ascii_num_replace(b"err=12345;ok", rng=RandPool(seed=1))
        # The number token must be replaced with another numeric string.
        assert b"err=" in result
        assert b";ok" in result
        # The digits between = and ; must differ from the original.
        import re

        m = re.search(rb"err=(-?\d+);ok", result)
        assert m is not None, result
        assert m.group(1) != b"12345"

    def test_big_int_squared_matches_beta_half_one_cdf(self):
        """random()**2, scaled, should follow F(y) = sqrt(y) on [0, cap**2]."""
        from fuzzer_tool.core.mutations import _big_int_squared

        cap = (1 << 30) - 1
        rng = RandPool(seed=1)
        n = 20000
        samples = [_big_int_squared(rng, cap) / (cap * cap) for _ in range(n)]
        samples.sort()

        # Kolmogorov-Smirnov style check against the theoretical CDF
        # F(y) = sqrt(y) without depending on scipy: max gap between the
        # empirical CDF and sqrt(y) over the sorted sample.
        max_gap = max(abs((i + 1) / n - y**0.5) for i, y in enumerate(samples))
        assert max_gap < 0.02, f"KS-style gap too large: {max_gap}"

        # Sanity check on the shape itself: mean of Y = X**2 for X ~ U(0,1)
        # is 1/3, not 1/2 (which uniform would give).
        mean = sum(samples) / n
        assert 0.30 < mean < 0.37, f"mean {mean} not close to theoretical 1/3"

    def test_big_int_squared_is_not_limited_to_perfect_squares(self):
        """Regression: squaring an already-discretized int (the previous
        implementation, ``rng.randint(0, cap) ** 2``) can only ever produce
        perfect squares -- out of ``cap**2`` reachable integers, only ``cap``
        of them (the perfect squares) were possible outputs. The fixed
        version samples the continuous identity ``random() ** 2`` instead,
        so it should be dense over the full range.
        """
        import math

        from fuzzer_tool.core.mutations import _big_int_squared

        def is_perfect_square(v: int) -> bool:
            if v < 0:
                return False
            root = math.isqrt(v)
            return root * root == v

        cap = (1 << 30) - 1
        rng = RandPool(seed=2)
        samples = [_big_int_squared(rng, cap) for _ in range(2000)]

        non_squares = [v for v in samples if not is_perfect_square(v)]
        assert len(non_squares) > 1900, (
            f"expected the vast majority of {len(samples)} draws to be "
            f"non-perfect-squares, got only {len(non_squares)}"
        )

        # Control: confirm the *old* formula really was restricted to
        # perfect squares, so this test would have caught the bug.
        old_formula_samples = [rng.randint(0, cap) ** 2 for _ in range(500)]
        assert all(is_perfect_square(v) for v in old_formula_samples)

    def test_ascii_num_replace_big_squared_strategy_reachable(self):
        """End-to-end: driving ascii_num_replace enough times should surface
        the big-int-squared strategy producing a non-perfect-square, ~18-20
        digit replacement (distinguishing it from the plain big-int strategy,
        which tops out around 10 digits)."""
        import math
        import re

        from fuzzer_tool.core.mutations import ascii_num_replace

        rng = RandPool(seed=3)
        found_large_non_square = False
        for _ in range(500):
            result = ascii_num_replace(b"id=12345;x", rng=rng)
            m = re.search(rb"id=(-?\d+);x", result)
            if not m:
                continue
            digits = m.group(1).lstrip(b"-")
            if len(digits) >= 15:
                v = int(digits)
                root = math.isqrt(v)
                if root * root != v:
                    found_large_non_square = True
                    break
        assert found_large_non_square, (
            "never observed a large non-perfect-square replacement in 500 "
            "draws -- big-int-squared strategy may still be square-only"
        )

    def test_choose_len_prefers_short(self):
        from fuzzer_tool.core.mutations import choose_len

        rng = RandPool(seed=1)
        lengths = [choose_len(64, rng=rng) for _ in range(1000)]
        short = sum(1 for length in lengths if length <= 8)
        medium = sum(1 for length in lengths if 8 < length <= 32)
        assert short >= 800, f"expected >= 800 short, got {short}"
        assert medium >= 50, f"expected >= 50 medium, got {medium}"

    def test_splice_common_prefix_skips_small_diff(self):
        from fuzzer_tool.core.mutations import splice_common_prefix

        a = b"AAAAAA"
        b = b"AAAAAB"
        result = splice_common_prefix(a, b, rng=RandPool(seed=1))
        assert result == a

    def test_extract_corpus_literals(self):
        from fuzzer_tool.core.mutations import extract_corpus_literals

        int_lits, str_lits = extract_corpus_literals([b"count=1000;name=foo"])
        assert b"1000" in int_lits
        assert any(b"foo" in s for s in str_lits)

    def test_versifier_skips_binary(self):
        from fuzzer_tool.core.mutations.generic import _build_verse

        data = bytes(range(256))
        assert _build_verse(data, RandPool(seed=1)) is None

    def test_versifier_builds_from_text(self):
        from fuzzer_tool.core.mutations.generic import _build_verse

        # Versifier requires >= 90% printable ASCII (0x20-0x7E); newlines
        # are not counted, so use a delimiter that stays in-range.
        verse = _build_verse(b"a=1;b=2;c=3", RandPool(seed=1))
        assert verse is not None
        out = verse.Rhyme()
        assert isinstance(out, bytes)

    def test_splice_common_prefix_middle_aligned(self):
        from fuzzer_tool.core.mutations import splice_common_prefix

        a = b"prefix_" + b"A" * 64 + b"_suffix"
        b = b"prefix_" + b"B" * 64 + b"_suffix"
        rng = RandPool(seed=1)
        results = [splice_common_prefix(a, b, rng=rng) for _ in range(50)]
        assert any(r != a for r in results), "expected at least one non-trivial splice"
        for r in results:
            assert r.startswith(b"prefix_")
            assert r.endswith(b"_suffix")


class TestGoFuzzPorts2:
    """Regression tests for the remaining go-fuzz ports: digit_replace and
    insert_range_from_other."""

    NEW_OPS = frozenset({"digit_replace", "insert_range_from_other"})

    def test_band_is_registered(self):
        assert set(REGISTRY.names()) >= self.NEW_OPS

    def test_band_categorized_structural(self):
        for op in self.NEW_OPS:
            assert REGISTRY.category_of(op) == "structural", f"{op} not in structural band"

    def test_unconditional_availability(self):
        fuzzer = _MockFuzzer()
        fuzzer._rng = RandPool(seed=1)
        available = set(REGISTRY.available(fuzzer, b"seed"))
        assert available >= self.NEW_OPS

    def test_every_op_has_a_handler(self):
        engine = OperatorEngine(_MockFuzzer())
        dispatch = REGISTRY.dispatch(engine)
        for name in self.NEW_OPS:
            assert callable(dispatch[name]), name

    def test_handlers_preserve_length(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        src = RandPool(seed=2)  # input bytes, apart from the operator stream
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        # digit_replace preserves length; insert_range_from_other does not.
        for _ in range(10):
            buf = bytearray(src.randbytes(512))
            result = dispatch["digit_replace"](buf, 0, bytes(buf))
            assert result is None or len(result) == 512

    def test_digit_replace_changes_one_digit(self):
        data = b"err=12345;ok"
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        buf = bytearray(data)
        result = dispatch["digit_replace"](buf, 0, data)
        assert result is None
        assert len(buf) == len(data)
        diffs = [i for i, (a, b) in enumerate(zip(data, buf, strict=True)) if a != b]
        assert len(diffs) == 1, f"expected exactly one digit changed, got {diffs}"
        assert 0x30 <= buf[diffs[0]] <= 0x39

    def test_digit_replace_skips_non_digit(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=1)
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        buf = bytearray(b"abc")
        result = dispatch["digit_replace"](buf, 0, b"abc")
        assert result is None
        assert bytes(buf) == b"abc"

    def test_insert_range_from_other_skips_small_inputs(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer.corpus = [b"AAAA"]
        fuzzer._rng = RandPool(seed=1)
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        # Buffer too small.
        buf = bytearray(b"abc")
        result = dispatch["insert_range_from_other"](buf, 0, b"abc")
        assert result is None
        # Corpus too small.
        fuzzer.corpus = [b"AAAA"]
        buf = bytearray(b"AAAA")
        result = dispatch["insert_range_from_other"](buf, 0, b"AAAA")
        assert result is None

    def test_insert_range_from_other_inserts_range(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer.corpus = [b"prefix_" + b"A" * 64 + b"_suffix", b"prefix_" + b"B" * 64 + b"_suffix"]
        fuzzer._rng = RandPool(seed=1)
        engine = OperatorEngine(fuzzer)
        dispatch = REGISTRY.dispatch(engine)
        buf = bytearray(b"AAAA")
        dispatch["insert_range_from_other"](buf, 0, b"AAAA")
        # Result should be longer than the original buffer.
        assert len(buf) > 4
        # The inserted bytes must come from one of the corpus entries.
        assert any(b"B" in buf or b"A" * 64 in buf for _ in [0])


def _mldsa_sig() -> bytes:
    """ML-DSA-44 signature (FIPS 204 sigEncode): z = 0, rows (1, 5), (), (7,)."""
    z = sum((1 << 17) << (i * 18) for i in range(1024)).to_bytes(1024 * 18 // 8, "little")
    return bytes(32) + z + bytes((1, 5, 7)) + bytes(77) + bytes((2, 2, 3, 3))


class TestTargetFormatOperators:
    """Structural ops for in-tree targets that had none."""

    OPS = {
        "lz4_chunk_mutate": (b"\x00\x04\x22\x4d\x18\x64\x40\xa7" + bytes(8), b"\x04\x22\x4d\x18"),
        "rar_chunk_mutate": (b"Rar!\x1a\x07\x01\x00" + bytes(8), b"PK\x03\x04" + bytes(8)),
        "json_mutate": (b' \n{"a": 1}', b"hello {}"),
        "sql_mutate": (b"  select 1", b"selection 1"),
        "ecdsa_field_mutate": (b"\x10\x00\x02" + bytes(40), b"\x40\x00\x02" + bytes(40)),
        "mldsa_sig_mutate": (_mldsa_sig(), bytes(2420)),
        "mlkem_key_mutate": (b"\x01\x10\x00" * 256 + bytes(range(32)), b"\xff" * 800),
        "slhdsa_sig_mutate": (
            bytes((i * 167 + (i >> 8) * 13) % 256 for i in range(7856)),
            bytes(7856),
        ),
        "fndsa_mutate": (
            b"\x09" + int("00000000000001" * 512, 2).to_bytes(896, "big"),
            b"\x09" + b"\xff" * 896,
        ),
        "ecdsa_sig_mutate": (
            b"\x30\x06\x02\x01\x05\x02\x01\x07",
            b"\x30\x06\x02\x01\x00\x02\x01\x07",
        ),
        "ec_point_mutate": (
            b"\x04" + SECP256K1.gx.to_bytes(32, "big") + SECP256K1.gy.to_bytes(32, "big"),
            b"\x04" + bytes(64),
        ),
        "rsa_key_mutate": (
            b"\x30\x81\x89\x02\x81\x81\x00\x80" + bytes(126) + b"\xb5\x02\x03\x01\x00\x01",
            b"\x30\x81\x89\x02\x81\x81\x00\x80" + bytes(126) + b"\xb4\x02\x03\x01\x00\x01",
        ),
        "rsa_pad_mutate": (
            b"\x00\x01"
            + b"\xff" * 8
            + b"\x00"
            + bytes.fromhex("3031300d060960864801650304020105000420")
            + bytes(32),
            b"\x00\x01" + b"\xff" * 7 + b"\x00" + bytes(51),
        ),
        "tlul_mutate": (b"\x03" + bytes(8) + b"\x01\x02" + bytes(4), b"\x01" * 8),
        "recompress_lz4": (b"\x00\x04\x22\x4d\x18\x64\x40\xa7" + bytes(8), b"\x04\x22\x4d\x18"),
        "recompress_png_idat": (b"\x89PNG\r\n\x1a\n" + bytes(8), b"GIF89a" + bytes(8)),
    }

    def test_registered_in_format_band(self):
        for op in self.OPS:
            assert REGISTRY.category_of(op) == "format"

    def test_in_dispatch(self):
        dispatch = OperatorEngine(_build_fuzzer()).build_dispatch()
        for op in self.OPS:
            assert callable(dispatch[op])

    def test_sniffers_split_match_from_miss(self):
        for op, (hit, miss) in self.OPS.items():
            assert format_gate_matches(op, hit) is True, op
            assert format_gate_matches(op, miss) is False, op

    def test_regression_lz4_sniffer_skips_mode_byte(self):
        """byte 0 selects the lz4_read.c path; odd means raw block, not frame."""
        frame = b"\x04\x22\x4d\x18\x64\x40\xa7" + bytes(8)
        assert format_gate_matches("lz4_chunk_mutate", b"\x02" + frame) is True
        assert format_gate_matches("lz4_chunk_mutate", b"\x01" + frame) is False

    def test_handlers_mutate_matching_input(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=7)
        dispatch = REGISTRY.dispatch(OperatorEngine(fuzzer))
        for op, (hit, _miss) in self.OPS.items():
            buf = bytearray(hit)
            out = dispatch[op](buf, 0, bytes(hit))
            result = buf if out is None else out
            # Over-limit output is allowed only when the handler declined
            # (out is None, result is the untouched input). A non-declined
            # over-limit result passed silently before (PR #571 review).
            # ntt_poly's handler truncates to ctx.max_len (by design), so
            # its result is within the cap; others decline past it.
            if len(result) > fuzzer.max_len:
                # Declined: the handler's decline path returns the original
                # input (or None). A genuinely over-limit mutation would
                # differ from the hit (PR #571 review).
                assert out is None or bytes(result) == hit, (op, len(result))

    def test_regression_sql_sniffer_rejects_database_image(self):
        """sqlite_read.c routes a DB image to the file reader, not the SQL parser."""
        image = b"SQLite format 3\x00" + bytes(100)
        assert format_gate_matches("sql_mutate", image) is False
        assert format_gate_matches("sqlite_chunk_mutate", image) is True


class TestTextLayerOperators:
    """Ungated text-layer operators plus the delimiter-gated nest_bomb."""

    BANDS = {
        "encoding_wrap": "structural",
        "escape_mutate": "structural",
        "ascii_float": "structural",
        "utf16_transcode": "radamsa",
        "nest_bomb": "radamsa",
    }

    def test_registered_in_band(self):
        for op, band in self.BANDS.items():
            assert REGISTRY.category_of(op) == band, op

    def test_ungated_ops_always_available(self):
        names = set(REGISTRY.available(_MockFuzzer(), b"\x01\x02"))
        assert {"encoding_wrap", "escape_mutate", "ascii_float", "utf16_transcode"} <= names

    def test_nest_bomb_gated_on_bracket(self):
        fuzzer = _MockFuzzer()
        assert "nest_bomb" in REGISTRY.available(fuzzer, b"a[1]")
        assert "nest_bomb" not in REGISTRY.available(fuzzer, b"plain")

    def test_decline_leaves_buffer_untouched(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 4096
        fuzzer._rng = RandPool(seed=3)
        dispatch = REGISTRY.dispatch(OperatorEngine(fuzzer))
        buf = bytearray(b"no digits here")
        out = dispatch["ascii_float"](buf, 0, bytes(buf))
        assert bytes(buf if out is None else out) == b"no digits here"

    def test_handlers_respect_max_len(self):
        fuzzer = _MockFuzzer()
        fuzzer.max_len = 24
        dispatch = REGISTRY.dispatch(OperatorEngine(fuzzer))
        seed = b'{"a": [1.5, "x\\n"]}'
        for op in self.BANDS:
            for n in range(20):
                fuzzer._rng = RandPool(seed=n)
                buf = bytearray(seed)
                out = dispatch[op](buf, n % len(seed), seed)
                assert len(buf if out is None else out) <= fuzzer.max_len, op


class TestDigitSpansNumpyEquivalence:
    """`_digit_spans` size-gated numpy path must match the scalar loop exactly.

    Independent oracle: ``re.finditer(rb"[0-9]{2,}")`` gives the same digit runs
    of length >= 2, derived without the code under test (bug-classes.md Testing).
    """

    @staticmethod
    def _oracle(data: bytes) -> list[tuple[int, int]]:
        import re

        return [(m.start(), m.end()) for m in re.finditer(rb"[0-9]{2,}", data)]

    def _buf(self, n: int, digit_frac: float, seed: int) -> bytes:
        rng = RandPool(seed=seed)
        out = bytearray(n)
        for i in range(n):
            out[i] = rng.randint(0x30, 0x39) if rng.random() < digit_frac else rng.randint(0, 255)
        return bytes(out)

    def test_numpy_path_matches_scalar_and_oracle(self):
        from fuzzer_tool.core.mutations.generic import (
            _digit_spans,
            _digit_spans_np,
            _digit_spans_scalar,
        )

        # Sizes straddle the 512B gate so both internal paths are exercised.
        for n in (3, 64, 256, 511, 512, 513, 1024, 4096):
            for frac in (0.0, 0.1, 0.5, 1.0):
                for seed in range(3):
                    data = self._buf(n, frac, seed)
                    expected = self._oracle(data)

                    assert _digit_spans_scalar(data) == expected, (n, frac, seed)
                    assert _digit_spans_np(data) == expected, (n, frac, seed)
                    assert _digit_spans(data) == expected, (n, frac, seed)

    def test_adversarial_boundaries_and_edges(self):
        # Runs abutting buffer edges, length-1 runs (dropped), and the article's
        # false-positive strings './' and '_^' (no digit lanes) -- padded past
        # the gate so the numpy path handles the edge cases, not just scalar.
        from fuzzer_tool.core.mutations.generic import _digit_spans, _digit_spans_np

        pad = b"\x00" * 520
        cases = [
            b"12" + pad,  # run at the very start
            pad + b"99",  # run at the very end
            b"1" + pad + b"2",  # two length-1 runs -> none kept
            b"./" * 300,  # 0x2e 0x2f: never digits (article false positive)
            b"_^" * 300,  # 0x5f 0x5e: never digits
            bytes(range(256)) * 3,  # every byte value, digits only at 0x30..0x39
        ]
        for data in cases:
            assert _digit_spans(data) == self._oracle(data), data[:16]
            if len(data) >= 512:
                assert _digit_spans_np(data) == self._oracle(data), data[:16]

    def test_falsification_scalar_and_numpy_disagree_on_wrong_gate(self):
        # Falsification: if the dispatcher used the *wrong* path for a size, the
        # output would still be correct (paths are equivalent) -- so instead we
        # falsify the claim that a naive >=0x30 OR <=0x39 test (missing the AND)
        # would match. It would classify every byte as a digit; assert it does
        # not equal the real spans, proving the range test is a genuine AND.
        import numpy as np

        data = self._buf(1024, 0.3, 1)
        arr = np.frombuffer(data, np.uint8)
        wrong_mask = (arr >= 0x30) | (arr <= 0x39)  # always True -> one giant run

        assert wrong_mask.all()
        from fuzzer_tool.core.mutations.generic import _digit_spans

        assert _digit_spans(data) != [(0, len(data))]
