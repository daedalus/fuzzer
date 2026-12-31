"""tools/fuzz.py + tools/lib/fuzzkit: robustness self-fuzzer for fuzzer-tool's own parsers."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import pickle
import struct
import sys
import time
import warnings
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS / "lib"))

from fuzzkit import campaign, corpus, mutators, regress, targets  # noqa: E402

from fuzzer_tool.core.analyzers.analyzer_format_learner import FormatCluster  # noqa: E402
from fuzzer_tool.core.rand_pool import RandPool  # noqa: E402


def _load_driver():
    spec = importlib.util.spec_from_file_location("selffuzz_driver", _TOOLS / "fuzz.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _opts(tmp_path: Path, **kw) -> argparse.Namespace:
    base = {
        "iterations": 40,
        "seed": 1234,
        "time_budget": 0,
        "crash_dir": str(tmp_path / "crashes"),
        "kinds": ",".join(campaign.KIND_WEIGHTS),
    }
    base.update(kw)
    return argparse.Namespace(**base)


# ── mutators ─────────────────────────────────────────────────────────────────


class TestMutators:
    def test_same_seed_same_output(self):
        data = bytes(range(64))
        a = mutators.mutate_bytes(RandPool(7), data)
        b = mutators.mutate_bytes(RandPool(7), data)

        assert a == b

    def test_falsify_seeds_diverge(self):
        data = bytes(range(64))
        outs = {mutators.mutate_bytes(RandPool(s), data) for s in range(8)}

        assert len(outs) > 1

    def test_adversarial_empty_input(self):
        out = mutators.mutate_bytes(RandPool(1), b"")

        assert isinstance(out, bytes)
        assert len(out) <= mutators.MAX_MUTANT_LEN

    def test_obj_mutation_stays_picklable(self):
        obj = {"a": [1, 2, {"b": "x"}], "c": b"\x00"}
        out = mutators.mutate_obj(RandPool(3), obj)

        assert pickle.loads(pickle.dumps(out)) == out


# ── targets / oracles ────────────────────────────────────────────────────────


class TestTargets:
    def test_garbage_elf_is_handled(self):
        assert targets.run_target("elf_bytes", b"\x7fELF" + b"\xff" * 200) is None

    @pytest.mark.parametrize("reader", ["plt_map", "needed_libs", "trace_pc_call_sites"])
    def test_falsify_elf_suite_reaches_reader(self, reader, monkeypatch):
        # A reader the suite never calls hides its crashes.
        monkeypatch.setattr(targets.elf, reader, _raise(struct.error))
        data = corpus.elf_seeds()[0]

        found = [targets.run_target(t, data) for t in ("elf_bytes", "elf_path")]

        assert any(d and "reintroduced" in d for d in found)

    def test_falsify_elf_suite_reaches_runpaths(self, monkeypatch):
        monkeypatch.setattr(targets.elf, "runpaths", _raise(struct.error))
        data = corpus.elf_seeds()[0]

        found = [targets.run_target(t, data) for t in ("elf_bytes", "elf_path")]

        assert any(d and "reintroduced" in d for d in found)

    def test_falsify_elf_suite_reaches_runpath_kind(self, monkeypatch):
        monkeypatch.setattr(targets.elf, "runpath_kind", _raise(struct.error))
        data = corpus.elf_seeds()[0]

        found = [targets.run_target(t, data) for t in ("elf_bytes", "elf_path")]

        assert any(d and "reintroduced" in d for d in found)

    def test_falsify_elf_suite_reaches_exec_section_spans(self, monkeypatch):
        monkeypatch.setattr(targets.elf, "exec_section_spans", _raise(struct.error))
        data = corpus.elf_seeds()[0]

        found = [targets.run_target(t, data) for t in ("elf_bytes", "elf_path")]

        assert any(d and "reintroduced" in d for d in found)

    def test_state_load_never_raises(self):
        assert targets.run_target("state", b"not a pickle") is None

    def test_falsify_unhandled_exception_reported(self, monkeypatch):
        def boom(_data: bytes) -> None:
            raise IndexError("planted")

        monkeypatch.setitem(targets.TARGETS, "planted", targets.Target("planted", "bin", boom))

        detail = targets.run_target("planted", b"x")

        assert detail is not None
        assert "IndexError" in detail

    def test_slow_call_reported(self, monkeypatch):
        monkeypatch.setattr(corpus, "SLOW_SECONDS", -1.0)

        detail = targets.run_target("state", b"")

        assert detail is not None
        assert detail.startswith("slow")

    def test_ops_mock_gap_is_skipped(self, monkeypatch):
        # A handler reading a mock-absent attribute is a harness gap, not a bug.
        name = targets.op_names()[0]

        def gap(_buf, _idx, _data):
            raise AttributeError(f"'{targets.MockFuzzer.__name__}' object has no attribute 'x'")

        monkeypatch.setitem(targets._op_table(), name, gap)

        assert targets.run_target(f"op.{name}", b"abc") is None

    def test_adversarial_op_bad_return_type(self, monkeypatch):
        name = targets.op_names()[0]
        monkeypatch.setitem(targets._op_table(), name, lambda _b, _i, _d: 42)

        detail = targets.run_target(f"op.{name}", b"abc")

        assert detail is not None
        assert "int" in detail

    def test_decode_failure_is_not_a_finding(self):
        # Input that is not a pickle never reaches from_dict: skip, not fail.
        assert targets.run_target("markov", b"\x00garbage") is None


# ── crash save / replay ──────────────────────────────────────────────────────


PEAK_LIMIT = 32 << 20


class TestMemoryOracle:
    @pytest.fixture(autouse=True)
    def _limit(self, monkeypatch):
        if targets.reset_peak() is None:
            pytest.skip("no /proc peak-RSS counter")
        monkeypatch.setattr(corpus, "MEMORY_GROWTH_BYTES", PEAK_LIMIT)

    def _plant(self, monkeypatch, size: int, exc: Exception | None = None):
        def run(_data: bytes) -> None:
            bytearray(b"\x01") * size  # touched, then freed at once
            if exc is not None:
                raise exc

        monkeypatch.setitem(targets.TARGETS, "state", targets.Target("state", "pkl", run))

    def test_freed_spike_is_a_finding(self, monkeypatch):
        self._plant(monkeypatch, 4 * PEAK_LIMIT)

        key, detail = targets.execute("state", b"")

        assert key == "memory@state"
        assert detail.startswith("memory: +")

    def test_falsify_small_allocation_clean(self, monkeypatch):
        self._plant(monkeypatch, PEAK_LIMIT // 8)

        assert targets.execute("state", b"") == (None, None)

    def test_adversarial_old_peak_not_charged(self, monkeypatch):
        self._plant(monkeypatch, 4 * PEAK_LIMIT)
        targets.execute("state", b"")
        self._plant(monkeypatch, 1)

        assert targets.execute("state", b"") == (None, None)

    def test_adversarial_skip_does_not_hide_spike(self, monkeypatch):
        # Section targets skip undecodable input, after the decoder allocated.
        self._plant(monkeypatch, 4 * PEAK_LIMIT, targets._Skip("undecodable"))

        assert targets.execute("state", b"")[0] == "memory@state"


class TestMockSurface:
    @pytest.mark.parametrize("op", ["havoc", "field_repair"])
    def test_havoc_ops_run_on_mock(self, op):
        # Used to skip as a mock gap: never fuzzed.
        for i in range(50):
            targets._run_op(op, b"\x89PNG\r\n\x1a\n" + bytes(range(i, i + 40)))


class TestReplay:
    def test_roundtrip_failing_and_passing(self, tmp_path, monkeypatch):
        def boom(data: bytes) -> None:
            if data == b"bad":
                raise KeyError("planted")

        monkeypatch.setitem(targets.TARGETS, "planted", targets.Target("planted", "bin", boom))

        bad = mutators.save_crash(tmp_path, "planted", "bin", b"bad")
        good = mutators.save_crash(tmp_path, "planted", "bin", b"good")

        assert campaign.replay(bad) == 1
        assert campaign.replay(good) == 0

    def test_adversarial_unknown_target_file(self, tmp_path):
        path = tmp_path / "nosuch__0123.bin"
        path.write_bytes(b"x")

        assert campaign.replay(path) == 2


# ── campaign ─────────────────────────────────────────────────────────────────


class TestCampaign:
    def test_control_same_seed_same_cases(self, tmp_path):
        # Hard Rule 46: the campaign against itself must match exactly.
        a = campaign.case_labels(_opts(tmp_path, seed=99), tmp_path / "a")
        b = campaign.case_labels(_opts(tmp_path, seed=99), tmp_path / "b")

        assert a == b

    def test_falsify_other_seed_other_cases(self, tmp_path):
        a = campaign.case_labels(_opts(tmp_path, seed=1), tmp_path / "a")
        b = campaign.case_labels(_opts(tmp_path, seed=2), tmp_path / "b")

        assert a != b

    def test_mutate_clean_on_current_tree(self, tmp_path):
        fails = campaign.fuzz_mutate(tmp_path / "w", _opts(tmp_path, kinds="ops,regress"))

        assert fails == []
        assert not (tmp_path / "crashes").exists()

    def test_planted_bug_found_and_saved(self, tmp_path, monkeypatch):
        def boom(_data: bytes) -> None:
            raise ZeroDivisionError("planted")

        monkeypatch.setitem(targets.TARGETS, "state", targets.Target("state", "pkl", boom))
        # Only the planted target: section targets carry real findings.
        monkeypatch.setitem(campaign._BUILDERS, "state", lambda rng: ("state", rng.randbytes(8)))

        fails = campaign.fuzz_mutate(tmp_path / "w", _opts(tmp_path, kinds="state"))

        assert len(fails) == 1  # deduplicated by crash key
        assert list((tmp_path / "crashes").glob("state__*.pkl"))

    def test_adversarial_bad_kinds(self):
        with pytest.raises(ValueError, match="bogus"):
            campaign.parse_kinds("ops,bogus")


# ── regress ──────────────────────────────────────────────────────────────────

SEED_MAX = (1 << 32) - 1
# Published test vectors (xxHash spec, MurmurHash3_x86_32 SMHasher).
XXH32_ABC = 0x32D153FF
XXH64_TEXT = b"Nobody inspects the spammish repetition"
XXH64_TEXT_DIGEST = 0xFBCEA83C8A378BF1
MURMUR3_HELLO = 0x248BFA47
# CRC-32/ISO-HDLC in compute_checksum's convention: reflected mode takes the
# reversed poly and leaves the register reflected (refout False).
CRC32_PARAMS = (0xEDB88320, 32, 0xFFFFFFFF, 0xFFFFFFFF, True, False)
CRC32_CHECK = 0xCBF43926
REGRESS_CASE_BUDGET_S = 2.0


def _raise(exc: type[Exception]):
    def fn(*_a, **_k):
        raise exc("reintroduced")

    return fn


class _RaisingMutator:
    """Format mutator whose header arithmetic overflows (the original bug)."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def _generate_random_x(self, max_len: int, rng) -> bytes:
        return b"\xff" * 8

    def mutate(self, data: bytes, max_len: int, rng) -> bytes:
        return struct.pack("<H", 0xFFFF + 8)


def _break_crash_evict(mp):
    # No eviction, and a distinct timestamp per save so names never coincide.
    clock = iter(range(1_700_000_000, 1_800_000_000, 1000))
    mp.setattr(regress.fs, "_evict_crash", lambda *_a, **_k: None)
    mp.setattr(regress.fs.time, "time", lambda: next(clock))


def _break_delta(mp):
    mp.setattr(regress, "compute_delta_v2", lambda _p, _c: [])
    mp.setattr(regress, "apply_delta_v2", _raise(ValueError))


def _break_nest_cap(mp):
    for mod in (regress.webm, regress.isobmff, regress.avif, regress.webp):
        mp.setattr(mod, "MAX_NEST_DEPTH", 1 << 30)


def _break_tiff_endian(mp):
    parse = regress.parse_tiff
    mp.setattr(regress, "parse_tiff", lambda d: None if d[:2] == b"MM" else parse(d))


def _break_ks_rescale(mp):
    cdf = regress.ks_exact_cdf
    mp.setattr(regress, "ks_exact_cdf", lambda n, d: cdf(n, d) * 1e140)


class _AbsoluteFloor(regress.ReplicatorScheduler):
    """Per-arm floor of `rate`, not `rate / n` (the original bug)."""

    @property
    def mutation_rate(self) -> float:
        return self._rate * len(self.operators)

    @mutation_rate.setter
    def mutation_rate(self, rate: float) -> None:
        self._rate = rate


def _split_frame(pc: int, text: str):
    """`operator|` shifts every later field by one (the original bug)."""
    fn, path, line, module, off = text.split("|")[:5]
    return regress.crash_symbols.SymFrame(pc, fn, path, int(line or 0), module, 0)


# One breaker per mutator: patch the fixed code back into a failing shape.
_BREAKERS = {
    "rp_batch": lambda mp: mp.setattr(RandPool, "random_list", lambda _s, _n: []),
    "weighted_choice": lambda mp: mp.setattr(RandPool, "weighted_choice", _raise(IndexError)),
    "delta_roundtrip": _break_delta,
    "myers_script": lambda mp: mp.setattr(
        regress, "levenshtein_align", lambda _a, _b: [("bogus", 0, b"")]
    ),
    "dict_quotes": lambda mp: mp.setattr(regress, "parse_dict_line", lambda _line: None),
    "tiff_ifd": lambda mp: mp.setattr(regress, "parse_tiff", _raise(struct.error)),
    "bloom_roundtrip": lambda mp: mp.setattr(
        regress.BloomFilter, "query_bytes", lambda _s, _k: False
    ),
    "edge_prune": lambda mp: mp.setattr(regress.EdgeTracker, "_maybe_prune", lambda _s: None),
    "lineage_cycle": lambda mp: mp.setattr(
        regress.LineageTree, "subtree_keys", lambda s, k: [k] * (len(s) + 1)
    ),
    "vu64_roundtrip": lambda mp: mp.setattr(regress, "vu64_decode_bytes", lambda _d: (0, 0)),
    "chi2_sparse": lambda mp: mp.setattr(
        regress, "drop_sparse_rows", lambda t, min_expected=5.0: list(t)
    ),
    "elf_load_segment": lambda mp: mp.setattr(regress, "find_load_segment", _raise(OverflowError)),
    "grammar_escapes": lambda mp: mp.setattr(regress, "decode_quoted_literal", str.encode),
    "gf2n_modulus": lambda mp: mp.setattr(
        regress.gf2_common, "is_irreducible", lambda _p, _q: True
    ),
    "bwt_mtf": lambda mp: mp.setattr(regress.structured, "_bwt_inverse", lambda _d, _p: b""),
    "huffman_decode": lambda mp: mp.setattr(
        regress.structured, "_huff_decode", lambda _b, _c, _l, n: (bytearray(n), 0)
    ),
    "entropy_codes": lambda mp: mp.setattr(
        regress.structured, "_gamma_decode", lambda _b, n: (bytearray(n), 0)
    ),
    "cmp_parse": lambda mp: mp.setattr(
        regress, "cond_tuples_from_cmplog_text", lambda _lines, cache=None: []
    ),
    "parser_truncation": lambda mp: mp.setattr(
        regress, "_parsers", lambda: [("planted", _raise(IndexError), ())]
    ),
    "minhash_lsh": lambda mp: mp.setattr(regress.MinHashLSH, "_unlink", lambda *_a: None),
    "murmur3_chain": lambda mp: mp.setattr(regress.murmur3, "_FMIX1", regress.murmur3._FMIX1 ^ 1),
    "xxhash": lambda mp: mp.setattr(regress.hashing, "_P3", regress.hashing._P3 ^ 2),
    "lz_tokenize": lambda mp: mp.setattr(regress.structured, "_LZ_WINDOW", 0),
    "modal_value": lambda mp: mp.setattr(regress, "_modal_value", lambda v: v[-1]),
    "fold_bits": lambda mp: mp.setattr(regress, "_fold_bits", lambda _e, _m: -1),
    "log_gamma": lambda mp: mp.setattr(regress, "_log_gamma", lambda x: math.lgamma(x) + 2.426),
    "snoob": lambda mp: mp.setattr(regress, "snoob", lambda x: x),
    "set_cover": lambda mp: mp.setattr(regress, "min_cover", lambda _s, _z: []),
    "grammar_cap": lambda mp: mp.setattr(
        regress.grammar, "GENERATION_EXPANSION_CAP", regress.EXPANSION_CAP + 64
    ),
    "sanitizer_stack": lambda mp: mp.setattr(regress.sanitizer, "_PAGE_OFFSET_MASK", 0x1FFF),
    "span_relocate": lambda mp: mp.setattr(
        regress.generic, "span_relocate", lambda d, _r: d + b"\0"
    ),
    "parity_lock": lambda mp: mp.setattr(
        regress.parity, "_table", lambda c, p: bytes(b ^ (1 << c) for b in range(256))
    ),
    "diverse_copy": lambda mp: mp.setattr(
        regress.colorization, "_diverse_copy", lambda d, _r: bytearray(d)
    ),
    "partial_parse": lambda mp: mp.setattr(
        regress.tree_mutator, "_interesting_positions", lambda _d: []
    ),
    "crc_checksum": lambda mp: mp.setattr(regress, "compute_checksum", lambda *_a, **_k: -1),
    "lfsr_recover": lambda mp: mp.setattr(regress, "recover_lfsr", lambda _v, width=32: None),
    "dominators": lambda mp: mp.setattr(regress, "compute_idom", lambda _c, entry=None: {}),
    "crash_cluster": lambda mp: mp.setattr(
        regress, "cluster_crashes", lambda s, f=None, threshold=None: [[i] for i in range(len(s))]
    ),
    "cdf_walk": lambda mp: mp.setattr(
        regress.edge_tracker, "_cdf_norms", lambda _a, _b: (0.0, 0.0, 0.0)
    ),
    "checksum_state": lambda mp: mp.setattr(regress.acl, "CHECKSUM_STATE_BYTES_MAX", -1),
    "format_field_limits": lambda mp: mp.setattr(
        regress, "_format_mutators", lambda: [("planted", _RaisingMutator)]
    ),
    "regime_state": lambda mp: mp.setattr(
        regress.CoverageRegimeDetector, "save", lambda s: {"history": list(s._regime_history)}
    ),
    "key16_collision": lambda mp: mp.setattr(regress.fs, "free_slot", lambda dest, _data: dest),
    "crash_replace": _break_crash_evict,
    "symlink_victim": lambda mp: mp.setattr(regress.fs, "_is_full_seed", lambda f, _b: f.is_file()),
    "resume_crash_sigs": lambda mp: mp.setattr(regress.fs, "_sidecar_sig", lambda _p: None),
    "sig_frames": lambda mp: mp.setattr(regress.sanitizer, "_is_runtime", lambda _f: False),
    "hang_dedup": lambda mp: mp.setattr(regress.CorpusManager, "_hang_is_novel", lambda _s: True),
    "stderr_spoof": lambda mp: mp.setattr(
        regress.runner,
        "stderr_crash_marker",
        lambda _rc, s: next((m for m in regress.CRASH_STDERR_MARKERS if m in s), None),
    ),
    "pickle_memo": lambda mp: mp.setattr(regress.state_store, "bad_memo_index", lambda _fh: None),
    "state_allowlist": lambda mp: mp.setattr(
        regress.state_store, "allowed_global", lambda _m, _n, extra=frozenset(): True
    ),
    "nest_depth": _break_nest_cap,
    "avi_roundtrip": lambda mp: mp.setattr(
        regress.magicyuv.AviChunk,
        "to_bytes",
        lambda c: c.fourcc + c.chunk_size.to_bytes(4, "little") + c.data,
    ),
    "tiff_endian": _break_tiff_endian,
    "comp_algo": lambda mp: mp.setattr(
        regress.mkv_codec_cfg,
        "_comp_algo_positions",
        lambda e: [i for i in range(len(e.data) - 1) if e.data[i : i + 2] == b"\x42\x54"],
    ),
    "elf_shdr": lambda mp: mp.setattr(targets.elf, "_SHDR_FULL", targets.elf._ELF64_SHDR_MIN),
    "ks_rescale": _break_ks_rescale,
    "replicator_floor": lambda mp: mp.setattr(regress, "ReplicatorScheduler", _AbsoluteFloor),
    "crash_record": lambda mp: mp.setattr(regress.crash_symbols, "_parse_frame", _split_frame),
    "rp_gamma": lambda mp: mp.setattr(
        RandPool, "gammavariate_array", lambda s, a, b: s._rng.gamma(a) / regress.np.asarray(b)
    ),
    "rp_nonfinite": lambda mp: mp.setattr(RandPool, "weighted_choice", lambda _s, q, _w: q[-1]),
    "rp_int64": lambda mp: mp.setattr(
        RandPool, "randint_list", lambda s, a, b, n: [s.randint(a, b) - (1 << 64) for _ in range(n)]
    ),
    "rp_clone": lambda mp: mp.setattr(RandPool, "__deepcopy__", _raise(TypeError)),
}


class TestRegress:
    @pytest.mark.parametrize("name", sorted(regress.REGRESSION_MUTATORS))
    def test_control_passes_on_current_tree(self, name, tmp_path):
        for seed in range(5):
            assert regress.run_regression(name, RandPool(seed), tmp_path) is None

    def test_falsify_none_offset_bug_detected(self, monkeypatch, tmp_path):
        # Reintroduce the 2026-11-19 crash: span-scan a None offset.
        def buggy(self, entry):
            for h in self.hypotheses:
                if h.offset <= entry.mutation_offset < h.offset + h.width:
                    return True
            return None

        monkeypatch.setattr(FormatCluster, "_predict_effect", buggy)

        details = [regress.run_regression("none_offset", RandPool(s), tmp_path) for s in range(5)]

        assert any(d and "TypeError" in d for d in details)

    def test_falsify_flood_bound_detected(self, monkeypatch, tmp_path):
        from fuzzer_tool.core.analyzers import analyzer_format_learner as afl

        # Cap shrunk below what the oracle reads -> bound appears violated.
        monkeypatch.setattr(regress, "_flood_cap", lambda: afl.MAX_TRACKED_SIGNATURES - 1)
        monkeypatch.setattr(afl, "MAX_TRACKED_SIGNATURES", 4)

        detail = regress.run_regression("mg_flood", RandPool(0), tmp_path)

        assert detail is not None

    @pytest.mark.parametrize("name", sorted(_BREAKERS))
    def test_falsify_reintroduced_bug_detected(self, name, monkeypatch, tmp_path):
        # Each breaker fails every case of its class, so one seed is exact.
        _BREAKERS[name](monkeypatch)

        assert regress.run_regression(name, RandPool(0), tmp_path) is not None

    @pytest.mark.parametrize("name", sorted(regress.REGRESSION_MUTATORS))
    def test_adversarial_extreme_seed_is_fast(self, name, tmp_path):
        # Mutators run inside the campaign loop: clean and cheap at any seed.
        started = time.monotonic()

        assert regress.run_regression(name, RandPool(SEED_MAX), tmp_path) is None
        assert time.monotonic() - started < REGRESS_CASE_BUDGET_S

    def test_control_hash_references_match_spec_vectors(self):
        # Hard Rule 46: the oracles' own reference hashes must hit known answers.
        assert regress._ref_xxh32(b"abc") == XXH32_ABC
        assert regress._ref_xxh64(XXH64_TEXT) == XXH64_TEXT_DIGEST
        assert regress._ref_murmur3(b"", 0) == 0
        assert regress._ref_murmur3(b"hello", 0) == MURMUR3_HELLO
        assert regress._ref_crc(b"123456789", *CRC32_PARAMS) == CRC32_CHECK


# ── driver ───────────────────────────────────────────────────────────────────


class TestDriver:
    def test_unknown_suite_rejected(self):
        drv = _load_driver()

        with pytest.raises(SystemExit):
            drv.main(["nosuch"])

    def test_adversarial_unknown_kind_rejected(self):
        drv = _load_driver()

        with pytest.raises(SystemExit):
            drv.main(["mutate", "--kinds", "bogus"])

    @pytest.mark.parametrize("kinds", ["", ",", ",,"])
    def test_regression_empty_kinds_rejected(self, kinds):
        with pytest.raises(SystemExit):
            _load_driver().main(["mutate", "--kinds", kinds])

    def test_regression_replay_unreadable(self, tmp_path, capsys):
        (tmp_path / "state__dir.pkl").mkdir()

        for name in ("state__missing.pkl", "state__dir.pkl"):
            assert _load_driver().main(["--replay", str(tmp_path / name)]) == 2
            assert "cannot read" in capsys.readouterr().out

    def test_regression_repeated_suite_runs_once(self, capsys):
        assert _load_driver().main(["learner", "learner"]) == 0
        assert capsys.readouterr().out.count("[learner]") == 1

    def test_regression_logging_state_restored(self):
        # A leaked logging.disable() silenced caplog in every later test.
        before = (logging.root.manager.disable, list(warnings.filters))

        _load_driver().main(["learner"])

        assert (logging.root.manager.disable, list(warnings.filters)) == before

    def test_fixed_suites_clean(self, tmp_path, capsys):
        drv = _load_driver()

        rc = drv.main(["elf", "ops", "--verbose", "--crash-dir", str(tmp_path / "c")])

        assert rc == 0
        assert "TOTAL: 0 failure(s)" in capsys.readouterr().out
