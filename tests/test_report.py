"""Tests for report.py — explainability report generation."""

import json
import tempfile
from array import array
from pathlib import Path
from unittest.mock import MagicMock

from fuzzer_tool.core.crash_metadata import configure_crash_cluster
from fuzzer_tool.services.report import generate_report


def _make_mock_fuzzer(**overrides):
    """Create a minimal mock Fuzzer for report testing."""
    f = MagicMock()
    f.target = "targets/png_read_afl.so"
    f.exec_count = 1000
    f.crash_count = 5
    f.timeout_count = 2
    f.corpus = [b"seed1", b"seed2"]
    f.max_len = 4096
    f.map_size = 65536
    f.timeout = 5.0
    f.file_mode = True
    f.target_args = []
    f.invocation = "fuzzer-tool fuzz --report - targets/png_read_afl.so"
    f.seed = 42
    f._power_schedule = "base"
    f.mutations_per_input = 8
    f.resume = False
    f.multi_targets = None
    f.extra_crash_codes = set()
    f.asan_target = None
    f.ubsan_target = None
    f.use_coverage = True
    f._inprocess_runner = MagicMock()
    f._inprocess_runner.direct = False
    f._inprocess_runner._persistent = None
    f._inprocess_runner._bitmap_out = None
    f._inprocess_runner.coverage_env_id = "12345"
    f._inprocess_runner.shm_size = 65536
    f._inprocess_runner.read_bitmap.return_value = None
    f.crash_sigs = {"sig1": 3, "sig2": 2}
    f.crash_frames = {"sig1": ["a()", "b()"]}
    f.seed_meta = {b"seed1": {"lineage_depth": 1}, b"seed2": {"lineage_depth": 0}}
    f.op_counts = {"harm": 100, "bit_flip": 50}
    f.op_success = {"harm": 10, "bit_flip": 5}
    f._corpus_size_history = [100, 200, 300]
    f._discovery_execs = array("Q", (100, 200, 300))
    f._discovery_edges = array("Q", (10, 15, 18))
    f._discovery_timestamps = array("d", (1000.0, 2000.0, 3000.0))
    f._duplicate_reject_count = 3
    f._total_corpus_attempts = 10
    f._crash_replays = {}
    f.replay_n = 0
    f._peak_rss = 29000
    f._peak_eps = 33.7
    f._pruned_count = 0
    f._crash_rate_execs = array("Q", (100, 200, 300))
    f._crash_rate_counts = array("Q", (5, 12, 18))
    f.start_time = 0.0
    f._use_shapley = False  # a truthy Mock would unpack escape_resilience()
    f.markov = MagicMock()
    f.markov.is_trained.return_value = True
    f.markov.codelength_ratio.return_value = 3.5
    f.markov.corpus_perplexity.return_value = {
        "mean": 12.0,
        "median": 10.0,
        "p10": 5.0,
        "p90": 20.0,
        "low_surprise_count": 1,
        "high_surprise_count": 0,
    }
    f.mc = None
    f._mopt = None
    f._replicator = None
    f.markov_trained = True
    f._use_mi = False
    f._mi = None
    f._use_transfer_entropy = False
    f._te = None
    f._secretary = False
    f._corpus_secretary = None
    f._anneal_budget = 0
    f._anneal_progress = 0.0
    f.grammar = None
    f.dictionary = [b"\x89PNG"]
    f.shm_cov = MagicMock()
    f.shm_cov.cumulative_edges = 18
    f.shm_cov.size = 65536
    seen = bytearray(65536)
    for i in [100, 101, 102, 200]:
        seen[i] = 1
    f.shm_cov._seen = seen
    f.ptrace_cov = None
    f._edge_tracker = MagicMock()
    f._edge_tracker.cumulative_edges = set(range(18))
    f._edge_tracker._global_edge_hits = {i: 2 for i in range(18)}
    f._edge_tracker.map_size = 65536
    f._edge_tracker.seed_hit_counts = {"a": {1: 5, 2: 3}, "b": {3: 4}}
    f._edge_tracker.seed_edges = {"a": {1, 2}, "b": {3}}
    f._edge_tracker.edge_rarity_stats.return_value = {
        "total": 18,
        "singleton": 3,
        "cold": 5,
        "warm": 7,
        "hot": 3,
        "avg_seeds_per_edge": 1.4,
    }
    f._edge_tracker.seed_uniqueness.return_value = {"a": 2, "b": 1}
    f._edge_tracker.edge_lifetime_stats.return_value = {"median": 40, "mean": 52.5, "max": 300}
    f._edge_tracker.edge_cooccurrence.return_value = [(1, 2, 0.8)]
    f._edge_tracker.good_turing_estimate.return_value = {
        "n": 18,
        "n1": 5,
        "n2": 2,
        "estimated_undiscovered": 6,
        "saturation": 0.75,
        "confidence": "medium",
    }
    f._edge_tracker.bitmap_density.return_value = 0.0003
    f._edge_tracker.compute_corpus_diversity.return_value = 100.0
    f._exec_time_tracker = MagicMock()
    f._exec_time_tracker.count = 100
    f._exec_time_tracker.mean_crps.return_value = 0.005
    f._exec_time_tracker.crps_trend.return_value = 0.0001
    f._exec_time_tracker.p50 = 0.008
    f._exec_time_tracker.p99 = 0.015
    f._exec_time_tracker.suggested_timeout.return_value = 0.07
    f.discovery_rate = MagicMock(return_value=50.0)
    # A blanket MagicMock answers comparison_stats()/total_comparisons() with
    # more MagicMocks, which is not what any real collector returns and hides
    # shape errors behind a mock that agrees with everything. Give the
    # comparison-profile section real data to render.
    f._cmplog = MagicMock()
    f._cmplog.tokens = [b"tok"]
    f._cmplog.pairs = [(b"a", b"b")]
    f._cmplog.comparison_stats.return_value = {
        "memcmp": (1200, 3),
        "trace_switch": (40, 12),
    }
    f._cmplog.total_comparisons.return_value = (1240, 15)
    for k, v in overrides.items():
        setattr(f, k, v)
    return f


class TestReportSections:
    def test_generate_report_returns_string(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert isinstance(report, str)
        assert "FUZZING REPORT" in report

    def test_run_summary_present(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Run Summary" in report
        assert "1,000" in report

    def test_good_turing_present(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Chao2 Coverage Estimation" in report
        assert "18" in report

    def test_mutation_effectiveness(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Mutation Effectiveness" in report

    def test_mdl_codelength_present(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Markov Model Quality" in report
        assert "Perplexity" in report

    def test_corpus_health_present(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Corpus Health" in report
        assert "Lineage depth" in report

    def test_execution_time_present(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Execution Time Analysis" in report

    def test_edge_map_analysis(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Edge Map Regions" in report

    def test_crash_analysis_empty_dir(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        # No crash files — section should be empty or absent
        assert "Crash Analysis" not in report

    def test_disk_footprint(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            # Seeds live under a subdirectory, matching load_corpus()
            Path(td, "seeds").mkdir()
            Path(td, "seeds", "seed.bin").write_bytes(b"hello")
            report = generate_report(f, td, td)
        assert "Disk Footprint" in report

    def test_disk_footprint_ignores_state_file(self):
        """State files at the corpus root are not seeds and must not be counted."""
        from fuzzer_tool.services.report import _disk_footprint

        with tempfile.TemporaryDirectory() as td:
            Path(td, "seeds").mkdir()
            Path(td, "seeds", "seed.bin").write_bytes(b"x" * 40)
            Path(td, "state.pkl.gz").write_bytes(b"x" * 2_000_000)
            result = _disk_footprint(td)
        assert "Corpus files:    1" in result
        assert "MB" not in result

    def test_bandit_calibration_absent_when_no_mc(self):
        f = _make_mock_fuzzer(mc=None)
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Bandit Calibration" not in report

    def test_crash_reproducibility_absent_when_empty(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Crash Reproducibility" not in report

    def test_no_shm_cov_no_crash(self):
        f = _make_mock_fuzzer(shm_cov=None, ptrace_cov=None)
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Coverage Analysis" not in report

    def test_empty_edge_tracker_no_good_turing(self):
        f = _make_mock_fuzzer()
        f._edge_tracker.good_turing_estimate.return_value = {
            "n": 0,
            "n1": 0,
            "n2": 0,
            "estimated_undiscovered": 0,
            "saturation": 0.0,
            "confidence": "low",
        }
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Good-Turing" not in report

    def test_coverage_posterior_absent_on_plain_mock(self):
        """A MagicMock fuzzer answers ``_coverage_posterior`` with another
        Mock, so verdict() returns a Mock -- the section must degrade to
        absent, not render a Mock (same discipline as the Kuramoto block)."""
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Coverage Posterior" not in report

    def test_coverage_posterior_present_with_data(self):
        from fuzzer_tool.core.analyzers.analyzer_coverage_posterior import CoveragePosteriorMonitor

        f = _make_mock_fuzzer()
        m = CoveragePosteriorMonitor(min_pairs=1)
        # Deterministic stream: forecast 0.8, 16 of 20 intervals discover.
        m.tick({"discovery_probability": 0.8, "n": 100, "m": 12, "saturation": 0.8}, True)
        for o in [True] * 16 + [False] * 4:
            m.tick({"discovery_probability": 0.8, "n": 100, "m": 12, "saturation": 0.8}, o)
        f._coverage_posterior = m
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Coverage Posterior Calibration" in report
        assert "Out-of-model mass" in report
        assert "20.0%" in report  # 1 - saturation 0.8


class TestReportBranchCoverage:
    def test_coverage_growth_timeline(self):
        """Growth comes from coverage_timeline: [[exec, edges], ...]."""
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            f.corpus_dir = td
            timeline = [[10, 5], [100, 42], [250, 77], [300, 80]]
            et = {
                "cumulative_edges": list(range(80)),
                "coverage_timeline": timeline,
                "seed_edges": {},
            }
            Path(td, "edge_tracker.json").write_text(json.dumps(et))
            report = generate_report(f, td, td)
        assert "Coverage growth" in report
        # Milestone 100 must report the edge count at exec 100, not 100 edges
        assert "iter    100:     42 edges" in report
        # Final marker appears exactly once, at the last observed exec count
        assert report.count("(final)") == 1
        assert "iter    300:     80 edges (final)" in report
        # Milestones beyond the run are not invented
        assert "iter    500" not in report

    def test_coverage_growth_ignores_edge_id_list(self):
        """Without a timeline there is no growth series to print."""
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            f.corpus_dir = td
            et = {"cumulative_edges": list(range(3566)), "seed_edges": {}}
            Path(td, "edge_tracker.json").write_text(json.dumps(et))
            report = generate_report(f, td, td)
        assert "Coverage growth" not in report

    def test_mutation_effectiveness_empty(self):
        """Line 120: empty op_counts returns empty."""
        from fuzzer_tool.services.report import _mutation_effectiveness

        f = _make_mock_fuzzer(op_counts={}, op_success={})
        result = _mutation_effectiveness(f)
        assert result == ""

    def test_mdl_not_trained(self):
        """Lines 144: markov not trained → empty."""
        from fuzzer_tool.services.report import _mdl_codelength

        f = _make_mock_fuzzer()
        f.markov.is_trained.return_value = False
        result = _mdl_codelength(f)
        assert result == ""

    def test_mdl_empty_corpus(self):
        """Line 146: empty corpus → empty."""
        from fuzzer_tool.services.report import _mdl_codelength

        f = _make_mock_fuzzer(corpus=[])
        result = _mdl_codelength(f)
        assert result == ""

    def test_seed_contribution_with_coverage(self):
        """Lines 201-217: seed contribution with coverage data."""
        from fuzzer_tool.services.report import _seed_contribution

        f = _make_mock_fuzzer()
        f.seed_meta = {
            b"alpha": {"coverage_edges": 10, "fuzz_count": 5},
            b"beta": {"coverage_edges": 3, "fuzz_count": 10},
        }
        result = _seed_contribution(f)
        assert "Seed Contribution" in result
        assert "10" in result

    def test_seed_contribution_no_coverage(self):
        """Line 194-196: seed with zero coverage → not ranked."""
        from fuzzer_tool.services.report import _seed_contribution

        f = _make_mock_fuzzer()
        f.seed_meta = {b"seed": {"coverage_edges": 0, "fuzz_count": 10}}
        result = _seed_contribution(f)
        assert result == ""

    def test_corpus_overview_empty_dir(self):
        """Line 223: non-existent dir → empty."""
        from fuzzer_tool.services.report import _corpus_overview

        f = _make_mock_fuzzer()
        result = _corpus_overview(f, "/nonexistent/dir")
        assert result == ""

    def test_corpus_overview_various_sizes(self):
        """Lines 248-255: size distribution buckets.

        Files must live under a subdirectory of corpus_dir (mirroring
        load_corpus()'s actual layout, e.g. seeds/xx/id_*) -- files
        directly at the corpus root are never real seeds; see
        test_corpus_overview_excludes_state_pkl below.
        """
        from fuzzer_tool.services.report import _corpus_overview

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            seeds = Path(td, "seeds")
            seeds.mkdir()
            Path(seeds, "tiny.bin").write_bytes(b"x" * 50)
            Path(seeds, "small.bin").write_bytes(b"x" * 500)
            Path(seeds, "medium.bin").write_bytes(b"x" * 5000)
            Path(seeds, "large.bin").write_bytes(b"x" * 50000)
            Path(seeds, "huge.bin").write_bytes(b"x" * 200000)
            Path(seeds, "delta_abc.json").write_text("{}")
            result = _corpus_overview(f, td)
        assert "<100B" in result
        assert "100B-1KB" in result
        assert "1KB-10KB" in result
        assert "10KB-100KB" in result
        assert ">100KB" in result
        assert "Files:           5" in result  # delta_*.json excluded

    def test_corpus_overview_excludes_state_pkl(self):
        """Regression: state.pkl.gz (the unified fuzzer state file) sits
        directly at corpus_dir's root -- load_corpus() never reads it
        (it only walks subdirectories), but the old _corpus_overview did
        a flat p.iterdir() on corpus_dir itself, so a run with no real
        seeds loaded yet would report state.pkl.gz as "1 corpus file, N
        MB" and make a multi-MB internal state dump look like an
        oversized seed. Real seeds (small, under seeds/) must be counted
        instead, and the root-level state file excluded entirely.
        """
        from fuzzer_tool.services.report import _corpus_overview

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            # state.pkl.gz directly at corpus root, several MB -- as
            # written by core/state_store.py at shutdown.
            Path(td, "state.pkl.gz").write_bytes(b"\x00" * (5 * 1024 * 1024))
            seeds = Path(td, "seeds", "b0")
            seeds.mkdir(parents=True)
            Path(seeds, "id_b085973aa9d977fe").write_bytes(b"P" * 64000)
            result = _corpus_overview(f, td)

        assert "Files:           1" in result
        assert "MB" not in result.split("Total size:")[1].split("\n")[0]
        assert "62.5KB" in result  # the real seed's actual size, not several MB

    def test_corpus_overview_ignores_pruned_dir(self):
        """pruned/ is excluded, mirroring load_corpus()."""
        from fuzzer_tool.services.report import _corpus_overview

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            seeds = Path(td, "seeds")
            seeds.mkdir()
            Path(seeds, "kept.bin").write_bytes(b"x" * 100)
            pruned = Path(td, "seeds", "pruned")
            pruned.mkdir()
            Path(pruned, "state_junk.bin").write_bytes(b"y" * (2 * 1024 * 1024))
            result = _corpus_overview(f, td)
        assert "Files:           1" in result

    def test_crash_analysis_with_crashes(self):
        """Lines 268-294: crash analysis with files."""
        from fuzzer_tool.services.report import _crash_analysis

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "crash1.bin").write_bytes(b"A" * 100)
            Path(td, "crash2.bin").write_bytes(b"B" * 100)
            Path(td, "crash3.bin").write_bytes(b"C" * 50)
            result = _crash_analysis(f, td)
        assert "Crash Analysis" in result
        assert "3" in result

    def test_crash_analysis_empty(self):
        """Line 268: empty crashes dir."""
        from fuzzer_tool.services.report import _crash_analysis

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            result = _crash_analysis(f, td)
        assert result == ""

    def test_crash_reproducibility_with_data(self):
        """Lines 322-334: crash reproducibility with replays."""
        from fuzzer_tool.services.report import _crash_reproducibility
        from fuzzer_tool.services.stats_reporter import ReplayOutcome

        hit, miss = ReplayOutcome.CRASHED, ReplayOutcome.CLEAN
        f = _make_mock_fuzzer()
        f.replay_n = 3
        f._crash_replays = {"sig1": [hit, hit, hit], "sig2": [hit, hit, miss]}
        result = _crash_reproducibility(f)
        assert "Reproducibility" in result
        assert "100%" in result

    def test_disk_footprint_empty(self):
        """Line 340: empty corpus dir."""
        from fuzzer_tool.services.report import _disk_footprint

        with tempfile.TemporaryDirectory() as td:
            result = _disk_footprint(td)
        assert result == ""

    def test_disk_footprint_with_small_files(self):
        """Lines 354-356: small/large file split."""
        from fuzzer_tool.services.report import _disk_footprint

        with tempfile.TemporaryDirectory() as td:
            Path(td, "seeds").mkdir()
            Path(td, "seeds", "tiny.bin").write_bytes(b"x" * 50)
            Path(td, "seeds", "big.bin").write_bytes(b"x" * 500)
            result = _disk_footprint(td)
        assert "Small" in result
        assert "Large" in result
        assert "1 file " in result  # singular, not "1 files"

    def test_bandit_calibration_with_data(self):
        """Lines 363-377: bandit calibration with Brier score."""
        from fuzzer_tool.services.report import _bandit_calibration

        f = _make_mock_fuzzer()
        f.mc = MagicMock()
        f.mc_bandit = True
        f.mc.brier_score.return_value = 0.15
        f.mc.calibration_report.return_value = {"50-60%": (0.55, 0.60, 42)}
        result = _bandit_calibration(f)
        assert "Bandit Calibration" in result
        assert "0.15" in result

    def test_bandit_calibration_zero_brier(self):
        """Line 364: zero Brier score → empty."""
        from fuzzer_tool.services.report import _bandit_calibration

        f = _make_mock_fuzzer()
        f.mc = MagicMock()
        f.mc_bandit = True
        f.mc.brier_score.return_value = 0.0
        result = _bandit_calibration(f)
        assert result == ""

    def test_execution_time_warning(self):
        """Line 395: CRPS rising → warning."""
        from fuzzer_tool.services.report import _execution_time_analysis

        f = _make_mock_fuzzer()
        f._exec_time_tracker.crps_trend.return_value = 0.01
        result = _execution_time_analysis(f)
        assert "WARNING" in result

    def test_execution_time_few_observations(self):
        """Line 383: fewer than 10 observations → empty."""
        from fuzzer_tool.services.report import _execution_time_analysis

        f = _make_mock_fuzzer()
        f._exec_time_tracker.count = 5
        result = _execution_time_analysis(f)
        assert result == ""

    def test_crash_exploitability_with_metadata(self):
        """Lines 442-460: crash exploitability from JSON metadata."""
        from fuzzer_tool.services.report import _crash_exploitability

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "crash1.json").write_text(json.dumps({"exploitability": "HIGH"}))
            Path(td, "crash2.json").write_text(json.dumps({"exploitability": "LOW"}))
            result = _crash_exploitability(f, td)
        assert "Exploitability" in result
        assert "HIGH" in result

    def test_crash_exploitability_corrupt_json(self):
        """Line 450: corrupt JSON → skip."""
        from fuzzer_tool.services.report import _crash_exploitability

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "bad.json").write_text("not json {{{")
            result = _crash_exploitability(f, td)
        assert result == ""

    def test_crash_exploitability_nonexistent_dir(self):
        """Line 442: non-existent crashes dir → empty."""
        from fuzzer_tool.services.report import _crash_exploitability

        f = _make_mock_fuzzer()
        result = _crash_exploitability(f, "/nonexistent")
        assert result == ""

    def test_edge_map_empty_seen(self):
        """Line 469: no edges seen → empty."""
        from fuzzer_tool.services.report import _edge_map_analysis

        f = _make_mock_fuzzer()
        f.shm_cov._seen = bytearray(65536)
        result = _edge_map_analysis(f)
        assert result == ""

    def test_edge_map_no_shm_cov(self):
        """Line 464: no shm_cov → empty."""
        from fuzzer_tool.services.report import _edge_map_analysis

        f = _make_mock_fuzzer(shm_cov=None)
        result = _edge_map_analysis(f)
        assert result == ""

    def test_edge_map_end_of_sequence(self):
        """Line 483: edge runs to end of map."""
        from fuzzer_tool.services.report import _edge_map_analysis

        f = _make_mock_fuzzer()
        seen = bytearray(65536)
        seen[65530] = 1
        seen[65535] = 1
        f.shm_cov._seen = seen
        result = _edge_map_analysis(f)
        assert "Edge Map Regions" in result

    def test_human_size_mb(self):
        """Lines 505-508: MB path."""
        from fuzzer_tool.services.report import _human_size

        assert _human_size(2 * 1024 * 1024) == "2.0MB"


class TestReportExecLine:
    def test_file_mode_with_placeholder(self):
        from fuzzer_tool.services.report import _target_exec_line

        f = _make_mock_fuzzer(file_mode=True, target_args=["-f", "{file}"])
        assert _target_exec_line(f) == "targets/png_read_afl.so -f @@"

    def test_file_mode_no_args(self):
        from fuzzer_tool.services.report import _target_exec_line

        f = _make_mock_fuzzer(file_mode=True, target_args=[])
        assert _target_exec_line(f) == "targets/png_read_afl.so @@"

    def test_stdin_mode(self):
        from fuzzer_tool.services.report import _target_exec_line

        f = _make_mock_fuzzer(file_mode=False, target_args=["-x"])
        assert _target_exec_line(f) == "targets/png_read_afl.so -x"

    def test_stdin_mode_no_args(self):
        from fuzzer_tool.services.report import _target_exec_line

        f = _make_mock_fuzzer(file_mode=False, target_args=[])
        assert _target_exec_line(f) == "targets/png_read_afl.so"

    def test_run_summary_includes_exec_line_and_invocation(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Exec line:" in report
        assert "targets/png_read_afl.so @@" in report
        assert "Invocation:" in report
        assert "fuzzer-tool fuzz --report - targets/png_read_afl.so" in report
        assert "Input mode:" in report

    def test_run_summary_no_invocation_attr(self):
        f = _make_mock_fuzzer(invocation="")
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Exec line:" in report
        assert "Invocation:" not in report

    def test_run_summary_includes_rng_health(self):
        from fuzzer_tool.core.rand_pool import RandPool

        f = _make_mock_fuzzer()
        f._rng = RandPool(seed=42)
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "RNG health:" in report


class TestReportConfiguration:
    def test_configuration_section_present(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "--- Configuration ---" in report
        assert "Seed" in report
        assert "Schedule" in report
        assert "Mutations/input" in report
        assert "Map size" in report

    def test_configuration_marks_none_values(self):
        """Knobs left at None do not produce rows; False flags still do."""
        from fuzzer_tool.services.report import _configuration

        f = _make_mock_fuzzer(
            seed=None,
            _power_schedule=None,
            mutations_per_input=None,
            multi_targets=None,
            extra_crash_codes=None,
            asan_target=None,
            ubsan_target=None,
            dictionary=None,
            grammar=None,
            markov_trained=False,
        )
        section = _configuration(f)
        assert "Seed" not in section
        assert "Mutations/input" not in section
        assert "Multi-target" not in section
        # False flags and scalar knobs are still rendered
        assert "Resume" in section
        assert "Map size" in section


class TestReportCrashSignatures:
    def test_crash_signatures_section(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "--- Crash Signatures ---" in report
        assert "3x  sig1" in report
        assert "2x  sig2" in report

    def test_crash_signatures_include_frames(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "3x  sig1  a() -> b()" in report

    def test_crash_signatures_absent_when_empty(self):
        f = _make_mock_fuzzer(crash_sigs={})
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "--- Crash Signatures ---" not in report

    def test_crash_signatures_clustered_by_stack_similarity(self):
        f = _make_mock_fuzzer(
            crash_sigs={"ASAN:heap-buffer-overflow@parse@main:100": 3, "sig2": 2},
            crash_frames={
                "ASAN:heap-buffer-overflow@parse@main:100": ["parse()", "main()"],
                "sig2": ["parse()", "main()"],
            },
        )
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Clustered by stack similarity" in report
        assert "1 likely distinct bug(s)" in report

    def test_crash_cluster_gini_two_singletons(self):
        """Default fixture has 2 dissimilar sigs -> 2 singleton clusters
        with occurrence totals [3, 2]; Gini over those totals is 0.1."""
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Crash-cluster Gini: 0.10 (2 distinct bug(s)" in report

    def test_crash_cluster_gini_absent_for_single_cluster(self):
        """Only one cluster overall -> nothing to be unequal about."""
        f = _make_mock_fuzzer(
            crash_sigs={"ASAN:heap-buffer-overflow@parse@main:100": 3, "sig2": 2},
            crash_frames={
                "ASAN:heap-buffer-overflow@parse@main:100": ["parse()", "main()"],
                "sig2": ["parse()", "main()"],
            },
        )
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Crash-cluster Gini" not in report

    def test_crash_cluster_gini_weighted_by_occurrence_not_signature_count(self):
        """Gini is over each cluster's summed crash count, not how many
        distinct signatures merged into it -- a 2-signature cluster with
        few total crashes can still be the smaller side of the split."""
        f = _make_mock_fuzzer(
            crash_sigs={
                "ASAN:heap-buffer-overflow@parse@main:100": 3,
                "sig2": 2,
                "sig3": 100,
            },
            crash_frames={
                "ASAN:heap-buffer-overflow@parse@main:100": ["parse()", "main()"],
                "sig2": ["parse()", "main()"],
                "sig3": ["totally_different()"],
            },
        )
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Crash-cluster Gini: 0.45 (2 distinct bug(s)" in report

    def test_crash_signatures_not_clustered_when_dissimilar(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Clustered by stack similarity" not in report

    def test_crash_signatures_chained_cluster_is_flagged(self):
        """A single-linkage chain (A~B~C, A!~C) must surface a CHAINED note.

        report.py always builds a frame_lists entry per signature (even an
        empty one), so cluster_crashes always takes the frame-similarity
        path here rather than the signature-Levenshtein path -- unlike
        test_chained_cluster_diagnostic.py, which calls cluster_crashes
        directly with frame_lists=None. This fixture mirrors that: A--B and
        B--C each clear the 0.7 cluster threshold at the frame level, while
        A--C sits at the token-edit-distance ceiling the triangle
        inequality allows for 8-token frames (0.50) -- right at, not below,
        the default 0.5 core threshold, so this test loosens it to 0.55 to
        demonstrate the flag firing through the real report path.
        """
        a_frames = ["a"] * 8
        b_frames = ["a"] * 6 + ["b"] * 2
        c_frames = ["c"] * 2 + ["a"] * 4 + ["b"] * 2
        f = _make_mock_fuzzer(
            crash_sigs={"sigA": 1, "sigB": 1, "sigC": 1},
            crash_frames={"sigA": a_frames, "sigB": b_frames, "sigC": c_frames},
        )
        try:
            configure_crash_cluster(threshold=0.7, core_threshold=0.55)
            with tempfile.TemporaryDirectory() as td:
                report = generate_report(f, td, td)
        finally:
            configure_crash_cluster(threshold=0.7, core_threshold=0.5)
        assert "Clustered by stack similarity" in report
        assert "1 likely distinct bug(s)" in report
        assert "CHAINED" in report
        assert "0.50" in report

    def test_crash_signatures_tight_cluster_is_not_flagged(self):
        """A cluster where every pair is close must not get a CHAINED note."""
        f = _make_mock_fuzzer(
            crash_sigs={"ASAN:heap-buffer-overflow@parse@main:100": 3, "sig2": 2},
            crash_frames={
                "ASAN:heap-buffer-overflow@parse@main:100": ["parse()", "main()"],
                "sig2": ["parse()", "main()"],
            },
        )
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Clustered by stack similarity" in report
        assert "CHAINED" not in report

    def test_coverage_analysis_without_seen_attribute(self):
        """Regression: _coverage_analysis must use cumulative_edges, not _seen."""
        from fuzzer_tool.services.report import _coverage_analysis

        f = _make_mock_fuzzer()
        # Simulate a real ShmCoverage object that has cumulative_edges
        # but no _seen attribute.
        del f.shm_cov._seen
        f.shm_cov.cumulative_edges = 3274
        result = _coverage_analysis(f)
        assert "Unique edges:    3274" in result
        assert "Coverage density:" in result
        assert "0.0000%" not in result

    def test_edge_map_analysis_without_seen_attribute(self):
        """Regression: _edge_map_analysis must not crash when _seen is absent."""
        from fuzzer_tool.services.report import _edge_map_analysis

        f = _make_mock_fuzzer()
        del f.shm_cov._seen
        result = _edge_map_analysis(f)
        assert result == ""


class TestComparisonProfile:
    """The per-callback fired/asserted table.

    Neither number is derivable from the CMP record stream: records carry no
    callback identity, the collector dedups multiplicity away, and satisfied
    layer-1 comparisons are dropped by the record writer on purpose.
    """

    def test_section_renders_per_callback_rows(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Comparison Profile" in report
        assert "memcmp" in report
        assert "1,200" in report

    def test_rows_ordered_by_fire_count(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert report.index("memcmp") < report.index("trace_switch")

    def test_assert_rate_is_shown(self):
        """A hot site with a near-zero assert rate is the actionable case."""
        f = _make_mock_fuzzer()
        f._cmplog.comparison_stats.return_value = {"memcmp": (1000, 250)}
        f._cmplog.total_comparisons.return_value = (1000, 250)
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "25.0%" in report

    def test_absent_when_no_counts_collected(self):
        f = _make_mock_fuzzer()
        f._cmplog.comparison_stats.return_value = {}
        f._cmplog.total_comparisons.return_value = (0, 0)
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Comparison Profile" not in report

    def test_absent_when_cmplog_disabled(self):
        f = _make_mock_fuzzer(_cmplog=None)
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "Comparison Profile" not in report


class TestReportSMT:
    def test_run_summary_includes_smt_line(self):
        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "SMT:" in report

    def test_run_summary_smt_disabled_when_attr_missing(self):
        f = _make_mock_fuzzer()
        if "_smt_solver" in f.__dict__:
            del f.__dict__["_smt_solver"]
        if "_enable_smt_z3" in f.__dict__:
            del f.__dict__["_enable_smt_z3"]
        with tempfile.TemporaryDirectory() as td:
            report = generate_report(f, td, td)
        assert "SMT:             disabled" in report

    def test_smt_solver_activity_no_solver_attr(self):
        from fuzzer_tool.services.report import _smt_solver_activity

        f = _make_mock_fuzzer()
        if "_smt_solver" in f.__dict__:
            del f.__dict__["_smt_solver"]
        result = _smt_solver_activity(f)
        assert result == ""

    def test_smt_solver_activity_no_stats(self):
        from fuzzer_tool.services.report import _smt_solver_activity

        f = _make_mock_fuzzer()
        f._smt_solver = MagicMock()
        f._smt_solver.stats = {}
        result = _smt_solver_activity(f)
        assert "SMT Solver Activity" in result
        assert "Queries attempted: 0" in result
        assert "Queries solved:    0" in result
        assert "Queries failed:   0" in result

    def test_smt_solver_activity_with_queries(self):
        from fuzzer_tool.services.report import _smt_solver_activity

        f = _make_mock_fuzzer()
        f._smt_solver = MagicMock()
        f._smt_solver.stats = {
            "queries_attempted": 10,
            "queries_solved": 7,
            "queries_failed": 2,
            "timeout": 1,
            "errors": 0,
            "max_depth": 5,
        }
        result = _smt_solver_activity(f)
        assert "SMT Solver Activity" in result
        assert "Queries attempted: 10" in result
        assert "Queries solved:    7" in result
        assert "Queries failed:   2" in result
        assert "enabled (no queries)" not in result


class TestReportGeneratorStats:
    def test_format_seed_generator_stats_in_format_learning(self):
        from fuzzer_tool.services.report import _format_learning

        f = _make_mock_fuzzer()
        f._format_seed_generator = MagicMock()
        f._format_seed_generator.generator_stats = {
            "total_seeds_generated": 7,
            "generation_attempt_count": 9,
            "successful_attempts": 7,
            "field_confidences": [0.9, 0.7, 0.4],
            "last_generated_seed_offset": 4,
            "last_generated_seed_width": 2,
            "last_generated_field_type": "length",
            "last_generated_strategy": "len_le_1",
            "field_types_used": {"length": 4, "crc": 3},
        }
        result = _format_learning(f)
        assert "Format Seed Generator:" in result
        assert "Total generated: 7" in result
        assert "Avg confidence:" in result
        assert "High conf (>0.8): 1" in result
        assert "Last type:       length" in result

    def test_evolutionary_seed_generator_stats_in_fuzzing_strategy(self):
        from fuzzer_tool.services.report import _fuzzing_strategy

        f = _make_mock_fuzzer()
        f.markov_trained = False  # avoid MagicMock auto-attr conflicts

        f.ga = MagicMock(spec=["generator_stats"])
        f.ga.generator_stats = {
            "generation": 3,
            "population_size": 12,
            "best_fitness": 0.87,
            "avg_fitness": 0.42,
            "species_count": 5,
            "iterations_since_gen": 17,
            "crossover_rate": 0.7,
            "mutation_rate": 0.3,
            "elite_fraction": 0.1,
        }
        f.qea = MagicMock(spec=["generator_stats"])
        f.qea.generator_stats = {
            "generation": 2,
            "population_size": 10,
            "best_fitness": 0.75,
            "avg_fitness": 0.31,
            "species_count": 4,
            "iterations_since_gen": 11,
            "rotation_angle": 0.05,
            "mutation_prob": 0.02,
        }
        f._cmaes = MagicMock(spec=["generator_stats"])
        f._cmaes.generator_stats = {
            "generation": 1,
            "pop_size": 8,
            "step_size": 0.3,
            "generation_size": 200,
            "mu": 4,
            "sigma": 0.25,
            "eval_count": 1600,
        }

        result = _fuzzing_strategy(f)
        assert "GA seed gen:" in result
        assert "QEA seed gen:" in result
        assert "CMA-ES:" in result
        assert "gen=3" in result

    def test_seed_contribution_generation_sources(self):
        from fuzzer_tool.services.report import _seed_contribution

        f = _make_mock_fuzzer()
        f.seed_meta = {
            b"seed1": {"lineage_depth": 1, "coverage_edges": 5, "fuzz_count": 2},
            b"seed2": {"lineage_depth": 0, "coverage_edges": 3, "fuzz_count": 1},
        }
        f.ga = MagicMock(spec=["generator_stats"])
        f.ga.generator_stats = {
            "generation": 3,
            "population_size": 12,
        }
        f.qea = MagicMock(spec=["generator_stats"])
        f.qea.generator_stats = {
            "generation": 2,
            "population_size": 10,
        }
        f.markov_trained = True
        f.markov.generator_stats = {
            "contexts_seen": 512,
            "is_trained": True,
        }
        f._cmaes = MagicMock(spec=["generator_stats"])
        f._cmaes.generator_stats = {
            "generation": 1,
            "pop_size": 8,
            "sigma": 0.25,
        }
        result = _seed_contribution(f)
        assert "Seed Generation Sources:" in result
        assert "GA generated:" in result
        assert "QEA generated:" in result
        assert "Markov: contexts_seen=512" in result
        assert "CMA-ES:" in result


class TestReportInvariants:
    """Bounds that the ffmpeg_read_nosan report violated.

    Each of these is cheap enough to run on every report and would have
    caught the corresponding defect at zero runtime cost.
    """

    def test_wilson_interval_stays_in_unit_range(self):
        from fuzzer_tool.services.report import _wilson_interval

        for n, k in ((1305, 0), (1305, 4), (1305, 1305), (10, 5), (1, 0)):
            for z in (1.0, 2.0, 3.0):
                lo, hi = _wilson_interval(n, k, z)
                assert 0.0 <= lo <= hi <= 1.0, (n, k, z, lo, hi)

    def test_zero_successes_still_has_upper_bound(self):
        """0 crashes in 1305 execs is not certainty of a zero crash rate."""
        from fuzzer_tool.services.report import _wilson_interval

        lo, hi = _wilson_interval(1305, 0, 3.0)
        assert lo == 0.0
        assert hi > 0.0
        assert hi < 0.02  # rule of three: ~3/n

    def test_proportion_is_labelled_as_percent(self):
        """4/1305 must not render as the bare number 0.3065."""
        from fuzzer_tool.services.report import _format_proportion

        out = _format_proportion(1305, 4)
        assert out.startswith("0.3065%")
        assert "-" not in out.split("±1σ:")[0]

    def test_format_ci_inline_clamps_lower_bound(self):
        from fuzzer_tool.services.report import _format_ci_inline

        out = _format_ci_inline(24.4, 9.9, 19.8, 29.7, ".1f", lo_clamp=0.0)
        # Every lower bound is floored at 0; the hyphen is the range separator,
        # so check the parsed bounds rather than substring-matching a sign.
        for band in out.split("±")[1:]:
            lo = float(band.split(":")[1].split("-")[0])
            assert lo >= 0.0, band
        assert "0.0-54.1" in out

    def test_preview_is_printable_and_single_line(self):
        from fuzzer_tool.services.report import _preview

        out = _preview(b"GIF87a\x00\xff\nmoov\r\x1b[31m")
        assert "\n" not in out and "\r" not in out
        assert all(0x20 <= ord(c) < 0x7F for c in out)

    def test_histogram_bars_scale_with_count(self):
        from fuzzer_tool.services.report import _corpus_overview

        f = _make_mock_fuzzer()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "seeds").mkdir()
            for i in range(30):
                Path(td, "seeds", f"s{i}").write_bytes(b"x" * 10)
            for i in range(3):
                Path(td, "seeds", f"m{i}").write_bytes(b"x" * 500)
            out = _corpus_overview(f, td)
        rows = {line.split()[0]: line.count("#") for line in out.splitlines() if "#" in line}
        assert rows["<100B"] > rows["100B-1KB"], rows

    def test_brier_outcome_is_binary(self):
        """An unbounded reward weight must not leak into the outcome."""
        from fuzzer_tool.core.schedulers.op_monte_carlo import MonteCarloScheduler

        mc = MonteCarloScheduler()
        mc.init_arm("op")
        for _ in range(50):
            mc.record_brier("op", success=True, weight=8.7)
        assert 0.0 <= mc.brier_score() <= 1.0
        for _, outcome in mc._brier_predictions:
            assert outcome in (0.0, 1.0)

    def test_calibration_actual_is_a_frequency(self):
        from fuzzer_tool.core.schedulers.op_monte_carlo import MonteCarloScheduler

        mc = MonteCarloScheduler()
        mc.init_arm("op")
        for i in range(200):
            mc.record_brier("op", success=(i % 3 == 0), weight=5.0)
        for _bin, (pred, actual, n) in mc.calibration_report().items():
            assert 0.0 <= pred <= 1.0
            assert 0.0 <= actual <= 1.0
            assert n >= 5


class TestTemporalCorrelationReport:
    def test_aligned_streams_produce_correlation_section(self):
        from fuzzer_tool.services import report as report_mod

        f = _make_mock_fuzzer()
        f._edge_tracker._coverage_execs = array("Q", (100, 200, 300))
        f._edge_tracker._coverage_edges = array("Q", (10, 20, 30))
        f._edge_tracker._coverage_timestamps = array("d", (1.0, 2.0, 3.0))
        f._discovery_execs = array("Q", (100, 200, 300))
        f._discovery_edges = array("Q", (10, 20, 30))
        f._discovery_timestamps = array("d", (1.0, 2.0, 3.0))

        out = report_mod._temporal_correlation(f)
        assert "Temporal correlation" in out
        assert "sync points" in out

    def test_missing_timestamps_returns_empty(self):
        from fuzzer_tool.services import report as report_mod

        f = _make_mock_fuzzer()
        f._edge_tracker._coverage_execs = array("Q", (100, 200))
        f._edge_tracker._coverage_edges = array("Q", (10, 20))
        f._edge_tracker._coverage_timestamps = array("d")
        f._discovery_execs = array("Q", (100, 200))
        f._discovery_edges = array("Q", (10, 20))
        f._discovery_timestamps = array("d")

        assert report_mod._temporal_correlation(f) == ""
