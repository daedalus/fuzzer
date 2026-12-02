"""Extended unit tests for cli/commands.py — coverage improvement."""

import argparse
import contextlib
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from fuzzer_tool.cli.commands import (
    _auto_tune_timeout,
    _detect_asan,
    cmd_estimate,
    cmd_fuzz,
    cmd_import,
    cmd_minimize,
    cmd_rank,
    cmd_replay,
    cmd_tmin,
    main,
)

# CPU seconds a mocked run() burns so the 200 Hz sampler records ticks.
BURN_CPU_S = 0.1


def _burn_cpu(*_args, **_kwargs) -> None:
    end = time.process_time() + BURN_CPU_S
    while time.process_time() < end:
        pass


class TestDetectAsan:
    def test_detects_asan_binary(self, monkeypatch):
        """ASAN binary has __asan_init symbol."""
        mock_run = MagicMock(return_value=MagicMock(returncode=0, stdout=b"__asan_init"))
        monkeypatch.setattr(subprocess, "run", mock_run)
        assert _detect_asan("/fake/target") is True

    def test_no_asan(self, monkeypatch):
        """Non-ASAN binary lacks the symbol."""
        mock_run = MagicMock(return_value=MagicMock(returncode=0, stdout=b"main\nfoo"))
        monkeypatch.setattr(subprocess, "run", mock_run)
        assert _detect_asan("/fake/target") is False

    def test_nm_not_found(self, monkeypatch):
        """Graceful handling when nm is not installed."""
        monkeypatch.setattr(subprocess, "run", MagicMock(side_effect=FileNotFoundError))
        assert _detect_asan("/fake/target") is False

    def test_nm_timeout(self, monkeypatch):
        """Graceful handling when nm times out."""
        monkeypatch.setattr(
            subprocess, "run", MagicMock(side_effect=subprocess.TimeoutExpired("nm", 10))
        )
        assert _detect_asan("/fake/target") is False


class TestAutoTuneTimeout:
    def test_returns_reasonable_timeout(self, monkeypatch, tmp_path):
        """Auto-tuned timeout should be reasonable."""
        target = tmp_path / "target"
        target.write_bytes(b"\x7fELF" + b"\x00" * 100)
        target.chmod(0o755)

        mock_run = MagicMock(return_value=(0, ""))
        monkeypatch.setattr("fuzzer_tool.adapters.process.run_target_stdin", mock_run)

        timeout = _auto_tune_timeout(str(target), runs=3)
        assert 0.05 <= timeout <= 30.0


class TestCmdFuzz:
    def test_fuzz_function_exists(self):
        """cmd_fuzz should be callable."""
        assert callable(cmd_fuzz)

    def test_fuzz_help(self):
        """fuzz subcommand should accept --help."""
        result = subprocess.run(
            [sys.executable, "-m", "fuzzer_tool", "fuzz", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "fuzz" in result.stdout.lower()


class TestCmdEstimate:
    def test_estimate_help(self):
        """estimate command should accept --help."""
        result = subprocess.run(
            [sys.executable, "-m", "fuzzer_tool", "estimate", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "estimate" in result.stdout.lower()

    def test_estimate_missing_corpus_exits(self, tmp_path):
        """estimate should fail without --corpus."""
        target = tmp_path / "target"
        target.write_bytes(b"\x7fELF")
        target.chmod(0o755)

        args = argparse.Namespace(
            target=str(target),
            corpus=None,
            calibrate=100,
        )
        # Missing corpus should raise or error
        with pytest.raises((SystemExit, TypeError)):
            cmd_estimate(args)


class TestCmdImport:
    def test_import_afl(self, monkeypatch, tmp_path):
        """Import from AFL format."""
        src = tmp_path / "afl_out"
        src.mkdir()
        corpus = tmp_path / "corpus"
        crashes = tmp_path / "crashes"

        mock_import = MagicMock(return_value=(10, 5))
        monkeypatch.setattr("fuzzer_tool.services.import_corpus.import_from_afl", mock_import)

        args = argparse.Namespace(
            source_dir=str(src),
            format="afl",
            corpus=str(corpus),
            crashes=str(crashes),
        )
        result = cmd_import(args)
        assert result == 0
        mock_import.assert_called_once()

    def test_import_libfuzzer(self, monkeypatch, tmp_path):
        """Import from libFuzzer format."""
        src = tmp_path / "libfuzzer_out"
        src.mkdir()
        corpus = tmp_path / "corpus"

        mock_import = MagicMock(return_value=20)
        monkeypatch.setattr("fuzzer_tool.services.import_corpus.import_from_libfuzzer", mock_import)

        args = argparse.Namespace(
            source_dir=str(src),
            format="libfuzzer",
            corpus=str(corpus),
            crashes=None,
        )
        result = cmd_import(args)
        assert result == 0


class TestCmdTmin:
    def test_tmin_validates_target(self, tmp_path):
        """tmin should validate target exists."""
        args = argparse.Namespace(
            target="/nonexistent/target",
            crash_file=str(tmp_path / "crash.bin"),
            timeout=5,
            file_mode=False,
            target_args=None,
            coverage=False,
            grammar=None,
            mutations_per_input=8,
            max_len=4096,
        )
        with pytest.raises(SystemExit):
            cmd_tmin(args)

    def test_also_interesting_reaches_tmin(self, tmp_path, monkeypatch):
        """--also-interesting DIR is wired through to tmin(also_dir=...)."""
        from fuzzer_tool.cli.commands import main

        seen = {}
        monkeypatch.setattr("fuzzer_tool.services.tmin.tmin", lambda **kw: seen.update(kw) or b"x")
        argv = ["fuzzer-tool", "tmin", "/bin/true", str(tmp_path / "c.bin")]
        argv += ["--also-interesting", str(tmp_path), "-O", str(tmp_path / "out.bin")]
        monkeypatch.setattr(sys, "argv", argv)

        assert main() == 0
        assert seen["also_dir"] == str(tmp_path)


class TestCmdReplay:
    def test_replay_validates_target(self, tmp_path):
        """replay should validate target exists."""
        args = argparse.Namespace(
            target="/nonexistent/target",
            corpus=str(tmp_path / "corpus"),
            timeout=5,
            file_mode=False,
            target_args=None,
            coverage=False,
            max_len=4096,
            iterations=10,
        )
        with pytest.raises(SystemExit):
            cmd_replay(args)


class TestCmdRank:
    def test_rank_empty_corpus(self, tmp_path):
        """rank with empty corpus should handle gracefully."""
        corpus = tmp_path / "empty_corpus"
        corpus.mkdir()

        # Create a valid target
        target = tmp_path / "target"
        target.write_bytes(b"\x7fELF")
        target.chmod(0o755)

        args = argparse.Namespace(
            corpus=str(corpus),
            top=10,
            dump=None,
            format="text",
            target=str(target),
        )
        # Should not raise, just print empty results
        cmd_rank(args)


class TestMain:
    def test_main_no_args_shows_help(self, monkeypatch):
        """main() with no args should show help."""
        monkeypatch.setattr(sys, "argv", ["fuzzer-tool"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        # argparse exits with code 2 when no args given
        assert exc_info.value.code == 2

    def test_main_fuzz_subcommand(self, monkeypatch):
        """main() should dispatch to fuzz subcommand."""
        mock_fuzz = MagicMock(return_value=0)
        monkeypatch.setattr("fuzzer_tool.cli.commands.cmd_fuzz", mock_fuzz)

        monkeypatch.setattr(
            sys,
            "argv",
            ["fuzzer-tool", "fuzz", "/tmp/target", "--max-execs", "100"],
        )
        # Need a valid target — use a temp path that gets cleaned up
        import tempfile

        tmpdir = tempfile.mkdtemp(prefix="fuzz_test_")
        target = Path(tmpdir) / "target"
        target.write_bytes(b"\x7fELF")
        target.chmod(0o755)
        monkeypatch.setitem(sys.modules, "fuzzer_tool.cli.commands.sys", sys)
        monkeypatch.setattr(sys, "argv", ["fuzzer-tool", "fuzz", str(target), "--max-execs", "100"])

        with contextlib.suppress(SystemExit):
            main()

        # Cleanup
        target.unlink(missing_ok=True)


class TestCmdFuzzConstruction:
    """Test cmd_fuzz Fuzzer construction with various options."""

    def _make_default_args(self, tmp_path):
        """Create a Namespace with all required attributes for cmd_fuzz."""
        target = tmp_path / "target"
        target.write_bytes(b"\x7fELF")
        target.chmod(0o755)
        corpus = tmp_path / "corpus"
        crashes = tmp_path / "crashes"
        return argparse.Namespace(
            target=str(target),
            corpus=str(corpus),
            crashes=str(crashes),
            timeout=5,
            file_mode=False,
            target_args=None,
            coverage=False,
            max_execs=0,
            max_len=4096,
            mutations=8,
            deep_coverage=False,
            max_bps=50000,
            dict=None,
            markov=False,
            markov_gen=False,
            markov_order="1",
            markov_blend=False,
            mc_bandit=False,
            mc_cem=False,
            mopt=False,
            targets=None,
            anneal_budget=0,
            mc_elite_frac=0.1,
            mc_refit_int=1000,
            mc_decay_interval=100,
            pairwise_blend=0.0,
            stats_file=None,
            stats_interval=1000,
            coverage_report=None,
            coverage_log=None,
            grammar=None,
            persistent=False,
            cmplog=False,
            max_corpus=0,
            minimize_every_execs=0,
            no_shm=False,
            ptrace=False,
            resume=False,
            trace=False,
            seed=42,
            crash_codes=None,
            replay_n=0,
            schedule_ablation=None,
            replicator=False,
            shapley=False,
            mi_guided=False,
            renyi_weight=False,
            transfer_entropy=False,
            elo=False,
            secretary=False,
            secretary_window=500,
            secretary_exploration=0.368,
            sensitivity=False,
            ga=False,
            ga_pop_size=200,
            ga_gen_size=500,
            ga_elite_frac=0.1,
            ga_crossover_rate=0.7,
            ga_mutation_rate=0.3,
            ga_tournament_size=3,
            ga_speciation_threshold=0.3,
            continue_until_crash=False,
            calibrate=0,
            stall=1000,
            map_size=0,
            report=None,
            auto_timeout=False,
            inprocess=False,
            inprocess_direct=False,
            inprocess_func="LLVMFuzzerTestOneInput",
            plot_graph=None,
        )

    def test_fuzz_constructs_fuzzer(self, monkeypatch, tmp_path):
        """cmd_fuzz should construct Fuzzer and call run."""
        args = self._make_default_args(tmp_path)
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)

        result = cmd_fuzz(args)
        assert result == 0
        mock_fuzzer.run.assert_called_once()

    def test_fuzz_with_report(self, monkeypatch, tmp_path):
        """cmd_fuzz with --report should generate report."""
        args = self._make_default_args(tmp_path)
        args.report = str(tmp_path / "report.md")
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.setattr(
            "fuzzer_tool.services.report.generate_report", lambda *a, **k: "# Report"
        )

        result = cmd_fuzz(args)
        assert result == 0
        assert (tmp_path / "report.md").exists()

    def test_fuzz_with_report_stdout(self, monkeypatch, tmp_path):
        """cmd_fuzz with --report - should print to stdout."""
        args = self._make_default_args(tmp_path)
        args.report = "-"
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.setattr(
            "fuzzer_tool.services.report.generate_report", lambda *a, **k: "# Report"
        )

        result = cmd_fuzz(args)
        assert result == 0

    def test_fuzz_with_dict(self, monkeypatch, tmp_path):
        """cmd_fuzz with --dict should load dictionary."""
        args = self._make_default_args(tmp_path)
        dict_file = tmp_path / "dict.txt"
        dict_file.write_text("token1\ntoken2\n")
        args.dict = [str(dict_file)]
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.setattr(
            "fuzzer_tool.core.mutations.load_dictionary", lambda *a, **k: ["token1", "token2"]
        )

        result = cmd_fuzz(args)
        assert result == 0

    def test_fuzz_with_multiple_dicts(self, monkeypatch, tmp_path):
        """cmd_fuzz with --dict should support multiple dictionary files."""
        args = self._make_default_args(tmp_path)
        dict1 = tmp_path / "dict1.txt"
        dict2 = tmp_path / "dict2.txt"
        dict1.write_text("token1\ntoken2\n")
        dict2.write_text("token3\ntoken4\n")
        args.dict = [str(dict1), str(dict2)]
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.setattr(
            "fuzzer_tool.core.mutations.load_dictionary",
            lambda *a, **k: ["token1", "token2", "token3", "token4"],
        )

        result = cmd_fuzz(args)
        assert result == 0

    def test_fuzz_with_dict_glob(self, monkeypatch, tmp_path):
        """cmd_fuzz with --dict should expand glob patterns."""
        args = self._make_default_args(tmp_path)
        dict1 = tmp_path / "a.dict"
        dict2 = tmp_path / "b.dict"
        dict1.write_text("token1\n")
        dict2.write_text("token2\n")
        args.dict = [str(tmp_path / "*.dict")]
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.setattr(
            "fuzzer_tool.core.mutations.load_dictionary",
            lambda *a, **k: ["token1", "token2"],
        )

        result = cmd_fuzz(args)
        assert result == 0

    def test_fuzz_with_dict_missing(self, monkeypatch, tmp_path):
        """cmd_fuzz with missing dict should exit."""
        args = self._make_default_args(tmp_path)
        args.dict = ["/nonexistent/dict.txt"]

        with pytest.raises(SystemExit):
            cmd_fuzz(args)

    def test_fuzz_profile_hotpath_dumps_stats(self, monkeypatch, tmp_path):
        """--profile-hotpath should profile fuzzer.run and dump stats."""
        args = self._make_default_args(tmp_path)
        args.profile_hotpath = True
        args.profile_out = str(tmp_path / "hot.prof")
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)

        result = cmd_fuzz(args)
        assert result == 0
        mock_fuzzer.run.assert_called_once()
        dump = tmp_path / "hot.prof"
        assert dump.exists()
        assert dump.stat().st_size > 0

    def test_fuzz_forwards_fractal_diversity_flags(self, monkeypatch, tmp_path):
        """--fractal-diversity* args must reach the Fuzzer constructor."""
        args = self._make_default_args(tmp_path)
        args.fractal_diversity = True
        args.fractal_diversity_depth = 5
        args.fractal_diversity_bonus = 2.0
        captured = {}

        def fake_fuzzer(**kwargs):
            captured.update(kwargs)
            return MagicMock()

        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", fake_fuzzer)

        result = cmd_fuzz(args)
        assert result == 0
        assert captured["fractal_diversity"] is True
        assert captured["fractal_diversity_depth"] == 5
        assert captured["fractal_diversity_bonus"] == 2.0

    def test_fuzz_fractal_diversity_defaults_when_absent(self, monkeypatch, tmp_path):
        """Namespace without the new attrs must not raise (getattr fallback)."""
        args = self._make_default_args(tmp_path)  # no fractal_diversity* attrs set
        captured = {}

        def fake_fuzzer(**kwargs):
            captured.update(kwargs)
            return MagicMock()

        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", fake_fuzzer)

        result = cmd_fuzz(args)
        assert result == 0
        assert captured["fractal_diversity"] is False
        assert captured["fractal_diversity_depth"] == 3
        assert captured["fractal_diversity_bonus"] == 1.3

    def test_fuzz_profile_hotpath_off_writes_nothing(self, monkeypatch, tmp_path):
        """Default (no --profile-hotpath) should not write a profile dump."""
        args = self._make_default_args(tmp_path)
        args.profile_hotpath = False
        args.profile_out = str(tmp_path / "hot.prof")
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)

        result = cmd_fuzz(args)
        assert result == 0
        assert not (tmp_path / "hot.prof").exists()

    def test_fuzz_profile_mode_sample_writes_collapsed(self, monkeypatch, tmp_path, capsys):
        """--profile-mode sample dumps collapsed stacks, not a pstats file."""
        args = self._make_default_args(tmp_path)
        args.profile_hotpath = True
        args.profile_mode = "sample"
        args.profile_out = str(tmp_path / "stacks.txt")
        mock_fuzzer = MagicMock()
        mock_fuzzer.run.side_effect = _burn_cpu
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)

        assert cmd_fuzz(args) == 0
        mock_fuzzer.run.assert_called_once()
        # Collapsed text ("a;b;c N" per line), not a binary pstats dump.
        text = (tmp_path / "stacks.txt").read_bytes().decode("utf-8")
        assert text.strip(), "sampler wrote no stacks"
        assert all(line.rsplit(" ", 1)[1].isdigit() for line in text.splitlines())
        assert b"\x00" not in (tmp_path / "stacks.txt").read_bytes()
        assert "cProfile" not in capsys.readouterr().out

    def test_fuzz_profile_mode_perf_toggles_trampoline(self, monkeypatch, tmp_path):
        """--profile-mode perf turns the perf trampoline on around run() only."""
        args = self._make_default_args(tmp_path)
        args.profile_hotpath = True
        args.profile_mode = "perf"
        calls = []
        mock_fuzzer = MagicMock()
        mock_fuzzer.run.side_effect = lambda **_kw: calls.append("run")
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.setattr(
            sys, "activate_stack_trampoline", lambda b: calls.append(b), raising=False
        )
        monkeypatch.setattr(
            sys, "deactivate_stack_trampoline", lambda: calls.append("off"), raising=False
        )

        assert cmd_fuzz(args) == 0
        assert calls == ["perf", "run", "off"]

    def test_regression_profile_mode_perf_unsupported_exits(self, monkeypatch, tmp_path):
        """Adversarial: Python without the trampoline (3.11) fails before fuzzing."""
        args = self._make_default_args(tmp_path)
        args.profile_hotpath = True
        args.profile_mode = "perf"
        mock_fuzzer = MagicMock()
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.delattr(sys, "activate_stack_trampoline", raising=False)

        with pytest.raises(SystemExit):
            cmd_fuzz(args)
        mock_fuzzer.run.assert_not_called()

    def test_fuzz_profile_hotpath_quiet_stats(self, monkeypatch, tmp_path):
        """--profile-hotpath should thread quiet_stats=True into the Fuzzer."""
        args = self._make_default_args(tmp_path)
        args.profile_hotpath = True
        captured = {}
        mock_fuzzer = MagicMock()
        monkeypatch.setattr(
            "fuzzer_tool.cli.commands.Fuzzer",
            lambda **kwargs: captured.update(kwargs) or mock_fuzzer,
        )

        result = cmd_fuzz(args)
        assert result == 0
        assert captured["quiet_stats"] is True

    def test_fuzz_no_profile_hotpath_quiet_stats_false(self, monkeypatch, tmp_path):
        """Without --profile-hotpath, quiet_stats defaults to False."""
        args = self._make_default_args(tmp_path)
        captured = {}
        mock_fuzzer = MagicMock()
        monkeypatch.setattr(
            "fuzzer_tool.cli.commands.Fuzzer",
            lambda **kwargs: captured.update(kwargs) or mock_fuzzer,
        )

        result = cmd_fuzz(args)
        assert result == 0
        assert captured["quiet_stats"] is False


class TestCmdMinimize:
    def test_minimize_validates_target(self, tmp_path):
        """minimize should validate target exists."""
        args = argparse.Namespace(
            target="/nonexistent/target",
            corpus=str(tmp_path / "corpus"),
            timeout=5,
            file_mode=False,
            target_args=None,
            coverage=False,
            output=None,
            rate_distortion=False,
            target_frac=0.95,
            inprocess=False,
            inprocess_direct=False,
            inprocess_func="LLVMFuzzerTestOneInput",
            max_seeds=0,
            batch=False,
        )
        with pytest.raises(SystemExit):
            cmd_minimize(args)


class TestCmdReplayExtended:
    def test_replay_missing_crash_file(self, monkeypatch, tmp_path):
        """replay should fail if crash file doesn't exist."""
        target = tmp_path / "target"
        target.write_bytes(b"\x7fELF")
        target.chmod(0o755)

        args = argparse.Namespace(
            target=str(target),
            crash_file=[str(tmp_path / "nonexistent.bin")],
            timeout=5,
            file_mode=False,
            target_args=None,
            coverage=False,
        )
        result = cmd_replay(args)
        assert result == 1


class TestCmdRankExtended:
    def test_rank_with_seeds(self, tmp_path):
        """rank with seeds should rank them."""
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "seed1.bin").write_bytes(b"\x00" * 10)
        (corpus / "seed2.bin").write_bytes(b"\x01" * 10)

        target = tmp_path / "target"
        target.write_bytes(b"\x7fELF")
        target.chmod(0o755)

        args = argparse.Namespace(
            corpus=str(corpus),
            top=10,
            dump=None,
            format="text",
            target=str(target),
        )
        cmd_rank(args)


class TestCmdEstimateExtended:
    def test_estimate_with_corpus(self, monkeypatch, tmp_path):
        """estimate should run with valid corpus."""
        target = tmp_path / "target"
        target.write_bytes(b"\x7fELF")
        target.chmod(0o755)

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "seed.bin").write_bytes(b"\x00" * 16)

        mock_fuzzer = MagicMock()
        mock_fuzzer._edge_tracker = MagicMock()
        mock_fuzzer._edge_tracker.good_turing_estimate.return_value = {
            "n": 100,
            "n1": 10,
            "n2": 5,
            "estimated_undiscovered": 50,
            "confidence": "medium",
        }
        mock_fuzzer.discovery_rate.return_value = 5.0
        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", lambda **kwargs: mock_fuzzer)
        monkeypatch.setattr(
            "fuzzer_tool.core.target_profiler.TargetProfiler",
            lambda *a, **k: MagicMock(
                profile=lambda: MagicMock(functions={}, rodata_strings=[]),
                profile_cached=lambda refresh=False: MagicMock(functions={}, rodata_strings=[]),
            ),
        )

        args = argparse.Namespace(
            target=str(target),
            corpus=str(corpus),
            calibrate=100,
        )
        result = cmd_estimate(args)
        # cmd_estimate doesn't return a value, just prints
        assert result is None or result == 0
