"""Regression: every opt-in argparse gate on the fuzz subcommand must be
wired into the --hail-mary force-enable list.

--hail-mary is the kitchen-sink switch that turns on every optional
scheduler, mutation strategy, and diagnostic that is off by default. When a
new ``store_true`` / ``BooleanOptionalAction`` (default False/None) flag is
added to the fuzz parser but forgotten in ``_HAIL_MARY_FLAGS``, the flag is
silently left off under --hail-mary and the "everything on" contract is
broken.

This test derives the set of opt-in gates from the *shipped* source of
``cli/commands.py`` (not a hand-maintained mirror) and asserts membership.
Deliberate exclusions documented next to ``_HAIL_MARY_FLAGS`` are allow-listed.
An end-to-end check runs the real parser with ``--hail-mary`` and verifies
every listed dest is force-enabled.

Note: cmplog (comparison tracing) is always enabled by default with no
dedicated argparse dest; the cmplog-related flags (``--cmplog-max-tokens``,
``--cmplog-max-pairs``, ``--cmplog-workdir``, ``--cmplog-fifo-sink``)
are --cmplog-conditional and do not gate whether cmplog is on.
``--no-cmplog-fifo-sink`` is an opt-out for the FIFO drain mode only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from fuzzer_tool.cli import commands

_COMMANDS_PATH = Path(commands.__file__).resolve()

# Documented exclusions next to _HAIL_MARY_FLAGS in commands.py:
#   * the meta flag itself
#   * --resume (fails without prior state)
#   * --refresh-profile / --profile-hotpath (hail-mary already slow; profiling
#     makes exploratory run untrackable)
#   * --debug (hail-mary is already verbose; extra debug is noise)
#   * --arm-mutate / --x86-mutate (require cross-arch toolchain; hail-mary
#     force-enables only the x86 path by default)
#   * --enable-regex-bomb-mutations (experimental, untested; not a strategy)
#   * --send-mail-require-tls (email config; not a strategy)
#   * --mc-cycle-detect (diagnostic on the MC scheduler, not a strategy;
#     recomputes the stationary distribution every stats tick when on --
#     real overhead --hail-mary shouldn't add silently)
#   * --rand-floyd-sample (a second implementation of RandPool.sample for
#     k>=3, not a strategy; moves the draw stream for no behavioural gain)
#   * --seed-stride-cost / --inverse-lottery-select (lottery-scheduling ports,
#     unmeasured: A/B pending in docs/AB_PENDING.md; the first is also inert
#     without --seed-stride-scheduler)
#   * --canary-scheduler (deliberately worst-in-class, a floor for the Elo
#     tournament's ranking, not a strategy trying to win; --hail-mary means
#     "try every plausible strategy", not "add a scheduler built to lose")
# Special-cased inside _apply_hail_mary (not plain bool dests in the tuple):
#   * elo (string value "all")
#   * anneal_budget (int; deliberately left 0, see test below)
#   * dirichlet_alpha (string value "learned")
#   * minimize_every_execs (int, default 5000 under --hail-mary)
# Default-on BooleanOptionalAction features are not additive opt-ins.
# cmplog is always on (no argparse dest).  cmplog_fifo_sink is default-on
# BooleanOptionalAction, so it is in the tuple, not the exclusion set.
_EXCLUDED_OPT_IN = frozenset(
    {
        "hail_mary",
        "abort_is_crash",  # redefines a crash (assertions), not a strategy
        "novel_crash_reward",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "impossible_prune",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "rq_sbox",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "elo_time_credit",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "prune_cost",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "packed_edges",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "seed_stride_cost",  # unmeasured: A/B pending (docs/AB_PENDING.md); inert without the stride arm
        "seed_lottery_scheduler",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "gittins",  # unmeasured: A/B pending (docs/AB_PENDING.md); gated on real (alpha, beta) dump
        "op_hrrn",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "op_qlearn",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "op_tabu",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "op_hill_climb",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "op_pair_cover",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "seed_fess_scheduler",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "fess_inherit",  # unmeasured: A/B pending (docs/AB_PENDING.md); inert without the FESS arm
        "fess_cell_novelty",  # unmeasured: A/B pending (docs/AB_PENDING.md); inert without the FESS arm
        "respawn_backoff",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "density_weight",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "prune_density",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "trim_sparse",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "bloat_reward",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "content_novelty_seed",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "corpus_tokens",  # unmeasured: unit tests only
        "advisors",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "plateau_groups",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "elo_stale_bench",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "seed_branch_scheduler",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "prove_dead",  # unmeasured: A/B pending (docs/AB_PENDING.md); directed mode only
        "waypoints",  # unmeasured: A/B pending (docs/AB_PENDING.md); directed mode only
        "cut_damage",  # unmeasured: A/B pending (docs/AB_PENDING.md); inert without the branch arm
        "inverse_lottery_select",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "lightweight",  # the inverse preset; the two are mutually exclusive
        "trim_new_coverage",  # exec cost (~98% of an FFmpeg run), not a strategy
        "no_cmplog",  # opt-OUT of comparison tracing; --hail-mary must not turn cmplog off
        "resume",
        "refresh_profile",  # profiling: hail-mary already slow, full re-analysis per run is overkill
        "profile_hotpath",  # cProfile overhead makes exploratory run untrackable
        "debug",  # hail-mary is already verbose; extra debug is noise
        "edge_hist",  # display only: prints a histogram, changes no strategy
        "joint_liveness",  # unmeasured; only effective with --region-profile
        "byte_interaction",  # unmeasured: synthetic checks only
        "influence",  # unmeasured: synthetic checks only
        "field_hmm",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "lineage_exhaust",  # unmeasured: A/B pending (docs/AB_PENDING.md)
        "cmp_prune_const",  # unmeasured: no A/B yet (DEEP_DIVE "Constant-Compare Pruning")
        "arm_mutate",  # cross-arch toolchain; hail-mary force-enables only x86
        "x86_mutate",  # cross-arch toolchain; hail-mary force-enables only x86
        "save_core",  # crash artifact (core dumps), not a strategy
        "format_reseg",  # unmeasured: no A/B yet; inert without --learn-format
        "mdl_tiebreak",  # unmeasured: no A/B yet; needs --corpus-ppmd + --poisson-disk-admission
        "enable_regex_bomb_mutations",  # experimental, untested
        "send_mail_require_tls",  # email config, not a strategy
        "send_mail_test",  # mail probe; exits before fuzzing
        "push_test",  # push probe; exits before fuzzing
        "mc_cycle_detect",  # MC diagnostic, not a strategy; has real per-tick overhead
        "uninit_probe",  # 3 execs per admission; executables only, hail-mary often runs .so
        # Not a strategy: a second implementation of RandPool.sample for
        # k>=3. Explores nothing new and moves the draw stream, so
        # enabling it would make a --hail-mary run incomparable to any
        # other run of the same seed for no behavioural gain.
        "rand_floyd_sample",
        # Storage layout, not a strategy: would move corpus writes into
        # seeds.zip, which a later run without the flag does not load.
        "zip_seed_corpus",
        "delta_corpus",  # storage layout (delta records), not a strategy
        # Scales -M, which --slopt (on under --hail-mary) replaces: a no-op there.
        "one_fifth",
        # Unmeasured: the Growing Tree 'newest' arm stays out until it wins
        # its own A/B (bench_paired seed-newest-p* arms), same criterion as
        # gate_bonus / temperature_control.
        "seed_newest_scheduler",
        # Unmeasured: the DPP seed arm (core/schedulers/seed_dpp.py) stays out
        # until it wins its bench_paired seed-dpp A/B.
        "seed_dpp_scheduler",
        # Unmeasured: the Gram eigenvector seed arm (core/schedulers/seed_gram.py).
        "seed_gram_scheduler",
        # Unmeasured: the Kadane window position arm (core/schedulers/pos_kadane.py)
        # stays out until it wins its own A/B (docs/TODO.md), same criterion as
        # seed_newest_scheduler above.
        "pos_kadane",
        # Unmeasured: the e-means gain-codebook position arm (core/schedulers/pos_emeans.py),
        # same criterion as pos_kadane above.
        "pos_emeans",
        # Unmeasured: the PCA byte-group position arm (core/schedulers/pos_pca.py),
        # same criterion as pos_kadane above.
        "pos_pca",
        # Unmeasured: the byte->edge CPA position arm (core/schedulers/pos_cpa.py),
        # same criterion as pos_kadane above.
        "pos_cpa",
        # Unmeasured: the LearnAFL path-mask position arm (core/schedulers/pos_learn.py),
        # same criterion as pos_kadane above.
        "pos_learn",
        # Unmeasured: the soksolv hotspot position arm (core/schedulers/pos_hotspot.py),
        # same criterion as pos_kadane above.
        "pos_hotspot",
        # Changes maintenance-tick cadence (crash/sanitizer replays and
        # gc.collect move off i % 500 onto the stats-interval cadence),
        # not a fuzzing strategy. --hail-mary force-enabling it would
        # silently change unrelated timing for everyone who uses
        # --hail-mary, which is not what "try every plausible strategy"
        # should imply. See services/maintenance.py's module docstring.
        "job_scheduler",
        # Not a strategy: a feedback loop that overrides the temperature
        # knob every other strategy reads. It is off by default for a
        # substantive reason -- the sign and magnitude of
        # d(discovery rate)/d(temperature) are unmeasured, and if that
        # derivative is near zero the loop cannot work at all (see
        # docs/handover/handover_control_theory_loops_2026-09-12.md §5).
        # --hail-mary means "try everything plausible", not "enable the one
        # switch that changes what every other switch sees while its own
        # premise is untested".
        "temperature_control",
        # Deliberately worst-in-class operator scheduler: a floor for the
        # Elo meta-scheduler's tournament ranking (see
        # core/schedulers/op_canary.py), not a strategy that competes to win.
        # --hail-mary force-enables it to test the "everything on" contract;
        # without --elo it's meaningless, but with --elo all it runs as a
        # proper floor scheduler.
        "canary_scheduler",
        "admit_all",  # needs --tcp-mode direct; rejected otherwise
        # Not yet A/B-measured against a real target -- same rationale as
        # gate_bonus/temperature_control above. Swaps auto_minimize_corpus's
        # top-K-by-score selection for a weighted Maximum Disjoint Set local
        # search (core/mds_local_search.py); the radius mapping (score ->
        # exclusion radius) and c/max_rounds bounds are untuned defaults.
        # --hail-mary means "every plausible strategy", not "every strategy
        # whose selection-quality tradeoff is still a guess".
        "mds_select",
        # Picks a config preset, not a strategy: a kitchen-sink run is no
        # preset, and recording it would skew the target's ledger.
        "preset_ledger",
        # Its seed-selection counterpart (see --seed-canary-scheduler help):
        # same deliberately-worst-in-class floor role, same reasoning, one
        # tournament over.
        "seed_canary_scheduler",
        # Measured and not adopted, which is why this exclusion is evidence
        # rather than caution: paired on fuzzgoat over 12 seeds it went 5W/7L
        # with a median of -7 edges on a 145-edge baseline, CI [-13.5, +1.6]
        # (docs/learnings/2026-09-20-shaped-reward-ab-result.md). The structural
        # argument stands on its own too: it is not a strategy, it rescales the
        # reward every other strategy reads (core/schedulers/op_credit.py::
        # shaped_weight), so --hail-mary would change what the whole portfolio
        # is paid for -- the same reason temperature_control is excluded above --
        # and it would destroy the single-variable paired run it exists for
        # (bench arm "elo-shaped-reward").
        "shaped_reward",
        # Same structural argument as shaped_reward directly above -- it is
        # not a strategy, it rescales the reward every other strategy reads
        # (core/analyzers/analyzer_navier_stokes.py::frontier_weight), so
        # --hail-mary would change what the whole portfolio is paid for, and
        # it would destroy the single-variable paired run it exists for
        # (bench arm "elo-continuum-reward"). Unmeasured as yet -- see
        # docs/learnings/ once that run lands -- so there is no result to
        # cite the way shaped_reward's exclusion can.
        "continuum_reward",
        # Mode switch (AFL -C), not a strategy: zeroes has_new_coverage on
        # every non-crashing round, so nothing is ever admitted.
        "crash_explore",
        # Coverage-read implementation, not a strategy; slower on small maps.
        "touched_scan",
        # Shim build knob (atomic vs plain touched-bit OR), not a strategy.
        "touched_atomic",
        # Changes every edge id (context term on/off), not a strategy.
        "ctx_sensitive",
        # Adds allocation-size edges: changes the edge set, not a strategy.
        "alloc_sizes",
        # Coverage-accounting mode, multi-target only: not a strategy, and it
        # changes what every other strategy is rewarded for.
        "shared_virgin",
        # Stop condition: ended the campaign at the first crash.
        "continue_until_crash",
        # Input delivery: -F hides the input from stdin-only targets.
        "file_mode",
        # Unmeasured winner: per-round swarm null on ffmpeg 9.1 (8W/12L), seed
        # mode LEAN+ underpowered (ledger #179); same criterion as pos_kadane.
        "swarm",
        # Unmeasured: AFLSmart validity energy, no A/B yet (docs/TODO.md);
        # needs --weizz-tags, also opt-in.
        "validity_energy",
    }
)


def _fuzz_parser_section() -> str:
    text = _COMMANDS_PATH.read_text(encoding="utf-8")
    start = text.find('fuzz_parser = subparsers.add_parser("fuzz"')
    assert start >= 0, "fuzz_parser construction not found"
    # Next sibling subparser after the fuzz block.
    end_markers = (
        "\n    tmin_parser = subparsers.add_parser",
        "\n    estimate_parser = subparsers.add_parser",
        "\n    analyze_parser = subparsers.add_parser",
    )
    end = len(text)
    for marker in end_markers:
        pos = text.find(marker, start)
        if pos >= 0:
            end = min(end, pos)
    return text[start:end]


def _opt_in_bool_dests_from_source() -> set[str]:
    """Parse fuzz_parser.add_argument blocks for store_true / BooleanOptional
    flags whose default is off (False / None / omitted for store_true).
    """
    section = _fuzz_parser_section()
    dests: set[str] = set()
    i = 0
    needle = "fuzz_parser.add_argument("
    while True:
        j = section.find(needle, i)
        if j < 0:
            break
        k = _close_paren(section, j + len(needle))
        block = section[j:k]
        i = k
        if "store_true" not in block and "BooleanOptionalAction" not in block:
            continue
        dest = _block_dest(block)
        if dest is None:
            continue
        # Skip default-on features (coverage, resize_map_on_stall, ...).
        if _block_default(block) in ("True", "true"):
            continue
        dests.add(dest)
    return dests


def _close_paren(text: str, k: int) -> int:
    """Index just past the ``)`` closing the call whose ``(`` precedes *k*.

    Skips string literals: help text like ``"in (0, 1]"`` is unbalanced and
    shifted every later block.
    """
    depth = 1
    n = len(text)
    while k < n and depth:
        c = text[k]
        if c in "\"'":
            end = text.find(c, k + 1)
            while end > 0 and text[end - 1] == "\\":
                end = text.find(c, end + 1)
            k = n if end < 0 else end + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        k += 1
    return k


def _block_dest(block: str) -> str | None:
    """Explicit ``dest=``, else the first non-``--no-`` long flag as a dest; None if neither."""
    dest_m = re.search(r'dest\s*=\s*["\'](\w+)["\']', block)
    if dest_m:
        return dest_m.group(1)
    longs = re.findall(r'["\']--([a-z0-9-]+)["\']', block)
    pos = [name for name in longs if not name.startswith("no-")]
    if not pos:
        return None
    return pos[0].replace("-", "_")


def _block_default(block: str) -> str:
    """Raw ``default=`` text; implied "False" for store_true, else "None"."""
    default_m = re.search(r"default\s*=\s*([^,\n)]+)", block)
    if default_m:
        return default_m.group(1).strip()
    if "store_true" in block:
        return "False"
    return "None"


class TestHailMaryWiresEveryOptInGate:
    """Every additive fuzz gate must appear in _HAIL_MARY_FLAGS (or be special-cased)."""

    def test_hail_mary_flags_cover_all_opt_in_bool_actions(self):
        opt_in = _opt_in_bool_dests_from_source()
        required = opt_in - _EXCLUDED_OPT_IN
        hail = set(commands._HAIL_MARY_FLAGS)
        missing = sorted(required - hail)
        assert not missing, (
            "opt-in fuzz argparse gates not listed in _HAIL_MARY_FLAGS "
            f"(add them or document an exclusion next to the tuple): {missing}"
        )

    def test_hail_mary_flags_exist_on_parser(self):
        """Every entry in the tuple must still be a real argparse dest (no drift)."""
        section = _fuzz_parser_section()
        all_bool: set[str] = set()
        i = 0
        needle = "fuzz_parser.add_argument("
        while True:
            j = section.find(needle, i)
            if j < 0:
                break
            k = _close_paren(section, j + len(needle))
            block = section[j:k]
            i = k
            if "store_true" not in block and "BooleanOptionalAction" not in block:
                continue
            dest_m = re.search(r'dest\s*=\s*["\'](\w+)["\']', block)
            if dest_m:
                dest = dest_m.group(1)
            else:
                longs = re.findall(r'["\']--([a-z0-9-]+)["\']', block)
                pos = [name for name in longs if not name.startswith("no-")]
                if not pos:
                    continue
                dest = pos[0].replace("-", "_")
            all_bool.add(dest)
        unknown = sorted(set(commands._HAIL_MARY_FLAGS) - all_bool)
        assert not unknown, (
            f"_HAIL_MARY_FLAGS entries that are not boolean destinations on fuzz_parser: {unknown}"
        )

    def test_apply_hail_mary_sets_every_listed_flag(self, monkeypatch):
        """End-to-end: --hail-mary alone force-enables every listed dest."""
        captured: dict[str, object] = {}

        def _spy(args):
            captured["args"] = args
            return 0

        monkeypatch.setattr(commands, "cmd_fuzz", _spy)
        monkeypatch.setattr(sys, "argv", ["fuzzer-tool", "fuzz", "/bin/true", "--hail-mary"])
        rc = commands.main()
        assert rc == 0
        assert "args" in captured
        args = captured["args"]
        for dest in commands._HAIL_MARY_FLAGS:
            assert getattr(args, dest) is True, f"--hail-mary left {dest!r} off"
        assert args.elo == "all"
        assert args.anneal_budget == 0
        assert args.minimize_every_execs == 5000
        # --hail-mary implies --elo all, which force-enables both --ga and
        # --qea (see the "QEA and GA now run simultaneously" comment in
        # cmd_fuzz) -- so the combination this exists for actually happens
        # under plain --hail-mary, not just when a user stacks the flags by
        # hand.
        assert args.ga is True
        assert args.qea is True


def _hail_mary_args(monkeypatch, *extra: str):
    """Parse ``fuzz /bin/true --hail-mary *extra`` through the real CLI."""
    captured: dict[str, object] = {}

    def _spy(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(commands, "cmd_fuzz", _spy)
    argv = ["fuzzer-tool", "fuzz", "/bin/true", "--hail-mary", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    assert commands.main() == 0
    return captured["args"]


def test_regression_hail_mary_keeps_crash_explore_off(monkeypatch):
    """--hail-mary must not switch on crash exploration.

    Crash exploration (AFL -C) zeroes has_new_coverage on every round, so a
    --hail-mary campaign admitted nothing: corpus stuck at the seed count,
    EdgeTracker frozen ("shm: 7879 max: 23 sat: 100%").
    """
    args = _hail_mary_args(monkeypatch)

    assert args.crash_explore is False
    assert "crash_explore" in _EXCLUDED_OPT_IN


def test_regression_hail_mary_explicit_crash_explore(monkeypatch):
    """Adversarial: an explicit --crash-explore still wins under --hail-mary."""
    args = _hail_mary_args(monkeypatch, "--crash-explore")

    assert args.crash_explore is True


def test_regression_hail_mary_anneal_budget(monkeypatch):
    """--hail-mary must not arm Metropolis admission.

    --elo all force-enables --metropolis; with a budget it admitted ~37% of
    non-improving mutants (exp(-1/T), T near 1 early): 120 of 140 corpus
    writes over 1.5k execs. fuzzgoat, 6 paired seeds: median 78 -> 134.5 edges.
    """
    args = _hail_mary_args(monkeypatch)

    assert args.metropolis is True
    assert args.anneal_budget == 0


def test_regression_hail_mary_explicit_anneal_budget(monkeypatch):
    """Adversarial: an explicit --anneal-budget still wins under --hail-mary."""
    args = _hail_mary_args(monkeypatch, "--anneal-budget", "500")

    assert args.anneal_budget == 500


def test_regression_hail_mary_runs_past_first_crash(monkeypatch):
    """--hail-mary must not end the campaign at the first crash.

    --continue-until-crash is a stop condition, not a strategy: a fuzzgoat
    --hail-mary run with --max-execs 1200 stopped at 473 on its first crash.
    """
    args = _hail_mary_args(monkeypatch)

    assert args.continue_until_crash is False
    assert "continue_until_crash" in _EXCLUDED_OPT_IN


def test_regression_hail_mary_explicit_continue_until_crash(monkeypatch):
    """Adversarial: an explicit --continue-until-crash still wins under --hail-mary."""
    args = _hail_mary_args(monkeypatch, "--continue-until-crash")

    assert args.continue_until_crash is True


def test_regression_hail_mary_keeps_stdin_delivery(monkeypatch):
    """--hail-mary must not switch input delivery to a file argument.

    -F passes the input as argv[1] and leaves stdin inherited: a stdin-only
    target never saw a mutant (edges stuck at the calibration count).
    """
    args = _hail_mary_args(monkeypatch)

    assert args.file_mode is False
    assert "file_mode" in _EXCLUDED_OPT_IN


def test_regression_hail_mary_explicit_file_mode(monkeypatch):
    """Adversarial: an explicit -F still wins under --hail-mary."""
    args = _hail_mary_args(monkeypatch, "-F")

    assert args.file_mode is True
