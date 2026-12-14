"""--no-cmplog must disable every cmplog-fed consumer, not just the collector.

``--hail-mary --no-cmplog`` used to force-enable path negation, SMT/concolic
solving, colorize probes, affine-mod search and the cmplog position arm on a
run with no cmplog data behind any of them: Z3 solvers were constructed (and
announced) only to be discarded, and colorize spent executions whose taints
no consumer could read. ``Fuzzer(cmplog=False)`` now leaves all of them off.
"""

import tempfile
from unittest.mock import MagicMock, patch

from fuzzer_tool.services.fuzz_round import FuzzRound

SEED = b"seed"


def _make_fuzzer(**kwargs):
    from fuzzer_tool.services.fuzzer import Fuzzer

    tmp = tempfile.TemporaryDirectory()
    with patch("os.access", return_value=True):
        f = Fuzzer(
            target="/bin/true",
            corpus_dir=f"{tmp.name}/corpus",
            crashes_dir=f"{tmp.name}/crashes",
            max_len=256,
            timeout=1,
            mutations_per_input=2,
            cmplog=False,
            **kwargs,
        )
    f._test_tmp = tmp  # keep the tempdir alive for the caller's lifetime
    return f


def test_regression_path_negation_disabled_without_cmplog():
    """Falsification: no cmplog records will ever arrive, so no path solver."""
    f = _make_fuzzer(path_negation=True)

    assert f._path_solver is None


def test_regression_smt_not_constructed_without_cmplog():
    """The solver is never built (nor announced) when cmplog is off."""
    f = _make_fuzzer(enable_smt_z3=True, mod_solving="concolic")

    assert f._smt_solver is None
    assert f._enable_smt_z3 is False
    assert f._mod_solving == "heuristic"


def test_regression_cmplog_consumers_off_without_cmplog():
    """Every hail-mary cmplog consumer stays off under cmplog=False."""
    f = _make_fuzzer(
        colorize=True,
        weizz_tags=True,
        validity_energy=True,
        affine_mod=True,
        i2s_fixpoint=True,
        fox_newton=True,
        path_negation=True,
        enable_smt_z3=True,
    )

    assert f.colorize is False
    assert f.weizz_tags is False
    assert f._affine_mod is None
    assert f._i2s_fixpoint is None
    assert f._secant_log is None
    assert f._path_solver is None
    assert f.validity_energy is False  # needs the weizz map


def _colorize_round(cmplog) -> MagicMock:
    f = MagicMock()
    f.colorize = True
    f._cmplog = cmplog
    f._colorize_budget.return_value = 0
    r = FuzzRound(f, SEED)
    r._meta = {"fuzz_count": 0}
    r._colorize()
    return f


def test_colorize_stage_runs_with_cmplog():
    """Control: with a live collector the stage colorizes as before."""
    f = _colorize_round(MagicMock())

    f._colorize_seed.assert_called_once_with(SEED)


def test_regression_colorize_stage_skips_without_cmplog():
    """Adversarial: budget earned but no collector -- taints would be unread."""
    f = _colorize_round(None)

    f._colorize_seed.assert_not_called()
