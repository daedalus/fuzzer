"""export_wguard writes __AFL_WGUARD process-wide. In the suite that leaked:
a later shim target armed pkey, printed "__AFL_WGUARD=pkey could not be
armed" on stderr, and test_short_stderr_kept_whole[forkserver] read it as
part of the crash report."""

import os

from fuzzer_tool.core.shim_health import WGUARD_ENV, WriteGuard, export_wguard


def test_regression_wguard_env_leak_a_exports():
    """First half: the export itself (as --hail-mary does it)."""
    export_wguard(WriteGuard.PKEY)

    assert os.environ[WGUARD_ENV] == "pkey"


def test_regression_wguard_env_leak_b_starts_clean():
    """Second half: the next test must not inherit the guard."""
    assert WGUARD_ENV not in os.environ
