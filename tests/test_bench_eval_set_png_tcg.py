"""Bench set ``png_tcg``: png_read over libpng/zlib rebuilt with trace-cmp.

``png_read_noasan.so`` links the system libpng: no compares inside it reach
cmplog, so redqueen finds no patches there (0 in 5k execs). Cmplog A/Bs on
png need this build (``build_vendored_tracecmp_targets``, ``--vendor-tracecmp``).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools" / "lib"))

from eval_set import SEED_DIRS, TARGET_SETS  # noqa: E402

_SET = "png_tcg"


def test_targets_trace_cmp_build():
    targets = [t for t, _ in TARGET_SETS[_SET]]
    assert targets and all(t.endswith("png_read_tracecmp.so") for t in targets)


def test_falsify_only_build_differs_from_container_signal():
    """Same flags as png in ``container_signal``: only the build differs."""
    (_, flags), *_ = TARGET_SETS[_SET]
    png = [f for t, f in TARGET_SETS["container_signal"] if "png_read" in t]
    assert png == [flags]


def test_seeded_from_a_pack():
    """An unseeded png cell starts from nothing a PNG parser accepts."""
    (target, _), *_ = TARGET_SETS[_SET]
    assert target in SEED_DIRS


def test_adversarial_name_matches_build_script():
    """A rename on either side would point the set at a file nobody builds."""
    script = (_ROOT / "tools" / "build_targets.sh").read_text()
    built = {
        f"png_read{suffix}.so"
        for suffix in re.findall(r'OUT_SUFFIX="(_tracecmp)"', script)
        if '-o "$TARGETS/png_read${OUT_SUFFIX}.so"' in script
    }
    (target, _), *_ = TARGET_SETS[_SET]
    assert Path(target).name in built
