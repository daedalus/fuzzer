"""Bench set ``gstreamer``: GStreamer noasan .so, the FFmpeg set's media sibling.

Same dictionary as ``ffmpeg`` so the two media sets differ by library alone.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools" / "lib"))

from eval_set import TARGET_SETS  # noqa: E402

_SET = "gstreamer"


def _default_version(script: str, var: str) -> str:
    """Default of ``VAR="${VAR:-x.y.z}"`` in a build/vendor script."""
    m = re.search(rf'{var}="\$\{{{var}:-([0-9.]+)\}}"', script)
    assert m, var
    return m.group(1)


def test_targets_noasan_build():
    targets = [t for t, _ in TARGET_SETS[_SET]]
    assert targets
    assert all(re.search(r"gstreamer_read_[0-9.]+_noasan\.so$", t) for t in targets)


def test_falsify_flags_match_ffmpeg():
    (_, gst_flags), *_ = TARGET_SETS[_SET]
    (_, ff_flags), *_ = TARGET_SETS["ffmpeg"]
    assert gst_flags == ff_flags


def test_adversarial_version_matches_build_and_vendor_defaults():
    """A version bump on one side would point the set at a file nobody builds."""
    build = _default_version((_ROOT / "tools/build_targets.sh").read_text(), "GSTREAMER_VERSION")
    vendor = _default_version((_ROOT / "tools/vendor_gstreamer.sh").read_text(), "GST_VERSION")
    (target, _), *_ = TARGET_SETS[_SET]
    assert build == vendor
    assert Path(target).name == f"gstreamer_read_{build}_noasan.so"
