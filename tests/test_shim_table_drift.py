"""tools/shim_table_drift.py: the table specs' view of afl_shim.c must match the C.

The real C has no findings; each mutation of it (and the real pre-fix source from git
history) must be reported, otherwise the check could be passing vacuously.
"""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_c")
_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "tools")]

import c_frontend  # noqa: E402
import shim_table_drift  # noqa: E402

_SRC = (_ROOT / shim_table_drift.C_SOURCE).read_text()


def _findings(tmp_path: Path, src: str) -> list[str]:
    p = tmp_path / "afl_shim.c"
    p.write_text(src)
    return shim_table_drift.check_c(c_frontend.parse(p))


def _in_fn(src: str, header: str, old: str, new: str) -> str:
    """Replace *old* with *new* inside the function whose definition starts with *header*."""
    a = src.index(header)
    b = src.index("\n}\n", a)
    assert old in src[a:b], old
    return src[:a] + src[a:b].replace(old, new, 1) + src[b:]


def test_real_c_has_no_drift(tmp_path):
    assert _findings(tmp_path, _SRC) == []


_PROBE = "static inline int __afl_probe_slot"
_RUN = "static inline int __afl_probe_run"
_MUTANTS = {
    "vector probe gives up on a lost claim": (
        lambda s: _in_fn(
            s,
            _RUN,
            "if (__builtin_expect(__afl_probe_slot(area, start + at, edge_id, tag), 1)) return 1;",
            "return __afl_probe_slot(area, start + at, edge_id, tag);",
        ),
        "GiveUp=TRUE",
    ),
    "claim is a plain store": (
        lambda s: s.replace("__atomic_compare_exchange_n", "__plain_exchange"),
        "not a compare-and-swap",
    ),
    "stale same-edge slot no longer reclaimed": (
        lambda s: _in_fn(s, _PROBE, "__afl_slot_reclaim(", "__afl_skip("),
        "__afl_slot_reclaim call",
    ),
    "tag narrowed from 8 bits": (
        lambda s: s.replace("#define __AFL_GEN_MASK 0xFFu", "#define __AFL_GEN_MASK 0x0Fu"),
        "__AFL_GEN_MASK",
    ),
    "wipe on wrap does not zero edge_id": (
        lambda s: s.replace("__afl_area[i].edge_id = 0;", ";", 1),
        "does not zero both",
    ),
    "plain edge_id store back in the probe": (
        lambda s: _in_fn(
            s, _PROBE, "one 8-byte load */", "one 8-byte load */\n    area[idx].edge_id = edge_id;"
        ),
        "plain store to `area[idx].edge_id`",
    ),
    "count no longer saturates": (
        lambda s: _in_fn(s, _PROBE, "0x00FFFFFFu) != 0x00FFFFFFu", "0x00FFFFFFu) != 0x0u"),
        "saturating-count guard",
    ),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_mutation_is_reported(tmp_path, name):
    mutate, expect = _MUTANTS[name]
    mutated = mutate(_SRC)
    assert mutated != _SRC
    found = _findings(tmp_path, mutated)
    assert any(expect in f for f in found), (name, found)


def test_real_pre_fix_source_is_flagged_as_plain_store(tmp_path):
    """The shim as it was before the claim became a CAS (git history)."""
    r = subprocess.run(
        ["git", "-C", str(_ROOT), "log", "--format=%H", "--grep=claim is a compare-and-swap", "-n1"],
        capture_output=True, text=True,
    )  # fmt: skip
    fix = r.stdout.strip()
    if r.returncode != 0 or not fix:
        pytest.skip("fix commit not in this checkout's history")
    old = subprocess.run(
        ["git", "-C", str(_ROOT), "show", f"{fix}^:{shim_table_drift.C_SOURCE}"],
        capture_output=True, text=True,
    )  # fmt: skip
    if old.returncode != 0:
        pytest.skip("pre-fix source not available")
    found = _findings(tmp_path, old.stdout)
    assert any("not a compare-and-swap" in f for f in found), found
