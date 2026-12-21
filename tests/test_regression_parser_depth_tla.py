"""TLA+ model of the nested-container parsers, run from the real functions.

Controls: a cap above Python's recursion limit and an unbounded comp-algo scan
must each fail their invariant (non-vacuity).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_parsers  # noqa: E402

from fuzzer_tool.core.mutations import avif, isobmff, mkv_codec_cfg, rlp, webm, webp  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


def _violations(tmp: Path) -> set[str]:
    model = tla_extract.PY_MACHINES["parser_depth"]()
    (tmp / f"{model.name}.tla").write_text(model.tla)
    (tmp / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))
    res = tla_extract.run_spec(tmp, model.name, _JAR)
    assert res.completed, res.violations
    return set(res.violations)


@needs_tlc
def test_invariants_hold(tmp_path):
    assert _violations(tmp_path) == set()


@needs_tlc
def test_uncapped_parsers_fail(tmp_path, monkeypatch):
    for module in (webm, isobmff, avif, webp, rlp):
        monkeypatch.setattr(module, "MAX_NEST_DEPTH", 10**6)

    assert {"NoRecursionError", "DepthBounded"} <= _violations(tmp_path)


@needs_tlc
def test_unbounded_scan_fails(tmp_path, monkeypatch):
    def old(leaf):
        data = leaf.data
        return [p for p in range(len(data) - 1) if data[p : p + 2] == b"\x42\x54"]

    monkeypatch.setattr(mkv_codec_cfg, "_comp_algo_positions", old)

    assert _violations(tmp_path) == {"ReadInBounds"}


def test_every_parser_is_modeled():
    kinds = {s["kind"] for s in tla_parsers.explore()}

    assert kinds == {*tla_parsers.PARSERS, "scan"}
