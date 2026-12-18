"""``tla_extract.py --coverage``: registries and specs map onto real files."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_coverage  # noqa: E402
import tla_extract  # noqa: E402

_MUT = "src/fuzzer_tool/core/mutations"


def _hits() -> dict[str, set[str]]:
    return tla_coverage.modeled(tla_extract.MACHINES, tla_extract.PY_SOURCES)


def test_every_python_machine_declares_sources():
    """A new builder without PY_SOURCES would be reported as unmodeled."""
    assert set(tla_extract.PY_SOURCES) == set(tla_extract.PY_MACHINES)


def test_every_modeled_path_exists():
    missing = [p for p in _hits() if not (tla_coverage.ROOT / p).is_file()]

    assert missing == []


def test_all_three_model_kinds_are_found():
    hits = _hits()

    assert "magicyuv" in hits[f"{_MUT}/magicyuv.py"]
    assert any("forkserver" in m for m in hits["src/fuzzer_tool/adapters/forkserver.py"])
    assert "OpGenetic.tla (hand)" in hits["src/fuzzer_tool/core/schedulers/op_genetic.py"]
    assert f"{_MUT}/zip.py" not in hits


def test_cli_filter(capsys):
    assert tla_extract.main(["--coverage", "mutations/zip"]) == 0

    out = capsys.readouterr().out
    assert "zip.py" in out
    assert "magicyuv" not in out
    assert "0/1 files modeled" in out


def test_machine_still_required():
    with pytest.raises(SystemExit):
        tla_extract.main([])


def _fake_tree(tmp_path, spec: str):
    (tmp_path / "src" / "fuzzer_tool" / "core").mkdir(parents=True)
    for name in ("alpha.py", "beta.py"):
        (tmp_path / "src" / "fuzzer_tool" / "core" / name).write_text("")
    (tmp_path / "formal" / "tla").mkdir(parents=True)
    (tmp_path / "formal" / "tla" / "M.tla").write_text(spec)


def test_regression_body_comment_does_not_count_as_coverage(tmp_path, monkeypatch):
    # Ported from hiv_research 7725ac2: a file named in a spec's body (an
    # example, a comparison) is not modeled by it; only the header counts.
    spec = (
        "\\* Models core/alpha.py\n"
        "---- MODULE M ----\n"
        "VARIABLE x\n"
        "\\* unlike core/beta.py, which retries\n"
        "Init == x = 0\n"
        "====\n"
    )
    _fake_tree(tmp_path, spec)
    monkeypatch.setattr(tla_coverage, "ROOT", tmp_path)

    hits = tla_coverage.modeled({}, {})

    # Positive header control first: the header mention must still count.
    assert "src/fuzzer_tool/core/alpha.py" in hits
    assert "src/fuzzer_tool/core/beta.py" not in hits


def test_header_block_comment_counts(tmp_path, monkeypatch):
    spec = "(* Models\n   core/beta.py *)\n---- MODULE M ----\nVARIABLE x\n====\n"
    _fake_tree(tmp_path, spec)
    monkeypatch.setattr(tla_coverage, "ROOT", tmp_path)
    assert "src/fuzzer_tool/core/beta.py" in tla_coverage.modeled({}, {})
