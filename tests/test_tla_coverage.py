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
    assert f"{_MUT}/tiff.py" not in hits


def test_cli_filter(capsys):
    assert tla_extract.main(["--coverage", "mutations/tiff"]) == 0

    out = capsys.readouterr().out
    assert "tiff.py" in out
    assert "magicyuv" not in out
    assert "0/1 files modeled" in out


def test_machine_still_required():
    with pytest.raises(SystemExit):
        tla_extract.main([])
