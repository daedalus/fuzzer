"""Big-endian TIFF must parse and mutate like little-endian; checked with TLC too."""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_parsers  # noqa: E402

from fuzzer_tool.core.mutations.tiff import TiffMutator, parse_tiff  # noqa: E402

_JAR = tla_extract.find_jar()
_MM = b"MM" + struct.pack(">HIH", 42, 8, 1) + struct.pack(">HHII", 256, 3, 1, 640)


def test_big_endian_fields():
    header = parse_tiff(_MM)

    assert header is not None
    assert [(e.tag, e.count, e.value_offset) for e in header.ifd_entries] == [(256, 1, 640)]


def test_byte_order_op_edits_big_endian():
    out = TiffMutator(seed=1)._corrupt_byte_order(_MM, parse_tiff(_MM), 4096)

    assert out != _MM


@pytest.mark.parametrize("magic", [b"II\x00\x2a", b"MM\x2a\x00"])
def test_mismatched_magic_rejected(magic):
    """Falsification: magic in the other byte order is not a TIFF."""
    assert parse_tiff(magic + bytes(16)) is None


def test_every_modeled_state():
    states = tla_parsers.explore_tiff()

    assert [s for s in states if not (s["ok"] and s["good"])] == []
    assert any(s["kind"] == "op" for s in states)


@pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
def test_tlc(tmp_path):
    model = tla_extract.PY_MACHINES["tiff"]()
    (tmp_path / f"{model.name}.tla").write_text(model.tla)
    (tmp_path / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))

    res = tla_extract.run_spec(tmp_path, model.name, _JAR)

    assert res.completed
    assert not res.violations
