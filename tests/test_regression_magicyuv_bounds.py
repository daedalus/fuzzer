"""MagicYUV header guards and chunk round-trip, checked directly and with TLC."""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_parsers  # noqa: E402

from fuzzer_tool.core.mutations import magicyuv  # noqa: E402

_JAR = tla_extract.find_jar()


@pytest.mark.parametrize(
    ("op", "size"),
    [("_mutate_width", 12), ("_mutate_height", 16), ("_mutate_stride", 20)],
)
def test_short_header_is_left_alone(op, size):
    chunk = magicyuv.AviChunk(b"vprp", size, bytes(size))

    getattr(magicyuv.MagicYUVMutator(seed=1), op)(b"AVI ", [chunk], 4096)

    assert chunk.data == bytes(size)


@pytest.mark.parametrize("state", tla_parsers.explore_magicyuv(), ids=str)
def test_every_modeled_state(state):
    assert state["ok"] and state["kept"]


@pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
def test_tlc(tmp_path):
    model = tla_extract.PY_MACHINES["magicyuv"]()
    (tmp_path / f"{model.name}.tla").write_text(model.tla)
    (tmp_path / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))

    res = tla_extract.run_spec(tmp_path, model.name, _JAR)

    assert res.completed
    assert not res.violations


def test_truncated_chunk_round_trips():
    """Adversarial: declared size far past the end must not gain or lose bytes."""
    body = b"AVI JUNK" + struct.pack("<I", 999) + b"abc"
    raw = b"RIFF" + struct.pack("<I", len(body)) + body

    assert magicyuv.serialize_avi_chunks(*magicyuv.parse_avi_chunks(raw)) == raw
