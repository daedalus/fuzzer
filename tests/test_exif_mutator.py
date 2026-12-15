"""EXIF mutator: finds the block in each container, edits it, stays well formed."""

import struct
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.core.mutations.exif import ExifMutator, locate, minimal_exif, sniff_exif
from fuzzer_tool.core.operator_registry import REGISTRY

_EXIF = minimal_exif()


def _jpeg(body: bytes = _EXIF) -> bytes:
    return b"\xff\xd8\xff\xe1" + struct.pack(">H", len(body) + 2) + body + b"\xff\xd9"


def _png(body: bytes = _EXIF[6:]) -> bytes:
    chunk = b"eXIf" + body
    crc = struct.pack(">I", zlib.crc32(chunk))
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(body)) + chunk + crc


def _webp(body: bytes = _EXIF) -> bytes:
    chunk = b"EXIF" + struct.pack("<I", len(body)) + body
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


FILES = {"jpeg": _jpeg(), "png": _png(), "webp": _webp(), "bare": _EXIF}


@pytest.mark.parametrize("data", FILES.values(), ids=FILES)
def test_edits_stay_inside_the_block(data):
    blk = locate(data)
    mutator = ExifMutator(seed=7)
    changed = 0
    for _ in range(300):
        out = mutator.mutate(data)
        assert len(out) == len(data)
        assert out[: blk.start] == data[: blk.start]
        tail = blk.end + (4 if blk.crc is not None else 0)
        assert out[tail:] == data[tail:]
        changed += out != data

    assert changed > 200


@pytest.mark.parametrize("body", [_EXIF[6:], _EXIF], ids=["plain", "prefixed"])
def test_png_crc_is_recomputed(body):
    mutator = ExifMutator(seed=3)
    for _ in range(100):
        out = mutator.mutate(_png(body))

        assert struct.unpack(">I", out[-4:])[0] == zlib.crc32(out[12:-4])


@pytest.mark.parametrize("data", FILES.values(), ids=FILES)
def test_every_truncation_is_safe(data):
    """Adversarial: any prefix, mutated repeatedly, never raises."""
    mutator = ExifMutator(seed=1)
    for size in range(len(data) + 1):
        for _ in range(20):
            mutator.mutate(data[:size])


def test_survives_its_own_output():
    """Adversarial: stacked edits build loops and wild offsets."""
    mutator, data = ExifMutator(seed=5), FILES["jpeg"]
    for _ in range(5000):
        data = mutator.mutate(data)

    assert len(data) == len(FILES["jpeg"])


def test_jpeg_without_exif_gets_one():
    out = ExifMutator(seed=1).mutate(b"\xff\xd8\xff\xd9")

    assert locate(out) is not None
    assert ExifMutator(seed=1).mutate(b"\xff\xd8\xff\xd9", max_len=8) == b"\xff\xd8\xff\xd9"


def test_registered_and_gated():
    spec = REGISTRY._ops["exif_mutate"]

    assert spec.category == REGISTRY._ops["tiff_chunk_mutate"].category
    assert sniff_exif(FILES["png"])
    assert not sniff_exif(b"plain text")


def test_big_endian_tiff_offers_the_tiff_op():
    """Regression: the sniffer only knew the little-endian magic."""
    from fuzzer_tool.core.operator_registry import _FORMAT_SNIFFERS

    assert _FORMAT_SNIFFERS["tiff_chunk_mutate"](b"MM\x00*\x00\x00\x00\x08")


_JAR = tla_extract.find_jar()


@pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
def test_tlc(tmp_path):
    model = tla_extract.PY_MACHINES["exif"]()
    (tmp_path / f"{model.name}.tla").write_text(model.tla)
    (tmp_path / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))

    res = tla_extract.run_spec(tmp_path, model.name, _JAR)

    assert res.completed
    assert not res.violations
