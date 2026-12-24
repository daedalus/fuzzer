"""TLA+ model of the ELF readers (``core/elf.py``), run from the real functions.

Controls: dropping the payload bound or corrupting name reads must each fail
their invariant (non-vacuity). Regressions: the counterexamples TLC found.
"""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_elf  # noqa: E402
import tla_extract  # noqa: E402
import tla_parsers  # noqa: E402

from fuzzer_tool.core import elf  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_BASE = (("last", tla_elf.ENT_FULL),)  # one layout: enough for each control


def _violations(tmp: Path, layouts=tla_elf.LAYOUTS) -> set[str]:
    states = tla_elf.explore(layouts)
    model = tla_extract.Model(*tla_parsers.emit(states, "Elf", tla_elf.INVARIANTS))
    (tmp / f"{model.name}.tla").write_text(model.tla)
    (tmp / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))
    res = tla_extract.run_spec(tmp, model.name, _JAR)
    assert res.completed, res.violations
    return set(res.violations)


def _poke(img: tla_elf.Image, sec: str, fld: str, value: int) -> bytes:
    at, code = tla_elf.SH_FIELDS[fld]
    data = bytearray(img.data)
    struct.pack_into(code, data, img.sh_at(sec) + at, value)
    return bytes(data)


@needs_tlc
def test_invariants_hold(tmp_path):
    assert _violations(tmp_path) == set()


@needs_tlc
def test_control_unbounded_payload_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(elf, "_payload_in_bounds", lambda n, off, size: True)

    assert "NeverRaises" in _violations(tmp_path, _BASE)


@needs_tlc
def test_control_bad_names_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(elf, "_cstr", lambda data, at, limit: b"x")

    assert "ParsesAsBuilt" in _violations(tmp_path, _BASE)


def test_control_against_itself():
    """Oracle vs itself: every whole-image state is good, and a cut never beats whole."""
    states = tla_elf.explore(_BASE)
    whole = [s for s in states if s["cls"] == "whole"]

    assert {s["kind"] for s in whole} == set(tla_elf.READERS)
    assert all(s["good"] and s["sub"] for s in whole)


def test_every_reader_is_modeled():
    kinds = {s["kind"] for s in tla_elf.explore(_BASE)}

    assert kinds == set(tla_elf.READERS)


# ── Regressions: each a counterexample TLC reported ──


@pytest.mark.parametrize("data", [b"", b"\x7fELF", b"\x7fELF\x02\x01" + bytes(20)])
def test_regression_plt_map_short_input(data):
    assert elf.plt_map(data) == {}


@pytest.mark.parametrize(
    ("tail", "read"),
    [
        (".text", lambda b: list(elf._iter_exec_sections(b))),
        (".text", elf.plt_map),
        (".gnu.version_r", elf._glibc_from_verneed),
    ],
)
def test_regression_short_shdr_last_entry(tail, read):
    """40-byte entries: sh_link (+40) / sh_entsize (+56) of the last one is past the image."""
    img = tla_elf.build("last", tla_elf.ENT_MIN, tail)

    assert read(bytes(img.data)) in (None, {}, [])


def test_regression_symbol_names_short_shdr(tmp_path):
    img = tla_elf.build("last", tla_elf.ENT_MIN, ".dynsym")
    path = tmp_path / "t.elf"
    path.write_bytes(bytes(img.data))

    assert elf._symbol_names(str(path)) == []
    assert elf.glibc_build_version(str(path)) == ""


@pytest.mark.parametrize("fld", ["sh_offset", "sh_size"])
@pytest.mark.parametrize("value", [1 << 63, -1])  # -1: one byte short of the image
def test_regression_call_sites_hostile_payload(tmp_path, fld, value):
    img = tla_elf.build()
    n = len(img.data)
    path = tmp_path / "t.elf"
    path.write_bytes(_poke(img, ".text", fld, value % n if value < 0 else value))

    assert elf.trace_pc_call_sites(str(path)) in (None, 0)
    assert elf.trace_cmp_call_sites(str(path)) is None
    assert elf.sancov_guard_status(str(path)) == "present"


def test_regression_data_ranges_unnamed_sections():
    """.shstrtab past the image: loader sections (.dynamic) must not become spans."""
    img = tla_elf.build("first")
    cut = img.off[".shstrtab"] - 1

    assert elf.data_ranges(bytes(img.data[:cut])) is None


def test_regression_exec_spans_skip_cut_section():
    """TLC NoPhantom: a code section cut by truncation came back clamped,
    ``(1312, 1313)`` for the built ``(1312, 1344)``; spans now cover whole sections only."""
    img = tla_elf.build("first", tla_elf.ENT_FULL)
    built = tla_elf.expected(img)["exec_section_spans"]
    lo, hi = built[0]

    assert elf.exec_section_spans(img.data) == built  # control: uncut image
    assert elf.exec_section_spans(img.data[: lo + 1]) == []
    assert elf.exec_section_spans(img.data[:hi]) == [built[0]]
