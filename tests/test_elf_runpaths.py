"""``elf.runpaths``: DT_RUNPATH / DT_RPATH search directories of an image.

Fixtures are clang-built binaries; expected directories are the literal
``-rpath`` arguments, not derived from the reader.
"""

import shutil
import subprocess

import pytest

from fuzzer_tool.core.elf import RunpathKind, runpath_kind, runpaths

pytestmark = pytest.mark.skipif(shutil.which("clang") is None, reason="clang required")


def _build(tmp_path, *ldflags: str) -> bytes:
    src = tmp_path / "t.c"
    src.write_text("int main(void) { return 0; }\n")
    out = tmp_path / "t"
    subprocess.run(["clang", "-O0", "-o", str(out), str(src), *ldflags], check=True)
    return out.read_bytes()


def test_runpath_entries_in_order(tmp_path):
    elf = _build(tmp_path, "-Wl,--enable-new-dtags,-rpath,/opt/a:$ORIGIN/lib")

    assert runpaths(elf) == (b"/opt/a", b"$ORIGIN/lib")


def test_legacy_rpath(tmp_path):
    elf = _build(tmp_path, "-Wl,--disable-new-dtags,-rpath,/opt/b")

    assert runpaths(elf) == (b"/opt/b",)


def test_falsify_no_rpath_is_empty(tmp_path):
    assert runpaths(_build(tmp_path)) == ()


def test_adversarial_empty_components_dropped(tmp_path):
    elf = _build(tmp_path, "-Wl,--enable-new-dtags,-rpath,:/opt/c::")

    assert runpaths(elf) == (b"/opt/c",)


@pytest.mark.parametrize(
    "mangle",
    [
        lambda b: b[:40],
        lambda b: b"MZ" + b[2:],
        lambda b: b[:60] + b"\xff\xff" + b[62:],
        lambda b: b[:40] + (2**63).to_bytes(8, "little") + b[48:],
    ],
)
def test_adversarial_corrupt_headers(tmp_path, mangle):
    elf = _build(tmp_path, "-Wl,-rpath,/opt/d")

    assert runpaths(mangle(elf)) is None


# ---- runpath_kind: RPATH dirs precede LD_LIBRARY_PATH, RUNPATH dirs follow it ----


@pytest.mark.parametrize(
    ("flags", "kind"),
    [
        (("-Wl,--enable-new-dtags,-rpath,/opt/a",), RunpathKind.RUNPATH),
        (("-Wl,--disable-new-dtags,-rpath,/opt/a",), RunpathKind.RPATH),
    ],
    ids=["runpath", "rpath"],
)
def test_runpath_kind(tmp_path, flags, kind):
    assert runpath_kind(_build(tmp_path, *flags)) is kind


def test_falsify_runpath_kind_none_without_paths(tmp_path):
    assert runpath_kind(_build(tmp_path)) is None


@pytest.mark.parametrize("blob", [b"", b"\x7fELF" + b"\0" * 60, b"MZ" * 40])
def test_adversarial_runpath_kind_malformed(blob):
    assert runpath_kind(blob) is None


# ---- exec_section_spans ----


def test_exec_section_spans_cover_text(tmp_path):
    from fuzzer_tool.core.elf import exec_section_spans

    elf = _build(tmp_path)
    marker = bytes.fromhex("f30f1efa")  # endbr64 / any code byte run lives in a span
    spans = exec_section_spans(elf)

    assert spans and all(0 <= lo < hi <= len(elf) for lo, hi in spans)
    assert all(elf.find(marker, lo, hi) != -1 or hi - lo < 64 for lo, hi in spans)
