"""S-box integrity check: corrupted cipher tables in a target's data sections.

Fixtures are tiny clang-built ELFs whose ``const`` arrays hold a published
S-box, exact or with entries changed. Reference tables here are literals
(FIPS 197, PRESENT CHES 2007), not taken from the module under test.
"""

import shutil
import subprocess
from unittest.mock import patch

import pytest

from fuzzer_tool.core.sbox_integrity import (
    REFERENCES,
    SboxFinding,
    check_elf,
    check_target,
    scan_image,
)

pytestmark = pytest.mark.skipif(shutil.which("clang") is None, reason="clang required")

# FIPS 197 figure 7.
AES = bytes.fromhex(
    "637c777bf26b6fc53001672bfed7ab76ca82c97dfa5947f0add4a2af9ca472c0"
    "b7fd9326363ff7cc34a5e5f171d8311504c723c31896059a071280e2eb27b275"
    "09832c1a1b6e5aa0523bd6b329e32f8453d100ed20fcb15b6acbbe394a4c58cf"
    "d0efaafb434d338545f9027f503c9fa851a3408f929d38f5bcb6da2110fff3d2"
    "cd0c13ec5f974417c4a77e3d645d197360814fdc222a908846eeb814de5e0bdb"
    "e0323a0a4906245cc2d3ac629195e479e7c8376d8dd54ea96c56f4ea657aae08"
    "ba78252e1ca6b4c6e8dd741f4bbd8b8a703eb5664803f60e613557b986c11d9e"
    "e1f8981169d98e949b1e87e9ce5528df8ca1890dbfe6426841992d0fb054bb16"
)
AES_INV = bytes(AES.index(i) for i in range(256))
PRESENT = bytes((0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2))
AES_UNIFORMITY = 4  # max DDT entry of the AES S-box
PRESENT_UNIFORMITY = 4


def _flip(table: bytes, *idx: int) -> bytes:
    """Change entries to the value of their neighbour: breaks bijectivity."""
    out = bytearray(table)
    for i in idx:
        out[i] = table[(i + 1) % len(table)]
    return bytes(out)


def _swap(table: bytes, i: int, j: int) -> bytes:
    out = bytearray(table)
    out[i], out[j] = out[j], out[i]
    return bytes(out)


def _build(tmp_path, *tables: bytes, name="t") -> str:
    """Compile a probe whose ``main`` touches every table so none is dropped."""
    decls = []
    for k, table in enumerate(tables):
        init = ",".join(str(b) for b in table)
        decls.append(f"__attribute__((used)) const uint8_t tab{k}[{len(table)}] = {{{init}}};")
    uses = " + ".join(f"tab{k}[argc]" for k in range(len(tables))) or "0"
    src = tmp_path / f"{name}.c"
    src.write_text(
        "#include <stdint.h>\n"
        + "\n".join(decls)
        + f"\nint main(int argc, char **argv) {{ (void)argv; return {uses}; }}\n"
    )
    out = tmp_path / name
    subprocess.run(["clang", "-O0", "-o", str(out), str(src)], check=True)
    return str(out)


def _elf(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# ---- references ----


def test_references_match_published_tables():
    from fuzzer_tool.core.skipjack import F_TABLE

    assert REFERENCES["aes"] == AES
    assert REFERENCES["aes_inv"] == AES_INV
    assert REFERENCES["present"] == PRESENT
    assert REFERENCES["skipjack_f"] == bytes(F_TABLE)


# ---- control (Hard Rule 46) ----


@pytest.mark.parametrize("table", [AES, AES_INV, PRESENT], ids=["aes", "aes_inv", "present"])
def test_control_exact_table_is_clean(tmp_path, table):
    assert check_target(_build(tmp_path, table)) == []


def test_control_reference_against_itself_in_raw_image():
    for table in REFERENCES.values():
        image = b"\x00" * 64 + table + b"\x00" * 64
        assert scan_image(image, [(0, len(image))]) == []


# ---- detection ----


def test_regression_single_corrupt_aes_entry(tmp_path):
    bad = _flip(AES, 0x10)
    path = _build(tmp_path, bad)

    findings = check_target(path)

    assert findings == [
        SboxFinding(
            image=path,
            name="aes",
            offset=_elf(path).find(bad),
            entries=(0x10,),
            bijective=False,
            uniformity=findings[0].uniformity,
            ref_uniformity=AES_UNIFORMITY,
        )
    ]


def test_swapped_entries_stay_bijective(tmp_path):
    findings = check_target(_build(tmp_path, _swap(AES, 3, 200)))

    assert [(f.name, f.entries, f.bijective) for f in findings] == [("aes", (3, 200), True)]


@pytest.mark.parametrize(
    ("name", "table", "idx"),
    [("aes_inv", AES_INV, 77), ("present", PRESENT, 9)],
)
def test_detects_other_tables(tmp_path, name, table, idx):
    findings = check_target(_build(tmp_path, _flip(table, idx)))

    assert [(f.name, f.entries) for f in findings] == [(name, (idx,))]
    assert findings[0].ref_uniformity == (
        AES_UNIFORMITY if name == "aes_inv" else PRESENT_UNIFORMITY
    )


def test_detects_skipjack_f_corruption(tmp_path):
    from fuzzer_tool.core.skipjack import F_TABLE

    findings = check_target(_build(tmp_path, _flip(bytes(F_TABLE), 128)))

    assert [(f.name, f.entries) for f in findings] == [("skipjack_f", (128,))]


@pytest.mark.parametrize("idx", [0, 255])
def test_adversarial_corruption_at_table_edges(tmp_path, idx):
    """First/last entries sit in the outer anchor chunks."""
    findings = check_target(_build(tmp_path, _flip(AES, idx)))

    assert [f.entries for f in findings] == [(idx,)]


def test_adversarial_two_corrupt_copies_two_findings(tmp_path):
    findings = check_target(_build(tmp_path, _flip(AES, 5), _flip(AES, 250)))

    assert sorted(f.entries for f in findings) == [(5,), (250,)]


def test_adversarial_exact_and_corrupt_copy(tmp_path):
    findings = check_target(_build(tmp_path, AES, _flip(AES, 42)))

    assert [f.entries for f in findings] == [(42,)]


def _linked(tmp_path, table: bytes) -> tuple[str, str]:
    """(target, lib): the table lives in ``libprov.so``, found via $ORIGIN RUNPATH."""
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    init = ",".join(str(b) for b in table)
    lib_src = tmp_path / "prov.c"
    lib_src.write_text(
        "#include <stdint.h>\n"
        f"__attribute__((used)) const uint8_t tab[{len(table)}] = {{{init}}};\n"
        "int prov(int i) { return tab[i]; }\n"
    )
    lib = lib_dir / "libprov.so"
    subprocess.run(
        ["clang", "-shared", "-fPIC", "-Wl,-soname,libprov.so", "-o", str(lib), str(lib_src)],
        check=True,
    )
    src = tmp_path / "main.c"
    src.write_text(
        "int prov(int);\nint main(int argc, char **argv) { (void)argv; return prov(argc); }\n"
    )
    target = tmp_path / "main"
    subprocess.run(
        ["clang", "-o", str(target), str(src), f"-L{lib_dir}", "-lprov",
         "-Wl,--enable-new-dtags,-rpath,$ORIGIN/lib"],
        check=True,
    )  # fmt: skip
    return str(target), str(lib)


def test_detects_corruption_in_linked_library(tmp_path):
    target, lib = _linked(tmp_path, _flip(AES, 0x33))

    findings = check_target(target)

    assert [(f.image, f.name, f.entries) for f in findings] == [(lib, "aes", (0x33,))]
    assert findings[0].offset == _elf(lib).find(_flip(AES, 0x33))


def test_control_exact_table_in_linked_library_is_clean(tmp_path):
    target, _lib = _linked(tmp_path, AES)

    assert check_target(target) == []


# ---- falsification ----


def test_falsify_heavily_altered_table_is_not_a_near_copy(tmp_path):
    """Half the entries changed: a different table, not a corrupted AES."""
    assert check_target(_build(tmp_path, _flip(AES, *range(0, 256, 2)))) == []


def test_falsify_plain_binary_is_clean(tmp_path):
    assert check_target(_build(tmp_path)) == []


def test_falsify_aes_head_only_is_clean(tmp_path):
    assert check_target(_build(tmp_path, AES[:16])) == []


def test_adversarial_table_straddling_file_end(tmp_path):
    elf = _elf(_build(tmp_path, _flip(AES, 200)))
    cut = elf.find(AES[:16]) + 128
    assert check_elf(elf[:cut]) == []


@pytest.mark.parametrize(
    "mangle",
    [
        lambda b: b[:40],
        lambda b: b"MZ" + b[2:],
        lambda b: b[:60] + b"\xff\xff" + b[62:],
    ],
)
def test_adversarial_corrupt_headers(tmp_path, mangle):
    assert check_elf(mangle(_elf(_build(tmp_path, _flip(AES, 1))))) == []


def test_missing_target_is_empty(tmp_path):
    assert check_target(str(tmp_path / "absent")) == []


# ---- wiring ----


def _fuzzer(tmp_path, target):
    from fuzzer_tool.services.fuzzer import Fuzzer

    with patch("os.access", return_value=True):
        return Fuzzer(
            target=target,
            corpus_dir=str(tmp_path / "corpus"),
            crashes_dir=str(tmp_path / "crashes"),
            max_len=4096,
            timeout=1,
            cmplog=False,  # no FIFO left in ~/.cache
        )


def test_fuzzer_reports_corrupt_sbox_at_startup(tmp_path, capsys):
    f = _fuzzer(tmp_path, _build(tmp_path, _flip(AES, 0x10)))

    assert [(x.name, x.entries) for x in f.sbox_findings] == [("aes", (0x10,))]
    out = capsys.readouterr().out
    assert out.count("S-box integrity:") == 1
    assert "aes" in out


def test_fuzzer_clean_sbox_prints_nothing(tmp_path, capsys):
    f = _fuzzer(tmp_path, _build(tmp_path, AES))

    assert f.sbox_findings == []
    assert "S-box integrity:" not in capsys.readouterr().out


# ---- run report ----


def test_report_section_lists_findings(tmp_path):
    from types import SimpleNamespace

    from fuzzer_tool.core.sbox_integrity import describe
    from fuzzer_tool.services.report import _sbox_integrity

    findings = check_target(_build(tmp_path, _flip(AES, 0x10), _flip(AES, 0x80)))

    text = _sbox_integrity(SimpleNamespace(sbox_findings=findings))

    assert "--- S-box Integrity ---" in text
    for finding in findings:
        assert f"  [!] {describe(finding)}" in text


@pytest.mark.parametrize("f", [{"sbox_findings": []}, {}], ids=["clean", "never-checked"])
def test_falsify_report_section_empty_without_findings(f):
    from types import SimpleNamespace

    from fuzzer_tool.services.report import _sbox_integrity

    assert _sbox_integrity(SimpleNamespace(**f)) == ""


def test_generate_report_includes_sbox_section(tmp_path):
    from fuzzer_tool.services.report import generate_report

    f = _fuzzer(tmp_path, _build(tmp_path, _flip(AES, 0x10)))

    report = generate_report(f, str(tmp_path / "corpus"), str(tmp_path / "crashes"))

    assert "--- S-box Integrity ---" in report
    assert "entries [0x10]" in report
