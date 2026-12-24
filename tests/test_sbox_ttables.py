"""AES T-table integrity: corrupted Te/Td lookup tables in a target.

Tables are generated here from the FIPS 197 S-box with this file's own
GF(2^8) multiply, then spot-checked against OpenSSL ``aes_core.c`` words
(control: the generator itself is right before it judges the module).
"""

import shutil
import struct
import subprocess

import pytest

from fuzzer_tool.core.sbox_integrity import check_elf, check_target

pytestmark = pytest.mark.skipif(shutil.which("clang") is None, reason="clang required")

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
TE = (2, 1, 1, 3)
TD = (0x0E, 0x09, 0x0D, 0x0B)


def _mul(a: int, b: int) -> int:
    out = 0
    while b:
        if b & 1:
            out ^= a
        a = ((a << 1) ^ 0x11B) if a & 0x80 else a << 1
        b >>= 1
    return out


def _words(base: bytes, coefs: tuple[int, ...], k: int) -> list[int]:
    """OpenSSL T_k: word bytes MSB-first are coefs rotated right by k."""
    rot = coefs[-k:] + coefs[:-k] if k else coefs
    return [int.from_bytes(bytes(_mul(s, c) for c in rot), "big") for s in base]


TE0 = _words(AES, TE, 0)
TD0 = _words(AES_INV, TD, 0)


def _le(words: list[int]) -> bytes:
    return struct.pack("<256I", *words)


def _be(words: list[int]) -> bytes:
    return struct.pack(">256I", *words)


def _build(tmp_path, *tables: bytes, pad: int = 0, name="t") -> str:
    """Byte-array tables; *pad* leading bytes shift them off 4-byte alignment."""
    decls = []
    for k, table in enumerate(tables):
        blob = b"\x00" * pad + table
        init = ",".join(str(b) for b in blob)
        decls.append(f"__attribute__((used)) const uint8_t tab{k}[{len(blob)}] = {{{init}}};")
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


def _set_word(words: list[int], idx: int, value: int) -> list[int]:
    out = list(words)
    out[idx] = value
    return out


def _elf(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# ---- control: the test generator matches OpenSSL ----


def test_control_generator_matches_openssl_words():
    assert TE0[:2] == [0xC66363A5, 0xF87C7C84]
    assert _words(AES, TE, 1)[0] == 0xA5C66363
    assert TD0[0] == 0x51F4A750
    assert _words(AES_INV, TD, 1)[0] == 0x5051F4A7


@pytest.mark.parametrize("layout", [_le, _be], ids=["le", "be"])
def test_control_exact_tables_are_clean(tmp_path, layout):
    tables = [layout(_words(AES, TE, k)) for k in range(4)]
    tables += [layout(_words(AES_INV, TD, k)) for k in range(4)]
    assert check_target(_build(tmp_path, *tables)) == []


# ---- detection ----


def test_regression_corrupt_te0_word_in_s_column(tmp_path):
    """Word 0x10's S byte duplicated from word 0x11: the encoded S-box is non-bijective."""
    bad_word = TE0[0x11]
    table = _le(_set_word(TE0, 0x10, bad_word))
    path = _build(tmp_path, table)

    findings = check_target(path)

    assert [(f.name, f.entries, f.bijective) for f in findings] == [("aes_te0_le", (0x10,), False)]
    assert findings[0].offset == _elf(path).find(table)
    assert findings[0].ref_uniformity == 4


def test_corrupt_byte_outside_s_column_keeps_sbox_bijective(tmp_path):
    """Only the 3*S byte flipped: the word is wrong, the encoded S-box is not."""
    table = _le(_set_word(TE0, 7, TE0[7] ^ 0x01))  # LSB holds 3*S

    findings = check_target(_build(tmp_path, table))

    assert [(f.name, f.entries, f.bijective) for f in findings] == [("aes_te0_le", (7,), True)]


@pytest.mark.parametrize(
    ("name", "table"),
    [
        ("aes_te3_be", _be(_set_word(_words(AES, TE, 3), 200, 0))),
        ("aes_td2_le", _le(_set_word(_words(AES_INV, TD, 2), 9, 0))),
        ("aes_td1_be", _be(_set_word(_words(AES_INV, TD, 1), 128, 0))),
    ],
)
def test_detects_other_layouts(tmp_path, name, table):
    findings = check_target(_build(tmp_path, table))

    assert [f.name for f in findings] == [name]


def test_detects_replicated_te4(tmp_path):
    te4 = [s * 0x01010101 for s in AES]
    findings = check_target(_build(tmp_path, _le(_set_word(te4, 33, te4[34]))))

    assert [(f.name, f.entries) for f in findings] == [("aes_te4", (33,))]


@pytest.mark.parametrize("idx", [0, 255])
def test_adversarial_corruption_at_table_edges(tmp_path, idx):
    findings = check_target(_build(tmp_path, _le(_set_word(TE0, idx, 0))))

    assert [f.entries for f in findings] == [(idx,)]


@pytest.mark.parametrize("pad", [1, 2, 3])
def test_adversarial_unaligned_table(tmp_path, pad):
    findings = check_target(_build(tmp_path, _le(_set_word(TE0, 50, 0)), pad=pad))

    assert [(f.name, f.entries) for f in findings] == [("aes_te0_le", (50,))]


# ---- falsification ----


def test_falsify_heavily_altered_table_is_not_a_near_copy(tmp_path):
    words = list(TE0)
    for i in range(0, 256, 2):
        words[i] = 0
    assert check_target(_build(tmp_path, _le(words))) == []


def test_adversarial_table_straddling_file_end(tmp_path):
    table = _le(_set_word(TE0, 600 // 4, 0))
    elf = _elf(_build(tmp_path, table))
    cut = elf.find(table) + 512
    assert check_elf(elf[:cut]) == []
