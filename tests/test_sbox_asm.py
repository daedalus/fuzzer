"""OpenSSL aes-x86_64 tables in ``.text``: doubled Te0/Td0 words, Te4/Td4 S-box copies.

Layout per ``crypto/aes/asm/aes-x86_64.pl``: ``_data_word`` emits each
word twice (``.long w,w``), words are the C table's byte-swapped values
(Te0[0] = 0xa56363c6), followed by four S-box copies (Te4) or four
S^-1 copies each trailed by 32 bytes of masks (Td4). Tables are generated
here with this file's own GF(2^8) multiply.
"""

import os
import shutil
import subprocess

import pytest

from fuzzer_tool.core.sbox_integrity import check_elf, check_target
from tests.test_sbox_ttables import AES, AES_INV, TD, TE, _words

pytestmark = pytest.mark.skipif(shutil.which("clang") is None, reason="clang required")

LIBCRYPTO = "/usr/lib/x86_64-linux-gnu/libcrypto.so.3"
TD4_MASKS = [0x80808080, 0x80808080, 0xFEFEFEFE, 0xFEFEFEFE, 0x1B1B1B1B, 0x1B1B1B1B, 0, 0]


def _bswap(w: int) -> int:
    return int.from_bytes(w.to_bytes(4, "big"), "little")


TE_ASM = [_bswap(w) for w in _words(AES, TE, 0)]
TD_ASM = [_bswap(w) for w in _words(AES_INV, TD, 0)]


def _doubled(words: list[int]) -> bytes:
    return b"".join(w.to_bytes(4, "little") * 2 for w in words)


def _te_block(words=TE_ASM, sbox=AES) -> bytes:
    return _doubled(words) + sbox * 4


def _td_block(words=TD_ASM, inv=AES_INV) -> bytes:
    masks = b"".join(m.to_bytes(4, "little") for m in TD4_MASKS)
    return _doubled(words) + (inv + masks) * 4


def _build(tmp_path, *blocks: bytes, name="t", section=".text") -> str:
    """Blocks emitted into *section* by top-level asm, as aes-x86_64.S does."""
    asm = []
    for k, blob in enumerate(blocks):
        body = ",".join(str(b) for b in blob)
        asm.append(f'"{section}\\n.align 64\\n.globl blk{k}\\nblk{k}:\\n.byte {body}\\n"')
    src = tmp_path / f"{name}.c"
    src.write_text("\n".join(f"__asm__({a});" for a in asm) + "\nint main(void) { return 0; }\n")
    out = tmp_path / name
    subprocess.run(["clang", "-O0", "-o", str(out), str(src)], check=True)
    return str(out)


def _set(words: list[int], idx: int, value: int) -> list[int]:
    out = list(words)
    out[idx] = value
    return out


def _flip_copy(block: bytes, entry: int, copy: int, byte: int) -> bytes:
    """Flip one byte of one copy of a doubled entry."""
    pos = entry * 8 + copy * 4 + byte
    return block[:pos] + bytes([block[pos] ^ 0x01]) + block[pos + 1 :]


def _summary(findings) -> list[tuple]:
    return [(f.name, f.entries, f.bijective) for f in findings]


# ---- control ----


def test_control_generator_matches_aes_x86_64_pl():
    assert TE_ASM[:4] == [0xA56363C6, 0x847C7CF8, 0x997777EE, 0x8D7B7BF6]
    assert TD_ASM[:4] == [
        0x50A7F451,
        0x5365417E,
        0xC3A4171A,
        0x965E273A,
    ]  # as in Debian libcrypto.so.3 .text


def test_control_exact_asm_tables_are_clean(tmp_path):
    assert check_target(_build(tmp_path, _te_block(), _td_block())) == []


# ---- detection ----


def test_regression_corrupt_doubled_te_word_in_text(tmp_path):
    """asm tables live in .text, which the data-section scan never read."""
    block = _te_block(_set(TE_ASM, 0x20, TE_ASM[0x21]))
    path = _build(tmp_path, block)

    findings = check_target(path)

    assert _summary(findings) == [("aes_te0_asm", (0x20,), False)]
    with open(path, "rb") as f:
        assert findings[0].offset == f.read().find(block)


RODATA = ".section .rodata"  # OpenSSL >= 3.2 perlasm emits the tables here


def test_control_exact_asm_tables_in_rodata_are_clean(tmp_path):
    assert check_target(_build(tmp_path, _te_block(), _td_block(), section=RODATA)) == []


def test_regression_corrupt_doubled_te_word_in_rodata(tmp_path):
    """OpenSSL 3.5 (Ubuntu 26.04) puts the doubled tables in .rodata: missed."""
    block = _te_block(_set(TE_ASM, 0x20, TE_ASM[0x21]))
    path = _build(tmp_path, block, section=RODATA)

    findings = check_target(path)

    assert _summary(findings) == [("aes_te0_asm", (0x20,), False)]
    with open(path, "rb") as f:
        assert findings[0].offset == f.read().find(block)


def test_regression_corrupt_td_word_in_rodata(tmp_path):
    block = _td_block(_set(TD_ASM, 77, 0))
    findings = check_target(_build(tmp_path, block, section=RODATA))

    assert [(f.name, f.entries) for f in findings] == [("aes_td0_asm", (77,))]


def test_corrupt_second_copy_only(tmp_path):
    """The copies disagree: the entry is bad, the S column (copy 0) is intact."""
    findings = check_target(_build(tmp_path, _flip_copy(_te_block(), 9, 1, 1)))

    assert _summary(findings) == [("aes_te0_asm", (9,), True)]


def test_corrupt_td_word(tmp_path):
    findings = check_target(_build(tmp_path, _td_block(_set(TD_ASM, 77, 0))))

    assert [(f.name, f.entries) for f in findings] == [("aes_td0_asm", (77,))]


def test_corrupt_te4_copy_in_text(tmp_path):
    bad = bytearray(AES)
    bad[0x33] = AES[0x34]
    block = _doubled(TE_ASM) + AES * 2 + bytes(bad) + AES

    findings = check_target(_build(tmp_path, block))

    assert _summary(findings) == [("aes", (0x33,), False)]


def test_corrupt_td4_copy_in_text(tmp_path):
    bad = bytearray(AES_INV)
    bad[0] ^= 0xFF
    masks = b"".join(m.to_bytes(4, "little") for m in TD4_MASKS)
    block = _doubled(TD_ASM) + (AES_INV + masks) * 3 + bytes(bad) + masks

    assert [(f.name, f.entries) for f in check_target(_build(tmp_path, block))] == [
        ("aes_inv", (0,))
    ]


@pytest.mark.parametrize("idx", [0, 255])
def test_adversarial_corruption_at_table_edges(tmp_path, idx):
    findings = check_target(_build(tmp_path, _te_block(_set(TE_ASM, idx, 0))))

    assert [(f.name, f.entries) for f in findings] == [("aes_te0_asm", (idx,))]


# ---- falsification / adversarial ----


def test_falsify_heavily_altered_table(tmp_path):
    words = [0 if i % 2 else w for i, w in enumerate(TE_ASM)]
    assert check_target(_build(tmp_path, _doubled(words))) == []


def test_adversarial_table_cut_at_file_end(tmp_path):
    block = _te_block(_set(TE_ASM, 3, 0))
    with open(_build(tmp_path, block), "rb") as f:
        elf = f.read()

    assert check_elf(elf[: elf.find(block) + 1024]) == []


@pytest.mark.skipif(not os.path.exists(LIBCRYPTO), reason="needs system libcrypto.so.3")
def test_real_libcrypto_asm_tables():
    with open(LIBCRYPTO, "rb") as f:
        elf = f.read()
    te = _doubled(TE_ASM)
    off = elf.find(te)
    if off == -1:
        pytest.skip("libcrypto built without aes-x86_64 tables")

    assert check_elf(elf, LIBCRYPTO) == []  # control: shipped tables are exact

    pos = off + 8 * 100
    bad = elf[:pos] + b"\0" * 8 + elf[pos + 8 :]
    assert [(f.name, f.entries) for f in check_elf(bad, LIBCRYPTO)] == [("aes_te0_asm", (100,))]
