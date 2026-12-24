"""S-box integrity check: near-copies of known cipher S-boxes in a target.

A cipher implementation whose S-box differs from the published table in a
few entries is broken for every key, and usually silently: encryption still
round-trips if the inverse table was derived from the corrupted one. This
scans the target's data sections (``elf.word_section_spans``) for tables
that are close to, but not equal to, a known S-box::

    .rodata: 63 7c 77 7b f2 6b 6f c5 30 01 67 2b ... 76 | ca 82 ...
                                              ^^ entry 0x0a: 0x67 expected

Search is O(image) per reference: a copy with at most ``k`` bad entries
leaves one of ``k + 1`` disjoint reference chunks intact (pigeonhole), so
``bytes.find`` on each chunk yields every candidate offset; numpy then
compares the whole window. Exact copies are clean and not reported.

Each finding carries the bad entry indices, whether the table is still a
permutation, and its differential uniformity (max DDT entry over nonzero
input differences) beside the reference's: a non-bijective S-box maps some
nonzero difference to zero, the property impossible differentials rely on.

AES T-tables (Te0-3/Td0-3 in either byte order, Te4/Td4) are matched per
32-bit word; their bijectivity and uniformity are those of the S-box the
table encodes (anchor column divided by its coefficient). OpenSSL's
aes-x86_64 tables in ``.text`` (doubled Te0/Td0 words, Te4/Td4 S-box
copies) are searched in executable sections.

Scans the target and the shared libraries it links (RUNPATH, then system dirs).
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from fuzzer_tool.core.crypto_consts import provider_images
from fuzzer_tool.core.elf import exec_section_spans, word_section_spans
from fuzzer_tool.core.skipjack import F_TABLE

log = logging.getLogger(__name__)

_AES_POLY = 0x11B  # x^8 + x^4 + x^3 + x + 1 (FIPS 197 §4.2)
_AES_AFFINE = 0x63  # FIPS 197 §5.1.1 affine constant
_AES_GENERATOR = 3
_BYTE_VALUES = 256
# PRESENT 4-bit S-box (Bogdanov et al., CHES 2007), one entry per byte.
_PRESENT = bytes.fromhex("0c05060b09000a0d030e0f0804070102")

# A near-copy may differ in at most size // 32 entries (8 of 256, 1 of 16):
# beyond that it is another table, not a corrupted one.
_MAX_BAD_DIVISOR = 32


class SboxFinding(NamedTuple):
    """One corrupted copy of a reference S-box."""

    image: str  # path of the target or linked library holding the table
    name: str
    offset: int  # file offset of the table's first entry
    entries: tuple[int, ...]  # indices that differ from the reference
    bijective: bool
    uniformity: int
    ref_uniformity: int


def _aes_sbox() -> bytes:
    """FIPS 197 S-box: GF(2^8) inverse, then the affine map.

    Example: entry 0x00 -> 0x63, entry 0x01 -> 0x7c.
    """
    # exp/log tables over generator 3.
    exp = [0] * _BYTE_VALUES
    log_ = [0] * _BYTE_VALUES
    value = 1
    for power in range(_BYTE_VALUES - 1):
        exp[power] = value
        log_[value] = power
        value ^= value << 1  # multiply by 3 = x + 1
        if value & 0x100:
            value ^= _AES_POLY

    out = bytearray(_BYTE_VALUES)
    for x in range(_BYTE_VALUES):
        inv = 0 if x == 0 else exp[(_BYTE_VALUES - 1 - log_[x]) % (_BYTE_VALUES - 1)]
        # b ^ rotl(b,1) ^ rotl(b,2) ^ rotl(b,3) ^ rotl(b,4) ^ 0x63
        rot = inv
        for shift in range(1, 5):
            rot ^= ((inv << shift) | (inv >> (8 - shift))) & 0xFF
        out[x] = rot ^ _AES_AFFINE
    return bytes(out)


def _inverse(table: bytes) -> bytes:
    out = bytearray(len(table))
    for index, value in enumerate(table):
        out[value] = index
    return bytes(out)


_AES = _aes_sbox()

#: Reference S-boxes, one byte per entry (sizes are powers of two).
REFERENCES: dict[str, bytes] = {
    "aes": _AES,
    "aes_inv": _inverse(_AES),
    "present": _PRESENT,
    "skipjack_f": bytes(F_TABLE),
}


def _uniformity(table: bytes) -> int:
    """Max DDT entry over nonzero input differences.

    Example: AES -> 4. Entries are bytes, so DDT rows are 256 wide whatever
    the table size; a corrupted 4-bit table may hold values above 15.
    """
    s = np.frombuffer(table, dtype=np.uint8).astype(np.intp)
    x = np.arange(s.size)
    dx = x[1:, None]
    out = s[x[None, :] ^ dx] ^ s[None, :]
    keys = (dx - 1) * _BYTE_VALUES + out
    return int(np.bincount(keys.ravel()).max(axis=0))


_REF_UNIFORMITY = {name: _uniformity(table) for name, table in REFERENCES.items()}


def _chunks(size: int, max_bad: int) -> list[tuple[int, int]]:
    """``max_bad + 1`` disjoint ``[start, end)`` slices covering the table."""
    count = max_bad + 1
    step = size // count
    bounds = [i * step for i in range(count)] + [size]
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def _candidates(image: bytes, span: tuple[int, int], ref: bytes, max_bad: int) -> set[int]:
    """Table start offsets inside *span* where some reference chunk matches exactly."""
    lo, hi = span
    size = len(ref)
    starts: set[int] = set()
    for c_lo, c_hi in _chunks(size, max_bad):
        needle = ref[c_lo:c_hi]
        pos = image.find(needle, lo, hi)
        while pos != -1:
            start = pos - c_lo
            if start >= lo and start + size <= hi:
                starts.add(start)
            pos = image.find(needle, pos + 1, hi)
    return starts


def _finding(
    image: str, name: str, ref: NDArray[np.uint8], window: bytes, start: int, max_bad: int
) -> SboxFinding | None:
    """A finding when *window* differs from *ref* in 1..max_bad entries, else None."""
    bad = np.flatnonzero(np.frombuffer(window, dtype=np.uint8) != ref)
    if bad.size == 0 or bad.size > max_bad:
        return None
    return SboxFinding(
        image=image,
        name=name,
        offset=start,
        entries=tuple(int(i) for i in bad),
        bijective=len(set(window)) == len(window),
        uniformity=_uniformity(window),
        ref_uniformity=_REF_UNIFORMITY[name],
    )


# ---- AES T-tables: 256 u32 words, each byte a GF(2^8) multiple of S[x] ----
#
#   Te_k word (MSB first) = coefs (2,1,1,3) rotated right k bytes, times S[x]
#   Td_k word             = coefs (e,9,d,b) rotated right k bytes, times S^-1[x]
#   Te4 / Td4             = (1,1,1,1): the S-box byte replicated
#
# Laid out little- or big-endian. Every layout holds one "anchor column" (every
# 4th byte) equal to S, S^-1 or 9*S^-1: search that column, then verify words.

_WORD = 4
_TE_COEFS = (2, 1, 1, 3)
_TD_COEFS = (0x0E, 0x09, 0x0D, 0x0B)
_REPLICATED = (1, 1, 1, 1)
_TD_ANCHOR = 0x09  # Td0-3 hold no coefficient 1; each holds 9 once


def _gmul(a: int, b: int) -> int:
    """GF(2^8) product modulo the AES polynomial. Example: _gmul(0x57, 0x13) == 0xFE."""
    out = 0
    while b:
        if b & 1:
            out ^= a
        a <<= 1
        if a & 0x100:
            a ^= _AES_POLY
        b >>= 1
    return out


def _gdiv_table(coef: int) -> bytes:
    """Byte map v -> v / coef: undoes a column's coefficient (bijection)."""
    out = bytearray(_BYTE_VALUES)
    for x in range(_BYTE_VALUES):
        out[_gmul(x, coef)] = x
    return bytes(out)


class _Wide(NamedTuple):
    """One T-table layout: memory bytes, the S-box it encodes, its anchor column."""

    table: bytes
    base: bytes
    coefs: tuple[int, ...]  # per byte position in memory
    anchor: int  # byte position of the anchor column


def _wide(base: bytes, coefs: tuple[int, ...]) -> _Wide:
    table = bytes(_gmul(s, c) for s in base for c in coefs)
    anchor = coefs.index(1) if 1 in coefs else coefs.index(_TD_ANCHOR)
    return _Wide(table, base, coefs, anchor)


def _wide_refs() -> dict[str, _Wide]:
    """Te0-3/Td0-3 in both byte orders, plus Te4/Td4. Example key: ``aes_te1_le``."""
    out = {}
    families = (("te", _AES, _TE_COEFS), ("td", _inverse(_AES), _TD_COEFS))
    for family, base, coefs in families:
        for k in range(_WORD):
            rot = coefs[-k:] + coefs[:-k] if k else coefs
            out[f"aes_{family}{k}_be"] = _wide(base, rot)
            out[f"aes_{family}{k}_le"] = _wide(base, rot[::-1])
        out[f"aes_{family}4"] = _wide(base, _REPLICATED)
    return out


_WIDE_REFS = _wide_refs()
_WIDE_MAX_BAD = _BYTE_VALUES // _MAX_BAD_DIVISOR


def _columns() -> dict[bytes, list[str]]:
    """Anchor column bytes -> layouts sharing it: one search serves several."""
    out: dict[bytes, list[str]] = {}
    for name, ref in _WIDE_REFS.items():
        out.setdefault(ref.table[ref.anchor :: _WORD], []).append(name)
    return out


_COLUMNS = _columns()


def _column_hits(image: bytes, span: tuple[int, int]) -> list[tuple[int, list[str]]]:
    """``(file offset of column entry 0, layouts)`` for every anchor-column hit.

    One strided copy per alignment, searched for every column (copies dominate).
    """
    lo, hi = span
    hits = []
    for phase in range(_WORD):
        strided = image[lo + phase : hi : _WORD]
        for column, names in _COLUMNS.items():
            for j in _candidates(strided, (0, len(strided)), column, _WIDE_MAX_BAD):
                hits.append((lo + phase + _WORD * j, names))
    return hits


def _wide_finding(path: str, name: str, ref: _Wide, image: bytes, start: int) -> SboxFinding | None:
    """A finding when the entries at *start* differ from layout *ref* in 1..8 places."""
    size, width = len(ref.table), len(ref.coefs)
    window = np.frombuffer(image, dtype=np.uint8, count=size, offset=start).reshape(-1, width)
    expect = np.frombuffer(ref.table, dtype=np.uint8).reshape(-1, width)
    bad = np.flatnonzero((window != expect).any(axis=1))
    if bad.size == 0 or bad.size > _WIDE_MAX_BAD:
        return None

    # The S-box this table encodes: anchor column divided by its coefficient.
    sbox = window[:, ref.anchor].tobytes().translate(_gdiv_table(ref.coefs[ref.anchor]))
    return SboxFinding(
        image=path,
        name=name,
        offset=start,
        entries=tuple(int(i) for i in bad),
        bijective=len(set(sbox)) == len(sbox),
        uniformity=_uniformity(sbox),
        ref_uniformity=_uniformity(ref.base),
    )


def _scan_wide(image: bytes, spans: list[tuple[int, int]], path: str) -> list[SboxFinding]:
    """Corrupted AES T-tables inside *spans*: anchor-column search, then word compare."""
    seen: set[tuple[int, str]] = set()
    findings = []
    for span in spans:
        for q, names in _column_hits(image, span):
            for name in names:
                start = q - _WIDE_REFS[name].anchor
                in_span = span[0] <= start and start + len(_WIDE_REFS[name].table) <= span[1]
                if not in_span or (start, name) in seen:
                    continue
                seen.add((start, name))
                hit = _wide_finding(path, name, _WIDE_REFS[name], image, start)
                if hit is not None:
                    findings.append(hit)
    return findings


# ---- OpenSSL aes-x86_64.pl tables, emitted into .text ----
#
#   Te0 / Td0: each word twice (``.long w,w``), bytes as the ``_be`` layout:
#     entry x = c6 63 63 a5 c6 63 63 a5 ...   (8 bytes, 256 entries)
#   Te4: four S-box copies; Td4: four S^-1 copies, each + 32 bytes of masks.
#
# Code sections are large, so only these layouts are searched there, by
# whole-table chunks (no strided copies).

_ASM_COPIES = 2
_CODE_BYTE_REFS = ("aes", "aes_inv")  # Te4 / Td4 copies


def _doubled(ref: _Wide) -> _Wide:
    """*ref* with every word stored twice."""
    width = len(ref.coefs)
    table = b"".join(
        ref.table[i : i + width] * _ASM_COPIES for i in range(0, len(ref.table), width)
    )
    return _Wide(table, ref.base, ref.coefs * _ASM_COPIES, ref.anchor)


_ASM_REFS = {
    "aes_te0_asm": _doubled(_WIDE_REFS["aes_te0_be"]),
    "aes_td0_asm": _doubled(_WIDE_REFS["aes_td0_be"]),
}


def _scan_asm(image: bytes, spans: list[tuple[int, int]], path: str) -> list[SboxFinding]:
    """Corrupted doubled T-tables in *spans*: code, or .rodata from OpenSSL 3.2 on."""
    findings = []
    for span in spans:
        for name, ref in _ASM_REFS.items():
            for start in _candidates(image, span, ref.table, _WIDE_MAX_BAD):
                hit = _wide_finding(path, name, ref, image, start)
                if hit is not None:
                    findings.append(hit)
    return findings


def _scan_code(image: bytes, spans: list[tuple[int, int]], path: str) -> list[SboxFinding]:
    """Corrupted OpenSSL asm tables (doubled T-tables, S-box copies) in code *spans*."""
    findings = _scan_asm(image, spans, path)
    for span in spans:
        for name in _CODE_BYTE_REFS:
            table = REFERENCES[name]
            max_bad = max(1, len(table) // _MAX_BAD_DIVISOR)
            ref_np = np.frombuffer(table, dtype=np.uint8)
            for start in _candidates(image, span, table, max_bad):
                hit = _finding(
                    path, name, ref_np, image[start : start + len(table)], start, max_bad
                )
                if hit is not None:
                    findings.append(hit)
    return findings


def scan_image(image: bytes, spans: list[tuple[int, int]], path: str = "") -> list[SboxFinding]:
    """Corrupted reference S-boxes and AES T-tables in *spans* of *image*, by offset."""
    findings = _scan_wide(image, spans, path)
    for name, ref in REFERENCES.items():
        max_bad = max(1, len(ref) // _MAX_BAD_DIVISOR)
        ref_np = np.frombuffer(ref, dtype=np.uint8)
        for span in spans:
            for start in _candidates(image, span, ref, max_bad):
                hit = _finding(path, name, ref_np, image[start : start + len(ref)], start, max_bad)
                if hit is not None:
                    findings.append(hit)
    return sorted(findings, key=lambda f: (f.offset, f.name))


def check_elf(elf: bytes, path: str = "") -> list[SboxFinding]:
    """``scan_image`` + doubled asm tables over data sections, asm tables in code; non-ELF -> []."""
    spans = word_section_spans(elf)
    findings = scan_image(elf, spans, path) + _scan_asm(elf, spans, path) if spans else []
    findings += _scan_code(elf, exec_section_spans(elf), path)
    return sorted(findings, key=lambda f: (f.offset, f.name))


def _images(target: str) -> list[tuple[str, bytes]]:
    """(path, bytes) of the target, then of each library it links.

    Libraries resolve as in ``crypto_consts.provider_images`` (RUNPATH,
    then system dirs). Unreadable target -> [].
    """
    try:
        with open(target, "rb") as f:
            elf = f.read()
    except OSError as exc:
        log.debug("sbox check: cannot read %s: %s", target, exc)
        return []
    return [(target, elf), *provider_images(target)]


def check_target(target: str) -> list[SboxFinding]:
    """``check_elf`` on the target, then on each library it links."""
    findings: list[SboxFinding] = []
    for path, image in _images(target):
        findings += check_elf(image, path)
    return findings


# Byte-wide references only: a 4-bit table (PRESENT) maps nibbles, not bytes.
_BYTE_REFS = {name: ref for name, ref in REFERENCES.items() if len(ref) == _BYTE_VALUES}


def _image_byte_tables(image: bytes, spans: list[tuple[int, int]]) -> list[tuple[str, bytes]]:
    """(label, table) for exact and near copies of a byte reference in *spans*.

    Label is the reference name for an exact copy, ``name@0xOFF`` for a
    corrupted one: the target looks up its own table, corruption included.
    """
    max_bad = _BYTE_VALUES // _MAX_BAD_DIVISOR
    out = []
    for name, ref in _BYTE_REFS.items():
        ref_np = np.frombuffer(ref, dtype=np.uint8)
        for span in spans:
            for start in sorted(_candidates(image, span, ref, max_bad)):
                window = image[start : start + _BYTE_VALUES]
                bad = int(np.count_nonzero(np.frombuffer(window, dtype=np.uint8) != ref_np))
                if bad > max_bad:
                    continue
                out.append((name if bad == 0 else f"{name}@{start:#x}", window))
    return out


def byte_tables(target: str) -> list[tuple[str, bytes]]:
    """Byte S-boxes the target or its libraries hold, one per distinct table.

    Data and executable sections (OpenSSL keeps Te4/Td4 in ``.text``).
    Example: a binary with the FIPS 197 table -> ``[("aes", AES)]``.
    """
    seen: dict[bytes, str] = {}
    for _path, image in _images(target):
        spans = word_section_spans(image) + exec_section_spans(image)
        for label, table in _image_byte_tables(image, spans):
            seen.setdefault(table, label)
    return [(label, table) for table, label in seen.items()]


def describe(finding: SboxFinding) -> str:
    """One startup line, e.g. ``aes in /t/main at file offset 0x2010: entries [0x10] ...``."""
    entries = ", ".join(f"{i:#04x}" for i in finding.entries)
    shape = "bijective" if finding.bijective else "non-bijective"
    return (
        f"{finding.name} in {finding.image} at file offset {finding.offset:#x}: "
        f"entries [{entries}] "
        f"differ, {shape}, DDT uniformity {finding.uniformity} "
        f"(reference {finding.ref_uniformity})"
    )
