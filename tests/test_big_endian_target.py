"""Big-endian targets: ELF symbols and shared segments decode in guest order.

The segments are written here with ``struct`` the way a big-endian shim
stores them, so the oracle never goes through the reader under test. Every
case also runs little-endian as the control. The end-to-end cases need
clang, an s390x cross libc and qemu-user, and skip without them.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fuzzer_tool.adapters.cmp_shm import _LAYOUT, CMP_SHM_MAGIC, CmpCounterShm
from fuzzer_tool.adapters.cmplog_rec_shm import _HEADER, _REC, _SITE, REC_MAGIC, CmpRecordShm
from fuzzer_tool.adapters.forkserver import ForkserverRunner
from fuzzer_tool.adapters.sancov_tables import SANCOV_MAGIC, parse_sancov
from fuzzer_tool.adapters.shm import (
    SHM_DROP_OFFSET,
    SHM_METADATA_SIZE,
    SHM_TOUCHED_HEADER,
    SHM_TOUCHED_MAGIC,
    BlockBitmapShm,
    IjonMaxShm,
    ShmCoverage,
    ValueProfileShm,
)
from fuzzer_tool.core.cmplog import CmplogCollector
from fuzzer_tool.core.elf import (
    ByteOrder,
    byte_order,
    detect_shm_layout,
    is_elf_executable,
    parse_sancov_guard_count,
)
from fuzzer_tool.services.fuzzer import _big_endian_limits, _target_order

ORDERS = pytest.mark.parametrize("order", list(ByteOrder), ids=lambda o: o.name)
ENTRIES = 256
# slot -> (edge_id, hit count); ids whose byte-swapped form differs.
EDGES = {3: (0x5585, 1), 64: (0x01020304, 200), 255: (0xFF000001, 0xABCDEF)}

AFL_SHIM = Path(__file__).parent.parent / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"
SYSROOT = "/usr/s390x-linux-gnu"
QEMU = shutil.which("qemu-s390x-static") or shutil.which("qemu-s390x")
needs_s390x = pytest.mark.skipif(
    not (QEMU and shutil.which("clang") and os.path.isdir(SYSROOT)),
    reason="needs clang, an s390x cross libc and qemu-user",
)


@pytest.fixture
def cov(order):
    shm = ShmCoverage(ENTRIES, touched_bitmap=True, order=order)
    yield shm
    shm.cleanup()


def _poke(addr: int, fmt: str, *values) -> None:
    raw = struct.pack(fmt, *values)
    ctypes.memmove(addr, raw, len(raw))


def _shim_writes(shm: ShmCoverage, order: ByteOrder, gen: int, edges=EDGES) -> None:
    """What the guest shim leaves behind after one exec."""
    e = order.value
    table = shm._ptr + SHM_METADATA_SIZE
    words = [0] * (ENTRIES // 64)
    for slot, (eid, count) in edges.items():
        _poke(table + slot * 8, f"{e}II", eid, gen << 24 | count)
        words[slot >> 6] |= 1 << (slot & 63)

    _poke(shm._ptr, f"{e}I", 4096)
    _poke(shm._ptr + 8, f"{e}QQ", 0x1122334455667788, len(edges))
    _poke(shm._ptr + SHM_DROP_OFFSET, f"{e}Q", 7)
    _poke(shm._tail, f"{e}QQ", 500, 5)
    ctypes.memmove(shm._touched_ptr, SHM_TOUCHED_MAGIC, SHM_TOUCHED_HEADER)
    _poke(shm._touched_ptr + SHM_TOUCHED_HEADER, f"{e}{len(words)}Q", *words)


# -- Coverage segment ------------------------------------------------------


@ORDERS
@pytest.mark.parametrize("touched_scan", [False, True])
def test_coverage_decodes_in_guest_order(order, touched_scan):
    shm = ShmCoverage(ENTRIES, touched_bitmap=True, touched_scan=touched_scan, order=order)
    try:
        shm.reset_edge_map()
        _shim_writes(shm, order, gen=1)

        assert shm.get_edge_counts() == dict(EDGES.values())
        assert shm.read_metadata() == (4096, 0x1122334455667788, len(EDGES))
        assert shm.read_dropped_edges() == 7
        assert shm.read_distance_tail() == (500, 5)

        new, ids = shm.is_new_coverage_with_edges()
        assert new and ids == {eid for eid, _ in EDGES.values()}
        assert shm.get_max_counts() == dict(EDGES.values())
    finally:
        shm.cleanup()


@ORDERS
def test_generation_reaches_the_guest(cov, order):
    """The host's tag must be the value the guest loads, not its byte swap."""
    cov.reset_edge_map()
    raw = ctypes.string_at(cov._ptr + 4, 4)
    assert struct.unpack(f"{order.value}I", raw) == (1,)

    _shim_writes(cov, order, gen=1)
    cov.reset_edge_map()
    assert cov.get_edge_counts() == {}


@ORDERS
def test_slot_views(cov, order):
    cov.reset_edge_map()
    _shim_writes(cov, order, gen=1)

    slots, ids, counts = cov._scan_with_positions()
    assert slots.tolist() == list(EDGES)
    assert ids.tolist() == [eid for eid, _ in EDGES.values()]
    assert (counts & 0xFFFFFF).tolist() == [n for _, n in EDGES.values()]

    tagged, tags = cov.entry_tags()
    assert tagged.tolist() == ids.tolist() and set(tags.tolist()) == {1}

    words = cov.touched_snapshot()
    assert cov._touched_slots().tolist() == list(EDGES)
    assert words.dtype == np.uint64 and words.dtype.isnative
    assert cov.slot_edge_ids(words).tolist() == ids.tolist()


@ORDERS
def test_dense_touched_words(cov, order):
    """Past _LOWBIT_MAX_POP bits a word is unpacked whole: its bytes must be native."""
    full = {slot: (slot + 1, 1) for slot in range(64, 96)}
    cov.reset_edge_map()
    _shim_writes(cov, order, gen=1, edges=full)
    assert cov._touched_slots().tolist() == list(full)


@ORDERS
def test_arrays_leave_native(cov, order):
    """Swapped dtypes must not leak into the schedulers' numpy code."""
    cov.reset_edge_map()
    _shim_writes(cov, order, gen=1)
    for arr in (*cov._active_columns(), cov.edge_id_array(), *cov._scan_with_positions()):
        assert arr.dtype.isnative


@ORDERS
def test_record_edge_stores_guest_order(cov, order):
    cov.record_edge(0x01020304)
    slot = int(cov._scan_with_positions()[0][0])
    raw = ctypes.string_at(cov._ptr + SHM_METADATA_SIZE + slot * 8, 8)
    assert struct.unpack(f"{order.value}II", raw) == (0x01020304, 1)
    assert cov.read_edge_count() == 1


@ORDERS
def test_resize_keeps_order(cov, order):
    cov.reset_edge_map()
    _shim_writes(cov, order, gen=1)
    assert cov.resize(ENTRIES * 2)
    assert cov.read_generation() == 1 and cov.read_dropped_edges() == 7
    _poke(cov._ptr + SHM_METADATA_SIZE, f"{order.value}II", 0x5585, 1 << 24 | 9)
    assert cov.get_edge_counts() == {0x5585: 9}


def test_falsify_wrong_order_is_visible():
    """The oracle can fail: a little-endian reader misreads a guest table."""
    shm = ShmCoverage(ENTRIES, touched_bitmap=True)
    try:
        _shim_writes(shm, ByteOrder.BIG, gen=1)
        _poke(shm._ptr + 4, "<I", 1)
        assert shm.get_edge_counts() != dict(EDGES.values())
    finally:
        shm.cleanup()


# -- Other segments --------------------------------------------------------


@ORDERS
def test_switch_and_bitmap_segments(order):
    e = order.value
    vp, ijon, blocks = ValueProfileShm(order), IjonMaxShm(8, order), BlockBitmapShm(64, order)
    try:
        assert struct.unpack(f"{e}I", ctypes.string_at(vp._ptr, 4)) == (1,)
        vp.enable()
        assert struct.unpack(f"{e}I", ctypes.string_at(vp._ptr + 4, 4)) == (1,) and vp.is_on()

        assert struct.unpack(f"{e}I", ctypes.string_at(ijon._ptr, 4)) == (9,)
        _poke(ijon._ptr + 4, f"{e}I8Q", 1, *range(1, 9))
        out = np.zeros(8, dtype=np.uint64)
        assert ijon.dirty()
        ijon.read_into(out)
        assert out.tolist() == list(range(1, 9)) and not ijon.dirty()

        assert struct.unpack(f"{e}I", ctypes.string_at(blocks._ptr, 4)) == (12,)
        _poke(blocks._ptr + 4, f"{e}I", 40)
        assert blocks.total() == 40
    finally:
        for seg in (vp, ijon, blocks):
            seg.cleanup()


@ORDERS
def test_cmplog_records(order):
    e = order.value
    shm = CmpRecordShm(int_sites=4, int_hits=8, rec_slots=8, byte_slots=2, order=order)
    try:
        base = shm._hdr.ctypes.data
        raw = ctypes.string_at(base, 28)
        assert struct.unpack(f"{e}QIIIII", raw) == (0, 1, 4, 8, 2, 8)

        recs = base + _HEADER.itemsize + 4 * _SITE.itemsize
        byts = recs + 8 * _REC.itemsize
        _poke(base, f"{e}Q", REC_MAGIC)
        _poke(base + 28, f"{e}II", 1, 1)
        _poke(base + _HEADER.itemsize + 2 * _SITE.itemsize, f"{e}QIIB", 0x401000, 1, 1, 4)
        _poke(recs, f"{e}QQII", 0x41424344, 0x51525354, 2, 0)
        _poke(byts, "4s60x4s60x", b"abcd", b"abce")
        _poke(byts + 128, f"{e}IiB", 4, -1, 4)

        assert shm.attached
        assert shm.drain() == [
            (b"DCBA", b"TSRQ", 4, -1, 0x401000),
            (b"abcd", b"abce", 4, -1, None),
        ]
        assert struct.unpack(f"{e}I", ctypes.string_at(base + 8, 4)) == (2,)
    finally:
        shm.close()


@ORDERS
def test_cmplog_counters(order):
    e = order.value
    shm = CmpCounterShm(order)
    try:
        base = shm.header.ctypes.data
        _poke(base, f"{e}QQ", CMP_SHM_MAGIC, 3)
        _poke(base + _LAYOUT.fields["fired"][1] + 8, f"{e}Q", 5)
        _poke(base + _LAYOUT.fields["hit"][1] + 8, f"{e}Q", 2)
        _poke(base + _LAYOUT.fields["sites"][1] + 32, f"{e}QQQI", 0x401000, 9, 4, 1)

        assert shm.attached and shm.take_dropped() == 3
        assert [(f, h) for _, f, h in shm.drain_counts()] == [(5, 2)]
        slots, fired, hit = shm.drain_sites()
        assert (slots.tolist(), fired.tolist(), hit.tolist()) == ([1], [9], [4])
        assert shm.site_key(1)[1] == 0x401000
        assert shm.drain_counts() == []
    finally:
        shm.close()


@ORDERS
def test_sancov_dump(order):
    e = order.value
    head = struct.pack(f"{e}IIIIQQ", SANCOV_MAGIC, 1, 5, 0, 0x1000, 4)
    buf = head + struct.pack(f"{e}4Q", 0x1010, 1, 0x1020, 0)
    (rec,) = parse_sancov(buf + buf[:20])  # torn second record
    assert rec.pcs_vaddrs().tolist() == [0x10, 0x20]
    assert rec.entry_indices().tolist() == [5]


# -- ELF -------------------------------------------------------------------


def _elf(order: ByteOrder, symbols: dict[str, int], data: int | None = None) -> bytes:
    """Minimal ELF64 executable: header, .symtab, .strtab, .shstrtab."""
    e = order.value
    strtab, syms = b"\0", bytes(24)
    for name, value in symbols.items():
        syms += struct.pack(f"{e}IBBHQQ", len(strtab), 0x11, 0, 1, value, 4)
        strtab += name.encode() + b"\0"
    shstr = b"\0.symtab\0.strtab\0.shstrtab\0"

    at = 64
    heads = [bytes(64)]
    for name, kind, link, body, entsize in (
        (1, 2, 2, syms, 24),
        (9, 3, 0, strtab, 0),
        (17, 3, 0, shstr, 0),
    ):
        heads.append(
            struct.pack(f"{e}IIQQQQIIQQ", name, kind, 0, 0, at, len(body), link, 0, 1, entsize)
        )
        at += len(body)

    ei_data = data if data is not None else (1 if order is ByteOrder.LITTLE else 2)
    ident = b"\x7fELF" + bytes((2, ei_data, 1)) + bytes(9)
    hdr = struct.pack(f"{e}HHIQQQIHHHHHH", 2, 22, 1, 0, 0, at, 0, 64, 56, 0, 64, 4, 3)
    return ident + hdr + syms + strtab + shstr + b"".join(heads)


SYMBOLS = {
    "__afl_shm_layout_3": 0x1000,
    "__start___sancov_guards": 0x2000,
    "__stop___sancov_guards": 0x2028,
}


@ORDERS
def test_elf_symbols(tmp_path, order):
    exe = tmp_path / "t"
    exe.write_bytes(_elf(order, SYMBOLS))
    assert byte_order(str(exe)) is order
    assert detect_shm_layout(str(exe)) == 3
    assert parse_sancov_guard_count(str(exe)) == 10
    assert is_elf_executable(str(exe))


@pytest.mark.parametrize("body", [b"", b"\x7fELF", b"#!/bin/sh\n", b"\x7fELF\x02\x00", None])
def test_adversarial_byte_order(tmp_path, body):
    """No readable EI_DATA: the default order, never a raise."""
    path = tmp_path / "t"
    if body is not None:
        path.write_bytes(body)
    assert byte_order(str(path)) is ByteOrder.LITTLE


@pytest.mark.parametrize("wrote", list(ByteOrder), ids=lambda o: o.name)
def test_adversarial_lying_ei_data(tmp_path, wrote):
    """EI_DATA contradicts every other field: nothing found, never a raise."""
    path = tmp_path / "t"
    path.write_bytes(_elf(wrote, SYMBOLS, data=2 if wrote is ByteOrder.LITTLE else 1))
    assert detect_shm_layout(str(path)) != 3
    assert parse_sancov_guard_count(str(path)) is None


def test_adversarial_truncated_big_endian(tmp_path):
    whole = _elf(ByteOrder.BIG, SYMBOLS)
    path = tmp_path / "t"
    for cut in range(0, len(whole), 7):
        path.write_bytes(whole[:cut])
        assert parse_sancov_guard_count(str(path)) is None


# -- Fuzzer wiring ---------------------------------------------------------


def test_regression_big_endian_forkserver_status(tmp_path):
    """The loader reads wait status in host order: SIGSEGV would decode as exit 0."""
    assert os.WIFEXITED(int.from_bytes((11).to_bytes(4, "big"), "little"))

    exe = tmp_path / "t"
    exe.write_bytes(_elf(ByteOrder.BIG, SYMBOLS))
    runner = ForkserverRunner(str(exe))
    try:
        assert runner.start() is False
    finally:
        runner.stop()


def test_target_order(tmp_path):
    paths = []
    for order in ByteOrder:
        exe = tmp_path / order.name
        exe.write_bytes(_elf(order, SYMBOLS))
        paths.append(str(exe))
        assert _target_order([str(exe)] * 2) is order
    with pytest.raises(RuntimeError, match="mix"):
        _target_order(paths)


def test_big_endian_limits(tmp_path):
    exe, lib = tmp_path / "t", tmp_path / "t.so"
    body = bytearray(_elf(ByteOrder.BIG, SYMBOLS))
    exe.write_bytes(body)
    body[16:18] = (3).to_bytes(2, "big")  # ET_DYN without PT_INTERP: a library
    lib.write_bytes(body)

    assert _big_endian_limits(str(exe), c11=True, persistent=True, ltl=None) == (False, False)
    with pytest.raises(RuntimeError, match="library"):
        _big_endian_limits(str(lib), c11=False, persistent=False, ltl=None)
    with pytest.raises(RuntimeError, match="--ltl"):
        _big_endian_limits(str(exe), c11=False, persistent=False, ltl=object())


# -- End to end under qemu-user --------------------------------------------

_SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    unsigned char b[64] = {0};
    FILE *f = argc > 1 ? fopen(argv[1], "rb") : stdin;
    size_t n = f ? fread(b, 1, sizeof b, f) : 0;
    uint32_t x;
    memcpy(&x, b, 4);
    if (n >= 4 && x == 0x41424344) puts("deep");
    if (b[0] == 'Z') puts("z");
    return 0;
}
"""


@pytest.fixture(scope="module")
def guest(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("s390x")
    src, obj, exe = tmp / "t.c", tmp / "t.o", tmp / "t"
    src.write_text(_SRC)
    cc = ["clang", "--target=s390x-linux-gnu", "-O1"]
    cov = "-fsanitize-coverage=trace-pc-guard,trace-cmp"
    for cmd in (
        [*cc, cov, "-D__AFL_CMPLOG=1", "-include", str(AFL_SHIM), "-c", str(src), "-o", str(obj)],
        # Linked apart: with the coverage flag clang wants compiler-rt for s390x.
        [*cc, str(obj), "-o", str(exe), "-rdynamic", "-ldl", "-lpthread", "-lrt", "-lm"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-500:]
    return str(exe)


def _run_guest(exe: str, data: bytes, env: dict[str, str]) -> bytes:
    cmd = [QEMU, "-L", SYSROOT, exe]
    proc = subprocess.run(cmd, input=data, env={**os.environ, **env}, capture_output=True)
    assert proc.returncode == 0, proc.stderr[-500:]
    return proc.stdout


@needs_s390x
def test_guest_coverage(guest):
    assert byte_order(guest) is ByteOrder.BIG
    assert detect_shm_layout(guest) == 3
    guards = parse_sancov_guard_count(guest)
    assert guards and guards > 0

    shm = ShmCoverage(8192, touched_bitmap=True, order=ByteOrder.BIG)
    env = {"__AFL_SHM_ID": shm.env_id, "AFL_MAP_SIZE": "8192"}

    def edges(data: bytes) -> dict[int, int]:
        shm.reset_edge_map()
        _run_guest(guest, data, env)
        return shm.get_edge_counts()

    try:
        base = edges(b"AAAA")
        assert base and all(n > 0 for n in base.values())
        assert edges(b"AAAA") == base  # control: same input, same edges
        assert edges(b"ABCD").keys() - base.keys()
        assert shm.touched_supported
        assert shm.displacement_histogram()[0][-1] == 0  # every id near its home slot
    finally:
        shm.cleanup()


@needs_s390x
def test_guest_cmplog_records(guest):
    shm = CmpRecordShm(order=ByteOrder.BIG)
    try:
        _run_guest(guest, b"AAAA", {"_CMPLOG_RECORDS_SHM": shm.env_id})
        assert shm.attached
        operands = {frozenset((a, b)) for a, b, *_ in shm.drain()}
        assert frozenset((b"AAAA", b"DCBA")) in operands
    finally:
        shm.close()


# -- Cmplog tokens ---------------------------------------------------------


@ORDERS
def test_regression_big_endian_cmplog_tokens(order):
    """Integer operands become dictionary bytes as the guest's memory holds them.

    The shim logs integers by value, so ``x == 0xCAFE1234`` read from input
    needs ``ca fe 12 34`` in a big-endian guest. Libc operands are memory bytes.
    """
    col = CmplogCollector(order=order)
    lines = ["CMP 3412feca 41414141 1 4 0x401000", "CMP 6d616763 41414242 1 4"]
    tokens = col._parse_lines(lines)

    magic = 0xCAFE1234.to_bytes(4, "little" if order is ByteOrder.LITTLE else "big")
    assert magic in tokens and magic[::-1] not in tokens
    assert b"magc" in tokens and b"cgam" not in tokens
    assert (b"\x34\x12\xfe\xca", b"AAAA") in col.pairs  # encoders try both orders


def test_adversarial_guest_tokens_overlap():
    """One value is both an integer and a libc operand: each keeps its own form."""
    col = CmplogCollector(order=ByteOrder.BIG)
    tokens = col._parse_lines(["CMP 6162 6364 -1 2 0x401000", "CMP 6162 6566 -1 2"])
    assert set(tokens) == {b"ba", b"dc", b"ab", b"ef"}


@ORDERS
def test_regression_big_endian_redqueen_pairs(order):
    """The scan looks for literal bytes, so it gets the operands as the input holds them."""
    col = CmplogCollector(order=order)
    col._parse_lines(["CMP 3412feca 64636261 1 4 0x401000", "CMP 6d616763 61626364 1 4"])
    pair = (0xCAFE1234, 0x61626364)
    name = "little" if order is ByteOrder.LITTLE else "big"
    libc = (b"magc", b"abcd")
    assert col.pending_new_pairs() == [tuple(v.to_bytes(4, name) for v in pair), libc]
    assert col.pairs == [(b"\x34\x12\xfe\xca", b"dcba"), libc]  # the pool stays by value

    # A gain reported in guest order credits the pooled pair.
    col.mark_coverage_gain(pairs=col.pending_new_pairs())
    assert set(col._pair_value) <= set(col.pairs) and len(col._pair_value) == 2
    col.consume_new_pairs(1)
    assert col.pending_new_pairs() == [libc]
