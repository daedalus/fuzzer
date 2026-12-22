"""Native CFG kernel (fs_cfg) against the Python decoder it replaces.

A cold 120 MB ASAN FFmpeg spent 130 s of startup in the Python decode.
"""

import numpy as np
import pytest

from fuzzer_tool.adapters import native_scan
from fuzzer_tool.core import icfg as icfg_mod
from fuzzer_tool.core.analyzers import analyzer_distance as distance_mod
from fuzzer_tool.core.analyzers.analyzer_distance import TargetDistance
from fuzzer_tool.core.cfg import _MAX_INSNS_PER_FUNC, build_function_cfg
from fuzzer_tool.core.icfg import build_interprocedural_cfg, probe_key_node_table
from fuzzer_tool.core.rand_pool import RandPool
from tests.test_icfg import tp_target  # noqa: F401  (fixture)

BASE = 0x401000
SEED = 7

# One code string per decoder rule, truncated forms included.
FORMS = [
    b"",
    b"\x90",
    b"\xc3",
    b"\xc2\x08\x00\x90\xc3",  # ret imm16
    b"\xca\x08",  # ret imm16, cut
    b"\xe2\xfe\xc3",  # loop to self
    b"\xe0",  # loop, cut
    b"\x66\xc2\x08\x00",  # prefixed: no fixup
    b"\xeb\x00\xc3",
    b"\xeb",  # rel8, cut
    b"\xe9\x01\x00\x00\x00\x90\xc3",
    b"\xe9\x01\x00",  # rel32, cut
    b"\x74\x01\x90\xc3",
    b"\x74\x01\xb8\x01\x00\x00\x00\xc3",  # target inside an instruction
    b"\x0f\x84\x00\x00\x00\x00\xc3",
    b"\x0f",
    b"\x0f\x1f\x44\x00\x00\xc3",
    b"\xe8\x00\x00\x00\x00\xc3",
    b"\xe8\xfb\xff\xff\xff\xc3",  # calls itself
    b"\xe8\x00\x00\x00\x80\xc3",  # negative target
    b"\xff\xd0\xc3",
    b"\xff\xe0",
    b"\xff\x24\xc5\x00\x00\x00\x00",  # jmp table
    b"\xff",
    b"\x48\xb8" + bytes(8) + b"\xc3",
    b"\x48\xb8\x01\x02",
    b"\xf6\xc0",  # test imm8, cut: length runs one past the end
    b"\xf7\x04\x24\x01\x00\x00\x00\xc3",
    b"\xf3\x66\x48",  # prefixes only
    b"\xcd\x80\xc3",
    b"\xcd",
]


def _random_codes() -> list[bytes]:
    pool = RandPool(seed=SEED)
    # Dense in control flow: uniform bytes rarely branch inside the function.
    hot = bytes(
        [0xE8, 0xE9, 0xEB, 0x74, 0x0F, 0x84, 0xC3, 0xC2, 0xE2, 0xFF, 0x48, 0x66, 0xF6, 0x00]
    )
    uniform = [pool.randbytes(n) for n in range(1, 400)]
    dense = [bytes(hot[b % len(hot)] for b in pool.randbytes(n)) for n in range(1, 400)]
    return uniform + dense


def _python(codes: list[bytes], base: int = BASE):
    """(blocks, edges, calls) per function from the Python decoder."""
    out = []
    va = base
    for code in codes:
        calls = []
        cfg = build_function_cfg("f", code, va, lambda t, c=calls: c.append(t))
        blocks = [(b.start, b.end) for b in cfg.blocks.values()]
        edges = [(b.start, s) for b in cfg.blocks.values() for s in b.successors]
        out.append((blocks, edges, calls))
        va += len(code)
    return out


def _native(codes: list[bytes], cap: int | None = None, base: int = BASE):
    """The same tuples from the kernel, functions laid out back to back."""
    sizes = np.array([len(c) for c in codes], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    kw = {} if cap is None else {"cap": cap}
    flat = native_scan.decode_cfgs(
        b"".join(codes), offs, sizes, offs + base, _MAX_INSNS_PER_FUNC, **kw
    )
    out = []
    ends = offs + base + sizes
    first = np.concatenate([[0], np.cumsum(flat.n_blocks)])
    for i, start in enumerate((offs + base).tolist()):
        lo, hi = first[i], first[i + 1]
        blocks = list(zip(flat.starts[lo:hi].tolist(), flat.ends[lo:hi].tolist(), strict=True))
        e = (flat.edge_u >= start) & (flat.edge_u < ends[i])
        c = (flat.call_u >= start) & (flat.call_u < ends[i])
        edges = list(zip(flat.edge_u[e].tolist(), flat.edge_v[e].tolist(), strict=True))
        out.append((blocks, edges, [t for t in flat.call_to[c].tolist() if t >= 0]))
    return out


@pytest.fixture(autouse=True)
def _needs_kernel():
    if native_scan.load() is None:
        pytest.skip("no C compiler")


@pytest.mark.parametrize("i", range(len(FORMS)))
def test_each_form_matches_python(i):
    assert _native([FORMS[i]]) == _python([FORMS[i]])


def test_random_code_matches_python():
    codes = _random_codes()
    want = _python(codes)
    assert _python(codes) == want  # control (Hard Rule 46)
    assert sum(len(e) for _, e, _ in want) > len(codes)
    assert _native(codes) == want


def test_low_addresses_drop_negative_targets():
    """Adversarial: a target below 0 is no target, as in the Python decoder."""
    codes = _random_codes()
    assert _native(codes, base=0) == _python(codes, base=0)


def test_small_buffers_resume():
    """Adversarial: output split over many calls is the same output."""
    codes = _random_codes()
    assert _native(codes, cap=max(map(len, codes))) == _python(codes)


def test_out_of_file_function_is_refused():
    """Adversarial: attacker-controlled symbol sizes never read past the image."""
    one = np.array([4], dtype=np.int64)
    with pytest.raises(ValueError):
        native_scan.decode_cfgs(b"\x90" * 4, np.array([1], dtype=np.int64), one, one, 10)


def _icfg(path):
    td = TargetDistance(path, targets=["target_fn"])
    assert td.load()
    g = build_interprocedural_cfg(td)
    return g, probe_key_node_table(td, g)


def test_regression_icfg_skips_python_decode(tp_target, monkeypatch):  # noqa: F811
    td = TargetDistance(tp_target)
    assert td.load()

    def refuse(*a, **k):
        raise AssertionError("ICFG used the Python decoder")

    monkeypatch.setattr(distance_mod, "build_function_cfg", refuse)
    monkeypatch.setattr(TargetDistance, "_decode_cfgs", refuse)
    assert build_interprocedural_cfg(td).n_nodes > 0


def test_icfg_same_graph_without_kernel(tp_target, monkeypatch):  # noqa: F811
    """Falsification: nodes, owners, edges and probe keys match the fallback."""
    fast, fast_keys = _icfg(tp_target)
    monkeypatch.setattr(icfg_mod, "decode_cfgs", lambda *a, **k: None)
    slow, slow_keys = _icfg(tp_target)

    assert fast.node_addrs == slow.node_addrs
    assert fast.node_funcs == slow.node_funcs
    assert np.array_equal(fast.src, slow.src)
    assert np.array_equal(fast.dst, slow.dst)
    assert np.array_equal(fast.is_call, slow.is_call)
    assert fast_keys == slow_keys
    assert fast_keys
