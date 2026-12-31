"""Regression: a pickle memo index must not size an allocation.

Found by tools/fuzz.py (`state`). CPython grows its memo table to
``2 * index`` pointers, so ``LONG_BINPUT 1 << 27`` in a 9-byte state file
took 2 GiB. A real pickler numbers its memo from 0: an index never reaches
the opcode's own offset.
"""

from __future__ import annotations

import gzip
import io
import itertools
import pickle
import pickletools
import struct

import numpy as np
import pytest

from fuzzer_tool.adapters.edge_pickle import EdgePickleWriter, read_edges_pickle
from fuzzer_tool.core import cfg_cache, pickle_guard, state_store
from fuzzer_tool.core.state_store import StateStore, UnsafeStateError
from fuzzer_tool.services import minimize

# 64 MiB of memo table: visible if the guard is gone, harmless to the host.
HOSTILE = 1 << 22
LONG_BINPUT = b"\x80\x04}r" + struct.pack("<I", HOSTILE) + b"."
TEXT_PUT = b"}p%d\n." % HOSTILE
UNTERMINATED_PUT = b"}p%d" % HOSTILE
FRAMED = b"\x80\x04\x95" + struct.pack("<Q", 7) + LONG_BINPUT[2:]
AFTER_BLOB = (
    b"\x80\x04]B" + struct.pack("<I", 3) + b"r.." + b"r" + struct.pack("<I", HOSTILE) + b"."
)
HOSTILES = {
    "long_binput": LONG_BINPUT,
    "text_put": TEXT_PUT,
    "unterminated_put": UNTERMINATED_PUT,
    "framed": FRAMED,
    "after_blob": AFTER_BLOB,
}
# Payload bytes that spell a hostile LONG_BINPUT / PUT, but are data.
LOOKALIKE = b"r\xff\xff\xff\xffp99999999\n."


def _guard(raw: bytes) -> int | None:
    return pickle_guard.bad_memo_index(io.BytesIO(raw))


@pytest.mark.parametrize("name", sorted(HOSTILES))
def test_hostile_index_refused(name):
    with pytest.raises(UnsafeStateError, match="memo index"):
        state_store._safe_loads(HOSTILES[name])


def test_state_load_survives(tmp_path):
    (tmp_path / state_store.STATE_FILENAME).write_bytes(gzip.compress(LONG_BINPUT))

    assert StateStore(tmp_path).load() == {}


def test_other_loaders_refuse(tmp_path, monkeypatch):
    batch = tmp_path / "batch.pkl.gz"
    batch.write_bytes(gzip.compress(LONG_BINPUT))
    assert minimize._read_batch_state(batch) == {}

    export = tmp_path / "edges.pkl"
    export.write_bytes(LONG_BINPUT)
    with pytest.raises(UnsafeStateError):
        read_edges_pickle(export)
    with pytest.raises(UnsafeStateError):
        EdgePickleWriter(export).open()

    with pytest.raises(UnsafeStateError):
        cfg_cache._CfgUnpickler(io.BytesIO(LONG_BINPUT)).load()


@pytest.mark.parametrize("proto", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("window", [1, 7, 1 << 20])
def test_control_real_pickles_load(proto, window, monkeypatch):
    # window=1 cuts every opcode, argument and payload at every offset.
    monkeypatch.setattr(pickle_guard, "_WINDOW", window)
    obj = {
        "ids": {i: [i * 3, -i, i / 7, str(i)] for i in range(400)},  # > 256 memo entries
        "wide": [1 << 70, -(1 << 3000), True, None, (1, 2, 3, 4)],
        "data": [LOOKALIKE, LOOKALIKE * 40, LOOKALIKE.decode("latin-1"), b"", ""],
        "arr": np.arange(300, dtype=np.uint32).tolist(),
    }
    raw = pickle.dumps(obj, proto)

    assert _guard(raw) is None
    if proto >= 3:  # below 3, bytes reduce through _codecs, off the allowlist
        assert state_store._safe_loads(raw) == obj


def test_position_restored_and_batches_stay_separate():
    fh = io.BytesIO(pickle.dumps([1]) + pickle.dumps([2]) + LONG_BINPUT)

    assert state_store.safe_load(fh) == [1]
    assert state_store.safe_load(fh) == [2]
    with pytest.raises(UnsafeStateError):
        state_store.safe_load(fh)


def test_gzip_stream_supported():
    obj = {i: "x" * i for i in range(300)}

    assert (
        state_store.safe_load(gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(pickle.dumps(obj)))))
        == obj
    )


def _reference(raw: bytes) -> int | None:
    """The guard's contract, read off ``pickletools.genops``."""
    try:
        for op, arg, pos in pickletools.genops(raw):
            if op.name in ("PUT", "BINPUT", "LONG_BINPUT") and arg >= max(
                pos, pickle_guard.SAFE_INDEX
            ):
                return arg
    except ValueError:  # malformed from here on: the unpickler stops too
        return None
    return None


def test_adversarial_exhaustive_matches_genops():
    # Every sequence of up to 4 tokens: hostile puts, length lies, cut args.
    big = struct.pack("<I", HOSTILE)
    tokens = [
        b"}",
        b"r" + big,
        b"r\x01\x00\x00\x00",
        b"p%d\n" % HOSTILE,
        b"C\x05",
        b"X" + struct.pack("<I", 5),
        b"\x8e" + struct.pack("<Q", 1 << 63),
        b"c",
        b"\n",
        b".",
        b"\xff",
    ]
    for n in range(1, 5):
        for seq in itertools.product(tokens, repeat=n):
            raw = b"".join(seq)
            assert (_guard(raw) is None) == (_reference(raw) is None), raw


def test_adversarial_lying_lengths_terminate():
    for op, fmt in ((b"B", "<I"), (b"T", "<i"), (b"\x8b", "<i"), (b"\x8e", "<Q"), (b"\x96", "<Q")):
        for n in (-1, (1 << 31) - 1) if fmt == "<i" else (0, (1 << 32) - 1):
            assert _guard(b"\x80\x05" + op + struct.pack(fmt, n)) is None
