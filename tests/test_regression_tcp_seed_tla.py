"""TLA+ model of TcpSeedInbox, run from the real code on scheduled threads.

Controls: a reader that never frees its slot, a capacity check removed, a
close() that skips its readers and the pre-fix reader start must each fail
their invariant (non-vacuity).
"""

import contextlib
import socket
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_tcp_seed  # noqa: E402

from fuzzer_tool.adapters import tcp_seed  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

# Cheap scenarios for TLC runs under the per-test timeout; "race" runs in Python.
_FAST = ("cap", "stall", "faults", "junk", "ctor")


def _violations(tmp: Path, names: tuple[str, ...] = _FAST) -> set[str]:
    model = tla_extract.Model(*tla_tcp_seed.emit(*tla_tcp_seed.explore(names)))
    res = tla_extract.check(model, tmp, _JAR, tla_extract.Bounds())
    assert res.completed, res.violations
    return set(res.violations)


def _failed(names: tuple[str, ...]) -> set[str]:
    seen, _, _ = tla_tcp_seed.explore(names)
    return {n for n, _ in tla_tcp_seed.check(seen)}


def test_regression_tcp_seed_ctor_frees_port(monkeypatch):
    """An acceptor that could not start left the listening socket bound."""
    made: list[socket.socket] = []
    real_server = socket.create_server

    def server(*a, **kw):
        made.append(real_server(*a, **kw))
        return made[-1]

    class NoThread(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(tcp_seed.socket, "create_server", server)
    monkeypatch.setattr(tcp_seed.threading, "Thread", NoThread)
    try:
        with pytest.raises(RuntimeError):
            tcp_seed.TcpSeedInbox(0)

        assert made[0].fileno() == -1
    finally:
        for s in made:
            s.close()


def test_regression_tcp_seed_tla_ctor():
    assert _failed(("ctor",)) == set()


@pytest.mark.slow  # ~10 s: two readers multiply the interleavings
def test_race_clean():
    """Two readers racing for one queue slot, close() mid-flight."""
    assert _failed(("race",)) == set()


@needs_tlc
def test_invariants_hold(tmp_path):
    assert _violations(tmp_path) == set()


def _leaky_serve(self, conn, addr):
    """``_serve`` that forgets its slot."""
    try:
        data = self._read(conn)
        if not self._stop.is_set():
            self._enqueue(data, tcp_seed._peer(addr))
    finally:
        conn.close()
        with self._lock:
            self._conns.pop(tcp_seed.threading.current_thread(), None)


def _unbounded_enqueue(self, data, peer):
    """``_enqueue`` with no capacity check."""
    if not data:
        return
    with self._lock:
        self._queue.append(tcp_seed.TcpSeed(data, "x"))
        self._received += 1


def _close_no_readers(self):
    """``close`` that neither ends nor joins its readers."""
    if self._stop.is_set():
        return
    self._stop.set()
    self._thread.join()
    self._sock.close()


def _old_spawn(self, conn, addr):
    """Pre-fix ``_spawn``: a reader that fails to start kills the acceptor."""
    reader = tcp_seed.threading.Thread(
        target=self._serve, args=(conn, addr), name="tcp-seed-conn", daemon=True
    )
    with self._lock:
        self._conns[reader] = conn
    reader.start()


def _old_init(self, *a, **kw):
    """Pre-fix ctor: the port stays bound when the acceptor cannot start."""
    try:
        _REAL_INIT(self, *a, **kw)
    except RuntimeError:
        tla_tcp_seed._S.listener.closed = False
        raise


_REAL_INIT = tcp_seed.TcpSeedInbox.__init__


@needs_tlc
@pytest.mark.parametrize(
    ("attr", "fn", "names", "inv"),
    [
        ("_serve", _leaky_serve, ("cap",), "ClosedClean"),
        ("_enqueue", _unbounded_enqueue, ("cap",), "QueueBounded"),
        ("close", _close_no_readers, ("stall",), "ClosedClean"),
        ("_spawn", _old_spawn, ("faults",), "NoUncaught"),
        ("__init__", _old_init, ("ctor",), "NoListenerLeak"),
    ],
)
def test_broken_inbox_fails(tmp_path, monkeypatch, attr, fn, names, inv):
    monkeypatch.setattr(tcp_seed.TcpSeedInbox, attr, fn)

    assert inv in _violations(tmp_path, names)


def test_mutated_invariant_fails(monkeypatch):
    """Falsification: an invariant that cannot hold is reported, not passed."""
    inv = dict(tla_tcp_seed._INV)
    doc, expr, _ = inv["QueueBounded"]
    inv["QueueBounded"] = (doc, expr, lambda s: s["qlen"] == 0)
    monkeypatch.setattr(tla_tcp_seed, "_INV", inv)

    assert "QueueBounded" in _failed(("cap",))


def test_identity_copies_stay_clean(monkeypatch):
    """Control (Rule 46): the test's copy of close, unbroken, is clean too."""

    def close(self):
        _close_no_readers(self)
        with self._lock:
            active = dict(self._conns)
        for conn in active.values():
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
        for reader in active:
            reader.join()

    monkeypatch.setattr(tcp_seed.TcpSeedInbox, "close", close)

    assert _failed(("stall", "cap")) == set()


def test_every_path_reached():
    """Adversarial: drops, the slot cap, stalls ended both ways and every fault occur."""
    seen, edges, inits = tla_tcp_seed.explore(_FAST)
    states = list(seen.values())

    assert len(inits) == len(_FAST)
    assert any(s["dropped"] for s in states)
    assert any(s["popped"] for s in states)
    assert any(s["held"] == 1 and s["pc"][1] == "sem" for s in states if s["scen"] == "cap")
    assert any(s["pc"][0] == "shutdown" for s in states if s["scen"] == "stall")
    assert any(s["accepted"] == 2 and s["received"] for s in states if s["scen"] == "faults")
    assert all(all(p in ("done", "none") for p in s["pc"]) for k, s in seen.items() if not edges[k])


def test_explorer_restores_module():
    """Hygiene: exploration leaves tcp_seed's globals as it found them."""
    names = ("threading", "socket", "time", "collections", "sys")
    before = [getattr(tcp_seed, n) for n in names]
    quiet = tcp_seed.log.disabled

    tla_tcp_seed.explore(("cap",))

    assert [getattr(tcp_seed, n) for n in names] == before
    assert tcp_seed.log.disabled == quiet
