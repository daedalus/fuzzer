"""Machines for tests/test_tla_int.py: tla.Kind.INT (bounded counters)."""

from fuzzer_tool.core import tla

_STATE = {"_d": tla.Kind.INT, "_locked": tla.Kind.BOOL}
_INV = {"LockedIffClosed": "self._locked == (self._d == 0)"}
_ASSUME = {"_d": 0, "_locked": True}
_UNKNOWN = 2  # module constant: an unmodeled value to the extractor


def _m(**kw):
    return tla.machine(state=_STATE, invariants=_INV, init=tla.Init.ASSUMED, assume=_ASSUME, **kw)


@_m()
class Balanced:
    """Nested open/close: the segment is locked exactly when no bracket is open."""

    @tla.entry(requires="self._d < 3")
    def open(self):
        self._d += 1
        self._locked = False

    @tla.entry(requires="self._d > 0")
    def close(self):
        self._d -= 1
        if self._d == 0:
            self._locked = True


@_m()
class UnguardedClose(Balanced):
    """close() with no open bracket: the C's unsigned counter wraps."""

    @tla.entry()
    def close(self):
        self._d -= 1
        if self._d == 0:
            self._locked = True


@_m()
class ForgetsUnlock(Balanced):
    """open() leaves the segment locked: the property no longer holds."""

    @tla.entry(requires="self._d < 3")
    def open(self):
        self._d += 1


@_m()
class Unbounded(Balanced):
    """open() with no cap: the counter outgrows IntMax within MaxCalls."""

    @tla.entry()
    def open(self):
        self._d += 1
        self._locked = False


@tla.machine(
    state={"_d": tla.Kind.INT},
    invariants={"NeverThree": "self._d != 3"},
    init=tla.Init.ASSUMED,
    assume={"_d": 0},
)
class Havoc:
    """Storing an unmodeled value into an INT field explores every value 0..IntMax."""

    @tla.entry()
    def poke(self):
        self._d = _UNKNOWN


@tla.machine(
    state={"_d": tla.Kind.INT, "_lock": tla.Kind.LOCK},
    init=tla.Init.ASSUMED,
    assume={"_d": 0},
)
class InThreadModel:
    @tla.entry()
    def go(self):
        with self._lock:
            self._d += 1
