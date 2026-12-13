"""--max-rss-mb: keep the fuzzer process under a hard RSS cap.

The guard escalates cheap relief (gc + malloc_trim), costly relief (corpus
prune), then a clean stop that persists state, instead of an OOM kill.
"""

import pytest

from fuzzer_tool.core.rss_guard import COSTLY_COOLDOWN_CHECKS, RssAction, RssGuard
from fuzzer_tool.services.fuzzer import Fuzzer

_MIB = 1 << 20
_LIMIT_MB = 100
_SOFT = int(_LIMIT_MB * _MIB * 0.85)
_HARD = _LIMIT_MB * _MIB


class _Probe:
    """RSS reader whose value relief actions can lower."""

    def __init__(self, rss: int, cheap_to: int | None = None, costly_to: int | None = None):
        self.rss = rss
        self.cheap_to = cheap_to
        self.costly_to = costly_to
        self.cheap_calls = 0
        self.costly_calls = 0

    def read(self) -> int:
        return self.rss

    def cheap(self) -> None:
        self.cheap_calls += 1
        if self.cheap_to is not None:
            self.rss = self.cheap_to

    def costly(self) -> None:
        self.costly_calls += 1
        if self.costly_to is not None:
            self.rss = self.costly_to

    def step(self, guard: RssGuard) -> RssAction:
        return guard.step(self.read, self.cheap, self.costly)


def test_below_soft_does_nothing() -> None:
    p = _Probe(_SOFT - 1)

    assert p.step(RssGuard(_LIMIT_MB)) is RssAction.OK
    assert (p.cheap_calls, p.costly_calls) == (0, 0)


def test_cheap_relief_is_enough() -> None:
    p = _Probe(_SOFT + _MIB, cheap_to=_SOFT - _MIB)

    assert p.step(RssGuard(_LIMIT_MB)) is RssAction.RELIEVE
    assert (p.cheap_calls, p.costly_calls) == (1, 0)


def test_costly_relief_runs_when_cheap_fails() -> None:
    p = _Probe(_HARD - _MIB, costly_to=_SOFT - _MIB)

    assert p.step(RssGuard(_LIMIT_MB)) is RssAction.RELIEVE
    assert (p.cheap_calls, p.costly_calls) == (1, 1)


def test_stop_when_still_over_cap_after_relief() -> None:
    p = _Probe(_HARD + _MIB)

    assert p.step(RssGuard(_LIMIT_MB)) is RssAction.STOP
    assert (p.cheap_calls, p.costly_calls) == (1, 1)


# ── Falsification: STOP only at or past the cap ───────────────────────


def test_soft_zone_never_stops() -> None:
    # Relief does nothing and RSS sits just under the cap: not a stop.
    p = _Probe(_HARD - 1)

    assert p.step(RssGuard(_LIMIT_MB)) is RssAction.RELIEVE


def test_relief_that_gets_under_cap_prevents_stop() -> None:
    p = _Probe(_HARD + _MIB, costly_to=_HARD - _MIB)

    assert p.step(RssGuard(_LIMIT_MB)) is RssAction.RELIEVE


# ── Adversarial ───────────────────────────────────────────────────────


def test_exactly_at_cap_stops() -> None:
    assert _Probe(_HARD).step(RssGuard(_LIMIT_MB)) is RssAction.STOP


def test_costly_relief_is_rate_limited() -> None:
    # Stuck in the soft zone: a prune per check would thrash the corpus.
    guard = RssGuard(_LIMIT_MB)
    p = _Probe(_SOFT + _MIB)

    for _ in range(COSTLY_COOLDOWN_CHECKS):
        assert p.step(guard) is RssAction.RELIEVE

    assert p.costly_calls == 1
    assert p.cheap_calls == COSTLY_COOLDOWN_CHECKS


def test_costly_relief_runs_again_after_cooldown() -> None:
    guard = RssGuard(_LIMIT_MB)
    p = _Probe(_SOFT + _MIB)

    for _ in range(COSTLY_COOLDOWN_CHECKS + 1):
        p.step(guard)

    assert p.costly_calls == 2


def test_cooldown_does_not_block_the_stop() -> None:
    # Over the cap inside the cooldown window: still a stop, not a free pass.
    guard = RssGuard(_LIMIT_MB)
    _Probe(_SOFT + _MIB).step(guard)  # arms the cooldown

    assert _Probe(_HARD + _MIB).step(guard) is RssAction.STOP


@pytest.mark.parametrize("mb", [0, -1])
def test_nonpositive_limit_rejected(mb: int) -> None:
    with pytest.raises(ValueError):
        RssGuard(mb)


# ── Fuzzer wiring ─────────────────────────────────────────────────────


def _bare_fuzzer(limit_mb: int) -> Fuzzer:
    f = Fuzzer.__new__(Fuzzer)
    f._rss_guard = RssGuard(limit_mb) if limit_mb else None
    f._rss_stop = False
    f._rss_prunes = 0
    f._auto_minimize_corpus = lambda: setattr(f, "_rss_prunes", f._rss_prunes + 1)
    return f


def test_fuzzer_stops_when_over_cap(monkeypatch) -> None:
    monkeypatch.setattr("fuzzer_tool.services.fuzzer.libc_mem.current_rss", lambda: _HARD + _MIB)
    monkeypatch.setattr("fuzzer_tool.services.fuzzer.libc_mem.trim_heap", lambda: 0)
    f = _bare_fuzzer(_LIMIT_MB)

    f._rss_check()

    assert f._rss_stop
    assert f._rss_prunes == 1


def test_fuzzer_keeps_running_under_cap(monkeypatch) -> None:
    monkeypatch.setattr("fuzzer_tool.services.fuzzer.libc_mem.current_rss", lambda: _SOFT - 1)
    f = _bare_fuzzer(_LIMIT_MB)

    f._rss_check()

    assert not f._rss_stop
    assert f._rss_prunes == 0


def test_fuzzer_off_by_default(monkeypatch) -> None:
    # Falsification: no guard, no stop, even at absurd RSS.
    monkeypatch.setattr("fuzzer_tool.services.fuzzer.libc_mem.current_rss", lambda: 1 << 50)
    f = _bare_fuzzer(0)

    f._rss_check()

    assert not f._rss_stop


def test_cli_flag_default_off_and_parsed() -> None:
    from fuzzer_tool.cli.commands import _build_parser

    parser = _build_parser().root
    off = parser.parse_args(["fuzz", "/bin/true"])
    on = parser.parse_args(["fuzz", "/bin/true", "--max-rss-mb", "512"])

    assert off.max_rss_mb == 0
    assert on.max_rss_mb == 512
