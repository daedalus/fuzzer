"""Impossible-differential pruning of input-to-state patches.

Miss-in-the-middle (Biham, Biryukov, Shamir 1999) over one exec's
compare log, in encounter order:

    c0   c1: "MAGI"=="MAGI" (pins 0..3)   c2   c3: "MAGI" vs "MAGX"
    forward:  to reach c3 on this path, bytes 0..3 keep their values
    backward: the I2S patch for c3 rewrites byte 3
    contradiction ─▶ the patch leaves the path before c3: doomed

``disproved`` is the sieve's observation: a mutant carried the patch,
yet the compare still saw the old pair, so that offset does not feed it.
``CandidateSieve`` remembers both verdicts per seed, so a patch is not
retried: the subkey-guess sieve of the attack.

Heuristic: an equal compare that does not dominate its successor (its
result does not gate the path) pins bytes it should not. Verdicts are
therefore per seed; other seeds still try the patch.

The pins proved a poor predictor (png_tcg: 57% of doomed picks dead,
83% of random picks), so the fuzzer no longer calls ``doomed``: every
redqueen patch is a suspect until a witness run settles it. The patched
parent runs under cmplog and the target compare site (its pc, else its
program-side operand) is looked up::

    patch  ─▶ suspect ─▶ probe(patched parent) ─┬ site silent   ─▶ eliminate (doomed)
                                                ├ site unmoved  ─▶ eliminate (disproved)
                                                ├ site moved    ─▶ cleared
                                                └ no evidence   ─▶ dropped

Unmoved: the site still compared needle with repl, so the patch stayed
on the path but does not feed the compare (fuzzgoat_tcg: 30 of 31 probes).
"""

import enum
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Protocol

MIN_PIN = 2  # one-byte operands recur by chance: cannot be placed
SIEVE_MAX = 4096  # eliminated (seed, offset, needle, repl) keys kept
NEAR_MAX = 32  # widest operand pre-screened by window set; wider: locate
NEAR_COST = 400  # input bytes a find scans per window-set entry built (measured)
WITNESS_MAX = 64  # patches awaiting a probe; each holds its parent
WITNESS_EVERY = 32  # execs per witness probe: ~3% of the budget

Cond = tuple[bytes, bytes, int | None]  # (op_a, op_b, result), encounter order
Match = tuple[int, bytes, bytes]  # (offset, needle, repl), as redqueen stores
Key = tuple[str, int, bytes, bytes]  # (seed hash, offset, needle, repl)
SiteCond = tuple[bytes, bytes, int | None]  # (op_a, op_b, pc), encounter order
Site = tuple[bytes, bytes, int | None]  # target compare: (needle, program-side operand, pc)


class Taint(Protocol):
    """A colorization region (``TaintRegion``): ``end`` inclusive."""

    start: int
    end: int


Taints = Sequence[Taint] | None


class Cause(enum.Enum):
    """Why a patch was eliminated."""

    DOOMED = "doomed"  # contradicts an earlier pin (predicted)
    DISPROVED = "disproved"  # applied, compare unmoved (observed)


class Verdict(enum.Enum):
    """What a witness run says about a doomed verdict."""

    CONFIRMED = "confirmed"  # target site silent: the patch leaves the path
    UNMOVED = "unmoved"  # site fired, still needle vs repl: patch does not feed it
    REFUTED = "refuted"  # site fired with other operands: the patch moved it
    UNKNOWN = "unknown"  # the log cannot tell (empty, or no equal compare)


def locate(data: bytes, operand: bytes) -> int:
    """Sole offset of *operand* in *data*; -1 when absent or repeated."""
    first = data.find(operand)
    if first < 0 or data.find(operand, first + 1) >= 0:
        return -1
    return first


def _tainted(taints: Taints, off: int, n: int) -> bool:
    # Wholly inside one region colorization proved unread (end inclusive).
    end = off + n - 1
    return any(t.start <= off and end <= t.end for t in taints or ())


def _changed(parent: bytes, match: Match) -> list[int] | None:
    """Offsets *match* rewrites in *parent*; None when its needle moved.

    Bytes past the end are dropped, as ``_rq_overwrite`` drops them.
    """
    idx, needle, repl = match
    if idx < 0 or parent[idx : idx + len(needle)] != needle:
        return None
    n = len(parent)
    return [idx + j for j, b in enumerate(repl) if idx + j < n and parent[idx + j] != b]


def _near(parent: bytes, touched: list[int], operand: bytes, cache: dict[int, set[bytes]]) -> bool:
    """Whether *operand* occurs in *parent* covering a *touched* offset.

    One set of width-w windows around the touched offsets per width, so
    each test is a hash lookup. Long operands fall through to ``locate``.
    """
    w = len(operand)
    if w < MIN_PIN:
        return False
    if w > NEAR_MAX:
        return True
    windows = cache.get(w)
    if windows is None:
        starts = {i for u in touched for i in range(max(0, u - w + 1), u + 1)}
        windows = {parent[i : i + w] for i in starts}
        cache[w] = windows
    return operand in windows


def _pin(pins: bytearray, run: bytes, parent: bytes, operand: bytes, taints: Taints) -> None:
    # Pin the operand's window when it is placeable and the parent shares it.
    n = len(operand)
    if n < MIN_PIN:
        return
    off = locate(run, operand)
    if off < 0 or parent[off : off + n] != operand or _tainted(taints, off, n):
        return
    pins[off : off + n] = b"\x01" * n


def _by_pair(
    changed: dict[int, list[int]], matches: Sequence[Match]
) -> dict[tuple[bytes, bytes], list[int]]:
    # Both orientations: the swapped redqueen pass stores (op_b, op_a).
    by_pair: dict[tuple[bytes, bytes], list[int]] = {}
    for i in changed:
        _, needle, repl = matches[i]
        by_pair.setdefault((needle, repl), []).append(i)
        by_pair[(repl, needle)] = by_pair[(needle, repl)]
    return by_pair


class _PinMask:
    """Bytes pinned by equal compares so far, placed lazily.

    Pins wait in ``pending`` until a target needs the mask. A pin matters
    only if it covers a byte some patch rewrites (``touched``): a batch
    whose finds would scan more bytes than the window sets cost to build,
    pending * len(parent) > NEAR_COST * len(touched), is screened first.
    """

    def __init__(self, run: bytes, parent: bytes, touched: list[int], taints: Taints) -> None:
        self._run = run
        self._parent = parent
        self._touched = touched
        self._taints = taints
        self._near: dict[int, set[bytes]] = {}
        self._screen_at = NEAR_COST * len(touched) // max(len(parent), 1)
        self._pins = bytearray(len(parent))
        self._pending: list[bytes] = []

    def defer(self, operand: bytes) -> None:
        if len(operand) >= MIN_PIN:
            self._pending.append(operand)

    def blocks(self, offsets: list[int]) -> bool:
        """Whether any of *offsets* is pinned; flushes pending pins first."""
        self._flush()
        return any(self._pins[o] for o in offsets)

    def _flush(self) -> None:
        if not self._pending:
            return
        screen = len(self._pending) > self._screen_at
        parent = self._parent
        for operand in self._pending:
            if not screen or _near(parent, self._touched, operand, self._near):
                _pin(self._pins, self._run, parent, operand, self._taints)
        self._pending.clear()


def doomed(
    run: bytes,
    parent: bytes,
    conds: Sequence[Cond],
    matches: Sequence[Match],
    taints: Taints = None,
) -> list[int]:
    """Indices of *matches* that rewrite a parent byte pinned before their compare.

    Args:
        run: The input *conds* were recorded on.
        parent: The seed the matches are replayed on.
        conds: The run's compares in encounter order.
        matches: The seed's redqueen matches.
        taints: Colorization regions of *parent* (``start``/``end`` inclusive).
    """
    # Only matches that rewrite something can contradict a pin.
    changed = {i: c for i, m in enumerate(matches) if (c := _changed(parent, m))}
    if not changed:
        return []

    by_pair = _by_pair(changed, matches)
    touched = [o for c in changed.values() for o in c]  # dups only cost a set probe
    mask = _PinMask(run, parent, touched, taints)

    out: list[int] = []
    for op_a, op_b, result in conds:
        if not by_pair:
            break

        # Target first: a compare's own pin cannot block it.
        hit = by_pair.pop((op_a, op_b), None)
        if hit is not None:
            by_pair.pop((op_b, op_a), None)
            out.extend(i for i in hit if mask.blocks(changed[i]))

        if result == 0 and op_a == op_b:
            mask.defer(op_a)
    out.sort()
    return out


def disproved(
    parent: bytes, mutated: bytes, conds: Sequence[Cond], matches: Sequence[Match]
) -> list[int]:
    """Indices of *matches* the mutant carried while their compare stayed unmoved.

    Example: parent "..FLD1.." -> mutant "..FLD2..", and the run still
    compared FLD1 with FLD2: offset 2 does not feed that compare.
    """
    if len(mutated) != len(parent):
        return []  # offsets shifted

    # Applied matches first: most rounds carry none, and the log is long.
    applied: dict[tuple[bytes, bytes], list[int]] = {}
    for i, (idx, needle, repl) in enumerate(matches):
        if needle == repl or parent[idx : idx + len(needle)] != needle:
            continue
        if mutated[idx : idx + len(repl)] != repl:
            continue
        applied.setdefault((needle, repl), []).append(i)
        applied[(repl, needle)] = applied[(needle, repl)]

    out = []
    for op_a, op_b, result in conds:
        if not applied:
            break
        if result is None or result == 0:
            continue
        hit = applied.pop((op_a, op_b), None)
        if hit is not None:
            applied.pop((op_b, op_a), None)
            out.extend(hit)
    out.sort()
    return out


def patched(parent: bytes, match: Match) -> bytes:
    """*parent* with *match* applied; bytes past the end dropped (``_rq_overwrite``)."""
    idx, _, repl = match
    buf = bytearray(parent)
    end = min(idx + len(repl), len(buf))
    buf[idx:end] = repl[: end - idx]
    return bytes(buf)


def site(conds: Sequence[SiteCond], match: Match) -> Site:
    """The compare *match* targets; one-match form of ``targets``."""
    return targets(conds, [match])[0]


def targets(conds: Sequence[SiteCond], matches: Sequence[Match]) -> list[Site]:
    """The compare each match targets: its pair's first occurrence, either orientation.

    One pass over the log, then a lookup per match: O(conds + matches).
    """
    first: dict[tuple[bytes, bytes], int | None] = {}
    for op_a, op_b, pc in conds:
        first.setdefault((op_a, op_b), pc)
        first.setdefault((op_b, op_a), pc)
    return [(needle, repl, first.get((needle, repl))) for _, needle, repl in matches]


def witness(probe: Sequence[SiteCond], target: Site) -> Verdict:
    """Judge a doomed verdict from one run of the patched parent.

    Silence proves something only if the log records equal compares: a
    patch that worked turns the target into one, so a log without any
    could hide it. Without a pc, the program-side operand stands in.
    """
    if not any(a == b for a, b, _ in probe):
        return Verdict.UNKNOWN

    needle, repl, pc = target
    if pc is not None:
        fired = [(a, b) for a, b, c_pc in probe if c_pc == pc]
    else:
        fired = [(a, b) for a, b, _ in probe if repl in (a, b)]
    if not fired:
        return Verdict.CONFIRMED

    # Every firing still sees the unpatched pair: the patch never reached it.
    old = {(needle, repl), (repl, needle)}
    return Verdict.UNMOVED if all(pair in old for pair in fired) else Verdict.REFUTED


class CandidateSieve:
    """Bounded per-seed memory of eliminated patches, keyed to one build.

    Doomed verdicts wait as suspects (``suspect``) until a witness run
    settles them (``next_suspect`` / ``settle``).
    """

    def __init__(self, identity: bytes, cap: int = SIEVE_MAX) -> None:
        self.identity = identity
        self._cap = cap
        self._keys: OrderedDict[Key, None] = OrderedDict()
        self.stats = {c.value: 0 for c in Cause}

        # Transient: suspects hold their parent; refuted keys are not re-probed.
        self._suspects: OrderedDict[Key, tuple[bytes, Site]] = OrderedDict()
        self._cleared: OrderedDict[Key, None] = OrderedDict()
        self.witness = {v.value: 0 for v in Verdict}

    def __len__(self) -> int:
        return len(self._keys)

    def allows(self, seed: str, match: Match) -> bool:
        """False once *match* was eliminated for *seed*."""
        return (seed, *match) not in self._keys

    def eliminate(self, seed: str, match: Match, cause: Cause) -> None:
        """Remember *match* as dead for *seed*; oldest key out past the cap."""
        key = (seed, *match)
        if key in self._keys:
            return
        self._keys[key] = None
        self.stats[cause.value] += 1
        if len(self._keys) > self._cap:
            self._keys.popitem(last=False)

    def suspect(self, seed: str, parent: bytes, match: Match, target: Site) -> None:
        """Queue a doomed verdict for a witness run; oldest out past ``WITNESS_MAX``."""
        key = (seed, *match)
        if key in self._keys or key in self._cleared or key in self._suspects:
            return
        self._suspects[key] = (parent, target)
        if len(self._suspects) > WITNESS_MAX:
            self._suspects.popitem(last=False)

    def next_suspect(self) -> tuple[Key, bytes, Site] | None:
        """Oldest suspect ``(key, parent, target)``, removed; None when idle."""
        if not self._suspects:
            return None
        key, (parent, target) = self._suspects.popitem(last=False)
        return key, parent, target

    def settle(self, key: Key, verdict: Verdict) -> None:
        """Apply a witness verdict: eliminate, clear, or forget the suspect."""
        self.witness[verdict.value] += 1
        seed, off, needle, repl = key
        if verdict is Verdict.CONFIRMED:
            self.eliminate(seed, (off, needle, repl), Cause.DOOMED)
            return
        if verdict is Verdict.UNMOVED:
            self.eliminate(seed, (off, needle, repl), Cause.DISPROVED)
            return
        if verdict is Verdict.REFUTED:
            self._cleared[key] = None
            if len(self._cleared) > self._cap:
                self._cleared.popitem(last=False)

    def state_dict(self) -> dict[str, Any]:
        return {"identity": self.identity, "keys": list(self._keys)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore; ignored for another build, malformed keys dropped."""
        if state.get("identity") != self.identity:
            return
        for key in state.get("keys", ())[-self._cap :]:
            if isinstance(key, tuple) and len(key) == 4:
                self._keys[key] = None
