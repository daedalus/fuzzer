"""#545: later UBSAN sites honour block/allowlists and a per-input cap;
the cmplog FIFO drops an overlong line through its newline.

- ``_save_later_ubsan_sites`` classified extra sites without the configured
  crash lists, so a blocklisted later site was still saved.
- It saved every distinct UBSAN-shaped line: a target echoing input-shaped
  text could mint thousands of crash sets in one exec.
- ``_collect_tokens_fifo`` cleared an overflowing partial but parsed its
  continuation, in the next drain, as a fresh record.
"""

from types import SimpleNamespace

from fuzzer_tool.adapters.filesystem import classify_crash
from fuzzer_tool.core import cmplog
from fuzzer_tool.core.sanitizer import ubsan_report_tails
from fuzzer_tool.services import corpus_manager
from fuzzer_tool.services.corpus_manager import CorpusManager

_RC = 1
_DATA = b"crash-input"
_ALPHA = 26
# Long distinct frames keep sites below the 0.8 fuzzy-match similarity.
_NAME_REPEAT = 16


def _name(n: int) -> str:
    """Digit-free name per *n*: fuzzy matching strips digits from frames."""
    out = ""
    while True:
        n, r = divmod(n, _ALPHA)
        out += chr(ord("a") + r)
        if not n:
            return out


def _site(line: int) -> str:
    """One UBSAN report with a distinct top frame per *line*."""
    fn = _name(line) * _NAME_REPEAT
    return (
        f"src/a.c:{line}:5: runtime error: signed integer overflow: "
        "1 + 2 cannot be represented in type 'int'\n"
        f"    #0 0x{0x4000 + line:x} in fn_{fn} /src/a.c:{line}:5\n"
        f"    #1 0x5000 in caller_{fn} /src/a.c:999:1\n"
    )


def _stderr(n: int) -> str:
    return "".join(_site(i) for i in range(1, n + 1))


def _cm(tmp_path, blocklist=None, allowlist=None):
    """CorpusManager shell over a minimal fuzzer-like namespace."""
    f = SimpleNamespace(
        crash_sigs={},
        crash_hashes=set(),
        crashes_dir=tmp_path,
        crash_blocklist=blocklist or set(),
        crash_allowlist=allowlist or set(),
    )
    cm = CorpusManager.__new__(CorpusManager)
    cm.f = f
    return cm


def _stack_hash(tail: str) -> str:
    return classify_crash(_DATA, _RC, tail, set(), {}).stack_hash


def test_regression_ubsan_block(tmp_path):
    """Falsification: a blocklisted later site is not saved."""
    err = _stderr(2)
    later = ubsan_report_tails(err)[1]
    cm = _cm(tmp_path, blocklist={_stack_hash(later)})

    cm._save_later_ubsan_sites(_DATA, _RC, err, None)

    assert cm.f.crash_sigs == {}
    assert list(tmp_path.iterdir()) == []


def test_regression_ubsan_allow(tmp_path):
    """Adversarial: the allowlist overrides the blocklist for later sites."""
    err = _stderr(2)
    h = _stack_hash(ubsan_report_tails(err)[1])
    cm = _cm(tmp_path, blocklist={h}, allowlist={h})

    cm._save_later_ubsan_sites(_DATA, _RC, err, None)

    assert len(cm.f.crash_sigs) == 1


def test_regression_ubsan_cap(tmp_path):
    """Adversarial: thousands of echoed UBSAN lines save at most the cap."""
    cap = corpus_manager._UBSAN_EXTRA_SITES_MAX
    err = _stderr(cap * 50)
    cm = _cm(tmp_path)

    cm._save_later_ubsan_sites(_DATA, _RC, err, None)

    assert len(cm.f.crash_sigs) == cap


def test_regression_ubsan_under_cap(tmp_path):
    """Falsification: fewer sites than the cap are all saved."""
    n_later = corpus_manager._UBSAN_EXTRA_SITES_MAX - 1
    cm = _cm(tmp_path)

    cm._save_later_ubsan_sites(_DATA, _RC, _stderr(n_later + 1), None)

    assert len(cm.f.crash_sigs) == n_later


class _Fifo:
    def __init__(self, chunks):
        self._chunks = iter(chunks)

    def drain(self):
        return next(self._chunks)


def _drive(tmp_path, chunks):
    """Lines handed to the parser across *chunks*, one list per drain."""
    c = cmplog.CmplogCollector(workdir=str(tmp_path))
    c._fifo = _Fifo(chunks)
    seen = []
    c._parse_lines = lambda lines, table=(), probe=False: seen.append(lines) or []
    for _ in chunks:
        c._collect_tokens_fifo([])
    return seen, c


def test_regression_fifo_discard(tmp_path):
    """Falsification: an overflowed line's tail is not parsed as a record."""
    big = b"x" * (cmplog._FIFO_PARTIAL_MAX + 1)
    seen, _ = _drive(tmp_path, [big, b"TAIL\ngood\n"])

    assert ["TAIL"] not in seen
    assert seen[-1] == ["good"]


def test_regression_fifo_nl_cap(tmp_path):
    """Adversarial: an overlong tail after a newline is capped and its
    continuation discarded through the next newline."""
    big = b"ok\n" + b"y" * (cmplog._FIFO_PARTIAL_MAX + 1)
    seen, c = _drive(tmp_path, [big, b"REST\nnext\n"])

    assert len(c._fifo_partial) <= cmplog._FIFO_PARTIAL_MAX
    assert seen[0] == ["ok"]
    assert seen[-1] == ["next"]


def test_regression_fifo_resume(tmp_path):
    """Adversarial: discard spans several newline-free drains, then resumes."""
    big = b"z" * (cmplog._FIFO_PARTIAL_MAX + 1)
    seen, c = _drive(tmp_path, [big, b"more", b"more", b"end\nkeep-", b"me\n"])

    assert [lines for lines in seen if lines] == [["keep-me"]]
    assert c._fifo_partial == b""
