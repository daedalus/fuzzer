"""``--log FILE``: crash-pipeline event log for post-mortem of a campaign.

The stats line counts (``crashes: N(4sigs) | coredumps: 3``) cannot say
which signature has no files or why. This log can::

    fuzz --log FILE
       ├─ start  invocation, corpus / crashes / state paths
       ├─ crash  per crashing exec: novel|known|dup, signature, file written
       ├─ error  save_crash exception with traceback
       ├─ core   core copy target, OVERWRITES when the name already exists
       ├─ WARNING+ from every fuzzer_tool logger
       └─ exit   each in-memory signature: saved or MISSING on disk

Off by default: the ``fuzzer_tool.campaign`` logger has no handler and no
level, so its INFO calls are a cheap ``isEnabledFor`` miss.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fuzzer_tool.adapters.filesystem import CrashVerdict, crash_saved

LOGGER = "fuzzer_tool.campaign"
PACKAGE_LOGGER = "fuzzer_tool"

_log = logging.getLogger(LOGGER)
# File only: INFO events must not reach the console handler on root.
_log.propagate = False

_FORMAT = "[%(asctime)s] %(levelname)s %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


class CampaignLog:
    """Owns the file handler behind ``--log``; open() / close() bound its life."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._handler: logging.FileHandler | None = None
        self._warn: logging.FileHandler | None = None

    def open(self) -> None:
        """Attach an append-mode handler: campaign events + package warnings."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(self._path, mode="a", encoding="utf-8")
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        self._handler = handler

        _log.addHandler(handler)
        _log.setLevel(logging.INFO)

        # Package loggers propagate WARNING+ to root; tee them here too.
        warn = logging.FileHandler(self._path, mode="a", encoding="utf-8")
        warn.setFormatter(handler.formatter)
        warn.setLevel(logging.WARNING)
        logging.getLogger(PACKAGE_LOGGER).addHandler(warn)
        self._warn = warn

    def close(self) -> None:
        """Detach and close both handlers; the logger reverts to disabled."""
        if self._handler is None:
            return

        _log.removeHandler(self._handler)
        _log.setLevel(logging.NOTSET)
        self._handler.close()
        self._handler = None

        if self._warn is not None:
            logging.getLogger(PACKAGE_LOGGER).removeHandler(self._warn)
            self._warn.close()
            self._warn = None


def note_start(
    invocation: str, corpus_dir: str | Path, crashes_dir: str | Path, state_path: str | Path | None
) -> None:
    """Where this run reads and writes: the first thing a post-mortem needs."""
    _log.info("start %s", invocation)
    _log.info("dirs corpus=%s crashes=%s state=%s", corpus_dir, crashes_dir, state_path)


def note_crash(verdict: CrashVerdict, counted_sig: str, result: str | bool) -> None:
    """One crashing exec: its verdict and the file written, if any."""
    if not _log.isEnabledFor(logging.INFO):
        return

    if verdict.duplicate_input:
        kind = "dup-input"
    elif verdict.blocked:
        kind = "blocked"
    elif verdict.novel:
        kind = "novel"
    else:
        kind = "known"
    _log.info("crash %s sig=%r counted=%r file=%s", kind, verdict.signature, counted_sig, result)


def note_crash_error(sig: str) -> None:
    """save_crash raised: the signature may be counted with no files."""
    _log.exception("save_crash failed sig=%r", sig)


def note_core(crash_file: str, core_file: Path) -> None:
    """Called before the copy: flags a core about to replace another."""
    clash = " OVERWRITES" if core_file.exists() else ""
    _log.info("core %s -> %s%s", crash_file, core_file.name, clash)


def note_exit(crash_sigs: dict[str, int], crashes_dir: str | Path) -> None:
    """Audit every in-memory signature against the crash files on disk."""
    if not _log.isEnabledFor(logging.INFO):
        return

    missing = 0
    for sig, count in crash_sigs.items():
        saved = crash_saved(Path(crashes_dir), sig)
        missing += not saved
        _log.info("exit %s %r x%d", "saved" if saved else "MISSING", sig, count)

    _log.info("exit %d of %d signatures have no files in %s", missing, len(crash_sigs), crashes_dir)
