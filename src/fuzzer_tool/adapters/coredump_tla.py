"""TLA+ model for coredump cross-check machinery.

Models the verify→coredump→extract→compare pipeline using valid @tla.machine state types.

Run with:
    python tools/tla_extract.py fuzzer_tool.adapters.coredump_tla:CoredumpCrosscheck --check
"""

from fuzzer_tool.core import tla


@tla.machine(
    state={
        "core_enabled": tla.Kind.BOOL,
        "crashed": tla.Kind.BOOL,
        "core_produced": tla.Kind.BOOL,
        "extraction_ok": tla.Kind.BOOL,
        "match": tla.Kind.BOOL,
        "error": tla.Kind.BOOL,
    },
    init=tla.Init.ASSUMED,
    assume={
        "core_enabled": False,
        "crashed": False,
        "core_produced": False,
        "extraction_ok": False,
        "match": False,
        "error": False,
    },
    ignore=("os.", "resource.", "subprocess.", "Path.", "ctypes.", "textwrap.", "tempfile."),
)
class CoredumpCrosscheck:
    """Coredump cross-check pipeline model.

    State: each step toggles a BOOL field; extract/verify transitions are
    modeled via Choose() for nondeterministic outcomes.
    """

    def enable_core_dumps(self) -> None:
        self.core_enabled = True

    def run_unguarded(self) -> None:
        self.crashed = tla.Choose(True, False)
        if self.crashed:
            self.core_produced = tla.Choose(True, False)
        else:
            self.core_produced = False

    def extract_from_core(self) -> None:
        if not self.core_produced:
            self.error = True
        else:
            self.extraction_ok = tla.Choose(True, False)
            if self.extraction_ok:
                self.match = tla.Choose(True, False)
            else:
                self.error = True

    def cross_verify(self) -> str:
        if not self.core_produced:
            return "NO_CORE"
        if self.error:
            return "ERROR"
        if self.match:
            return "MATCHED"
        return "MISMATCH"


def NoPrematureMatch(c: CoredumpCrosscheck) -> bool:
    """MATCHED only when core was produced AND extraction succeeded."""
    return not (c.match and (not c.core_produced or not c.extraction_ok))


def CoreOrError(c: CoredumpCrosscheck) -> bool:
    """If no core produced, status is NO_CORE (never ERROR)."""
    return not (not c.core_produced and c.cross_verify() == "ERROR")


def main():
    """Demo verification — this is the CLI entry point used by tla_extract.py."""

    print("Coredump crosscheck TLA+ model ready.")
    print(
        "Run: python tools/tla_extract.py fuzzer_tool.adapters.coredump_tla:CoredumpCrosscheck --check"
    )


if __name__ == "__main__":
    main()
