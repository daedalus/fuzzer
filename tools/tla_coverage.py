"""Which sources have a TLA+ model: ``tools/tla_extract.py --coverage [FILTER]``.

Derived from the machine registries and the ``formal/tla/`` headers. File
granularity: "modeled" means some model reaches the file, not every function.
A ``*`` marks an unmodeled file that handles threads, processes, signals or
shared memory, so Hard Rule 64 is likely to apply to it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SCOPE = "src/fuzzer_tool"
_C_SOURCE = re.compile(r'^C_SOURCE = "([^"]+)"', re.M)
_NAMED_FILE = re.compile(r"[\w/]+\.(?:py|c|h)\b")
_TLA_COMMENT = re.compile(r"\(\*.*?\*\)|\\\*[^\n]*", re.S)
_STATEFUL = re.compile(
    r"^\s*(?:import|from) (?:threading|signal|subprocess|multiprocessing|mmap)\b"
    r"|\bos\.fork\b|\bshmat\b|\bpthread_",
    re.M,
)


def _module_path(module: str) -> str:
    base = module.replace(".", "/")
    return f"src/{base}.py" if base.startswith("fuzzer_tool/") else f"{base}.py"


def _sources() -> list[str]:
    return sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / _SCOPE).rglob("*")
        if p.suffix in (".py", ".c", ".h")
        and p.name != "__init__.py"
        and not p.stem.endswith("_model")
    )


def _header(text: str) -> str:
    """Leading comment block of a spec, up to its first declaration.

    A file named deeper in the spec (an example, a contrast) is not modeled
    by it. Ported from hiv_research ``7725ac2``.
    """
    kept: list[str] = []
    in_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if in_block:
            kept.append(line)
            in_block = "*)" not in stripped
            continue

        # Blank lines, comments, the MODULE line and ---- rules are header.
        header = (
            not stripped
            or stripped.startswith(("\\*", "(*"))
            or "MODULE" in stripped
            or set(stripped) <= {"-"}
        )
        if not header:
            break
        kept.append(line)
        in_block = "(*" in stripped and "*)" not in stripped
    return "\n".join(kept)


def modeled(
    machines: dict[str, str], py_sources: dict[str, tuple[str, ...]]
) -> dict[str, set[str]]:
    """Source path -> labels of the models that reach it."""
    out: dict[str, set[str]] = {}

    def add(path: str, label: str) -> None:
        if not path.endswith("_model.py"):  # the model itself, not a source
            out.setdefault(path, set()).add(label)

    for name, spec in machines.items():
        module, _, cls = spec.partition(":")
        path = _module_path(module)
        add(path, f"{name} ({cls})")
        for c_path in _C_SOURCE.findall((ROOT / path).read_text()):
            add(c_path, f"{name} (hand model of C)")

    for name, modules in py_sources.items():
        for module in modules:
            add(_module_path(f"fuzzer_tool.{module}"), name)

    known = _sources()
    for spec_file in sorted((ROOT / "formal" / "tla").glob("*.tla")):
        if spec_file.stem == "Syscalls":
            continue
        comments = " ".join(_TLA_COMMENT.findall(_header(spec_file.read_text())))
        for named in _NAMED_FILE.findall(comments):
            for path in known:
                if path == named or path.endswith(f"/{named}"):
                    add(path, f"{spec_file.stem}.tla (hand)")
    return out


def report(
    machines: dict[str, str],
    py_sources: dict[str, tuple[str, ...]],
    pattern: str = "",
) -> str:
    """Modeled files with their models, then unmodeled files by directory."""
    hits = modeled(machines, py_sources)
    every = sorted({*_sources(), *hits})
    shown = [p for p in every if pattern in p]
    lines = ["MODELED"]
    lines += [f"  {p}: {', '.join(sorted(hits[p]))}" for p in shown if p in hits]

    lines.append("NOT MODELED (* = stateful)")
    folder = None
    for path in (p for p in shown if p not in hits):
        parent, _, name = path.rpartition("/")
        if parent != folder:
            folder = parent
            lines.append(f"  {folder}/")
        star = "*" if _STATEFUL.search((ROOT / path).read_text(errors="replace")) else " "
        lines.append(f"   {star}{name}")

    done = sum(p in hits for p in shown)
    lines.append(f"{done}/{len(shown)} files modeled")
    return "\n".join(lines)
