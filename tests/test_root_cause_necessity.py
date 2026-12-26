"""``find_other_causes``: the isolated edits must also be needed, not just enough."""

from fuzzer_tool.core.root_cause import (
    build_edit_script,
    ddmin_edits,
    find_other_causes,
    format_other_causes,
)

BASE = b"aaaa"
CRASH = b"XaYa"


def _either(data: bytes) -> bool:
    return data[0:1] == b"X" or data[2:3] == b"Y"


def _both(data: bytes) -> bool:
    return data[0:1] == b"X" and data[2:3] == b"Y"


def _run(fn, max_stages=200):
    script = build_edit_script(BASE, CRASH)
    _, found = ddmin_edits(BASE, script, fn)
    causes, complete = find_other_causes(BASE, script, found, fn, max_stages)
    return script, found, causes, complete


def test_second_trigger_is_reported():
    script, found, causes, complete = _run(_either)

    assert (found, causes, complete) == ([0], [[2]], True)
    assert "0x0002" in format_other_causes(script, causes, complete)


def test_single_cause_has_no_others():
    """Falsification: a conjunction is one cause, not two."""
    script, found, causes, complete = _run(_both)

    assert (found, causes, complete) == ([0, 2], [], True)
    assert "needed" in format_other_causes(script, causes, complete)


def test_exhausted_budget_is_not_a_pass():
    """Adversarial: no budget must never read as "nothing else"."""
    script, _, causes, complete = _run(_either, max_stages=0)

    assert (causes, complete) == ([], False)
    assert "unchecked" in format_other_causes(script, causes, complete)
