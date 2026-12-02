"""tools/tla_recover.py: AG EF recoverability over a TLC state graph."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import tla_extract  # noqa: E402
import tla_recover  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


def _dot(nodes, edges):
    """A TLC ``-dump dot,actionlabels`` file. nodes: id -> (ready, calls, initial)."""
    lines = ["strict digraph DiskGraph {"]
    for nid, (ready, calls, initial) in nodes.items():
        label = f"w = [ s |-> [ready |-> {ready}], calls |-> {calls}, nproc |-> 0 ]"
        lines.append(f'{nid} [label="{label}"' + (",style = filled]" if initial else "];"))
    for a, b, act in edges:
        lines.append(f'{a} -> {b} [label="{act}",color="black",fontcolor="black"];')
    return "\n".join(lines + ["}"])


def _wedges(nodes, edges, **kw):
    labels, initial, parsed = tla_recover.parse_dot(_dot(nodes, edges))
    kw.setdefault("start", r"ready \|-> TRUE")
    kw.setdefault("goal", r"ready \|-> TRUE")
    wedges, _, ok = tla_recover.find_wedges(labels, initial, parsed, **kw)
    return set(wedges), ok


def test_parse_reads_initial_nodes_without_semicolon():
    labels, initial, edges = tla_recover.parse_dot(
        _dot({1: ("TRUE", 0, True), 2: ("FALSE", 1, False)}, [(1, 2, "Call_run_one")])
    )

    assert set(labels) == {"1", "2"}
    assert initial == {"1"}
    assert edges == {("1", "2", "Call_run_one")}


def test_sink_without_goal_is_a_wedge():
    """ready -> down, and nothing leads back."""
    wedged, ok = _wedges({1: ("TRUE", 0, True), 2: ("FALSE", 1, False)}, [(1, 2, "Call_run_one")])

    assert wedged == {"2"}
    assert ok == {"1"}


def test_state_that_can_recover_is_not_a_wedge():
    wedged, _ = _wedges(
        {1: ("TRUE", 0, True), 2: ("FALSE", 1, False)},
        [(1, 2, "Call_run_one"), (2, 1, "Call_run_one")],
    )

    assert wedged == set()


def test_wedge_is_a_cycle_that_never_reaches_the_goal():
    """The wedge is 'no path to goal', not 'no successor': -2 forever is a self-loop."""
    wedged, _ = _wedges(
        {1: ("TRUE", 0, True), 2: ("FALSE", 1, False)},
        [(1, 2, "Call_run_one"), (2, 2, "Call_run_one")],
    )

    assert wedged == {"2"}


def test_one_recovering_branch_is_enough():
    """AG EF: a legal outcome that recovers clears the state, even if others do not."""
    wedged, _ = _wedges(
        {1: ("TRUE", 0, True), 2: ("FALSE", 1, False), 3: ("FALSE", 2, False)},
        [(1, 2, "Call_run_one"), (2, 3, "Call_run_one"), (2, 1, "Call_run_one")],
    )

    assert wedged == {"3"}


def test_skipped_action_is_not_a_way_back():
    """``Call_stop`` closes the loader: reaching a goal through it is not recovery."""
    nodes = {1: ("TRUE", 0, True), 2: ("FALSE", 1, False)}
    edges = [(1, 2, "Call_run_one"), (2, 1, "Call_stop")]

    assert _wedges(nodes, edges)[0] == set()
    assert _wedges(nodes, edges, skip={"Call_stop"})[0] == {"2"}


def test_failed_init_is_not_a_start():
    """A loader whose first start() failed is dropped by the caller: not judged."""
    wedged, _ = _wedges({1: ("FALSE", 0, True)}, [])

    assert wedged == set()


def test_states_out_of_call_budget_are_not_judged():
    nodes = {1: ("TRUE", 0, True), 2: ("FALSE", 1, False), 3: ("FALSE", 3, False)}
    edges = [(1, 2, "Call_run_one"), (2, 3, "Call_run_one")]

    assert _wedges(nodes, edges, max_calls=4, slack=2)[0] == {"2"}
    assert _wedges(nodes, edges)[0] == {"2", "3"}


def test_unjudged_states_stay_in_the_graph_but_are_not_reported():
    nodes = {1: ("TRUE", 0, True), 2: ("FALSE", 1, False)}

    assert _wedges(nodes, [(1, 2, "Call_run_one")], unjudged=r"calls \|-> 1")[0] == set()


def test_main_exit_codes_and_trace(tmp_path, capsys):
    dot = tmp_path / "g.dot"
    dot.write_text(_dot({1: ("TRUE", 0, True), 2: ("FALSE", 1, False)}, [(1, 2, "Call_run_one")]))
    args = [str(dot), "--start", r"ready \|-> TRUE", "--goal", r"ready \|-> TRUE"]

    assert tla_recover.main(args) == 1
    out = capsys.readouterr().out
    assert "1 wedged" in out
    assert "Call_run_one" in out

    dot.write_text(_dot({1: ("TRUE", 0, True)}, []))
    assert tla_recover.main(args) == 0


def test_machine_without_a_spec_exits_2(tmp_path):
    assert tla_recover.main(["--machine", "persistent", "--out", str(tmp_path)]) == 2


@needs_tlc
def test_persistent_loader_has_no_wedge(tmp_path):
    """Falsifiable: with ``_revive`` disabled the same run reports 35 wedged states."""
    assert tla_extract.main(["persistent", "--check", "--out", str(tmp_path)]) == 0

    assert tla_recover.main(["--machine", "persistent", "--out", str(tmp_path)]) == 0


def test_regression_no_start_state_exits_2(tmp_path):
    """A --start that matches nothing is no verdict, not "0 wedged" (control: TRUE matches)."""
    dot = tmp_path / "g.dot"
    dot.write_text(_dot({1: ("TRUE", 0, True)}, []))

    assert tla_recover.main([str(dot), "--start", r"ready \|-> TRUE", "--goal", "TRUE"]) == 0
    assert tla_recover.main([str(dot), "--start", r"ready \|-> NOPE", "--goal", "TRUE"]) == 2


def test_regression_bounds_read_from_cfg(tmp_path):
    """--machine judging follows the cfg's MaxCalls / MaxProcs, not hard-coded 4 / 3."""
    (tmp_path / "PersistentLoader.cfg").write_text(
        "CONSTANTS MaxProcs = 4\n          MaxCalls = 6\n"
    )

    assert tla_recover.cfg_bounds(tmp_path / "PersistentLoader.cfg") == (4, 6)


@needs_tlc
def test_regression_partial_graph_exits_2(tmp_path):
    """A TLC run with no verdict (here: a broken spec) leaves no graph to judge."""
    assert tla_extract.main(["persistent", "--check", "--out", str(tmp_path)]) == 0
    spec = tmp_path / "PersistentLoader.tla"
    spec.write_text(spec.read_text().replace("Init ==", "Init == FALSE /\\", 1))

    assert tla_recover.main(["--machine", "persistent", "--out", str(tmp_path)]) == 2
