"""``fuzzer-tool triage``: growth slope of real targets, CLI plumbing.

Oracle: two compiled targets whose work is known by construction -- one
does a fixed amount of work per byte (linear), the other compares every
pair of bytes (quadratic). The fake-runner tests pin the plumbing: timeout
-> unknown, shapes, region, JSON.
"""

import argparse
import json
import subprocess

import pytest

from fuzzer_tool.cli import commands
from tests.conftest import requires_clang

LINEAR_C = r"""
#include <stdio.h>
int main(void) {
    static unsigned char buf[1 << 24];
    size_t n = fread(buf, 1, sizeof buf, stdin);
    volatile unsigned long acc = 0;
    for (size_t i = 0; i < n; i++)
        for (int r = 0; r < 200; r++) acc += buf[i] ^ r;
    return 0;
}
"""

QUADRATIC_C = r"""
#include <stdio.h>
int main(void) {
    static unsigned char buf[1 << 24];
    size_t n = fread(buf, 1, sizeof buf, stdin);
    volatile unsigned long acc = 0;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) acc += buf[i] == buf[j];
    return 0;
}
"""


def _build(tmp_path, name, src):
    c = tmp_path / f"{name}.c"
    c.write_text(src)
    out = tmp_path / name
    subprocess.run(["clang", "-O1", "-o", str(out), str(c)], check=True)
    return str(out)


def _args(target, seeds, **kw):
    base = dict(
        target=target,
        seeds=[str(s) for s in seeds],
        shape=None,
        region=None,
        metric="auto",
        points=4,
        repeat=3,
        budget=60.0,
        max_bytes=16 << 20,
        timeout=2.0,
        file_mode=False,
        target_args=None,
        json=True,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _report(capsys):
    return json.loads(capsys.readouterr().out)


@requires_clang
@pytest.mark.parametrize(
    ("name", "src", "lo", "hi"), [("lin", LINEAR_C, 0.7, 1.3), ("quad", QUADRATIC_C, 1.6, 2.4)]
)
def test_real_target_slope(tmp_path, capsys, name, src, lo, hi):
    target = _build(tmp_path, name, src)
    seed = tmp_path / "seed"
    seed.write_bytes(bytes(range(64)))
    # A slow spell of the machine can cover every repeat of the small sizes and
    # flatten one fit: take the median of 5 fits spread over time. Linear cost
    # is cheap enough for 7 sizes, which weigh a bad one less.
    points = 7 if name == "lin" else 4
    rc = commands.cmd_triage(_args(target, [seed] * 5, shape=["whole"], points=points))
    assert rc == 0
    rows = sorted(_report(capsys), key=lambda r: r["slope"] or 0.0)
    assert len(rows) == 5
    row = rows[2]
    # auto = the child's CPU time from getrusage: no perf needed (CI has none),
    # whole-life (perf attaches late), and not inflated by other cores' load.
    assert row["metric"] == "cpu", row
    assert row["status"] == "ok", row
    assert lo <= row["slope"] <= hi, json.dumps(rows)


# --- plumbing with a fake cost --------------------------------------------


@pytest.fixture
def fake_runner(monkeypatch):
    """cost = 1000 + len^2; None (timeout) above *limit* bytes."""
    state = {"limit": None, "sizes": []}

    def runner(args):
        def cost_of(data):
            state["sizes"].append(len(data))
            if state["limit"] is not None and len(data) > state["limit"]:
                return None
            return 1000.0 + len(data) ** 2

        return cost_of, "fake", lambda: None

    monkeypatch.setattr(commands, "_triage_runner", runner)
    return state


def _target(tmp_path):
    t = tmp_path / "t.sh"
    t.write_text("#!/bin/sh\ncat >/dev/null\n")
    t.chmod(0o755)
    return str(t)


def test_shapes_and_text_output(tmp_path, capsys, fake_runner):
    seed = tmp_path / "s"
    seed.write_bytes(b"ab" + b"\x00" * 6 + b"cd")
    rc = commands.cmd_triage(_args(_target(tmp_path), [seed], json=False))
    out = capsys.readouterr().out
    assert rc == 0
    assert "cost = fake" in out
    assert "whole  cost ~ n^2.0 (quadratic) when the whole input is repeated" in out
    assert "run    cost ~ n^" in out and "the run of 0x00 at [2, 8) grows" in out


def test_region_adds_shape(tmp_path, capsys, fake_runner):
    seed = tmp_path / "s"
    seed.write_bytes(b"0123456789")
    rc = commands.cmd_triage(_args(_target(tmp_path), [seed], shape=["whole"], region=(2, 5)))
    rows = _report(capsys)
    assert rc == 0
    assert [r["shape"] for r in rows] == ["whole", "region"]
    assert rows[1]["span"] == [2, 5]


def test_timeout_is_unknown(tmp_path, capsys, fake_runner):
    fake_runner["limit"] = 300
    seed = tmp_path / "s"
    seed.write_bytes(b"x" * 40)
    commands.cmd_triage(_args(_target(tmp_path), [seed], shape=["whole"]))
    (row,) = _report(capsys)
    assert row["status"] == "unknown"
    assert row["slope"] is None
    assert "timed out" in row["reason"]


def test_directory_of_seeds(tmp_path, capsys, fake_runner):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a").write_bytes(b"aaaa")
    (d / "b").write_bytes(b"bbbbbb")
    (d / "empty").write_bytes(b"")  # skipped: nothing to grow
    commands.cmd_triage(_args(_target(tmp_path), [d], shape=["whole"]))
    assert sorted(r["seed"].rsplit("/", 1)[1] for r in _report(capsys)) == ["a", "b"]


def test_region_shape_needs_region(tmp_path, capsys, fake_runner):
    seed = tmp_path / "s"
    seed.write_bytes(b"x")
    assert commands.cmd_triage(_args(_target(tmp_path), [seed], shape=["region"])) == 1


def test_bad_numbers_rejected(tmp_path, fake_runner):
    seed = tmp_path / "s"
    seed.write_bytes(b"x")
    assert commands.cmd_triage(_args(_target(tmp_path), [seed], points=1)) == 1


@pytest.mark.parametrize("text", ["5", "a:b", "4:2", "-1:3"])
def test_parse_region_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        commands._parse_region(text)


def test_parse_region_accepts_hex():
    assert commands._parse_region("0x10:0x20") == (16, 32)


def test_parser_wires_triage():
    ns = commands._build_parser().root.parse_args(
        ["triage", "/bin/true", "seed", "--region", "1:4", "--shape", "whole"]
    )
    assert ns.func is commands.cmd_triage
    assert ns.region == (1, 4) and ns.shape == ["whole"]
