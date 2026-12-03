"""PositionMutableScheduler: offsets inside user-declared byte ranges (hodor bin_fields).

Covers core/schedulers/pos_mutable.py, ``field_spec.parse_regions`` and the
``--pos-mutable`` wiring. Randomness is scripted (Hard Rule 39): the escape
draw and the byte draw are pinned and the offset derived from the regions.
"""

from __future__ import annotations

import argparse

import pytest

from fuzzer_tool.core import field_spec as fs
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.pos_base import Outcome, PositionScheduler
from fuzzer_tool.core.schedulers.pos_mutable import EPSILON, PositionMutableScheduler
from fuzzer_tool.services.position_arena import POSITION_STRATEGY_NAMES
from tests.support.scripted_rng import ScriptedRng

KEEP = EPSILON + 0.01  # an escape draw that does not decline
SEED = bytes(512)


def _sched(regions, randoms=(), randints=()):
    rng = ScriptedRng(randoms=randoms, randints=randints)
    return PositionMutableScheduler(rng, regions)


class TestParseRegions:
    def test_spans_wider_than_an_integer_field(self):
        assert fs.parse_regions("hdr@0:16, body@0x40:200") == [(0, 16), (64, 264)]

    def test_sorted_by_offset(self):
        assert fs.parse_regions("b@100:4,a@0:4") == [(0, 4), (100, 104)]

    @pytest.mark.parametrize(
        "bad",
        ["", "a@0", "a@0:0", "a@0:4,b@2:4", "a@0:1,a@4:1", "a@0:4=1|2"],
    )
    def test_rejects(self, bad):
        with pytest.raises(ValueError):
            fs.parse_regions(bad)

    def test_isolate_fields_cap_unchanged(self):
        with pytest.raises(ValueError):
            fs.parse_spec("a@0:9")


class TestPropose:
    def test_protocol_and_name(self):
        s = _sched([(0, 4)])
        assert isinstance(s, PositionScheduler)
        assert s.name == "mutable"
        assert "mutable" in POSITION_STRATEGY_NAMES

    def test_draw_maps_into_the_union(self):
        # Regions [10,14) and [100,106): union of 10 bytes. Draw 6 = 3rd byte
        # of the second region.
        regions = [(10, 14), (100, 106)]
        r = 6
        first = regions[0][1] - regions[0][0]
        want = regions[1][0] + (r - first)
        s = _sched(regions, randoms=[KEEP], randints=[r])
        assert s.propose(SEED, len(SEED)) == want

    def test_first_and_last_byte(self):
        regions = [(10, 14), (100, 106)]
        s = _sched(regions, randoms=[KEEP, KEEP], randints=[0, 9])
        assert s.propose(SEED, len(SEED)) == 10
        assert s.propose(SEED, len(SEED)) == 105

    def test_escape_declines(self):
        s = _sched([(0, 4)], randoms=[EPSILON / 2])
        assert s.propose(SEED, len(SEED)) is None

    def test_region_clipped_to_live_buffer(self):
        # buf_len 102 cuts [100,106) to [100,102): union 4 + 2 = 6; last byte 101.
        s = _sched([(10, 14), (100, 106)], randoms=[KEEP], randints=[5])
        assert s.propose(SEED, 102) == 101

    def test_regions_past_buffer_decline(self):
        s = _sched([(100, 106)], randoms=[KEEP])
        assert s.propose(SEED, 50) is None

    def test_empty_buffer_declines(self):
        assert _sched([(0, 4)]).propose(b"", 0) is None

    def test_record_is_a_noop(self):
        s = _sched([(0, 4)])
        s.record(SEED, [1, 2], Outcome.GAIN, 1.0)


class TestFalsification:
    def test_every_draw_lands_inside_a_region(self):
        # A scheduler that ignored the spec would land outside [3,7) u [200,201)
        # on ~98% of 2000 uniform draws over 512 bytes.
        regions = [(3, 7), (200, 201)]
        inside = {o for a, b in regions for o in range(a, b)}
        s = PositionMutableScheduler(RandPool(seed=7), regions)
        picks = [s.propose(SEED, len(SEED)) for _ in range(2000)]
        landed = [p for p in picks if p is not None]
        assert landed
        assert set(landed) <= inside


class TestAdversarial:
    def test_offsets_far_past_any_buffer(self):
        s = _sched([(1 << 40, (1 << 40) + 8)], randoms=[KEEP])
        assert s.propose(SEED, len(SEED)) is None

    def test_region_ending_exactly_at_buffer(self):
        s = _sched([(508, 512)], randoms=[KEEP], randints=[3])
        assert s.propose(SEED, 512) == 511

    def test_one_byte_buffer(self):
        s = _sched([(0, 1 << 20)], randoms=[KEEP], randints=[0])
        assert s.propose(b"x", 1) == 0

    def test_no_regions_rejected(self):
        with pytest.raises(ValueError):
            PositionMutableScheduler(RandPool(seed=1), [])


class TestWiring:
    def test_cli_type_rejects_bad_spec(self):
        from fuzzer_tool.cli.commands import _pos_mutable_arg

        assert _pos_mutable_arg("a@0:4") == "a@0:4"
        with pytest.raises(argparse.ArgumentTypeError):
            _pos_mutable_arg("a@0")

    def test_arena_fields_the_arm(self):
        from tests.test_position_arena import _arena

        arm = PositionMutableScheduler(RandPool(seed=1), [(0, 4)])
        _, arena = _arena(mutable=arm)
        assert "mutable" in arena.pool()

    def test_arena_subset_drops_the_arm(self):
        from fuzzer_tool.services.position_arena import PositionArena
        from tests.test_position_arena import _Fuzzer

        arm = PositionMutableScheduler(RandPool(seed=1), [(0, 4)])
        arena = PositionArena(_Fuzzer(), lambda d, n: None, arms=["fractal"], mutable=arm)
        assert "mutable" not in arena.pool()


class TestFuzzerWiring:
    @staticmethod
    def _build(tmp_path, **kw):
        from tests.test_position_arena import TestRealConstruction

        return TestRealConstruction._build(tmp_path, **kw)

    def test_spec_builds_and_joins_the_arena(self, tmp_path):
        f = self._build(tmp_path, elo="all", position_arena=True, pos_mutable="h@0:4,b@8:8")
        assert isinstance(f._pos_mutable, PositionMutableScheduler)
        assert "mutable" in f._position_arena.pool()

    def test_position_arena_does_not_imply_mutable(self, tmp_path):
        f = self._build(tmp_path, elo="all", position_arena=True)
        assert f._pos_mutable is None
        assert "mutable" not in f._position_arena.pool()

    def test_cli_passes_spec(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        from fuzzer_tool.cli import commands
        from tests import test_commands_extended

        args = test_commands_extended.TestCmdFuzzConstruction()._make_default_args(tmp_path)
        args.pos_mutable = "h@0:4"
        captured = {}

        def fake_fuzzer(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(run=lambda max_execs=0: 0)

        monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", fake_fuzzer)
        assert commands.cmd_fuzz(args) == 0
        assert captured["pos_mutable"] == "h@0:4"
