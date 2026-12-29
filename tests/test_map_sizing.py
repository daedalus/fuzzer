"""Cache-geometry-aware map sizing (architecture §5.1).

The shim stores 8 bytes per edge, so a table of N entries is 8N bytes.
Tiers come from the host's data caches: L2 while the ask fits
(N <= L2_bytes / 8), L3 above it, and never the DRAM tier for an
automatic choice. An explicit AFL_MAP_SIZE_MAX above L3 is honored with a
warning; a default never exceeds the L3 tier. Unreadable sysfs falls back
to the configured cap with a warning, never silently.
"""

import logging

import pytest

from fuzzer_tool.core import elf, map_sizing
from fuzzer_tool.core.edge_tracker import EdgeTracker

KIB = 1024
MIB = 1024**2


def _tiers(l2_bytes=0, l3_bytes=0, *, known=True):
    return map_sizing.MapTiers(l2_bytes=l2_bytes, l3_bytes=l3_bytes, known=known)


def _write_index(root, index, *, level, kind="Unified", size, cpus="0"):
    d = root / f"index{index}"
    d.mkdir(parents=True)
    (d / "level").write_text(f"{level}\n")
    (d / "type").write_text(f"{kind}\n")
    (d / "size").write_text(f"{size}\n")
    (d / "coherency_line_size").write_text("64\n")
    (d / "shared_cpu_list").write_text(f"{cpus}\n")


def _write_cpu(root, name, indexes):
    cache = root / name / "cache"
    cache.mkdir(parents=True)
    for index, kwargs in indexes:
        _write_index(cache, index, **kwargs)


class TestReadMapTiers:
    def test_reads_l2_and_l3(self, tmp_path):
        _write_cpu(
            tmp_path, "cpu0", [(2, {"level": 2, "size": "512K"}), (3, {"level": 3, "size": "8M"})]
        )
        tiers = map_sizing.read_map_tiers(root=tmp_path)
        assert tiers.known
        assert tiers.l2_bytes == 512 * KIB
        assert tiers.l3_bytes == 8 * MIB

    def test_largest_per_level_across_cpus(self, tmp_path):
        _write_cpu(
            tmp_path, "cpu0", [(2, {"level": 2, "size": "256K"}), (3, {"level": 3, "size": "4M"})]
        )
        _write_cpu(
            tmp_path, "cpu1", [(2, {"level": 2, "size": "512K"}), (3, {"level": 3, "size": "8M"})]
        )
        tiers = map_sizing.read_map_tiers(root=tmp_path)
        assert (tiers.l2_bytes, tiers.l3_bytes) == (512 * KIB, 8 * MIB)

    def test_ignores_l1_and_instruction_caches(self, tmp_path):
        _write_cpu(
            tmp_path,
            "cpu0",
            [
                (0, {"level": 1, "kind": "Data", "size": "32K"}),
                (1, {"level": 1, "kind": "Instruction", "size": "32K"}),
                (2, {"level": 2, "size": "512K"}),
                (3, {"level": 3, "size": "8M"}),
            ],
        )
        tiers = map_sizing.read_map_tiers(root=tmp_path)
        assert (tiers.l2_bytes, tiers.l3_bytes) == (512 * KIB, 8 * MIB)

    def test_missing_sysfs_is_unknown(self, tmp_path):
        tiers = map_sizing.read_map_tiers(root=tmp_path / "absent")
        assert tiers.known is False
        assert tiers.l2_bytes == 0
        assert tiers.l3_bytes == 0


class TestSelectSize:
    def test_l2_when_the_ask_fits(self):
        tiers = _tiers(1 * MIB, 8 * MIB)  # L2 cap 131072, L3 cap 1M
        assert map_sizing.select_size(1000, tiers, cap=524288) == (1024, "L2")

    def test_l3_above_l2(self):
        tiers = _tiers(1 * MIB, 8 * MIB)
        assert map_sizing.select_size(200_000, tiers, cap=524288) == (262144, "L3")

    def test_never_dram_when_geometry_is_known(self):
        # Falsification: a 10M-entry ask on a 2 MiB-L3 host must clamp to
        # the L3 tier, not fall through to MAP_SIZE_MAX (524288).
        tiers = _tiers(512 * KIB, 2 * MIB)  # L3 cap 262144
        size, tier = map_sizing.select_size(10**7, tiers, cap=524288)
        assert (size, tier) == (262144, "L3-clamped")
        assert size <= tiers.l3_cap

    def test_default_max_binds_before_l3(self):
        tiers = _tiers(1 * MIB, 32 * MIB)  # L3 cap 4M, default cap 524288
        assert map_sizing.select_size(10**7, tiers, cap=524288) == (524288, "cap")

    def test_non_power_of_two_l3_rounds_down(self):
        tiers = _tiers(1 * MIB, 6 * MIB)  # L3/8 = 786432 -> 524288
        assert tiers.l3_cap == 524288
        assert map_sizing.select_size(10**7, tiers, cap=524288) == (524288, "L3-clamped")

    def test_unknown_geometry_uses_the_cap(self):
        assert map_sizing.select_size(10**7, _tiers(known=False), cap=524288) == (524288, "default")

    def test_floor_loses_to_a_lower_cap(self):
        tiers = _tiers(1 * MIB, 8 * MIB)
        assert map_sizing.select_size(100, tiers, cap=4096, floor=8192) == (4096, "cap")


class TestMapCap:
    def test_min_of_default_and_l3(self):
        cap = map_sizing.map_cap(_tiers(512 * KIB, 2 * MIB), default_max=524288, override=None)
        assert cap == 262144

    def test_default_below_l3_kept(self):
        cap = map_sizing.map_cap(_tiers(1 * MIB, 32 * MIB), default_max=524288, override=None)
        assert cap == 524288

    def test_explicit_below_l3_kept(self):
        cap = map_sizing.map_cap(_tiers(1 * MIB, 32 * MIB), default_max=524288, override=1048576)
        assert cap == 1048576

    def test_explicit_above_l3_honored_with_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            cap = map_sizing.map_cap(_tiers(1 * MIB, 2 * MIB), default_max=524288, override=1048576)
        assert cap == 1048576
        assert "explicit override" in caplog.text

    def test_unknown_warns_and_uses_default(self, caplog):
        with caplog.at_level(logging.WARNING):
            cap = map_sizing.map_cap(_tiers(known=False), default_max=524288, override=None)
        assert cap == 524288
        assert "unreadable" in caplog.text


class TestEffectiveCap:
    def test_caps_at_l3_without_override(self, monkeypatch):
        monkeypatch.delenv("AFL_MAP_SIZE_MAX", raising=False)
        assert elf.effective_map_cap(_tiers(512 * KIB, 2 * MIB)) == 262144

    def test_honors_explicit_override(self, monkeypatch):
        monkeypatch.setenv("AFL_MAP_SIZE_MAX", "1048576")
        assert elf.effective_map_cap(_tiers(1 * MIB, 2 * MIB)) == 1048576


class TestRecommendedMapSizeTiers:
    def _tracker(self, n_edges, map_size):
        t = EdgeTracker(map_size=map_size)
        for i in range(n_edges):
            t._global_edge_hits[i] = 1
        return t

    def test_low_load_does_not_grow(self):
        t = self._tracker(500, 8192)
        assert t.recommended_map_size(geometry=_tiers(512 * KIB, 2 * MIB)) == 0

    def test_high_load_grows_within_l3(self):
        t = self._tracker(7000, 8192)
        assert t.recommended_map_size(geometry=_tiers(512 * KIB, 2 * MIB)) == 16384

    def test_drops_trigger_and_clamp(self):
        # Falsification: with 200k dropped edges the ask (400k edges) would
        # have asked for 524288 entries on the old code (cap MAP_SIZE_MAX),
        # but the host's L3 only holds 262144 entries, so the new cap clamps.
        t = self._tracker(500, 8192)
        size = t.recommended_map_size(dropped_edges=200_000, geometry=_tiers(512 * KIB, 2 * MIB))
        assert size == 262144
        assert size < 524288

    def test_never_recommends_smaller(self):
        t = self._tracker(100, 524288)
        assert t.recommended_map_size(dropped_edges=10**6, geometry=_tiers(1 * MIB, 32 * MIB)) == 0

    def test_real_geometry_matches_old_formula(self):
        """Behavior preservation: with the default cap, the picker is the
        old next_pow2(needed) formula. Skipped where the L3 tier is below
        MAP_SIZE_MAX; the injected-geometry tests cover the clamp there."""
        from fuzzer_tool.core.elf import MAP_SIZE_DEFAULT, _map_size_max

        if elf.effective_map_cap() != _map_size_max():
            pytest.skip("L3 tier below MAP_SIZE_MAX; clamp covered above")

        def old(n, size, dropped):
            if not dropped and (n < 100 or n / size < 0.7):
                return 0
            needed = (n + dropped) * 2
            rec = 1 << (needed - 1).bit_length()
            return max(MAP_SIZE_DEFAULT, min(_map_size_max(), rec))

        for n, dropped in [(500, 0), (1000, 0), (7000, 0), (30_000, 0), (5000, 20_000)]:
            t = self._tracker(n, 8192)
            assert t.recommended_map_size(dropped_edges=dropped) == old(n, 8192, dropped)


class _HugeProfile:
    text_size = 10_000_000
    total_branches = 5_000_000


class TestEstimateClamp:
    def test_estimate_clamped_to_small_l3(self):
        est = elf.estimate_map_size_detail(
            "/bin/true",
            _HugeProfile(),
            geometry=_tiers(512 * KIB, 2 * MIB),
        )
        assert est.entries == 262144
        assert est.capped

    def test_estimate_untouched_when_it_fits(self):
        est = elf.estimate_map_size_detail(
            "/bin/true",
            geometry=_tiers(1 * MIB, 512 * MIB),
        )
        assert est.entries == elf.estimate_map_size("/bin/true")

    def test_estimate_never_above_effective_cap(self):
        assert elf.estimate_map_size("/bin/true") <= elf.effective_map_cap()
