"""Tests for core/cmplog.py — comparison logging collector."""

from unittest.mock import patch

from fuzzer_tool.core.cmplog import CmplogCollector


class TestCmplogCollector:
    def test_init(self):
        c = CmplogCollector()
        assert c.log_path is None
        assert c.tokens == []
        assert c._shim_path is None

    def test_collect_tokens_no_log(self):
        c = CmplogCollector()
        assert c.collect_tokens() == []

    def test_collect_tokens_with_file(self, tmp_path):
        c = CmplogCollector()
        log_file = tmp_path / "test.cmplog"
        log_file.write_text("CMP 48656c6c6f 576f726c64\nCMP 4142 4344\nOTHER line\n\n")
        c.log_path = str(log_file)
        tokens = c.collect_tokens()
        assert len(tokens) == 4  # Hello, World, AB, CD
        assert b"Hello" in tokens
        assert b"World" in tokens

    def test_collect_tokens_dedup(self, tmp_path):
        c = CmplogCollector()
        log_file = tmp_path / "test.cmplog"
        log_file.write_text("CMP 4142 4344\n")
        c.log_path = str(log_file)
        tokens1 = c.collect_tokens()
        assert len(tokens1) == 2  # AB, CD

        log_file.write_text("CMP 4142 4546\n")
        c.log_path = str(log_file)
        tokens2 = c.collect_tokens()
        assert len(tokens2) == 1  # only EF is new

    def test_collect_tokens_clears_log(self, tmp_path):
        c = CmplogCollector()
        log_file = tmp_path / "test.cmplog"
        log_file.write_text("CMP 4142 4344\n")
        c.log_path = str(log_file)
        c.collect_tokens()
        assert log_file.exists()  # file kept (truncated, not deleted)
        assert log_file.read_text() == ""  # content cleared

    def test_collect_tokens_corrupt_hex(self, tmp_path):
        c = CmplogCollector()
        log_file = tmp_path / "test.cmplog"
        log_file.write_text("CMP ZZZZ 4344\nCMP 4142 4344\n")
        c.log_path = str(log_file)
        tokens = c.collect_tokens()
        assert len(tokens) == 2  # CD, AB from second line; ZZZZ line skipped

    def test_collect_tokens_short_line(self, tmp_path):
        c = CmplogCollector()
        log_file = tmp_path / "test.cmplog"
        log_file.write_text("CMP only_one\n")
        c.log_path = str(log_file)
        tokens = c.collect_tokens()
        assert tokens == []

    def test_collect_tokens_os_error(self, tmp_path):
        c = CmplogCollector()
        c.log_path = "/nonexistent/path.cmplog"
        tokens = c.collect_tokens()
        assert tokens == []

    def test_get_tokens(self):
        c = CmplogCollector()
        c.tokens = [b"AB", b"CD"]
        assert c.get_tokens() == [b"AB", b"CD"]

    def test_stop_removes_log(self, tmp_path):
        c = CmplogCollector()
        log_file = tmp_path / "test.cmplog"
        log_file.write_text("data")
        c.log_path = str(log_file)
        c.stop()
        assert not log_file.exists()
        assert c.log_path is None

    def test_stop_no_log(self):
        c = CmplogCollector()
        c.stop()  # no-op

    def test_setup_env_no_shim(self):
        c = CmplogCollector()
        env = {"PATH": "/usr/bin"}
        result = c.setup_env(env)
        assert result == env  # unmodified

    def test_setup_env_with_shim(self, tmp_path):
        c = CmplogCollector()
        c._shim_path = "/tmp/fake_shim.so"
        env = {"PATH": "/usr/bin"}
        result = c.setup_env(env)
        assert "_CMPLOG_OUT" in result
        assert "LD_PRELOAD" in result
        assert "fake_shim" in result["LD_PRELOAD"]
        assert c.log_path is not None

    def test_setup_env_prepend_ld_preload(self, tmp_path):
        c = CmplogCollector()
        c._shim_path = "/tmp/fake_shim.so"
        env = {"LD_PRELOAD": "/existing/lib.so"}
        result = c.setup_env(env)
        assert result["LD_PRELOAD"] == "/tmp/fake_shim.so:/existing/lib.so"

    def test_start_no_shim_source(self):
        c = CmplogCollector()
        with patch(
            "fuzzer_tool.adapters.shim_factory._find_compiler", side_effect=Exception("no compiler")
        ):
            result = c.start()
        # If shim already cached, this returns True regardless
        if c._shim_path:
            assert result is True
        else:
            assert result is False


class TestHashDetection:
    def test_hash_candidates_initially_empty(self):
        c = CmplogCollector()
        assert c.hash_candidates == set()

    def test_detect_short_pairs_not_flagged(self):
        c = CmplogCollector()
        n = c.detect_hash_candidates([(b"ab", b"cd")])
        assert n == 0  # too short (< _HASH_MIN_BYTES = 8)

    def test_detect_long_matching_pair_not_flagged(self):
        c = CmplogCollector()
        pair = (b"\x01\x02\x03\x04\x05\x06\x07\x08", b"\x01\x02\x03\x04\x05\x06\x07\x08")
        n = c.detect_hash_candidates([pair])
        assert n == 0  # exact match — not hash-like

    def test_detect_hash_like_pair(self):
        c = CmplogCollector()
        # 8 bytes, only 1 matching position — looks like a hash
        pair = (b"\x01\x02\x03\x04\x05\x06\x07\x08", b"\x01\xff\xfe\xfd\xfc\xfb\xfa\xf9")
        n = c.detect_hash_candidates([pair])
        assert n == 1
        assert pair in c.hash_candidates

    def test_is_hash_candidate(self):
        c = CmplogCollector()
        pair = (b"\x01\x02\x03\x04\x05\x06\x07\x08", b"\x01\xff\xfe\xfd\xfc\xfb\xfa\xf9")
        c.detect_hash_candidates([pair])
        assert c.is_hash_candidate(*pair)
        assert not c.is_hash_candidate(b"ab", b"cd")

    def test_hash_detection_integration(self, tmp_path):
        c = CmplogCollector()
        # Two 8-byte values that look hash-like (very few matching bytes)
        log_file = tmp_path / "hash.cmplog"
        hex_a = "0102030405060708"
        hex_b = "01fffefdfcfbfaf9"
        log_file.write_text(f"CMP {hex_a} {hex_b}\n")
        c.log_path = str(log_file)
        c.collect_tokens()
        assert len(c.hash_candidates) >= 1


class TestMultiRunCollection:
    def test_pair_occurrence_initially_empty(self):
        c = CmplogCollector()
        assert c._pair_occurrence == {}

    def test_collect_tokens_tracks_occurrence(self, tmp_path):
        c = CmplogCollector()
        log_file = tmp_path / "run.cmplog"
        log_file.write_text("CMP 4142 4344\n")
        c.log_path = str(log_file)
        c.collect_tokens()
        assert c._pair_occurrence.get((b"AB", b"CD")) == 1

    def test_high_confidence_pairs(self, tmp_path):
        c = CmplogCollector()
        # Both maps, because the collector only ever increments an occurrence
        # for a pair it holds. Seeding _pair_occurrence alone builds a state
        # no run can reach, and the accessor iterates the pairs held rather
        # than the occurrence map -- so this used to assert against a
        # combination that only existed in this test.
        for pair, seen in (((b"AB", b"CD"), 3), ((b"EF", b"GH"), 1)):
            c._pair_set.add(pair)
            c.pairs.append(pair)
            c._pair_occurrence[pair] = seen
        high = c.high_confidence_pairs(min_occurrences=2)
        assert (b"AB", b"CD") in high
        assert (b"EF", b"GH") not in high

    def test_pair_confidence(self):
        c = CmplogCollector()
        assert c.pair_confidence(b"AB", b"CD") == 0
        c._pair_occurrence[(b"AB", b"CD")] = 5
        assert c.pair_confidence(b"AB", b"CD") == 5


class TestCmplogSizeCap:
    """The size cap must bound disk *and* leave the log path alone.

    The first implementation created a fresh file per rotation and repointed
    _CMPLOG_OUT at it. That left the superseded file on disk (unbounded growth
    across rotations, inside corpus_dir once the workdir moved there) and could
    not reach a target already exec'd with the old environment — a forkserver
    child kept filling the retired file while the collector read an empty one.
    """

    def _oversized(self, tmp_path, name="run.cmplog"):
        from fuzzer_tool.core.cmplog import CMPLOG_FILE_MAX_BYTES, CmplogCollector

        log_file = tmp_path / name
        with open(log_file, "wb") as f:
            f.truncate(CMPLOG_FILE_MAX_BYTES + 1)
        c = CmplogCollector(workdir=str(tmp_path))
        c.log_path = str(log_file)
        return c, log_file

    def test_oversized_log_is_truncated_in_place(self, tmp_path):
        c, log_file = self._oversized(tmp_path)
        c.reset_log()
        assert c.log_path == str(log_file), "log path must not change on hard reset"
        assert log_file.stat().st_size == 0
        assert c._read_offset == 0

    def test_hard_reset_creates_no_additional_files(self, tmp_path):
        c, log_file = self._oversized(tmp_path)
        before = {p.name for p in tmp_path.iterdir()}
        c.reset_log()
        assert {p.name for p in tmp_path.iterdir()} == before, (
            "rotation must not leave a superseded file behind"
        )

    def test_hard_reset_does_not_repoint_cmplog_out(self, tmp_path):
        import os

        c, log_file = self._oversized(tmp_path)
        os.environ["_CMPLOG_OUT"] = str(log_file)
        try:
            c.reset_log()
            # An exec'd child's environ is fixed at exec time, so a changed
            # value here would be invisible to it and desync writer from reader.
            assert os.environ["_CMPLOG_OUT"] == str(log_file)
        finally:
            os.environ.pop("_CMPLOG_OUT", None)

    def test_under_cap_still_truncates_normally(self, tmp_path):
        from fuzzer_tool.core.cmplog import CmplogCollector

        log_file = tmp_path / "small.cmplog"
        log_file.write_text("CMP 4142 4344\n")
        c = CmplogCollector(workdir=str(tmp_path))
        c.log_path = str(log_file)
        c.reset_log()
        assert log_file.stat().st_size == 0
        assert c.log_path == str(log_file)

    def test_collect_tokens_caps_an_oversized_log(self, tmp_path):
        c, log_file = self._oversized(tmp_path)
        c.collect_tokens()
        assert log_file.stat().st_size == 0
        assert c.log_path == str(log_file)


class TestAffineModPairIsNotHashFlagged:
    """--affine-mod's compare ``(a*x+b) % m == t`` in 64 bits logs the pair (v, t).

    v < m and t are both small, so their 8-byte forms share their high zero bytes:
    far more than ``_HASH_MAX_MATCH_BYTES`` matching positions. The hash-like
    filter must keep it, or the encoders and --affine-mod never see it.
    """

    def test_small_modulus_pair_is_kept(self):
        c = CmplogCollector()
        pairs = []
        for v in (0, 1, 7, 499, 1008):
            pairs.append((v.to_bytes(8, "little"), (500).to_bytes(8, "little")))
            pairs.append((v.to_bytes(8, "big"), (500).to_bytes(8, "big")))
        assert c.detect_hash_candidates(pairs) == 0

    def test_a_real_64_bit_digest_pair_is_still_flagged(self):
        c = CmplogCollector()
        a = bytes.fromhex("0123456789abcdef")
        b = bytes.fromhex("fedcba9876543210")
        assert c.detect_hash_candidates([(a, b)]) == 1


# ── Probe drains ──────────────────────────────────────────────────────


def _lines(pairs):
    return [f"CMP {a.hex()} {b.hex()} 0 {len(a)}" for a, b in pairs]


def _pairs(prefix, n, start=0):
    return [(b"%s%05d" % (prefix, i), b"x%05d" % i) for i in range(start, start + n)]


class TestProbeDrain:
    """``Fuzzer._i2s_probe`` drains with ``probe=True``: it reports the batch
    but must not drive pool state (eviction, occurrence, redqueen queue)."""

    @staticmethod
    def _pool_state(c):
        return (
            list(c.pairs),
            list(c.tokens),
            dict(c._pair_cmp),
            dict(c._pair_occurrence),
            set(c.hash_candidates),
            list(c._pending_redqueen),
            c.evicted_pair_count,
            c.evicted_token_count,
        )

    def test_regression_probe_leaves_pool_untouched(self):
        """Falsification: 20 new pairs at a cap of 8 evict nothing."""
        c = CmplogCollector(max_pairs=8, max_tokens=8)
        c._parse_lines(_lines(_pairs(b"P", 8)))
        before = self._pool_state(c)

        tokens = c._parse_lines(_lines(_pairs(b"Q", 20)), probe=True)

        assert self._pool_state(c) == before
        assert tokens, "the dictionary still learns from a probe"
        assert len(c.last_pairs) == 20, "the probe's pairs are still reported"

    def test_control_collect_changes_the_pool(self):
        """Control: the same batch without probe does update and evict."""
        c = CmplogCollector(max_pairs=8, max_tokens=8)
        c._parse_lines(_lines(_pairs(b"P", 8)))
        before = self._pool_state(c)

        c._parse_lines(_lines(_pairs(b"Q", 20)))

        assert self._pool_state(c) != before
        assert c.evicted_pair_count > 0

    def test_probe_pairs_are_reconciled_by_the_next_collect(self):
        """Adversarial: skipping the pool loses nothing -- the next real
        collect ingests the same lines."""
        c = CmplogCollector(max_pairs=64, max_tokens=1024)
        c._parse_lines(_lines(_pairs(b"Q", 10)), probe=True)
        assert not any(a.startswith(b"Q") for a, _ in c.pairs)

        c._parse_lines(_lines(_pairs(b"Q", 10)))

        assert sum(a.startswith(b"Q") for a, _ in c.pairs) == 10
