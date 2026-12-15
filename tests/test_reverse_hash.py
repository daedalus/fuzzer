"""Tests for the reverse_hash operator (core/mutations/reverse_hash.py)."""

from __future__ import annotations

import hashlib
import struct

import pytest

from fuzzer_tool.core.mutations.reverse_hash import (
    DIRECT_WORDS,
    MAX_MESSAGE_LEN,
    K,
    _round_forward,
    _state_before_round,
    reverse_hash,
    solve_round_word,
)
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine


def _sample(n: int) -> bytes:
    return bytes((i * 7 + 3) % 256 for i in range(n))


def _seed(msg: bytes) -> bytes:
    """A valid seed: msg followed by SHA-256(msg)."""
    return msg + hashlib.sha256(msg).digest()


def _block_from_msg(msg: bytes) -> bytes:
    from fuzzer_tool.core.mutations.hash_len_ext import md_pad

    return msg + md_pad("sha256", len(msg))


class TestSolveRoundWord:
    @pytest.mark.parametrize("round_index", range(DIRECT_WORDS))
    @pytest.mark.parametrize("n", [0, 1, 32, 55])
    def test_round_trip(self, round_index, n):
        """Solving for round t's word, then replaying forward, hits the target exactly."""
        block = _block_from_msg(_sample(n))
        target = 0xC0FFEE42
        new_word = solve_round_word(block, round_index, target)
        state = _state_before_round(block, round_index)
        new_state = _round_forward(state, new_word, K[round_index])
        assert new_state[0] == target

    def test_falsification_wrong_word_misses(self):
        """A word one off from the solved value must NOT hit the target (oracle can fail)."""
        block = _block_from_msg(_sample(10))
        target = 0xDEADBEEF
        new_word = solve_round_word(block, 3, target)
        state = _state_before_round(block, 3)
        assert _round_forward(state, new_word, K[3])[0] == target
        assert _round_forward(state, (new_word + 1) & 0xFFFFFFFF, K[3])[0] != target

    def test_ignores_blocks_own_word_at_round_index(self):
        """block's existing w[round_index] must not affect the solved value."""
        msg = _sample(20)
        block_a = _block_from_msg(msg)
        offset = 4 * 5  # round_index=5's own slot -- must be ignored, unlike w[0..4]
        block_b = block_a[:offset] + (0x11223344).to_bytes(4, "big") + block_a[offset + 4 :]
        assert block_a[offset : offset + 4] != block_b[offset : offset + 4]
        assert solve_round_word(block_a, 5, 0x12345678) == solve_round_word(block_b, 5, 0x12345678)

    def test_adversarial_round_index_out_of_range(self):
        block = _block_from_msg(_sample(10))
        with pytest.raises(ValueError):
            solve_round_word(block, DIRECT_WORDS, 0)
        with pytest.raises(ValueError):
            solve_round_word(block, -1, 0)


class TestReverseHash:
    def test_rewrites_word_and_fixes_digest(self):
        data = _seed(_sample(40))
        target = 0xA1B2C3D4
        out = reverse_hash(data, round_index=2, target_word=target)
        assert out is not None
        new_msg, new_digest = out[:-32], out[-32:]
        assert new_digest == hashlib.sha256(new_msg).digest()
        block = _block_from_msg(new_msg)
        state = _state_before_round(block, 2)
        w = struct.unpack(">16I", block)
        assert _round_forward(state, w[2], K[2])[0] == target

    def test_falsification_output_message_changed(self):
        """The operator must actually change the targeted word, not return the seed unmodified."""
        data = _seed(_sample(40))
        out = reverse_hash(data, round_index=1, target_word=0x99999999)
        assert out is not None
        assert out[:-32] != data[:-32]

    def test_only_targeted_word_changes(self):
        msg = _sample(40)
        data = _seed(msg)
        out = reverse_hash(data, round_index=3, target_word=0x01020304)
        new_msg = out[:-32]
        offset = 4 * 3
        assert new_msg[:offset] == msg[:offset]
        assert new_msg[offset + 4 :] == msg[offset + 4 :]

    def test_boundary_highest_reachable_round_is_12(self):
        """round_index*4+4 <= 55 (MAX_MESSAGE_LEN) caps the reachable round at 12;
        13..15 are structurally unreachable under the single-block scope, not a bug."""
        assert reverse_hash(_seed(_sample(52)), round_index=12, target_word=0) is not None
        assert reverse_hash(_seed(_sample(55)), round_index=13, target_word=0) is None
        assert reverse_hash(_seed(_sample(55)), round_index=15, target_word=0) is None

    def test_adversarial_message_too_short_for_round(self):
        assert reverse_hash(_seed(_sample(10)), round_index=5, target_word=0) is None

    def test_adversarial_message_too_long_for_one_block(self):
        assert reverse_hash(_seed(_sample(56)), round_index=0, target_word=0) is None
        assert reverse_hash(_seed(_sample(MAX_MESSAGE_LEN + 1)), round_index=0, target_word=0) is None

    def test_adversarial_round_index_out_of_range_declines(self):
        assert reverse_hash(_seed(_sample(40)), round_index=16, target_word=0) is None
        assert reverse_hash(_seed(_sample(40)), round_index=-1, target_word=0) is None

    def test_adversarial_digest_not_trailing_declines(self):
        data = _seed(_sample(40)) + b"\x00\x00"  # trailing junk after the digest
        assert reverse_hash(data, round_index=0, target_word=0, digest_at=40) is None

    def test_adversarial_short_input_declines(self):
        assert reverse_hash(b"\x00" * 10, round_index=0, target_word=0) is None


class _MockFuzzer:
    def __init__(self, round_index=0, target_word=None, digest_at=None):
        self.dictionary = []
        self.markov_trained = False
        self.mc = None
        self.mc_cem = False
        self.grammar = None
        self._cmplog = None
        self.enable_regex_bomb = False
        self.enable_x86_mutator = False
        self.enable_arm_mutator = False
        self.seed_meta = {}
        self.corpus = []
        self.max_len = 4096
        self.rhx_round = round_index
        self.rhx_target_word = target_word
        self.rhx_digest_at = digest_at
        self._op_declines = {}


class TestWiring:
    def test_registered_format(self):
        assert "reverse_hash" in REGISTRY.names()
        assert REGISTRY.category_of("reverse_hash") == "format"

    def test_available_only_with_target_word(self):
        data = _seed(_sample(40))
        assert "reverse_hash" not in REGISTRY.available(_MockFuzzer(), data)
        assert "reverse_hash" in REGISTRY.available(_MockFuzzer(target_word=0x1), data)

    def test_dispatch_applies(self):
        fuzzer = _MockFuzzer(round_index=4, target_word=0x1234ABCD)
        fuzzer._rng = RandPool(seed=5)
        dispatch = REGISTRY.dispatch(OperatorEngine(fuzzer))
        data = _seed(_sample(40))
        out = dispatch["reverse_hash"](bytearray(data), 0, data)
        assert out is not None
        assert bytes(out[-32:]) == hashlib.sha256(bytes(out[:-32])).digest()

    def test_dispatch_declines_unconfigured(self):
        fuzzer = _MockFuzzer()
        fuzzer._rng = RandPool(seed=5)
        eng = OperatorEngine(fuzzer)
        buf = bytearray(b"x" * 40)
        eng._op_reverse_hash(buf, 0, bytes(buf))
        assert bytes(buf) == b"x" * 40
        assert fuzzer._op_declines == {"reverse_hash": 1}

    def test_dispatch_declines_short_input(self):
        fuzzer = _MockFuzzer(round_index=10, target_word=0x1)
        fuzzer._rng = RandPool(seed=5)
        eng = OperatorEngine(fuzzer)
        buf = bytearray(b"tiny")
        eng._op_reverse_hash(buf, 0, bytes(buf))
        assert bytes(buf) == b"tiny"
        assert fuzzer._op_declines == {"reverse_hash": 1}


class TestFuzzerPlumbing:
    def test_flags_reach_operator_engine(self, tmp_path):
        from unittest.mock import patch

        from fuzzer_tool.services.fuzzer import Fuzzer

        with patch("os.access", return_value=True):
            f = Fuzzer(
                target="/bin/true",
                corpus_dir=str(tmp_path / "corpus"),
                crashes_dir=str(tmp_path / "crashes"),
                max_len=4096,
                timeout=1,
                rhx_round=2,
                rhx_target_word=0xFEEDFACE,
            )
        assert (f.rhx_round, f.rhx_target_word, f.rhx_digest_at) == (2, 0xFEEDFACE, None)
        data = _seed(_sample(40))
        out = OperatorEngine(f)._op_reverse_hash(bytearray(data), 0, data)
        assert bytes(out[-32:]) == hashlib.sha256(bytes(out[:-32])).digest()
        assert "reverse_hash" in REGISTRY.available(f, data)

    def test_default_is_off(self, tmp_path):
        from unittest.mock import patch

        from fuzzer_tool.services.fuzzer import Fuzzer

        with patch("os.access", return_value=True):
            f = Fuzzer(
                target="/bin/true",
                corpus_dir=str(tmp_path / "corpus"),
                crashes_dir=str(tmp_path / "crashes"),
                max_len=4096,
                timeout=1,
            )
        assert f.rhx_target_word is None
        assert "reverse_hash" not in REGISTRY.available(f, _seed(_sample(40)))
