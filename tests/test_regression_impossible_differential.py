"""Impossible differential cryptanalysis lab (``core/impossible_diff.py``).

The toy cipher is a 16-bit SPN: 4 nibbles, the PRESENT 4-bit S-box, cyclic
binary diffusion ``y_i = x_i ^ x_{i+1} ^ x_{i+2}`` and round key
``rotl4(master, r)`` XORed after the mix.

Search correctness is double-checked by an independent oracle: exhaustive
encryption over all 2**16 plaintexts (``find_witness``) never uses the
difference-set propagation code.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from fuzzer_tool.core.impossible_diff import (
    DEFAULT_MAX_DIFFS,
    TOY_BLOCK_SIZE,
    TOY_ROUNDS,
    TOY_SBOX,
    AttackFailed,
    DifferenceSetOverflow,
    ImpossibleDifferential,
    attack_key,
    backward_diffs,
    build_codebook,
    ddt_support,
    decrypt_block,
    encrypt_block,
    find_witness,
    forward_diffs,
    inv_mix_words,
    invert_sbox,
    join_words,
    mix_words,
    rotr_nibbles,
    round_keys,
    search_impossible,
    split_words,
)

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "impossible_diff.py"


# ---- primitive layer ----


def test_mix_inverse_over_every_state():
    for value in range(TOY_BLOCK_SIZE):
        words = split_words(value)
        assert join_words(words) == value
        assert inv_mix_words(mix_words(words)) == words


def test_toy_sbox_is_a_permutation():
    assert sorted(TOY_SBOX) == list(range(16))
    inv = invert_sbox(TOY_SBOX)
    for value in range(16):
        assert inv[TOY_SBOX[value]] == value


def test_ddt_support_matches_brute_force():
    support = ddt_support(TOY_SBOX)
    assert support[0] == 1  # zero in -> zero out
    for delta in range(1, 16):
        expected = 0
        seen = set()
        for x in range(16):
            out = TOY_SBOX[x] ^ TOY_SBOX[x ^ delta]
            seen.add(out)
        for out in seen:
            expected |= 1 << out
        assert support[delta] == expected
        # A bijection never maps a nonzero difference to zero.
        assert not (support[delta] & 1)


def test_encrypt_decrypt_roundtrip():
    for key in (0x0000, 0x1234, 0xA5C3, 0xFFFF):
        for value in range(0, TOY_BLOCK_SIZE, 257):
            assert decrypt_block(encrypt_block(value, key), key) == value


# ---- difference-set search ----


def test_search_finds_known_two_round_ids():
    ids = search_impossible(rounds=2)

    assert len(ids) >= 100
    assert any(i.alpha == 0x0001 and i.beta == 0x0001 for i in ids)
    for item in ids:
        assert isinstance(item, ImpossibleDifferential)
        assert item.rounds == 2
        assert item.forward_size >= 1 and item.backward_size >= 1
        fwd = forward_diffs({item.alpha}, item.r1)
        bwd = backward_diffs({item.beta}, item.r2)
        assert fwd.isdisjoint(bwd)


def test_search_is_verified_exhaustively_on_two_rounds():
    """Every plaintext pair with plaintext diff alpha is checked by encryption."""
    for key in (0x0000, 0x1234, 0xFFFF):
        for alpha, beta in ((0x0001, 0x0001), (0x0002, 0x0001), (0x8000, 0x1000)):
            assert (
                find_witness(
                    rounds=2,
                    master_key=key,
                    plaintext_diff=alpha,
                    alpha=alpha,
                    beta=beta,
                    r_before=0,
                    r_mid=2,
                )
                is None
            )


def test_attack_middle_differential_is_verified_exhaustively():
    """The 2-round middle identified for the 4-round key-recovery attack."""
    for key in (0x0000, 0x1234, 0xA5C3, 0xFFFF):
        for beta in (0x0001, 0x0010, 0x0100, 0x1000):
            assert (
                find_witness(
                    rounds=4,
                    master_key=key,
                    plaintext_diff=0x0001,
                    alpha=0x9909,
                    beta=beta,
                    r_before=1,
                    r_mid=2,
                )
                is None
            )


# ---- A/A control and falsification ----


def test_control_possible_differential_has_a_witness():
    """A reachable differential is found by the same exhaustive oracle."""
    reachable = forward_diffs({0x0001}, 1)
    beta = sorted(reachable)[0]
    witness = find_witness(
        rounds=1,
        master_key=0x1234,
        plaintext_diff=0x0001,
        alpha=0x0001,
        beta=beta,
        r_before=0,
        r_mid=1,
    )
    assert witness is not None
    p, p2 = witness
    assert p ^ p2 == 0x0001
    assert encrypt_block(p, 0x1234, 1) ^ encrypt_block(p2, 0x1234, 1) == beta
    assert search_impossible(rounds=1) == []


def test_falsification_wrong_round_count_has_a_witness():
    """A reachable middle difference must be reported by the exhaustive oracle."""
    beta = sorted(forward_diffs({0x9909}, 1))[0]
    assert (
        find_witness(
            rounds=1,
            master_key=0x1234,
            plaintext_diff=0x9909,
            alpha=0x9909,
            beta=beta,
            r_before=0,
            r_mid=1,
        )
        is not None
    )


def test_difference_set_cap_raises_instead_of_truncating():
    with pytest.raises(DifferenceSetOverflow):
        forward_diffs({0x0001}, 3, max_diffs=100)
    with pytest.raises(DifferenceSetOverflow):
        backward_diffs({0x0001}, 3, max_diffs=100)


# ---- attack ----


@pytest.mark.parametrize("key", [0x0000, 0x1234, 0xA5C3, 0xFFFF])
def test_attack_recovers_unique_master_key(key):
    codebook = build_codebook(key, TOY_ROUNDS)

    result = attack_key(codebook, TOY_ROUNDS)

    assert result.master_key == key
    assert result.round_key == round_keys(key, TOY_ROUNDS)[-1]
    assert result.master_key == rotr_nibbles(result.round_key, TOY_ROUNDS - 1)
    assert all(len(c) == 1 for c in result.candidates)
    assert result.pairs_checked > 0
    assert result.differentials > 0


def test_attack_rejects_codebook_from_wrong_round_model():
    codebook = build_codebook(0x1234, TOY_ROUNDS - 1)

    with pytest.raises(AttackFailed):
        attack_key(codebook, TOY_ROUNDS)


# ---- generic-shape guards ----


def test_find_witness_rejects_out_of_range_rounds():
    with pytest.raises(ValueError):
        find_witness(2, 0, 1, 1, 1, 1, 2)
    with pytest.raises(ValueError):
        find_witness(2, 0, 0, 1, 1, 0, 1)


def test_default_cap_is_large_enough_for_two_rounds():
    assert DEFAULT_MAX_DIFFS >= 1000
    assert TOY_BLOCK_SIZE == 1 << 16


# ---- CLI ----


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_cli_search():
    proc = _run_cli("search", "--rounds", "2", "--limit", "3")

    assert proc.returncode == 0, proc.stderr
    assert "alpha=0x" in proc.stdout
    assert "total=" in proc.stdout


def test_cli_verify():
    proc = _run_cli(
        "verify",
        "--rounds",
        "2",
        "--alpha",
        "0x0001",
        "--beta",
        "0x0001",
        "--key",
        "0x1234",
    )

    assert proc.returncode == 0, proc.stderr
    assert "no witness" in proc.stdout


def test_cli_verify_finds_witness_on_wrong_rounds():
    proc = _run_cli(
        "verify",
        "--rounds",
        "1",
        "--alpha",
        "0x0001",
        "--beta",
        "0x3303",
        "--key",
        "0x1234",
    )

    assert proc.returncode == 1
    assert "witness:" in proc.stdout


def test_cli_attack():
    proc = _run_cli("attack", "--key", "0x1234", "--rounds", "4")

    assert proc.returncode == 0, proc.stderr
    assert "recovered master key: 0x1234" in proc.stdout
