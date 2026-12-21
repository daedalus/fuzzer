"""Generate seed inputs for the ECDSA nonce oracle target.

Each seed is ``[mode][x][e][r][s][k]`` (32-byte big-endian fields), the layout
documented in ``targets/ecdsa_nonce_oracle.c``. The set covers every mode
alone and together, plus the scalar boundaries the oracle treats specially
(0, 1, n/2, n-1, n), a valid signature in low-s and high-s form (random
mutation will not find one, and mode 0x01 needs it to see an accept) and a
short input.

Usage::

    python tools/corpus_ecdsa.py [--out DIR]

Seeds land in ``DIR/seeds``; the default DIR is ``~/fuzzing/corpus_ecdsa``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141

# x-coordinate of the generator: the r of a signature with nonce 1.
SECP_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798


def _be(value: int) -> bytes:
    return value.to_bytes(32, "big")


def _case(mode: int, x: int, e: int, r: int, s: int, k: int) -> bytes:
    return bytes([mode]) + _be(x) + _be(e) + _be(r) + _be(s) + _be(k)


def seeds() -> dict[str, bytes]:
    """Named seed inputs, deterministic."""
    n = SECP_N
    valid_s = 2 + SECP_GX  # x = 1, e = 2, k = 1: s = e + r
    return {
        "all_modes": _case(7, 1, 2, 3, 4, 5),
        "recover_only": _case(1, 1, 2, 3, 4, 5),
        "signer_only": _case(2, 1, 2, 3, 4, 5),
        "synth_only": _case(4, 1, 2, 3, 4, 5),
        "k_one": _case(4, 1, 2, 3, 4, 1),
        "k_half_n": _case(4, 1, 2, 3, 4, n // 2),
        "k_n_minus_1": _case(4, 1, 2, 3, 4, n - 1),
        "r_zero": _case(1, 1, 2, 0, 4, 5),
        "s_zero": _case(1, 1, 2, 3, 0, 5),
        "e_zero": _case(7, 1, 0, 3, 4, 5),
        "e_n_minus_1": _case(7, 1, n - 1, 3, 4, 5),
        "key_n_minus_1": _case(7, n - 1, 2, 3, 4, 5),
        "valid_sig": _case(1, 1, 2, SECP_GX, valid_s, 5),
        "valid_sig_high_s": _case(1, 1, 2, SECP_GX, n - valid_s, 5),
        "short_input": b"\x07\x01",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate ECDSA nonce oracle seeds")
    parser.add_argument("--out", type=Path, default=Path.home() / "fuzzing" / "corpus_ecdsa")
    args = parser.parse_args(argv)

    seed_dir = args.out / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    for name, data in seeds().items():
        (seed_dir / f"{name}.bin").write_bytes(data)
    print(f"wrote {len(seeds())} seeds to {seed_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
