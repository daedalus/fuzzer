#!/usr/bin/env python3
"""Impossible differential cryptanalysis lab (toy 16-bit SPN).

    python tools/impossible_diff.py search --rounds 2 --limit 10
    python tools/impossible_diff.py search --rounds 2 --reachable
    python tools/impossible_diff.py verify --rounds 2 --alpha 0x0001 --beta 0x0001
    python tools/impossible_diff.py verify --rounds 4 --r-before 1 --r-mid 2 \\
        --plaintext-diff 1 --alpha 0x9909 --beta 0x0010
    python tools/impossible_diff.py attack --key 0x1234 --rounds 4

``search`` runs exact miss-in-the-middle difference-set propagation (sound for
proving impossibility; capped, never truncating a set silently).
``verify`` exhaustively encrypts every plaintext under the toy cipher and
searches for a violating pair with an independent oracle.
``attack`` builds the full chosen-plaintext codebook and recovers the master
key by eliminating candidate nibbles of ``InvMix(last_round_key)``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fuzzer_tool.core.impossible_diff import (  # noqa: E402
    DEFAULT_MAX_DIFFS,
    TOY_ROUNDS,
    AttackFailed,
    attack_key,
    build_codebook,
    find_witness,
    forward_diffs,
    search_impossible,
    single_word_diffs,
)


def _int(value: str) -> int:
    return int(value, 0)


def _search(args: argparse.Namespace) -> int:
    alphas = None
    if args.alpha:
        alphas = tuple(args.alpha)
    elif args.reachable:
        reachable: set[int] = set()
        for gamma in single_word_diffs():
            reachable.update(forward_diffs({gamma}, 1))
        alphas = tuple(sorted(reachable))
    betas = tuple(args.beta) if args.beta else None

    found = search_impossible(
        rounds=args.rounds,
        alphas=alphas,
        betas=betas,
        max_diffs=args.max_diffs,
    )
    for item in found[: args.limit]:
        print(
            f"alpha=0x{item.alpha:04x} beta=0x{item.beta:04x} "
            f"rounds={item.rounds} r1={item.r1} r2={item.r2} "
            f"|F|={item.forward_size} |B|={item.backward_size}"
        )
    print(f"total={len(found)}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    r_mid = args.r_mid if args.r_mid is not None else args.rounds - args.r_before
    plaintext_diff = args.plaintext_diff if args.plaintext_diff is not None else args.alpha
    witness = find_witness(
        rounds=args.rounds,
        master_key=args.key,
        plaintext_diff=plaintext_diff,
        alpha=args.alpha,
        beta=args.beta,
        r_before=args.r_before,
        r_mid=r_mid,
    )
    if witness is None:
        print(
            f"no witness: alpha=0x{args.alpha:04x} -> beta=0x{args.beta:04x} "
            f"is impossible over r_mid={r_mid} rounds "
            f"(key=0x{args.key:04x}, plaintext_diff=0x{plaintext_diff:04x})"
        )
        return 0
    p, p2 = witness
    print(f"witness: P=0x{p:04x} P'=0x{p2:04x} -> beta=0x{args.beta:04x}")
    return 1


def _attack(args: argparse.Namespace) -> int:
    codebook = build_codebook(args.key, args.rounds)
    try:
        result = attack_key(codebook, args.rounds)
    except AttackFailed as exc:
        print(f"attack failed: {exc}", file=sys.stderr)
        return 1
    print(f"candidates: {result.candidates}")
    print(f"recovered round key: 0x{result.round_key:04x}")
    print(f"recovered master key: 0x{result.master_key:04x}")
    print(f"pairs checked: {result.pairs_checked}")
    print(f"differentials: {result.differentials}")
    return 0 if result.master_key == args.key else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    search = sub.add_parser("search", help="search for impossible differentials")
    search.add_argument("--rounds", type=int, default=2, help="rounds covered (default: 2)")
    search.add_argument(
        "--reachable",
        action="store_true",
        help="expand alpha candidates by one forward round from single-active diffs",
    )
    search.add_argument(
        "--alpha", type=_int, nargs="*", help="alpha candidates (default: single word)"
    )
    search.add_argument(
        "--beta", type=_int, nargs="*", help="beta candidates (default: single word)"
    )
    search.add_argument("--max-diffs", type=int, default=DEFAULT_MAX_DIFFS)
    search.add_argument("--limit", type=int, default=10, help="printed results")
    search.set_defaults(func=_search)

    verify = sub.add_parser("verify", help="exhaustively search for a witness pair")
    verify.add_argument("--rounds", type=int, default=2, help="total cipher rounds")
    verify.add_argument(
        "--r-before", type=int, default=0, help="rounds before the middle differential"
    )
    verify.add_argument(
        "--r-mid",
        type=int,
        default=None,
        help="rounds covered by the middle differential (default: rounds - r-before)",
    )
    verify.add_argument("--key", type=_int, default=0x1234)
    verify.add_argument(
        "--plaintext-diff",
        type=_int,
        default=None,
        help="chosen plaintext difference (default: alpha)",
    )
    verify.add_argument("--alpha", type=_int, required=True)
    verify.add_argument("--beta", type=_int, required=True)
    verify.set_defaults(func=_verify)

    attack = sub.add_parser("attack", help="recover the key from a full codebook")
    attack.add_argument("--key", type=_int, default=0x1234, help="oracle key for the codebook")
    attack.add_argument("--rounds", type=int, default=TOY_ROUNDS)
    attack.set_defaults(func=_attack)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
