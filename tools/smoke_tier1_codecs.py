#!/usr/bin/env python3
"""Smoke-test the five new Tier-1 codec mutators without the full package.

Run from the repo root after the mutations/ files are on PYTHONPATH:

    PYTHONPATH=src python tools/smoke_tier1_codecs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuzzer_tool.core.rand_pool import RandPool  # type: ignore

# Minimal synthetic seeds
SEEDS = {
    "opus": bytes([0xFC, 0x00, 0x01, 0x02, 0x03, 0x04]),  # code=0 TOC + payload
    "vorbis": b"\x01vorbis\x00\x00\x00\x00\x02\x44\xac\x00\x00" + b"\x00" * 20,
    "vpx": b"DKIF\x00\x00\x20\x00VP80\x40\x01\x40\x01" + b"\x00" * 20
           + b"\x0c\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"  # frame hdr
           + b"\x00\x00\x00" + b"\x9d\x01\x2a" + b"\x00" * 8,  # VP8 keyframe-ish
    "ape": b"MAC \x96\x0f" + b"\x00" * 40,
    "wavpack": b"wvpk" + (32).to_bytes(4, "little") + b"\x04\x04" + b"\x00" * 30,
}


def main() -> int:
    from fuzzer_tool.core.mutations import opus, vorbis, vpx, ape, wavpack  # type: ignore

    modules = [
        ("opus_toc_mutate", opus, "opus"),
        ("vorbis_hdr_mutate", vorbis, "vorbis"),
        ("vpx_frame_mutate", vpx, "vpx"),
        ("ape_frame_mutate", ape, "ape"),
        ("wavpack_blk_mutate", wavpack, "wavpack"),
    ]

    failed = 0
    for name, mod, seed_key in modules:
        seed = SEEDS[seed_key]
        rng = RandPool(seed=42)
        sniff_fn = getattr(mod, f"sniff_{seed_key}")
        mutate_fn = getattr(mod, f"mutate_{seed_key}")

        if not sniff_fn(seed):
            print(f"[FAIL] {name}: sniffer rejected seed")
            failed += 1
            continue

        out = mutate_fn(seed, max_len=4096, rng=rng)
        if out is None:
            print(f"[FAIL] {name}: mutate returned None on valid seed")
            failed += 1
            continue
        if not isinstance(out, (bytes, bytearray)):
            print(f"[FAIL] {name}: mutate returned {type(out)}")
            failed += 1
            continue
        if len(out) > 4096:
            print(f"[FAIL] {name}: output longer than max_len")
            failed += 1
            continue

        # Run a few more random draws to exercise branches
        changed = out != seed
        for s in range(10):
            o = mutate_fn(seed, max_len=4096, rng=RandPool(seed=s))
            if o is not None and o != seed:
                changed = True
        if not changed:
            print(f"[WARN] {name}: no visible change across 11 seeds (may be ok for some ops)")
        print(f"[OK]   {name}: len_in={len(seed)} len_out={len(out)} changed={changed}")

    if failed:
        print(f"\n{failed} failure(s)")
        return 1
    print("\nAll five Tier-1 mutators smoke-tested OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
