# Tier-1 codec mutators — implementation (2026-12-05)

Implements the remaining Tier-1 items from
`handover_codec_mutator_gaps_2026-11-19.md`.

## Status

| ID | Op | Module | Sniff | Notes |
|----|----|--------|-------|-------|
| C1 | `vorbis_hdr_mutate` | `mutations/vorbis.py` | `sniff_vorbis` | Identification + setup fields |
| C2 | `opus_toc_mutate`   | `mutations/opus.py`   | `sniff_opus`   | TOC / code / frame-count / lengths |
| C3 | `vpx_frame_mutate`  | `mutations/vpx.py`    | `sniff_vpx`    | VP8 tag + dims, VP9 profile bits, IVF-aware |
| C4 | `ac3_frame_mutate`  | already on master    | — | — |
| C5 | `dca_frame_mutate`  | already on master    | — | — |
| C6 | `ape_frame_mutate`  | `mutations/ape.py`    | `sniff_ape`    | Descriptor + seek-table length |
| C7 | `wavpack_blk_mutate`| `mutations/wavpack.py`| `sniff_wavpack`| wvpk header + metadata sub-blocks |

## Wiring checklist (Hard Rule 12) — DONE in this commit

Registry imports, format-category membership, and `_AVAILABLE` sniff map
are updated. OperatorEngine has matching `_op_*` handlers. Remaining work
is tests + optional seeds/dicts/A-B.

### Original checklist

### 1. operator_registry.py

Add to the `format` category set:

```python
"vorbis_hdr_mutate",
"opus_toc_mutate",
"vpx_frame_mutate",
"ape_frame_mutate",
"wavpack_blk_mutate",
```

Add imports near the other sniff imports:

```python
from fuzzer_tool.core.mutations.vorbis import sniff_vorbis as _sniff_vorbis
from fuzzer_tool.core.mutations.opus import sniff_opus as _sniff_opus
from fuzzer_tool.core.mutations.vpx import sniff_vpx as _sniff_vpx
from fuzzer_tool.core.mutations.ape import sniff_ape as _sniff_ape
from fuzzer_tool.core.mutations.wavpack import sniff_wavpack as _sniff_wavpack
```

Add to the availability map (`_AVAILABLE` / the dict that maps name → sniff):

```python
"vorbis_hdr_mutate": _sniff_vorbis,
"opus_toc_mutate": _sniff_opus,
"vpx_frame_mutate": _sniff_vpx,
"ape_frame_mutate": _sniff_ape,
"wavpack_blk_mutate": _sniff_wavpack,
```

### 2. services/operators.py (OperatorEngine)

Add five thin handlers following the existing pattern, e.g.:

```python
def _op_opus_toc_mutate(self, data: bytes, max_len: int) -> bytes:
    from fuzzer_tool.core.mutations.opus import mutate_opus
    out = mutate_opus(data, max_len=max_len, rng=self.rng)
    return out if out is not None else data
```

(Same shape for the other four.)

### 3. Tests (minimal)

- `tests/test_regression_operator_registry.py` — ensure the five names appear in the format band and that the sniffers are registered.
- Per-op unit tests (scripted RNG, Hard Rule 39):
  - `tests/test_opus_toc.py`
  - `tests/test_vorbis_hdr.py`
  - `tests/test_vpx_frame.py`
  - `tests/test_ape_frame.py`
  - `tests/test_wavpack_blk.py`

Each should:
1. Feed a minimal valid seed (or a synthetic header).
2. Call `mutate_*` under a fixed `RandPool(seed=…)`.
3. Assert the output differs and stays within `max_len`.
4. Assert the sniffer still returns True on the mutated buffer (or documents the intentional decline cases).

### 4. Seeds / dictionaries (optional follow-up)

- Extend format seed generator for raw `.opus` / `.ape` / `.wv` / IVF-VP8.
- `dictionaries/opus.dict`, `ape.dict`, `wavpack.dict` with sync words (`OggS`, `MAC `, `wvpk`, `DKIF`, `9d 01 2a`).

### 5. A/B (later)

Paired FFmpeg run vs baseline once seeds exist → `docs/AB_LEDGER.md`.

## Design notes

- All mutators take `rng: RandPool` only (Hard Rule 16).
- Bounded work; no unbounded loops over the whole file.
- Decline (`return None`) only when the format is not present; callers fall back to the original buffer.
- CRC / page-checksum repair for Ogg-wrapped Opus/Vorbis is left to `ogg_chunk_mutate` (composition).
- VP8/VP9 share one op; IVF detection re-uses `mutations/ivf.py`.

## Files added in this delivery

```
src/fuzzer_tool/core/mutations/opus.py
src/fuzzer_tool/core/mutations/vorbis.py
src/fuzzer_tool/core/mutations/vpx.py
src/fuzzer_tool/core/mutations/ape.py
src/fuzzer_tool/core/mutations/wavpack.py
docs/handover/TIER1_CODEC_IMPLEMENTATION_2026-12-05.md
```
