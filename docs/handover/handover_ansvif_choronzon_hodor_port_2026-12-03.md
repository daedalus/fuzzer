# Handover: ansvif, choronzon, hodor port candidates (2026-12-03)

Analysis only. No code changed, nothing measured.

- Fuzzer: `daedalus/fuzzer`, master `727a250`
- Sources (reference only, not cloned):
  - https://github.com/oxagast/ansvif
  - https://github.com/CENSUS/choronzon
  - https://github.com/nccgroup/hodor

## 1. Ranked port candidates

| # | Source | Item | Fuzzer today | Effort |
|---|--------|------|--------------|--------|
| 1 | hodor | User-declared mutable regions: `bin_fields` byte ranges and `@@token@@` delimiters; mutation confined to those spans | Nothing user-declared. Position arms (`pos_rare_mask`, `pos_effector`, …) learn regions automatically. `core/field_spec.py` already parses `NAME@OFFSET:SIZE[be\|le][=V\|V]`, used only by `--isolate-fields` | S |
| 2 | ansvif | Raw-line nasty-string lists (fuzzdb, BLNS, XSS/SQLi/XXE/UnixAttacks, `unicode.txt`) | 135 AFL-style dicts, 40-entry `SPECIAL_STRINGS` (honggfuzz). No fuzzdb, no BLNS | S |
| 3 | ansvif | argv and env fuzzing (option names from manpages, env var names from `strings`) | Absent. `--target-args` static with `{file}`. `handover_aflpp_port_candidates_2026-11-15.md` lists argv/defork shims as absent ("low for file parsers") | M |
| 4 | choronzon | `ProgressiveIncrease`/`ProgressiveDecrease`: byte i of a run gets +i / -i | No ramp op. `arith*` apply uniform deltas | S |
| 5 | choronzon | `AdditiveSimilarGeneCrossOver`: insert a same-type chunk from another seed as a sibling, keep the original | `weizz_chunk_splice` replaces or inserts a same-`cmp_id` chunk. Check whether insert mode keeps the original | S |
| 6 | choronzon | `ParentChildrenSwap`: swap a gene with one of its children | Nothing tree-level. `chunk_shuffle`, `region_shuffle` are flat. Only useful for nested formats (MP4, ASN.1, ZIP) | M |
| 7 | choronzon | Joint (recombinator × mutator) lottery arm, good/bad credit | `--op-pair-cover` covers 2-op sequences for coverage, not credit. Thompson/Elo already arbitrate ops | M, likely negative |

## 2. Notes on the top two

### 2.1 #1 `--mutable SPEC` (best)

**Shipped 2026-12-03** as `--pos-mutable SPEC` (flag renamed to match `--pos-*`). Open: A/B, named delimiters.

- New position scheduler, ~130 lines, modelled on `core/schedulers/pos_rare_mask.py`.
- Flag `--mutable SPEC` reuses `field_spec`'s parser.
- Enters the arena as a **prior, not a hard filter**, so it cannot starve the coverage-learned arms.
- Step 2: hodor's named delimiters — swap the same token in every slot of the same name — on the existing `token_*` ops.

### 2.2 #2 raw-line dictionaries

- Blocker: `parse_dict_line` (`core/mutations/generic.py:1997`) keeps only the text between the first and last `"`. A raw payload like `"><script>…</script>` is silently truncated.
- Needed first: `--dict-raw` (one token per line, no escapes).
- `extension-test.txt` (17,576 lines) and `unicode.txt` (65,536 lines): sample, never load whole (Hard Rule 54).

## 3. Already covered, skip

| Source item | Covered by |
|---|---|
| hodor CRC32 post-fixup | `--checksum-sites` + `crc_engine` (hodor also writes the CRC as hex text) |
| hodor `bflipper` | Deterministic bit-flip stage |
| hodor `millerfuzz` | Plain random byte writes |
| hodor network output | `--tcp-mode` |
| choronzon `UniversalPathUniqueness`, `GenerationUniqueness` | `edge_ledger`, `marginal_coverage`, Shapley attribution |
| choronzon `CodeCommonality` | Statistic, not a scheduler |
| choronzon PNG CRC repair | Present |
| choronzon Pin tracer | AFL shim |
| choronzon line ops, byte/word/dword swaps, nullify, set-high-bit, quoted-number mutator | `line_mutate`, `swap_bytes`, `bit_swap_*`, `nul_inject`, `ascii_num_arithmetic`, `insert_ascii_num` |
| ansvif valgrind wrapper, `-R`/`-E` hooks, md5 dedup | Sanitizer-based (Hard Rule 9); hash dedup exists |
| ansvif syscall fuzzer | Out of scope: byte inputs only |

## 4. Bugs in the sources, don't copy

- **choronzon `ProgressiveIncreaseMutator`**: returns `data[index:] + buf + data[index+howmany:]`; should be `data[:index]`. Output is corrupted and longer than input. Wrap `addend -= 0xFF` is off by one (should be `0x100`).
- **hodor `bflipper`**: author's own comment admits an extra XOR when `myflip > 1`.

## 5. Recommendation

1. #1 and #2 first: both S, no overlap with `docs/AB_LEDGER.md`.
2. #4 next: cheap operator (register in `operator_registry.REGISTRY` only, Hard Rule 12).
3. #3 only with a CLI target.
4. #6 needs a nested-format target to measure.
5. #5: read `weizz_chunk_splice` first; may already exist.
6. #7: skip unless op-credit A/Bs show a gap.

Each shipped item: TDD (Hard Rule 38), falsification + adversarial test (Hard Rule 23), A/B row in `docs/AB_LEDGER.md` (Hard Rule 59).
