# Handover: SAIR + TLA+ on `core/bitap.py` (2026-12-04)

Took the ACL v0.4 "semantic convergence" method
(one hand-written contract, one brute-force oracle, several implementations
compared over an exhaustive bounded domain) and applied it to
`near_matches`, the `token_repair` search. The ACL tool itself is not
committed.

## Candidate

`near_matches(data, token, k)` has three operational forms of one meaning:

| Form | Where | Shape |
|---|---|---|
| `_pigeon` | `core/bitap.py` | k+1 pieces, `bytes.find` candidates, verify; `None` when dense |
| `_scan` | `core/bitap.py` | uint8 mismatch counter per offset, numpy pass per token byte |
| `_bitap` | `tests/test_bitap.py` | scalar Wu-Manber shift-and (test oracle) |

## SAIR contracts (derived)

```
near_matches  pre  k >= 0; data has .find
              post m == 0 or len(data) < m -> []
                   i in out <=> 0 <= i <= len(data)-m and 1 <= ham(data[i:i+m], token) <= k
_pigeon       pre  pieces = _pieces(token, k) is not None; k >= 0
              post None <=> > PIGEON_MAX_CANDIDATES candidates; else as near_matches
_scan         pre  k >= 0; len(data) >= m
              post as near_matches
_bitap        pre  k >= 0; len(pat) >= 1
              post 0 <= ham <= k  (exact INCLUDED); tests filter _exact() after
```

## Results

1. **Bounded SAIR run**: 1,984,400 cases (bytes `a b NUL`, n <= 7, m <= 4,
   k in {0,1,2,3,5}). Control (oracle vs itself) passes; all four forms pass,
   one signature. Inside the contract: no divergence.
2. **Red-team (outside the contract)**, none reachable from
   `_op_token_repair` (passes `bytes(buf)`, `k = max_errors(m) >= 1`):
   - `k = -1`: `near_matches` raises `ZeroDivisionError` in `_pieces`.
   - `memoryview` data: `AttributeError` on the pigeon path, works on the
     scan path. Accepted or rejected by input size.
3. **TLA+** (`sair_bitap_tla/`, hand-written, one module per form, TLC
   enumerates every input). All pass, termination included:
   - `Scan`: counter loop invariant, no uint8 overflow, output = spec.
   - `Pigeon`: pigeonhole lemma (every hit is a candidate before verify), soundness.
   - `Bitap`: bit i of state[x] <=> t[0..i] ends here with <= x substitutions.
   - `Merged`: below; no error state, all four wrappers = spec.
4. **Exact crash conditions** of the originals (TLC, two-sided):
   - `_scan`: `len(data) <= m - 2` (one byte short returns `[]`).
   - `_pigeon`: `k = -1` (k <= -2: floor division gives no cuts, `[]`).
   - `_bitap`: `m = 0`, or `k < 0` with non-empty data.
5. **Vacuity found**: `_pieces` treats every 1-byte piece as a run, so the
   filter only runs when `m >= 2(k+1)`. With m <= 3 it never verifies a
   near-hit: an off-by-one mutant at the window end survived that domain and
   was caught only on the wide one (m <= 4; counterexample data `0001`,
   token `0101`, k=1). Consequences: the `size == 0` check is dead for
   k >= 0; any SAIR/TLA domain for the filter needs m >= 4. Production
   tokens (4+ bytes at k=1, 8+ at k=2) are unaffected.
6. **Falsification**: merged mask mutant (`miss > lo`) caught by `Correct`;
   `_scan` without its precondition violates `NoError` (empty data, m=2).

## Merged kernel (landed in `core/bitap.py`)

One kernel, hamming band `lo <= miss <= k`, one guard: total for every input.
Wrappers: `_pigeon` (filter only, `None` allowed), `_scan` (numpy only),
`_within` (`lo = 0`, list out).

- Bounded SAIR: 793,518 cases incl. k = -1; every wrapper = spec, merged =
  shipped for k >= 0, `_within` = test `_bitap`. 140 random large
  inputs over every path: equal.
- Speed (interleaved min-of-9): first version +41% on 64 B (enum lookups and an
  extra call layer per call). Mode bound once at import, kernel = `near_matches`:
  within ±2.3% everywhere, i.e. noise. A reused bool buffer in the scan lost 6%
  at 8K and was reverted. No speedup available; the value is one contract.

Code: `src/fuzzer_tool/core/bitap.py`.

Landed (2026-12-04): `near_matches(data, token, k, lo=_NEAR)` is the kernel;
`_filter` / `_count` are the old `_pigeon` / `_scan` bodies with a `lo` band;
`_pigeon` / `_scan` / `_within` are total wrappers. `tests/test_bitap.py` walks
a bounded domain (bytes `a b`, n <= 6, m <= 4, k -1..3) against a brute oracle
with a self-control and a filter non-vacuity witness; `_bitap` stays the
independent oracle. In-repo, master vs branch, interleaved min-of-31:
+0.3..+2.5% (10-20 ns) on 64-256 B filter calls, run-to-run noise ~60 ns;
min-of-11 over 9 sizes: -7.5..+7.2% with mixed sign. Never-slower within noise.
In-run fuzzgoat check not done.

## Reproduce

```bash
tools/vendor_tla.sh
docs/handover/sair_bitap_tla/run.sh     # 12 runs, ~1.5 min; prints OK/FAIL per cfg
```

`*Witness.cfg` / `ScanNoError.cfg` are expected violations (non-vacuity,
precondition need). `PigeonWitness` passing documents the vacuous narrow domain.

## Limits

Bounded checks, not proofs. Outputs modelled as sets (order covered by SAIR).
Inner loops (`find`, verify) are atomic steps. `Cap = 2`, `MaxLen = 3`,
`MinPiece = 2` scaled down so tiny domains reach both paths.
