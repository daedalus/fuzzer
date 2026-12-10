# Handover - what to port from project_euler_dirty

**Date:** 2026-12-10
**Status:** analysis only; no code written. Verified with targeted greps against
`src/fuzzer_tool/` at `98c2d23`.
**Source:** `daedalus/project_euler_dirty` (`lib/math.py`, `lib/strings.py`,
`utils/`, `problems/`).

## Trigger

"What can we port from project euler into the fuzzer?"

## Bottom line

Most of the Euler repo's number-theory library is already in the fuzzer. What
is left to port is a few integer-value generators that the fuzzer does not
produce yet, and two small recovery stages. Every port must be a rewrite: the
Euler code uses `gmpy2`/`sympy` and global mutable caches, and Hard Rule 51
allows only the standard library, built on `core/numtheory.py`.

## Already covered (do not port)

| Euler (`lib/math.py`, `utils/`) | Fuzzer equivalent |
|---|---|
| `chinese_remainder`, `utils/crt.py` | `core/numtheory.crt` (handles non-coprime moduli) |
| `pollard_rho`, `brent`, `factors*` | `numtheory.factorint` (trial division + Brent rho + perfect powers) |
| `phi`, `_phi`, `totient_from_NP` | `numtheory.totient` |
| `Moebius`, `mu` | `numtheory.mobius` |
| `MultiplicativeOrder_*`, `cycleLength` | `numtheory.mult_order` |
| `tonelli` | `numtheory.sqrt_mod` |
| `proper_divisors*`, `sigma` | `numtheory.divisors` |
| `nCr`, `powerset` | `core/combinadic.py` |
| `GrayToBinary`, `count_leading_*` | `core/mutations/hackers_delight.py` plus the bit operators |
| `find_period_of_integer_seq` | `core/cycle_detect.py`, `core/periodicity.py` |
| Carmichael numbers, pseudoprimes | `core/mutations/prime_inject.py` |
| `utils/sudoku.py` (backtracking) | `core/two_sat.py`, `core/smt_solver.py`, z3 |

## Port candidates, in priority order

### 1. `number_extremes` operator (category `regularity`)

The model is `prime_inject`: it writes a value into an aligned 1/2/4/8-byte
slot, picked from a table built once at import from `numtheory`. Nothing in
`src/` produces these values yet (grep finds no matches):

- **Highly composite numbers** (`A025487`, `isA025487`) and the **divisor
  function** τ(n) (`tau`, `A000005`). These are worst cases for code that
  loops over divisors or factors.
- **Hamming / smooth numbers** (`A051037`, `generalized_hamming_numbers`,
  `is_generalized_hamming_number`). These hit the special-cased fast paths in
  FFT sizing, allocators and resamplers.
- **Squarefree kernel and radical** (`core`, `core2`, `radical`, `A007913`).
- **Sum-of-two-squares counts** (`A002654`, `A000404`).
- **Partition numbers** p(n) (`A000041`) and **Catalan numbers**
  (`catalan_number`). Both grow fast, which makes them good overflow
  boundaries: take the largest value that fits each width, and the next one.
- **p-adic valuation** (`padic`): values with exactly k factors of p, for
  alignment and trailing-zero checks.

Tests: the table contents for each width; determinism under a fixed rng;
length preservation; the empty-buffer path (copy `prime_inject`'s
`_EMPTY_WIDTH`).

### 2. `core/contfrac.py`: continued fractions and convergents

Sources: `continued_fraction`, `convergents` in `lib/math.py`; problems p64,
p65 and p66 (period of √D, convergents of e, minimal Pell solution). The
fuzzer has no continued-fraction code (`continued_fraction` has no matches);
`pell` matches only unrelated words.

Uses:
- best rational approximations of a target ratio, for `ratio_flip` and for
  timebase / frame-rate `num/den` fields (`mp4_*`, `mkv_*`, `flv_fields`);
- the fundamental solution of the Pell equation x² - D·y² = 1: very large
  integers that satisfy a quadratic constraint, as boundary candidates for
  `cmp_solve` / `poly_mod`.

The p66 solution in the Euler repo is brute force; port the periodic
continued-fraction method (p64) instead.

### 3. Stern-Brocot / Farey enumeration

Sources: `A002487` / `_A002487` (Stern's diatomic sequence), and `farey` in
`problems/601-700/p700_1.py`. These enumerate every reduced fraction in order,
in O(1) per step. Pair with item 2 in a rational-field mutator. `stern` and
`brocot` each have one incidental match in `src/` (no implementation).

### 4. Degenerate RSA exponents (p182)

`problems/101-200/p182.py`: for n = p·q, the number of messages m with
m^e ≡ m (mod n) is (gcd(e-1, p-1) + 1)·(gcd(e-1, q-1) + 1). The p182 search
picks the exponents e that minimise it; for fuzzing, enumerate the ones that
maximise it instead. These are weak-but-valid public exponents for
`x509_fields` / `secp_fields` / `der` key blobs, a class of input those
mutators do not produce yet. Needs only `math.gcd`.

### 5. Repeating-key XOR guesser (p59, `lib/strings.xor_codec`)

The `rq_xor_key` redqueen stage exists (`core/rq_encodings.py`,
`services/fuzzer.py:2734`), but it needs comparison-log data. A
comparison-log-free fallback: guess the key length from the index of
coincidence, then each key byte from how printable the decoded text is.
This would give `text_codec` / the encoding analyzers a way to see
XOR-obfuscated text seeds. Low priority.

### 6. Minor or skip

- Roman numerals (`lib/misc.py`): a small token addition to `sql_text` /
  `text_codec`, if anything.
- `Mertens`, `inv_totient`, `aliquot_sum` / amicable numbers: no clear fuzzing
  use; useful only as reference values in `tests/test_numtheory.py`.
- `utils/bellard_pi.py`, `lib/btree.py`, `lib/linkedlist.py`: no fit.

## Caveats for whoever implements this

- **Euler code quality:** six files fail to parse
  (`project_euler_dirty/quadfix_report.md`): p26, p35, p39_probabilistic,
  p54, p98a, p122b. `lib/math.py` defines `MultiplicativeOrder_*` and
  `A051037` twice, and `A000041` uses a mutable default argument as a cache.
  Port the algorithms, not the code.
- **Operator counts are tested:** adding an operator changes the
  README/registry totals enforced by `tests/test_readme_claims.py`; update the
  README tables in the same commit.
- **Hard Rule 51:** only the standard library. Build tables from
  `core/numtheory.py`; add helpers there, not inside mutator files.

## Suggested next step

Implement items 1 and 2 together: one operator plus one `core/` module with
tests, on a branch with a draft PR. Items 3 and 4 are small follow-ups that
reuse item 2's code.
