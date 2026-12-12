# Handover: Fisher-gated Dirichlet α (2026-12-12)

## What

`core/fisher.py` ships the Fisher information of the symmetric
Dirichlet-Multinomial concentration α, and turns it into a gate
(`--dirichlet-alpha gated`) on both α consumers:

- `MarkovChain.refit_alpha` (Markov smoothing)
- `MonteCarloScheduler._learn_cem_concentration` (CEM byte α)

## Why

The learned-α A/B (DEEP_DIVE §Learned Dirichlet α, fuzzgoat 3W/5L) was a
null: the likelihood-optimal α is not exploration-optimal, because `dm_alpha`
on thin counts returns a *boundary clamp* (1e-6 / 1e4), not an estimate —
and nothing distinguished the two. The observed information J(α̂) does:

- J(α̂) > 0: the likelihood peaks at the MLE.
- J(α̂) ≤ 0: the likelihood is monotone — the "MLE" is a clamp.
- J(α̂) > 0 but `Z95/√J > ln 2`: a peak, but the 95% CI does not halve α.

Only the first (with the CI bound) accepts; everything else keeps the
configured prior (0.01 Markov / 1.0 CEM).

## Formulas

    J(α) = K² Σ_rows [ψ₁(N+Kα) − ψ₁(Kα)] − Σ_cells [ψ₁(n+α) − ψ₁(α)]
    se(α̂) = 1/√J;  CI = [α̂·exp(∓Z95·se)] on log α (geometric midpoint α̂)

`trigamma` (ψ₁) is in-house (Hard Rule 51): recurrence
`ψ₁(x+1) = ψ₁(x) − 1/x²` into x ≥ 10, then the alternating asymptotic series
`1/x + 1/(2x²) + B₂/x³ − B₄/x⁵ + B₆/x⁷ − B₈/x⁹ + B₁₀/x¹¹`. Vectorised twin
`_trigamma_arr` mirrors `dirichlet._digamma_arr`.

## Bugs found on the way (both covered by tests)

1. **Generator exhaustion** — both consumers pass one-pass generators
   (`transitions.values()`, `byte_freq.values()`); `alpha_gate` consumed
   the rows in `dm_alpha`, so `dm_information` read an exhausted iterator
   as "no rows" and every gate silently fell back (J=0). Fixed by
   materializing once in `alpha_gate`. Unit fixtures had used lists, so
   only the live smoke caught it — the adversarial test now pins the
   generator shape.
2. **Trigamma series** — first draft had the wrong sign pattern and a
   B4/B6 swap in the vectorised twin; caught by
   `test_known_values` (π²/6) and `test_vectorised_matches_scalar`.

## Cost

7.2 ms per refit at 20k contexts (on top of dm_alpha's 12 ms; same
histogram compaction). Refit cadence only — Markov every 50 trains /
plateau snapshot, CEM per elite refit; ~7 µs/exec amortized. Never per
exec. No per-exec path touched: Hard Rule 58 satisfied (noise-level).

## Surfaced

- `f.mc.alpha_gate_stats()` — `{"mode": fixed|pending|gated, "learned", "reason", "mle", "information", "se", "ci"}`
- Status line: `| fim: accept J=85382.7 ci=[0.00792,0.00801]` (GATED only)
- `--report` §"Fisher α Gate (CEM concentration)": mode, reason, MLE α,
  α in use, J, se, CI, plus the Markov smoothing line
- Features line: `dirichlet-alpha=gated`
- `--hail-mary` keeps `learned` (the A/B is owed on the gated arm first;
  no default flips)

## A/B owed (AB_PENDING row added)

Same fuzzgoat harness as the learned-α null (clang, 60 JSON seeds,
`--markov --mc-bandit --mc-cem`, 3k execs, ≥ 8 paired seeds, A/A control
per Hard Rule 46): `gated` vs `fixed`, metric real edges. The gate is the
mechanism the null lacked, so the rerun is owed before any default flip.
Status `U` (unmeasured).

## Tests

`tests/test_fisher.py` (26): trigamma known values / recurrence /
digamma-derivative agreement / vectorised parity; J vs finite-difference
score replica (Hard Rule 46 control: replica agrees with itself), closed
form, single-observation-row dropping; CI log-normal form / midpoint /
zero-se; gate accept / boundary-reject / wide-reject (policy oracle) /
diagnostics; generator adversarial; scheduler stats shape (pending →
gated through a real `maybe_refit`); markov GATED refit keeps fallback on
a 1-byte train. TLA+ exempt: pure function (no state, concurrency, or
shared memory touched).
