# Handover — Stability theory: what maps onto the fuzzer, and what already exists

Date: 2026-12-01
fuzzer HEAD: `1acfc090`
Reference: https://en.wikipedia.org/wiki/Stability_theory
Status: analysis only. Nothing implemented, nothing measured. No code changed.

## 1. Summary

Stability theory asks whether a trajectory that starts near a reference orbit stays near it (Lyapunov stable) or converges to it (asymptotically stable). The repo already uses three of the article's tools, each in one place and each without naming the others:

| Article tool | Where it already lives | Gap |
|---|---|---|
| Spectral radius bound (`Re(λ) < 0`, `|λ| < 1`) | `core/schedulers/op_katz.py` (`alpha < 1/ρ(A)`, `DEFAULT_ALPHA_FRACTION = 0.85`); `core/kuramoto.py` (`spectral_radius`, `K_c = K_0/Λ_1`) | Used to keep two specific sums convergent. Not applied to the scheduler feedback loops. |
| Lyapunov exponent (sensitivity to perturbation) | `core/analyzers/analyzer_sensitivity.py`, wired in `services/fuzzer.py` (`self._sensitivity`) | Measured per input byte (mutation sensitivity of the target). Not measured on the fuzzer's own state. |
| Equilibrium versus rest | `core/analyzers/analyzer_corpus_flux.py` (`CorpusFlux`: gross flux separates a quiet corpus from a balanced one) | Reports rates. Does not estimate whether the balance is stable. |

Correction to the earlier chat analysis: it named `core/plateau.py` as the natural home for a contraction-rate estimate. That is wrong. `core/plateau.py` is `PlateauGroups`, a bounded union-find over seed keys (seeds whose mutants exit to each other's exact path). It has nothing to do with coverage stalls. The stall/equilibrium logic is `CorpusFlux`, and the stall handling lives around `test_stall_mode.py`, `test_reseed_on_stall.py` and `test_regression_stall_relay.py`. I did not read those implementations; they are the place to start.

## 2. What the article gives, in the form that is usable here

1. Discrete map `x ← f(x)` with fixed point `a`: stable if every eigenvalue of the Jacobian at `a` has `|λ| < 1`, unstable if one has `|λ| > 1`. Spectral radius exactly 1 is inconclusive.
2. Linear flow `x' = Ax`: asymptotically stable iff `Re(λ) < 0` for all eigenvalues. Routh–Hurwitz tests this from the characteristic polynomial without computing roots.
3. In 2D, trace and determinant classify the equilibrium (sink, source, saddle, spiral, rotation, degenerate node, shear). The case `tr² = 4·det` needs the eigenspace dimension.
4. Nonlinear case: linearize (Hartman–Grobman), or use a Lyapunov function `V` that is non-increasing along trajectories.
5. The article's own limit: when some directions neither converge nor escape, stability theory does not give enough information.

## 3. Candidate applications

None of these is implemented. Each needs a decision from the user before work starts.

### 3.1 Stability margin for the Elo/Thompson scheduler loops (value: medium, cost: low)

Each scheduler (`op_*`, `seed_*`, `pos_*`) closes a loop: pick → reward → posterior or Elo update → pick. Linearize the expected update around a uniform allocation and check `ρ(J) < 1`. If a scheduler's gain makes `ρ(J) > 1`, one arm can capture the schedule. The repo has already paid for this class of bug three times (MOpt: initial jitter, retained fitness, relative floor, per the firefly work). The test would be a unit test per scheduler, with synthetic reward vectors where the answer is known.

Falsification: a scheduler with a deliberately unstable gain must be flagged, and one with the shipped parameters must pass. If the shipped parameters fail, that is a finding.

### 3.2 Contraction rate of the coverage trajectory (value: medium, cost: low-medium)

Treat new-edge counts per tick as a scalar sequence `n_t`. Fit `n_{t+1} ≈ r·n_t` over `CorpusFlux`'s window. `r < 1` is a contracting trajectory (approach to a plateau); `r ≈ 1` is the inconclusive case from the article. This reuses the `CorpusFlux` window and tick, adds one estimator, and would give the existing "stall" mode a rate instead of a threshold.

Caveat: discovery is a count process with heavy tails (see the Chao2 and Good–Turing work already in the repo). A plain ratio is biased at small counts. Use the existing estimators to get the denominator, or declare the estimate invalid below a count floor.

### 3.3 Lyapunov function for corpus progress (value: low-medium, cost: medium)

Candidate `V`: the Good–Turing missing-mass estimate, or the entropy of the seed-selection distribution (the Gini tracker is already live at four sites). `V` should be non-increasing in expectation. Ticks where it rises are the diagnostic: thrashing, or a scheduler fighting another. This is a report column, not a control input.

### 3.4 Parameter sweeps as bifurcation scans (value: low, cost: low)

`tools/sweep_liveness_thresholds.py` and `tools/sweep_qea_grover_angle.py` already vary one parameter and record an outcome. Adding a check for a qualitative change (a plateau count that jumps, not drifts) would turn them into bifurcation scans. No new machinery, only a post-processing step.

### 3.5 TLA+ side (value: speculative)

The TLA+ toolchain (`tools/tla_extract.py`, `c_to_tla.py`, backends tlc/lean/z3) checks discrete safety and race properties. Liveness (`PersistentLoader`, `--cov-retry`) is modelled. Stability of a numeric feedback loop is outside what TLC checks. Not recommended.

## 4. Limits of the mapping

- The article covers smooth deterministic dynamics under small perturbations. The fuzzer is stochastic, discrete and non-smooth. The Jacobian test applies to a mean-field (expected-update) approximation only.
- For the random part the right tool is stochastic stability: a Lyapunov drift condition on the Markov chain of fuzzer states. That is a different framework from the article and was not researched here.
- The linear-system results assume constant coefficients. Scheduler parameters here change over a campaign (cooling, decay), so any result is local in time.
- Measurement cost: nothing here has been timed. Items 3.1 and 3.4 are offline. Items 3.2 and 3.3 run once per stats tick (~10 s), which is cheap, but unmeasured.

## 5. Recommended order

1. 3.1 on one scheduler first (`op_stride`, whose tickets are a Beta(1,1) posterior mean, so the linearization is short). If the method finds nothing on a loop this simple, stop.
2. 3.2 as a report line next to the `CorpusFlux` figures, with a count floor.
3. 3.3 and 3.4 only if 3.1 or 3.2 shows a signal.

Per Hard Rule 60 (evidence over assumptions): none of the above has a measurement behind it. The first deliverable of any follow-up is a synthetic case with a known answer.

## 6. Not done

- No code read beyond the headers and signatures of `plateau.py`, `metropolis.py`, `power_doppler.py`, `analyzer_corpus_flux.py` and the `op_katz.py`/`kuramoto.py` docstrings.
- The sensitivity tracker's estimator was not read; whether it is a true Lyapunov exponent or a sensitivity proxy is unverified.
- No test, no benchmark, no run of the fuzzer.
- No push.
