# seed-generator-stats: per-generator stats tracking in fuzzer report

**Date:** 2026-09-21
**Context:** fuzzer-new — seed generation subsystems (FormatSeedGenerator, GA, QEA, Markov, CMA-ES) and report integration

## Problem
The fuzzer report had no visibility into what individual seed generators were doing during a run. FormatSeedGenerator already tracked `generator_stats` internally but never surfaced them; GA/QEA/Markov/CMA-ES had no per-generator stats at all. The user asked to "add individual seed generator stats to the report."

## Rejected
- **New standalone report section** — rejected because the user clarified stats should extend existing sections (`_format_learning`, `_fuzzing_strategy`, `_seed_contribution`), not create a new top-level section. Adding a new section would duplicate the existing report structure and require wiring a new section into `generate_report()`'s ordered list.
- **Inventing a parallel stats format** — rejected because the project already has a `generator_stats: dict[str, int | float]` convention in FormatSeedGenerator. Following the same pattern in GA/QEA/Markov/CMA-ES keeps the codebase consistent and makes report plumbing trivial.

## Approach
1. **FormatSeedGenerator** — already had `generator_stats` dict populated in `__init__` and updated in `generate()`. Only report integration was needed.
2. **GA/QEA/Markov/CMA-ES** — added `generator_stats: dict[str, int | float]` to each lifecycle class's `__init__`, populated with the same fields already tracked as instance attributes (`best_fitness`, `avg_fitness`, `species_count`, etc.). Updated in `_update_stats()` (GA/QEA), `train()` (Markov), and `select_op()`/`record()` (CMA-ES).
3. **Report integration** — extended three existing sections:
   - `_format_learning()` — FormatSeedGenerator stats (total generated, attempts, success rate, avg confidence, last seed details, field types used)
   - `_fuzzing_strategy()` — GA/QEA/CMA-ES generation stats (gen, pop, best/avg fitness, rates, sigma, evals)
   - `_seed_contribution()` — Seed Generation Sources breakdown (GA/QEA/Markov/CMA-ES contribution)
4. **Fuzzer wiring** — added `self._format_seed_generator = None` attribute in Fuzzer.__init__ so report functions can safely `getattr(f, "_format_seed_generator", None)`.

## Key insight
The `generator_stats` dict pattern was already established in FormatSeedGenerator. Following it exactly for the other four generators meant the report plumbing was identical for all five — no special-casing, no parallel tracking. The hard part was that `MagicMock` objects in tests auto-generate attributes that look like dicts but aren't, so the report code needed `try/except (KeyError, TypeError, AttributeError)` guards around every stats access to handle both missing generators and mock objects gracefully.

## Verification
- 296 tests passed across `test_report.py`, `test_seed_picker.py`, `test_format_seed_generator.py`, `test_ga.py`, `test_qea.py`, `test_markov.py`, `test_cmaes.py`
- All five generator classes verified end-to-end: instantiated, initialized, and confirmed `generator_stats` dict populated correctly
- Commit `0895d2b` pushed to `origin/master`

## Generalizes to
Any new lifecycle class that tracks per-run statistics should follow the `generator_stats: dict[str, int | float]` pattern — initialize in `__init__`, update in the same place the underlying attribute is updated, and expose via `self.generator_stats`. Report consumers should use `getattr(f, attr, None)` + `try/except` to handle both missing generators and mock objects.
