# IJON (`--ijon`) on the SQLite target: A/B result

Date: 2026-12-22
Set: `sqlite_ijon` (new) — `~/fuzzing/builds/sqlite_read_ijon.so`,
`-D dictionaries/sqlite.dict`, cells seeded from
`~/fuzzing/corpus_sqlite_ijon`.

## Question

Does `--ijon` (IJON max-map feedback, max queue and schedule slot) improve
coverage on an annotated target?

## Design

`tools/benchmark.py paired run --arms baseline,ijon,ijon-ctl --set sqlite_ijon
--seeds 0..9 --iters 5000`, one rep, 30 campaigns. `ijon` is baseline +
`--ijon`; `ijon-ctl` is baseline again (A/A control, Hard Rule 46).

## Results (metric: edges)

| arm | cells | W/L/T | McNemar | Holm | med Δ |
|---|---|---|---|---|---|
| ijon | 10 | 0/10/0 | 0.00195 | 0.00391 | −32.5 |
| ijon-ctl | 10 | 2/8/0 | 0.109 | 0.109 | −57.5 |

## Reading

The A/A control is not clean: baseline against itself loses 8 of 10 cells
with a median of −57.5 edges. The ijon arm's −32.5 is smaller than that
control spread, so its 0/10 cannot be attributed to `--ijon`; the arms ran
in sequence (baseline, ijon, ijon-ctl) and later cells draw fewer edges
(order/drift effect). Verdict: NULL, not LOSS.

With 10 paired cells the design is also underpowered: a ~10-point win-rate
difference needs roughly 100 cells. No conclusion for or against `--ijon`.

## Follow-up

Rerun with reps ≥ 2 (or interleaved arm order) and more seeds; the A/A must
be clean before the ijon row can carry a verdict.
