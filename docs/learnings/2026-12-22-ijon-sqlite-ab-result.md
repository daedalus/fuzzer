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

## Deeper cut: the baseline was the outlier

Means: baseline 15,876.6, ijon 15,809.3, ijon-ctl 15,812.5. Pairing the two
arms that ran after baseline directly (ijon vs ijon-ctl, the same target with
and without the flag): 5 W / 5 L, median +3 edges, mean −3.2. So `--ijon` is
a coin flip here; the 0/10 is baseline's first-run advantage, not an ijon
loss.

## Reproducibility probe

`-s SEED` does not replay a campaign on this target. Fresh identical corpus
copies, same flags, same seed, 1-5k execs, edge totals:

| configuration | run 1 | run 2 |
|---|---|---|
| default | 15695 | 15691 |
| PYTHONHASHSEED=0 | 15700 | 15687 |
| --clock virtual | 15687 | 15699 |
| --no-cmplog | 15714 | 15731 |
| --no-cmplog --no-deterministic | 15753 | 15717 |
| + PYTHONHASHSEED=0 --clock virtual FUZZER_KEEP_ASLR=1 | 15744 | 15714 |
| AFL_MORRIS=0 | 15543 | 15751 |
| -t 60 | 15304 | 15471 |

Corpus load order is identical across copies (`load_corpus` returns the same
byte sequence), so readdir order is not it. The fuzzer's own probe already
says so: `Edge id stability: 3 executions of one unmutated seed agreed on
8002 of 8082 edge ids (Jaccard 0.990)` with the "ASLR and context hashing
are not the cause" diagnosis. Remaining suspects per that message:
uninitialised memory in the target, thread scheduling or time.

## Replication (Hard Rule 68)

Same target and arms, **different corpus** (`~/fuzzing/corpus_sqlite_ijon_b`,
13 fresh seeds: 4K WAL pages, FTS5/rtree, UTF-16, 512-byte pages, new SQL)
and **disjoint seeds 10-19**, same 10 × 5k × 3 design.

| arm | cells | W/L | McNemar | med Δ |
|---|---|---|---|---|
| ijon | 10 | 3/7 | 0.344 | −158 |
| ijon-ctl | 10 | 6/4 | 0.754 | +121.5 |

The A/A is clean here (n.s., opposite direction), so this run carries more
weight than #247. `ijon` is still n.s. but negative, and pairing the two
post-baseline arms directly gives 2 W / 8 L (median −141). Pooling both
runs against the control: 7 W / 13 L, McNemar p=0.263. No significant
effect, point estimate negative.

Verdict: LEAN-, rerun owed.

## Follow-up

Find the ~1% moving edge ids on `sqlite_read_ijon.so` (try
`--calibrate-stability`, and ASAN/MSAN on the target), then rerun the A/B with
reps >= 2 and more cells once the A/A is clean.
