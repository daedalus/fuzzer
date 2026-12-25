# A/B ledger

Every paired run's result, one row each. Append-only (Hard Rule 59).
Numbering continues from the frozen `docs/AB_LEDGER_HISTORICAL.md` (#1-#262).
Owed runs: `docs/AB_PENDING.md`. Mechanism detail: `docs/DEEP_DIVE.md`.
Claims and their outcomes, negatives included, live in `docs/HYPOTHESES.csv`: 5 hypotheses (1 proved, 3 disproved, 1 need more info). Keep this count in sync (`tests/test_hypotheses_ledger.py`).

## Row rules

- One row per arm-vs-base comparison per run. Oldest first; add at the bottom.
- Never edit a past row's numbers. A rerun is a new row whose Result names the row it supersedes (`supersedes #N`); it also removes that row's entry from `docs/AB_PENDING.md`.
- Record every outcome: win, loss, null, aborted, contaminated. A run not in the ledger did not happen.
- Result: W/L(/T), test and p, median Δ on the stated metric. Interim splits are not results.
- A/A: the control's W/L and p (Hard Rule 46), or `none` — then the verdict cannot be WIN or LOSS.
- Cluster rule: a WIN or LOSS needs the direction to hold in every target cluster, or the split explained per cluster. A pooled mean is not a verdict (cross-cluster robustness, `docs/handover/handover_hiv_caccine_ports_2026-12-17.md`).
- Source: the doc holding the full write-up; it must exist.
- Verdict, one of:
  - `WIN` / `LOSS` — significant, outside the A/A spread.
  - `NULL-BOUNDED` — null with a stated power bound.
  - `NULL` — inside the A/A spread or n.s.
  - `LEAN+` / `LEAN-` — n.s. point estimate one way; rerun owed.
  - `EXPLORATORY` — no threshold frozen beforehand; cannot adopt.
  - `VOID` — aborted, contaminated or broken oracle.

## Entries

| # | Date | Arm vs base | Target · design | Result | A/A | Verdict | Source |
|---|---|---|---|---|---|---|---|
| 263 | 2026-12-25 | C Gotoh fill (`fs_gotoh`) vs numpy row DP, master `2f1f4b5` | fuzzgoat_read_noasan.so clang 18, direct_lite, 3-seed JSON corpus · seeds 301-308 × 20k execs, 5 arms rotated per seed, one CPU per run | cpu_user 8/0, sign p=0.008, med −1.69 s (−9.5%); wall 8/0, −8.5%; edge counts equal in 8/8 | cpu 3/5, p=0.73, +3.7%; edges equal 8/8 | WIN (cpu); edges identical | `docs/DEEP_DIVE.md` §Crash localization |
| 264 | 2026-12-25 | `--stage-execs 8` held setup (`StageHold`) vs K=8 without it | runs of #263 | cpu 5/3, p=0.73, med −9.3%; edges 3/5, p=0.73, med −13.5 | as #263 | NULL | `docs/DEEP_DIVE.md` §Seed stage |
| 265 | 2026-12-25 | `--stage-execs 8`, hold and C fill, vs master K=1 | runs of #263 | cpu 8/0, p=0.008, med −6.03 s (−30.3%); edges 7/1, p=0.07, med +80.5 | as #263 | WIN (cpu); LEAN+ (edges) | `docs/DEEP_DIVE.md` §Seed stage |
