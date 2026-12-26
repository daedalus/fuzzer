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
| 266 | 2026-12-25 | `--stage-execs 8` without hold vs K=1, same code (C fill in both) | runs of #263 | cpu 7/1, p=0.07, −17.1%; edges 7/1, p=0.07, med +72.5 (+10.9%) | as #263 | LEAN+ | `docs/DEEP_DIVE.md` §Seed stage |
| 267 | 2026-12-25 | C Gotoh fill vs numpy row DP, master `2f1f4b5` | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite, empty corpus, wav.dict · seeds 401-408 × 10k execs, 5 arms rotated per seed, one CPU per run | cpu 1/7, p=0.07, +11.6% (4/4 against the control master arm); edges 6/2, p=0.29, +1.2%. In-run timers, 2 seeds × 5k execs: `_fill` 67-79 → 3-5 us/exec of ~11 ms | cpu 2/6, p=0.29, +4.6%; edges 3/5, p=0.73, −3.4% | NULL | `docs/DEEP_DIVE.md` §Crash localization |
| 268 | 2026-12-25 | `--stage-execs 8` held setup (`StageHold`) vs K=8 without it | runs of #267 | cpu 5/3, p=0.73, −4.7%; edges 6/2, p=0.29, +3.9% | as #267 | NULL | `docs/DEEP_DIVE.md` §Seed stage |
| 269 | 2026-12-25 | `--stage-execs 8` without hold vs K=1, same code (C fill in both) | runs of #267 | cpu 8/0, p=0.008, −26.2%; edges 0/8, p=0.008, med −3170 (−13.0%). Edge sign is opposite to fuzzgoat (#266), unexplained: no LOSS under the cluster rule | as #267 | LEAN- (edges) | `docs/DEEP_DIVE.md` §Seed stage |
| 270 | 2026-12-25 | `--stage-execs 8`, hold and C fill, vs master K=1 | runs of #267 | cpu 6/2, p=0.29, −19.7%; edges 2/6, p=0.29, med −596 (−2.9%). Default flip to 8 required cpu p<0.05 and median edges ≥ 0, set at 3/40 runs with no K=8 run in: not met, default stays 1 | as #267 | NULL | `docs/DEEP_DIVE.md` §Seed stage |
| 271 | 2026-12-25 | `--stage-execs 8` vs 1 at equal CPU time, master `58af15d` | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite, empty corpus, wav.dict · seeds 601-608 × 120 s own CPU, 3 arms rotated per seed, one CPU per run | edges 2/6, sign p=0.29, med −1686 (−8.0%); execs 11.6k vs 9.8k | edges 3/5, p=0.73, −2.9% | LEAN- | `docs/DEEP_DIVE.md` §Seed stage |
| 272 | 2026-12-25 | `--stage-execs 8` vs 1 at equal CPU time, replication of #271 | as #271, corpus of 8 generated A/V files (432-1118 B: wav ×2, au, aiff, mkv, flv, gif, m1v) · seeds 701-708 | edges 3/5, p=0.73, med −162 (−0.8%). Pooled with #271: 5/11, p=0.21, −4.8%; 4/12, p=0.08 against the control arm. Flip rule frozen before the run (median edges ≥ 0 in both, pooled p<0.05 for K=8, clean A/A): not met, default stays 1 | edges 5/3, p=0.73, +2.2%; pooled 8/8, p=1.0 | LEAN- | `docs/DEEP_DIVE.md` §Seed stage |
| 273 | 2026-12-26 | design correction of #263-#266, same runs | seed files were written to `corpus/`, not `corpus/seeds/`, so none loaded: the corpus was empty, not "3-seed JSON" | numbers of #263-#266 stand, for an empty corpus | as #263 | VOID (design label only) | `docs/DEEP_DIVE.md` §Seed stage |
| 274 | 2026-12-26 | design correction of #272, same runs | same fault: the 8 A/V files did not load, so seeds 701-708 also ran on an empty corpus | numbers stand as 8 more empty-corpus seeds; the pooled 5/11 is one corpus, not two. The second-corpus half (Hard Rule 68) is rerun with the files loaded | as #272 | VOID (as a replication) | `docs/DEEP_DIVE.md` §Seed stage |
