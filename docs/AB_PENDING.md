# A/B pending — feature register

Every shipped feature still owed an A/B, or whose A/B was inconclusive. Source:
open items in `docs/TODO.md` (2026-10-22); mechanism detail in `docs/DEEP_DIVE.md`.
Close a row in the commit that records the result: a row in `docs/AB_LEDGER.md`
(Hard Rule 59), plus DEEP_DIVE + TODO.

## Protocol (applies to every row)

- Target: clang-built fuzzgoat first (Hard Rule 52); format targets where noted.
- Harness: `tools/benchmark.py paired` (`tools/lib/bench_paired.py`); arm → baseline in `ARM_BASELINES`.
- Control: same arm vs itself first (Hard Rule 46). fuzzgoat is bimodal and one `-s` does not reproduce a run: use `--reps >= 3` or ≥ 20 seeds.
- Operators have no per-op off switch: the off arm is a tree without the op (`UNWIRED_ARMS`).
- Metric: real edges replayed on a non-marking build. Campaign `Edges discovered` counts COMPCOV marks.

Status: **U** unmeasured · **S** synthetic/harness only · **N** null/inconclusive, rerun owed.

## Crash handling

| Feature (switch) | What | St | A/B owed |
|---|---|---|---|
| Sanitizer death callback (always on) | Flush cmplog / inline counters / distance tail on a sanitizer `Die()` | N | ledger #119 VOID (noasan: callback never registered). Owed: non-recover ASAN executable with trace-cmp that crashes often, forkserver; metric cmplog records from crashing execs, A vs B + A/A (DEEP_DIVE §AFL shim crash handlers). FFmpeg ASAN (recover build) and fuzzgoat (no trace-cmp) cannot show it |
| SAND (`--sand-target`) | New edge sets and plain crashes re-run on a sanitizer build | N | ledger #236-#239, #243-#246: wins on dvcp, null on libpng and FFmpeg vs all-ASAN. Owed: FFmpeg with a bug yield above 1 per run (longer budget or seeds nearer the checks), 20 seeds; metric distinct ASAN bugs, sign test 0.05 |
| Novel crash reward (`--novel-crash-reward`) | Only new-signature crashes pay operators / Elo | N | fuzzgoat noasan, 20 seeds. 10k: unique W8 L5 T7 p=0.58, edges W11 L9 p=0.82. 50k: unique W8 L8 T4 p=1, edges W9 L11 p=0.82 (median -13), crashes W9 L11. Controls (`novel-crash-reward-ctl`) clean: 50k unique W4 L6 p=0.75, edges W11 L9 p=0.82. Fuzzgoat yields a few crashes per run, so repeat-crash reward is rare there: needs a target where one shallow crash dominates. FFmpeg 9.0.2 (`--set ffmpeg`, arms `abort-crash` / `novel-crash-reward-abort` / `abort-crash-ctl`) from the set's empty corpus: 0 crashes at 3k and 20k execs. Seeded FFmpeg 8.0.3 (`--set ffmpeg_803`, `vpk_div0` SIGFPE dominates: 45 crashes / 1 signature at 5k), 20 seeds x 10k: unique all 20 ties (1 each arm), edges W7 L13 p=0.26 (Holm 0.53, med -726), crashes W11 L9 p=0.82. Control clean: edges W8 L12 p=0.50, crashes W9 L11 p=0.82. Null; no second bug within 10k in any arm. Stays opt-in |

## Seed scheduling

| Feature (switch) | What | St | A/B owed |
|---|---|---|---|
| Stall mode (`--stall-mode exploit`) | Stall draws only adaptive/dict ops (AFL++ `-P`) vs uniform | U | fuzzgoat 20 seeds × 50k (stall must trigger; check `STALL #` lines), vs random + A/A; metric real edges |
| C11 seed weight (`--c11`) | Weight `1.1 + 0.9 t^2` by most locals entered (AFL++ C11) | U | fuzzgoat built `-g --sancov=trace-pc-guard,pc-table`, 20 seeds, vs default + A/A; metric real edges |
| Packed edge sets (`--packed-edges`) | Survivors' `seed_edges` as sorted uint32 (`EdgeSet`) | N | fuzzgoat + FFmpeg 10k null (ledger 94-95); owed: FFmpeg >= 60k execs at the 1,000-seed cap, live RSS + wall, A/A |
| Gittins seed arm (`--gittins`, `--gittins-gamma`) | Seed with the highest Gittins index of its Beta posterior (`core/gittins.py`), random tie-break; same posteriors as `--bayesian` | S | gate first: dump `BayesianSeedQuality` (alpha, beta) after a 100k-exec campaign per target; median alpha+beta > ~200 means hot, Gittins ~ greedy, stop. Else fuzzgoat (clang) 20 seeds vs `--bayesian` + `seed-round-robin` control + A/A (Hard Rule 46); metric real edges. Synthetic only: cold regime disagrees with posterior-mean argmax 45%, hot 6%. **Gate measured 2026-12-09 (fuzzgoat, clang 18 -O1 wrapper build, no sancov, default scheduler, 3 reps x 100k execs, 18-20 seeds):** median alpha+beta 3.2k-4.3k, 0% of seeds under n=200, Gittins vs posterior-mean argmax identical and top-5 identical in 3/3 -> hot, Gittins ~ greedy, **do not A/B on fuzzgoat**. Per-seed n is roughly execs / corpus size, so the arm can only differ where that is under ~200 (1,000-seed cap: under ~200k execs; slow targets such as FFmpeg-class). **Second target, 2026-12-09 (png_read: libpng GitHub master + vendored zlib, clang 18 -O1 wrapper build, no sancov; 3 reps cut at 90 s = 54-67k execs, 74-93 seeds):** mixed regime (median n 179-602; 14-56% of seeds under n=200; median Gittins/mean ratio 1.00-1.22), yet rank correlation with the posterior mean is 0.99-1.00, top-1 identical in 3/3, top-5 overlap 4-5/5 -> still ~ greedy at these corpus sizes. Static snapshots only (they say nothing about the dynamics of a deterministic index vs a Thompson draw). Owed before any A/B: the same dump on a target that reaches ~500+ seeds in few execs (FFmpeg-class), where the cold bonus can reorder the top |
| Density seed weight (`--density-weight`) | Weight x 0.5..2 by rank of hit edges per bit | U | fuzzgoat (clang) 20 seeds, vs default + A/A; metric real edges |
| Bloat reward (`--bloat-reward`) | Op reward x child/parent edges per bit on growing discoveries | U | fuzzgoat (clang) 20 seeds vs default + A/A; metrics real edges, corpus bytes |
| Sparse-first trim (`--trim-sparse`) | Trim least dense untried seed per stats interval | U | fuzzgoat (clang) 20 seeds vs default + A/A; metrics real edges, corpus bytes, exec/s |
| Prune density tie (`--prune-density`) | Evict least dense of equally redundant tracked seeds first | U | needs > 1,000 tracked seeds (FFmpeg, or a long fuzzgoat run); vs default, A/A control |
| Prune cost tie (`--prune-cost`) | Evict the costliest of equally redundant tracked seeds first | U | needs > 1,000 tracked seeds (FFmpeg, or a long fuzzgoat run); vs default, A/A control |
| Seed stage (`--stage-execs K`) | One pick serves up to K execs, sized by perf score | S | fuzzgoat exe K=8 vs 1, 8 paired reps: wall -5% (8/8, p=0.008; A/A 4/8), edges unchanged (p=0.73). Open: K in {4, 16}, FFmpeg, edges at fixed wall time; default flip |
| Branch seed arm (`--seed-branch-scheduler`) | Seeds near least-tried frontier branches, line-graph hops over the Katz ICFG | N | `--set fuzzgoat_katz`, 20 seeds x 10k, vs `elo` (Katz on in both). Edges W14 L6, McNemar p=0.115 (Holm 0.23), med +124; eps W7 L13 p=0.26, med -2.8; unique W7 L8. A/A (`seed-branch-ctl`) W11 L9 p=0.82, med +38: clean. 9 of 60 campaigns ended early (< 50 s, rc 0; elo 5, branch 3, ctl 1), not reproducible solo or 3-parallel; without them W9 L3 p=0.15, A/A W7 L7. Leans positive, unresolved: `--reps 3` or 40+ seeds |
| Cut damage (`--cut-damage`) | `branch` arm ranks frontier branches by tail hits / (1 + blocks the head alone guards) | U | `--set fuzzgoat_katz`, `--seed-branch-scheduler --cut-damage` vs `--seed-branch-scheduler`, A/A first |
| Waypoint race (`--waypoints`) | Seeds stratified by deepest ICFG dominator of the target; active stratum's energy doubles while min distance sets records | U | `--set fuzzgoat_dir258`, `--waypoints` vs plain directed, time-to-target, A/A first |
| Dead-target proofs (`--prove-dead`) | Drop directed targets proven unreachable over a byte-level relaxed call graph | U | `fuzzgoat_dir258` plus one dead target, `--prove-dead` vs off, time-to-target, A/A first |
| Newest-seed picker (`--seed-newest-scheduler`) | Growing-tree pick: newest with prob p, else random | U | arms `seed-newest-p{0,30,60,100}`, `seed-round-robin` vs `baseline`; compare lineage shape |
| Entropic seed (`--entropic-seed`) | libFuzzer Entropic energy | N | fuzzgoat null (9W/7L); png/grep, `--elo` vs weighted. `bench_paired.py` has no entropic arm yet: add one (base `elo`) before running |
| Good-Turing seed/op/pos (`--good-turing-seed`, `--op-good-turing`, `--pos-good-turing`, `--good-turing-estimator`) | Unseen-edge mass per seed / op / bin | U | `elo-good-turing-seed`, `elo-op-good-turing` vs `elo`, `pos-arena-good-turing`; prior sweep; add `elo-good-toulmin-seed` |
| DPP seed arm (`--seed-dpp-scheduler`) | DPP over hashed edge sets | N | 5W/15L p=0.041 (Holm 0.083); `--reps 3`; as Elo arm vs `elo` |
| Gram eigenvector seed arm (`--seed-gram-scheduler`, `--seed-gram-mode {peripheral,central}`) | Tickets from the top eigenvector of B = A Aᵀ (core-stripped incidence), matrix-free | N | `--set ffmpeg` (9.0.2 noasan, audio-only component set, 1 core), 10 seeds x 3 reps x 5k execs, sole arm vs `baseline`. peripheral W2 L8 (McNemar p=0.109), central W1 L9 (p=0.0215, Holm 0.043); med Δ edges -1043 / -983, noise 1216 / 1451. No A/A control, 10 cells; read as "no gain", not as a measured loss |
| FESS seed arm (`--seed-fess-scheduler`) | Least-explored cell of a log2 (edges, rare, depth, size) grid, then its least-fuzzed seed | U | `seed-fess` vs `baseline`, `elo-seed-fess` vs `elo`; fuzzgoat (clang) 20 seeds x 10k + A/A; FFmpeg if not NULL |
| FESS inherit + jump (`--fess-inherit`) | Non-improving child competes in parent's cell; first-occupied cell picked next, once | U | `seed-fess-inherit` vs `seed-fess`; fuzzgoat (clang) 20 seeds x 10k + A/A |
| FESS triple schedule (`--seed-fess-mode triple`) | Every 8th pick random cell, else best cell (even) / round robin (odd) | U | `seed-fess-triple` vs `seed-fess`; fuzzgoat (clang) 20 seeds x 10k + A/A |
| FESS cell novelty (`--fess-cell-novelty`) | Credit edges new to the seed's cell; prefer cells with recent in-cell novelty | U | `seed-fess-novelty` vs `seed-fess`; fuzzgoat (clang) 20 seeds x 10k + A/A |
| Advisors (`--advisors`) | Per seed stage, i2s / token / cond advisors each run one free deduped move from recorded cmplog state | U | `advisors` vs `baseline`; fuzzgoat (clang) 20 seeds x 10k + A/A; FFmpeg if not NULL |
| Plateau groups (`--plateau-groups`) | Seeds whose boring mutants take each other's exact path share one lottery currency | U | `plateau-groups` vs `seed-lottery-currency`; fuzzgoat (clang) 20 seeds x 10k + A/A; FFmpeg if not NULL |
| Doppler energy (`--schedule doppler`) | Power-Doppler seed energy | U | vs `--schedule fast`; `bench_paired.py` has neither arm yet: add both (base `fast`) before running |
| Consolidated seed arm | Merged seed-arm features | U | vs `p2c`/`drr` |
| OS/net ports (`mlfq`, `stride`, `eevdf`, `bfq`, `sfq`, `codel`, `aimd`, `p2c`, `op_stride`, `op_p2c`) | Kernel/network schedulers as seed/op arms | U | each vs `seed_round_robin`/`drr` |
| Classic op arms (`op_hrrn`, `op_qlearn`, `op_tabu`, `op_hill_climb`) | HRRN, Q-learning, tabu search, hill climbing as op arms | U | each vs `op_p2c`/`eps_greedy` under `--elo`; fuzzgoat (clang) 20 seeds x 10k + A/A |
| ARC-solver-ports arms (`--mutant-dedup`, `--op-genetic`, `--mdl-tiebreak`, `--format-consistency-k`, `--format-reseg`) | P4 pre-exec mutant ring, P1 GA over op plans, P2 PPMD parsimony swap, P3/P6 learner gate + re-segmentation (survey handover_arc_solver_survey_2026-12-02.md) | U | mutant-dedup: exec/s + skip rate on fuzzgoat (the win IS the skip rate; ledger row even if < 1% — that retires the feature); op-genetic vs `op_softmax` under `--elo` (survey spec), population sweep {16,64,256} before scale claims; mdl-tiebreak: needs `--corpus-ppmd --poisson-disk-admission`, fuzzgoat 20 seeds x 10k, corpus compressed size + edges; format-consistency-k / format-reseg: fuzzgoat + a format target (ffmpeg/mp4), hypothesis quality vs learner backtest pass rate |
| Pair-cover op arm (`--op-pair-cover`) | Cover every (prev op, next op) pair, then Thompson-sample the pair posterior | U | vs `op_qlearn`/`op_p2c` under `--elo`; fuzzgoat (clang) 20 seeds x 10k + A/A |
| LST revisit (`--lst-revisit`) | Revisit seeds overdue by cost deadline D | U | `tools/cost_dispersion.py` first; sweep D |
| Kruskal count (`--kruskal-count`) | Coupling-chain seed score | U | vs default and a `1/len` control |
| Entropy LOO (`--entropy-loo`) | Leave-one-out entropy seed value | U | LOO vs Shapley rank disagreement first |
| Content-novelty seed arm (`--content-novelty-seed`) | PCA content-space distance (T2+Q) rank, uniform floor; refit 2k execs | N | fuzzgoat (clang) 20 seeds × 10k, `elo-content-novelty-seed` vs `elo`: #224 edges 10W/10L p=1, CPU 2W/18L p=4e-4 (+17%); A/A 14W/6L p=0.115. After the rank cache (#226) edges 6W/14L p=0.115, CPU 12W/8L p=0.503 (cost gone). FFmpeg 9.0.2 10 seeds × 5k (#225): edges 6W/4L p=0.754, CPU 3W/7L p=0.344; A/A 8W/2L p=0.109. The A/A spread is the size of any effect: rerun only with `--reps 3` |
| Strata seed arm (`--strata`, `--op-strata`) | Family-stratified pick | U | hit criterion ~0; E-1 then `strata-a0..a4` |
| Target arena (`--target-arena`, `auction`) | Elo over target schedules + Gale-Shapley | U | vs `--target-schedule weighted`, ≥ 2 targets |
| Cost in eviction ordering | Cost per retained edge in `_maybe_prune` | U | design + A/B (changes which seeds exist) |
| Reaching probability (`--distance-metric reach-prob`) | SelectFuzz `-log2 P` block fitness vs AFLGo harmonic distance | N | fuzzgoat:279 `tte_bad-free` null (ledger 118: 9/11, p=0.82; A/A 2/0/18). Owed: `--set fuzzgoat_dir258` (`tte_heap-buffer-overflow`, first hit ~21k: needs >= 30k execs), a deeper target than fuzzgoat |
| Likelihood distance (`--distance-metric likelihood`) | harmonic CFG distance over `-log2 p(v|u)` edges, p from shim branch counts | N | fuzzgoat:279 `tte_bad-free` null (ledger 175: 10/8/2, p=0.82; A/A 6/11/3). Owed: `--set fuzzgoat_dir258` (>= 30k execs), a deeper target than fuzzgoat |

## Operator scheduling

| Feature (switch) | What | St | A/B owed |
|---|---|---|---|
| Elo stale bench (`--elo-stale-bench`) | Bench the stalest Elo strategy past max(2000, 4x median) rounds without a gain; revive fresh after 10k (soksolv) | U | `--elo all --elo-stale-bench` vs `--elo all`, fuzzgoat (clang) 20 seeds x 50k (bench needs > 2k stale rounds) + A/A; count benches/revives |
| Elo time credit (`--elo-time-credit`) | Strategy matches judged per second (autofz) | U | `--elo all --elo-time-credit` vs `--elo all`, fuzzgoat clang, wall-clock budget (not exec budget: per-exec budgets hide the gain); A/A first |
| Tempered Elo Thompson | Draw width `2 − favourite win rate` | S | `--elo` vs previous commit |
| Elo miss scoring | Rate on Beta hit rates / played arms only | U | design, then fuzzgoat |
| MC Thompson estimand (`op_monte_carlo`) | Fractional Bernoulli + decay-to-prior | S | vs previous commit |
| Consolidated v2 (`--consolidated-v2`) | v1 scored by a tempered Thompson draw | S | +1.3–1.8% synthetic; vs `--consolidated-v1` |
| BLUP prior (`--consolidated-prior blup`) | Shrinkage prior across ops | S | ASAN fuzzgoat |
| TPE (`--op-tpe`) | Tree-Parzen operator pick | U | vs `--bo-gp-ucb` under `--elo`; gamma sweep |
| AFL det arm (`--op-afl-det`) | Deterministic stage as an arm | U | cold-start curves (first 5 min) |
| Kuramoto floor (`--op-kuramoto`) | Badness floor like `--op-katz` | U | lock-in harness, then fuzzgoat |
| EXP3-IX / RM+ / automaton / ant colony | Elo-only bandits | S | vs MOSS/consolidated_v2 |
| PHE (`--phe`) | Perturbed-history exploration | S | vs MOSS/consolidated_v2 |
| Gamma-Poisson (`--gamma-poisson`) | Discounted Gamma–Poisson Thompson | S | vs `--kalman-ts` |
| Tsallis-INF / Kalman-TS / IDS | Elo-only bandits | S | vs MOSS/consolidated_v2 |
| FPL per-arm perturbation (2026-12-11) | `0.1 Exp(1)/sqrt(n_i)` replaces `Exp(1)/sqrt(t)` | S | vs the old schedule (AB_LEDGER #210 synthetic) |
| Bayes-UCB (`--bayes-ucb`) | Quantile UCB | U | vs MOSS and default |
| Reactive gradient (`--reactive`) | Gradient + success-clocked forgetting, spike guard | N | FFmpeg 2026-10-25 null (W7/L3, p=0.34; control W5/L5): 20+ seeds, `--reps 3` |
| Chaotic inertia (`--swarm-inertia chaotic`) | Logistic-map PSO inertia | U | vs `constant` for `--mopt`, `--op-firefly` |
| Learned α / dict Thompson (`--dirichlet-alpha learned`, `--dict-thompson`) | Learned Dirichlet α; Thompson over tokens | N | 3k trend negative; 10k+ execs |
| Fisher-gated α (`--dirichlet-alpha gated`) | Keep the learned α only when J(α̂)>0 and Z95/√J ≤ ln 2 (`core/fisher.py`); the information-theoretic answer to the learned-α null above | U | fuzzgoat (clang), 60 JSON seeds, `--markov --mc-bandit --mc-cem`, `gated` vs `fixed` + A/A (Hard Rule 46); metric real edges; same harness as the learned-α null so the pair reads against it |
| Minimax (`--op-minimax`, `--minimax-select`, `--wall-order`) | Minimax op / minimization / ordering | N | png null; `--reps 2 --set cmplog` |
| Lottery ports (`--seed-stride-cost`, `--inverse-lottery-select`) | Compensation tickets on the stride arm; inverse-lottery eviction in `auto_minimize_corpus` | U | arms `seed-stride-cost` vs `seed-stride`, `inverse-lottery-select` vs `minimize-2k`; judge stride-cost on edges at fixed wall time, `--set ffmpeg` (widest exec-cost spread) |
| Lottery arm (`--seed-lottery-scheduler`, `--seed-lottery-currency {equal,sqrt}`, `--seed-lottery-transfer F`) | Randomized lottery over compensated tickets (Fenwick tree); per-component ticket currencies; lineage-parent credit | U | arms `seed-lottery` vs `seed-stride-cost`, `seed-lottery-currency` vs `seed-lottery`, `seed-lottery-transfer` vs `seed-lottery-lineage`; first record the component-size distribution on fuzzgoat, png_read, ffmpeg (a giant component makes currencies a no-op) |
| MCTS vs alpha-beta (`--mcts`, `--alphabeta`) | Lineage tree search | N | png null; ffmpeg set, then retire one |
| Lineage exhaustion (`--lineage-exhaust`) | soksolv dead-end propagation feeds `--lineage-backtrack` | U | fuzzgoat, `--lineage --lineage-backtrack` with vs without; A/A control |
| Preset ledger (`--preset-ledger`) | UCB1 over flag presets across campaigns | U | vs `baseline` via `benchmark.py replicated` |
| Recurrence gate (`--recurrence`) | RQA TRAPPED read on the exec stream | U | does forcing the gate shorten plateaus |
| `-M` default 1 | One op per mutant | N | jpeg, ffmpeg |
| `--hail-mary` SLOPT cap | Cap SLOPT exponent under the arena | U | wall-time lever, A/B |

## Position arms

All pair against `pos-arena-uniform`.

| Feature (switch) | What | St | A/B owed |
|---|---|---|---|
| Saliency (`--pos-saliency`) | NEUZZ gradient over a fitted MLP | U | `pos-arena-saliency`; read `stats()` |
| PCA (`--pos-pca`) | Byte groups by edges their flip moved | U | `pos-arena-pca`; must beat `finch`/`effector` |
| PCA varimax (`--pos-pca-rotation varimax`) | PC1 kept, gap rank, varimax, vertex groups | S | `pos-arena-pca-varimax` vs `pos-arena-pca`; offline ledger #187 only. Metric real edges, Wilcoxon two-sided α 0.05, A/A first |
| Hotspot (`--pos-hotspot`) | Offsets by unsolved-CondStmt count (soksolv) | U | `pos-arena-hotspot` on a cmplog target; must beat `cmplog` |
| Mutable (`--pos-mutable SPEC`) | User-declared byte ranges (hodor) | U | fuzzgoat with a hand-written spec vs `pos-arena-uniform`; needs a bench arm taking a spec |
| Kadane (`--pos-kadane`) | Max-excess window over bin rates | S | `pos-arena-kadane`; window hook rides with it |
| effector / token / chunk / changed / rare_mask | Det-stage map, dict tokens, chunk kinds, path-hash credit, FairFuzz mask | U | `pos-arena-{…}` on png_read; `pos-arena-effector` is not registered in `bench_paired.py` yet: add it first |
| Consolidated (`--pos-consolidated`) | Merged learning arms | U | `pos-arena-consolidated` |
| Centroid (`pos_centroid`, `--cluster-jaccard`) | Cluster medoid offsets | N | inside control; seeded corpus needed |
| e-means (`--pos-emeans`, `--pos-emeans-tau`) | 1-D e-means codebook of gain offsets | S | `pos-arena-emeans`; then `pos-arena-emeans-revive` at tau 0.1 and 0.3 vs tau 0 (SuperEMeans post: 0.3 beat 0.1 at d >= 1024; faiss: revival hurts at d <= 2). Must beat `changed`/`kadane` |
| Fibonacci vs round robin | Bin visit order | N | `--reps >= 3` on png_read (ledger #10-#12 null; fuzzgoat runs do not count, see TODO) |
| Phase lock | Record-stride extrapolation of TE map | U | lock rate by stride; 64-byte TE cap cost |
| Stride dominance gate (`FUNDAMENTAL_DOMINANCE`) | `estimate_record_size` rejects template short lags | S | master vs branch on png_read / ffmpeg (record formats; fuzzgoat is JSON); first log stride hit rate on their corpora |

## Operators

Off arm needs a tree without the op.

| Feature | What | St | A/B owed |
|---|---|---|---|
| OpenSSL surface ops (`oid_sibling_mutate`, `der_stream_mutate`, `pem_armor_mutate`, `ossl_conf_mutate`, `tls_record_mutate`, `ossl_surface_mutate`) | Structured edits for the non-DER surfaces of `openssl_read` | S | `openssl_read` (clang noasan), full `corpus_openssl.py` corpus, tree without the ops vs with, 20 seeds + A/A; metric real edges |
| `cmp_solve` (arms `baseline` on vs `cmp-solve-off`, ctl `cmp-solve-off-ctl`) | Write a cmplog operand (exact / +/-1 LE) over the lowest partial window (honggfuzz) | N | FFmpeg 9.0.2 NULL (ledger #149: 10/10, p=0.67; A/A clean). 0.4% of applied ops. Owed: a magic-heavy target with a small cmplog pool, fuzzgoat (Hard Rule 52) |
| `overflow_pair` | Two-field overflow sums | S | fuzzgoat; merge with `div_trap` if both null |
| `align_splice`, `align_xplant` | Cross-seed cuts at homologous (aligned) offsets | U | Not measured. Off arm: a tree without the ops. Run on variable-length formats (ffmpeg_read, fuzzgoat JSON); on fixed layouts positional equals aligned. Prior donor-selection A/Bs are null (ledger #13) |
| FXT ops (`rational_pair`, `sum_shift`, `multiset_next`, `haar_coef`, `revbin_permute`, `hilbert_patch`, `hadamard_oa`, `fib_encode`) | Arndt FXT-book ops | S | fuzzgoat, then FFmpeg / png |
| `pairing_fn` | Szudzik/Cantor pairing op | S | fuzzgoat |
| `dct_coeff` | DCT-domain region edit (spike/zero/negate/swap/scale/zero_ac) | S | FFmpeg (JPEG/MP4/WebM seeds) vs a tree without the op; A/A first |
| Eleven numeric/text/merge ops (`varint_reencode`, `position_marginal`, `line_ending_swap`, `nul_inject`, …) | Field re-encodings, merges | S | fuzzgoat; drop zero-yield arms |
| Pair ops (`arith_mid`, `geo_mid`, `power_mid`, `line_blend`, `field_minmax`, `nm_reflect`, `opposition`) | Field interpolation between seeds | S | fuzzgoat; drop any not beating `arith_mid` |
| Lineage ops (`lineage_step`, `diff_evo`, `bit_majority`, `field_median`, `bit_cross`) | Parent-step / population ops | S | fuzzgoat with `--lineage` |
| Pattern tables, `seq_mutate`, `hash_len_ext` (`--hlx-algo`) | Extended tables; framed sequences; length extension | N | 8-seed run p=0.29; needs targets |
| `rev_circuit`, `bit_swap_*` | Reversible-circuit / fixed-width swaps | S | vs previous commit; check `Declin` |
| `bit_set`, `bit_clear`, `or_mask` | zzuf set/unset: monotone 0->1 / 1->0 / multi-bit OR | S | fuzzgoat + a flag/permission-field target; check `Declin` and per-arm share |
| Ten format ops (`json_mutate` … `recompress_png_idat`) | Text/format-aware | S | each masked vs live |
| CVE-derived ops (`hevc_tile_mutate`, `mkv_codec_cfg_mutate`, `vobsub_idx_mutate`) | HEVC PPS tile grid, Matroska CodecPrivate/CompAlgo, VobSub `.idx` stream table | U | FFmpeg target: hevc_tile + vobsub_idx (needs `.idx`/tile-PPS seeds in the corpus or the trickle), mkv_codec_cfg on both FFmpeg and GStreamer (FLAC/Vorbis MKV seeds exist); tree without each op vs with, A/A first; metric real edges + crash count |
| `mp4_box_grow` | Grow missing required MP4 boxes | S | GStreamer qtdemux, empty corpus, edges of ffmpeg-made MP4/MOV/3GP reached, tree without the op |
| `pca_jitter` (needs `--content-novelty-seed` + `--learn-format`) | Latent jitter along the corpus PCA, writes only `data` fields | U | op arena with vs without, on a fixed-record binary format (variable-length text says nothing: expected NULL); A/A first |
| `fat_field_mutate`, `ntfs_record_mutate`, `ext2/ext4_field_mutate`, `zfs_label_mutate`, `tcpip_packet_mutate` | FS image / packet structure, checksums repaired | S | needs fs/net targets (e2fsprogs, ntfs-3g, lwIP); masked vs live |
| `ldpc_fix` (`--ldpc-alist`), `turbo_fix` (`--turbo-k`) | ECC codeword repair / error injection | N | needs a decoder target (aff3ct, liquid-dsp); op vs none |
| `mkv_elem_grow`, `avi_chunk_grow` | Grow missing Matroska elements / AVI chunks | S | GStreamer, empty corpus, edges of ffmpeg-made MKV/AVI reached; AVI needs the harness drain fix first |
| `parity_lock` / `parity_break` | Parity-preserving flips | S | needs a 7E1 / DES-key target |
| Line codes (`--op-line-code`) | Manchester/HDLC/COBS re-encode | S | needs a line-code target |
| `literal_mismatch` + frontier (`tools/frontier.py`) | Literal-chain gap op | N | `--reps 3`, frontier counts as metric |
| `gradient_descent` NUMERIC | Trace-cmp objective | N | +1056 edges p=0.29; ~45 seeds |
| `coupled_pair` (`--byte-interaction`) | Interacting byte pairs | S | fuzzgoat; tune top-K |
| `hmm_segment` + span positions (`--field-hmm`) | Viterbi field spans | N | fuzzgoat noasan 20 seeds x 10k: edges W9 L11 McNemar p=0.82, med -21.5; A/A `field-hmm-ctl` W9 L11 p=0.82, med -8 (clean). eps med 753 vs 845 (ctl 817). PNG kill criterion (field_map truth, 104 PNGs) failed: ~700 spans/seed vs ~17 true cuts; F1 0.028 vs random 0.026 exact, worse than random at ±1. Null; over-segments. Drop or retry with sticky transitions / min span length |
| Weizz tags (`--weizz-tags`, arm `weizz-tags`) | Passive cmplog tags + field/chunk/repair ops | N | FFmpeg 9.0.2 ledger #147: NULL on real edges (11/9, Wilcoxon p=0.81, med +280 of 23,184), CPU +43% (p=1.9e-6), A/A clean. Owed: profile the CPU cost first, then fuzzgoat (Rule 52) and a nested-chunk target |
| Grimoire (`--grimoire`) | Generalised input splicing | U | text target (grep/sqlite) |
| `op_append` (`--op-append`) | Append one record | U | needs linear-instruction target |
| `taint_boost` / `--priming-check` | Revizor input boosting; primed-id filter | U | `--colorize` with / without |
| `--cov-retry N` | Stable-only admission and stable-preserving trim (Jackalope) | U | N=0 / 2 / 4 on a flaky target; corpus reproducibility, execs per find; A/A control first |
| `fsm_regen` (`--fsm`) | FSM regeneration | S | n=1 smoke; needs state-machine target |
| Live format seeds (`--learn-format`) | 32 field variants per 5000 execs | U | queue on vs off; sweep interval |
| `wfc_reorder_learned` (`--wfc`) | WFC reorder, now learning | U | isobmff/riff (ffmpeg) |
| Gravity splice (`--splice-donor gravity`) | Gravity-model donor choice | N | fit never refit; log refits or retire |
| BMP WFC budget | Lower `BMP_WFC_MAX_TOTAL` | U | BMP target |
| Det arith 1..35, 16/32-bit | AFL deterministic arith | U | vs previous commit |

## Solvers and checksums

| Feature (switch) | What | St | A/B owed |
|---|---|---|---|
| Derived compares (`--derived-cmp`) | Fit compare operand from input bytes (affine / poly / exponential / GF(2)-quadratic) | S | fuzzgoat, png, sqlite; cost per admitted seed |
| Affine mod (`--affine-mod`) | Solve ring-affine compares | S | share of seeds that spend it for nothing |
| I2S fixpoint (`--i2s-fixpoint`) | Iterate I2S patches to self-consistency | S | fuzzgoat |
| Impossible prune (`--impossible-prune`) | Drop redqueen patches doomed by an earlier pin or disproved by a run; per-seed sieve | N | ledger #249-#252: null on fuzzgoat_tcg and png_tcg, 2 corpora × 20 seeds × 10k (pooled 38W/37L). Prunes 35-453 patches per 5k execs of ~1.3k-2.8k found. Owed: a target where redqueen patches dominate progress (magic chains, checksums) or a longer budget |
| Encoding coverage | Decoder-layer Redqueen encoders | S | vs previous commit (+29% Redqueen cost) |
| LFSR keystream (`--rq-lfsr-key`) | Redqueen through PRBS / 802.11 / USB 3 scrambler keystreams | U | needs a scrambler gate target; 14x Redqueen call cost |
| Guessed XOR key (`--rq-xor-guess`) | Redqueen through a 2-40 byte XOR key guessed from the input | U | needs a whole-input XOR gate target; ~0.5 ms per keyed input |
| S-box encoder (`--rq-sbox`) | Redqueen through the target's own byte S-boxes | U | needs a gate target comparing `S[x]` to a constant; +18% Redqueen call cost with 3 tables |
| FNV / CRC inverses (`fnv1a_*`, `crc32_*`), fake-novelty penalty | Hash preimages; BranchTrap defeat | S | no target |
| Checksum sites (`--checksum-sites`) | Locate + repair checksum fields | U | png/zlib/gzip |
| Adler patch, linear checksums, `null_lattice` | Integer checksum recovery | S | zlib/PNG target |
| COMPCOV levels | Compare-progress marks | N | png/ffmpeg null; fuzzgoat owed |

## Coverage, corpus, runtime

| Feature (switch) | What | St | A/B owed |
|---|---|---|---|
| Exact set cover (`minimize --exact-cover-nodes`) | Branch-and-bound after greedy in the set-cover prune; never more seeds than greedy | S | synthetic zipf (60x300, 150x1000, 400x3000; 30 each): fewer seeds 1/90, all proven, +0.3 ms. Owed: seeds kept and bytes on saved real corpora (fuzzgoat, png_read, FFmpeg) vs greedy; `full-cover` is not wired (pool is per-batch greedy picks) |
| Value profile (`--value-profile on/stall`) | `popcount(a^b)`, `bitlen|a-b|` per cmp site as synthetic edges | U | fuzzgoat `--cmplog` build, `on` and `stall` vs off, 20 seeds + A/A; metric real edges on a non-marking replay (marks inflate campaign edges) |
| Cmplog record cap + campaign dedup (`--cmplog-site-cap 32 --cmplog-dedup-scope campaign`, arm `cmp-cap-dedup`) | Per-site record cap per drain; dedup table kept across drains | N | NULL on both: fuzzgoat_tcg ledger #138, FFmpeg 9.0.2 #139 (9/11, p=0.93; CPU −9% median, p=0.14). Owed only if CPU matters: a cpu_user rerun at ≥ 40 seeds on FFmpeg. |
| Stack-depth novelty (`--stack-depth-max`, arm `stack-depth-max`) | Admit a clean run deeper than the campaign max (honggfuzz) | N | FFmpeg 9.0.2 NULL (ledger #148: 11/9, p=0.70; A/A clean); 7 admissions per 3k execs. Owed: a recursive-parser target (expression grammar, nested containers), fuzzgoat (Hard Rule 52) |
| Edge clusters (`--edge-clusters`) | Class rarity + near-miss bonus | N | fuzzgoat null; FFmpeg/png |
| Delta corpus store (`--delta-corpus`) | Children as delta records, keyframe every 20 hops | S | storage only: FFmpeg (large seeds) disk bytes + eps vs off, A/A control |
| Inline sancov modes | `inline-8bit-counters`, `inline-bool-flag` | N | −23/−38 edges; fold buckets, 20×20k rerun |
| Shim bit tricks | SWAR fold, masked probe, `bit_compress` | S | rebuild + fuzzgoat calibration |
| Map size 2^16 vs 2^19 | Map size from observed edges | U | interleaved A/B + A/A on ffmpeg |
| FFmpeg coverage-first build | Parsers/bsfs, `--disable-asm` | U | edges vs old flags; exec/s |
| Zipf veto | Saturation-gate veto on Zipf tail | U | needs a CLI toggle and a saturating target |
| Joint liveness (`--joint-liveness`) | Block-sensitivity region probing | S | DEAD→LIVE flips on png/gzip/sqlite |
| Negative bloom single hash (`--negative-bloom`) | One digest for both blooms | S | exec/s on large inputs |
| xxhash removal (`key16`, `hash64`) | In-house hashes | S | exec/s |
| MinHash LSH layout | Compact buckets | S | exec/s |
| Two-stack `RunningMoments` | Windowed moments | S | exec/s |
| Resume SHM novelty | Skip seed rerun on `--resume` | U | start-to-first-round time, edges |
| `reset_bitmap()` drop | Skip redundant memset | U | exec/s in direct mode |
| Auto-dict + `--crash-explore` | Byteflip tokens; AFL `-C` | U | fuzzgoat |
| Respawn backoff (`--respawn-backoff`) | Pace quick target deaths 20 ms..1 s; 16 in a row abort (soksolv) | U | healthy fuzzgoat (clang) exec/s vs baseline, 20 seeds + A/A; a dies-at-start target: breaker fires, CPU bounded |
| Pool drift (`--pool-drift`) | `dH`/`JS` of the pool | U | calibrate against edge curve |
| PLL (`--pll`) | Lock transitions vs stalls | U | ≥ 3 targets before a consumer |
| Shm write guard (`--shm-write-guard pkey`) | PKU-protected SHM | U | needs PKU host |
| Markov plateau null | iid-context JS threshold | U | plateau rate before/after |
