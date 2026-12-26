# A/B pending — feature register

Every shipped feature still owed an A/B, or whose A/B was inconclusive. Source:
open items in `docs/TODO.md` (2026-10-22); mechanism detail in `docs/DEEP_DIVE.md`.
Close a row in the commit that records the result: a row in `docs/AB_LEDGER.md`
(Hard Rule 59), plus DEEP_DIVE + TODO.

## Protocol (applies to every row)

- Target: clang-built FFmpeg first (`--set ffmpeg`, Hard Rule 52), also for rows below that name fuzzgoat only as the calibration target; format targets where noted.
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
| Seed stage (`--stage-execs K`) | One pick serves up to K execs, sized by perf score | S | fuzzgoat exe K=8 vs 1, 8 paired reps: wall -5% (8/8, p=0.008; A/A 4/8), edges unchanged (p=0.73). FFmpeg K=8, 10k execs: cpu -20 to -26%, edges -3 to -13% per exec; default kept at 1 (ledger #269, #270). At equal CPU time, empty corpus, 16 seeds: edges 5/11, -4.8%, p=0.21; default flip to 8 rejected (#271, #272). Open: the A/V-corpus half, seeds 711-718 (#274); K in {4, 16} |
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

## Default reruns (frozen 2026-12-26, before any result)

Historical rows whose setting is on by default today and still switchable.
Rule for wave 1: FFmpeg 9.0.2 noasan, tree `41b62ac0`, 120 s own CPU per run,
seeds 801-808 (empty corpus) and 901-908 (8 generated A/V files). Metric real
edges, each arm vs the mean of two default runs; Wilcoxon signed-rank over the 16
pairs, Holm over the 6 arms, alpha 0.05. A default is challenged only if the
alternative wins and its median is > 0 on both corpora, with a clean A/A.
Otherwise it stays.

Amended 2026-12-26: seeds 901-908 ran on an empty corpus (the A/V files were not
in `corpus/seeds/`). They are left out of the verdict; seeds 911-918 replace them,
with the driver checking that every file loaded. The empty-corpus half and the
void half had been read by then; arms, metric and rule are unchanged.

Wave 2, frozen 2026-12-26 before any result: tree `41b62ac0`, 120 s per run (wall
for the forkserver executable, own CPU for `--ga`), 8 seeds on an empty corpus and
8 on 9 generated A/V files that differ from wave 1's (forkserver 1001-1008 and
1011-1018, GA 1021-1028 and 1031-1038). Each alternative vs the mean of two
default runs, same test and rule as wave 1, Holm over the 2 arms.

| Wave | Arm vs default | Reruns |
|---|---|---|
| 1 | `-M 8` vs `-M 1` | #28, #29 |
| 1 | `literal_mismatch` dropped | #31, #32 |
| 1 | `cmp_solve` dropped | #149 |
| 1 | `ratio_flip_e2..e5` dropped | #173 |
| 1 | `--cmplog-records shm --cmplog-dedup-scope campaign` vs text, drain | #145, #150, #152 |
| 1 | `--map-size 8192` vs auto | #101, #102 |
| 2 | `--no-forkserver` vs forkserver, executable, equal wall time | #24 |
| 2 | `--ga --ga-crossover-rate 0` vs `--ga` | #126 |
| 3 | needs a source revert: trim share, seed-weight trigger, background GDB, edge cap | #140, #146, #77, #65, #97 |

## Reruns of the historical ledger

One entry per `docs/AB_LEDGER_HISTORICAL.md` row (#1-#262), copied 2026-12-25. Arm
and old design only: the old numbers stay in the ledger. Target per the protocol
above; where the old design is target-free (microbenchmark, synthetic), rerun it
as designed. Close with a `docs/AB_LEDGER.md` row that says `supersedes #N`, and delete the entry.

| Arm vs base | Old target · design | St | A/B owed |
|---|---|---|---|
| #1 cost Boltzmann energy vs count | png_read.so · 10 seeds × 3 reps × 10k, time-paired, `--lock-single-thread` | U | rerun; was NULL-BOUNDED (< ~5 edges) (2026-08-30) |
| #2 cost Boltzmann energy vs count | jpeg_read.so · 10 seeds × 3 reps × 10k | U | rerun; was NULL-BOUNDED (< ~5 edges) (2026-08-30) |
| #3 cost Boltzmann energy vs count | grep_read.so · 20 seeds × 3 reps × 10k | U | rerun; was NULL-BOUNDED (< ~10 edges) (2026-08-30) |
| #4 `--shaped-reward` vs `--elo` | fuzzgoat noasan clang-scov · 12 seeds × 2k | U | rerun; was NULL (2026-09-20) |
| #5 `--shaped-reward-floor 0.25` vs `--elo` | fuzzgoat noasan · 12 × 2k | U | rerun; was NULL (2026-09-20) |
| #6 `--continuum-reward` vs `--elo` | fuzzgoat noasan · 12 × 2k | U | rerun; was NULL (2026-09-22) |
| #7 `--dirichlet-alpha learned` vs fixed | fuzzgoat · 3k execs | U | rerun; was LEAN- (2026-09-25) |
| #8 `--dict-thompson` vs off | fuzzgoat · 3k execs | U | rerun; was LEAN- (2026-09-25) |
| #9 `pos-fibonacci` vs `baseline` | png_read_noasan · 20 × 10k | U | rerun; was VOID (2026-09-26) |
| #10 `pos-fibonacci` vs `baseline` (after 42ac183) | png_read_noasan · 20 × 10k | U | rerun; was NULL (2026-09-26) |
| #11 `pos-fibonacci` vs `pos-round-robin` (after 42ac183) | png_read_noasan · 20 × 10k | U | rerun; was NULL (2026-09-26) |
| #12 `pos-round-robin` vs `baseline` (after 42ac183) | png_read_noasan · 20 × 10k | U | rerun; was NULL (2026-09-26) |
| #13 `--splice-donor gravity` vs uniform | fuzzgoat; container_signal | U | rerun; was NULL (2026-09-26) |
| #14 `elo-alphabeta` vs `elo-mcts` | png_read_noasan · 20 × 10k | U | rerun; was NULL (2026-09-27) |
| #15 `elo-op-minimax` vs `elo` | png_read_noasan · 20 × 10k, 3 shards on 4 cores | U | rerun; was NULL (2026-09-27) |
| #16 `wall-order` vs `baseline` | png_read_noasan · 20 × 10k | U | rerun; was LEAN- (2026-09-27) |
| #17 `minimax-select` vs `minimize-2k` | png_read_noasan · 20 × 10k | U | rerun; was NULL (2026-09-27) |
| #18 `inline-8bit-counters` vs `trace-pc-guard` | fuzzgoat asan · 10 × 5k, oracle replay | U | rerun; was LOSS (2026-09-27) |
| #19 `inline-bool-flag` vs `trace-pc-guard` | fuzzgoat asan · 10 × 5k, oracle replay | U | rerun; was LOSS (2026-09-27) |
| #20 `+trace-loads,trace-stores` vs `trace-pc-guard` | fuzzgoat asan · 10 × 5k | U | rerun; was NULL (2026-09-27) |
| #21 `+pc-table` vs `trace-pc-guard` | fuzzgoat asan · 10 × 5k | U | rerun; was NULL (2026-09-27) |
| #22 COMPCOV L2 vs L0 | png_read_tracecmp (hand-built) · 10 × 10k, real-edge replay | U | rerun; was NULL (2026-09-27) |
| #23 COMPCOV L2 vs L0 | ffmpeg_read_nosan · 12 × 2k, real-edge replay | U | rerun; was NULL (edges); corpus bloat (2026-09-27) |
| #24 forkserver vs `--no-forkserver` | fuzzgoat asan · 10 × 90 s | U | rerun; was WIN (2026-10-03) |
| #25 `--entropic-seed` vs default | fuzzgoat | U | rerun; was NULL (2026-10-03) |
| #26 `--consolidated-prior blup` vs fixed | fuzzgoat noasan · 6 × 3k | U | rerun; was NULL (2026-10-07) |
| #27 pattern tables vs table commit reverted | fuzzgoat nosan clang · 8 seeds × 10k, order alternated | U | rerun; was NULL (2026-10-14) |
| #28 `-M 1` vs `-M 8` | fuzzgoat asan · 20 × 20k | U | rerun; was WIN (default now 1) (2026-10-15) |
| #29 `-M 1` vs `-M 8` | png · 20 × 20k | U | rerun; was NULL (edges); WIN (eps) (2026-10-15) |
| #30 `gradient_descent` NUMERIC vs base | ffmpeg 9.0.2 asan · 8 × 3k | U | rerun; was LEAN+ (~45 seeds owed) (2026-10-16) |
| #31 `literal_mismatch` on vs off | fuzzgoat noasan · 4 × 20k | U | rerun; was NULL (n=4) (2026-10-17) |
| #32 `literal_mismatch` on vs off | FFmpeg 9.0.2 noasan · 4 × 20k | U | rerun; was NULL (2026-10-17) |
| #33 `--frontier-bin` seed arm vs default | png_read · — | U | rerun; was NULL (2026-10-17) |
| #34 `--frontier-bin` seed arm, no Elo, vs default | FFmpeg | U | rerun; was LEAN- (2026-10-17) |
| #35 `--frontier-bin` under `--elo all` vs `--elo all` | FFmpeg | U | rerun; was NULL (2026-10-17) |
| #36 `pos_centroid` vs uniform | FFmpeg 5k · 5 reps | U | rerun; was NULL (2026-10-17) |
| #37 `--edge-clusters` vs default | fuzzgoat · `--reps 3` | U | rerun; was NULL (2026-10-17) |
| #38 `seed-dpp` vs `baseline` | fuzzgoat · 20 seeds | U | rerun; was LEAN- (2026-10-22) |
| #39 `--stage-execs 8` vs 1 | fuzzgoat asan direct_lite · 3 reps × 20k | U | rerun; was NULL (2026-10-25) |
| #40 `--stage-execs 8` vs 1 | fuzzgoat nosan exe · 8 reps × 20k | U | rerun; was WIN (wall); NULL (edges) (2026-10-25) |
| #41 `elo-reactive` vs `elo-gradient` | FFmpeg 9.0.2 noasan · 10 × 10k | U | rerun; was NULL (2026-10-25) |
| #42 `--novel-crash-reward` vs default | fuzzgoat noasan · 20 × 10k | U | rerun; was NULL (2026-10-26) |
| #43 `--novel-crash-reward` vs default | fuzzgoat noasan · 20 × 50k | U | rerun; was NULL (2026-10-26) |
| #44 `--seed-residual` vs `--elo` | fuzzgoat noasan trace-pc-guard · 24 × 2k | U | rerun; was EXPLORATORY · NULL (2026-10-27) |
| #45 `--op-credit` vs `--elo` | fuzzgoat noasan · 24 × 2k | U | rerun; was EXPLORATORY · LEAN+ (2026-10-27) |
| #46 `--novel-crash-reward` (abort) vs `abort-crash` | FFmpeg 9.0.2 `--set ffmpeg` · 3k, 20k | U | rerun; was VOID (no signal) (2026-10-29) |
| #47 `--novel-crash-reward` (abort) vs `abort-crash` | FFmpeg 8.0.3 seeded (`vpk_div0`) · 20 × 10k | U | rerun; was NULL (2026-10-29) |
| #48 `--seed-branch-scheduler` vs `elo` | `fuzzgoat_katz` · 20 × 10k | U | rerun; was LEAN+ (2026-10-29) |
| #49 `--field-hmm` vs default | fuzzgoat noasan · 20 × 10k | U | rerun; was NULL (2026-10-29) |
| #50 `elo-tang` vs `elo` | fuzzgoat noasan · 20 × 10k | U | rerun; was NULL (2026-10-31) |
| #51 `elo-tang-residual` vs `elo` | fuzzgoat noasan · 20 × 10k | U | rerun; was NULL (2026-10-31) |
| #52 `elo-tang-residual` vs `elo-tang` | fuzzgoat noasan · 20 × 10k | U | rerun; was NULL (2026-10-31) |
| #53 shim plain touched OR while single-threaded vs always atomic | standalone 600-block `.so`, 8192 map, bitmap on, pinned, layout pinned · 40 alternating pairs × min-of-15 | U | rerun; was WIN (2026-10-31) |
| #54 protected `__afl_area`/`__afl_prev_loc` vs default visibility | same `.so`, no `-Bsymbolic`, bitmap off, layout pinned · 40 pairs | U | rerun; was NULL (2026-10-31) |
| #55 rows 53+54 shim vs master shim | fuzzgoat nosan exe, forkserver, `--touched-scan` · 4 alternating pairs × 20k, `-s 7` | U | rerun; was NULL (2026-10-31) |
| #56 `elo-tang` vs `elo` | FFmpeg 9.0.2 noasan · 10 × 10k, 4 arms in parallel | U | rerun; was NULL (2026-10-31) |
| #57 `elo-tang-residual` vs `elo` | FFmpeg 9.0.2 noasan · 10 × 10k | U | rerun; was NULL (2026-10-31) |
| #58 `elo-tang-residual` vs `elo-tang` | FFmpeg 9.0.2 noasan · 10 × 10k | U | rerun; was NULL (2026-10-31) |
| #59 rows 53+54 shim vs pre-merge shim (`c1e96ff`) | fuzzgoat clang ASAN `.so`, direct_lite, `--touched-scan` · 4 alternating pairs × 20k, `-s 7` | U | rerun; was NULL (2026-10-31) |
| #60 cfp-keyed ctx-cache hit vs ra-only cache | standalone 600-block `.so`, 20 calls/exec, 8192 map, layout pinned · 40 alternating pairs | U | rerun; was NULL (2026-10-31) |
| #61 latched generation tag vs `*__afl_gen_word` per edge (prototype) | same bench | U | rerun; was NULL (2026-10-31) |
| #62 cfp-keyed ctx-cache hit vs master shim | fuzzgoat clang ASAN `.so`, direct_lite, `--touched-scan` · 4 alternating pairs × 20k, `-s 7` | U | rerun; was NULL (2026-10-31) |
| #63 `-fno-jump-tables` vs master | fuzzgoat clang ASAN `.so`, direct_lite · 10 seeds × 10k, arms interleaved, oracle replay (both builds' nosan `.so`) | U | rerun; was NULL (2026-10-31) |
| #64 `-fno-jump-tables` vs master | FFmpeg 9.0.2 noasan clang `.so`, direct_lite · 10 seeds × 10k, 3 WAV seeds, arms interleaved, oracle replay (both builds) | U | rerun; was LEAN- (2026-10-31) |
| #65 background GDB crash replay vs inline | fuzzgoat clang ASAN `.so`, direct_lite, fresh crash dir · 8 reps × 20k, master/branch/master interleaved | U | rerun; was WIN (2026-10-31) |
| #66 input-free gates every 64 calls + geometric trickle vs per-call gates + per-format coins | fuzzgoat clang ASAN `.so`, direct_lite, fresh crash dir · 8 reps × 20k, master/branch/master interleaved | U | rerun; was NULL (2026-10-31) |
| #67 availability gate cadence + geometric trickle vs master | FFmpeg 9.0.2 noasan clang `.so` (full components), direct_lite, 3 WAV seeds, fresh crash dir · 8 reps × 10k, master/avail/head/master2 interleaved | U | rerun; was NULL (2026-10-31) |
| #68 Katz observe/energy only with a consumer vs always (on top of row 67) | FFmpeg 9.0.2 noasan clang `.so` (full components), direct_lite, 3 WAV seeds, fresh crash dir · 8 reps × 10k, master/avail/head/master2 interleaved | U | rerun; was NULL (2026-10-31) |
| #69 rows 67+68 together vs master | FFmpeg 9.0.2 noasan clang `.so` (full components), direct_lite, 3 WAV seeds, fresh crash dir · 8 reps × 10k, master/avail/head/master2 interleaved | U | rerun; was LEAN+ (2026-10-31) |
| #70 fluctuation edge set only with the tracker vs always built (on top of rows 67+68) | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 8 reps × 10k, katz/head/katz2 interleaved | U | rerun; was NULL (2026-10-31) |
| #71 Katz consumers + lazy fluctuation edges vs availability cadence alone | fuzzgoat clang ASAN `.so`, direct_lite, fresh crash dir · 8 reps × 20k, avail/head/avail2 interleaved | U | rerun; was WIN (2026-10-31) |
| #72 edge first-seen from the scan's new ids vs full-set superset test | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 10 reps × 10k, master/fs/master2 interleaved | U | rerun; was LEAN+ (2026-10-31) |
| #73 edge first-seen from the scan's new ids vs full-set superset test | fuzzgoat clang ASAN `.so`, direct_lite, fresh crash dir · 8 reps × 20k, master/fs/master2 interleaved | U | rerun; was NULL (2026-10-31) |
| #74 cmplog CMP-line parse cache across drains vs re-parse | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 10 reps × 10k, fs/cp/fs2 interleaved | U | rerun; was LEAN+ (2026-11-01) |
| #75 seed-weight recompute on max(20, 5% of corpus) growth vs fixed +20 | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 10 reps × 10k, master/wg/master2 interleaved | U | rerun; was NULL (2026-11-01) |
| #76 seed-weight recompute on max(20, 5% of corpus) growth vs fixed +20 | fuzzgoat clang ASAN `.so`, direct_lite, fresh crash dir · 8 reps × 20k, master/wg/master2 interleaved | U | rerun; was NULL (2026-11-01) |
| #77 seed-weight recompute on max(20, 5% of corpus) growth vs fixed +20 (supersedes #75) | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 12 reps × 20k (seeds 111-122), master/wg/master2 interleaved | U | rerun; was NULL (2026-11-01) |
| #78 availability cadence + Katz consumers vs master (supersedes #69) | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 12 reps × 20k (seeds 131-142), base/arm/base2 in fixed order; container restart mid-run, resumed at rep 35; base2 rep 34 ran at half speed | U | rerun; was LEAN+ (wall); edges VOID (2026-11-01) |
| #79 edge first-seen from the scan's new ids vs full-set superset test (supersedes #72) | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 12 reps × 20k (seeds 151-162), arm order rotated per rep | U | rerun; was NULL (2026-11-01) |
| #80 cmplog CMP-line parse cache across drains vs re-parse (supersedes #74) | FFmpeg 9.0.2 noasan clang `.so`, direct_lite, 3 WAV seeds, fresh crash dir · 12 reps × 20k (seeds 171-182), arm order rotated per rep | U | rerun; was NULL (2026-11-01) |
| #81 `"m"`-operand `__afl_raw_load` vs HEAD `735ea314` | clang 18 microbench, leaf fast path, 150 guards/run, 6 cases · 40 interleaved rounds, base2 = identical HEAD copy | U | rerun; was NULL (single layout; did not replicate, see #86) (2026-11-02) |
| #82 HEAD `735ea314` vs `ba6cf7e` (regression record) | same harness and run as #81 | U | rerun; was LOSS (chain-healthy only; hit-const/junk did not replicate, see #87) (2026-11-02) |
| #83 drop `cur >= main_lo` from cfp gate vs P1 (#81 arm) | same harness · 40 rounds, host drifting, no own A/A | U | rerun; was NULL (mixed) (2026-11-02) |
| #84 packed hot-globals struct vs P1 | same harness · 40 rounds, no own A/A | U | rerun; was NULL (2026-11-02) |
| #85 `aligned(64)` on guard entry vs HEAD | same harness, 7 commits patched · 25 rounds | U | rerun; was NULL, reverted (2026-11-02) |
| #86 `-D__AFL_PROBE_MSI=1` vs linear probe, `probe` mode load 0.77 | shim-micro-benchmark · 2^18 entries, 20M iters × 3 reps min, 9 rounds, arm order rotated, clang -O2, 1 core, host drifting | U | rerun; was LOSS (2026-11-03) |
| #87 MSI vs linear, `probe` mode load 0.13 | shim-micro-benchmark · 2^18 entries, 20M iters × 3 reps min, 9 rounds, arm order rotated, clang -O2, 1 core, host drifting | U | rerun; was NULL (2026-11-03) |
| #88 MSI vs linear, `full` mode load 0.13 | shim-micro-benchmark · 2^18 entries, 20M iters × 3 reps min, 9 rounds, arm order rotated, clang -O2, 1 core, host drifting | U | rerun; was NULL (2026-11-03) |
| #89 MSI vs linear, `full` mode load 0.77 | shim-micro-benchmark · 2^18 entries, 20M iters × 3 reps min, 9 rounds, arm order rotated, clang -O2, 1 core, host drifting | U | rerun; was NULL (2026-11-03) |
| #90 MSI vs linear, in-run, default map (load 0.5-0.6%) | fuzzgoat_read clang sancov, forkserver, `--no-deterministic`, 8 × 20k execs, arm order rotated, 1 core | U | rerun; was NULL (2026-11-03) |
| #91 MSI vs linear, in-run, `--map-size 1024` (load ~0.7) | same, 8 × 20k execs | U | rerun; was NULL (2026-11-03) |
| #92 new default build (MSI arm compiled out) vs pre-change HEAD, `probe`/`full` loads 0.13 and 0.77 | shim-micro-benchmark, 7 rounds min-of-N, 3 arms rotated | U | rerun; was NULL (2026-11-03) |
| #93 `FFMPEG_PROBESIZE` 1 MiB -> 64 KiB / 32 KiB / 16 KiB, ms per call | `ffmpeg_read` + shim linked to vendored FFmpeg 9.0.2 sancov (reduced components), synthetic 2 s clips, 15 reps per file, 1 core, arms run back to back (no rotation, no W/L) | U | rerun; was WIN on wav (PCM_S16LE probe); NULL elsewhere; edges not measured (2026-11-03) |
| #94 `--packed-edges` (b0bd4f3, always packed; run 11-01) vs master | fuzzgoat_read_noasan.so clang, direct_lite, fresh corpus + crash dir · 8 reps × 20k, master/head/master2 interleaved | U | rerun; was NULL (2026-11-04) |
| #95 `--packed-edges` (b0bd4f3, always packed; run 11-01) vs master | FFmpeg 9.0.2 noasan clang `.so` (full components), direct_lite, 14 crafted 8.0.3 seeds, fresh dirs · 6 reps × 10k, master/head/master2 interleaved | U | rerun; was NULL (2026-11-04) |
| #96 `_all_edges` key view of `_edge_total` (c60e1ea) vs 8fb6ce8 | synthetic `ShapleyAttribution.record`, 264 ops, 300 records, min of 7 · 2 rounds, arms alternated | U | rerun; was EXPLORATORY (2026-11-04) |
| #97 batch Misra-Gries edge cap (fd4b478) vs drop-rarest-half (c60e1ea) | same harness; steady/big(30k pool)/churn | U | rerun; was EXPLORATORY (2026-11-04) |
| #98 dense lanes x slots matrix, always on (no Counter phase) vs c60e1ea | same harness, 300 records | U | rerun; was EXPLORATORY (2026-11-04) |
| #99 split record (Counters below FUSED_MIN_WORK, dense above, Python fold) vs c60e1ea | synthetic, record + one read per 2000 execs, thresholds 250/500/1000 | U | rerun; was EXPLORATORY (2026-11-04) |
| #100 keep every edge, Counters -> dense migration (73069d6) vs Misra-Gries master 5715ce0 | synthetic, 1300 records warm + 2000 timed + one read, min of 5 | U | rerun; was EXPLORATORY (2026-11-04) |
| #101 `--map-size 8192` vs auto (524,288, branch-density cap) | png_read_asan.so direct_lite, 4 reps x 10k execs, 3 arms rotated, `-s` = rep; reps 5-6 stopped (sizing change landed mid-run) | U | rerun; was NULL (2026-11-05) |
| #102 ctx inflation 2.0 (8,192 entries, as `--map-size 8192`) vs sqrt(2^8)=16 (32,768) | fuzzgoat_read_asan.so direct_lite, 8 reps x 20k execs, 3 arms rotated, `-s` = rep, `--clock virtual`, wall s/run | U | rerun; was NULL (2026-11-05) |
| #103 `--round-robin` (forced first pass) vs `baseline` | fuzzgoat_read_noasan.so clang · 20 seeds × 10k, rep 1 | U | rerun; was NULL (2026-11-06) |
| #104 `--round-robin` (forced first pass) vs `baseline` | fuzzgoat_read_asan.so clang ASAN (preloaded) · 20 seeds × 10k, rep 1 | U | rerun; was NULL (2026-11-06) |
| #105 `--round-robin` (forced first pass) vs `baseline` | ffmpeg_read_9.0.2_asan.so clang ASAN (preloaded) · 20 seeds × 10k, rep 1, arms run concurrently (3 procs, 4 cores) | U | rerun; was LOSS (2026-11-06) |
| #106 native scan kernels (16f86d8: C gather, virgin/max fold, cmplog drains) vs master 21fabbe | fuzzgoat_read_noasan.so clang, direct_lite, `-D json.dict` · 8 seeds × 2 reps × 20k, arms back to back (master first), metric child cpu_user; reps 1 and 3 overlapped a microbench / apt install | U | rerun; was LEAN+ (2026-11-06) |
| #107 format-mask memo + unchanged-env skip (b5889ec) vs native 16f86d8 | same design, native first | U | rerun; was NULL (2026-11-06) |
| #108 armed seed pickers bound once + batched edge stats (seed picking) vs master 74633da | fuzzgoat_read_noasan.so clang, direct_lite, `-D json.dict` · 4 seeds × 40k, master/branch alternated, order flipped per seed; wrapper timers on `pick_seed` / `_compute_weights` | U | rerun; was WIN (2026-11-06) |
| #109 base-relative caller ctx (`FUZZER_KEEP_ASLR=1`, in-process default since 4cb569a) vs raw (`=0`) | fuzzgoat_read_asan.so clang, direct_lite, `-D json.dict` · 6 seeds × 20k, raw/rel/rel2 alternated, order flipped per seed, shared pre-seeded crash dir; metric user CPU | U | rerun; was NULL (2026-11-07) |
| #110 `fs_mi_bump` C kernel for `CrashMITracker.record` + collect-round counter-drain skip (9d8ad91) vs master abffcf1 | fuzzgoat_read_noasan.so clang, direct_lite · 1 seed (`-s 1`) × 5 reps × 100k, master/branch alternated, order flipped per rep; metric user CPU | U | rerun; was LEAN+ (2026-11-07) |
| #111 crash-heavy fixes (e02294d: known-site triage skip, MI rebuild at power-of-two crashes, prune walk skips pruned/) vs master f984ee9 | fuzzgoat_read_noasan.so clang, direct_lite, resumed crash-heavy corpus (copied per run), shared crash dir · seeds 1-5 × 100k, master/branch alternated, order flipped per seed, master2 third; metric user CPU | U | rerun; was LEAN+ (2026-11-07) |
| #112 available() ctx reuse + steady-gate memo, fused `fs_live_fold` (fa91811) vs 251abc6 | fuzzgoat_read_noasan.so clang, direct_lite, fresh corpus and own crash dir per run · seeds 1-6 × 100k, order rotated per seed (M,B,A / A,B,M); metric user CPU. Seed 2 branch run VOID: hung in a glibc main_arena lock after the target's `double free or corruption (out)` abort (1 of 33 runs; master seed 2 completed) | U | rerun; was NULL (2026-11-07) |
| #113 `--colorize` vs default | fuzzgoat_read_noasan.so clang · 20 seeds × 3 reps × 10k, arms run sequentially | U | rerun; was LEAN- (2026-11-07) |
| #114 `--colorize` vs `colorize-ctl` (secondary, not pre-registered) | same run as #113 | U | rerun; was EXPLORATORY (2026-11-07) |
| #115 `--colorize` vs default: re-verdict of #113-#114 | same run | U | rerun; was VOID (2026-11-07) |
| #116 `--clock virtual` vs `--clock wall` | png_read_asan clang, forkserver · 3 seeds × 10k, alternated, one CPU | U | rerun; was EXPLORATORY (2026-11-07) |
| #117 RandPool audit branch vs master (wall time) | fuzzgoat_read_noasan clang · 4 × 20k, `-s 1`, alternated | U | rerun; was NULL (2026-11-08) |
| #118 `--distance-metric reach-prob` vs `harmonic` (`dist-reach` vs `dist-harmonic`) | fuzzgoat_read_dist_asan.so clang, `--set fuzzgoat_dir279` (`--target-functions fuzzgoat.c:279 --schedule aflgo --clock virtual --t-x 0.1`) · 20 seeds × 15k, 3 arms in parallel on 4 cores; metric `tte_bad-free` (first exec of the targeted bad-free, censored at 15,001) | U | rerun; was NULL (2026-11-08) |
| #119 PR #323 (sanitizer death callback, `b4fe847`) vs master before it (`b4fe847^1`) | ffmpeg_read_9.0.2_noasan.so clang, both arms relinked from one recipe (shim only differs), direct_lite · planned 20 seeds × 3 reps × 5k, A/B/A-ctl concurrent per replicate on 4 cores | U | rerun; was VOID (2026-11-08) |
| #120 P1 `"m"` operand vs same HEAD shim without it, layout-randomized | clang 18 microbench, fast path · 8 code layouts (0 to 56 B pad) x 15 interleaved rounds, paired wall-min per layout | U | rerun; was LOSS on chain-const/junk (worse in 6/8), NULL elsewhere; Ir win only (2026-11-10) |
| #121 HEAD `089b92d3` without P1 vs `ba6cf7e`, layout-randomized | same harness as #120 | U | rerun; was LOSS (chain-healthy), ~0 elsewhere (2026-11-10) |
| #122 `crash-cluster` (WL kernel; threshold 0.3-0.9 and spectral linkage) vs stack-signature dedup | fuzzgoat ASAN clang (`build_targets.sh`) + 3 shim variants (fire log, `-D__AFL_CTX_SENSITIVE=0`, both) · 60 crashes (15 per planted bug), budget 200, ground truth = planted bug; `tools/benchmark.py crashcluster` | U | rerun; was EXPLORATORY (no threshold frozen; kernel loses on every row) (2026-11-11) |
| #123 `--alloc-sizes` vs `baseline` | ffmpeg_read_9.0.2_asan.so clang ASAN (preloaded, direct_lite) · run 2026-11-08 · 20 seeds × 10k, 3 arms concurrent on 4 cores; metric `real_edges` (bit-31 ids excluded) | U | rerun; was NULL (2026-11-12) |
| #124 cmplog counter read `_tail_lines` (binary, one split) vs `readlines()` (pre-audit `eb79b351`) | fuzzgoat_read_noasan.so clang 18 · 8 seeds × 10k execs, arms alternated, wrapper timer on `CmplogCollector.collect_counts` | U | rerun; was VOID (2026-11-13) |
| #125 cmplog counter read `_tail_lines` (binary, one split) vs `readlines()` (pre-audit), supersedes #124 | fuzzgoat_read_noasan.so clang 18 · same tree, only `_tail_lines` swapped (sitecustomize); counters SHM forced off (`CmpCounterShm` raises): the text-sidecar fallback is the only path that reads these files, #124 timed the SHM path · 10 seeds × 10k execs, 3 arms sequential, order rotated per seed; wrapper timer on `CmplogCollector.collect_counts`, 10k calls / 20k `_tail_lines` per run | U | rerun; was WIN (fallback path only; default SHM path does not call it) (2026-11-14) |
| #126 `--ga --ga-crossover-rate 0` vs `--ga` (0.7), after seed-key + clone-mutate fixes | fuzzgoat_read_asan.so clang 18 (`build_targets.sh --asan`) · `--set fuzzgoat_asan` 20 seeds × 10k, 3 arms concurrent; threshold McNemar < 0.05 frozen before run | U | rerun; was LOSS (keep crossover) (2026-11-14) |
| #127 `SortedIndex` (S+ tree kernel, numpy below 192 queries) vs `np.searchsorted` in `EdgeCanonicalizer.class_array` / `EdgeClusters.class_index` | synthetic refit (1.5k edges × 120 seeds, 30k × 700), no target · 2 sizes × m 64/256/1000 × 2 methods = 12 cells; fresh probe per call, 200k queries/cell, arms interleaved, min of 9 | U | rerun; was WIN (opt-in `--edge-clusters` paths; in-run check owed: `docs/TODO.md`) (2026-11-14) |
| #128 `--fox-newton` vs baseline (`fox-newton` vs `baseline`) | arith_gates trace-cmp .so (clang 18, `-fsanitize-coverage=trace-cmp,trace-pc-guard -D__AFL_CMPLOG=1`, header build line, `.so`: exe link needs ubsan rt) · 20 seeds × 5k execs, `-c`, 24-zero-byte seed, 3 arms sequential; metric final `shm` edges; no threshold frozen | U | rerun; was LEAN+ (2026-11-15) |
| #129 `--fox-newton` vs baseline (`fox-newton` vs `baseline`) | ffmpeg_read_9.0.2_noasan.so clang 18 (`tools/build_targets.sh --ffmpeg-opts=noasan`, trace-cmp in library objects) · `--set ffmpeg` 20 seeds × 10k, rep 1, 3 arms concurrent on 4 cores; threshold McNemar < 0.05 frozen before run | U | rerun; was NULL (2026-11-15) |
| #130 `EdgeClusters.cluster_of`/`medoid_of` scalar `_class_at` vs `_seen([edge])` batch path | synthetic refit (1.5k edges × 120 seeds, 30k × 700), no target · 2 sizes × 2 methods × 7 interleaved reps, 5k probes/rep (80% seen) | U | rerun; was WIN (no `src/` callers; tests only) (2026-11-15) |
| #131 Walker/Vose alias pick vs cached-prefix `bisect` (`SeedPicker._cdf_pick`) | microbenchmark, n = 100/700/5000 weights · pick and table build timed separately, min of 7 | U | rerun; was EXPLORATORY (rejected on break-even and reproducibility) (2026-11-15) |
| #132 `--ijon` vs off | scratch 24-step corridor maze (`IJON_MAX(pos)`), clang 18 noasan, trace-pc-guard · `--lightweight --no-cmplog`, 30k execs, 4 reps per arm, fixed seed | U | rerun; was EXPLORATORY (2026-11-15) |
| #133 `--ijon` + max queue (`7001fa5`) vs plain; supersedes #132 | scratch 24-step corridor maze, clang 18 noasan, trace-pc-guard; arm binary adds `IJON_MAX(pos)` · `--lightweight --no-cmplog`, seeds 1-10 × 30k execs, 3 arms concurrent on 4 cores; metric: crash (pos 24) reached | U | rerun; was EXPLORATORY (no threshold frozen; toy target) (2026-11-15) |
| #134 `--ijon` vs `baseline` (`ijon` arm; `462ad92`) | ffmpeg_read_9.0.2_noasan.so clang 18 (`tools/build_targets.sh --ffmpeg-opts=noasan`), annotated `IJON_MAX(hash(codec_id), frames decoded)` · `--set ffmpeg` 20 seeds × 10k, rep 1, 3 arms concurrent on 4 cores; threshold McNemar < 0.05 frozen before run | U | rerun; was LEAN+ (edges n.s.; +44% wall at fixed execs, cause unmeasured) (2026-11-15) |
| #135 `--ijon` vs `baseline` (`ijon` arm; `85b7e71`) | fuzzgoat_read_noasan.so clang 18 (`tools/build_targets.sh`), annotated `IJON_MAX` depth per JSON type + object/array length · `--set fuzzgoat` 20 seeds × 10k, rep 1, 3 arms concurrent on 4 cores; threshold McNemar < 0.05 frozen before run | U | rerun; was LEAN- (edges n.s.) (2026-11-15) |
| #136 `ffmpeg_read_9.0.2_ijon` + `--ijon` vs `ffmpeg_read_9.0.2_noasan` `baseline` (`5ced135`) | clang 18; variant adds IJON_SET stream log + output formats, IJON_STATE(demuxer) · 20 seeds × 10k, rep 1, 3 arms concurrent on 4 cores; cells paired across builds by rewriting the variant's target path; metric `blocks` (212044 guard sites in both builds); threshold McNemar < 0.05 frozen before run | U | rerun; was NULL (inside A/A spread) (2026-11-15) |
| #137 C11 + value-profile shim, both off (branch) vs `f16f2db` shim | fuzzgoat_read clang 18 noasan, `-D__AFL_CMPLOG=1`, fuzzgoat.o built `trace-pc-guard,pc-table,trace-cmp` (cmp callbacks live); same Python both arms · 6 pairs × 15k execs, `--seed 1..6`, alternated, idle host; metric wall s (Rule 58 in-run check) | U | rerun; was NULL (inside the A/A spread; wall is coarse: per-exec shim timers not taken) (2026-11-15) |
| #138 `cmp-cap-dedup` (`--cmplog-site-cap 32 --cmplog-dedup-scope campaign`) vs `baseline` (`ae6bcf4`) | fuzzgoat_read_tcg.so clang 18 noasan (trace-cmp in the object) · `--set fuzzgoat_tcg`, 20 seeds × 10k, 3 arms concurrent on 4 cores; threshold frozen in `docs/AB_PENDING.md` (real_edges, Wilcoxon two-sided α 0.05) | U | rerun; was NULL (2026-11-15) |
| #139 `cmp-cap-dedup` (`--cmplog-site-cap 32 --cmplog-dedup-scope campaign`) vs `baseline` (`4bd2bbf`) | ffmpeg_read_9.0.2_noasan.so clang 18 (trace-pc-guard,trace-cmp; 129,561 compare call sites), direct_lite · `--set ffmpeg`, 20 seeds × 10k, 3 arms concurrent on 4 cores; threshold frozen in `docs/AB_PENDING.md` (real_edges, Wilcoxon two-sided α 0.05) | U | rerun; was NULL (2026-11-15) |
| #140 AFL `trim_case` walk (len/2..len/1024, 512-exec budget) vs single `len//2` cut (`80f99e2`) | fuzzgoat_read_noasan clang 18, exe · 3 pairs × 20k execs, `--seed 1..3`, alternated, fresh corpus from fuzzgoat `in/`; metric wall s (Rule 41 in-run check), also corpus bytes and edges; no threshold frozen | U | rerun; was EXPLORATORY (wall inside the A/A spread; n=3) (2026-11-15) |
| #141 `cmp-rec-shm` (`--cmplog-records shm`) vs `baseline` (`53b0b95`) | fuzzgoat_read_tcg.so clang 18 noasan · `--set fuzzgoat_tcg`, 20 seeds × 10k, 3 arms concurrent on 4 cores; threshold frozen in `docs/AB_PENDING.md` (real_edges, Wilcoxon two-sided α 0.05) | U | rerun; was NULL (CPU LEAN+) (2026-11-15) |
| #142 `cmp-rec-shm` (`--cmplog-records shm`) vs `baseline` (`53b0b95`) | ffmpeg_read_9.0.2_noasan.so clang 18 (129,561 compare call sites), direct_lite · `--set ffmpeg`, 20 seeds × 10k, 3 arms concurrent on 4 cores; same frozen threshold | U | rerun; was LEAN- (2026-11-15) |
| #143 `cmp-rec-shm` (`--cmplog-records shm`; site index sized per target, shared record array, 1024 per site) vs `baseline` (`c2f9bf5`); rerun of #142 | ffmpeg_read_9.0.2_noasan.so clang 18 (132,959 trace-cmp call sites → 524,288 slots), direct_lite · `--set ffmpeg`, 20 seeds × 10k, 3 arms concurrent on 4 cores; threshold frozen in `docs/AB_PENDING.md` | U | rerun; was VOID (broken oracle: A/A significant) (2026-11-15) |
| #144 `cmp-rec-shm` (`--cmplog-records shm`) vs `baseline` (`94f7740`); supersedes #143 | ffmpeg_read_9.0.2_noasan.so clang 18 (132,959 trace-cmp call sites → 524,288 slots), direct_lite · `--set ffmpeg`, 20 seeds × 2 reps × 10k, 4 arm processes concurrent, rep 1 start order reversed, paired per (seed, rep), n=40; threshold frozen in `docs/AB_PENDING.md` (`94f7740`) | U | rerun; was NULL (2026-11-15) |
| #145 `cmp-rec-shm-campaign` (`--cmplog-records shm --cmplog-dedup-scope campaign`) vs `baseline` (`94f7740`) | same run as #144 | U | rerun; was NULL (CPU secondary: −5%, p=0.038) (2026-11-15) |
| #146 trim exec share 0.25 (branch) vs `da6c49d` (uncapped walk) and `80f99e2` (pre-walk single cut) | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite · seeds 1, 2 × 90 s wall, 3 builds concurrent on 4 cores; metric fuzz execs in 90 s (Rule 58 in-run check); no threshold frozen | U | rerun; was EXPLORATORY (regression ~12-100x in `da6c49d` is far outside any run spread; branch vs `80f99e2` inside noise at n=2) (2026-11-16) |
| #147 `weizz-tags` (`--weizz-tags`) vs `baseline` (`87da582`) | ffmpeg_read_9.0.2_noasan.so clang 18 (trace-pc-guard,trace-cmp), direct_lite · `--set ffmpeg`, 20 seeds × 10k, 3 arms concurrent on 4 cores; threshold frozen in `docs/AB_PENDING.md` (real_edges, Wilcoxon two-sided α 0.05). Mechanism live (seed 0 rerun): 1901/1971 seeds tagged, weizz ops 1134 of 40552 applications | U | rerun; was NULL (edges); CPU cost significant (2026-11-16) |
| #148 `stack-depth-max` (`--stack-depth-max`) vs `baseline` (`d03b068`) | ffmpeg_read_9.0.2_noasan.so clang 18 (trace-pc-guard,trace-cmp), direct_lite · `--set ffmpeg`, 20 seeds × 10k, 3 invocations on 4 cores; threshold frozen in `docs/AB_PENDING.md` (real_edges, Wilcoxon two-sided α 0.05); trim off in all arms (became opt-in after freezing). Mechanism live (seed 0, 3k): 7 depth admissions, max 44,544 B | U | rerun; was NULL (2026-11-16) |
| #149 `cmp_solve` on (`baseline`, `d03b068`) vs `cmp-solve-off` (same tree, op dropped from registry) | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite · `--set ffmpeg`, 20 seeds × 10k, 3 invocations on 4 cores; threshold frozen in `docs/AB_PENDING.md` (real_edges, Wilcoxon two-sided α 0.05); trim off in all arms. Mechanism live (seed 0, 3k): 70 of 16,525 ops applied, 23 successes | U | rerun; was NULL (2026-11-16) |
| #150 `cmp-rec-shm-campaign` (`--cmplog-records shm --cmplog-dedup-scope campaign`) and `cmp-campaign` (`--cmplog-dedup-scope campaign`, text channel) vs `baseline` (`416dcfb`); confirms #145 with CPU primary | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite, new-coverage trim off (`d03b068`) · `--set ffmpeg`, 20 seeds × 2 reps × 10k, 4 arm processes concurrent, rep 1 start order reversed, paired per (seed, rep), n=40; primary `cpu_user`, Wilcoxon two-sided, Holm over 2 arms, α 0.05, frozen in `docs/AB_PENDING.md` | U | rerun; was WIN (shm+campaign, cpu −12%, no edge loss); NULL (campaign on text) (2026-11-16) |
| #151 new distinct `path_hash` per 1k execs as predictor of edge gain vs placebo (other seed's paths) | fuzzgoat_read_noasan.so clang 18 · 20 seeds × 30k, in-process probe; threshold frozen (AUC ≥ 0.60 on plateau windows, ≥ 20 positives) | U | rerun; was VOID (2026-11-16) |
| #152 `cmp-rec-shm-campaign` and `cmp-campaign` with campaign rescope on pool turnover (`8d63e56`) vs `baseline` (`8324c5d`); same design as #150 | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite, trim off · `--set ffmpeg`, 20 seeds × 2 reps × 10k, 4 arm processes concurrent, rep 1 start order reversed, paired per (seed, rep), n=40; primary `cpu_user`, Wilcoxon two-sided, Holm over 2 arms, α 0.05, frozen in `docs/AB_PENDING.md` | U | rerun; was NULL (both arms): #150's −12% came from never re-sending evicted pairs; once the shim forgets on turnover the saving goes (2026-11-16) |
| #153 `--snapshot-restore globals` and `off` (branch) vs master (`HEAD` before change) | fuzzgoat_read_noasan.so clang 18, direct_lite · 5 seeds × 20k execs, arms run sequentially per seed (master, off, globals, off2); metric wall s (Rule 58 in-run check); no threshold frozen | U | rerun; was EXPLORATORY (all inside A/A spread; no slowdown seen) (2026-11-16) |
| #154 `-F` on forkserver + memfd (branch) vs `-F` spawn + temp file (master `dd14ab8`) | fuzzgoat file-reading build (`targets/fuzzgoat_read.c` non-persistent main), clang 18, no ASAN · 5 seeds × 5k execs, arms sequential per seed (master, branch, branch2); metric wall s and execs/s (Rule 58 in-run); no threshold frozen | U | rerun; was EXPLORATORY (gap 6x the A/A spread, n=5, no frozen threshold) (2026-11-16) |
| #155 `MADV_POPULATE_WRITE` on coverage SHM in each forkserver child vs off | fuzzgoat_read_asan clang 18, forkserver (persistent) · 10 pairs × 3k, ABBA, `taskset -c 2`, metric wall; no threshold frozen | U | rerun; was NULL (2026-11-16) |
| #156 `MADV_POPULATE_WRITE` in forkserver child vs off, forkserver-only timing | fuzzgoat_read_asan · 104 seeds × 21 interleaved rounds, min per-exec; persistent and non-persistent; 8K and 128K maps | U | rerun; was NULL (2026-11-16) |
| #157 `MADV_HUGEPAGE` on private-heap reservation vs off | fuzzgoat_read_noasan.so clang 18, direct_lite · 10 pairs × 20k, ABBA, `taskset -c 2`, metric wall; no threshold frozen | U | rerun; was NULL (2026-11-16) |
| #158 `fixed` (campaign rescope on pool turnover, `2c81e86`) vs `lossy` (no rescope, `925ef4a`), both `--cmplog-records shm --cmplog-dedup-scope campaign`; long-run check of #152 | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite, trim off · `--set ffmpeg`, 10 seeds × 100k, 4 arm processes concurrent (each from its own worktree), paired per seed; 3 container restarts, cells resumed (only complete cells recorded); primary `real_edges`, exact Wilcoxon two-sided α 0.05, frozen in `docs/AB_PENDING.md` | U | rerun; was NULL-BOUNDED (< ~1.7k edges, ~4.6%, at 80% power): no edge cost from never re-sending evicted pairs found at 100k (2026-11-16) |
| #159 `MADV_POPULATE_WRITE` on coverage SHM in each forkserver child vs off, forkserver-only timing | ffmpeg_read_9.0.2_asan clang 18, 524,288-entry map · 28 seeds; persistent 11 rounds (min), non-persistent 2 × 31 rounds paired; child minflt/sys via RUSAGE_CHILDREN | U | rerun; was VOID (control fails); mechanism bound ≤ 0.7 ms of 13 ms sys/exec (2026-11-16) |
| #160 `MADV_POPULATE_WRITE` in forkserver child vs off, end-to-end | ffmpeg_read_9.0.2_asan clang 18, forkserver (persistent) · 10 pairs × 1k, ABBA, `taskset -c 2`, metric wall; no threshold frozen | U | rerun; was VOID (2026-11-16) |
| #161 glibc malloc THP for the harness (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) vs off | ffmpeg_read_9.0.2_noasan.so clang 18, direct_lite · 10 pairs × 3k, ABBA, `taskset -c 2`, rusage; no threshold frozen | U | rerun; was NULL (CPU); sys lower (2026-11-17) |
| #162 coverage SHM on `SHM_HUGETLB` (4 MiB table) vs off | same as #161 | U | rerun; was NULL (2026-11-17) |
| #163 `MADV_HUGEPAGE` on target private heap vs off | same as #161 | U | rerun; was NULL (2026-11-17) |
| #164 all three (#161 + #162 + #163) vs off, first run | same as #161 | U | rerun; was VOID (2026-11-17) |
| #165 all three (#161 + #162 + #163) vs off; supersedes #164 | same as #161 | U | rerun; was NULL (CPU); sys lower (2026-11-17) |
| #166 glibc malloc THP for the harness vs off | fuzzgoat_read_noasan.so clang 18, direct_lite · 10 pairs × 20k, ABBA, `taskset -c 2`, rusage | U | rerun; was NULL (2026-11-17) |
| #167 glibc malloc THP for the harness vs off, fixed-corpus replay | ffmpeg_read_9.0.2_noasan.so, `edge-dump --inprocess-direct`, 1,706 inputs · 20 pairs, ABBA, `taskset -c 2`; edge sets identical in every run; no threshold frozen | U | rerun; was NULL (CPU); sys lower (2026-11-17) |
| #168 coverage SHM on `SHM_HUGETLB` vs off, replay | same as #167 | U | rerun; was NULL (2026-11-17) |
| #169 `MADV_HUGEPAGE` on target private heap vs off, replay | same as #167 | U | rerun; was LEAN+ (rerun owed) (2026-11-17) |
| #170 all three vs off, replay | same as #167 | U | rerun; was NULL (CPU); sys lower (2026-11-17) |
| #171 `MADV_HUGEPAGE` on target private heap (shim build) vs master build, confirmation of #169 | ffmpeg_read_9.0.2_noasan.so clang 18, `edge-dump --inprocess-direct`, same 1,706 inputs · 20 pairs ABBA, `taskset -c 2`; primary CPU, exact sign-flip, two-sided, α 0.05, frozen in the handover before the run | U | rerun; was NULL (does not replicate #169; not shipped) (2026-11-17) |
| #172 same arms as #171, in-run check (Hard Rule 58) | fuzzgoat_read_noasan.so clang 18, direct_lite · 10 pairs × 20k, ABBA, `taskset -c 2`, wall | U | rerun; was NULL (2026-11-17) |
| #173 `ratio_flip_e2..e5` (four zzuf `-r` decade arms) vs the same tree without them | fuzzgoat_read_noasan.so clang 18 `--clang-scov`, `--boltzmann`, `-D dictionaries/json.dict` · 20 seeds × 1 rep × 10k, arms back to back, one CPU, edges | U | rerun; was NULL (2026-11-18) |
| #174 `--distance-metric likelihood` (1/outdeg prior, no counts) vs `harmonic` (`dist-likelihood` vs `dist-harmonic`) | fuzzgoat_read_dist_asan.so clang 18, `--set fuzzgoat_dir279` · planned 20 seeds × 15k, 3 arms in parallel; metric `tte_bad-free` | U | rerun; was VOID (2026-11-19) |
| #175 `--distance-metric likelihood` (observed branch counts, refresh 5k execs) vs `harmonic` (`dist-likelihood` vs `dist-harmonic`); supersedes #174 | fuzzgoat_read_dist_asan.so clang 18 (counter shim), `--set fuzzgoat_dir279` (`--target-functions fuzzgoat.c:279 --schedule aflgo --clock virtual --t-x 0.1`) · 20 seeds × 15k, 3 arms in parallel on 4 cores, code frozen in a worktree (4d85786); primary `tte_bad-free` (censored at 15,001), McNemar exact, α 0.05, set before the run | U | rerun; was NULL (2026-11-19) |
| #176 `tmin --gallop-prefix` (PrefixPass first) vs ChunkPass alone | synthetic counting oracle, no target · 42 cases (1/4/16 KiB × 7 bug positions × ±required header); metric target execs to minimum | U | rerun; was EXPLORATORY (not adopted as default) (2026-11-19) |
| #177 `--swarm` (per-round operator subset) vs off, with A/A control | ffmpeg_read_9.1_noasan.so clang 18, `--set ffmpeg_91` · 20 seeds x 5000 execs, edges | U | rerun; was NULL (2026-11-22) |
| #178 `--swarm --swarm-scope seed` vs off, with A/A control | same as #177 | U | rerun; was NULL (2026-11-22) |
| #179 `swarm-seed` and `swarm-seed-p75` (`--swarm-prob 0.75`) vs off, 30k execs | same as #177 · 6 seeds x 30000 execs, edges | U | rerun; was LEAN+ (positive trend, underpowered; rerun owed) (2026-11-22) |
| #180 `full-cover` status line throttled to 0.5 s (monotonic) vs per-batch map count | `_scan` microbench, synthetic dump 4,000 seeds × ~500 ids, batches of 8, 512k map · 20 rounds × min-of-3, arm order rotated, 1 core | U | rerun; was WIN (2026-11-26) |
| #181 exact incremental union (`np.unique` of new ids) vs per-batch map count | union-count microbench, 4,096 seeds × ~2,000 ids, batches of 256, 512k map · 20 rounds × min-of-3, arm order rotated, 1 core | U | rerun; was LOSS (2026-11-26) |
| #182 ICA rotation (in-house symmetric FastICA, energy-weighted argmax) vs `byte_groups` PCA argmax, same kept subspace and members | `tools/sim_byte_ica.py`, synthetic planted fields (no target) · 2/3/4/6 fields × overlap 0/0.25/0.5/0.75, 30 bytes per field + 24 reject, 10 reps = 160 cells, adjusted Rand vs truth | U | rerun; was LOSS (one-hot membership violates ICA's independence; not pursued) (2026-11-26) |
| #183 ICA variants (rank, assignment, contrast, weighting) and varimax vs `byte_groups` | `tools/sim_byte_ica.py` + scratch variants, seeds 1-3 (tuning) · 16 cells × 5-10 reps, plus 7 stress scenarios | U | rerun; was EXPLORATORY (2026-11-26) |
| #184 ICA-fix (gap rank, skew contrast, vertex assignment; PC1 dropped) vs `byte_groups` | `tools/sim_byte_ica.py`, planted fields (no target) · 2/3/4/6 fields × overlap 0-0.75 × reject 24/0 × taper 1/0.5, 10 reps = 640 pairs, adjusted Rand vs truth · held-out seed 7, threshold frozen (sign test, two-sided α 0.05) | U | rerun; was WIN (count only; mean Δ +0.004) (2026-11-26) |
| #185 varimax (PC1 kept, gap rank ≥2, vertex assignment) vs `byte_groups` | same as #184, seed 7 | U | rerun; was WIN (superseded by #187) (2026-11-26) |
| #186 ICA-fix vs `byte_groups`, replication of #184 | same grid, fresh seed 11 | U | rerun; was WIN (count only; mean Δ −0.001) (2026-11-26) |
| #187 varimax + rank-1 fallback (later gap < 2.0, tuned on seed 1) vs `byte_groups`; supersedes #185 | same grid, fresh seed 11 | U | rerun; was WIN (2026-11-26) |
| #188 `byte_groups` PCA path after the `Rotation` refactor vs master (`701af96`); varimax cost recorded | microbench, synthetic 4-field rows at 16/64/128/256 rows · 15 rounds × min-of-5, arm order rotated, 1 core; outputs bit-identical on 300 random inputs | U | rerun; was NULL (no slowdown) (2026-11-26) |
| #189 GammaPoisson dead-arm thaw (toward prior; toward pooled yield; floor-only rate thaw ×1/0.25/0.1) vs mean-preserving floor | `tests/support/bandit_env.py` harness (no target) · stationary/decay/rare/rare-decay/revive/rare-revive, 4 seeds (92,1,2,3), min tail share | U | rerun; was EXPLORATORY (not shipped) (2026-11-27) |
| #190 inversion-distance + Union-Find edge components vs master (2k execs each) | ffmpeg_read noasan · in-process/direct_lite, 1 run × 2k execs | U | rerun; was EXPLORATORY (single run, no statistical power, corpus copy used) (2026-12-02) |
| #191 g_mutex ledger (`--wrap` + globals + `pthread_self` check) vs #521 harness, speed | gstreamer_read_1.28.9_noasan.so (vendored, clang) · 12 interleaved rounds × 100 execs, min-of-5 per round, pinned core, a.mp4 / a.mkv | U | rerun; was NULL (first cut with `__thread` + sancov in wrappers: __tls_get_addr per lock, dropped) (2026-12-03) |
| #192 png_read buffer reader + `free_row` vs tmpfile harness, speed | png_read_noasan.so (vendored libpng 1.6.48 + zlib 1.3.1, clang) · 10 interleaved rounds, min-of-5 per round, pinned core; 32x32 RGB, 256x256 RGBA, bad-IHDR-CRC | U | rerun; was WIN (2026-12-03) |
| #193 png_read buffer reader vs tmpfile harness, in-run | png_read_noasan.so · `fuzzer-tool fuzz`, 2 alternating rounds × 20k execs, 8 seeds | U | rerun; was EXPLORATORY (2026-12-03) |
| #194 `_record_attribution` reads scan cache (`_edges_now`) vs fresh SHM read, speed | fuzzgoat_read_noasan.so (clang) · `--shapley --mi-guided --seed 7`, 5 interleaved rounds × 20k execs, fresh 2-seed corpus per run, wall time | U | rerun; was NULL (2026-12-03) |
| #195 `seed-diverse` vs `baseline` | fuzzgoat_read_noasan.so (clang) · 20 seeds × 3 reps × 10k execs, sole seed arm, no `--elo` | U | rerun; was LEAN- (2026-12-03) |
| #196 `seed-diverse` vs `baseline` | png_read_noasan.so (system libpng, clang), `container_signal` (jpeg cells unbuilt, skipped) · 20 seeds × 3 reps × 10k execs, sole seed arm | U | rerun; was NULL (2026-12-03) |
| #197 `seed-diverse` vs `baseline` | ffmpeg_read_9.0.2_noasan.so (clang), `ffmpeg` · 20 seeds × 3 reps × 10k execs, sole seed arm; resumed after a container restart, same code and targets | U | rerun; was LOSS (2026-12-04) |
| #198 `seed-diverse` vs `baseline` | gstreamer_read_1.28.9_noasan.so (clang), `gstreamer` · 20 seeds × 3 reps × 10k execs, sole seed arm | U | rerun; was LOSS (2026-12-04) |
| #199 Eytzinger / branchless lower_bound layouts vs `np.searchsorted` (logged late: measured 2026-11-14) | microbenchmark, numpy 2.5.3, int64 keys, clang -O2 via ctypes · n keys × m queries, interleaved min-of-27 | U | rerun; was EXPLORATORY (rejected; superseded for batched lookups by #127) (2026-12-04) |
| #200 `rpl_chunk_mutate` repairs + lstrip digit scan vs pre-repair mutator, speed (logged late: measured 2026-11-20) | microbenchmark, per-call mutate time on the RPL sample seeds, no target | U | rerun; was EXPLORATORY (2026-12-04) |
| #201 `-D__AFL_PROBE_ISA=1/2` (SSE2/AVX2) vs scalar probe, shim microbenchmark (logged late: measured 2026-10-18) | shim microbenchmark · 2^18 entries, clang -O2, pinned, min of 21 ns/edge | U | rerun; was EXPLORATORY (2026-12-10) |
| #202 SSE2/AVX2 vs scalar probe, in-run (logged late: measured 2026-10-18) | fuzzgoat clang no-ASAN, map load ~0.5% · callgrind Ir + in-process and forkserver exec time | U | rerun; was NULL (2026-12-10) |
| #203 SSE2/AVX2 vs scalar probe, in-run (logged late: measured 2026-10-18) | ffmpeg_read 9.0.1 clang no-ASAN, forkserver, 3,877-seed corpus, ~31.8k edges · callgrind Ir per guard call, 20 inputs; replay wall-clock, 7 interleaved passes | U | rerun; was NULL (2026-12-10) |
| #204 `available()` op-list memo + same-object sniff + input-only text gate + gate-epoch reuse vs master `588c475` | fuzzgoat_read_noasan.so clang 18, in-process · 8 seeds × 10k execs, 3 arms (base, base2, branch) alternated, order rotated per seed, wrapper timer on `OperatorRegistry.available` | U | rerun; was WIN (2026-12-10) |
| #205 minimize set-beside-list membership (`_prune_lineage`/`_drop_subtree`, `_recover_uncovered`, `_commit_minimize`) vs master `cc02541` | microbenchmark, no target · synthetic corpora n = 10..4,000 (lineage forest, edge ledger, cuckoo filter on), 3 arms (base, base2, branch) rotated, min-of-N, N = 7..401 | U | rerun; was WIN (n ≥ 100); NULL at n ≤ 30 (2026-12-10) |
| #206 `_set_aside` one-pass partition vs `unique.remove` per seed, master `b3caa11` | microbenchmark, no target · synthetic corpora n = 10..4,000 (equal-content twins, irreplaceable hashes, fresh metas), 3 arms (base, base2, branch) rotated, min-of-N, N = 61 | U | rerun; was WIN (2026-12-11) |
| #207 `png._place_chunks` id-set leftovers vs `sum(lists, [])` per chunk, master `b3caa11` | microbenchmark, no target · random chunk lists n = 3..1,000, 3 arms rotated, min-of-N, N = 61 | U | rerun; was WIN (2026-12-11) |
| #208 `bootstrap_minimize_corpus` (k ≥ 2) one rebuild vs `kept.pop(idx)` per removal, master `b3caa11` | microbenchmark, no target · synthetic corpora n = 5..2,000, 2 arms interleaved, min-of-15 | U | rerun; was NULL (not shipped) (2026-12-11) |
| #209 per-type `deque.popleft` / cursor vs `list.pop(0)` (`png._place_chunks`, `jpeg._place_by_type`, `wfc_chunks._map_cells` pattern), master `b3caa11` | microbenchmark, no target · n = 5..5,000 items, 2..8 types, min-of-7 | U | rerun; was NULL (not shipped) (2026-12-11) |
| #210 FPL per-arm perturbation `0.1 Exp(1)/sqrt(n_i)` vs global `Exp(1)/sqrt(t)`, `1e7cab5` | synthetic, no target · `tests/support/bandit_env.py` stationary 6k / decaying 20k / rotting 20k / Fatigue150 60k rounds, 40 paired seeds (same env stream), mean successes | U | rerun; was WIN (rotting, Fatigue150); NULL stationary (2026-12-11) |
| #211 AntColony optimistic tempered eta (t = 1/2) vs posterior-mean eta, `1e7cab5` | synthetic, no target · `tests/support/bandit_env.py` stationary 6k / decaying 20k / rotting 20k / Fatigue150 60k rounds, 40 paired seeds (same env stream), mean successes | U | rerun; was NULL (lock-in fix at no measured cost) (2026-12-11) |
| #212 TsallisINF per-arm reduced-variance shift (bug fix) vs drawn-arm-only shift, `1e7cab5` | synthetic, no target · `tests/support/bandit_env.py` stationary 6k / decaying 20k / rotting 20k / Fatigue150 60k rounds, 40 paired seeds (same env stream), mean successes | U | rerun; was LEAN+ (Fatigue150); stationary inside the A/A spread (2026-12-11) |
| #213 ConsolidatedV2 success pseudocount floored at 1 once sampled vs category prior as is, `1e7cab5` | synthetic, no target · `tests/support/bandit_env.py` stationary 6k / decaying 20k / rotting 20k / Fatigue150 60k rounds, 40 paired seeds (same env stream), mean successes | U | rerun; was LOSS (Fatigue150); not shipped (2026-12-11) |
| #214 `hash_len_ext._first_primes` sieve to Rosser's bound vs trial division (`quadfix --run --rewrite`, spec `first_n_primes`), master `94f27f1` | microbenchmark, no target · count = 1..1,000, 3 arms (base, base2, branch) rotated, min-of-N, N = 61 | U | rerun; was WIN (2026-12-11) |
| #215 `gradient_descent._exact_sites` quadfix Z-function rewrite (spec `substring_all`) vs `bytes.find` loop, master `94f27f1` | microbenchmark, no target · random bytes n = 16..4,096, 4-byte probe, 3 arms rotated, min-of-N, N = 31 | U | rerun; was LOSS (not shipped) (2026-12-11) |
| #216 int-indexed LIKELIHOOD refresh (`_RevGraph` CSR cached per CFG, `_edge_bits`, stale-entry Dijkstra) vs dict `_branch_bits` + per-target sets, master `5069b54` | microbenchmark, no fuzz run · clang -O1 zstd 1.5 lib (535 functions), 40 largest CFGs (11.7k blocks), T/fn = 1, 4, 16 random target blocks, fresh process per sample, old/new alternated, 20 pairs, cold `_compute_bb_values` + 3 `reweight` | U | rerun; was WIN (2026-12-11) |
| #217 int-indexed `harmonic` BFS (same `_RevGraph`, built per cold pass) vs dict BFS, master `5069b54` | microbenchmark, no fuzz run · same zstd set, T/fn = 1, fresh process, alternated, 30 pairs, cold `_compute_bb_values` | U | rerun; was LOSS at T/fn = 1 (not shipped) (2026-12-11) |
| #218 `_cobs_enc` offset-walk vs re-slice per 254-byte block, master `e9b51ed` | microbenchmark, no target · zero-free spans 4 MB and 64 KB, and per-chunk mixed inputs (8 cases, `test_regression_cobs_enc_speed.py`), min-of-3 thread CPU time | U | rerun; was WIN (shipped in PR #566) (2026-12-12) |
| #219 `_lz_tokenize` per-chain head index vs `del chain[:bisect_left]` per window step, base `f350078` | microbenchmark, no target · interleaved min-of-2, min-of-12 for sub-ms cases (`test_regression_lz_tokenize_speed.py` sizes: 700 B alphabet-4, 128 KB zeros max_match 258 and 8, ~46 KB repeated motif, 4 KB alphabet-16) | U | rerun; was WIN (PR #566 review follow-up) (2026-12-12) |
| #220 `_find_matches` SMT/concolic/path-negation miners gated on `_collect_now` vs every round, `8f0f9744f` vs `65efb29ca` | ffmpeg_read_9.1_ijon.so · in-process direct, identical fresh 17-seed MP4 corpora, 936 max-execs, `--no-calibration`, 1 pair | U | rerun; was EXPLORATORY (single pair, no statistical power) (2026-12-14) |
| #221 `_screen` one-pass `_raw_index` vs per-key `_read_raw` scan, base `65efb29ca` | ffmpeg_read_9.1_ijon.so · in-process direct, fresh 17-seed MP4 corpus per run, fixed `-s 424242`, 936 max-execs, 3 interleaved reps, arm order rotated | U | rerun; was LEAN+ (2026-12-14) |
| #222 probe-scoped cmplog drain (no pool maintenance in `_i2s_probe`) vs full drain, base `e13dc9199` | ffmpeg_read_9.1_ijon.so · in-process direct, fresh 17-seed MP4 corpus per run, fixed `-s 424242`, 936 max-execs, sample profile, 1 pair | U | rerun; was EXPLORATORY (single pair) (2026-12-14) |
| #223 `cond_tuples_from_cmplog_text` one-pass cache+dedupe vs generator `_cached_parses`, base `758bd957a` | microbenchmark, no target · 10k distinct FFmpeg-shaped CMP lines, fresh cache per rep, min-of-30 | U | rerun; was EXPLORATORY (in-run below resolution: 21.5 -> 25.6 eps single pair, no power) (2026-12-14) |
| #224 `--content-novelty-seed` Elo arm vs `elo` | fuzzgoat_read_noasan.so (clang) · `fuzzgoat` set, 20 seeds × 1 rep × 10k execs, `--lock-single-thread`; arms `elo` vs `elo-content-novelty-seed` | U | rerun; was NULL (no edge gain, measurable CPU cost) (2026-12-15) |
| #225 `--content-novelty-seed` Elo arm vs `elo` | ffmpeg_read_9.0.2_noasan.so (clang) · `ffmpeg` set, empty corpus, wav dict, 10 seeds × 1 rep × 5k execs, `--lock-single-thread` (chromium running on the box) | U | rerun; was NULL (2026-12-15) |
| #226 rank-vector cache in the content-novelty arm vs the #224 code, same `elo-content-novelty-seed` vs `elo` pair | fuzzgoat_read_noasan.so (clang) · `fuzzgoat` set, 20 seeds × 1 rep × 10k execs, `--lock-single-thread` | U | rerun; was NULL (cost fixed, no edge gain); supersedes #224's cost (2026-12-15) |
| #227 `bench_feature_attribution.attribution` fixed ranks + chunked matmul null (port of hiv_research `permutation_auc_p`) vs per-shuffle `rank_auc`, base `c9c339451` | microbenchmark, no target · 5 features, 200 perms, n 6/20/200/2000/20000, arms interleaved, min-of-9 | U | rerun; was WIN (offline tool, never slower at any size measured) (2026-12-18) |
| #228 SIMD probe with the PR #582 lost-claim fix vs before it (`__AFL_PROBE_ISA=1/2`) | microbenchmark, no target · `__afl_map_id`, 2^16 entries, 3 code layouts, arms interleaved, min-of-6 | U | rerun; was LOSS (opt-in builds; default build identical) (2026-12-21) |
| #229 `__afl_probe_redo` vs before PR #582 | same harness · SSE2 10 code layouts, min-of-17; AVX2 3 layouts, min-of-6 | U | rerun; was NULL (speed back) (2026-12-21) |
| #230 SSE2 / AVX2 probe vs scalar, cutoff | same harness as #228 · distance 0-63, load 0.06-0.92, min-of-5/6 | U | rerun; was EXPLORATORY (2026-12-21) |
| #231 `--sand-target` vs all-ASAN | fuzzgoat clang noasan + `_sand` vs `_asan` exe · 10 seeds × 18 s wall, 3 parallel; distinct ASAN bugs (type + frame) | U | rerun; was NULL (2026-12-22) |
| #232 `--sand-target` vs all-ASAN | dvcp clang noasan + `_sand` vs `_asan` exe · 10 seeds × 18 s wall, 3 parallel; distinct ASAN bugs (type + frame) | U | rerun; was LOSS (dvcp) (2026-12-22) |
| #233 `--sand-target` vs plain build | fuzzgoat, runs of #231 | U | rerun; was LEAN+ (2026-12-22) |
| #234 `--sand-target` vs plain build | dvcp, runs of #232 | U | rerun; was NULL (2026-12-22) |
| #235 flag off, after vs before PR #590 | fuzzgoat noasan, 3k execs · 5 rounds, arms rotated, wall | U | rerun; was NULL (2026-12-22) |
| #236 `--sand-target` + crash forwarding vs all-ASAN | dvcp · design of #231, fresh seeds 11-20, plain crashes forwarded; local test runs shared the CPU | U | rerun; was WIN (dvcp) (2026-12-22) |
| #237 `--sand-target` + crash forwarding vs all-ASAN | fuzzgoat · design of #231, fresh seeds 11-20, plain crashes forwarded; local test runs shared the CPU | U | rerun; was LEAN+ (2026-12-22) |
| #238 `--sand-target` + crash forwarding vs plain build | dvcp, runs of #236 | U | rerun; was WIN (dvcp) (2026-12-22) |
| #239 `--sand-target` + crash forwarding vs plain build | fuzzgoat, runs of #237 | U | rerun; was WIN (fuzzgoat) (2026-12-22) |
| #240 sqlite_read with trace-cmp vs without, no frame pointers in either `sqlite3.c` | sqlite_read_noasan.so clang 18, direct_lite cmplog · 12 seeds × 2k, 3 arms back to back per core, 36-file corpus | U | rerun; was VOID (2026-12-22) |
| #241 sqlite_read with trace-cmp vs without, frame pointers in both | as #240, 12 seeds × 5k; seeds 7-12 from a frozen copy of the same commit; supersedes #240 | U | rerun; was LOSS (speed; coverage n.s.) (2026-12-22) |
| #242 sqlite_read with trace-cmp vs without, target alone | `fuzz_shm_run` over the 36 files, frame pointers in both · mean of per-file min-of-12, best of 3 runs | U | rerun; was EXPLORATORY (2026-12-22) |
| #243 `--sand-target` vs all-ASAN | libpng 1.2.5 `png_read`, clang noasan + `_sand` vs `_asan` exe · 10 seeds × 30 s wall, arms shuffled, 3 parallel; error-formatter over-read patched in every arm; leaks not counted | U | rerun; was NULL (2026-12-22) |
| #244 `--sand-target` vs plain build | libpng 1.2.5, runs of #243 | U | rerun; was WIN (libpng) (2026-12-22) |
| #245 `--sand-target` vs all-ASAN | FFmpeg 9.0.2 `ffmpeg_read` with 6 bounds checks removed, clang noasan vs `_asan` exe (also the `--sand-target`) · 10 seeds × 120 s from fuzzing start, arms shuffled, 3 parallel; tests ran beside the first runs | U | rerun; was NULL (2026-12-22) |
| #246 `--sand-target` vs plain build | FFmpeg 9.0.2, runs of #245 | U | rerun; was NULL (2026-12-22) |
| #247 `--ijon` vs baseline | sqlite_read_ijon.so · 10 seeds × 5k, 1 rep, seeded from corpus_sqlite_ijon | U | rerun; was NULL (2026-12-22) |
| #248 `--ijon` vs baseline (replication of #247) | sqlite_read_ijon.so · seeds 10-19 × 5k, 1 rep, seeded from fresh corpus_sqlite_ijon_b (Hard Rule 68) | U | rerun; was LEAN- (2026-12-22) |
| #249 `--impossible-prune` vs baseline | fuzzgoat_read_tcg.so clang (`--set fuzzgoat_tcg`) · seeds 0-19 × 10k, pack `corpus_fuzzgoat.py --seed 1`, 3 arms parallel | U | rerun; was NULL (2026-12-24) |
| #250 `--impossible-prune` vs baseline | png_read_tracecmp.so (libpng/zlib trace-cmp, `--set png_tcg`) · seeds 0-19 × 10k, even half of `corpus_png.py` | U | rerun; was NULL (2026-12-24) |
| #251 `--impossible-prune` vs baseline (replication of #249) | fuzzgoat_read_tcg.so · seeds 20-39 × 10k, fresh pack `--seed 2` minus #249's inputs (Hard Rule 68) | U | rerun; was NULL (2026-12-24) |
| #252 `--impossible-prune` vs baseline (replication of #250) | png_read_tracecmp.so · seeds 20-39 × 10k, odd half of `corpus_png.py` + 1 downloaded (Hard Rule 68); pooled #249-#252: 38/37/5, p=1, med 0 | U | rerun; was NULL (2026-12-24) |
| #253 `--path-negation` vs baseline | fuzzgoat_read_tcg.so clang (`--set fuzzgoat_tcg`) · seeds 0-19 × 10k, pack `corpus_fuzzgoat.py --seed 1`, 4 arms parallel | U | rerun; was NULL (2026-12-24) |
| #254 `--enable-smt-z3` (concolic) vs baseline | fuzzgoat_read_tcg.so clang (`--set fuzzgoat_tcg`) · seeds 0-19 × 10k, pack `corpus_fuzzgoat.py --seed 1`, 4 arms parallel | U | rerun; was NULL (2026-12-24) |
| #255 `--path-negation` vs baseline | png_read_tracecmp.so (`--set png_tcg`) · seeds 0-19 × 10k, even half of `corpus_png.py`, 4 arms parallel | U | rerun; was NULL (2026-12-24) |
| #256 `--enable-smt-z3` (concolic) vs baseline | png_read_tracecmp.so (`--set png_tcg`) · seeds 0-19 × 10k, even half of `corpus_png.py`, 4 arms parallel | U | rerun; was NULL (2026-12-24) |
| #257 `--path-negation` vs baseline (replication of #253) | fuzzgoat_read_tcg.so clang (`--set fuzzgoat_tcg`) · seeds 20-39 × 10k, pack `--seed 2` minus A's inputs (Hard Rule 68) | U | rerun; was NULL (2026-12-24) |
| #258 `--enable-smt-z3` (concolic) vs baseline (replication of #254) | fuzzgoat_read_tcg.so clang (`--set fuzzgoat_tcg`) · seeds 20-39 × 10k, pack `--seed 2` minus A's inputs (Hard Rule 68) | U | rerun; was NULL (2026-12-24) |
| #259 `--path-negation` vs baseline (replication of #255) | png_read_tracecmp.so (`--set png_tcg`) · seeds 20-39 × 10k, odd half of `corpus_png.py` + 1 downloaded (Hard Rule 68) | U | rerun; was NULL (2026-12-24) |
| #260 `--enable-smt-z3` (concolic) vs baseline (replication of #256) | png_read_tracecmp.so (`--set png_tcg`) · seeds 20-39 × 10k, odd half of `corpus_png.py` + 1 downloaded (Hard Rule 68) | U | rerun; was NULL (2026-12-24) |
| #261 `--path-negation` vs baseline, CPU | fuzzgoat_tcg + png_tcg, runs of #253-#260 (80 cells), equal 10k execs | U | rerun; was LOSS (2026-12-24) |
| #262 `--enable-smt-z3` (concolic) vs baseline, CPU | runs of #253-#260 (80 cells), equal 10k execs | U | rerun; was LOSS (2026-12-24) |
