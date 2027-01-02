# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **H.264 slice-header mutator** (`h264_slice_mutate`, `core/mutations/h264_slice.py`): list, weight, MMCO, deblocking and prediction-mode edits that keep the header parseable. Tests: `tests/test_h264_slice_mutator.py`.
- **H.264 inter-prediction seeds** (`tools/gen_h264_seeds.py`): 14 hand-coded streams for weighted prediction, reference lists, MMCO and direct modes. Tests: `tests/test_gen_h264_seeds.py`.
- **Shim `prev_loc` load kept separate** (`__afl_load_prev`): no longer folded into `xor`, so Zen 3+ predictive store forwarding can apply. Same edge ids; speedup unmeasured on AMD. Test: `tests/test_regression_shim_prev_loc_psf.py`.
- **`root-cause` necessity check** (`find_other_causes`): reverts the isolated edits and reports independent causes that still crash. Up to `--max-stages` extra runs. Tests: `tests/test_root_cause_necessity.py`.
- **Big-endian targets**: coverage, cmplog and aux segments decode in the order of the target's ELF header; s390x under qemu-user, spawn per exec.
- **CRC forging** (`--op-crc-forge`, `core/crc_forge.py`): operator that solves `crc(input) == CONST` from cmplog, or edits bytes and keeps the seed's CRC; 112 published CRCs of 3-64 bits (`core/crc_models.py`) plus a learned polynomial; text stays printable. Off by default. Operators 416 -> 417.
- **Held stage setup** (`--stage-execs K`, `StageHold`): the operator list and dictionary draws are built once per stage instead of once per mutation. K=1 (default) is unchanged. TLA+ machine `stage_hold`.
- **C alignment fill** (`native_scan.c` `fs_gotoh`): `local_align` / `align_splice` DP 3.5-29x faster, same output; numpy stays as the fallback.
- **S-box Redqueen encoder** (`--rq-sbox`, `SboxEncoder`, `sbox_integrity.byte_tables`): solves `S[x] == c` compares through the byte S-boxes (AES, AES^-1, Skipjack F, corrupted copies as found) the target and its libraries hold, by writing `S^-1[c]`. Off by default.
- **Impossible-differential pruning** (`--impossible-prune`, `core/impossible.py`): drop redqueen patches that rewrite bytes an earlier passed compare pinned (miss in the middle) or that a run carried without moving their compare; a per-seed, build-keyed sieve remembers both across `--resume`.
- **Skipjack block cipher** (`core/skipjack.py`): NIST/NSA Skipjack (64-bit block, 80-bit key, 32 rounds), with `skipjack_encrypt`/`skipjack_decrypt`, multi-block `skipjack_permute`/`skipjack_unpermute`, and the regularity-band operator `skipjack_scramble`. Tests: `tests/test_skipjack.py`.
- **SAND** (`--sand-target`, `services/sand.py`, `tools/build_targets.sh --sand`): fuzz a plain build, re-run only inputs with a new edge set, and the first repeats of each plain crash, on sanitizer executables.
- **ECDSA nonce oracle target (`targets/ecdsa_nonce_oracle.c`) and `tools/nonce_audit.py`**: the target recovers `k = s^-1 (e + r x) mod n` with libsecp256k1's internal scalar API and aborts when the library verifier disagrees with `kG.x == r`, when a deterministic signer repeats a nonce across messages, or when a synthesized signature does not recover to its chosen nonce. The tool covers ECDSA/ECSchnorr/SM2/ECDAA and audits batches for nonce reuse, repeats, zero nonces and aggregate bias. Seeds `tools/corpus_ecdsa.py`, dictionary `dictionaries/ecdsa.dict`. Tests: `tests/test_nonce_audit.py`, `tests/test_regression_ecdsa_nonce_oracle.py`.
- **Content-density seed arm + `pca_jitter` operator** (`--content-novelty-seed`, `core/content_density.py`, `core/schedulers/seed_content_novelty.py`, `core/mutations/pca_jitter.py`): PCA over seed content (pad/truncate to L, /255, length column) scored by Hotelling T2 + squared prediction error Q; the Elo seed arm ranks T2+Q with a uniform floor and refits on the `RefitCadence` clock (2048-seed cap, `coverage_trust` gate). `pca_jitter` perturbs the latent along the corpus's principal directions and writes back only FormatLearner `data` fields. Handover `handover_content_density_port_2026-12-14.md`. A/B: NULL on edges on fuzzgoat and FFmpeg (ledger #224-#225); the +17% CPU cost of #224 is gone after the rank-vector cache (#226: 12W/8L, p=0.5).
- **`mov_atom_mutate`, `jxl_mutate`, `mkv_ebml_mutate`, `jp2_struct_mutate`** (`core/mutations/{mov,jxl,mkv_ebml,jp2_struct}.py`): QuickTime-only atoms (cmov, rdrf, ctab, tmcd, chpl, wave, colr-style), JPEG XL container boxes and SizeHeader bits, Matroska unknown sizes / CRC-32 / Void / seek fields / Chapters-Tags-Attachments, JP2 header boxes / SOT / rare markers. Operators 399 -> 403. Unmeasured. Tests: `tests/test_{mov,jxl,mkv_ebml,jp2_struct}_mutator.py`.
- **`exif_mutate` operator:** edits EXIF IFD fields inside JPEG, PNG `eXIf`, WebP and bare blobs; TLA+ `exif` machine. Also: `tiff_chunk_mutate` is now offered for big-endian TIFF.
- `tools/tla_extract.py --coverage [FILTER]`: lists which sources have a TLA+ model and which do not.
- **`reversible_op`** (`core/mutations/reversible_op.py`): generic region mutator over a table of `(fwd, inv, draw)` byte bijections (delta, xor_prefix, reverse, rotate, affine, nibble_swap, bitrev_bytes, mtf, transpose), either direction; `register()` extends the table. Operators 398 -> 399.
- **`reversible_chain` permute steps**: `bswap` and `bitrev` (the table's `permute(x)` row; both involutions) join the chain, 13 -> 15 steps. Appended last, so existing scripted draws keep their meaning.
- **`--max-rss-mb`** (`core/rss_guard.py`): cap on the fuzzer's own RSS, against OOM kills. Past 85% of the cap: gc + `malloc_trim`, then a corpus prune (once per 50 checks). Still over the cap: clean stop with state persisted (`--resume` works). Checked every 100 execs. Off by default.

- **Minimax regret, sequential test, exact cover flag**: `core/minimax_regret.py` (`ratio_regret`, `mixed_minimax`: row side of the arm x target zero-sum game by regret matching+, never worse than the best pure pick; Savage's investor table gives 4.28 vs 5 pure). `bench_paired analyse --risk-matrix --regret savage` scores `1 - edges / best arm's edges` per cell (scale-free across targets) and prints the mixture; `--regret h2h` (default) is unchanged. `--sprt-p1 P` adds a Wald SPRT on W/L (`exact_tests.sprt_wl`) that can stop for futility, which the e-value cannot. `minimize --exact-cover-nodes N` runs the branch-and-bound after greedy (off by default; `min_cover` had no caller passing it). `full-cover` is not wired: its pool is per-batch greedy picks. Synthetic: exact beat greedy on 1 of 90 instances. Tests: `tests/test_{minimax_regret,bench_paired_savage,sprt_wl,exact_cover_flag}.py`.

- **`reversible_chain` operator** (`core/mutations/reversible_int.py`, structural band): runs a 1/2/4/8-byte field through a random chain (2-4) of the reversible integer steps from Reynolds' table (negate, xor, add, odd multiply, `x += x<<s`, `x -= x<<s`, right/left xorshift, rotate, carryless multiply by an odd constant, three xorsquare forms) or through its exact inverse. Adds the missing inverses: left xorshift (doubling chain), carryless multiply (`M^(w-1)` by repeated squaring), xorsquare (bit-by-bit triangular solve, no search). Chains are bijections on the field. Unmeasured on real targets. Tests: `tests/test_reversible_int.py`.

- **Guessed-key XOR Redqueen stage** (`--rq-xor-guess`, `core/xor_period.py`, cryptopals 1.6 port): guesses a 2-40 byte repeating XOR key from the input (lag Hamming distance, Walsh-aligned column histograms), decrypts, and solves compares in the plaintext; reaches 4-byte compares under keys the lag stage (`--rq-xor-key`) cannot. Off by default; in `--hail-mary`. Tests: `tests/test_xor_period.py`, `tests/test_rq_xor_guess.py`.

### Fixed

- **Record strides seen in noise** (`estimate_record_size`): the sigma bound ignored the Hann taper, so 183 of 1000 random 1 KB buffers had a stride; now 3. Weaker peaks pass when their multiples peak too, so true strides are still found.
- **Concolic / path-negate solutions never ran** (`FuzzRound._queue_solution`): stored as a `(0, mutant, solution)` redqueen match on the parent, they replayed only on a parent equal to the mutant (0 of 147 on fuzzgoat_tcg). Now queued and run verbatim by `mutate()` (136 of 136).
- **Redqueen matches used mutant offsets** (`FuzzRound._scan_operand`): matches are stored on the parent and replayed on its copies, but were located in the mutant; on `fuzzgoat_read_tcg.so` 0 of 6815 sat at their parent offset. Now scanned in the parent, with the parent's taints.
- **Ptrace runs dropped as `exec timeout`** (`services/runner.py`): a garbage collection in the forked child, before `exec`, could outlast the 1 s start cap on a big heap and ran the parent's finalizers. GC is off in that child.
- **Byte sensitivity** (`core/analyzers/analyzer_sensitivity.py`): the perturbed byte always differs from the original; 1 in 256 execs re-ran the seed and scored the byte 0.
- **SIMD probe speed** (`afl_shim.c`, opt-in `__AFL_PROBE_ISA`): the lost-claim fix cost 5-13% on deep probes; the retry now redoes the run out of line, back at the earlier speed (ledger #228-#229). Default build unchanged.
- **RandPool review**: the shared pool locks `reseed`/`inject_entropy`/`deepcopy` and is exempt from the thread check; `weighted_choice` rejects NaN/inf totals; `gammavariate_array` draws per element for a scalar alpha; `randint_list` works past int64; numpy bounds and more `sample` population types accepted. The `rand_pool` TLA+ model now covers two-thread races. Tests: `tests/test_regression_rand_pool_review_2026_12_21.py`, `tests/test_regression_rand_pool_tla.py`.
- **`afl_shim.c` / `ijon.h` review:** `strncmp`/`strncasecmp`/`wcsncmp` cmplog records stop at the first NUL; bytes after it made every call a new record. `ijon_disable_feedback()` also mutes the synthetic edges (compcov, value profile, dataflow, indirect call, alloc size). The opt-in SIMD probe no longer drops an edge after losing a claim race. IJON annotations in files with paths over 100 characters add no guards. Rebuild targets. Tests: `tests/test_regression_shim_review_2026_12_21.py`; TLA+: `ShimTableRace_giveup.cfg`.
- **Leftover `fuzzer_crashsym_*.log`** (`core/crash_symbols.py`): a dropped `Fuzzer` removes its log at once, not at exit; sinks closed out of order no longer export an unlinked path; a forked child keeps its parent's file.
- **`tools/nonce_audit.py`:** ECDSA digests longer than `n` are truncated, not reduced; bad records no longer hide findings or pass as clean (exit 2); keyless SM2 reuse and bias behind low-s signers are detected; `(r, n - s)` twins are not reuse. The nonce oracle's corpus now has valid signatures for mode `0x01`.
- **`pearson_corr`:** two constant sides could return r = ±1, p = 0.
- **TIFF:** big-endian (`MM`) files were never parsed (all fields read little-endian), and the byte-order mutator was a no-op on them. Modeled by the new TLA+ `tiff` machine. Tests: `tests/test_regression_tiff_big_endian.py`.
- **MagicYUV:** width/height/stride guards were 4 bytes short (`struct.error`); re-serialize dropped odd-chunk padding and everything after `movi`. Modeled by the new TLA+ `magicyuv` machine. Tests: `tests/test_regression_magicyuv_bounds.py`.
- **Code review P0s** (`handover_code_review_2026-12-14.md` 1-5): webm/isobmff/avif/webp parsers cap nesting at `MAX_NEST_DEPTH` (64); deeper containers stay opaque leaves. `_comp_algo_positions` no longer yields a truncated ContentCompAlgo (`IndexError` in the sniff predicate). Tests: `tests/test_regression_deep_nesting.py`.
- **TLA+ `parser_depth` machine** (`tools/tla_parsers.py`): models P0 1-5 from real calls; fails on the pre-fix code.
- **PQC/ECDSA/RSA/SLH-DSA mutator review follow-ups (PRs #569-571, Sourcery findings)**: rsa.py `_digest_info` rejects empty nested SEQUENCE/TLV values before indexing (malformed DigestInfo seeds crashed the fuzzer with IndexError); `_pad_sites` searches with `b"\x00"` (TypeError on every type-2 block); mldsa_sig `_canonical` accepts valid zero-hint signatures (sniffing failed and the wrong parameter set was edited); ntt_poly `ntt_poly_mutate` consults the detected scheme's field on empty seeds (the default modulus was injected regardless) and `_point_sites` narrows point discovery to the target's detected curves (points on unused curves were edited anyway); mlkem `_is_ek` drops the nonzero-coefficient requirement (a canonical all-zero-coefficient ek missed the format mutator) and the 384-byte polynomial encoding is a named constant; slhdsa `_len_edge` filters growth candidates by max_len (under the default 4 KiB cap the mode declined unconditionally, so no SLH-DSA mutations ever fired); crypto_consts matches complete SLH-DSA parameter-set names instead of family prefixes (unrelated targets that merely mention the family were armed) and `sniff_target` includes the DT_NEEDED provider images (a dlopen'd provider's tables were missed); the registry test now rejects over-limit non-declined results. Tests: the per-mutator suites plus `test_regression_len_edge_grows_under_cap`, `test_regression_zero_hint_signature_is_canonical`, `test_regression_zero_coefficient_ek_is_valid`, and the fixed `test_adversarial_declines` / `test_adversarial_digest_info_growth_beyond_ps_declines`.
- **Shared default pool thread-safety (PR #567 review, Sourcery findings)**: the shared pool the eight fallback sites draw on is now created `thread_safe=True`, so concurrent draws from different threads serialize instead of racing `_idx` (duplicate/skipped words) or raising the cross-thread owner error; campaign pools keep the lock-free single-thread contract. Singleton creation is atomic (`_default_init_lock`): two racing first callers of `get_default_rand_pool()` previously both saw `None` and could build two pools from the same fallback seed — the mirrored-stream bug the singleton exists to prevent, reborn inside the singleton. Every `_idx`-mutating path (`_draw`, `_take`, `randint`/`randbytes`/`choice`/`shuffle` small lists, `sample` fast paths, `randint_list` m256, `random_sequential`) runs under the shared lock when one exists. The AST fallback detector in `tests/test_regression_shared_fallback_stream.py` now inspects the *seed* argument only (unseeded pools carrying other options no longer evade the scan) and recognizes if-statement fallbacks (`if rng is None: x = RandPool()`), closing both detector gaps. Tests: `tests/test_regression_default_pool_threads.py` (3), the widened adversarial detector test, and the rand_pool TLA suite (the randbytes rewind mutant moved to `_randbytes_locked`, same statement).
- **`--rq-xor-guess` review follow-ups (PR #565, Sourcery findings)**: `_InputKeys` is content-keyed (a fresh `bytes(buf)` of unchanged input no longer reruns the ~0.5 ms recovery) and publishes data+keys atomically under a lock, so concurrent lookups can no longer pair one input's cached bytes with another input's keys; the guessed-key stage checks encoder applicability before key recovery, so inputs carrying only sub-4-byte compares skip the ~460 us recovery entirely; `recover_keys` adds a 0xFF plaintext prior (media stuffing / inverted-bus fills) alongside 0x00/0x20, up to three candidates; the four keyed-stage settings are bound per Fuzzer instance (`Fuzzer.rq_stages`) and passed through `generate_mutations(stages=...)`, so constructing a second Fuzzer no longer re-arms or disarms the first one's stages. Tests: `tests/test_regression_rq_xor_guess_review.py`.
- **`_lz_tokenize` stale-chain shift (PR #566 review, Sourcery finding)**: `del chain[:bisect_left(...)]` re-copied every retained entry on each window advance, so repeated-motif inputs with short matches shifted the surviving chain every few positions (128 KB zeros, max_match 8: 103 -> 51 ms, interleaved min-of-2). Stale entries are now skipped by a per-chain head index advanced with `bisect_left(chain, edge, head)`; entries die once each and the list is never shifted. Token output identical on all benchmark cases and the naive windowed oracle. Ledger row 219. Tests: `tests/test_regression_lz_tokenize_speed.py` (window-edge control now proves oracle window-sensitivity instead of comparing the oracle with itself).
- **COBS oracle control was tautological (PR #566 review, Sourcery finding)**: `test_control_oracle_against_itself` compared `_ref_cobs(data)` with itself and could not detect a broken reference. It now derives the expected bytes from the RFC 894 block rule independently and compares the oracle against that. Ledger rows 218-219 record the PR #566 benchmark numbers the CHANGELOG cited without ledger entries. Tests: `tests/test_regression_cobs_enc_speed.py`.
- **`fuzzer-tool triage`: growth slope of slow seeds** (`core/growth_fit.py`, quadfix `growth.py` idea; handover `handover_quadfix_port_2026-12-10.md` item 3). Grows a seed by repeating the whole input, its longest byte run, or a `--region`, runs it at doubling sizes and reports the log-log cost slope (`cost ~ n^2.0 (quadratic) when bytes [a, b) are repeated`). Cost: the child's CPU time (`getrusage`); perf `instructions` / `task_clock` and wall time on request. The fixed cost at k = 0 is subtracted; a timed-out size makes the result unknown, never large; budget checked before each run. Offline only, not wired into fuzz. Tests: `tests/test_growth_fit.py`, `tests/test_cli_triage.py`.

- **Gittins index and `--gittins` seed arm**: `core/gittins.py` (pure: `build_table`, `index`, `index_array`, `retirement_value`) and `BayesianSeedQuality.gittins_select_index()`, wired as seed strategy `gittins` with `--gittins` / `--gittins-gamma`. Same posteriors as `--bayesian`, policy-only difference. `_pooled_index` now shares `_param_arrays` with it (same draw inputs). Opt-in, unmeasured, excluded from `--hail-mary` (docs/AB_PENDING.md). Seed arm of handover P3-2; the retirement-rule replacement for `core/secretary.py` is not done.

- **Needleman-Wunsch global alignment, anchored aligner, `align_splice` / `align_xplant`**: `Mode.GLOBAL` in `core/local_align.py` (same Gotoh engine, scalar-reference tested); `core/align_chain.py` (`align_global`: unique-8-mer runs chained co-linear, DP only in gaps, `Fit.ANCHORED`; `Homology` cut-point map); two structural operators that cut seeds at homologous offsets instead of positional ones. LOCAL speed unchanged. A/B owed.

- **`ascii_lone_high` operator + `ascii_validate_diff` target; `utf8_widen` scan**: after modulovalue.com/blog/vectorizing-ascii-decoding. `ascii_lone_high` (regularity band) masks to ASCII and plants one high byte at a SIMD head/block-edge/tail position (see DEEP_DIVE). `targets/ascii_validate_diff.c` (wired in `build_targets.sh`) diffs SWAR and 16-byte vector validators against a scalar oracle at fuzzed pointer offsets. `utf8_widen` listed ASCII positions with a per-byte comprehension: now `bytes.isascii()` shortcut + numpy above 256 B (64 KiB: 1.5 ms -> 2 us all-ASCII, 42 us mixed; draw-exact, original kept as oracle). Tests: `tests/test_regression_ascii_lone_high.py`. Unmeasured: A/B of the operator.

- **ARC survey addendum** (`docs/handover/handover_arc_solver_survey_2026-12-02.md` §8): icecuber public-vs-hidden gap (39% -> 17%), Favole scores (110/400 ARC-AGI-1, 3/120 ARC-AGI-2), ARGA, GPAR and bidirectional search, with the effect on P6/P7. Doc-only (Hard Rule 62).

- **ARC-solver-ports P1-P6** (survey `docs/handover/handover_arc_solver_survey_2026-12-02.md` items, implemented): four solver techniques ported behind flags, each with Hard Rule 64 TLA+ models. **P4 `--mutant-dedup`** (`core/mutant_dedup.py`): per-seed LRU ring (64 parents x 256 outputs, `hash64` keys) of rejected mutant outputs, queried in `_is_repeat` before the exec bloom — the icecuber DAG-dedup; a boring round notes its (parent, mutant) pair. **P1 `--op-genetic`** (`core/schedulers/op_genetic.py`): GA over operator *plans* (population 64, plan <= 8 ops, top-4 elites, single-point crossover + point mutation, fitness = windowed mean realized reward), the de Miquel port; on-policy record fan-out; Elo-only (out of `_FALLBACK_PRECEDENCE`). **P2 `--mdl-tiebreak`** (`core/mdl_tiebreak.py` + `CorpusManager._mdl_swap`): on a Poisson-gate REJECT (coverage tie), a strictly-better-compressing newcomer (PPMD oracle, `--corpus-ppmd`) swaps the incumbent if no edge can be lost — the icecuber top-3 parsimony rule; evicts via `_retire_seed_file`, bounded reverse key map with length revalidation. **P3 `--format-consistency-k K`** (`analyzer_format_learner.py`): a field hypothesis needs K distinct-seed support before promotion; a held-out no-effect observation kills the pending span (Larchenko intersection filter); pending bounded at 1024 spans, not persisted. **P6 `--format-reseg`**: a failing backtest re-derives the cluster's hypotheses from its surviving Timeline (Favole's parser co-evolution trigger). **P7** (canonicalization for structural mutators) and **P5** (ILP clause learner) remain backlog. Hard Rule 64: `tools/tla/{MutantRing,OpGenetic,MdlSwap,FormatGate}.tla` + `.cfg` (hand-written, the CovRetry precedent) with TLC-checked invariants (AnswerSound/RingBound/ParentBound; PopBounded/ArmSuffix; NoEdgeLost/OnlyBetter/StableDecision; PromNeedsK/KillClears/ResegBound), one mutated spec per model that must fail a named invariant, and code replays — `tests/test_arc_ports_tla_models.py`. Unit suites: `tests/test_{mutant_dedup,op_genetic,regression_op_genetic_wiring,mdl_tiebreak,format_consistency_gate,format_resegmentation}.py`. Unmeasured: bench_paired A/Bs pending (ledger rows when run).

- **Non-AI/ML ARC-AGI solver survey + port backlog** (`docs/handover/handover_arc_solver_survey_2026-12-02.md`): the second ARC-AGI-lineage survey (the first was AlexNot → coverage-posterior). Catalogues the pure-symbolic solver lineage — Icecuber/Wind 2020 (142-transform DSL, greedy enumerative search, DAG dedup, recoloring, diagonal-flip augmentation), de Miquel 2020 (GA over op sequences), Larchenko 2020 (abstraction lattice + intersection filtering + hash caches), alijs 2024 (40% brute-force DSL), Hodel arc-dsl + RE-ARC (generator+verifier per task), Ferré (MDL model selection), the constraint-guided/abductive and ILP families (90% on 1D-ARC), and Favole et al. 2026 (parser/program/projector co-evolution, object-aware partial-credit fitness) — with a technique→fuzzer mapping table and a grep-first "already in the tree" audit (`core/ga.py` is a GA over seed bytes, not op plans; `seed_mcts` present; PPMD analyzer used as novelty signal only). Seven ranked porting candidates with implementation details: P1 `op_genetic` scheduler (GA over op-plans, first plan-level arm set), P2 MDL parsimony tie-breaker in seed admission (existing PPMD analyzer as oracle), P3 cross-seed consistency gate for format-learner hypotheses (Larchenko intersection filter), P4 semantic pre-exec dedup of mutant outputs (xxh64 per-seed ring, complements the execution bloom filter), P5 1D-ARC-style ILP clause learner for atom-based formats (sketch), P6 learner re-segmentation on backtest residual, P7 canonicalization preprocessing for structural mutators. Doc-only; every behavioural item lands behind a flag with a bench_paired A/B + ledger row when implemented.

- **Coverage-posterior calibration** (`core/analyzers/analyzer_coverage_posterior.py`, always on): scores the Chao2 discovery-probability oracle (`edge_tracker.good_turing_estimate()`'s `discovery_probability` = 1 − C) against realized per-tick discovery — `CoveragePosteriorMonitor.tick()` pairs tick t−1's forecast with tick t's `delta > 0` outcome (forecast before outcome, one tick of lag). Readouts: Brier, Brier skill score vs the observed base-rate climatology (BSS ≤ 0 = no better than forecasting the average), a 10%-bin reliability report in `op_monte_carlo.calibration_report`'s exact tuple shape, ECE over bins with ≥ 5 samples, and a direction verdict (over/underconfident from the signed bias) after 64 pairs. The out-of-model share (1 − saturation = Chao2's f0 / N̂, the AlexNot "dummy program" probability mass read onto the incidence model — Nicky Case & Nora Danger, *AlexNot* 2026, CC0, github.com/ncase/alexnot) rides the verdict dict. Wired: analyzer-registry always-on (`coverage_posterior`, category `coverage`); `Fuzzer.run`'s stats-interval block feeds it next to `discovery_uniformity`; live status line gains a rare-alarm `cov-post: ece=… bss=… oom=… [MISCAL: …]` bracket; `--report` gains a "Coverage Posterior Calibration" section (Brier/BSS/ECE/bin table/out-of-model mass) beside the Chao2 block. Read-only — nothing schedules on it; the failure mode it can name is the Q1/Q2 admission inflation `core/edge_stats.py` already documents. Cost: tick O(1); the `good_turing_estimate()` walk is O(n_edges) per stats tick, measured 3.4 ms at 100k edges (same class as the `shannon_entropy_global()` walk in the same block). Tests: `tests/test_coverage_posterior.py` (pairing lag, Brier/BSS identities, calibration/discrimination, falsification, Hard Rule 46 A/A control, adversarial partial/NaN dicts, wired-in inspect tests, Mock-safe printer); registry/report regressions extended. Unmeasured: A/B (display-only, no behaviour change to A/B). Handover: `docs/handover/handover_coverage_posterior_2026-12-02.md`.

- **Structure-aware grammars for WAV, GIF, BMP, FLAC, Ogg and AIFF/AIFF-C** (`dictionaries/{wav,gif,bmp,flac,ogg,aiff}.gram`): the first `.gram` files for formats that previously had only `.dict` tokens. Unmutated output is internally consistent — RIFF/FORM/chunk sizes, fmt byte-rate and block-align, `bfSize`/`bfOffBits`/palette lengths, GCT flag vs. table length, LZW payload vs. image descriptor, FLAC STREAMINFO vs. frames with real CRC-8/CRC-16, Ogg pages with real CRC-32 and real libvorbis ident/setup headers — so the mutators, not the grammar, introduce the breakage. Covers PCM/float/A-law/mu-law/WAVE_FORMAT_EXTENSIBLE, 87a/89a GIF with GCE/NETSCAPE/comment extensions, BMP 1/8/16/24/32-bpp + BI_BITFIELDS + RLE8 + OS/2 core header, FLAC constant/verbatim/fixed+Rice subframes, Vorbis/Opus/FLAC-in-Ogg, AIFC `NONE`/`sowt`/`fl32`/`ulaw`/`alaw`. Rules are format-prefixed because `-g dictionaries/*.gram` merges every file and `Grammar.merge` appends alternatives on a name clash. Note the merged grammar's start rule is the first rule of the alphabetically first file, which is now `aiff_file` (was `der`); `Grammar.mutate()` generates fragments from that rule. Tests: `tests/test_shipped_format_grammars.py` (independent size/CRC checkers; ffmpeg and Pillow decode every sampled file when available).
- **`tools/tla/KillChildren.tla`** (+ four `.cfg`): hand-written TLA+ model of the `_kill_children` SIGTERM/SIGINT handler (`services/fuzzer.py`) against `_TRACKED_PIDS` / `_TRACKED_PIDS_LOCK` (`adapters/process.py`), with the handler re-entering the main thread mid-section. `PlainLock=TRUE` reproduces the old self-deadlock; `Guard=FALSE` kills the fuzzer's own group; RLock + `own_pgid` guard passes `FuzzerSurvives`; `KillChildren_leak_gap.cfg` shows a child still in the fuzzer's pgid (pre-setsid) is skipped by the guard and leaks. Run all configs against their expected outcomes: `tools/tla/run_kill_children.sh` (the three failing configs are negative controls and must keep failing).
- **`tools/tla_recover.py`** (TLA+ recoverability): AG EF over a TLC state graph (`-dump dot,actionlabels`); a reachable state with no path back to the goal is a wedge. `--machine persistent` runs it on the generated spec. Fewer-than-bound states (spawns used up) are not judged. Tests: `tests/test_tla_recover.py`.
- **`tools/tla/CovRetry.tla`** (hand-written TLA+ model of `--cov-retry`): the gate (`confirm_runs`, `_rerun_ids` early exit) and the trim judge (`_stable_base`, `_try_cut`). Clean at 3 ids / 3 reruns (2.88 M states); two documented divergences in `CovRetryWitness.cfg`; `tests/test_cov_retry_model.py` replays the same space through the real functions and runs three mutated specs that must fail.
- **`--cov-retry N`** (`core/novelty_confirm.py`, `Fuzzer._confirm_new_coverage`, `CorpusManager._stable_base`): Jackalope-style stable-only admission. A new-coverage input is rerun N times and only ids every run hit count; flickering ids are withdrawn and counted in the summary. `--trim-new-coverage` compares cuts on the stable ids. Implies `--confirm-novelty`; off by default.
- **CVE-derived mutators for the FFmpeg and GStreamer targets** (`hevc_tile_mutate`, `mkv_codec_cfg_mutate`, `vobsub_idx_mutate`; `core/mutations/{hevc_tiles,mkv_codec_cfg,vobsub_idx}.py`): one operator per recent CVE trigger shape the existing ops could not express. `hevc_tile_mutate` parses the HEVC PPS tile grid `hevc_ps_mutate` keeps verbatim (counts, spacing, width/height lists, loop-filter flag; prefix/tail shared with `hevc_ps`) and rewrites it — many non-uniformly spaced tiles are what overflow the fixed DXVA arrays in `ff_dxva2_hevc_fill_picture_parameters` (CVE-2026-125239). `mkv_codec_cfg_mutate` edits the Matroska track codec config behind three matroskademux advisories — bz2 `ContentCompAlgo` (CVE-2026-39043 heap overflow, subtree spliced with parent size vints recomputed), FLAC CodecPrivate metadata-block lengths landing a block exactly at the buffer boundary or leaving a <4-byte tail (CVE-2026-17072 OOB read), A_VORBIS Xiph count/lacing edges (SA-2026-0089) — leaves `webm_chunk_mutate` never enters, and FFmpeg's Matroska demuxer parses them too. `vobsub_idx_mutate` scales the VobSub `.idx` stream table: 1..8 fresh `id:` lines per call, compounding past the 32-slot `vobsub->q[]` array that `ff_subtitles_queue_insert` writes unbounded (CVE-2026-64830), plus id re-tag, filepos/timestamp edges with the line grammar kept. Tests: `tests/test_{hevc_tiles,mkv_codec_cfg,vobsub_idx}_mutator.py` (decoder-reach checks: FFmpeg logs `num_tile_columns_minus1 out of range`, opens the mutated mkv, probes the grown .idx); battery entries in the no-op sweep. Unmeasured: A/B on both targets (ledger).
- **HEVC VPS/SPS/PPS field mutator** (`hevc_ps_mutate`, `core/mutations/hevc_ps.py`): the H.265 sibling of `h264_ps_mutate` for Annex B elementary streams. Parses the VPS/SPS/PPS RBSP into fixed/ue/se fields (profile_tier_level with the constant-width 44-bit constraint block, dimensions, conformance window, bit depths, coding/transform quadtree depths, CABAC/QP fields), rewrites one with edge values, re-packs with the stop bit and re-escapes; escape/unescape and the ue/se edge tables are shared with `h264_ps`. Past sub-layers > 0, scaling lists, RPS sets, long-term refs, tiles/WPP, deblocking control, VUI and extensions the rest is kept verbatim. Round-trips libx265 yuv420p/yuv444p parameter sets bit-exact; a width edit shows in ffprobe `coded_width`. Battery entry in the no-op sweep; `tests/test_hevc_ps_mutator.py`.
- **ROP/JOP gadget triage upgrade** (`--rop-gadgets`, `core/gadgets.py` + `core/elf.py`): the crash sidecar's static gadget scan now sweeps every `SHF_EXECINSTR` section (not just `.text` — renamed code sections of stripped targets, `.plt`/`.plt.sec`/`.init`/`.fini`), detects a second architecture (`machine_arch`, `e_machine` x86-64/aarch64) with an aligned aarch64 decoder (`ldp`/`ldr` from sp = pop equivalents, `mov sp,xN` pivot, `svc` as terminator or body insn, `br`/`blr` as JOP terminators), recognises JOP/COP register-dispatch terminators and new x86-64 opcodes (`xchg rax,rsp` pivot, `add/sub rsp imm` stack-adj, `mov r64,imm64` constant-load, `retf`/`retfq`), and adds a **ret2libc chain** on top of the syscall chain: a PLT-stub inventory (`elf.plt_map`, `.rela.plt`+`.dynsym`+`.plt`/`.plt.sec`, ENDBR64-headed stubs preferred, IRELATIVE rows skipped) plus defined symbols, feasible when a one-arg sink (`system`) and arg0 control exist — covering targets whose syscalls all sit behind libc. Sidecar/`to_dict` keys are additive (`arch`, `sections`, `libc_targets`, `chain_libc_feasible`, `chain_libc`); an x86-64 report without libc data renders byte-identically to the old format. Sweep bounded (Hard Rule 54): ≤16 sections, ≤4 MiB cumulative, ≤4096 gadgets, any clip flagged `truncated`. `tests/test_gadgets.py`, `tests/test_regression_gadget_sidecar.py`, `tests/test_elf.py`.
- **GStreamer demuxer field mutators** (`avi_field_mutate`, `wav_field_mutate`, `flv_field_mutate`; `core/mutations/{field_poke,riff_fields,flv_fields}.py`): edge values into AVI header/index, WAV fmt/ds64/cue and FLV tag-payload/AMF fields read by avidemux, wavparse and flvdemux. `tests/test_{riff_fields,flv_field}_mutator.py`.
- **GStreamer vendoring + build** (`tools/vendor_gstreamer.sh`, `tools/build_targets.sh`): shallow-clones the GitHub mirror at a release tag (default 1.28.9) into `$FUZZ_VENDOR_ROOT/gstreamer-<ver>`; meson+clang static build (core, base, good: isomp4/matroska/wavparse/avi/flv/typefind) into `$FUZZ_BUILD_ROOT/gstreamer-<ver>-{noasan,asan}`, with the same sancov default, ccache and ASAN variants as FFmpeg. The versioned `gstreamer_read_<ver>_{noasan,asan}.so` target pushes CAPS before buffers so demuxer parsers are reached.
- **`p6_flags_diff` target** (`targets/p6_flags_diff.c`): P6 µop flag/alias model (per-register flags, `U2` masks, `MOVEMERGEFLGS`, `MERGE`/`CMOV.Z` CMPXCHG, partial registers, EA wrap) vs the host CPU via JIT. `exh` sweep, `-DP6_BUG` planted bugs, wired in `build_targets.sh`.
- **Raw PMU events and Skylake-X STLB presets** (`--hw-perf-counters`): `rXXXX` names (hex `umask<<8|event`, perf syntax, e.g. `r2008`) open a `PERF_TYPE_RAW` counter, so any CPU event is countable without a code change; presets `skx_dtlb_load_stlb_hit` (0x2008), `skx_stlb_miss_loads` (0x11D0), `skx_stlb_miss_stores` (0x12D0) are accepted only on Intel family 6 model 0x55 (Skylake-SP/X, Cascade/Cooper Lake) and rejected or skipped elsewhere. The cache stats field gains `stlb: Nh Nm` when the presets are open. From the Skylake-X next-page-prefetcher reversing write-up (devsh0, 2026-11-17): forward page walks turn dTLB misses into STLB hits, backward walks and stores do not. Unmeasured on hardware (no PMU in the sandbox). `tests/test_perf_raw_events.py`.
- **Swarm testing** (`--swarm`, `--swarm-prob P`, `core/swarm.py`): each round draws from a random subset of the available operators (Csmith / Groce ISSTA'12), so bugs that need an operator absent become reachable. Per-op inclusion `P` (default 0.5), never empty, order kept. Off by default. `tests/test_swarm.py`.
- **Per-seed swarm masks** (`--swarm-scope seed`, `--swarm-seed-rounds N`, `core/swarm.SeedMasks`): one operator subset held per parent seed for N rounds (default 64), then redrawn, instead of a fresh draw every round. Coins are a keyed hash of (run salt, seed crc32, epoch, op name), so the mask survives `build_ops` shifting between rounds; LRU of 1024 seeds. Bench arm `swarm-seed`. First A/B of per-round `--swarm` (ffmpeg 9.1, 20 seeds x 5000 execs): 8W/12L, McNemar p=0.50, median -658 edges, no crashes.
- **Graded validity energy** (`--validity-energy`, needs `--weizz-tags`): AFLSmart's validity-based power schedule. Seed energy x `1 + 1.0 * f`, `f` = parsed-byte fraction of the seed's Weizz map (`weizz_tags.parsed_fraction_from_meta`, `validity.graded_validity_factor`), clamped to `max_mult * 100`. Seeds with no or a dirty map stay neutral. `tests/test_graded_validity_energy.py`.
- **`fast_exp` / `coe_exp` power schedules** (`--schedule fast_exp|coe_exp`, `core/schedules.py`): the exact AFLFast (CCS'16) formulas. `fast_exp` = `min(2^s/f, 32)` (`M / next_pow2(f)` from level 16), `coe_exp` = `2^s` for seeds at or below the mean log path frequency, floor energy above it; no favored bonus, no level-0 shortcut. `fast`/`coe` stay AFL++'s log2 buckets. `tests/test_schedules.py::TestAFLFastExact`.
- **`weizz_chunk_splice`** (`core/mutations/weizz_structural.py`): AFLSmart cross-seed chunk edit, replacing or inserting after a top-level chunk with a same-`cmp_id` chunk from another corpus entry. Gated by `--weizz-tags`. Structure maps for all Weizz ops now come from a 128-entry LRU (`_smap_for`). `tests/test_weizz_structural.py`.
- **NAL emulation-prevention op** (`NalMutator._mutate_emulation`) and **AVCC/HVCC length op** (`IsobmffMutator._mutate_nal_length`, `avcc_length_size`). `tests/test_nal_emulation_avcc.py`.
- **`mpegps_chunk_mutate`** (`core/mutations/mpegps.py`): MPEG Program Stream unit mutator (PES/pack/system header fields, DVD substream ids). `tests/test_mpegps_mutator.py`.
- **ISOBMFF sample-table op** (`IsobmffMutator._mutate_sample_table`): edge values into `stts`/`stsc`/`stsz`/`stco`/`co64`/`elst` counts and entry fields (elst v0/v1 layouts); entries indexed by bytes present. `tests/test_isobmff_sample_tables.py`.
- **`--corpus-tokens`** (`core/suffix_automaton.py`): repeated substrings across the corpus join the dictionary before the first exec. Off; unmeasured. `tests/test_suffix_automaton.py`.
- **`token_repair` op** (`core/bitap.py`): a token found with 1..k byte substitutions is overwritten with the exact token. `tests/test_bitap.py`.
- **`--orbit-dedup rot@OFF:SIZExCOUNT`**: ring buffers equal under cyclic shift dedup to one exec. `tests/test_orbit_rotation.py`.
- **Sanitizer report throttle** (`core/token_bucket.py`): reports written during snapshot restore (outside the capture window) reach stderr at most 4 per bug, then 1 per 10 s. `tests/test_token_bucket.py`.
- **Classic op arms** `op_hrrn`, `op_qlearn`, `op_tabu`, `op_hill_climb` (`--op-hrrn`, `--op-qlearn`, `--op-tabu`, `--op-hill-climb`): ports from TheAlgorithms/Python. Elo-only, out of `--hail-mary`. `tests/test_classic_op_schedulers.py`. No paired benchmark yet.
- **Pair-cover op arm** `op_pair_cover` (`--op-pair-cover`, `core/schedulers/op_pair_cover.py`): 2-way operator-sequence coverage. Per previous-op row it tries every (prev, next) pair `cover_target` times, then Thompson-samples the pair posterior shrunk toward the op's marginal. Elo-only, out of `--hail-mary`. `tests/test_regression_pair_cover_scheduler.py`. No paired benchmark yet.
- **`tools/dir_seeds.py --decompress`** (`tools/unpack.py`): zip, tar(.gz/.bz2/.xz) and gzip/bzip2/xz files are sent as their members while walking, one level deep, bounded per member and per file. `tests/test_dir_seeds.py`.
- **`tools/tcp_corpus.py`**: TCP listener that only builds a corpus: every message (any feeder) written to `CORPUS/seeds/<h[:2]>/id_<h>`, deduplicated by a persistent `--bloom` file and by the disk. `tests/test_tcp_corpus.py`.
- **TLA+ model of afl_shim.c's guard frame, generated from the C** (`tools/c_to_tla.py`, `tools/c_frontend.py`, `adapters/afl_shim_model.py`, `tests/test_c_to_tla.py`, `tests/test_tla_shim_guard.py`; 2026-12-01). `python tools/c_to_tla.py --check` parses `afl_shim.c` with tree-sitter-c (`pip install .[tla]`), translates `__afl_guard_run` (split at `entry(..)` and the `sigsetjmp` landing), the crash/exit/timeout signal handlers, `__afl_guard_escape` and the handler install/restore/take/check functions into a `@tla.machine`, then runs `tla_extract` and TLC. Invariants: `NoJumpToDeadFrame`, `NoDeadFrame`, `UnwoundBetweenCalls`, `HandlersLiveInFrame`; the current C passes (114 states) and mutating the C (frame check dropped in the crash, exit or tick handler, landing not popping the frame) is caught. `adapters/afl_shim_model.py` is the earlier hand model (`tla_extract.py shim_guard --check`); its `--c-drift` mode lists every C function that writes the guard globals or calls the jump primitives, so a new writer cannot appear unmodeled. Abstraction, not a C compiler: three state globals become booleans, other conditions are havoc'd. Not modeled: nesting, the fork child (`__afl_guard_atfork_child`), the abort paths, the tick-versus-crash race. The coverage table is modeled separately (`ShimTable`, below).

### Fixed

- **`_cobs_enc` / `_lz_tokenize` quadratic paths** (found by quadfix): COBS re-sliced the chunk tail every 254 bytes (4 MB zero-free: 2.3 s -> 3 ms); the LZ parse walked every chain entry left of the 32 KB window at each position (128 KB zeros: 0.4 s -> 0.02 s), now dropped once. Output byte-identical; small inputs unchanged. Tests: `tests/test_regression_cobs_enc_speed.py`, `tests/test_regression_lz_tokenize_speed.py`.

- **Wall alpha-beta pruning was unsound** (`Z3Solver._alpha_beta_wall`): the child window was not shifted by the pick's reward, so ~49% of random 5-condition walls got a non-minimax value. Search moved to `core/wall_search.py` with shifted windows; tests: `tests/test_regression_wall_search_window.py` (truth = memoized unpruned minimax). Wall search now orders moves widest-taint first: 2x fewer nodes at n=5. `Prune.PVS` added, opt-in, unmeasured win (no gain over ordered alpha-beta). The wall head can differ from before on ties.

- **Three O(n²) loops removed**: `saved_crash_sigs` dedups with a dict instead of `sig not in list`; `LineageTree._trim_inactive` pops from a `deque` (`popleft`) instead of `list.pop(0)`; `combinadic.rank_perm` counts removed values with a sparse Fenwick tree (O(m log n), no O(n) setup) instead of `avail.index` + `avail.pop`. Behaviour unchanged. Tests: `tests/test_regression_quadratic_fixes.py`.

- **`--save-core` waits for seed calibration**: `RLIMIT_CORE` is no longer raised at CLI start and no core is written while seeds calibrate (the `[coredump] ...` lines interleaved with `Seed calibration` progress). `Fuzzer._arm_core_dumps()` runs right after `_calibrate_seed_baselines()`, raises the limit, and dumps the crashes queued during calibration (`save_crash` still funnels every path, so crash-on-load seeds keep their cores). Tests: `tests/test_regression_coredump_seed_replay.py`.

- **`--save-core` skipped a dump silently when the child exited without a signal and wrote nothing to stderr** (`src/fuzzer_tool/services/fuzzer.py`, `adapters/coredump.py`, `tests/test_regression_coredump_silent_skip.py`, `tests/test_tla_coredump_trigger.py`; 2026-12-02). Found by applying Hard Rule 64 to the core-dump trigger: new TLA+ machine `CoreDumpTrigger` (`python tools/tla_extract.py coredump_trigger --check`) models `Fuzzer.save_crash` -> `_dump_crash_core` over every crash path, with `NoCrashWithoutAttempt`, `NoDumpWhenDisabled`, `NoDumpForKnownCrash` and `NoSilentSkip`. TLC found `NoSilentSkip` failing on the code as merged (`crashes: N`, `coredumps: 0`, no `[!coredump]` line, the symptom the previous change meant to remove). `_dump_crash_core` now always prints a reason, the child's log when it wrote one. Four mutants (dump hung off one pass, the silent branch back, `--save-core` ignored, duplicate signature dumped) are each caught.
- **`--save-core` produced no core for crashes found before the main loop** (`services/fuzzer.py` `Fuzzer.save_crash`, `services/fuzz_round.py`; 2026-12-01). The dump hung off two call sites gated on a `calibration_complete` flag, so the initial seed replay (which runs first) and the calibration pass never dumped: a corpus whose seeds crash on load — the case the feature exists for — reported `crashes: N` and `coredumps: 0`. The dump now hangs off `Fuzzer.save_crash`, the single choke point every crash path funnels through (seed replay, calibration, both mutation paths, TCP ingest, trim), and the flag is gone; `--lite`'s `_lite_crash` had no dump at all and is covered by the same change. A failed dump is no longer silent: the child's stderr is printed under `[!coredump]`. Also fixed the child running with `cwd=<private temp dir>` and a relative target path (`run_direct_no_guard` now absolutizes like `run_exec_no_guard`), which failed the `dlopen` with "cannot open shared object file". Verified end-to-end (gstreamer 1.28.9, cmplog-compiled `.so`): 1 seed -> `crashes: 1`, `coredumps: 1`, 19 MB `<stem>.core`. Tests: `tests/test_regression_coredump_seed_replay.py`, `tests/test_coredump_module.py::test_direct_child_gets_absolute_target`.
- **Coverage-table claim race in `afl_shim.c`: `__afl_slot_claim` is now a compare-and-swap** (`src/fuzzer_tool/adapters/afl_shim.c`, `tests/test_shim_claim_race.py`; 2026-12-01). `__afl_probe_slot` loaded a slot, saw it empty, then stored plain; a concurrent claimant (a second thread, or a signal handler running instrumented code) could take the slot in between and the store overwrote it: that edge vanished and `dropped_edges` stayed 0 (`tools/tla/ShimTableRace.tla`, `Cas = FALSE`). The claim is now one 8-byte CAS against the entry the caller loaded; on failure it judges the slot again (returns 0 if a different edge holds it so the walk continues, -1 if this edge is already there so the probe treats it as existing). Counts stay plain; a lost bump is benign. The claim is the cold path, so the hit path is unchanged apart from one cold branch. `test_stale_claim_does_not_overwrite_and_reports_who_holds_the_slot` replays the lost-race schedule with only a C compiler; the gdb replay lost its `xfail`. Not verified here: the gdb replay and the clang-built shim tests were skipped (no gdb or clang in this environment), and threaded stress runs did not reproduce the loss on the old code either, so the deterministic test is the evidence.
- **`tla_extract` explored only one branch of `@tla.opaque(True, False)`** (`tools/tla_extract.py`; 2026-12-01). `False` was written as the string `"False"`, which `Syscalls.Truthy` reads as true, so the False outcome was never taken and a model of afl_shim.c's guard frame passed vacuously. `False` is now the empty string. The `coredump` model, which uses the same pattern, still checks clean.
- **Integer state in the TLA+ toolchain: `tla.Kind.INT`, and the write-guard counters translated from the C** (`src/fuzzer_tool/core/tla.py`, `tools/tla_extract.py`, `tools/tla/Syscalls.tla`, `tools/c_to_tla.py`, `tests/test_tla_int.py`, `tests/test_c_to_tla_int.py`; 2026-12-01). The extractor had only booleans, handles and strings (integers were TLA strings), so counters were abstracted away. `INT` is a counter in `0..IntMax` (`Bounds.max_int`, new cfg constant `IntMax`) with comparisons, `+`/`-`, `+=`/`-=`, truthiness and havoc stores; out-of-range stores are the invariants `IntNoUnderflow` (the C's unsigned wrap) and `IntBound` (bound too small), never clamped. Thread models refuse it. `c_to_tla.py` gained an event-only path (`--spec wguard`) over the same translator: integer expressions, `++`/`--`/`+=`, `return <int>`, `__atomic_{fetch_add,add_fetch,fetch_sub,sub_fetch}` hoisted into statements, and an `mprotect` effect on a ghost flag; integer arithmetic it can not translate exactly is a hard error. Applied to `__afl_wguard_mp_open/close/land/snap`: `WritableIffOpen`, `DepthIsTdepth`, `LandRestores` hold on the real C (41 states). Two failures on the first run were model flaws, not C bugs (a property checked after the call had ended; a `close` below the entry depth, which the C never does, now an explicit assumption). Six C mutants each trip their invariant. Not covered: threads (the residual race the C comment names), the PKEY path, liveness, the Lean backend.
- **TLA+ model of afl_shim.c's coverage table** (`tools/tla/ShimTable.tla`, `ShimTableRace.tla`, `run_shim_table.sh`, `tools/shim_table_drift.py`, `tests/test_tla_shim_table.py`, `tests/test_shim_table_drift.py`, `tests/test_shim_claim_race.py`; 2026-12-01). Hand-written (the extractor has no integer/array kinds): probe window with wrap, claim, in-place reclaim of a stale same-edge slot, saturating counts, 8-bit generation tag with wipe on wrap. Invariants `NoDup`, `Occupancy`, `NoGhost`, `LiveComplete`, `LiveCounted` hold on the current code (2949 states). Negative controls for the two earlier fixed bugs still fail as they should: `Reclaim=FALSE` -> `NoDup`, `WipeOnWrap=FALSE` -> `NoGhost`. `ShimTableRace` found the claim race fixed in `95609fe9`: with the plain store (`Cas=FALSE`) two threads can both load one slot empty and one edge vanishes with `dropped_edges == 0` (replayed on the compiled shim in gdb); with the CAS (`Cas=TRUE`, the code now) it holds (36888 states). `tools/shim_table_drift.py` parses the C with tree-sitter-c and checks what the specs rest on (CAS claim, probe decision order, no other plain store, 8-bit tag, wipe on wrap, drops counted); its test mutates the C six ways and runs the real pre-fix source, and each must be reported.
- **`verify` coredump cross-check follow-ups** (`adapters/coredump.py`, `cmd_verify`, `docs/TODO.md`; 2026-11-30). (a) Executable (non-`.so`) targets are now core-checked: `run_exec_no_guard` spawns them directly (stdin, or `-F` file mode) with `RLIMIT_CORE` and merged `ASAN_OPTIONS`; gdb runs on the target itself (works when it defines `fuzz_shm_run`), otherwise the raw-core scan can confirm (`MATCHED`) or fail (`ERROR`), never `MISMATCH`. (b) `verify --no-core-sidecar` and `--core-sidecar-max-mb` (default 256, 0 = no cap) bound the full `<stem>.core` sidecar; the input-sized `.core_extracted.bin` is always kept. (c) The core is picked by the spawned child's pid (`core.<pid>`, whole-number match) before falling back to the newest, so a `%p`/`%t` pattern plus a forking target no longer risks a foreign core. (d) Removed the unused module-level `cross_verify()` (`cross_verify_with_extracted` is the single verdict function). (e) systemd-coredump hosts: when `core_pattern` pipes to `systemd-coredump` and `coredumpctl` exists, the core is fetched with `coredumpctl dump <pid>` (polled up to 5 s); `core_pattern_warning()` no longer warns in that case. Tested with a fake `coredumpctl` only, not on a real systemd host. (f) ASAN preload decision pinned by tests: undefined `__asan_init` -> preload, defined or absent -> none. gcc's `-static-libasan -shared` leaves the symbol undefined, so it still needs the preload. Tests: gcc-only real-process tests (the clang ones skip on gcc-only hosts), core selection, coredumpctl shim, exec targets, CLI sidecar flags.
- **`verify` coredump cross-check could not deliver its headline capability** (`adapters/coredump.py`, `cmd_verify`; review of 2026-11-30). (1) The GDB dump was `dump binary memory FILE $buf $size` — `$buf` is an unset convenience variable and the last argument is an end address, not a length — so GDB extraction failed on every run and `MISMATCH` was unreachable. A gdb Python snippet now reads the first two arguments of the innermost `fuzz_shm_run` frame (any names) and dumps `[ptr, ptr+size)`; GDB runs against the core's real executable (the Python interpreter) instead of the `.so`. (2) The hex-scan fallback over GDB's stdout returned the first hex run (`db` from `GNU gdb`) as the "extracted input"; it is deleted and stdout is never parsed. (3) `subprocess.TimeoutExpired` escaped `run_direct_no_guard`, killing the whole `verify` batch and leaking the temp dir; a hang is now `(False, None, "timeout ...")`. (4) `crashed` was `returncode != 0`: a clean exit aborted by LeakSanitizer, a missing target and a Python error all read as crashes. It is now a signal death (`returncode < 0`), `detect_leaks=0` is the default in the merged `ASAN_OPTIONS` (a user value is kept), and a load failure exits with a distinct code. (5) `/tmp/fuzzer_coredump_child.py` and `/tmp/fuzzer_coredump_extracted.bin` were fixed, racy, symlink-prone paths: the child now runs via `python -c` and GDB writes into a private temp dir. (6) The `/tmp/fuzzer_core_<pid>_*` core copies were never deleted (a few hundred crashes could orphan hundreds of GB); the copy is a unique `mkstemp` file and `verify` unlinks it after writing the `.core` sidecar. A failed copy is reported instead of swallowed (`except Exception: pass`). (7) The fallback core scan is `mmap.find` (C speed, no `read_bytes()` copy) instead of a pure-Python sliding window (~220x). (8) libasan is preloaded only when the target references it without defining it (`nm -D`), with a `find_library` fallback, instead of unconditionally from a hardcoded x86-64 path. (9) The coredump step runs only for `.so` targets (an executable cannot be `dlopen`ed and printed a misleading `rlimit restricted`), and a `NO_CORE` line now names a piped or absolute `core_pattern` (`core_pattern_warning()`) or the child's last stderr line. The `cross_verify` verdict logic lives in one function now (`cross_verify` delegates to `cross_verify_with_extracted`); dead `_SIGABRT_EXIT`/`_SIGSEGV_EXIT` removed. Tests: `tests/test_coredump_module.py` (real clang + gdb; adversarial gdb output, hang, benign input, missing target, forced `MISMATCH`), `tests/test_verify_coredump_cli.py` (sidecars, no `/tmp` leak, benign `.so` gets no coredump step). The TLA+ model `CoredumpCrosscheck` was updated to match (see Changed).
- **`_kill_children` teardown** (`adapters/process.py`, `services/fuzzer.py`): `_child_pids()` is now lock-free (`list(set)` is one atomic C call, retried on `RuntimeError`), so the SIGTERM/SIGINT handler can never wait on `_TRACKED_PIDS_LOCK`. A live direct child still in the fuzzer's own pgid (recorded before `setsid`) is now `SIGKILL`ed by pid (`_is_live_direct_child`, `waitid(WNOWAIT)`) instead of being skipped and leaking; a reused pid (not our child) is still left alone. `tools/tla/KillChildren*.cfg` updated: `LockFree`/`Fixed` constants, new `plain_lockfree` config passes; `leak_gap` (`Fixed=FALSE`) documents the old leak.
- **`PersistentLoader` wedged after a failed restart** (found by `tla_recover`, 35 wedged states): a restart whose `start()` returned False (`Popen` EAGAIN, no READY), or whose rerun died again, left `_ready` False and every later `run_one` returned -2 forever; nothing else calls `start()`. `run_one` now revives a loader that is down but not closed (`_closed`, set by `stop()`, cleared by `start()`), at most once per gap (1 s doubling to 60 s, reset on success) because `start()` can cost `_INIT_TIMEOUT` (30 s). Failure paths inside `start()` and the throughput restart use `_teardown()`, which does not close. `tests/test_regression_persistent_revive.py`.
- **`rand_pool` audit fixes R-01..R-08** (`core/rand_pool.py`, `cli/commands.py`, `docs/handover/handover_rand_pool_audit_2026_11_27.md`): `fuzz --seed` defaults to a fresh random 63-bit seed (`resolve_seed`, printed in the banner) instead of 42, so reruns no longer replay one mutation stream; `-s N` still replays exactly, and `RandPool` itself stays deterministic. `_MODULO_SAFE_MAX` 2**30 -> 2**20 (relative bias <= 2.4e-4; 2**30 admitted 25%) with the comment corrected: widths above 2**20 now rejection-sample, so seeded streams change for those ranges only. `categorical()` raises `ValueError` on negative/NaN/inf weights (the `IndexError` for empty/zero-sum is unchanged). `inject_entropy` also hashes the draw position. Opt-in thread-ownership check (`FUZZER_RAND_THREAD_CHECK=1` or `python -X dev`). `configure_rand_floyd()` defaults to `True`. List-form empty-range `[]`, `sample` clamping, the 2**-32 `random()` resolution and the not-refilled contracts are documented, not changed.
- **PR #449 review follow-ups** (`afl_shim.c`, `adapters/inprocess.py`): guarded `abort()` on a worker thread, with SIGABRT blocked on entry, or under a handler set via `sigset()` returned into the target; the `--abort-is-crash` cache raced between threads (TSAN); with `--snapshot-restore off` a lock held at an abandoned call stayed held and every later input timed out (globals now restored after abandoned calls only). `tests/test_regression_review_449.py`.
- **direct_lite died on the second UBSAN report** (`cli/ldpreload_wrapper.py`): `halt_on_error=1` ran Die() under UBSAN's report lock; after the guard recovered it, the next report hit "nested bug" and `_exit(1)`ed the fuzzer silently. UBSAN now runs in recover mode, as ASAN does. `tests/test_regression_direct_lite_ubsan_recover.py`.
- **Guarded `abort()` swallowed** (`afl_shim.c`): inside `__afl_guarded_call` the abort() override returned, so in-process UBSAN/assertion aborts never reached the crash classifier. It now raises `SIGABRT`; the guard recovers it, the fuzzer records the crash and continues. Out-of-guard (one-shot, forkserver) behaviour unchanged. `tests/test_regression_abort_is_crash.py`.
- **MPEG sniffers** (`core/operator_registry.py`): `nal_chunk_mutate` claimed MPEG-1/2 video, MPEG-PS and MPEG-4 Part 2 (now requires forbidden_zero_bit 0); `mp3`/`adts_chunk_mutate` missed ID3v2-prefixed files (`core/mutations/id3.py`; tag passed through); `isobmff_chunk_mutate` missed fMP4 segments and non-`ftyp` QuickTime heads. `_op_mp3/adts_chunk_mutate` no longer pre-parse (an ID3-prefixed seed was replaced by a generated stream). `tests/test_regression_mpeg_sniffers.py`.
- **`mpegts_chunk_mutate` PAT edits were dropped by FFmpeg**: no CRC-32/MPEG-2 fixup (FFmpeg skips PSI sections with a bad CRC), and the PMT-PID write landed one byte early, corrupting `program_number`. Generated PAT/PMT now carry valid CRCs. `tests/test_mpegts_mutator.py`.
- **Snapshot restore on ASAN targets**: restore wrote over ASAN global redzones, 3 reports per exec (libbase64_read_asan 131 -> 553 eps). Spans now skip poisoned bytes. `tests/test_global_snapshot.py`.
- **libbase64 target** (`targets/libbase64_read.c`): stream decode aborted on every payload ending in a partial quantum (one-shot fails it via `state.bytes`, the stream call returns 1); chunks capped at 128 bytes (4096 left ~99% of seeds unsplit), split within the first 512 bytes; payload decoded from an exact-size copy so ASAN sees over-reads. `compile_libbase64_objects()`: a probe-dropped codec kept `HAVE_<codec> 1` and failed the target. `base64_chunk_mutate`: sniffer skips the stream seed byte and ignores encode modes, pad op yields a valid quantum, generator batched. `tests/test_regression_libbase64_target.py`.
- `SentLog.save()` (`--sent-bloom`) re-added already-saved records to `n_added` on a second save.
- **`--tcp-mode direct`** (`services/tcp_ingest.py`): received TCP seeds skip the fuzz round; all queued seeds run unmutated before each iteration, edges recorded, admitted to the corpus only on new coverage (`--admit-all`: every clean seed). Every TCP seed now logs `Ran seed id_<h>`, is never re-rolled by the dedup gate, and the run ends with a received/ran/dropped/unrun line. `tests/test_tcp_ingest.py`.
- **`BloomFilter.merge(other)`** (`core/bloom.py`): in-place OR of a same-layout filter, returns whether any bit changed. `--sent-bloom` saves now merge into the file on disk instead of overwriting it, and skip the write when nothing changed. `tests/test_bloom_merge.py`.
- **`--max-size N`** on `tools/chrome_cache_seeds.py`, `blockfile_seeds.py`, `dir_seeds.py`: skip seeds whose full size exceeds N (counted as `too big`); `--max-bytes` still truncates.
- **`tools/dir_seeds.py`**: walks directories and sends every file as a `--tcp-listen-port` seed. Same flags as `chrome_cache_seeds.py`; `--types other` selects files without a known magic. `tests/test_dir_seeds.py`.
- **`tools/blockfile_seeds.py`**: sequential carve of back-to-back media in block files (Chromium `data_N`, dumps); each message sent as a `--tcp-listen-port` seed. Same flags as `chrome_cache_seeds.py`. `tests/test_blockfile_seeds.py`.
- **`tools/chrome_cache_seeds.py`**: carves media from all Chrome/Chromium profile caches and sends each as a `--tcp-listen-port` seed. `tests/test_chrome_cache_seeds.py`.
- **TCP seed ingestion** (`--tcp-listen-port`, `--tcp-listen-host`; `adapters/tcp_seed.py`): each TCP connection's bytes become a seed, popped in `mutate()` and run through exec/coverage/crash/admit. Bounded inbox, loopback by default. `tests/test_tcp_seed.py`.
- **Stack-depth novelty** (`--stack-depth-max`, `core/stack_depth.py`, `services/fuzz_round.py`): admit a clean run deeper than the campaign max (honggfuzz). Needs SHM. Unmeasured. `tests/test_stack_depth_max.py`.
- **`cmp_solve` operator** (`core/cmp_solve.py`): write a cmplog operand (exact or +/-1 LE) over the lowest partially matching window (honggfuzz `mangle_CmpSolve`). Unmeasured. `tests/test_cmp_solve.py`.
- **More opt-in perf counters** (`adapters/perf_event.py`): `l1d_write_access`, `l1d_write_miss`, `l1i_read_miss`, `bpu_read_access`, `bpu_read_miss` (L1I/BPU cache ids and the write op added to the `PERF_TYPE_HW_CACHE` encoding) and `bus_cycles`, selectable with `--hw-perf-counters`; `stats` gets `total_<name>` for each. Not in the defaults: BPU and L1I events are missing on many CPUs and VMs. Not run on real hardware. `tests/test_perf_cache_events.py`.
- **Real IPC, stall rates and corrected software event ids in the perf adapter** (`adapters/perf_event.py`, `services/stats.py`): `cpu_cycles` joins the default `--hw-perf` set and `PerfCounters.stats` gains `total_cpu_cycles`, `ipc` (instructions per cycle, 0 without cycles) and `ipb` (instructions per branch, what `ipc` used to report). New opt-in counters `stalled_cycles_frontend`, `stalled_cycles_backend`, `ref_cycles`, `page_faults_major`, `context_switches`; stalls add `stall_frontend_rate` / `stall_backend_rate`. The `perf:` line now prints `ipb:` always, ` ipc:` only when cycles were counted, and ` stall:<f>%f/<b>%b` only when stall events were counted. **Fix:** `page_faults` used software id 1 (`TASK_CLOCK`) and the MIN/MAJ constants were 1/2; they are 5/6 in `enum perf_sw_ids`. Stalled-cycle events are absent on many CPUs, hence not default. Not run on real hardware. `tests/test_perf_cycles.py`.
- **Branch miss rate in the perf adapter and the `perf:` stats field** (`adapters/perf_event.py`, `services/stats.py`): `PerfCounters.stats` gains `branch_miss_rate` (`total_branch_misses / total_branches`, 0 when no branches were counted) and the `perf:` status line prints it as `<n>bm <rate>%` before `ipc:`. The `branch_misses` counter itself was already in the default `--hw-perf` set. Not run on real hardware (sandbox has no PMU). `tests/test_perf_branch_miss_rate.py`.
- **L1D counters in the perf adapter and a `d1:` stats field** (`adapters/perf_event.py`, `services/stats.py`): `l1d_read_access` and `l1d_read_miss` (`PERF_TYPE_HW_CACHE`, config `L1D | OP_READ<<8 | ACCESS/MISS<<16`) join the default `--hw-perf` set; `PerfCounters.stats` gains `total_l1d_read_access`, `total_l1d_read_miss`, `l1d_miss_rate`. The status line prints ` | d1: <reads>r <misses>m <rate>%` after `perf:`, and omits it when no L1D access was counted (VMs without HW cache events). Five default counters can exceed the PMU's general-purpose slots; reads are not scaled for multiplexing. Not run on real hardware (sandbox has no PMU). `tests/test_perf_l1d.py`.
- **E-value diagnostic next to McNemar** (`core/exact_tests.py::mixture_e_value`, `tools/lib/bench_paired.py`): `compare()` returns `e_value` and the pooled and per-target tables show an `E` column. It is the uniform-mixture likelihood ratio on the win/loss counts, `2^n b! c! / (n+1)!`, so `1/E` is an anytime-valid p-value (Ville) that does not depend on pair order or on when you stop. Diagnostic only: Holm, the strata verdict and every promotion rule still read McNemar. Kuszmaul (arXiv 2610.19239) is the reason the bet is a capped mixture and not an all-in: with leverage the bound weakens from 1/r to r^(-1/L). No A/B involved.

### Changed

- **Startup on large targets**: the K-Scheduler graph decodes in C (`fs_cfg`); a 120 MB ASAN FFmpeg starts in 7 s, was over 130 s.
- **Likelihood distance refresh 1.4–2.4x faster** (`core/analyzers/analyzer_distance.py`, port of contour-search-evolved M61/M68/M95/M137): blocks renumbered 0..n-1 once per CFG into a flat reverse adjacency (`_RevGraph`, cached across `reweight`); `_edge_bits` replaces the per-edge `_branch_bits` dict; reverse Dijkstra pushes on improvement only and drops stale pops. Values exactly equal (`tests/test_distance_int_index.py`, oracle = old code). Ledger 216 (win), 217 (`harmonic` port slower at one target per function: not shipped).

- **`CoredumpCrosscheck` TLA+ model mirrors the real routing** (`adapters/coredump.py`): added `empty_input` (saved `.bin` empty -> `MATCHED` without extraction, the shortcut the model lacked), `scan_found` (gdb fails -> raw-core scan: hit `MATCHED`, miss `ERROR`; before, any gdb failure was `ERROR`) and `done` (a verdict exists). A core now needs a signal death. New invariants: `CoreNeedsCrash`, `MismatchNeedsGdb` (`MISMATCH` is reachable only through gdb extraction), `ErrorExcludesMatch`; `NoPrematureMatch` accepts gdb, scan or the empty shortcut as evidence. TLC (79 states) and Lean (84) accept all five coredump invariants. `tests/test_coredump_model.py`: the model verdict equals `cross_verify_with_extracted` over all 64 outcome combinations (gdb and scan mocked), TLC accepts the model, and three mutated copies each fail their named invariant (scan miss still `MATCHED`; core without a crash; gdb failure not routed to the scan).
- **Corpus bloom removed** (`adapters/filesystem.py`, `services/fuzzer.py`, `cli/commands.py`): the save paths decide on `seen_hashes` alone. The bloom could never say "no" for a set member, so it never changed a result, and cost 1.29 us per check vs 0.03 us for the set. `bloom` parameter dropped from `save_to_corpus`, `save_irreplaceable`, `save_crashing_seed`, `save_timeout_seed`, `load_corpus`; `Fuzzer.bloom` gone. `tests/test_regression_bloom_audit.py`.

- **New-coverage trim is opt-in** (`--trim-new-coverage`, `services/fuzz_round.py`): the AFL `trim_case` walk no longer runs on every admission by default (~98% of an FFmpeg campaign). `--no-auto-minimize` still overrides it. `tests/test_trim_gate.py`.
- **Gram eigensolvers use Lanczos** (`core/gram_matrixfree.py`): `top_eigenpair` (power iteration, two matvecs per step, the second a repeat of the next step's first) and `top_k_eigenpairs` (block subspace iteration) are one-pass Lanczos with full reorthogonalisation and a Ritz-residual stop. `top_k_eigenpairs` adds deflation rounds so repeated eigenvalues are still counted. `DEFAULT_MAX_ITER` 1000 -> 200 (it now caps basis rows, S x steps floats). Synthetic seed-gram operator (`core_stripped`, the weighting `--seed-gram-scheduler` uses): top-1 3.6-13.7x faster (S=6..10000), top-6 17-60x; `binary`/`rarity` weighting 0.5-2x (small S, big spectral gap: +0.1-0.2 ms). Eigenvalues agree with the old code to ~1e-9. Two-pass Lanczos (lukefleed.xyz, 2025-11) not used: the S x 20-40 basis is small, and it measured ~2x slower. No fuzz-run measurement.
- **Fewer per-exec costs in op listing and coverage fold** (`core/operator_registry.py`, `services/operators.py`, `adapters/native_scan.{c,py}`, `adapters/shm.py`): `available()` reuses `mutate()`'s context and memoizes steady gates with the format mask; the coverage slow path gathers and folds in one C call (`fs_live_fold`). `tests/test_regression_available_ctx_steady.py`, `tests/test_native_live_fold.py`.
- **Crash-heavy runs: fewer triage spawns, MI rebuilds and prune walks** (`services/corpus_manager.py`, `core/crash_symbols.py`, `core/analyzers/analyzer_crash_eta.py`): known site-keyed signal crashes skip ptrace triage; the crash-MI sampler rebuilds at power-of-two crash counts plus its 50-exec cadence; `_prune_files` no longer re-walks `seeds/pruned/`. `tests/test_regression_triage_known_crash.py`, `tests/test_regression_crash_mi_crash_invalidation.py`, `tests/test_regression_prune_skips_pruned.py`.
- **Collect rounds keep the per-site cmplog vector** (`core/cmplog.py`, `services/fuzz_round.py`): `collect_tokens()` re-drained the counters after `_execute` had, resetting `last_site_asserted` to `{}` with no exec in between; `_cmp_progress` saw no per-site progress on every collect round (every round while the pair pool is < 500). The round now passes `CountsDrain.SKIP`; other callers keep the combined drain. `tests/test_regression_collect_tokens_site_vector.py`.
- **FFmpeg frame-pointer warning no longer fires on every build** (`tools/build_targets.sh`): `warn_if_frame_pointer_omitted` read only `config.mak`, where configure appends `-fomit-frame-pointer`, and missed `FFMPEG_MAKE_FLAGS`' `ECFLAGS=-fno-omit-frame-pointer`, which `ffbuild/common.mak` appends last. It now takes the make flags and counts `ECFLAGS` last. ffmpeg_read 9.0.2 noasan: rbp frames in 10,775/10,779 functions, ctx on 1.68x edges. `tests/test_ctx_collapse_selfcheck.py`.
- **Distance-table lookup bounded by max displacement** (`adapters/shm.py`, `afl_shim.c`): `DistanceTableShm` appends a u32 trailer after the slots holding the largest home-to-slot distance D; the shim walks at most D + 1 slots instead of the whole table, so a table with no empty slot no longer costs a full scan per miss. No offset moves (no `__AFL_SHM_LAYOUT` bump: separate segment, appended field); no trailer or D >= capacity keeps the full walk. Lookup parity: 15-16 ns/lookup old and new at 1k/50k/300k entries. `tests/test_regression_shim_bitops.py::TestDistWindow`, `tests/test_shm_distance_channel.py::TestMaxDisplacementTrailer`.
- **Shapley dense store widens to int64 on fused-only runs** (`core/shapley.py`): the uint32 widen check ran only in `fold()`, which fused writes skip. Now `add()` tracks an exec-count bound on every total and widens when it reaches 2**31; `fold()` drops its `total.max()` scan. `tests/test_shapley_keep_all_edges.py`.
- **Shapley tracker keeps every edge** (`core/shapley.py`): no edge cap, no eviction. Batch Misra-Gries (replaced; `reduce_counts` removed) dropped a whole 19,000-edge exec (0 edges kept). Counters for narrow runs, one-time migration to a dense uint32 matrix for wide execs or past 1M pairs. Measured vs Misra-Gries master, us/exec record+read: 60 edges x <=8 ops 56.6 -> 37.5, 500 x <=2 165 -> 100, 2000 x <=8 917 -> 310, 30k-edge pool 2000 x <=8 2675 -> 840 (keeps 30,000 edges, not 9,898); 10 x 1 3.5 -> 3.9. Cost: 129-236 MB and a 1.25-4.0 s end-of-run report at 30k edges. Report's cap note removed. `tests/test_shapley_keep_all_edges.py`.
- **Shapley `record` drops a redundant per-exec set update** (`core/shapley.py`): `_all_edges` duplicated `_edge_total`'s keys; it is now that key view. `record` -10 to -20% at 10-2000 edges/exec. A dense count matrix alone is slower below ~250 increments/exec (see `docs/handover/handover_marginal_optimizations_2026-11-04.md`); the entry above uses it only for wide execs. `tests/test_regression_shapley_prune.py`.
- **`_record_attribution` scans the SHM table once per exec** (`services/fuzz_round.py`): Shapley, MI and TE each called `_get_current_edge_set()` and built their own set (~110 us per call at 2000 edges, ~520 us at 6000); they only read it, so one set now serves all three (`_record_te` still fetches its own when called without one). Saves one scan per extra enabled consumer per exec. `tests/test_regression_attribution_single_scan.py`.
- **`ShapleyAttribution` keeps counts operator-major** (`core/shapley.py`): `record()` took the whole per-exec edge set through a per-edge x per-operator Python loop; it now does one C-level `Counter.update` per operator (`_op_edge_count`), `_edge_total` is a `Counter`, and `_edge_op_count` is a cached edge-major view built on read. `_prune_edges` ranks with `np.lexsort` and visits only edges an operator holds; `_add_edge_credit` is one numpy pass (dense bincount below `DIRECT_MAX_ID`). 40 ops, ~2060 edges/exec overlapping: `record` 744 -> 324 us, `shapley_values` 20.7 -> 10.9 ms; 2000 random edges/exec with pruning: 7177 -> 4105 us; 8 new edges/exec: 31 -> 20 us. State identical to the previous implementation (differential run, 1500 records, with and without pruning); credits differ at 1e-17 (float summation order). `tests/test_regression_shapley_prune.py`.
- **`ShapleyAttribution._prune_edges` uses the edge->operator index** (`core/shapley.py`): each dropped edge was discarded from every operator set (edges x operators, ~1.3M `discard` calls per prune at 264 operators); it now visits only the operators that saw the edge. State identical to the old scan (differential run, 6000 records). `record()` with 8 edges, 3 operators, 264 operators, 10k-edge cap: 131 -> 31.5 us/call. `tests/test_regression_shapley_prune.py`.
- **`edge-dump` reads the touched bitmap on target-sized tables** (`services/edge_export.py`): b3e4e848 sized the replay table by `estimate_map_size(target)` (up to 524288 entries) instead of 8192, so the per-seed full-table walk in `edge_id_array()` (56 us at 8192, 439 us at 262144, 899 us at 524288 with 2000 live edges) became half of the run. Vendored ffmpeg 9.0.2 (minimal, clang sancov), 2800 synthetic seeds, `--inprocess-direct`: 771 -> ~1500 seeds/s; `_live_entries` was 1.95 of 3.9 s under cProfile. From `TOUCHED_SCAN_MIN_ENTRIES` (65536) up the replay uses `touched_scan=True`; mean edges per seed unchanged (930 vs 932). Edge ids are not reproducible run to run in this setup (baseline vs baseline differs), so sets were not compared bytewise. `tests/test_edge_export.py` stand-in now accepts the constructor arguments (37 edge-export tests had been failing since b3e4e848).
- **`ffmpeg_read` stream_info window 1 MiB -> 64 KiB** (`targets/ffmpeg_read.c`, `FFMPEG_PROBESIZE`, `-D` overridable, below 1 is a build error): FFmpeg's wav demuxer probes every PCM_S16LE stream by rescanning up to 128 KB with every demuxer's probe, and the MP3 probe tries each byte offset, so a wav seed spent 8.4 of 8.7 ms per call in `avformat_find_stream_info` (vendored 9.0.2, sancov; reporter's cmin profile: stream_info 52% of wall). The probe ends once `probesize` bytes are buffered: wav 9.9 -> 3.0 ms (64 KiB), 1.3 ms (32 KiB); mp4/mkv/avi/flv/ogv/webm/flac unchanged within noise. `format_probesize` (container detection) is untouched. Edges found not measured. `tests/test_regression_ffmpeg_probesize.py`.

### Added

- **`--influence`** (`core/analyzers/analyzer_influence.py`): window influence map (Chattopadhyay-Zuckerman, Def. 1.6). Refills each 8-byte window twice, scores the fraction of trace edges left undetermined, replaces the per-byte `--sensitivity` tracker (implies it). Outside is the seed, not random, so it is a local estimate. Opt-in, unmeasured, not in `--hail-mary`. `tests/test_influence.py`.
- **`bit_set`, `bit_clear`, `or_mask` ops** (`core/mutations/monotone_bits.py`, category `bit`): port of zzuf's `set` (`byte |= mask`) and `unset` (`byte &= ~mask`) modes; the registry had only XOR flips. Monotone edits suit flag/permission fields and 7-bit text, where a flip undoes itself. Each draw is restricted to bits that will change, so the output never equals the input (zzuf wastes the exec); nothing to change declines. Not XOR-linear. `tests/test_monotone_bits.py`.
- **`ratio_flip_e2..e5` ops** (`core/mutations/ratio_flip.py`, category `bit`): port of zzuf's `-r` density — flip `Binomial(8n, r)` bits with `r` log-uniform inside one decade per arm (1e-5..1e-1), so the edit count scales with input length and the scheduler picks the density. `tests/test_ratio_flip.py`.
- **`edge-dump` reports per-seed edges** (`services/edge_export.py`): the run summary prints `Per-seed edges: avg X, max Y (over N seeds)`. Both are figures for a single seed, never the running total: `max` is the most edge ids any one seed recorded (3/1/4 -> 4, not 8); the mean covers the seeds replayed this run (edgeless ones count, already-exported skips do not). Printed only when edges were measured, so a blackout run adds no line. `tests/test_edge_export.py`.
- **`--merkle-sites`: Merkle link repair** (`core/merkle_sites.py`, `analyzer_registry` spec `merkle_sites`): finds 32-byte fields equal to SHA-256 / SHA-256d of a region (LEAF) or of two 32-byte fields (NODE; RFC 6962 tags, self-paired odd node, body digest at either end) on each seed, and rebuilds them bottom-up in every same-length mutant (`REPAIR_P=0.9`). Runs before `--checksum-sites`. Off by default; in `--hail-mary`.
- **Directed A/B harness** (`tools/lib/bench_paired.py`, `tools/lib/eval_set.py`): `--metric tte_<kind>` (first `exec_count` of a sanitizer crash kind per cell, censored at `iters + 1`, lower wins), arms `dist-harmonic`/`dist-reach`/`dist-harmonic-ctl`, sets `fuzzgoat_dir279`/`fuzzgoat_dir258`. Every cell now gets its own `--crashes` dir: the shared `~/fuzzing/<target>/crashes` re-synced earlier cells' signatures. `tests/test_bench_paired_directed.py`.

- **Reaching-probability directed metric** (`--distance-metric reach-prob`, `core/analyzers/analyzer_distance.py`): SelectFuzz (S&P '23) block fitness, P(b) = mean P over distinct successors, scored as `-log2 P`; replaces the in-function harmonic CFG distance only. Postorder Gauss-Seidel (exact on DAGs), numpy Jacobi for loops. Unmeasured. `tests/test_distance_reach_prob.py`.

- **`tlul_mutate` op** (`core/mutations/tlul.py`, category `format`): instruction-level edits on TL-UL Hardware Fuzzing streams (wait/read/write, LE, variable frames); output always decodes. `tests/test_tlul_mutate.py`.
- **Probe-table simulator** (`tools/sim_funnel_probe.py`): linear (the shim's bounded probe), funnel and elastic hashing (arXiv 2501.02305) and a line-aligned hybrid; modes `load`, `growth` (replays `recommended_map_size`), `hot` (Zipf-weighted hits), `real` (measured weights). Verdict: no shim change, trigger stays 0.7 `docs/handover/handover_funnel_elastic_hashing_2026-11-05.md`. `tests/test_sim_funnel_probe.py`.
- **Edge hit spectrum** (`tools/edge_hit_spectrum.py`): replays a corpus oldest first, sums per-edge shim counts, fits Zipf s and the discovery-order slope; pickles the spectrum for `sim_funnel_probe.py --mode real`. `tests/test_edge_hit_spectrum.py`.
- **`--profile-mode {cprofile,sample,perf}`** for `--profile-hotpath` (`adapters/stack_sampler.py`, `cli/commands.py`): `sample` is a SIGPROF stack sampler (200 Hz of CPU time, per-thread CPU gating, collapsed stacks to `--profile-out`); `perf` turns on the Python perf trampoline for an external `perf record`. fuzzgoat noasan, 3k execs: cProfile 2.6 -> 4.6 s wall, `sample` within run noise. `tests/test_stack_sampler.py`, `tests/test_commands_extended.py`.
- **Bench CPU-time metric** (`tools/lib/child_rusage.py`): `bench_paired` / `bench_replicated` cells record `cpu_user` / `cpu_sys` from `os.wait4` (exact per child, parallel-safe); `--metric cpu_user` scores on it. Old rows without the field are skipped. `tests/test_child_rusage.py`, `tests/test_bench_cpu_metric.py`.

- **Operator marginal coverage report** (`--shapley`, `core/marginal_coverage.py`): per-operator `gain` (greedy cover order), `sole` edges and exact `shapley` on the union-coverage game, with zero-gain operators listed as prune candidates. Report only; not fed to Elo. 264 ops x 2000 edges: greedy cover is incremental numpy (one pass over entries, 16-bit radix CSR), 112 -> 62 ms on an overlapping synthetic; `ShapleyAttribution.marginal_coverage` no longer copies the per-operator sets (~28 ms at that size). `tests/test_marginal_coverage.py`. `ShapleyAttribution` stores per-operator edges once (`_operator_edges` is a live key view of `_op_edge_count`): `record` 1353 -> 720 us steady, 55 -> 28 MB at 264 ops x 400 records; `_prune_edges` pops via C-level `dict.pop`. Hardened: ids outside int64 are factorized instead of raising, few-entry inputs skip the O(max id) count table (25 -> 0.1 ms), and the report notes when the edge cap has evicted rare edges (`ShapleyAttribution.prune_count`). Findings, rejected experiments and open items: `docs/handover/handover_marginal_optimizations_2026-11-04.md`.
- **Opt-in stepped edge-table probe** (`afl_shim.c`, `-D__AFL_PROBE_MSI=1`, off by default; `tests/test_shim_msi_probe.py`): walks the probe window with a per-edge odd step (mask-step-index) instead of +1; non-power-of-two tables keep step 1; needs `__AFL_PROBE_ISA=0`. Simulated drops at 2^18 entries, window 64: load 0.77 0.051% -> 0.000%, load 0.90 0.99% -> 0.0015%. Measured cost: shim microbenchmark load 0.77 `probe` mode +11.2% ns/call (1/8, p=0.039, A/A -0.4%); fuzzgoat in-run null at load 0.005 and ~0.7 (ledger 86-92). Not adopted as a default. The default build is unchanged.

### Changed

- **Reverted:** the `__afl_raw_load` memory-operand change (Ir -5% on the all-miss chain, wall not reproducible across code layouts, worse on average on chain-const/junk): `docs/handover/handover_shim_ab_perf_2026-11-02.md` §9.

### Fixed

- **Bloom audit 2026-11-16** (`core/bloom.py`, `core/negative_bloom.py`, `services/fuzzer.py`): the dedup give-up path executed negative-bloom members (now bit-flipped, like pruned seeds); `from_dict` accepted `k=0` (every key "seen"), `m=0` (`IndexError` at first query), non-power-of-two `m` (lost keys), a mismatched `double` and negative counters; a generational wipe zeroed the cumulative query counters; `fold_to` past `error_rate` left `capacity` below `n_added` (next `reset_on_full` wiped every key); `build_batched` buffered all digests when extending a base. `tests/test_regression_bloom_audit.py`.

- **`PersistentLoader.start()` no longer waits forever for READY** (`adapters/persistent_subprocess.py`): the loader's answer to INIT was read with no deadline, so a target whose load blocks (constructor stuck in a lock, hung dlopen) hung the fuzzer at startup. The wait is bounded by `_INIT_TIMEOUT` (30 s); on timeout the hung loader is killed (otherwise `start()` would short-circuit on the live process) and `start()` returns False. `tests/test_regression_persistent_init_hang.py`.
- **`_get_fast_path_file` race** (`adapters/process.py`): the double-checked lock published `_fast_path_fd` before `_fast_path_name`, so a concurrent caller could take the unlocked fast path and get `None` as the file name. The name is now assigned first.
- **direct_lite deadlock after a glibc abort on a host chunk** (`adapters/afl_shim.c`): with `-D__AFL_PRIVATE_HEAP=1` a free or realloc of a pointer the heap does not own (a host chunk, a double-freed or wild pointer) was forwarded to glibc, whose `_int_free` takes the arena lock and only then checks the neighbours (`double free or corruption (!prev)`/`(out)`/`(top)`). The abort left the lock held, the guard's `siglongjmp` could not release it, and with a second thread in the process the host's next malloc waited forever (fuzzgoat `_noasan.so`, 1 of 33 runs). The heap now makes those checks on main-`[heap]` pointers itself, without the lock, and raises the same SIGABRT (`... (private heap guard)`) where the guard recovers; valid foreign frees and reallocs pass unchanged. `tests/test_regression_private_heap_foreign_free.py`.
- **`FrontierOracle.drain()` no longer hangs when its worker is gone** (`adapters/frontier_cov.py`): `_loop` had no exception handling, so one seed whose `measure()` raised (`llvm-profdata` missing or failing) killed the worker thread silently; later seeds stayed queued and `drain()` waited forever. The same wait hung after `close()` with work queued, and when `_fold` raised before `_busy` was cleared. The worker now logs and continues past a failing seed (the seed is folded in with zero reach; first failure at warning, the rest at debug), `drain()` stops waiting once the worker has exited, and `_busy` is cleared in a `finally`. `tests/test_regression_frontier_worker_death.py`.
- **SIGTERM/SIGINT handler no longer deadlocks on the tracked-pid lock** (`adapters/process.py`): `_kill_children` runs on the main thread and calls `_child_pids()`; a signal landing inside `_track`/`_untrack`/`_child_pids` made the handler wait on a non-reentrant `Lock` held by its own thread, so the fuzzer ignored Ctrl-C/SIGTERM. `_TRACKED_PIDS_LOCK` is now an `RLock`. `tests/test_regression_signal_handler_pid_lock.py`.
- **Shim: weak-hook mute survives escapes; single evaluation; hook-table check** (`adapters/afl_shim.c`): a `siglongjmp` out of a forwarded libc compare (crash inside the real call) skipped `__AFL_MUTED`'s restore and left that thread's sanitizer weak hooks muted for every later call; `__afl_guard_run` now restores the value on landing. `__AFL_MUTED` restores the previous value instead of clearing it (nested forwarded calls). `__AFL_CMP_COUNT_AT` evaluates `id`, `satisfied` and `pc` once. `--alloc-sizes` reports a full sanitizer malloc-hook table instead of silently producing no signal; `__afl_guard_owner` is read and written atomically (relaxed). `tests/test_regression_shim_hook_mute.py`.
- **Directed mode on `.so` targets saw no distance** (`adapters/persistent_subprocess.py`): the persistent loader's fork child exits via `os._exit()`, skipping the shim destructor that writes the SHM distance tail; every exec read `(0, 0)` (`dist: no-data`), so `aflgo`/`go` scheduled blind. The child now calls `__afl_dist_flush` (bound once at load). fuzzgoat dist ASAN, 1.5k execs: 0/1527 -> 1538/1549 execs with a tail. `tests/test_shm_distance_channel.py::test_regression_persistent_flushes_tail`.

- **`RandPool.randrange_list(2**32, k)` no longer raises** (`core/rand_pool.py`): the vectorized guard `n > 1 << 32` let `n == 2**32` reach `uint32 % n` (OverflowError). Full-span draws return the pool words, matching scalar `randrange`. `tests/test_regression_rand_pool_full_u32_list.py`.
- **Base64 Redqueen write no longer clobbers the next decoded byte** (`core/rq_encodings.py`): `Base64Encoder.pattern` searches only the chars an operand fully determines, but the replacement wrote the whole encoding, and for an operand of length % 3 != 0 the last char's spare low bits (4 for length % 3 == 1, 2 for length % 3 == 2) were written as zero although in the input they hold the top bits of the following decoded byte. The existing test compared only the first `len(op_b)` decoded bytes, so it never saw it. New `Encoder.fit` hook (off unless `fits_input`; one attribute test per mutation otherwise) lets `generate_mutations` merge those bits from the input at the offset where the replacement lands; the per-pair replacement cache is untouched, since the merge depends on the input. A last char that is not in the alphabet (`=`, junk, end of input) is written as before. Found by reading the bit layout in mcyoung's SIMD base64 write-up. Tests: `test_b64_write_keeps_following_decoded_bytes` (lengths 9-13, three trailers, both alphabets; 18 of 30 failed before), `test_b64_write_leaves_a_non_alphabet_neighbour_alone`.
- **`ffmpeg_read` decode work bounded by pixels** (`targets/ffmpeg_read.c`): a call ended only after 500 packets or frames, so cost scaled with resolution x frames (FFmpeg 6.1, 2 s clip: 320x240 6 ms, 720p 32-39 ms, 1080p 81-86 ms). It now stops once decoded video frames sum past `FUZZ_PIXEL_BUDGET` (4 Mi px): 720p 6.5 ms, 1080p 18.8 ms; small clips unchanged. Decoders get `max_pixels = FUZZ_MAX_FRAME_PIXELS` (4096^2). `malloc_trim(0)` runs every `FUZZ_TRIM_EVERY` (16) calls instead of every call (0-1 ms, noisy). All three are `-D` overridable; a value below 1 is a build error. Lower probe limits (256 KiB / 100 ms) measured no gain and were not adopted. `tests/test_regression_ffmpeg_decode_budget.py`.
- **Collapse detector no longer taxes the hot path** (`afl_shim.c`): the per-edge counters behind `CTX_RA_CHANGES`/`CTX_BAILS` were a read-modify-write on one address per miss or bail, +2 to +19% on a 150-call chain (bail-heavy, call-heavy and constant-context builds); the first benchmark only covered the all-hit path and missed it. They are now sticky byte flags set by plain stores on the miss and bail paths, which brings the worst cases to about +2 to +4% against the shim before the detector (clang, minimum of 25 interleaved trials; gcc is within noise of the previous version). `CTX_RA_CHANGES` now reads 0, 1, or 2 (two or more) and `CTX_BAILS` 0 or 1. `-D__AFL_CTX_CHECK=0` compiles the detector out for raw-speed runs and measured at the old speed. Numbers and method: `docs/learnings/2026-10-27-ctx-collapse-selfcheck.md`.
- **`minimize --inprocess-direct` no longer hangs forever in `malloc_trim`** (`adapters/inprocess.py`, `adapters/libc_mem.py`): the shared-heap taint that disables trimming was set only on SIGABRT, but a SIGSEGV inside glibc `malloc`/`free` or a timeout tick that lands there leaves the arena lock held just the same, and the next `malloc_trim` (it locks every arena) blocked the main thread for good. Any abandoned call on a target without the private heap now taints, and `trim_heap` runs `malloc_trim` on a helper thread with a 10 s deadline: if it does not return it logs the cause, disables trimming and returns 0. The real remedy is still a target built with `-D__AFL_PRIVATE_HEAP=1` (check with `nm -D target.so | grep __afl_private_heap_active`); the warning now says whether the call timed out or which signal killed it. Not reproduced against FFmpeg here. Tests: `tests/test_inprocess_heap_taint.py`, `tests/test_libc_mem.py`.

- **`ffmpeg_read` no longer reports a "double free" on every input after one abandoned call** (private heap, `afl_shim.c::__afl_ph_abandon_count`, `targets/ffmpeg_read.c`): a crash, exit or timeout in direct_lite frees everything that call allocated, including state the harness kept in globals (`g_pkt`, `g_frame`, `g_io_state`, `g_avio_ctx`, the decoder slots). The next call freed those dangling pointers, the heap raised "double free detected (private heap)", and the abort left the globals untouched, so every later call failed the same way with no edges recorded. The shim now counts abandoned calls and exports the counter; the harness drops its globals without freeing when it moved, and releases packet and decoders at the end of each call so nothing per-input survives to be freed stale. Reproduced with a synthetic target (global cached across calls, first call aborts): before, `rc = -6` on all five calls; after, `-6, 0, 0, 0, 0`. Not run against a real FFmpeg build (sandbox has no vendored libs). Also relaxes the `-I` regex in `test_regression_ffmpeg_multi_version.py` for the `-D__AFL_PRIVATE_HEAP=1` the previous commit appends. Tests: `tests/test_shim_private_heap.py`.
- **`afl_shim.c` audit fixes** (third pass): `__afl_attach_sized` now refuses an aux segment whose size `IPC_STAT` cannot confirm (it was accepted on trust; the header is a loop bound); a node-bitmap header over the 256 MiB cap is detached and counted in `SEG_REJECTED` (the mapping leaked); the forkserver retries `EINTR`/short transfers on its control pipe via `__afl_fs_io` (a signal on the idle server ended it as if at EOF); `__afl_put_i64` formats `INT64_MIN` without signed overflow; `__afl_map_dist_shm` rejects `cap == 0` itself. The audit's claim that a zero-capacity table was accepted was wrong: `head == 0` was already refused. The main-map attach (`__afl_map_shm`) likewise refuses a segment whose size `IPC_STAT` cannot confirm. `__afl_attach_sized` also checks the segment is at least 4 bytes before it reads the header. `AFL_MAP_SIZE` accepts only ASCII digits (no leading space or `+`), and the segment-size and touched-bitmap arithmetic is overflow-checked for 32-bit `size_t`. Tests: `tests/test_regression_shim_third_pass.py`.
- **Clang `trace-pc` edge ids no longer alias** (`__sanitizer_cov_trace_pc` in `afl_shim.c`, `elf.detect_edge_id_scheme`): clang fed the raw PC offset (`key >> 1`) into `(prev >> 1) ^ cur`; neighbouring blocks share low bits, so 2.3% of edges merged on irregular generated code (the guard build of the same code is the oracle). Clang now takes the top 24 bits of a Fibonacci hash (one multiply, ~1.1 ns per callback on a callback-only loop; splitmix measured the same); gcc is unchanged. Affects `--distance` and `--ngram` builds: edge-id scheme 3 (`__afl_tracepc_ids_mixed`), so state saved under raw ids is refused on resume; rebuild those targets. Tests: `tests/test_regression_tracepc_alias.py`.
- **A refused distance table no longer leaves an earlier one live** (`__afl_map_dist_shm`): a non-power-of-two header is refused (`SEG_REJECTED`) but kept the previous attach's table probing. It is now cleared. Tests: `TestCapacityHeader` in `tests/test_shm_distance_channel.py`.
- **Forged `key16` collisions no longer lose seeds** (`adapters/filesystem.py::free_slot`, `services/import_corpus.py`): XXH64 with a fixed seed has forgeable second preimages, yet load unlinked any file whose `id_<h>` name was taken and import skipped any seen hash, without comparing bytes. A distinct twin now goes to `id_<h>~1`, `~2`, ... (crashes: `imported_<h>~1.bin`). Tests: `tests/test_regression_key16_collision.py`.

### Changed

- **BREAKING: clang no longer instruments the shim; edge-id scheme 4** (`afl_shim.c`, `elf.detect_edge_id_scheme`): the shim is `-include`d into the target's translation unit, so under clang every shim function got coverage guards (510-552 sites per build) that numbered ahead of the target's, put shim-internal edges in the map (the `__sfuzz_state`/`__fuzz_event_at`/`__afl_map_reset`/`__afl_guard_run` item in TODO) and inflated the `blocks:` denominator. A `#pragma clang attribute push(__attribute__((no_sanitize("coverage"))), apply_to = function)` after the shim's system includes, popped on its last line, now exempts all of it. `test_target`: 531 guard sites -> 15. Every clang guard index and trace-pc call address moves, so every clang edge id changes: `__afl_shim_uncovered` marks the shim and the scheme is 4 for guard and trace-pc builds alike. State saved under scheme 1-3 is refused on resume (`check_coverage_contract`): rebuild the targets and start those corpora's coverage state again. gcc is unchanged (its `__AFL_GCC_NO_COV` path and schemes 2/3 stay). `shm:` counts drop by the shim's former edges, so runs from before and after are not comparable. Tests: `tests/test_shim_uncovered.py`; `test_regression_tracepc_alias.py` now expects 4; `test_compcov.py`'s synthetic target supplies its own 32 branches because the shim's edges no longer pad the census.

- **`lattice.lll_integral`: exact integer LLL** (Cohen 2.6.7; `core/lattice.py`, used by `core/null_lattice.py`): replaces the loop of up to 8 float `lll_reduce` passes. Output is exactly LLL-reduced (delta 3/4), 7-10x faster than the passes on the solver's kernel bases; `recover_int_model` linear case 16 B words N=2^16 35 -> 8 ms, 8 B bytes 24 -> 7 ms, parity-passing noise at 8 words 32 -> 5 ms. `lll_reduce` unchanged. Tests: `tests/test_lattice.py::TestLLLIntegral`.

- **Linear integer-checksum recovery uses an exact integer kernel** (`core/null_lattice.py`, `int_checksum_solver._linear_weights`): replaces the sqrt(prime)-folded PSOS solve. Same models recovered; 2-4x faster at N=2^16, equal at N=2^32, 6-11x faster on parity-passing noise (`recover_int_model`, 40 pairs, 15 seeds). `integer_relation.py` no longer has a `src/` caller. Tests: `tests/test_null_lattice.py`.

- **`--resume` restores the SHM novelty map and can skip seed calibration** (`ShmCoverage.export_novelty`/`import_novelty`, `Fuzzer._prime_from_saved_novelty`, `corpus_manager.target_fingerprint`): the fuzz loop's novelty signal is the SHM virgin map, which resume never restored, so every resume re-ran all seeds to refill it. The map is now saved in `state.pkl.gz` (`shm_novelty`, plain lists: the sanitised reader drops ndarrays) and loaded on resume; the seed pass is skipped only when the target hash matches and nothing needs live seed runs (cmplog, `--distance`, frontier oracle, `--crash-explore`, an unsaved strata ledger). Otherwise the full pass runs as before. The coverage contract records a target SHA-256; a mismatch warns, does not refuse, and the saved map is not used. Edge-id stability is still probed (3 runs). Not measured on a real target. Tests: `tests/test_regression_resume_shm_novelty.py`.

- **`fuzz -n/--iterations` removed; budget with `--max-execs` only** (`cli/commands.py`): one iteration ran a whole mutation budget, so `-n` was not an exec count. `Fuzzer.run(iterations=)` stays for library callers. Tests: `tests/test_regression_no_iterations_flag.py`.

- **Seed calibration no longer holds every seed's edges in RAM** (`Fuzzer._calibrate_seed_baselines`, `EdgeTracker.absorb_redundant`/`flush_absorbed`/`is_redundant`/`prune_to_bound`, `SeedPicker._weight_cached`): the deferred-prune change let `seed_edges` grow to the whole corpus (~100 bytes per edge per seed, so 10^5 seeds of 5k edges is tens of GB and swap). (1) A seed whose edges are all already in `cumulative_edges` is folded into the aggregate and Good-Turing hit counters by one batched numpy merge and keeps no per-seed set, hit-count dict, owner tally, MinHash or metadata -- the state the first prune would have evicted anyway; it also skips the stack-depth/path-hash reads and `update_correlation`. (2) Pruning is no longer off: the tracked-seed count may overshoot `max_tracked_seeds` by `CALIBRATION_PRUNE_SLACK` (4x), and a `CALIBRATION_EDGE_ENTRY_BUDGET` (40M seed-edge pairs) forces an early prune for wide seeds; the normal bound is enforced once at the end. (3) The per-seed edge analyses behind the first weight pass (subsumption, hit-count diversity, Wasserstein, coverage proximity) run for at most `WEIGHT_FILL_PER_PASS` (32) seeds per pass on corpora over `LAZY_WEIGHT_MIN_CORPUS` (512) seeds; the rest are neutral and uncached until a later pass. (4) `_confirm_new_coverage` is unchanged: it already reruns only on new coverage and withdraws phantom ids. Calibration also prints progress every 1000 seeds. A redundant seed reads the shm columns directly (`ShmCoverage.get_edge_arrays`, `EdgeTracker.absorb_redundant_arrays`) instead of building a per-seed dict when no confirmation rerun narrowed its edges: on the near-duplicate corpus, alternating A/B, calibration 21.5 s -> 16.6 s (-23%). Measured on a synthetic gcc `trace-pc` target (~25k edges/seed, 1000 near-duplicate seeds, 906 redundant): calibration 78.5 s -> 37.3 s, start to first fuzz round 95.6 s -> 45.0 s, peak RSS 3.58 GB -> 0.58 GB, identical 44,268 baseline edges; on a corpus of random seeds with little overlap (272 redundant of 1000) 89 s -> 65 s and 3.4 GB -> 2.5 GB. Not measured on ffmpeg. Behaviour change: absorbed seeds have no `seed_edges` entry (as after any prune) and contribute no branch-correlation samples. Tests: `tests/test_edge_tracker_absorb_redundant.py`, `tests/test_seed_picker_lazy_weights.py`, `tests/test_regression_calibration_deferred_prune.py`.

- **`xxhash` dependency removed** (`core/hashing.py`, Hard Rule 51): persisted keys (corpus names, `seed_meta`, GA/EdgeTracker keys) use an in-house XXH64, bit-exact with the reference, so existing corpora are unaffected; in-memory/pickled table keys (was XXH3) use `hash64` = CRC32 | Adler32 << 32; the LZ4 frame checksum always uses the pure XXH32. Also drops the SHA-256 fallback that gave a corpus different keys depending on whether xxhash was installed. Costs: `key16` ~150 us per 4 KiB (was ~1 us), `hash64` ~2.6 us per 4 KiB (was 0.22 us). Tests: `tests/test_hashing.py`.

### Added

- **Fast-inverse-square-root magic constants in `prime_inject`** (`core/mutations/prime_inject.py`): `0x5F3759DF` (float32) joins the 4- and 8-byte tables and `0x5FE6EB50C7B537A9` (float64) the 8-byte one, appended last so the empty-input constant is unchanged. Added on request, with low expected value: the constant is part of the target's code, not its input, so it only helps a target that reads such a magic number from input, and fast rsqrt has no branch to reach. Kept out of `INTERESTING_32`/`INTERESTING_UNSIGNED_32` (the AFL deterministic stage sweeps the first; the second feeds the hot `interesting_32` operator and shifts every seeded `rng.choice`). Tests: `TestRsqrtMagic` in `tests/test_prime_inject.py`.
- **`montgomery_word_mutate`** (`core/mutations/montgomery.py`, format operator): the existing `montgomery_mutate` fires only on the secp256k1 prime and order. This one fires on a seed that embeds a known 32/64-bit modulus literal (NTT primes 998244353/469762049/167772161/754974721, 10^9+7, BabyBear, 2^31-1, Dilithium q, 2^32-5, 2^61-1, 2^64-59, Goldilocks; either byte order) and overwrites one word with `R mod n`, `R^2 mod n`, `n' = -n^-1 mod R`, `n^-1 mod R`, the Barrett factor, or a REDC boundary operand (`n-1`, `n+1`, `2n-1`). The slot keeps the literal's alignment and byte order; length is preserved. Recognition is by exact literal, so a modulus outside `WORD_MODULI` is not found (an arbitrary odd word would match almost every seed). Not measured against a target; the no-op battery gains one input carrying a modulus literal (without it `test_every_available_operator_changes_some_input` fails). Tests: `tests/test_montgomery_word_mutate.py` (table entries are primes, constants satisfy their definitions, `n'` and `R^2 mod n` drive a real REDC).
- **`--custom-mutator SO`: libFuzzer-style custom mutator/crossover plugins** (`core/mutations/custom_mutator.py`): a shared object exporting `LLVMFuzzerCustomMutator` and/or `LLVMFuzzerCustomCrossOver` becomes the operators `custom_mutator` / `custom_crossover` (category `adaptive`), scheduled like any other arm, so harnesses written for libFuzzer/OSS-Fuzz (or atheris's `custom_mutator=`/`custom_crossover=`) run unchanged. The plugin's `LLVMFuzzerMutate` call is served by a ~10-line C forwarder (built with `$CC`/`cc` on first use, loaded `RTLD_GLOBAL` before the plugin) that calls back into a self-contained byte havoc driven by the fuzzer's rng, so runs stay reproducible under `--seed`. A return of 0 or above `MaxSize` declines; a missing, unloadable or symbol-less plugin raises at startup. One plugin per process, no `afl_custom_*` API. Off unless the flag is given; not a boolean, so outside `_HAIL_MARY_FLAGS`. Tests: `tests/test_custom_mutator_plugin.py` (real C plugins).
- **Crash isolation for `--custom-mutator` plugins**: plugin calls run in C under a SIGSEGV/SIGBUS/SIGFPE/SIGILL/SIGABRT/SIGTRAP guard (`sigsetjmp`/`siglongjmp` on an alternate stack, so stack overflow is caught) and a per-call POSIX timer for hangs (`--custom-mutator-timeout MS`, default 1000, 0 = off). Handlers and timer exist only for the duration of a call and the previous dispositions are restored. A faulting call is skipped and counted (`CustomMutatorPlugin.failures`, `last_failure_input`), and the fuzzer carries on. `LLVMFuzzerMutate` copies the plugin's buffer into host memory before Python sees it, so a wild pointer faults in C where the guard recovers. About 7 us per call (3.2 -> 9.9 us; 11.8 us with the timer). A guard, not a process boundary: it cannot undo memory the plugin corrupted, and a fault inside glibc malloc/free can leave the arena lock held (same hazard as persistent mode). `--custom-mutator-isolation none` removes it.
- **`fxt_gates` G45 `perm_sqrt`** (`targets/fxt_gates.c`, `tools/fxt_gates_ref.py`): operand = number of square roots of an S8 permutation (cycle-type closed form: even cycles pair, odd cycles may merge in pairs); target 26 (3-cycle + 5 fixed points, 112 of 8! perms), valid edge on the permutation precondition. Input 200 -> 204 bytes, appended so G0-G44 offsets hold. Class RANK. Tests: `tests/test_fxt_gates.py::TestPermSqrt` (counts vs brute-force squaring of all 40320 perms).

- **`blocks: hit/instrumented` on the stats line** (`afl_shim.c`, `adapters/shm.py::BlockBitmapShm`): a hard coverage denominator for trace-pc-guard targets, from a cumulative guard-site bitmap the shim fills off its settle path. No measurable per-hit cost. Denominator includes the shim's own guard sites. Tests: `tests/test_block_bitmap.py`.

- **Lottery-scheduling ports: compensation tickets and inverse-lottery eviction** (`core/fair_queue.py::Stride`, `core/schedulers/seed_stride.py`, new `core/inverse_lottery.py`, `services/corpus_manager.py`): the two Low-cost ports of `docs/handover/handover_lottery_scheduling_2026-10-27.md`, both off by default and unmeasured. `--seed-stride-cost` (with `--seed-stride-scheduler`) makes the stride `cost / tickets`, cost being the seed's mean exec time relative to the corpus mean from the cost ledger, so equal tickets get equal target time instead of equal picks (`Stride.pick` takes an optional `cost`; the charge is predicted at pick time, so no heap settle step was needed, and the weight is favored-only so speed is not counted twice). `--inverse-lottery-select` makes `auto_minimize_corpus` evict the optional seeds over budget by an inverse lottery, P(victim) ~ 1 / keep-score, drawn without replacement as the k smallest `Exp(1) * score` (Efraimidis-Spirakis); equal scores are a uniform cull, and survivors keep score order. Bench arms `seed-stride`, `seed-stride-cost`, `inverse-lottery-select`; AB row in `docs/AB_PENDING.md`. Tests: `tests/test_fair_queue.py` (Stride cost), `tests/test_inverse_lottery.py`, `tests/test_lottery_flags.py`.
- **`--seed-lottery-scheduler`: a lottery seed arm with Fenwick-tree draws, ticket currencies and parent transfer** (new `core/fenwick_sampler.py`, `core/schedulers/seed_lottery.py`; `services/seed_picker.py`): the remaining ports of `docs/handover/handover_lottery_scheduling_2026-10-27.md`, off by default, unmeasured, not in `--hail-mary`. Seed-arena arm `lottery`: a random draw over tickets = weight / cost (compensation always on; flat is a uniform pick), O(log n) insert/remove/reweight/draw through a Fenwick tree instead of a rebuilt CDF. `--seed-lottery-currency {off,equal,sqrt}` denominates tickets per connected component of the seed Gram matrix (`core/edge_components.py`, recomputed when the corpus drifts 10% or after 5000 execs; new seeds are their own currency until then) and draws a component by equal or sqrt(size) backing before a seed inside it. `--seed-lottery-transfer F` adds F x reward to a successful seed's lineage parent as ticket credit (capped at 4, halves every 256 picks; needs `--lineage`). Bench arms `seed-lottery`, `seed-lottery-currency`, `seed-lottery-lineage`, `seed-lottery-transfer`. Tests: `tests/test_fenwick_sampler.py`, `tests/test_seed_lottery.py`.

- **Collapsed call-context is detected, and the build paths that caused it are closed** (`afl_shim.c`, `core/shim_health.py`, `tools/build_targets.sh`): instrumented code built without frame pointers (the gcc/clang -O2 default) does not crash the CTX walk, it returns one constant context (or 0 on a junk rbp) on every edge, with no error. The shim now counts main-stack walks that saw a new caller (`CTX_RA_CHANGES`) and walks that failed a bounds check (`CTX_BAILS`); `CTX_COLLAPSED` is set when at most one caller was seen across at least 128 distinct edges, reported by `health_issues`/`ShimWatch` and as one `__afl_shim:` stderr line per process at exit. The counters live in `noinline, cold` helpers: an inlined increment cost +3% on `shim-micro-benchmark full` (clang), the helpers measure the same as before. `build_targets.sh`: FFmpeg's configure gets `$FRAME_POINTER` (the one vendored library without it) and a post-configure check that warns if the last frame-pointer flag in `config.mak` omits them; `--no-sibling-calls` / `NO_SIBLING_CALLS=1` adds `-fno-optimize-sibling-calls` (tail calls merge call-site contexts on gcc 13, clang 18 and zig 0.17 at -O2/-O3); `cov_flag_for_cc` accepts `zig cc` and adds `-fno-sanitize=undefined` (zig turns UBSan on at -O0). Also removes the gcc `visibility` attribute warnings on the static inline coverage entry points and the unused `__afl_shim_abort` warning. Not run against a real FFmpeg build; zig support is the flag quirk only. Learning: `docs/learnings/2026-10-27-ctx-collapse-selfcheck.md`. Tests: `tests/test_ctx_collapse_selfcheck.py`.
- **`--count-aware {bucket,thermo}` on `minimize -c`** (`core/count_items.py`): set cover over (edge, hit-count) items instead of bare edges. `bucket` = (edge, AFL count bucket), what the virgin map counts as new coverage; `thermo` = nested (edge, count >= 2^k) levels, k <= 7, so a higher count dominates lower ones. Fuzzgoat (250 seeds, 393 edges): binary keeps 44, thermo 49, bucket 63; the binary cover misses 137 of 871 bucket items. Off by default; `_EdgeBook` takes a dtype (uint64 items). `--edge-hist` and `--edge-components` still report in edge ids. Tests: `tests/test_count_items.py`.
- **`--edge-components` on `minimize -c`** (`core/edge_components.py`): connected components of the seed Gram matrix B = A.A^T (seeds adjacent when they share an edge) after dropping edges held by more than 10% of seeds (`STRIP_FRAC`; 0.5 left fuzzgoat as one 99% component). Prints seeds, stripped edges, component count, largest component and isolated seeds. Min-label propagation in numpy, no S x S array; 20k seeds x ~300 edges in 0.36 s (synthetic, 3 planted regions recovered). Off by default; needs `-c`. Tests: `tests/test_edge_components.py`.
- **`--seed-cut K` on `minimize -c`** (`core/seed_cut.py`): max-K-cut of the seed overlap graph B = A.A^T (weights = shared edges after the `--edge-components` strip), so seeds that share code land in different groups. Matrix-free (per-edge x per-group counts, no S x S array): greedy placement into the least-overlapping group, then 1-move passes; groups capped at 1.1x the even share. Report only (cut weight vs the random-split expectation 1 - 1/K, group sizes); nothing is moved or written. Synthetic (20k seeds, K=4): cut 75.4% vs 75.0% random, per-group edge coverage min 0.5497 vs 0.5276 (Zipf 1.2, 3k seeds), 3-16 s at 20k-100k seeds. Off by default; needs `-c`. Tests: `tests/test_seed_cut.py`.
- **`--seed-knn K` on `minimize -c`** (`core/seed_knn.py`): approximate K-nearest-neighbour graph of the seeds, from faiss `NNDescent`. MinHash signatures (64 perms) of the edge sets after the `--edge-components` strip; NN-descent scores only neighbours of neighbours (forward + 5 reverse) per round, no S x S array; at or below 2048 seeds the exact scan on the same signatures. Prints mode, recall vs an exhaustive scan on 100 sampled seeds, mean est. Jaccard, graph components, and how the exact `--edge-components` split. Report only. Synthetic: 20k seeds 6.5 s, recall 96%; 100k seeds 39 s, recall 86% (12-round cap). Fuzzgoat: K=10 reproduces the 14 exact components, K=1 gives 39. Tests: `tests/test_seed_knn.py`.
- **`tools/count_buckets.py`** (`core/kmeans1d.py`): exact 1-D k-means by DP (faiss `kmeans1d`), compared with the fixed AFL count ladder on the per-exec hit-count histogram of a corpus replay. Reports each side's unexplained variance and `k_match`, the fewest DP buckets matching the ladder's error. Report only; `--count-aware` ids unchanged. `edge_hit_spectrum.replay` gained an optional `tap`. Tests: `tests/test_kmeans1d.py`, `tests/test_count_buckets.py`.
- **`--edge-hist` on `fuzz` and `minimize -c`** (`core/edge_hist.py`): prints seeds by per-seed edge count (power-of-two bins) and the edges/seed ratio. `minimize` reports the replayed corpus and the kept set; `fuzz` reports the `EdgeTracker`'s seeds, with the corpus size when the tracker holds fewer. Off by default. Tests: `tests/test_edge_hist.py`.
- **`--input-placement guard`** (`adapters/guard_arena.py`, `__afl_last_fault_addr` in `afl_shim.c`): direct in-process modes end each input at a `PROT_NONE` page; an overread faults and is labelled `guard-overread`. Faster than the exact heap copy (264 vs 366 ns at 64 B). Rebuild targets for the label. Tests: `tests/test_guard_arena.py`.
- **`--reactive` operator scheduler** (`core/schedulers/op_reactive.py`): gradient bandit with success-clocked decoupled decay and a reward spike guard. Recovers on DecayingBest (revived-arm share min 0.946; `--gradient` 0.003) at equal stationary share. Elo-only. Tests: `tests/core/test_reactive_bandit.py`, convergence harness.
- **Crash push notifications** (`--push-on-crash URL`, `--push-test`, `$FUZZER_PUSH_URL`; `services/push.py`): one alert per novel crash to ntfy, Gotify, Pushover or a JSON webhook (Slack/Discord-shaped), chosen by URL scheme. Sent from a child process, so `save_crash` never blocks and the fuzzer stays single-threaded; at most 4 in flight, overflow counted into the next alert; drained for 5 s at run end. No crash bytes sent. Tested against a local HTTP server only. Tests: `tests/test_push.py`.
- **XOR-key Redqueen stage** (`--rq-xor-key`, `core/rq_encodings.py`): solves compares on input XORed with an unknown 1-8 byte repeating key via the key-free lag-XOR invariant. Off by default (+27% per `generate_mutations` call); in `--hail-mary`. Tests: `tests/test_rq_xor_key.py`.
- **MWC (FCSR) state recovery** (`core/fcsr_recovery.py`, `PRNGStateLearner`): multiply-with-carry generators from 3 words (known multiplier) or 5 words (unknown multiplier, 2-adic rational approximation); persisted as `mwc32_<a>`.
- **`minimize --inprocess`, `--inprocess-direct`, `--inprocess-func`** (`services/minimize.py::ExecMode`, `cli/commands.py::_minimize_exec_mode`): `minimize -c` replays through the `fuzz` in-process backends, so a fuzz-harness `.so` yields edges instead of tripping the blackout guard. Direct modes reset shim state per seed (`InProcessRunner.reset_exec_state`, `__afl_map_reset`): `prev_loc` leaked across calls and skewed edge ids. Runner start failure keeps the corpus. Tests: `tests/test_minimize_inprocess.py`.
- **`lsystem_expand` operator** (`core/mutations/lsystem_expand.py`, regularity): overwrites the buffer from a random window on with the parallel-rewriting (L-system) expansion of that window, 1-6 generations, capped at 2048 bytes, length preserved. Two rule sets: D0L (each distinct window byte gets a successor sliced from the window) and Fibonacci (`s[k+1] = s[k] + s[k-1]` over the window's two halves). Aimed at nesting depth, stack limits and loop counts. Measured on a Python model of a bracket parser (not the fuzzer; 60 campaigns x 20k execs, plain havoc vs havoc with 10% `lsystem_expand`): edges 442.1 vs 443.3 (noise), execs to the depth-32 crash 809 vs 621 mean (median 752 vs 576, permutation p=0.001); with a bracket-run havoc op in the baseline no difference (445 vs 440 edges, 210 vs 200 median execs, 30 campaigns). Alone it plateaus at 197 edges. 8.3 us/op (4 KiB buffer). Not measured end to end. Tests: `tests/test_lsystem_expand.py`.
- **`lsystem_stochastic` and `lsystem_ctx` operators** (`core/mutations/lsystem_stochastic.py`, `lsystem_ctx.py`, regularity): variants of `lsystem_expand` with the same window, generations, 2048-byte cap and length-preserving overwrite. `lsystem_stochastic`: each distinct window byte gets 2-3 weighted successors (slices of the window, integer weights 1-4), one uniform draw per symbol per generation. `lsystem_ctx`: 1-3 rules `left < a > right -> successor` cut from contexts present in the window (string ends read as `EDGE`), neighbours read from the previous generation. Measured on the Python bracket-parser model (not the fuzzer; 20k execs per campaign; edges / execs to the depth-32 crash, mean): plain havoc baseline, 30 campaigns: havoc 443.3 / 810; +10% `lsystem_expand` 443.3 / 586 (p=0.010); +10% `lsystem_stochastic` 446.0 / 602 (p=0.024); +10% `lsystem_ctx` 436.5 / 802 (p=0.47, no effect). Alone: stochastic 196.7 / 237, ctx 192.5 / 1217. Baseline with a bracket-run op, 15 campaigns: no significant difference for any (p>=0.14). The model has no context-dependent behaviour, so it cannot show a `lsystem_ctx` benefit. 9.8 (expand), 52.6 (stochastic), 11.5 (ctx) us/op on a 4 KiB buffer. Tests: `tests/test_lsystem_variants.py`.
- **`--derived-cmp`: solve compares on operands computed from the input** (`core/derived_fit.py`, `services/affine_mod.py` `Families.DERIVED`): `--affine-mod` plus additive (byte sums, weighted checksums), per-byte maps into string compares (`strncmp(rot13(x), ...)`) and GF(2)-affine maps (parity, syndromes), on one 64-byte screen. Fixed for `--affine-mod` too: the pair cap ran before the screen, so the shim's constant pairs crowded out the target's compares, and two pairs with one constant faked a move at every byte. Compiled gates (3000 execs, 3 seeds): `compcov_gates` G3 and G5 and `gf2_gates` G3 open on 3 of 3 seeds, none of which base or `--affine-mod` opens. In `--hail-mary`. Tests: `tests/test_derived_fit.py`, `tests/test_derived_cmp_wiring.py`.
- **`--derived-cmp` review fixes** (`services/affine_mod.py`): a byte at 0xFF in a narrow sum got no weight (the 8-bit -255 check read 255 as -1; now `w = -delta * 255^-1 mod 2^bits`); an additive guess that failed verification skipped the byte map; additive fits now run across all pairs before any byte-map search, so an early string compare cannot spend the budget first; a byte-map read with the record missing is re-run once before it counts as satisfied (a short FIFO drain also drops records). Tests: `tests/test_derived_cmp_wiring.py` (`test_regression_*`).
- **`--ctx-sensitive` / `--no-ctx-sensitive`: drop or keep the call-stack context term per run** (`afl_shim.c::__afl_ctx_on`, `core/elf.py::effective_ctx_bits`, `core/shim_health.py::export_ctx_sensitive`, `Fuzzer(ctx_sensitive=)`): the shim reads `$__AFL_CTX_SENSITIVE` (`"0"`/`"1"`) once at attach; `"0"` makes `__afl_get_caller_ctx()` return 0 before the frame walk, so ids are `prev_loc ^ cur_loc` exactly as in a `-D__AFL_CTX_SENSITIVE=0` build without rebuilding. Both hash paths are always compiled in, so it works in either direction: a `-D__AFL_CTX_SENSITIVE=0` build is switched on by `"1"` (the macro, and `-D__AFL_CTX_BITS`, now only set the default state and the width when on; a zero-width build stays off). Unset keeps the build default; a value other than `0`/`1` is ignored with a one-line `__afl_shim:` diagnostic. The `__afl_ctx_bits_N` marker still states what the binary was built with, so everything that reads it for a decision about the next run now goes through `effective_ctx_bits` (map sizing, the ASLR/exec-stability check, `EdgeLedger` family shift): the same variable the shim sees, so the plan and the ids agree. Two new presence/width markers make that safe: `__afl_ctx_env_capable` (the shim reads the variable at all; a binary built against an older shim keeps its marker value and `Fuzzer` warns that the flag has no effect) and `__afl_ctx_on_bits_N` (the width when on, so a context-free build switched on is sized for the width it will hash). The resume contract records `ctx_bits`; a state written under a different value is refused, a state without the key (or an unreadable target) resumes freely. Excluded from `--hail-mary` (it changes every edge id). Measured on `ffmpeg_read` 9.0.2 (noasan, clang, 1M-entry map, 108-byte seed, interleaved min of 10, 1-core VM): runtime off 443.6 us/exec vs 439.0 for a compile-time-off build; runtime on 570.6 vs 587.9 for the compile-time-on build (no regression); off vs on is about 22% faster per exec on this target (quiet window; a later noisy one showed ~10%, and could not resolve the one predictable load-and-branch a context-free build now pays per guard callback). Tests: `test_shim_ctx_env.py`.
- **`--touched-atomic` / `--no-touched-atomic`: pick atomic or plain touched-bit OR per run** (`afl_shim.c`, `core/shim_health.py::export_touched_atomic`, `Fuzzer(touched_atomic=)`): the shim reads `$__AFL_TOUCHED_ATOMIC` (`"0"` plain, `"1"` atomic) once at attach and branches on it at each first touch; unset keeps the build default (`-D__AFL_TOUCHED_ATOMIC`, 1), so no rebuild is needed to flip a single-threaded target to plain. The flags only matter when the bitmap exists (`--calibrate-stability` > 0 or `--touched-scan`); unset exports nothing and does not clear a value the user exported by hand; a value other than `0`/`1` is ignored with a one-line `__afl_shim:` stderr diagnostic. Excluded from `--hail-mary` (a shim knob, not a strategy). Measured on `ffmpeg_read` 9.0.2 (noasan, clang, 1M-entry map, 108-byte seed, min of 8 runs, 1-core VM): the runtime branch is within noise of the old compile-time build (452.9 vs 454.8 us/exec), and atomic vs plain differs by under 1% there (~2.7k first touches per exec, not the ~41k guard callbacks) -- the earlier +16-24% figure is for 500 touches in a microbenchmark and does not carry over to this target. Tests: `test_shim_touched_atomic_env.py`.
- **Pattern-table gaps closed** (`structured._FLOAT_PATTERNS`, `generic._FUNNY_UNICODE`, `generic._DECIMAL_EDGES`; no new operators, so no new scheduler arms): `float_squeeze` gains smallest normal, smallest negative denormal, most negative finite, a NaN with every payload bit set and `2^53-1`/`2^53`/`2^53+2` (`2^24` for f32: the first value where `x + 1 == x`); `utf8_insert` gains 11 code points whose case mapping changes length (`U+0130`, `U+023A`, `U+0149`, `U+FB01`, ...) and 10 line/bidi controls (NEL, `U+2028`/`U+2029`, LRM/RLM, isolates, ALM); `ascii_num_replace` draws a fifth strategy, the decimal limit of an 8/16/32/64-bit field or `2^53`. Entries are checked against Python's float and Unicode semantics. Coverage effect not measured. Tests: `tests/test_pattern_gaps.py`.
- **`--affine-mod`, `--affine-mod-execs N`: solve `(a*x + b) % m == t` compares** (`core/affine_mod.py`, `services/affine_mod.py`): on a seed's first round, finds the input field behind an unsatisfied compare whose operands are not in the input, recovers `a`, `b`, `m` from unit-step probes (`m` = gcd of step differences, or gallop + bisect to the first wrap), and queues the field values that satisfy it, via the `--i2s-fixpoint` queue path. Fails closed on maps that are not affine mod `m`. In `--hail-mary`. Not measured on a compiled target. Tests: `tests/test_affine_mod.py`, `tests/test_affine_mod_wiring.py`.
- **`--shared-virgin`: one novelty store across targets in multi-target mode** (`SharedVirgin`, `ShmCoverage.share_virgin`, `Fuzzer._enable_shared_virgin`): the per-target tables share the seen-id set, masked set and (edge, bucket) virgin map, so an id or bucket seen through any target is old for all. Per-target `cumulative_edges` (scheduler weights) and per-edge maxima stay per target. Edge ids are salted per binary, so ids only coincide across targets sharing an instrumented module (~0.2-1% by chance otherwise). Off by default; excluded from `--hail-mary`
- **Eleven mutation operators** (structural, no `--lineage`): `varint_reencode`, `sign_extend`, `bcd_pack`, `negabinary`, `bit_compress`, `bit_matrix_transpose`, `timestamp_specials` (`core/mutations/int_encodings.py`), `line_ending_swap`, `nul_inject` (`core/mutations/text_edges.py`), `masked_merge`, `position_marginal` (`core/mutations/generic.py`). `varint_reencode` EBML path fixed before release: the `& ((1<<56)-2)` bound cleared bit 0, so every odd value changed (`85` -> `40 04`); now mask then clamp. Coverage effect not measured. Tests: `tests/test_int_encodings.py`, `tests/test_text_and_merge_ops.py`.
- **Population operators** (`core/mutations/generic.py`, structural, no `--lineage`): `line_blend` (extended line recombination `a + t*(b-a)`, t in [-1/2, 3/2] in eighths, never 0 or 1), `field_minmax` (per-field min or max of two seeds), `nm_reflect` (Nelder-Mead step of the base through the centroid of two seeds, alpha in {1/2, 1, 2}), `opposition` (`lo + hi - a` over the range of three seeds). 1/2/4-byte fields, BE/LE, saturating where arithmetic. 7-31 us per call. `tools/arith_mid_experiment.py` gained arms for all four plus `diff_evo`/`field_median` (three-seed arms start from a LOW/MID/HIGH corpus). Coverage effect on a real target not measured. Tests: `tests/test_population_ops.py`.
- **`rs_fix` operator** (`--rs-nsym N`, `--rs-block N`, `--rs-fcr N`, `--rs-poly POLY`; `core/mutations/rs_fix.py`): treats the buffer as consecutive systematic Reed-Solomon codewords over GF(256) (data then N parity bytes) and, on one block, edits data and re-encodes the parity, or re-encodes and corrupts 1..t symbols (correctable, t = N // 2) or t+1..2t+1 (past the decoder's capacity). Offered only when `--rs-nsym` is given; lengths never change. Encoder checked against two published QR vectors and an independent syndrome oracle; RS(255,223) parity in ~56 us (bigint LFSR). Field polynomial must make `x` primitive (0x11b is rejected). Not done: BCH, a decoder, blocks at an offset. Tests: `tests/test_rs_fix.py`.

- **`poly1305_fix` operator** (`--poly1305-key HEX`, `--poly1305-tag-at N`; `core/mutations/poly1305_fix.py`): flips message bits or inserts/deletes a message byte, then rewrites a valid raw Poly1305 tag (RFC 8439 section 2.5) under the supplied 32-byte one-time key. Offered only when a key is given; tag at the end by default, or at any fixed offset (message = bytes outside the tag). Not modelled: ChaCha20-Poly1305 AEAD framing, GHASH. Pure-int MAC, ~33 us per KiB, checked against `cryptography` for lengths 0-69. Tests: `tests/test_poly1305_fix.py`.

- **Extrapolation and three-parent operators** (`core/mutations/generic.py`, structural): `lineage_step` (momentum `c + (c-p)*t`, t in {1,2}, `--lineage`), `diff_evo` (DE/rand/1 `a + F*(b-c)`, F in {1/2,1,2}), `bit_majority` (`(a&b)|(a&c)|(b&c)`), `field_median` (per-field median of three seeds). 1/2/4-byte fields, BE/LE, saturating where arithmetic. Coverage effect not yet measured. Tests: `tests/test_extrapolation_ops.py`; the no-op sweep pairs its corpus (`parent_key`) so `lineage_step` is reachable.
- **`core/numtheory.py`: Jacobi/Legendre/Kronecker, `quadratic_residues`, `nthroot_mod`, strong Lucas (BPSW)**: `jacobi`, `legendre`, `kronecker` (even/negative n), `quadratic_residues(n)`; `nthroot_mod(a, k, p, all_roots=False)` (one modexp when `gcd(k, p-1) == 1`, else discrete log base a primitive root with `g` solutions spaced `(p-1)/g`); `is_prime` above 3.3e24 now adds a strong Lucas test (Selfridge method A) to the fixed Miller-Rabin bases, i.e. Baillie-PSW. Checked against sympy on random inputs (jacobi, nthroot_mod, 70-140 bit primality). No caller besides tests yet.
- **`core/numtheory.py`: stdlib number theory (the `sympy.ntheory` subset, Hard Rule 51)**: `egcd`, `modinv`, `crt` (non-coprime moduli), `is_prime` (Miller-Rabin, exact below 3.3e24), `next_prime`/`prev_prime`, `factorint` (trial + Brent rho + perfect powers), `divisors`, `totient`, `mobius`, `carmichael_lambda`, `sqrt_mod` (Tonelli-Shanks), `mult_order`, `primitive_root`, `discrete_log` (Pohlig-Hellman over bounded BSGS). Deterministic, no RNG. 64-bit semiprime factors in 0.03 s.
- **`prime_inject` operator** (`core/mutations/prime_inject.py`, regularity): overwrites an aligned 1/2/4/8-byte slot with boundary primes, Carmichael numbers, strong pseudoprimes, Mersenne/Fermat primes, prime squares and semiprimes. Aimed at primality and modular-arithmetic code. Coverage effect not yet measured.
- **`-D__AFL_PRIVATE_HEAP=1`: private heap for direct_lite targets** (`afl_shim.c`). The target's `malloc` family binds to a shim allocator with out-of-band metadata, so overflow, use-after-free and double free cannot poison the fuzzer's glibc heap (seed 11 on 2b9c8c73 aborted 4/20 runs on fuzzgoat, 0/20 with it). Double and invalid frees raise SIGABRT inside the guard; a crash or timeout frees what the call allocated. `tools/build_targets.sh` enables it for the non-sanitizer fuzzgoat `.so`. Tests: `tests/test_shim_private_heap.py`.
- **`tools/gen_dict_seed.py`: one seed carrying every dictionary token** (`core/token_superstring.py`: `reduce_input`, `overlap_map`, `greedy_order`, `exact_order`, `ils_order`, `token_seed`): overlapping tokens merged, written to `<out>/seeds/id_<hash>_dictseed.bin`. Ported from `improve.py` (greedy + or-opt/double-bridge ILS); added an exact Held-Karp path for <= 10 tokens and a greedy-only path above 100k overlap pairs (ruby.dict: 846k pairs, 9 s per sweep, +1 byte). Or-opt tries only slots next to an overlap neighbour (same result as the full scan, differential-tested). Output is independent of the hash seed (`improve.py` ordered ties by set order). 118 dictionaries: 10.4% shorter than concatenation; ILS adds 41 B over greedy. Not wired into `fuzz`; coverage effect not measured. Tests: `tests/core/test_token_superstring.py`.
- **`bit_cross` operator** (`core/mutations/generic.py`, `OperatorEngine._op_bit_cross`): bit-level uniform crossover of base and donor over the bits where they differ; AND and OR are its two extreme draws. The donor is never the base, an ancestor or a descendant of it (`parent_key` chain; needs `--lineage`, which gates the operator); siblings are allowed. Donor via `_donor`, so `--splice-donor gravity` applies. Coverage effect not yet measured. Tests: `tests/test_bit_cross.py`.
- **`--touched-scan`: read live edges from the touched-slot bitmap** (`ShmCoverage(touched_scan=True)`, `_scan` / `_touched_slots`, `reset_edge_map`): instead of `flatnonzero` over the whole edge table, `_scan` decodes the shim's bitmap and applies the same generation/non-zero filter, returning identical arrays in identical order (differential tests on random tables and against the real shim). `reset_edge_map` clears the bits at the generation bump in scan mode only. Falls back to the full scan until a shim announces the bitmap and after a resize. Scan alone on real shim-filled tables (500/1800 live edges): 8192 entries 1.1x/0.9x, 65536 2.5x/1.3x, 262144 7.2x/3.3x, 1M 21x/9x; overhead per exec is the bit clear (0.9-3.8 us) plus ~1.2 us of shim atomic ORs, so use it on maps of 65536+ entries. **The shim bit set is now an atomic OR by default** (a lost bit would hide an edge from the scan and fake an unstable one in calibration); `-D__AFL_TOUCHED_ATOMIC=0` restores the plain OR for single-threaded targets (+16-24% shim time per exec saved). Tests: `test_shm_touched_scan.py`, `test_stability_touched.py`.
- **`--consolidated-prior {fixed,blup}`** (`core/blup.py`): consolidated v1/v2 category-prior strength fitted per category from its operators' dispersion (empirical-Bayes BLUP, ceiling 8). Ties `fixed` on the synthetic tournament; opt-in.
- **gcc `trace-pc` edge coverage** (`--gcc-scov`, `cov_flag_for_cc` in `tools/build_targets.sh`; `trace_pc_call_sites` in `core/elf.py`): gcc >= 12 targets get automatic edge coverage through the shim's `__sanitizer_cov_trace_pc` (gcc has no trace-pc-guard). `--gcc-scov` mirrors `--clang-scov` for the simple, `.so` and standalone `.so` targets (incl. UBSAN variants); library objects pick the flag per compiler (clang: guards, gcc: trace-pc, +trace-cmp with `--cmplog`; `GCC_TRACE_PC=0` restores the old flag-less gcc objects). `verify_sancov` accepts trace-pc call sites for gcc builds. `sancov_guard_status` and `estimate_map_size_detail` recognise section-less trace-pc binaries (new `source="trace_pc_calls"`, call sites counted on x86-64, not `exact`). Non-clang edge ids are mixed (`__AFL_TRACEPC_BITS`, default 20) and private to the callback; clang keeps `key >> 1`. Edge ids are not comparable between a gcc and a clang build. Tests: `tests/test_gcc_trace_pc.py`.
- **Touched-slot bitmap for seed stability calibration** (`ShmCoverage(touched_bitmap=True)`, on when `--calibrate-stability` > 0; `afl_shim.c`, `Fuzzer._unstable_from_bitmap`): the shim sets one bit per edge-table slot when it goes live in a generation (first claim / stale reclaim, not on hits); calibration decides stability from `OR & ~AND` over the runs' bitmaps and one id gather rather than a full scan and Python set algebra per run. Region appended after the distance tail (no offset moves, no layout bump); shim announces it with a magic word, so an older shim or an undersized segment falls back to the edge-set path unchanged. Falls back to edge ids when a later run is under generation tag 0 (table wiped) and vetoes on dropped edges, as before. 3-run analysis cost 1.4 ms -> 26 us (8192 entries), 8.8 ms -> 141 us (1M); shim +0.9% / +3.9% per exec with the region present, none without. The bit set is a plain OR (a threaded target can lose a bit, i.e. a false unstable edge); `-D__AFL_TOUCHED_ATOMIC=1` makes it atomic at +16-24% shim time per exec. `_repeat_runs` is now the shared run loop (module-level, so tests that borrow `_repeat_edge_sets` unbound still work). Tests: `test_shm_touched_bitmap.py`, `test_stability_touched.py`.
- **`fuzzer-tool compact-seeds -d CORPUS`** (`seed_zip.compact`): moves pruned seeds from `seeds.zip` to `seeds/pruned/` and rewrites the archive without them, their tombstones and re-admission duplicates. Offline, nothing deleted, replay-checked swap. 10k seeds / 90% pruned: 5.2 MB -> 0.4 MB, load 150 -> 20 ms. Tests: `tests/test_seed_zip_compact.py`.
- **`--zip-compact-ratio R`** (`seed_zip.compact_over`, `pruned_ratio`): compact at startup when pruned seeds exceed R x live seeds in `seeds.zip`. Off by default; excluded from `--hail-mary` (a float, not a strategy).
- **`--pos-emeans`: e-means gain-codebook position arm** (`core/schedulers/pos_emeans.py`). Keeps 8 centroids per seed over the offsets of gaining rounds, trained as in the e-means paper (Bessa et al., arXiv:2611.09501, `faiss/contrib/e_means`): EMA sum-and-count update with every slot's mass decaying by `1 - alpha`, cosine-annealed `alpha` (0.25 to 0.025 over 128 gain rounds), initial mass 2^-16, optional revival by mass-proportional split. Proposals pick a slot by mass then `c + sigma * N(0,1)`; 10% uniform escapes. Departures from the reference, all documented in the module: no scaling laws (out of their fitted domain), revival off by default (faiss's d <= 2 rule; the paper uses tau = 0.1: `--pos-emeans-tau 0.1`, bench arm `pos-arena-emeans-revive`), +-sigma splits instead of 1e-4 relative, leader-style slot seeding, no finalization pass. Evidence is gain offsets only (no exposure term). Opt-in, not implied by `--position-arena` or `--hail-mary`; bench arm `pos-arena-emeans`.
- **`--pos-pca`: PCA byte-group position arm** (`core/byte_pca.py`, `core/schedulers/pos_pca.py`; engine side in `OperatorEngine._keep_groups`/`effector_groups`). The byteflip pass already pays for one execution per byte; each LIVE flip's trace is now count-sketched (signed hash, 2048 columns) and, when the pass drains, the rows (at most 256, offset order) are centred, decomposed by an eigh of the row Gram, and the leading component is dropped (the shared reject path, as PC1 is volume elsewhere in this tree: rho = +0.989). Each byte joins the (component, sign) of its largest remaining |score|; bytes with no energy outside the dropped component are excluded. `PositionPCAScheduler` picks a group by smoothed per-seed gain rate, then a byte in it by squared score (10% uniform escape), so quiet fields get draws that `finch`'s magnitude weighting gives to the biggest trace. Capture costs nothing unless the flag is on and is bounded (8 in-flight seeds x 1 MiB). Opt-in: **not** implied by `--position-arena`, excluded from `--hail-mary` (unmeasured; planted-group and plumbing checks only). Bench arm `pos-arena-pca`. Tests: `tests/test_byte_pca.py`, `tests/test_pos_pca.py`, `tests/test_position_arena.py`.
- **`--pos-kadane`: maximum-excess-gain window position arm** (`core/kadane.py`, `core/schedulers/pos_kadane.py`). Each bin scores its gains above the seed's pooled rate (`s - p0*n` over the `BinRates` counts `changed` uses); Kadane's maximum-sum run over those scores is the contiguous window of bins that paid most, and offsets are drawn inside it (10% uniform). Untried bins score 0, so a gap of them is bridged for free; ties go to the tightest window. `max_subarray` is vectorized (prefix sums + `minimum.accumulate`: 43 us vs 450 us for the loop at 4096 bins). `PositionKadaneScheduler.window()` returns the run as `(offset, length)`, not yet wired into `structured._region`. Opt-in: **not** implied by `--position-arena` or `--hail-mary` (unmeasured); adds `BinRates.width()`. Synthetic only: 80% of proposals in a planted 60-byte hot region after 500 rounds (uniform 3%). Window hook: `_region(..., window=)` fits the run to the operator's `min_len`/`align`/`max_len` (a run narrower than `min_len` is widened around its centre) and consumes no draw; `cusum_bias_run` and `monotone_fill` accept `window=`, and with `--pos-kadane` on, `OperatorEngine._regularity_windowed` hands them the parent's run on `WINDOW_P` (0.5) of calls (the rest, and every call with the arm off or no run yet, stay random). The other region operators are untouched. Credit still goes to the offset the mutation loop drew, not to the window. Tests: `tests/test_kadane.py`, `tests/test_pos_kadane.py`, `tests/test_kadane_region.py`.
- **`div_trap` regularity operator**: plants `(MIN, -1)` in two adjacent fields (width 1/2/4/8, little/big endian, either order) to reach signed-division overflow (SIGFPE on x86 `idiv`, panic in Rust/Swift). No single-field operator can produce the pair. Handover `docs/handover/handover_div_trap_2026-10-05.md`; tests `tests/test_regression_div_trap.py`.

### Changed

- **`token_superstring` push ifs up, fors down** (Hard Rule 57): `_best_slot` decides the missing-neighbour case per slot, `_slots` inlines `_rest_pos`, `exact_order` uses a dense overlap matrix and walks only unset bits. Same output; exact (10 tokens) 2.1x, ILS (150 tokens) 1.3x. See DEEP_DIVE.
- **`token_superstring` vectorised with numpy** (Hard Rule 57): Held-Karp per popcount layer, and an or-opt sweep that scores all positions in one pass and applies the first accepted move. Output identical to the scalar code (same tie-breaks). ILS 2.1x (50 tokens), 2.9x (150), 4.8x (400); exact 1.9x at 10 tokens; slower below ~9 tokens exact / ~25 tokens ILS (under 15 ms). See DEEP_DIVE.
- **Edge table slot math is divide-free** (`afl_shim.c`): `edge_id % __afl_map_size` and the probe wrap `(pos + i) % __afl_map_size` ran a runtime 32-bit divide per edge and per probe step. Home slot is now a mask for power-of-two sizes and Lemire fastmod otherwise; probe wraps by subtraction, written to avoid `pos + i` overflow. Placement identical to `%` (fastmod checked against `%` on 16M cases), so no `__AFL_SHM_LAYOUT` bump. Microbench (50M edges, 2000 distinct): 4.2 -> 3.1 ns/edge at 8192, 4.2 -> 3.4 ns at 8000. Distance-table probe untouched. Tests: `tests/test_shim_map_slot.py`.

- **`--pos-saliency` refits on `MatrixSubstrate`'s cadence, not its own** (handover `docs/handover/handover_neuzz_port_2026-10-03.md` item 4: reuse it rather than copy NEUZZ's retrain trigger). The policy `MatrixSubstrate.maybe_refit` learned the hard way is now `core/edge_matrix.RefitCadence` (executions not calls; too few seeds refused BEFORE the clock is stamped; skip when no seed/edge was added; stamp only on success), used by the substrate (behaviour unchanged, `substrate.cadence`) and by `PositionSaliencyScheduler`. The saliency net's clock is `Fuzzer.exec_count` (it counted its own proposal calls, 2000 of which could be a handful of real execs) and `maybe_refit(exec_count)` is driven from the same discovery hook as the substrate's, with a cheap interval pre-check that does not walk the corpus. It also inherits the substrate's `coverage_trust` gate (`trust_fn`): with unstable edge ids it declines to fit, to propose, and to arm `saliency_ladder`, exactly when the matrix arms abstain; the F1 stability probe feeds it with or without a substrate. Standalone use (no `exec_count_fn`) keeps lazy fitting from `propose`/`record`/`warm`, with refused retries spaced 200 calls apart. Removes `RETRY_INTERVAL`.

### Fixed

- **`ExhaustivePool.sample` and option-gated operators**: `sample` accepts `range` and `bytearray`, as `RandPool.sample` does; `poly1305_fix` and `rs_fix` decline instead of raising when `--poly1305-key` / `--rs-nsym` is unset; `MinimalFuzzer` gains their config attributes. Six `tests/test_exhaustive_pool.py` tests were failing at `6c86d7c5`. Tests: `tests/test_regression_exhaustive_pool_gated_ops.py`.
- **Timeouts earn no coverage** (`FuzzRound._scan_coverage`, from wtf `RevokeLastNewCoverage`): a timed-out run reaching new edges was admitted, rewarded its operators and marked the edges seen, so the corpus gained a seed that replays as a hang and the first clean input to reach those edges got nothing. The scan is now skipped on timeout; the edges stay unseen. Tests: `tests/test_regression_timeout_coverage_revoked.py`.
- **No `seeds/` level inside `seeds.zip`** (`seed_zip.uproot`, `_rooted`): `seeds.zip` sits beside `seeds/`; an archive holding `seeds/..` members kept them through `compact-seeds` and salvage. Under `--zip-seed-corpus` the archive is now rewritten once at startup with every member at its root (order, tombstones kept; `seeds/` directory entries dropped); `compact` writes root names too. Flag off never writes the archive. Tests: `tests/test_seed_zip_compact.py`.
- **BLUP review follow-ups** (#107): pooled fit no longer counts `init_seed` prior overrides as evidence (kept per seed, persisted as `seed_prior`); `ConsolidatedV1Scheduler(prior_mode="blup")` converts the string instead of silently running FIXED; pooling and CLI-forwarding tests now fail on the legacy blend, disabled pooling and a hard-coded mode.
- **`hierarchical_pooling` was overconfident** (`BayesianSeedQuality`, `MonteCarloScheduler`): the convex blend gave each unit ~h x the population's total evidence as pseudocounts. Now an empirical-Bayes prior `Beta(h m mu, h m (1 - mu))` from `core/blup.py`; the pooled seed pick is vectorised (3.3x faster).
- **`RandPool.sample` and Floyd sampling reach populations above 2**32** (`rand_pool.sample` int branch k=1/2, `_floyd_indices`): they still took one uint32 word (`_draw() % n`) after `randint`/`randrange` learned to compose words, so `sample(1 << 40, 1)` and Floyd over a 40-bit population never returned a value at or above 2**32. They now call `randrange`, which is the same single draw for `n <= 2**32` (seeded runs identical) and composed draws above it. Tests: `tests/test_regression_rand_pool_wide_range.py` (also pins the two-draw 64-bit composition, the unchanged narrow path, the list variants and the Ogg granule position).
- **gcc + `-fsanitize-coverage=trace-pc` targets segfaulted at startup**: gcc does not skip `__sanitizer_cov_*` functions the way clang does, and the shim left most of its own code unmarked, so `__sanitizer_cov_trace_pc` instrumented itself and recursed (63 self-calls in `targets/test_target.c`). The shim's functions, and `-include`'d helpers that could no longer be inlined, now carry `__AFL_GCC_NO_COV` (empty under clang, so guard numbering and edge ids are unchanged: guard section sizes and call-site counts are identical before/after on clang 18).
- **`__sanitizer_cov_trace_pc` is now defined with `-D__AFL_DISTANCE_MODE=0`**: it lived inside the distance gate, so clang `trace-pc` builds with distance off did not link. `_detect_distance` keys on `__afl_dist_flush` only, since the bare symbol is now always present.
- **No global `random` seeding** (Hard Rule 16): `Fuzzer.__init__` and `_reseed_after_stall` called `random.seed`, reseeding the process-wide stream. They now reseed the default `RandPool`. Former global draws in `shapley`, `qea` tournament, `tree_mutator`, `mi`, `edge_tracker.update_correlation`, `gradient_descent` and `analyzer_frameshift` use `RandPool` (`rng`, else the default pool). `np.random.seed` for QEA/Monte-Carlo unchanged. Tests and tools still call `random.seed`.
- **`seeds/` inside `seeds.zip` is the same level as the archive root, not a foreign tree** (`seed_zip._parse`): `seeds.zip` sits beside `seeds/`, so members are `ab/id_<h>`; an archive built from the `seeds/` directory itself (`seeds/ab/id_<h>`, `seeds/irreplaceable/..`, `seeds/.pruned/..`) was classified foreign and, under `--zip-seed-corpus`, re-adopted as a second `ab/id_<h>` copy of every seed. Leading `seeds/` components (also repeated, `seeds/seeds/..`) are now stripped when parsing, so those members count as live/protected/tombstone exactly like root-level ones, are never duplicated, and new members are never written under `seeds/`. `seeds/pruned/..` members stay out (pruned stays pruned); `compact-seeds` reads them by their real name and collapses prefixed/unprefixed duplicates. Tests: `tests/test_seed_zip_corpus.py`, `tests/test_seed_zip_compact.py`.
- **Hacker's Delight operators raised `TypeError` on `RandPool`** (`rightmost_*`, `same_popcount_*`): `_pick_window` drew `rng.randrange(0, n)`, but `RandPool.randrange` takes one argument, so every handler failed in a real run while the `random.Random` tests passed. Now `rng.randint`. Registry test `REGULARITY_OPS` also lacked `same_popcount_next/prev`. Regression: `test_operators_run_on_randpool`.
- **`seeds/` and `seeds.zip` are one pool; a seed is never stored in both**. Under `--zip-seed-corpus`, `_put_seed` checked only the zip, so a seed already held as a loose `seeds/` file (canonical `seeds/ab/id_<h>` or the flat `seeds/id_<h>` that load normalises to) was written again into `seeds.zip` whenever something re-offered it (seen-hash eviction, trim, a second tracker). It now skips the write when either location holds a live copy, for every tree (main, irreplaceable, crashing, timeouts). With the flag off, an existing `seeds.zip` is consulted the same way (cached read-only `seed_zip.peek`, keyed by mtime+size) so a zip seed is not copied out to a file. A tombstoned (pruned) seed is not 'held' and is still re-admitted. Duplicates already present are not removed.
- **`seeds.zip` members with arbitrary names are loaded as seeds**. `SeedZip` only recognised members named `ab/id_<hash>`; a zip built elsewhere (flat or nested names such as `a.avi`, `sub/b.ogg`) was indexed as empty, so `--zip-seed-corpus` loaded nothing from it even with the flag set. Foreign file members are now treated like the loose files `load_corpus` already accepts: keyed by content, duplicates collapsed. Under `--zip-seed-corpus` they are re-added once as canonical `ab/id_<hash>` members (so prune/retire can tombstone them and a pruned seed is not re-adopted); read-only loads serve them without touching the archive. Directories, absolute and `..` names stay refused.
- **`corpus/seeds.zip` is loaded without `--zip-seed-corpus`**. Only `seeds/` was read unless the flag was set; an existing `seeds.zip` was skipped with a warning. `load_corpus` now reads it through an unregistered read-only `SeedZip` (`seed_zip.open_readonly`): tombstones and protected trees (`crashing/`, `irreplaceable/`, `timeouts/`) are honoured, writes still go to files, the archive is not appended to. Limit: without the flag a zip-resident seed cannot be tombstoned on prune.
- **cmplog/COMPCOV string interceptors SIGSEGV on unterminated operands** (`strcmp`, `strcasecmp`, `wcscmp`, `wcscasecmp`, `strpbrk`, `strspn`, `strcspn`). After the real libc call they sized the cmplog record with an unbounded strlen/wcslen, but the real call may legally return at the first mismatch/match, so an operand that is unterminated and ends at a page boundary is fine for libc while the shim ran off the mapping and faulted (a target-looking crash with the shim on top). `--hail-mary` forces cmplog + compcov on, so string-heavy targets (ffmpeg) were exposed. Lengths now come from `__afl_safe_len` / `__afl_safe_wcslen`, bounded to the page holding `s[0]` and to ASAN-poisoned bytes. Regression: `tests/test_regression_shim_unterminated_operands.py` (native-libc control per case; SIGSEGV before, clean after).

- **`__afl_get_caller_ctx()` SIGSEGV on a junk saved frame pointer** (seen fuzzing a frame-pointer-less ffmpeg build with `--inprocess-direct`: `si_code=SI_KERNEL`, rbp-chain value `0x800000010000` left in rbp by `s337m_probe`). The walk bounded only the hop length (4 MiB above the shim frame), so a value just above `cur` but past the stack end passed the check and the load of `caller_fp[1]` hit unmapped/non-canonical memory. The early `cfp >> 47` canonical-address reject (`1b2961fa`) covers only the non-canonical case; a junk value in the canonical range just past the stack end (or misaligned) still faulted, so the walk is now also bounded to the calling thread's real stack (`pthread_getattr_np`, cached per thread), 8-aligned, and rejected on a sigaltstack. Regression: `tests/test_regression_ctx_walk_stack_bound.py` (SIGSEGV before, clean after, ASLR on and off).

- **`saliency_ladder` operator crashed, ignored the gradient sign and never resized** (review of `410a481`). `rng.randint(start, end)` is inclusive, so the rank-bucket pick indexed one past `top_indices` (`IndexError` on ~14% of calls at 100 B, ~100% at 5 B); the step direction was a coin flip (measured agreement with the true gradient sign 0.51); the docstring promised NEUZZ's insert/delete but there was none; and ranking used the MEAN of signed gradients over several targets, which cancel. Now `core/saliency_ladder.py` (pure, NEUZZ tiers 2/2/4/8.., log-uniform 1..255 steps, follows the sign with P=0.75, 20% block delete/insert at hot offsets) driven by `PositionSaliencyScheduler.gradient_info` (signed gradient of ONE drawn target edge). The registry gate now requires a FITTED model (`warm()`), and `record()` gives a due refit its chance so the model exists even when the arena rarely draws the arm. The operator returns a new buffer instead of mutating its input.
- **Saliency `target_selector` was dead and fed wrong ids.** It was never passed by `Fuzzer`, and `refit()` handed it a seed index (`next(iter(rows))`) as the "edge id", so every weight came back 0 and was silently ignored. It now gets the smallest real edge id of each column class, its weights REPLACE `1/support` (they were multiplied, counting rarity twice), a bad selector falls back to `1/support` instead of aborting the fit, and the cumulative target weights are installed together with the model (a failed fit used to leave new weights with an old net).

### Changed

- `--saliency-targets {gt,support}` (default `gt`): `gt` weights target edges by the inverse Simple Good-Turing adjusted count (`gt_rarity_selector`, log-log smoothed, never inverts the rarity order), `support` keeps plain `1/support`.
- `--pos-saliency` is part of `--hail-mary` (it was excluded as unmeasured; upstream lifted that).

### Removed

- `_dominator_selector`: a stub returning all-ones while its commit message claimed ICFG/dominator weighting. A real one needs the shim's edge-id -> basic-block map, which the fuzzer does not hold at runtime (see `docs/TODO.md`).
- `PositionSaliencyScheduler.signed_saliency` (mean of signed gradients: not meaningful).

### Added

- **`--grimoire`: grammar-free structure inference** (`core/grimoire.py`, `services/grimoire.py`; backlog A1, survey gap 5): each admitted seed is re-run once with spans removed (chunks, delimiter spans, bracket pairs); removals that still reach the seed's novel edges become gaps. Operators `grimoire_extend`, `grimoire_recurse`, `grimoire_string` recombine the surviving tokens across seeds. `--grimoire-max-execs` (default 512) caps probes per seed; seeds > 4096 B are skipped. Off by default; in `--hail-mary`. Unmeasured.
- **`--ltl HOA`: LTL property monitor** (port of LTL-Fuzzer, ICSE '22; `core/ltl.py`, `docs/handover/handover_ltl_2026-10-04.md`). Targets call `__fuzz_event(id)` / `__fuzz_event_at(id, offset)` (shim: folds event order into the edge map, appends `{id, offset, state-var digest}` to `$__LTL_EVENTS_OUT`; no SHM layout change). The Buchi automaton of the negated property runs over each trace; acceptance is saved as crash `ltl:trap` or `ltl:lasso` (candidate). A new monitor transition admits the mutant; `ltl_prefix` (block band) keeps the shortest prefix reaching each state with unfired transitions and appends a fresh tail.
- **Growing Tree seed arm + lineage shape** (handover `docs/handover/handover_maze_algorithms_2026-09-24.md` items 1-3): `LineageTree.shape()` (leaf / corridor fraction, max depth, mean unary-chain length; printed in the run summary); `--seed-newest-scheduler` / `--seed-newest-p` (Elo arm `seed_newest`: newest seed with probability p, else uniform; off by default, not in `--hail-mary`); `bench_paired` arms `seed-round-robin`, `seed-newest-p{0,30,60,100}`. Unmeasured: no paired benchmark yet.
- **`--checksum-sites`: TaintScope-style checksum repair** (`core/checksum_sites.py`; survey gap 2): on each seed, finds fields equal to CRC-32 / Adler-32 / CRC-16 / Fletcher-16 / 16-bit sum of a region, then recomputes them in every mutant (end of `OperatorEngine.mutate`, `REPAIR_P=0.9`). Covers header and mid-file fields (PNG-like chunks), not only a trailer. Off by default; in `--hail-mary`.
- **`--pos-finch`: Finch hot-byte position arm** (`core/schedulers/pos_finch.py`; handover `docs/handover/handover_paper_collection_survey_2026-10-02.md` gap 1): weights a byte by how many edges its byteflip moved (`OperatorEngine.effector_heat`), not just live/inert like `effector`, plus a bounded per-seed gain bonus. Needs `--deterministic`; implied by `--position-arena`.

- **`--pos-saliency`: NEUZZ-style learned position arm** (`core/nn_saliency.py`, `core/schedulers/pos_saliency.py`; handover `docs/handover/handover_neuzz_port_2026-10-03.md`, candidate 1). A one-hidden-layer numpy MLP is fitted corpus bytes -> edges (columns = seed-set classes, rare ones weighted `1/support`, output bias at base rate); offsets are drawn by the closed-form input gradient `W1 @ (1[h>0] * W2[:, k])` of a few drawn target edges, mixed 20% uniform, bytes past the 512-byte input cap keep their uniform share. Reimplemented from the algorithm (Neuzz++ is AGPL-3.0; no code shared). Opt-in: **not** implied by `--position-arena` and **excluded from `--hail-mary`** (unmeasured). Bench arm `pos-arena-saliency` (baseline `pos-arena-uniform`). Measured on synthetic planted-byte data only: 3.5-7x uniform saliency mass on the deciding bytes; fit 0.17 s at the 256 x 512 cap, propose 0.07 ms. Not benchmarked on a real target.

### Documentation

- **paper_collection survey handover** (`docs/handover/handover_paper_collection_survey_2026-10-02.md`): maps ~814 papers to existing fuzzer features; ranks six gaps (hot bytes, checksum repair, binary rewriting, resource feedback, Grimoire, evaluation stats). Analysis only.

### Fixed

- **`fnv1a_p`/`fnv1a_r` slowed every Redqueen pair** (`core/rq_encodings.py`): replacement variants were built before the input search, 400 non-matching pairs 0.009 s → 0.51 s. Restored lazy build after a pattern hit (0.010 s). FNV-1a now inverts only the constant, not ±64 neighbours: match found 2.18 s → 0.05 s per pair. 2-byte table is `dict[int, int]` (injective), built once via `functools.cache`. Comments no longer call FNV-1a a bijection (measured: ~1 preimage on average, none for ~1/3). Encodings with an empty chunk are dropped on both sides.
- **Doppler drop memory churned on huge corpora** (`core/power_doppler.py`): the 2¹⁵-key LRU forgot every dropped key before a larger cycle returned, so the horizon never widened. Now the bottom-k keys by `crc32_ieee` are kept: a fixed, never-empty subset of any cycle within the same bound (a halving crc threshold could empty out on all-odd crcs).

- **Doppler horizon compounded per returning seed** (`core/power_doppler.py`): each return doubled one shared horizon (N returns → 2^N), disabling abandonment; and the dropped-key memory (`max_seeds` keys) forgot keys before large corpora cycled back. Horizon is now `max(horizon, 2 × measured gap)`; memory is 2¹⁵ keys.

- **Doppler horizon thrashed on slow corpus cycles** (`core/power_doppler.py`): a cycle longer than the fixed abandon horizon dropped every frame one tick before its seed returned. The horizon now doubles when a dropped seed comes back.
- **Stale corpus-membership memo** (`services/fuzzer.py`): keyed on corpus length, so an in-place trim of the parent kept a "member" verdict. Hits are now re-validated by slot identity; misses are not memoized.

- **`--mod-solving trace` clobbered `targets`** (`services/fuzzer.py`): the trace block reassigned the directed-targets parameter, disabling the Katz channel and directing at the fuzz target. Renamed the local.
- **Doppler never scored corpora > 64 seeds picked in turn** (`core/power_doppler.py`): LRU evicted every partial frame. New seeds now wait for a slot; abandoned frames are scored early and freed. Flow-edge ids are int64 arrays under a global cap (frozensets could reach hundreds of MiB).
- **Doppler mixed targets' edges** (`services/fuzzer.py`): multi-target frames are keyed per target. Without SHM, `--schedule doppler` now falls back to `base` with a warning instead of reporting enabled.
- **Seed-arm ledgers recorded standalone-QEA parents**: `seed_meta` is not corpus membership. Gated on the seed picker's cached corpus key map, memoized per parent.

- **EEVDF pick scanned ineligible flows** (`core/fair_queue.py`): one deadline heap popped every flow with an earlier deadline but `ve > V` (5000 pops at 5000 flows). Now a `ve` heap feeds a deadline heap; amortized O(log n). Test: `test_eevdf_pick_does_not_scan_ineligible_flows`.
- **Seed-arm ledgers grew without bound**: non-corpus (Markov) parents were recorded, and departed seeds never left `ArmCounts`. Only corpus parents are recorded now; ledgers trim to 2x the live corpus.
- **Round robin was O(n^2) per pick** (`seed_round_robin`, `op_round_robin`): `x in list` per registered arm. Set membership now: 103 ms -> 0.7 ms per pick at 5000 seeds.
- **`cuckoo_seed_filter` broke 12 corpus-minimization / lineage tests** (`services/corpus_manager.py` read it unguarded) and was missing, with `swap_walk`, from `_HAIL_MARY_FLAGS`.
- **Stack depth was always 0** (`adapters/afl_shim.c`): `__afl_max_stack_depth` was reset and copied to SHM offset 0 but never assigned, so `read_stack_depth()` returned 0 and the stack-depth boost in `core/schedules.py` never fired. The shim now samples the frame address in `__afl_map_loc` (base = first sample after reset, live write). Tests: `tests/test_shim_stack_depth.py`. Per-edge cost unmeasured; boost effect on discovery untested.

### Added (sancov)

- **`indirect-calls` coverage** (`adapters/afl_shim.c`, `tools/build_targets.sh`): `__sanitizer_cov_trace_pc_indir` hashes `(call site, callee)` into a synthetic id (bit 31, base-relative). Callees outside the module are dropped. Build with `--indir-cov` or `--sancov=...,indirect-calls`. Tests: `tests/test_shim_indir_cov.py`, `tests/test_sancov_modes.py`. Discovery effect and map pressure unmeasured.

### Tests

- **Field isolation validated on a real crashing target** (`tests/test_isolate_fields_proto_target.py`): builds `targets/proto_target.c` with ASAN and checks `isolate_fields_failure` / `root_cause --isolate-fields` return exactly the header fields each of its four crashes needs (null deref, heap overflow, stack overflow, abort), excluding irrelevant fields. Skips without gcc/ASAN.

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation

- **paper_collection survey handover** (`docs/handover/handover_paper_collection_survey_2026-10-02.md`): maps ~814 papers to existing fuzzer features; ranks six gaps (hot bytes, checksum repair, binary rewriting, resource feedback, Grimoire, evaluation stats). Analysis only.

### Fixed

- **`fnv1a_p`/`fnv1a_r` slowed every Redqueen pair** (`core/rq_encodings.py`): replacement variants were built before the input search, 400 non-matching pairs 0.009 s → 0.51 s. Restored lazy build after a pattern hit (0.010 s). FNV-1a now inverts only the constant, not ±64 neighbours: match found 2.18 s → 0.05 s per pair. 2-byte table is `dict[int, int]` (injective), built once via `functools.cache`. Comments no longer call FNV-1a a bijection (measured: ~1 preimage on average, none for ~1/3). Encodings with an empty chunk are dropped on both sides.
- **Doppler drop memory churned on huge corpora** (`core/power_doppler.py`): the 2¹⁵-key LRU forgot every dropped key before a larger cycle returned, so the horizon never widened. Now the bottom-k keys by `crc32_ieee` are kept: a fixed, never-empty subset of any cycle within the same bound (a halving crc threshold could empty out on all-odd crcs).

- **Doppler horizon compounded per returning seed** (`core/power_doppler.py`): each return doubled one shared horizon (N returns → 2^N), disabling abandonment; and the dropped-key memory (`max_seeds` keys) forgot keys before large corpora cycled back. Horizon is now `max(horizon, 2 × measured gap)`; memory is 2¹⁵ keys.

- **Doppler horizon thrashed on slow corpus cycles** (`core/power_doppler.py`): a cycle longer than the fixed abandon horizon dropped every frame one tick before its seed returned. The horizon now doubles when a dropped seed comes back.
- **Stale corpus-membership memo** (`services/fuzzer.py`): keyed on corpus length, so an in-place trim of the parent kept a "member" verdict. Hits are now re-validated by slot identity; misses are not memoized.

- **`--mod-solving trace` clobbered `targets`** (`services/fuzzer.py`): the trace block reassigned the directed-targets parameter, disabling the Katz channel and directing at the fuzz target. Renamed the local.
- **Doppler never scored corpora > 64 seeds picked in turn** (`core/power_doppler.py`): LRU evicted every partial frame. New seeds now wait for a slot; abandoned frames are scored early and freed. Flow-edge ids are int64 arrays under a global cap (frozensets could reach hundreds of MiB).
- **Doppler mixed targets' edges** (`services/fuzzer.py`): multi-target frames are keyed per target. Without SHM, `--schedule doppler` now falls back to `base` with a warning instead of reporting enabled.
- **Seed-arm ledgers recorded standalone-QEA parents**: `seed_meta` is not corpus membership. Gated on the seed picker's cached corpus key map, memoized per parent.

- **EEVDF pick scanned ineligible flows** (`core/fair_queue.py`): one deadline heap popped every flow with an earlier deadline but `ve > V` (5000 pops at 5000 flows). Now a `ve` heap feeds a deadline heap; amortized O(log n). Test: `test_eevdf_pick_does_not_scan_ineligible_flows`.
- **Seed-arm ledgers grew without bound**: non-corpus (Markov) parents were recorded, and departed seeds never left `ArmCounts`. Only corpus parents are recorded now; ledgers trim to 2x the live corpus.
- **Round robin was O(n^2) per pick** (`seed_round_robin`, `op_round_robin`): `x in list` per registered arm. Set membership now: 103 ms -> 0.7 ms per pick at 5000 seeds.
- **`cuckoo_seed_filter` broke 12 corpus-minimization / lineage tests** (`services/corpus_manager.py` read it unguarded) and was missing, with `swap_walk`, from `_HAIL_MARY_FLAGS`.
- **Stack depth was always 0** (`adapters/afl_shim.c`): `__afl_max_stack_depth` was reset and copied to SHM offset 0 but never assigned, so `read_stack_depth()` returned 0 and the stack-depth boost in `core/schedules.py` never fired. The shim now samples the frame address in `__afl_map_loc` (base = first sample after reset, live write). Tests: `tests/test_shim_stack_depth.py`. Per-edge cost unmeasured; boost effect on discovery untested.

### Added (sancov)

- **`indirect-calls` coverage** (`adapters/afl_shim.c`, `tools/build_targets.sh`): `__sanitizer_cov_trace_pc_indir` hashes `(call site, callee)` into a synthetic id (bit 31, base-relative). Callees outside the module are dropped. Build with `--indir-cov` or `--sancov=...,indirect-calls`. Tests: `tests/test_shim_indir_cov.py`, `tests/test_sancov_modes.py`. Discovery effect and map pressure unmeasured.

### Tests

- **Field isolation validated on a real crashing target** (`tests/test_isolate_fields_proto_target.py`): builds `targets/proto_target.c` with ASAN and checks `isolate_fields_failure` / `root_cause --isolate-fields` return exactly the header fields each of its four crashes needs (null deref, heap overflow, stack overflow, abort), excluding irrelevant fields. Skips without gcc/ASAN.

### Added

- **Per-position Good-Turing arm** (`--pos-good-turing`, `core/schedulers/pos_good_turing.py`): position-arena proposer drawing a seed's offset bin by Good-Turing discovery probability over edge identity (entropy handover §7.1). Implied by `--position-arena`; bench arm `pos-arena-good-turing`. Unmeasured.
- **Format-aware Adler-32 patcher** (`core/mutations/recompress.py::patch_adler`, wired into `_op_crc_learn`): with a recovered Adler-32 model, a bare zlib stream or a PNG's joined IDAT data gets its trailer rewritten over the inflated plaintext (raw inflate, so a stale trailer is irrelevant); touched IDAT chunk CRCs are recomputed as CRC-32, every other byte is kept. Before, the generic path wrote Adler-32 of `buf[:-4]` over the IEND CRC. Other int models, non-container input, and non-inflatable streams keep the old behaviour; a PNG with no patchable stream is returned unchanged.
- **Consolidated seed and position arms** (`--seed-consolidated-scheduler`, `--pos-consolidated`): `seed_consolidated` merges the OS/network seed arms (p2c over sfq flows, eevdf/drr cost, stride favored weight, aimd decay, round-robin sweep); `pos_consolidated` merges the learning position arms (uniform/boundary/levy/bin candidates scored by context x per-seed bin rates).
- **`--consolidated-v2`** (`core/schedulers/op_consolidated_v2.py`): consolidated v1 scored by an optimistic, tempered Thompson draw. +1.3-1.8% over v1 on all four `bandit_env` environments (20 paired seeds). Leads no-Elo precedence.
- **Power Doppler schedule** (`--schedule doppler`, `core/power_doppler.py`): per-seed ensembles of mutant hit counts; mean + SVD wall filter, CFAR χ² flow detection; flow power scales seed energy to `[1, max_mult]`.
- **OS / network scheduler ports**: seed arms `mlfq`, `stride`, `eevdf`, `bfq`, `sfq`, `codel`, `aimd`, `p2c` (`--seed-<name>-scheduler`) and op arms `op_stride`, `op_p2c` (`--op-stride`, `--op-p2c`); `core/fair_queue.py` gains `Stride` and `EEVDF`. Elo arms, in `--hail-mary`; seed arms also run without `--elo`. Falsification and adversarial tests. No paired benchmark yet.
- **Ten op mutators** for in-tree targets and text decoders: `json_mutate` (fuzzgoat), `sql_mutate` (sqlite SQL path), `ecdsa_field_mutate` (secp256k1), `recompress_lz4`, `recompress_png_idat` (format band, sniffer-gated); `encoding_wrap`, `escape_mutate`, `ascii_float` (structural); `utf16_transcode`, `nest_bomb` (radamsa). Tests: `tests/test_{json_mutate,sql_mutate,ecdsa_field_mutate,recompress_roundtrip,text_codec,nest_bomb}.py`. Discovery effect on fuzzgoat unmeasured.
- **`covering_array_webp`, `covering_array_isobmff`, `covering_array_zip`** operators (`core/mutations/covering_array_container.py`): pairwise sweep of WebP `VP8X` (riff_size, chunk_size, flags, reserved, width, height; 49 rows), ISO-BMFF `ftyp` (size, major brand, minor; 30 rows) and the first ZIP local file header (version, flags, method, sizes, name/extra length; 50 rows). Each gated on its own magic. Selection share unmeasured; ISO-BMFF `tkhd` not covered (variable depth).
- **Walker covering-array operators** (`core/mutations/covering_array_walk.py`): eight more operators for fields at data-dependent offsets, found by a bounded box/chunk/record walk: `covering_array_isobmff_tkhd` (moov/trak/tkhd, v0 and v1 layouts; works without `ftyp`), `covering_array_wav` (fmt fields, fmt/data/riff sizes), `covering_array_avi` (LIST hdrl/avih), `covering_array_webp_vp8` (lossy frame tag, start code, width/height; also behind a `VP8X` chunk), `covering_array_webp_vp8l` (signature + packed size word), `covering_array_zip_eocd`, `covering_array_zip_cd` (random central-directory entry) and `covering_array_zip_entry` (local header of entry 1 or later). An input missing any field declines, so each costs ~0.2-0.9 us on other formats. Selection share on real targets unmeasured.
- **Fair-queue schedulers** (`core/fair_queue.py`): `SmoothWRR` (nginx smooth weighted round robin), `DeficitRR` (carries unspent credit, bounded per pick) and `WeightedFairQueue` (SCFQ virtual time; idle flows re-enter at the clock, no banked credit). Garbage weights/costs are excluded or neutral, never a hang or a raise.
  - `--target-schedule wrr|wfq`: deterministic weighted round robin, or wall-time fair queuing, on 1/edges. WFQ charges the time between selects to the target that ran.
  - `--seed-drr-scheduler` (`core/schedulers/seed_drr.py`): seed-arena arm `seed_drr`, equal share of target time per seed from the cost ledger, favored seeds 2x. Identical to `--seed-round-robin-scheduler` when exec cost is flat. Enabled by `--hail-mary`. No paired benchmark yet.
- **Failure-inducing combination isolation** (`core/failure_inducing.py`): given a failing parameter row and an oracle, finds the minimal set of parameter values that cause the failure (FIC-style, ~k probes, memoized, budget-capped, optional sufficiency check). PNG IHDR adapter `isolate_png_ihdr_failure` and `root_cause --isolate-png-ihdr`, which adds the responsible IHDR fields to the report. Tested against mocked oracles only.
- **Generic field adapter** (`core/field_spec.py`, `root_cause --isolate-fields SPEC`): declare fixed-offset integer fields (`NAME@OFFSET:SIZE[be|le][=V|V...]`) for any format; boundary-value domains by width, plus the baseline's value at each offset, feed `failure_inducing.isolate`. Result under `custom_field_schema`. Live-tested against `targets/test_target.c`.
- **`--isolate-crash-fields` (in `--hail-mary`)**: for each novel crash, FIC-replay the target (<= 64 execs, standalone subprocess; stdin or file mode) over the fields `core/field_map` recognises (PNG, gzip, ...) and record the fields the crash needs as `failure_schema` in the crash `.json`/`.txt` sidecar (`services/crash_isolate.py`). In-process targets are replayed through a private subprocess-loader runner (coverage-free, own process), and the reference failure is re-measured on that backend. Live-tested: the fuzzer found a synthetic PNG 16-bit/palette crash and isolated `bit_depth=16 & color_type=3`.

- **`core/combinadic.py`**: Lehmer/combinadic rank and unrank for m-permutations and m-combinations (lexicographic, big-int safe), plus uniform without-replacement sampling in O(count) memory. Not wired into a mutator: m>2 swap yield is still unmeasured.
- **Covering-array constraints and t=3**: `covering_array.generate/verify_coverage/missing_tuples/required_tuple_count` take `forbidden=[{param: value}, ...]` (Moser-Tardos repair; one-parameter bans shrink domains); t=3 covered by tests.
- **`covering_array_gzip`** operator (`core/mutations/covering_array_gzip.py`): pairwise sweep of the RFC 1952 header fields (CM, FLG, MTIME, XFL, OS); available only on gzip magic. Selection share on a real gzip target unmeasured.
- **`tools/lib/factorial_design.py`**: Plackett-Burman screening designs (`design_matrix`, `fold_over`, `main_effects`, `screen`) for ranking hyperparameters in 12-16 runs instead of a grid.
- **`core/group_testing.py`** + `tools/lib/bench_group_testing.py`: non-adaptive pooled which-items-matter inference (COMP/DD, exact for any d) and a binary-splitting baseline. Not wired into `tmin`/colorizer (see handover section 6.5 result).
- **`--second-order-blend W`** (default 0 = off): second-order operator chain `P(next | prev2, prev)` in `MonteCarloScheduler` (`core/op_chain2.py`, sparse, capped at 4096 contexts), backing off to `--pairwise-blend` on unseen contexts. Synthetic A/B only; real-target A/B not run.

### Changed

- **Deterministic stage: arith ±1..35 and 16/32-bit passes** (`services/operators.py::_deterministic_mutation_stream`): arith deltas were powers of two (half repeated a bitflip, none hit small length offsets). Now AFL's schedule minus flip 2/4/16/32: arith 8/16/32 ±1..`ARITH_MAX` and interesting 8/16/32, LE and BE, with AFL dedup — the stream holds no duplicate or seed copy. Upper-bound cost 485 mutants/byte (was 33), so a capped stage covers fewer bytes per run.

- **`--consolidated` → `--consolidated-v1`** (`op_consolidated.py` → `op_consolidated_v1.py`, `ConsolidatedScheduler` → `ConsolidatedV1Scheduler`, strategy `consolidated` → `consolidated_v1`, stats keys `consolidated_v1_*`). `--consolidated` kept as an alias. Elo ratings saved under `consolidated` do not carry over.

### Documentation

- **Combinatorics gap analysis** (`docs/handover/handover_combinatorics_permutations_2026-09-02.md` section 6): ranked remaining candidates (FIC-style isolation over covering-array rows, covering-array extensions, orthogonal designs, rank/unrank, group testing) and what to skip. Docs only.

### Fixed

- **`BloomFilter` scaling and API consistency** (`core/bloom.py`):
  - Tight `error_rate` values are now honoured. When `k * log2(m)` exceeds the 256-bit digest,
    positions come from Kirsch-Mitzenmacher double hashing (`h1 + i*h2`, `h2` odd) instead of
    clamping *k* (which made 1M@1e-6 realise 1.29e-6 and 2M@1e-9 realise 7.7e-9). Configs that fit
    in one digest keep their exact historic slice positions. The exec-dedup filter (500k@1e-3) now
    uses the full k=12 (was clamped to 11). `digest_limited` now means "double hashing in use".
  - Constructor validates arguments: `capacity >= 1`, `0 < error_rate < 1` (was a bare
    `math domain error`, or silent nonsense for `error_rate >= 1` / `capacity <= 0`).
  - `add_bytes` now deduplicates without `init_fuzzy()` (it used to return False forever), hashes
    the raw bytes so it shares a keyspace with `update_bytes` (was the hex string), skips
    different-length keys before calling `hamming_distance` instead of catching `ValueError`
    (mixed-length fuzzy add 573 us -> 30 us), auto-creates the recent-keys buffer, and `clear()`
    drops it.
  - `load_factor` uses `int.bit_count()` on the whole array: 36 ms -> 1.4 ms at 8M bits.
  - New introspection: `expected_fpr`, `over_capacity`, `memory_bytes`; docstring documents the
    power-of-two rounding trade-off (up to 2x memory, realised rate never worse than requested)
    and that overfilling degrades to "always maybe" without false negatives. The corpus filter
    intentionally gets no reset: `adapters/filesystem.py` treats a bloom miss as "new", so
    forgetting keys would cause duplicate saves.
  - Tests: `tests/test_bloom_scaling.py`; `tests/test_bloom_exec_dedup.py` digest-budget tests
    updated for double hashing.

- **`CuckooFilter` load scaling** (`core/cuckoo.py`):
  - Bucket count is now sized against `MAX_LOAD = 0.90` (was `capacity // bucket_size` rounded up
    to a power of two, which put capacities like 500_000 and every power of two at 0.95-1.00 load,
    past the ~0.96 kick-failure cliff; 18.7k failed adds at capacity 1_048_576).
  - A failed `add()` is now transactional: the kick chain is journalled and rolled back, so a
    rejected insert no longer drops an already-stored fingerprint (previously ~17.7k false
    negatives in that run). New `n_failed` counter; `update_bytes(reset_on_full=True)` starts a new
    generation when an add fails instead of silently not tracking the key.
  - Kicking uses a private `random.Random` (`rng_seed`), no longer consuming the global stream
    that `--seed` makes reproducible.
  - Default `fingerprint_size` 8 -> 16: realised FPR ~3% -> ~1e-4 (the bloom exec backend is 1e-3),
    making the `--exec-dedup-backend cuckoo` help text true. `expected_fpr` property added.
    Trade-off: exec-dedup at capacity 500_000 uses ~45 MB (was ~13 MB) because of the larger table.
  - Fingerprint mapping no longer folds 0 onto 1 (P(fp=1) was 2x uniform).
  - One item digest per operation instead of two, plus a memoised alt-index hash: `contains`
    3.7 us -> 1.6 us, `add` 4-6 us -> ~3 us.
  - Tests: `tests/test_cuckoo_load_scaling.py`.

- **`entropy_kl` seed scores tracked seed length.** Plug-in KL is biased upward by ~(K-1)/(2n)
  nats, so short seeds out-scored long seeds that truly diverged (Spearman(score, length) = -0.99
  on single-distribution corpora; seeds <= 64 B drew 2.25x their share of selection weight).
  `scores()` is now the KL's excess over the exact length-dependent null in null standard
  deviations (capped at 8); `raw_scores()` keeps the old number. Cost: the pick after a corpus
  admission is ~13 ms instead of ~1 ms.

### Added

- **Position-arena `effector`, `token`, `chunk`, `changed`, `rare_mask` arms** (`--pos-effector`,
  `--pos-token`, `--pos-chunk`, `--pos-changed`, `--pos-rare-mask`; implied by `--position-arena` and
  `--hail-mary`). `effector`: byteflip-LIVE bytes, kept after the deterministic queue drains.
  `token`: dictionary-token occurrences. `chunk`: container chunk headers from the format parsers.
  `changed`: pooled group testing on trace movement. `rare_mask`: FairFuzz branch mask on the seed's
  rarest edge. New helpers: `OperatorEngine.effector_live`, `wfc_chunks.detect_chunks`,
  `ShmCoverage.has_edge`. Unmeasured.
- **Position-arena `boundary` arm** (`--pos-boundary`, implied by `--position-arena` and
  `--hail-mary`): a content-only prior that proposes field boundaries. Each gap between two bytes
  scores +1 for a byte-class change, +1 for the byte after a delimiter (not inside a delimiter
  run), up to +1 for the entropy step between the 16-byte windows either side, +0.5 at the edge of
  a run of >= 4 equal bytes and +0.25 at 4-byte alignment; the 256 best per seed are kept and one is
  drawn in proportion to its score with a jitter of -1/0/+1. Sites past a shrunken buffer are
  dropped, not clamped. Only the first 64 KiB is scored (the unscored tail of a longer seed gets its
  share of uniform draws); 15% of draws decline to uniform. Stateless (`record` is a no-op), the
  per-seed table is an LRU of 256 derived entries and is not persisted. Off-policy extra, so
  `--pos-arena-arms uniform,boundary` and the new `pos-arena-boundary` bench arm isolate it.
  Reuses `_bytecls.py`. `fractal_voronoi.py`'s `_is_boundary` is a hash-driven partition of the
  index space, not a content detector, so nothing was reusable from it. Unmeasured (arena-only).

- **`--pos-arena-arms ARM[,ARM...]`**: restrict `--position-arena` to a named subset of arms
  (uniform is always kept; hyphens accepted; unknown names are a usage error). A dropped arm is
  neither proposed from nor credited off-policy, plays no Elo matches, and is left out of the
  startup banner and the pos-canary inspection. Makes a single arm A/B-able inside the arena.
  New bench arms `pos-arena-uniform` (control), `pos-arena-<arm>` for burn-front, kl-ducb,
  fractal, context, levy, round-robin and fibonacci, and `pos-arena-all`
  (`tools/lib/bench_paired.py`). Unmeasured.

- **Position-arena `levy` arm** (`--pos-levy`, implied by `--position-arena` and `--hail-mary`):
  keeps one anchor per seed (the offset of its last gain) and proposes the anchor plus a
  heavy-tailed Lomax step (`floor(1/u - 1)`, so half the draws hit the anchor byte, one in six a
  byte away, `P(step >= k) = 1/(k+1)`), reflected at the buffer edges; 5% uniform sparks. A run of
  32 consecutive misses on the seed drops the anchor and the arm declines until the next gain.
  Off-policy credited every round, LRU-bounded (256 seeds), persisted for `--resume`. Unmeasured
  (arena-only).

- **Position-arena `context` arm** (`--pos-context`, implied by `--position-arena` and
  `--hail-mary`): learns which byte contexts (byte class, previous class, position decile; 560
  cells) precede coverage gains, pooled across all seeds so a new seed starts warm. Draws 16
  uniform offsets and picks one by clamped rate ratio (`[0.25, 4]`); declines below 200 credited
  offsets. Off-policy credited every round, persisted for `--resume`. Shares `_bytecls.py` with the
  future `boundary` arm. Unmeasured (arena-only).

- **Position-arena `lineage` arm** (`--pos-lineage`, implied by `--position-arena` and
  `--hail-mary`): proposes offsets near the mutation sites that produced a seed
  (`seed_meta[...]["parent_sites"]`, delocalised operators' sites dropped when `parent_ops` is
  aligned) with two-sided geometric jitter (mean 8 bytes), reflected at the buffer edges, as a
  cold-start prior for the seed's descendants. Passive, no persisted state; joins the pool only
  while `--lineage` is on, the only mode that records the sites. Unmeasured (arena-only).

- **Position-arena `cmplog` arm** (`--pos-cmplog`, implied by `--position-arena` and
  `--hail-mary`): proposes redqueen offsets and Weizz-flagged spans (length, magic, checksum,
  input-to-state) as landing sites for every operator. Passive, no persisted state; joins the
  pool only while cmplog is live. Unmeasured (arena-only, like `kl_ducb`/`fractal`).

- **Bach spectral KL estimator** (`core/spectral_kl.py`, `EntropyKLSeedStrategy.spectral_scores()`,
  `miller_madow_scores()`): closed-form lower bound on KL via one generalized eigendecomposition,
  measured as a baseline next to the calibrated `entropy_kl` score (AUC 0.83 vs 0.97; not wired
  into selection). `calibrated_spectral_scores()` applies the same null calibration to it
  (Spearman with seed length -0.99 -> -0.04; AUC 0.83 -> 0.94, still below the calibrated
  plug-in's 0.97).
- **Spectral score row cache** (`EntropyKLSeedStrategy.spectral_scores()`): rows are cached per pool
  version, so a repeat call costs ~0.5 ms instead of ~230 ms at 2000 seeds; a corpus admission or
  eviction still recomputes the batch (~250 ms, dominated by the pool-dependent `eigh`).
- **`entropy_zscore` opt-in length calibration** (`EntropyZScoreSeedStrategy(calibrate_length=True)`,
  `EntropyLengthNull`): adds back the exact small-sample entropy bias and standardises by the null
  spread; seeds <= 64 B go from 0.62x to 0.98x of their fair weight share on synthetic
  single-distribution corpora. Default off, no CLI flag.


- **SanitizerCoverage modes**: shim callbacks for `inline-8bit-counters`, `inline-bool-flag`,
  `pc-table`, `trace-loads`/`trace-stores` (previously failed to link). Counters/flags fold into
  the edge map; loads/stores of globals become data-flow features. ELF helpers recognise
  `__sancov_bools`. `tools/build_targets.sh --sancov=MODES` selects them (validated;
  `verify_sancov` accepts counter/bool sections).
- **Minimax Phases 2-5 wired** (were dead code): `fuzz --op-minimax`, `--wall-order`,
  `--minimax-select`; `minimize --minimax-robust`; `bench_paired.py analyse --risk-matrix`
  prints the minimax-robust arm. Bench arms `elo-op-minimax`, `wall-order`, `minimax-select`.
  `--hail-mary` enables the three fuzz flags.
  Fixed on the way: `select_op_minimax` root searched the first 4 ops in list order and
  scored by posterior mean (no exploration); `_minimax_pick` scored seed size, not unique
  loss; `minimax_robust_pruning` compared seed count to edge count; the risk matrix took
  the worst seed (≈1.0 for every arm), read missing data as zero regret, and dropped the
  baseline arm.

- **Docker `ffmpeg` stage**: `docker build --target ffmpeg` bakes vendored FFmpeg and
  `ffmpeg_read_nosan.so`; `docker run -v DIR:/out` runs a resumable campaign. Image now
  installs compiler-rt (`libclang-rt-dev`), without which every sanitizer link failed.

- **`CorpusFlux.z_score()` / `is_significant_drift()`** (`core/analyzers/analyzer_corpus_flux.py`):
  standardizes the existing net/gross flux counts as `Z_n = net / sqrt(gross)`
  (CLT normal approximation, treating each admission/eviction as an i.i.d.
  +-1 step under a null of undirected churn), so a nonzero `turnover` can be
  flagged as a real directional trend versus noise from a handful of events.
  Surfaced in the `flux:` stats line as `z=<value>[*]` (`*` marks
  `|z| >= 1.96`).

- **`--no-calibration`**: skips `_calibrate_seed_baselines` (saves its startup time and RSS).

- **Heap trim per status line** (`adapters/libc_mem.py`): `print_stats()` runs glibc
  `malloc_trim(0)` each status line and shows the RSS released (`| trim: 512KB`).

- **Position schedulers and their Elo arena** (`core/schedulers/pos_base.py`,
  `pos_burn_front.py`, `services/position_arena.py`): position selection is
  now a formal third scheduling axis with a `propose`/`record` contract.
  `--position-arena` (needs `--elo`) puts uniform, sensitivity, TE, phase, MI,
  crash-MI, region and burn-front in one Elo tournament under `pos_` keys;
  `--burn-front` adds a Gaussian-conduction/fuel-burn proposer over byte
  offsets. Both off by default; `--position-arena` implies `--burn-front`, and
  `--hail-mary` enables both.
  `Arena`/`strategy_arena()` now partition the Elo keyspace (stats, report,
  canary floors); `pos_` keys previously would have fallen into the operator
  arena.

- **Crash-cluster chaining diagnostic** (`core/crash_metadata.py::detect_chained_clusters`):
  read-only check over `cluster_crashes`'s output that flags clusters
  single-linkage likely chained together (A~B and B~C both clear the
  clustering threshold, but A~C does not clear a looser core threshold).
  Does not alter clustering. Wired into `--report`'s Crash Signatures
  section, which now annotates flagged clusters `[CHAINED -- min pairwise
  similarity X.XX, verify this is one bug]`. Tunable via
  `configure_crash_cluster(core_threshold=...)` /
  `FUZZER_CRASH_CLUSTER_CORE_THRESHOLD` (default 0.5) and
  `FUZZER_CRASH_CLUSTER_DIAG_MAX_SIZE` (default 500, caps the O(k^2)
  all-pairs scan per cluster).
- **`--continuum-reward`** (`core/analyzers/analyzer_navier_stokes.py::frontier_weight`,
  `services/fuzzer.py::Fuzzer._continuum_reward_shape`): scales every scheduler's
  shared operator reward by the mean continuum pressure of the edges co-hit
  alongside a discovery — a round that opens unvisited territory pays close to
  1, one that fills a gap between well-owned edges pays close to 0. `--continuum-
  reward-floor` clamps the factor from below, same contract as
  `--shaped-reward-floor`. Off by default, out of `--hail-mary` (rescales the
  reward every strategy reads, same structural exclusion as `--shaped-reward`);
  independent of `--continuum` (which re-ranks invasion operators, not the
  reward) and of `--shaped-reward`/`--op-credit` (which price duplication, not
  location) — the two factors compose multiplicatively. Registered as bench arm
  `elo-continuum-reward` against baseline `elo`; paired A/B on fuzzgoat (12
  seeds, 2k execs) came back 4W/8L, median Δ -3.5 edges, McNemar p=0.388 — not
  resolved at this cell count, point estimate a loss. See
  `docs/learnings/2026-09-22-continuum-reward-ab-result.md`.

- **Math-port plan P1–P4** (`docs/handover/handover_math_port_plan_2026-09-21.md`):
  - **`montgomery_mutate`** (`core/mutations/montgomery.py`) — structure-aware
    REDC/Barrett constant injector gated on the secp256k1 field prime or
    curve order appearing as a BE 32-byte literal; registered in the
    `format` band with sniffer + `_op_montgomery_mutate` handler.
  - **Shared KS p-value helpers** (`core/ks_pvalue.py`) — two-sample
    asymptotic, one-sample asymptotic (Stephens), and Marsaglia exact CDF;
    `edge_tracker` / `randomness` re-export without behaviour change.

- **`wfc_reorder_learned` rolled out to ogg, flv, nal, asf, mpegts and zip** (`core/wfc_chunks.py`), joining isobmff/riff/webp/gif. Fixed three defects in the shared reorder core found on the way: `violate` mode indexed one cell past the grid when nothing was pinned last (swallowed by `mutate`, so a fraction of violate calls silently declined) and overwrote the pinned last cell when something was; chunks a collapse under-placed were appended after the pinned-last chunk; and strict mode's "never emits an unobserved adjacency" was only ever tested on a re-parsed output, which re-segments positional formats such as GIF.

- **Crash field map and baseline in crash sidecars** (`core/field_map.py`, `services/crash_explain.py`). A novel crash's `.txt`/`.json` now name the fields of the crashing input (PNG, gzip, ZIP, RIFF) and mark which changed against the parent seed it was mutated from, falling back to a hash-rehydrated parent, then the nearest corpus seed. Static only: nothing executes the target, and `changed` does not claim causation.

- **Wired the RO/RD temporal-orientation analyzers** (`core/occupation.py`,
  `core/ro_rd.py`, `core/causal_sector.py`) into `analyzer_registry`, record
  hooks, CLI, and reporting, per `docs/handover/handover_RoRd.md` Phases
  A/B/C1/E. Both new analyzers default off and never construct outside
  `REGISTRY.wire_all`, matching the `transfer_entropy` pattern.

  - **`--occupation`** (`Fuzzer(occupation=...)`) — after each new-coverage
    exec, folds `hit_counts` into `OccupationMeasure` via
    `LongitudinalRarity.observe`, exposing support size / entropy / history
    count in the live stats supplementary line.
  - **`--causal-sector`** (`Fuzzer(causal_sector=...)`) — soft-requires
    `--transfer-entropy` (registered directly after it in
    `analyzer_registry.py` so `f._te` exists first). Every 100 samples,
    `StatsReporter.update_causal_sector()` feeds `CausalSectorGraph.observe_flow`
    via a new adapter, `services/te_position.py::edge_sets_to_flow`, which
    reimplements the top-k/binary-series pairwise-TE logic directly on the
    edge-id `set`s already stored in `Fuzzer._te_edge_history` (avoids
    materializing dense bitmaps for `TransferEntropy.edge_to_edge_flow`).
    Reports sector node/edge counts and stability.
  - **RO/RD classification (metadata only)** — `classify_operator_name`
    tags each attributed operator edge as `ro`/`rd`/`neutral` into
    `Fuzzer._ro_rd_edge_counts`, reported alongside occupation/causal-sector
    stats. Classification never influences scheduling or selection (Phase
    C2 lineage-reverse wiring and C3 soft RO gating remain deferred, as does
    the optional Phase D seed_quality scoring — see the handover doc's
    updated acceptance checklist and decision ledger).
  - Both flags added to `_HAIL_MARY_FLAGS` in `cli/commands.py` and to the
    `--features` "Analysis" group summary.

- **Ported `CuckooFilter`, `F0Estimator` (CVM), and `Feistel` from AIscripts** in
  `src/fuzzer_tool/core/{cuckoo,cvm,feistel}.py`. Three statistical primitives
  cleaned and dropped into the core layer:

  - **`CuckooFilter`** (`core/cuckoo.py`) — a classic cuckoo hash filter with
    `add`/`contains`/`query`/`remove`/`update`/`clear`/`load_factor`, plus a
    `update_bytes(key, reset_on_full=False)` hot path mirroring
    `BloomFilter.update_bytes` so it can stand in for the bloom as an
    exec-dedup backend.  Supports deletions, which the bloom does not.
  - **`F0Estimator`** (`core/cvm.py`) — a streaming distinct-elements
    estimator (arXiv:2301.10191) with `update()`/`estimate()`/`clear()`/
    `size`, an (eps, delta) guarantee, and a `None` (perp) return when the
    down-sample cannot recover.  Feeds the edge-ID stream in
    `EdgeTracker.record_edges()` when `enable_f0=True`.
  - **`feistel_scramble`** (`core/feistel.py`) — a keyed bijective block
    transform, registered as a regularity-band mutation operator.

  `tests/test_cuckoo.py`: 23 tests covering add/query/remove/update/clear,
  load factor, parameter validation, cuckoo kicking, alt-index consistency,
  `n_added`, and the `update_bytes` generational reset.
  `tests/test_cvm.py`: 17 tests covering construction validation, the
  update/estimate contract, `clear`, down-sampling (including the perp
  return), and an (eps, delta) property test over 200 seeded runs.

- **`--exec-dedup-backend {bloom,cuckoo}`** in `src/fuzzer_tool/cli/commands.py`
  and `exec_dedup_backend` on `Fuzzer` (`services/fuzzer.py`).  The exec-dedup
  gate (`_dedup_mutate`) now picks its structure at construction time rather
  than hard-coding `BloomFilter`; the default is unchanged (`"bloom"`), so
  every existing campaign is byte-for-byte identical.  The Cuckoo backend is
  opt-in and exposes the same `update_bytes(key, reset_on_full=True)` contract
  the method already drives.  `tests/test_bloom_exec_dedup.py` gains
  `TestCuckooDedupBackend` (6 tests) driving the same `_StubFuzzer` against
  both structures.

- **Streaming F0 cardinality signal in `EdgeTracker`** (`core/edge_tracker.py`).
  Opt-in via `enable_f0=True`; when on, `record_edges()` feeds the edge-ID
  stream into an `F0Estimator` and three new methods are exposed:
  `estimate_distinct_edges_f0()`, `f0_calibration()` (estimate vs exact
  count, for tuning eps/delta on a real corpus), and `f0_plateau()` — a
  saturation flag that is a distinct subcritical signal from the stall
  window.  The exact count (`get_cumulative_edge_count()`) is always
  authoritative; the F0 estimate is a memory-bounded approximate sibling.
  `tests/test_edge_tracker.py` gains `TestF0Cardinality` (6 tests).

- **F0 plateau threaded into `CoverageRegime._classify`**
  (`core/coverage_regime.py`).  `observe()` accepts an optional
  `f0_plateau` flag; when True and no earlier branch fired, the regime is
  `SUBCRITICAL` with reason `"cardinality plateau (F0 estimate saturated)"`.
  The branch sits after the discovery-rate collapse check and does not
  depend on the stall window.  `None` (no estimator wired) is inert, so
  callers without an F0 tracker are unaffected.  `services/fuzzer.py` feeds
  `self._edge_tracker.f0_plateau()` into `observe()`; `tests/test_coverage_regime.py`
  gains 3 plateau tests.

- **F0-derived weight fed into `BayesianSeedQuality.record_outcome`**
  (`services/fuzzer.py`).  The `weight` parameter is the documented
  injection point for discovery rarity; when the F0 estimator is wired the
  weight becomes `observed / f0`, bounded in (0, 1] — near 1 when the
  estimate is saturated (each remaining discovery is rare), near 0 when
  lots is undiscovered (discoveries are common).  It never inflates a
  posterior beyond the default; it only ever re-weights.  `tests/test_seed_quality.py`
  gains `TestF0DerivedWeight` (3 tests).

### Fixed

- **`fractal_voronoi` ran without sub-operators and ignored `rng`**: the registered
  instance had no `cell_ops`, so it always XOR-fell-back, and output was a pure
  function of the input, so a re-picked seed replayed one mutant. Registration now
  passes six single-byte bijections (`DEFAULT_CELL_OPS`); each call draws one salt
  from `rng` and mixes it into every choice. `rng=None` keeps the legacy output.

- **`--secretary` no longer reweights seeds or triggers minimization**: its stop rule
  fires on a `1/t` discovery-rate envelope (rank capped at 20 vs threshold `n/e`), so a
  seed was cut 100x after 20 observations and never recovered; `--elo all` enabled it.
  Now display-only, as `SecretaryStopping` already documented (P2-4).
- **`edge_diagnostic.py op-caches`**: reads the fractal-voronoi / perlin caches from the
  registered mutator instances; the module globals it read were moved in `6b3b7c3b`.

- **`--resume` refused on Katz-capable targets**: `load_state` ran before the Katz
  channel was built, so the `node_channel` contract always mismatched.
- **`vendor_ffmpeg.sh` masked configure/make failures** (`pipefail`).

- **Unbounded fuzz-loop growth** (`core/analyzers/analyzer_prng_state_learner.py`, `core/cmplog.py`):
  `_run_history` capped inputs but not their site records (~1.9 MB/input on ffmpeg); now a total budget,
  current input never evicted. `hash_candidates` outlived pair eviction; now pruned with its pair. ffmpeg
  non-ASAN, 3.5k execs: RSS 2066 -> 1836 MB and flat, peak 2562 -> 2096 MB, exec speed unchanged.

- **Position-canary misreports** (`services/fuzzer.py`): the uniform-floor check no longer flags
  `pos_canary` (built to lose) as needing inspection on every `--position-arena` run, and the banner lists
  "canary" only when the arena fields it (`--position-arena` with `--elo`).

- **Katz horizon recompute held Python lists for every ICFG node** (`core/horizon.py`, `core/schedulers/seed_katz.py`):
  adjacency, shortcut walk, SCC and DAG depth run on CSR arrays; Tarjan only on nodes that can be on a cycle;
  `u_nodes`/`u_icfg_index` packed, `node_index` built on first use. One recompute on ffmpeg's ICFG:
  2.67M nodes 34.8 s / 1923 MB -> 12.4 s / 300 MB; 833k nodes 13.5 s / 550 MB -> 6.8 s / 68 MB. Output identical.

- **Katz channel kept ~1.9 GB of build-only state** (`core/icfg.py`, `core/cfg.py`, `services/katz_channel.py`):
  CFGs and `TargetDistance` are dropped after use, `node_addrs` is `array('Q')` + bisect (no `node_index` dict),
  `BasicBlock` is slotted with a shared empty `callees`, and ICFG assembly uses packed arrays. ffmpeg, retained
  2112 -> 217 MB, build peak 2525 -> 1613 MB, output byte-identical. `ASAN_OPTIONS` default gains
  `allocator_release_to_os_interval_ms=1000` (ASAN never released freed memory; no exec/s cost measured).

- **Seed calibration duplicated every seed's edge set** (`services/fuzzer.py`): `_calibrate_seed_baselines`
  passed `target_name`, filling `seed_target_edges`, which only multi-target mode reads and calibration
  skips. ffmpeg_read_asan.so, 480 seeds: calibration RSS growth 465 -> 336 MB.

- **Exec-time anomaly threshold leaked and slowed every exec** (`core/analyzers/analyzer_exec_time_anomaly.py`):
  all exec times were kept (32 B/exec) and median-sorted each exec (1.1 ms at 10k execs, 235 ms at 1M).
  Now an exact median over the last 4096. fuzzgoat, 26k execs: 172 s -> 125 s.

- **SHM segments outlived their `Fuzzer`** (`adapters/shm.py`): `atexit.register(self.cleanup)`
  pinned `ShmCoverage`, `DistanceTableShm` and `NodeBitmapShm`; each dropped `Fuzzer` kept 3
  segments attached until exit. Exit hooks now hold weak refs; the latter two gain `__del__`.
- **Minimax estimator and algorithm for fuzzer enhancement**
  (`src/fuzzer_tool/core/schedulers/mcts.py`,
  `src/fuzzer_tool/core/schedulers/monte_carlo.py`,
  `src/fuzzer_tool/core/cond_stmt.py`,
  `src/fuzzer_tool/core/smt_solver.py`,
  `src/fuzzer_tool/core/elo.py`,
  `src/fuzzer_tool/core/rate_distortion.py`,
  `src/fuzzer_tool/services/corpus_manager.py`,
  `src/fuzzer_tool/services/seed_picker.py`,
  `tools/bench_paired.py`).
  Five-phase implementation of minimax, alpha-beta pruning, and adversarial
  search applied to fuzzer scheduling:
  - **Phase 1 (P0):** `AlphaBetaMCTSSeedScheduler` — alpha-beta minimax
    over the lineage tree, replacing UCT descent for seed selection.
  - **Phase 2 (P1):** Minimax-robust scheduler selection — `EloTracker`
    extended with a risk matrix and `select_minimax_scheduler()` for
    worst-case-optimal scheduler choice. `bench_paired.py --risk-matrix`
    outputs the risk matrix from benchmark sweeps.
  - **Phase 3 (P1):** Comparison-wall solving as a minimax game —
    `solve_comparison_wall_minimax()` in `cond_stmt.py` with alpha-beta
    pruning; `Z3Solver.solve_comparison_wall()` in `smt_solver.py`.
  - **Phase 4 (P2):** Adversarial operator sequencing —
    `MonteCarloScheduler.select_op_minimax()` models operator selection as
    a two-player game with multi-ply lookahead.
  - **Phase 5 (P2):** Minimax-robust corpus admission —
    `RateDistortionCorpus.minimax_robust_corpus_admission()` and
    `minimax_robust_pruning()` minimize maximum coverage loss;
    `CorpusManager.minimax_robust_admission()` integration.

  See `docs/handover/handover_minimax_implementation_2026-09-01.md` for
  full documentation.

- **`invasion_select()` in `src/fuzzer_tool/services/seed_picker.py`**
  (percolation handover Module 4). Greedy, no-backtracking operator
  selection: picks the operator with the lowest resistance (inverse
  observed success rate, from any scheduler's `bandit_stats()`). Untried
  operators get resistance 0 (optimistic exploration, matching the UCB
  schedulers' posture) so they're tried before being written off. Returns
  `None` — signalling "stuck, reseed or switch strategy" — when every
  operator's resistance is at or above `INVASION_STUCK_THRESHOLD`, or when
  an explicit (non-`None`) `frontier_edges` collection is empty.

  `tests/test_invasion_select.py`: 11 tests covering selection,
  exploration-over-low-success-rate, deterministic tie-break, the stuck
  threshold, and adversarial all-zero-success cases.

  Wired into the Elo meta-scheduler as of the entry below.
- **Invasion percolation wired into the Elo meta-scheduler
  (`services/fuzzer.py`, `services/operators.py`, `cli/commands.py`).**
  `--invasion` (also enabled by `--elo all` and `--hail-mary`) adds
  `"invasion"` as a candidate on the Elo ballot, alongside `bandit`, `mopt`,
  `exp3`, etc. Requires `--mc-bandit` (invasion reads `f.mc.bandit_stats()`
  as its resistance signal rather than tracking its own arm state) — a
  warning is logged if enabled without it, and `select_op()`'s dispatch
  branch filters `bandit_stats()` down to the current call's candidate
  operators before selecting, since the unfiltered dict covers every
  registered arm and could otherwise return an operator outside the
  candidate set. Falls back to the random terminal when `invasion_select`
  reports "stuck". Deliberately has no fallback-chain branch outside Elo —
  the same `f.mc`/`mc_bandit` condition is already covered earlier in that
  chain by the plain `bandit` branch, so a second branch there would be
  dead code (the exact failure mode `test_regression_cmaes_elo_ballot.py`
  documents for cmaes). Also added to the opponent ballot
  `record_strategy_match` iterates over (`all_strategies`) — omitting it
  there is the same cmaes bug in a different spot, where a strategy's
  Elo rating only moves on the exec it wins and never on the execs it
  loses.

  `tests/test_invasion_elo_integration.py`: 7 tests — ballot inclusion,
  ballot absence without `mc_bandit`, candidate-set filtering, stuck
  fallback, no-Elo unreachability, and opponent-ballot inclusion.
- **`src/fuzzer_tool/core/target_difficulty.py` (percolation handover Module
  3, revised per Diskin–Easo–Radhakrishnan–Sudakov–Tassion, "Supercritical
  sharpness of percolation," arXiv:2603.03257).** Static pre-fuzz difficulty
  estimation via the isoperimetric function Φ(n) = min{|∂S| : S ⊂ V,
  n ≤ |S| < ∞} over a target's CFG, approximated by a greedy boundary-growth
  heuristic with multiple restarts (`estimate_isoperimetric_profile`).
  Accepts either an `InterproceduralCFG` (`core/icfg.py`) or a plain
  adjacency dict for testing. `estimate_percolation_threshold` kept as a
  cheap degree-only fallback for targets where a full profile isn't
  affordable. `estimate_growth_curve` Euler-integrates the reachable-cluster
  growth curve from a Φ profile (Theorem 3 of the same paper).

  Each restart grows once to the largest requested size and keeps a
  suffix-min of the boundary sequence, since a witness set of size k is also
  a valid witness for any n ≤ k — this is what keeps the returned profile
  non-decreasing in n (an independent per-size probe can otherwise report a
  smaller boundary at a larger n than at a smaller one, since the two sizes
  can take different greedy paths from the same seed).

  `tests/test_target_difficulty.py`: 17 tests including chokepoint,
  monotonicity, restart-improvement, and adversarial (non-positive sizes,
  negative step count) cases.

### Fixed
- **`os.environ` writes were never restored, leaking state across runs in
  the same process.** Bug report 2026-08-21 HIGH #10. `run()` only ever
  undid the cmplog shim's own `LD_PRELOAD` edit (`self._cmplog.restore_env()`)
  — `__AFL_DIST_SHM_ID`, `__AFL_SHM_ID`, `AFL_MAP_SIZE`, the ASAN `LD_PRELOAD`
  injection, and `UBSAN_OPTIONS` were all written directly into the process
  environment and never put back. That leaked into whatever ran next in the
  same process: the next target in a multi-target session, a caller
  embedding `Fuzzer` as a library, or the next test in a pytest run. Added a
  process-wide snapshot taken once in `__init__` (before any of the above
  can mutate it) and a restore that runs both at the natural end of `run()`
  and via `atexit` as a safety net for crashes/SIGTERM/SIGINT. Regression
  tests in `tests/test_regression_environ_restore.py`.
- **Findings #12 and #13 (2026-08-21 bug report) fixed and pruned from
  `docs/bugreport_2026-08-21_merged.md`** — multi-target mode reading edges
  from the wrong SHM segment, and `--inprocess-direct` freezing permanently
  on the first wild-pointer crash. See `a927e62` and `ffc4437` /
  `ca9fdd0`.
- **`RandPool.sample()` raised `TypeError` on a `range` population.** The
  dispatch was `isinstance(population, list | tuple | bytes)`, so a `range`
  missed the sequence branch, fell through to the int branch, and died on
  `k > population` comparing an int to a range. `rng.sample(range(n), k)` is
  the idiomatic `random.sample` call and roughly a dozen structure-aware
  mutators use it (`asf.py`, `riff.py`, `mp3.py`, `adts.py`, …). It only
  fires when the pooled RNG is active rather than stdlib `random`, so it
  presented as a seed-dependent flake in `test_mutate_includes_splice`
  rather than as what it is: an exception raised mid-campaign from an
  ordinary call. `bytearray` was missing from the same tuple and is added
  with it.
- **`DEFAULT_CC` swallowed the gcc-fallback warning on any box without clang,
  breaking every vendored-library compile.** `_pick_cc()` emitted its warning
  through `warn()`, which writes to *stdout*, and the whole of its stdout is
  captured by `DEFAULT_CC="$(_pick_cc)"` — so `DEFAULT_CC` became the warning
  text followed by `gcc`, which is not a command. Every helper that compiles
  with `$cc` redirects stderr to `/dev/null`, so the only visible symptom was a
  run of "objects failed" warnings and targets silently missing from the
  output. Redirected to stderr, with a regression test in
  `tests/test_regression_build_flags.py`.
- **`run_target_fast` had no timeout, deadlocked on chatty targets, and leaked
  the child it failed on.** Bug report 2026-08-21 CRITICAL #3. This is the
  *default* spawn-fallback path — `run_target` picks it whenever the run is
  neither `file_mode` nor cmplog — and it was the only backend not honouring
  `f.timeout`. Three defects, each independently fatal:

  | defect | old behaviour | measured |
  |---|---|---|
  | `os.waitpid(pid, 0)`, no deadline | one looping input hangs the campaign | SIGKILLed at 15s, never returned |
  | stderr read after the reap | >64 KiB fills the pipe; child blocks in `write()`, parent in `waitpid()` | SIGKILLed at 15s, never returned |
  | `except: return -2, str(e), 0` | crash attribution lost, child never reaped | — |

  After: the looper returns `rc=-1` at the deadline, and the 400 KiB-stderr
  target returns `rc=3` with 65536 B captured in 0.77s.

  The bound is enforced by `poll()` on the stderr pipe, which doubles as the
  liveness wait — one syscall per wakeup and **no threads**. A watchdog thread
  (as `run_target_stdin`/`run_target_file` use) would have been the obvious
  match, but this path exists specifically to create no threads, and this
  process forks elsewhere; see E3 and the note in `tests/conftest.py`. The
  child is also spawned into its own process group (`setpgroup=0`, the
  posix_spawn equivalent of the siblings' `preexec_fn=os.setsid`) so a timeout
  kill reaches grandchildren.

  No throughput cost: 980.3 eps vs 989.2 eps median over 5 interleaved repeats
  of 400 execs, ranges fully overlapping. `timeout=None` keeps the old
  unbounded behaviour for callers that pass nothing; `runner.py` forwards
  `f.timeout`, pinned by a wiring test.

  `_TRACKED_PIDS` and friends moved out of the "Stdin mode" section, since all
  three modes now track their children.

- **cmplog left its shim on the process-global `LD_PRELOAD` forever.** Bug
  report 2026-08-21 E2. `setup_env_for_run()` is called before *every*
  execution and set `_CMPLOG_OUT` and `LD_PRELOAD` with no way to undo them.
  The shim conflicts with the ASAN runtime, so any later subprocess exec ran at
  full speed and found **zero crashes** — a quiet wrong answer, not an error.
  `restore_env()` reverts both from a snapshot taken before the *first*
  mutation; re-snapshotting per call would capture our own preload and make
  restore a no-op, which is the original defect wearing the fix's clothes.
  Wired into `stop()` (previously dead code) and the end of `Fuzzer.run()`.

- **`_clean_env({})` returned the full parent environment.** Bug report
  2026-08-21 E2. `dict(env or os.environ)` is falsy for an empty dict, so a
  caller asking for a scrubbed environment silently got the opposite. `None`
  now means "inherit", any dict means "use exactly this".

- **A bare `pytest` could hang forever.** Bug report 2026-08-21 E1. 300s
  default per test, applied in `pytest_configure` rather than `addopts` so a
  dev env without `pytest-timeout` still runs. The method is `signal`, not
  `thread`: the thread method arms a `threading.Timer` per test and makes the
  pytest process multi-threaded for the entire session, which makes every fork
  in the suite riskier (E3, and `docs/handover/test_shm_hang_2026-08-14.md`).
  Measured — under `thread`, CPython emits its multi-threaded-fork
  DeprecationWarning on a test that is otherwise silent. The Z3 modules, which
  block inside native code where SIGALRM is never delivered, opt into `thread`
  individually via `pytest_collection_modifyitems`.

  Also added: an autouse `_env_isolation` fixture restoring the five
  `os.environ` keys production code mutates, with `--env-leak-strict` to fail
  and name the leaking test rather than quietly repairing it. This is what
  fixes the two ASAN tests that passed in isolation and failed in a full run.

### Changed
- **`beta_quantile` Newton fast-path** (`op_bayes_ucb.py`) — Cornish-Fisher
  seed polished with ≤2 Newton steps against the CF CDF; pure bisection
  remains the fallback (`use_newton=False` or residual miss).
- **`poly_mul` nibble-table path** (`gf2_common.py`) — same signature, fewer
  Python loop iterations on wide limbs (CRC / Rabin / Berlekamp-Massey).
- **Coverage-guided mode is the default; `--no-coverage` opts out.** `fuzz`
  required `-c/--coverage`, and forgetting it failed silently: no SHM bitmap
  was created, so seed scheduling, MI/TE/sensitivity position weighting,
  Elo/bandit operator scheduling, stall detection and corpus admission all ran
  on a constant-zero signal while the run reported healthy throughput.
  Measured, 1500 execs x 2 repeats:

  | target | coverage on | coverage off | cost | corpus on -> off |
  |---|---|---|---|---|
  | `targets/test_target` | 158.4 eps | 160.7 eps | 1.4% | 3.0 -> 1.0 |
  | `targets/png_read` | 128.1 eps | 138.9 eps | 7.8% | 14.5 -> 1.0 |
  | uninstrumented gcc build | 587.0 eps | 592.4 eps | 0.9% | 1.0 -> 1.0 |

  The corpus column is the decision: without coverage it never grows past its
  seeds, on any target, so the default mode of a coverage-guided fuzzer was
  blind mutation. `-c`/`--coverage` are still accepted and are now no-ops, so
  every existing script, README line and doc example keeps working.
  `--no-coverage` is a real mode, not a compatibility shim — crash and timeout
  detection do not need the bitmap.

  Scoped to `fuzz`. `tmin`, `rc` and `minimize` keep `-c` opt-in because it
  means something different there: in `tmin`/`rc` it only sets `AFL_MAP_SIZE`
  in the child env, and in `minimize` it selects a different algorithm — so
  flipping those would silently change what the command *does*, not how fast
  it runs. The four `use_coverage: bool = False` service signatures are also
  unchanged; the CLI is the layer that expresses this policy.

  Rejected on measurement: auto-selecting ptrace for uninstrumented targets.
  73.9 eps against 587 for the SHM path on the same binary — an 8x silent
  slowdown to buy 2 function-entry edges. It stays behind explicit `--no-shm`.

### Added
- **Vendored SQLite fuzz target (`targets/sqlite_read.c`).** Wraps the SQLite
  amalgamation (`tools/vendor_sqlite.sh` → `vendor/sqlite/`) as a `.so` target
  built like lz4_read and secp256k1_read: `sqlite3.c` compiled as its own TU
  without the shim, linked into the wrapper, `$SQLITE_DEFINES` shared by both
  sides so header and library cannot disagree about `SQLITE_*` options.

  The input carries **no mode-selector byte**, unlike `lz4_read.c`. The
  `sqlite_chunk_mutate` sniffer is `len(d) >= 100 and d[:16] == b"SQLite
  format 3\x00"`, so a prefix byte would shift the magic to offset 1, stop the
  sniffer firing, and flat-byte-mutate every database in the corpus while the
  campaign kept reporting edges — a total loss of structure-awareness with no
  symptom. The dispatch uses those same two conditions: magic → database image
  via `sqlite3_deserialize()`, anything else → SQL text.
  `tests/test_regression_sqlite_target.py` pins the agreement.

  DB path: `PRAGMA integrity_check(4)`, `sqlite_master` read, then up to 24
  table scans reading every column value (without a column read the b-tree
  walk stops at the cell boundary and the record decoder never runs).
  In-process safety, since `direct_lite` shares the fuzzer's process:
  `:memory:` only, `DEFENSIVE` + `TRUSTED_SCHEMA=0`, extension loading off,
  authorizer denying ATTACH/DETACH/PRAGMA on the SQL path, progress-handler
  opcode budget, and `sqlite3_hard_heap_limit64`. Verified over 3,500 execs of
  corrupt, truncated and random inputs: no crashes, RSS flat.
- **Startup warns when the target has no edge instrumentation.** With coverage
  on by default the common failure is no longer "forgot `-c`" but "target was
  never built instrumented", and both produce the identical symptom. `run()`
  previously printed `AFL instrumentation: detected` with no negative branch,
  so a bare target ran with `[*] Coverage: AFL SHM bitmap` on screen and found
  nothing. `Fuzzer._warn_uninstrumented()` names the target, the consequence
  and both ways out (rebuild, or `--no-coverage` on purpose); it fires once per
  run, per instance, and never when coverage was explicitly disabled. Also
  wired into the multi-target banner. This generalizes
  `_warn_no_coverage()`, which covered only in-process `.so` targets.
- **`afl_instrumentation_status()` replaces the boolean `_detect_afl` for any
  decision that warns.** It returns `present` / `absent` / `unknown`, because
  `nm` reports no symbols at all for a stripped binary and a boolean cannot
  tell "not instrumented" from "symbol table removed" — a stripped,
  instrumented target is normal, and warning on it is the fastest way to train
  the warning out of people. `_detect_afl` remains as the boolean face for the
  three call sites that only decide whether to print `[AFL]`. Rule verified
  against every target shape in `targets/`: instrumented ELF and `.so` ->
  present, plain gcc build -> absent, stripped (either kind) and missing file
  -> unknown.

### Known issues
- **ptrace coverage reports no ASAN crashes.** Measured on
  `targets/asan_target.c` (gcc `-fsanitize=address`), same seed and settings:
  0 crashes at both n=100 and n=400 under `--no-shm`, against 32 for the SHM
  path and 25 for `--no-coverage`. Pre-existing and unrelated to this change in
  cause — but it was invisible until now, because `_setup_ptrace` is gated on
  `use_coverage`: the `ptrace` case of `test_asan_all_modes` passes no `-c`, so
  `--no-shm` was inert and that parametrization silently duplicated
  `default_subprocess`. Making coverage the default turned the case honest and
  it failed immediately. Marked `xfail(strict=True)` so it reports loudly when
  ptrace crash reporting is fixed; the fix belongs with the ptrace runner, not
  with a CLI default.

### Removed
- **`_add_common_args()` in `cli/commands.py`, which had zero production call
  sites.** AST-checked: only `tests/test_commands.py` called it. It is named
  "arguments shared by fuzz and subcommands" and declared its own
  `-c/--coverage`, making it the obvious place to edit when flipping this
  default — an edit that would have changed nothing reachable by a user while
  turning `test_commands.py` red, a wrong signal twice over. The live flags are
  declared per-subparser. `TestGetDirs` now builds its namespace directly,
  which is what it was actually testing.

- **XOR-checksum recovery solves by GF(2) elimination instead of SAT; the 32-bit
  rung is live.** `xor_map_solver` ran one Z3 `Solver` per output bit, and at a
  32-bit field the per-bit solve blew past `_SOLVER_TIMEOUT_MS` — recorded in
  `docs/edge-coverage-analysis.md` as a deliberate miss on cost, with a real
  32-bit XOR checksum deferred to an offline pass. It was never a cost problem.
  Every constraint the module builds is `XOR_{i in S} w_i == c`, one linear
  equation over `F2`, and the coefficient matrix is the same for every output
  bit — only the right-hand side changes with `j`. One incremental Gauss-Jordan
  elimination over the augmented matrix, rows as Python ints with all output
  bits packed into the RHS word, recovers the whole map in `O(pairs * rank)`.
  Measured on one box, 32x32 over 64 pairs: **151 s** for the SAT path with the
  timeout lifted (4.7 s/bit), **0.5 ms** for elimination; at the default budget
  the old path returned `(None, False)` and recovered nothing. Three
  consequences beyond speed: the full 8/16/32 ladder is now reached on every
  call; recovery no longer needs the optional `smt` extra, so it works on any
  install; and a rejection is now a consistency proof rather than an expired
  timeout — `solve()` has no inconclusive third outcome. `IncrementalXorMapSolver`
  keeps its public API. `timeout_ms` is still accepted and stored but no longer
  gates anything, and `_SOLVER_TIMEOUT_MS` survives only for callers reading it.

### Added
- **`recover_xor_model` requires a full-rank system before accepting a model**
  (`require_determined=True`, new `IncrementalXorMapSolver.rank` /
  `.is_determined`). Reaching the 32-bit rung exposed a defect that cost had been
  hiding: an underdetermined system reproduces **every pair it was fitted on**,
  for any assignment of the free variables, so `verify_xor_model` — which checks
  against those same pairs — cannot reject it. Measured over 100 trials per cell:
  at 24 pairs, a 32-bit fit to CRC-32 or Adler-32 data was accepted **100/100**
  times, with 0.4% accuracy on held-out inputs. That is worse than recovering
  nothing, because every input the fuzzer then "repairs" carries a wrong checksum
  while the operator looks healthy. Requiring full rank makes acceptance mean "the
  observations admit exactly one linear map". Over 2100 trials across 8/16/32
  bits: **0 wrong models**, 100% held-out accuracy on every accepted model, and no
  true positives lost — the gate converts insufficient-evidence cases from *wrong*
  to *abstain*. Pass `require_determined=False` for the old behaviour.

  Not verified: neither the 32-bit recovery nor the gate has been A/B'd for edge
  coverage on a real target. The mechanism is tested; the coverage claim is not.

- **`estimate_map_size()` now reports which tier produced its answer.** Every
  call logs the block count, the source (`sancov_guards`, `sancov_cntrs`,
  `profile`, `branch_density`, `default`), whether that source is exact or an
  estimate, and whether the cap bound. `estimate_map_size_detail()` returns the
  same as a `MapSizeEstimate` for callers and tests that need to assert the
  tier rather than the number. A silent fallback from "exact" to "estimated" is
  what hid the `__sancov_cntrs`/`__sancov_guards` mismatch below for the entire
  life of the function: tier 3 always returns a plausible number, so nothing
  downstream could tell a measurement from a guess.
- **Forkserver on the default execution path** (`--no-forkserver` to opt out).
  `afl_shim.c` now installs an AFL-style forkserver at the end of its
  constructor (`__afl_start_forkserver()`, AFL's protocol on fds 198/199), so
  the target is exec'd once and each input costs a `fork()` from a process
  already past its ELF load, dynamic linker, libc init and ASAN init.
  Measured: 5.27x on `test_target`, 1.38x on an ASAN target with heavy static
  init, **2.77x end to end through the CLI** (484 -> 1341 eps). The ASAN
  figure is the one to plan around — forking a process carrying ASAN's shadow
  mapping is itself expensive, and every target here is built with ASAN.
  Enabled only for the set `run_target_fast` already handled; in-process,
  persistent, network, ptrace, cmplog, perf-counter, `file_mode`,
  `target_args` and multi-target runs are untouched. Targets must be rebuilt
  to benefit — an older target silently takes the fork+exec fallback.
  Note coverage from pre-fork init is no longer re-recorded per execution, so
  edge sets are **not comparable across `--no-forkserver`**; verified to be a
  strict subset differing by a constant, input-independent init set.

### Fixed
- **An unguarded `execve`/`execv` in the fork+exec launch paths (`PersistentRunner.start`,
  `TargetRunner`'s ptrace launch) let a failed exec turn the child into an
  orphaned duplicate of the entire parent process.** `fork()` duplicates the
  whole process, including the interpreter's call stack; the child continued
  straight into `execve`/`execv` with no `try`/`except` around it. When exec
  failed (missing/non-executable target), the raised exception unwound back
  through that *inherited* stack instead of hitting the `os._exit(127)` meant
  to catch it — which sat unreachable one statement later, after the
  exec call, not around it. In a pytest run this meant the child kept
  executing as a second, orphaned copy of the whole test session: it
  re-entered pytest's own test loop and re-ran every remaining test
  concurrently with the real parent, producing duplicated test output and,
  at full-suite scale, hangs from the two copies contending for the same
  shm ids and temp files. Both launch paths now wrap the setup/exec sequence
  in the forked child in `try: ... except BaseException: os._exit(127)`,
  matching the existing convention in `ptrace_available()`. Regression test:
  `tests/test_regression_persistent_execve_failure_exits.py` runs the
  offending test in an isolated pytest subprocess and asserts it reports
  exactly once and completes promptly.

- **Every un-stopped `ForkserverRunner` leaked a process, a thread and a SHM
  segment.** The stderr-drain thread was started as `target=self._drain_stderr`
  — a bound method, so the thread held the runner. That reference is
  self-sustaining: the thread blocks reading the child's stderr until the
  child exits; the child exits when `stop()` sends QUIT; `stop()` runs from
  `__del__`; and `__del__` cannot run while the thread keeps the runner
  reachable. Nothing broke the loop. Measured: two test files left **98 live
  runners with 98 live children**, and `gc.collect()` freed none of them —
  they were reachable, not garbage. A full-suite run peaked at ~185 orphaned
  `fuzz_loader`/target processes, each pinning a SHM segment in `dest` state.
  The thread now targets a module-level `_drain_stream(stream, sink)` and
  holds no reference to the runner; after the fix the same suite run peaks at
  0 orphans and 1 segment. This is a production defect, not only a test
  artifact: any `Fuzzer` not explicitly stopped leaked the same three
  resources.
- **A failed SHM attach was silent, on both sides.** All three early returns
  in `__afl_map_shm()` (`__AFL_SHM_ID` absent, unparseable, or `shmat()`
  failing) left `__afl_area` NULL, after which the target ran its full input
  and exited 0 having recorded nothing, and the fuzzer read back an all-zero
  header. Success and total failure were indistinguishable. This is the
  "Loose thread" in `docs/edge-coverage-analysis.md`, unresolved across four
  sightings for precisely that reason; the instrumented assertion caught the
  fourth (`rc=0 edge_count=0 diag=0x00000000 dropped=0 occupied=0 stderr=b''`),
  and `diag == 0` identifies it as a child that never attached rather than a
  parent that raced the read. A target that was asked for coverage and could
  not attach now writes one line to stderr naming which return fired, with
  `errno`. Running standalone (no `__AFL_SHM_ID`) stays silent. The wording
  contains none of the tokens `ExecutionRunner.is_crash()` scans stderr for,
  so a diagnostic cannot be misread as a crashing input.
- **Map sizing read the wrong sancov section, so it never once used a real
  block count.** `estimate_map_size()` lists "sancov guard count (exact)" as
  its first priority, but the only parser it had — `parse_sancov_offsets()` —
  matches `__start/__stop___sancov_cntrs`, the *inline-8bit-counters* section.
  Every target in this tree is built with `-fsanitize-coverage=trace-pc-guard`,
  which emits `__sancov_guards` instead, so priority 1 matched nothing and every
  target fell through to branch-density estimation. That estimate ran 4–16x
  high: `test_target` (91 guards) asked for 131072 entries instead of 8192, a
  1 MiB table memset before every execution to hold 4 edges. Added
  `parse_sancov_guard_count()` and wired it ahead of the counters path. Reset
  cost per exec on the affected targets: 40.8 µs → 4.1 µs, which is noise under
  fork+exec (0.997x on `test_target`) and ~12% of a 305 µs forkserver exec. The
  same over-estimate also fed `recommended_map_size()`.
- `estimate_map_size()` divided the `__sancov_cntrs` length by 4 "because guards
  are uint32_t". That section is 8-bit counters, one byte per block, so the
  fallback path under-sized by 4x on any externally built target that did carry
  it. No target here has the section, so nothing in-tree was affected.
- **`fuzz_loader.c` was never a forkserver.** It did `fork()` + `execl()` per
  input, so every execution paid the full ELF load + linker + libc + ASAN init
  anyway. `docs/edge-coverage-analysis.md` §1 prescribed deleting its
  bitmap-file round-trip; that was necessary but measured **0.99x** on an ASAN
  target on its own. See `docs/learnings/2026-08-14-forkserver-that-execs.md`.
- Forkserver coverage never reached the fuzzer: the loader read a bitmap from a
  file while the target wrote to SHM. The child inherits `__AFL_SHM_ID` and the
  shim's constructor attaches on its own, so the bitmap, the `_COV_BITMAP_OUT`
  setenv and the caller-side `memmove` are all gone.
- The forkserver parent recorded its own control flow into the coverage map
  after the per-exec reset, and advanced `__afl_prev_loc` between forks, so the
  same input produced different edge ids on its first executions (5, then 6,
  then a stable 6). `__afl_area` is now detached in the parent, which suppresses
  recording through the null check already at the top of `__afl_map_edge` — no
  added hot-path cost, and `prev_loc` is left untouched.
- The forkserver dropped the child's stderr. ASAN exits 1, so
  `SanitizerReport.parse(stderr)` is the only crash signal `is_crash()` has
  there — the path would have been silently blind to every ASAN finding.
- A zero-length `RUN` produced no reply, blocking the caller until its join
  timeout and then tearing down and restarting the loader.
- An oversized `RUN` was skipped without consuming its body, leaving the payload
  in the pipe to be parsed as the next command.
- Forkserver timeouts reported the raw wait status (`-SIGKILL`). `-9` is in
  `SIGNAL_CRASH_CODES`, so every slow input would have been filed as a
  fatal-signal crash. Now `-1`.
- `ForkserverRunner.__del__` raised `ValueError: write to closed file` through
  the ignored-exception path on every clean exit (`stop()` runs twice).
- The loader piped stdin only, silently moving targets that read `argv[1]` when
  `argc == 2` (`png_read.c`, `grep_read.c`) onto their 64KB stdin path. It now
  stages each input into a file and execs `<target> <file>` with stdin
  redirected from it, mirroring `run_target_fast`.
- `runner.py`'s forkserver branch never reset the edge map, so
  `is_new_coverage_with_edges()` would have seen every execution since start
  accumulated together.
- `ShmCoverage.resize()` allocates a new segment and removes the old one, but
  the loader's environment is only read at exec time — its children kept
  attaching to the removed segment. Both resize sites now respawn the loader.
- The loader was hardcoded to `gcc`; it now prefers `clang` (hard rule 4).
- **cmplog/edge shim merge: a preloaded `cmplog_shim.so` could silently zero a
  target's coverage.** `cmplog_shim.c` carried a second copy of the edge
  machinery behind `weak` definitions of `__afl_map_shm` / `__afl_map_reset` /
  `__sanitizer_cov_trace_pc_guard{,_init}`. `weak` only loses to a strong
  definition at *static* link time; at dynamic link time the first definition
  in the global lookup scope wins regardless of binding, and `LD_PRELOAD`
  precedes dependency `.so`s. Measured on a `.so` target built without
  `-Wl,-Bsymbolic`: `__afl_area` = `0x7f4c757d6018` with no preload, `(nil)`
  with the shim preloaded — the run recorded zero edges. The four
  `_tracecmp.so` targets (`png_read`, `zlib_read`, `gzip_read`, `jpeg_read`)
  are built without `-Bsymbolic`, so they were exposed. The comparison layers
  now live in `afl_shim.c` behind `-D__AFL_CMPLOG=1`, and the `LD_PRELOAD`
  artifact is built from the same source with `-D__AFL_PRELOAD_ONLY`, which
  defines none of the `__afl_*` symbols.
- cmplog shim: the coverage segment was attached twice per exec (2 `shmat`
  against 1 for the edge shim alone) — the shim's own constructor re-entered
  `__afl_map_shm`, which in a combined link resolved to the strong definition.
- cmplog shim: the comparison buffer was flushed on the **first** crash only.
  Its crash handler restored the previous disposition permanently, so every
  later crash in a persistent/`direct_lite` loop lost up to 256KB of buffered
  records. The flush now lives in `__afl_crash_handler`, before the
  `siglongjmp`, and runs on every crash.
- cmplog shim: `AFL_MAP_SIZE` was read as *bytes* there and as *entries* in
  `afl_shim.c`. A live `__afl_map_reset` from the old shim would have zeroed
  the 24-byte SHM header and the first ~1021 entries. Only one definition
  survives the merge, so the unit is unambiguous.
- cmplog shim: `real_memcmp` and friends were resolved in the constructor and
  dereferenced unconditionally — a NULL call for any comparison reaching the
  interceptor before that constructor ran. Tolerable for an `LD_PRELOAD`
  object that loads early; not for one constructor among many in the target.
  Resolution is now lazy, with a re-entrancy guard (`dlsym` calls the very
  functions being interposed) and naive fallbacks.
- The comparison logger is no longer instrumented by the coverage it enables.
  With `-include` the layer lands in the *target's* translation unit, so
  `-fsanitize-coverage=trace-cmp` instruments the record writer, whose own
  comparisons call back into it — unbounded recursion arriving as a
  stack-overflow SIGSEGV at startup. Reproduced on `gcc -D__AFL_CMPLOG=1
  -fsanitize-coverage=trace-cmp`; fixed with `__AFL_NO_COV`
  (`no_sanitize_coverage` / `no_sanitize("coverage")`) on every function in
  the layer, plus a thread-local re-entrancy flag for toolchains without the
  attribute. The old build dodged this by compiling the shim as a separate
  uninstrumented object; that protection does not survive the merge.
- `CmplogCollector.collect_tokens`: the optional PC field was parsed with
  `int(s)` — base 10 — while the shim writes it in the `%p` convention
  (`0x55f65c387346`). Every parse raised `ValueError` into a `suppress()`, so
  `pc` was silently `None` for every record ever written and `_pair_pc` has
  always been empty. Now `int(s, 0)`, which still reads plain decimal, so
  existing logs keep parsing.
- `ShmCoverage`: hit counts are now part of the novelty decision. The primary
  coverage path decided interestingness by `ids - _seen_edge_ids` — set
  membership only — so an input driving a loop 2 times and one driving it 128
  times were the same coverage, and loop-count-guarded branches (`if (n > 16)`,
  buffer-growth paths, parser backtrack limits) were invisible. The `count`
  field was maintained faithfully by the shim and read back by
  `get_edge_counts()`; nothing consulted it.
- `core/count_class.py`: added `bucket_bit`/`bucket_bits`, AFL's
  `count_class_lookup8` as *bits*. `classify_single` returns representative
  values (0, 1, 2, 3, 4, 8, …) which are not disjoint — class 3 is `0b11`,
  class 1 OR'd with class 2 — so a virgin map built from them silently drops
  a hit count of exactly 3 from any edge already seen once and twice.
  `classify_*` semantics are unchanged; the new ladder is separate.
- cmplog shim: `memmem`/`strstr`/`strcasestr` passed a hardcoded `-1` as the
  comparison result, so a *successful* substring match bypassed `log_cmp`'s
  `result == 0` filter and was pooled as an unsolved comparison.
- `runner`: the bounded wait for a child's first ptrace stop charged the full
  per-exec `timeout`, which the run loop then charged again — worst case 2x the
  configured budget. Capped independently by `_INITIAL_STOP_TIMEOUT` (1.0s).
- `CmplogCollector.start`: superseded digest-keyed shim objects and the legacy
  fixed-name `fuzz_cmplog_shim.so` are now pruned once the current object is on
  disk, instead of accumulating in `~/.cache/fuzzer_cmplog/` forever.

### Changed
- `src/fuzzer_tool/adapters/cmplog_shim.c` is **removed**. Its libc
  interposition and trace-cmp layers are in `afl_shim.c`; enable with
  `-D__AFL_CMPLOG=1` (needs `-ldl`). Off by default, which keeps the
  interposers and the `-ldl` dependency out of targets that do not want them,
  and keeps `__cmplog_reset` out of their symbol tables — that symbol is what
  `services/fuzzer.py::_detect_cmplog` reads to decide whether `direct_lite`
  is safe, so a layer that always defined it would make the probe a constant.
- `tools/build_targets.sh`: `$CMPLOG_SHIM` and the per-target `cmplog_shim.o`
  compile/link/cleanup dance are replaced by `$CMPLOG_CFLAGS` /
  `$CMPLOG_LIBS`. The `tailslayer_read` C++ target keeps cmplog off (the
  interceptors use C signatures; C++ overloads their const-ness — the old
  build compiled the shim as a separate C object precisely to dodge that).
  MSAN/TSAN targets keep cmplog off as before: unmeasured rather than assumed
  safe.
- The trace-cmp callbacks are compiled `visibility("hidden")` in
  `-D__AFL_CMPLOG=1` builds, so nothing — libasan's weak stubs, an older
  preloaded shim — can interpose them. `nm` reports them as `t` (local)
  rather than `T`; the build script's post-link check accepts both.
- The comparison log is written through a raw fd and `write(2)` rather than
  `FILE*`/`fwrite`. The pre-crash flush runs inside a signal handler, where
  stdio is not async-signal-safe; this also drops the stdio lock from a path
  that runs on every intercepted comparison. Record format is unchanged.
- The SHM virgin bucket map is indexed by `edge_id` into a dense `uint8` array
  rather than a dict, because it runs on every coverage-changing execution.
  Measured on 200k active edges: 1.8ms direct-indexed against 28.7ms via a
  sorted-array `searchsorted` and 108ms via a per-entry dict loop — 6-12% on
  top of the `set(...) - _seen_edge_ids` diff already on that path, against
  ~500% for the dict loop. Affordable because guard values are small
  sequential integers, so `edge_id = prev_loc ^ cur_loc` stays in a range of
  roughly `2 * guard_count` and XOR with a context term cannot widen it past
  its wider operand. `__AFL_CTX_BITS` in the 24..32 range is the exception and
  falls back to a dict (`VIRGIN_DENSE_MAX`).
- Comparison constants are now visible on optimized targets. `-fno-builtin-*`
  (`$NOBUILTIN_CMP`) keeps `memcmp`/`strcmp` at the PLT so the libc layer sees
  their operands at `-O2`; `-fsanitize-coverage=trace-cmp` cannot recover them
  at any optimization level, because SanitizerCoverage instruments IR `icmp`
  and clang's `ExpandMemCmp` runs after it. Measured on
  `targets/cmplog_exercise.c`: 0/10 constants at `-O2`, 10/10 with the flags.
- trace-cmp targets compile the callbacks in instead of relying on `LD_PRELOAD`.
  `-fsanitize-coverage` links compiler-rt's sancov runtime, whose weak no-op
  `__sanitizer_cov_trace_*cmp*` stubs win the symbol lookup against a
  preloaded shim; the callbacks fired 20 times and logged nothing.
- `WITH_TRACECMP` defaults to on (`--no-tracecmp` opts out) and now covers
  `cmplog_exercise` as well as `tracecmp_target`, built as `*_tcg`.
- mypy is ratcheted rather than permanently red: `strict = true` remains the
  target, the 114 modules that cannot yet satisfy it are exempted by name in
  `[[tool.mypy.overrides]]`, and the other 17 are checked strictly. New modules
  are strict by default. `tests/test_regression_mypy_ratchet.py` enforces that
  the list only shrinks.
- CI installs clang and the `smt` extra, and fails if either is missing. Those
  105 tests previously skipped silently.
- The initial-ptrace-stop regression test runs on an injected virtual clock
  instead of a wall-clock threshold, making the exec budget directly
  observable and the assertion coverage-insensitive.

## [0.1.0] - 2025-01-01

### Added
- Core mutation operators (bit flip, byte flip, interesting values, block ops, havoc)
- Dictionary support with token injection
- Markov chain byte-level generation and mutation
- Thompson sampling bandit for operator selection
- Cross-entropy method for per-position byte distribution learning
- Sanitizer output parsing (ASAN, MSAN, TSAN, LSAN, UBSAN)
- Crash deduplication via signature generation
- Coverage-guided mode with ptrace breakpoints
- Deep coverage via x86-64 decoder disassembly
- File-mode execution for file-reading targets
- CLI with argparse
- pytest test suite
- CI pipeline with GitHub Actions
