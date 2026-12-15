# Handover: content-density ideas from ThisNumberDoesNotExist (2026-12-14)

Status: **C1 + C2 implemented 2026-12-15** (seed arm, operator, wiring, tests, TLA+ model); C3/C4 open; A/B owed. Written against fuzzer HEAD
`70307423` and `sofianebeloucif/ThisNumberDoesNotExist` HEAD `3725f02` (MIT).

Read (target): `README.md`, `TECHNICAL.md` (to the image-cleaning section), `src/generator.py`
(fit, `_rejection_sampling`, save/load), `src/image_processing.py` (`ImprovedRejectionSampling`),
`requirements.txt`, file list. NOT read: `ImageCleaner` body, `app/`, notebooks. NOT loaded: the
committed `backend/models/*.pkl` (unpickling is code execution).

Read (fuzzer): `AGENTS.md`, header of `core/byte_pca.py`, `core/seed_knn.py`,
`core/spectral_kl.py`, `core/edge_density.py`, `core/format_seed_generator.py`,
`core/schedulers/seed_good_turing.py` + its wiring, `core/operator_registry.py` (registration
pattern), `services/seed_picker.py` (fallback arms). NOT read: `core/byte_sketch.py`,
`core/mutant_dedup.py`, `core/byte_entropy.py` bodies, `core/edge_clusters.py` body. Check them for
a reusable byte-feature matrix before writing one (section 7).

## 1. What the target does

MNIST digit generator, classical ML, sklearn:

1. `PCA(n_components=50)` on 784-pixel vectors (~82% variance).
2. `KernelDensity(gaussian, bandwidth h)` on <=10k latent points (5k per class).
   `h` grid 0.5..2.5 step 0.2, 5-fold CV on log-likelihood, typical 1.0-1.5.
3. **Rejection**: thresholds = P10/P25/P50 of `score_samples` over the first 1000 training latents.
   Draw from the KDE (`kde.sample`: pick a training point, add N(0, h^2 I)), keep draws whose
   log-density >= threshold. Fallback after `n*200` attempts: fill with unfiltered draws.
4. Inverse PCA, clip to [0, 1].
5. Post-filter: bilateral denoise, threshold, morphology, small-component removal; quality gate on
   sparsity, contrast, connected components (`ImprovedRejectionSampling`).
6. Conditional variant: one KDE per digit, shared PCA.

Defects worth knowing: the `fit` thresholds use the first 1000 rows (not a random sample, biased if
the data is ordered); the rejection fallback silently returns unfiltered samples; `app/utils.py` is
empty; no tests; pickled models committed. Speed/size claims ("40x faster", "10x smaller") are not
verified here.

## 2. Overlap with the fuzzer

| Target piece | Existing fuzzer piece | Gap |
|---|---|---|
| PCA | `core/byte_pca.py` (PCA of the byteflip **trace** matrix, groups bytes by edges moved), `core/dc_eigh.py`, `numpy>=2.0` is a dependency | No PCA over **seed content** |
| KDE / density | none (`gaussian.py` is the normal CDF/ppf only) | No density over seed bytes |
| rejection by density percentile | none | No content-typicality gate |
| per-class model | `core/edge_clusters.py`, `edge_components.py` (seed clusters by edges) | No model keyed by cluster |
| novelty | `seed_knn.py` (Jaccard on edge sets), `path_novelty.py`, `spectral_kl.py` (byte distributions, KL), `byte_entropy.py` | These are coverage- or histogram-level; none is content geometry |
| quality gate (sparsity/contrast) | `byte_entropy.py`, `mutant_dedup.py` | Covered |
| bandwidth CV | none | Only if a KDE is built |

Prior evidence (`docs/AB_LEDGER.md` #182-#187): PCA-family grouping on synthetic planted fields
works (varimax + rank-1 fallback WIN); ICA lost. No ledger row tests content-space density. Do not
reach for ICA here.

## 3. Candidates (ranked)

### C1. `ContentDensity` scorer + `ContentNoveltySeedStrategy` (build first)

Pure numpy, unwired scorer in the style of `core/path_novelty.py`, then a seed strategy in the
style of `core/schedulers/seed_entropy_loo.py` / `seed_good_turing.py`.

Direction is **inverted** vs the target. The target keeps high density (typical). A fuzzer wants
either low density (content novelty -> seed energy) or high density (still parseable -> mutant
pre-filter). Expose both as an enum (Hard Rule 31), not a bool.

Model:

```
X      = pad/trunc each seed to L bytes, /255            (L = min(MAX_LEN, p80 length))
         + one extra column: log1p(len)/log1p(MAX_LEN)   (length is a feature, not padding)
mu, V  = top-k eigenvectors of cov(X) (Gram form when n < L)  k: smallest with VAR_TARGET, <= MAX_COMPONENTS
z      = (x - mu) @ V           latent
T2     = sum z_j^2 / (lam_j + RIDGE)                     Hotelling T^2 (in-model distance)
Q      = ||x - mu - z V^T||^2                            squared prediction error (off-model)
logd   = LOO Gaussian-KDE log-density of z (whitened), h chosen by LOO log-lik over BW_GRID
```

T2 and Q are the standard PCA-monitoring pair and cost one matmul per seed; KDE is optional
(needed only for `sample`, C2). Start with T2/Q, add KDE only if C2 is built.

Sketch:

```python
class Gate(Enum):
    TYPICAL = "typical"  # keep seeds at/above the percentile threshold
    NOVEL = "novel"  # keep seeds at/below it


@dataclass(frozen=True)
class Scores:
    t2: float
    q: float


class ContentDensity:
    def fit(self, seeds: Sequence[bytes], rng) -> bool: ...  # False: too few / degenerate
    def score(self, seed: bytes) -> Scores | None: ...  # None: not fitted
    def thresholds(self) -> dict[int, float]: ...  # PERCENTILES over fit set
    def passes(self, seed: bytes, pct: int, gate: Gate) -> bool: ...


class ContentNoveltySeedStrategy:  # same interface as GoodTuringSeedStrategy
    def select(self, seeds: list[bytes]) -> bytes | None: ...  # weight ~ novelty rank
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, data: dict, rng) -> "ContentNoveltySeedStrategy": ...
```

Constants (Hard Rule 28), module scope: `MAX_LEN=256`, `MIN_SEEDS=16`, `MAX_FIT=2048`
(random subsample via `RandPool`, not the target's first-N), `MAX_COMPONENTS=16`, `VAR_TARGET=0.82`,
`RIDGE=1e-6`, `PERCENTILES=(10, 25, 50)`, `BW_GRID=np.arange(0.5, 2.6, 0.2)` (whitened latent).

Selection weight: rank-based (rank of `t2 + q`, normalized) rather than raw value, so a single
extreme outlier cannot take all the mass. Mix with a uniform floor (`UNIFORM_FLOOR`) so common
seeds stay reachable.

Caching: scores keyed by `_seed_key()` (as in the `kruskal_count` plan; not ad-hoc hashing). Score new
seeds on admission; refit on cadence using `RefitCadence` (`core/edge_matrix.py`,
`DEFAULT_REFIT_INTERVAL`), gated by `coverage_trust` (`core/scheduler_substrate.py`). `select()` must be O(1)
amortized: no per-call rescoring of the corpus.

Known PCA pitfall (same as `byte_pca.py` header): PC1 on a content matrix is mostly volume (length,
zero padding). The extra length column plus centering helps; evaluate dropping PC1 from T2 the way
`byte_pca` drops `DROP_LEADING`. Decide by test, not by argument.

### C2. `pca_jitter` operator (build second, only after C1 exists)

Corpus-conditioned mutation: project `data[:L]` to latent space, perturb, reconstruct, round to
bytes, write back. Moves correlated bytes together along the corpus's own principal directions;
independent byte noise cannot.

```python
def pca_jitter(data: bytes, model: ContentDensity, rng, scale: JitterScale) -> bytes | None:
    z = model.project(data)  # None if shorter than MIN_LEN
    z = z + scale.value * model.sigma * rng_normal(rng, z.shape)  # Box-Muller over RandPool
    out = model.reconstruct(z)  # clip [0,1], *255, round
    return splice_data_fields(data, out)  # keep magic/length/crc/padding untouched
```

- `JitterScale` enum: `SMALL=0.5`, `MEDIUM=1.0`, `LARGE=2.0` (units of per-component sigma).
- Randomness only via `RandPool` (`rng or get_default_rand_pool()`); no `np.random`.
- Field protection: phase 1 mutates only offsets the format table marks `data`
  (`core/format_seed_generator.py::_FieldSpec`, types magic/length/crc/data/padding; the table comes
  from `FormatLearner`). Where the fuzzer holds that table at runtime was not traced; find it before
  wiring. Without a table, skip the operator (availability predicate returns False) rather than
  corrupting headers.
- Optional later: C1's KDE gives `sample(n, h)` (pick a corpus latent, add N(0, h^2 I)) for
  from-scratch seeds via `genseed`. Same field restriction. Lowest priority.

### C3. Per-cluster models (only on top of C1/C2)

One `ContentDensity` per `edge_clusters` group, the analogue of the per-digit KDE. Novelty is then
"unusual for its own cluster". Needs cluster ids that are stable across refits; unverified. Skip
unless C1 shows signal on a mixed-format corpus.

### C4. LOO bandwidth selection (helper, only with KDE)

Replace 5-fold CV with leave-one-out log-likelihood: closed form on the pairwise-distance matrix,
`logsumexp` over `j != i`, O(n^2 k), n <= `MAX_FIT` so <= 4M entries. Reuse for any future KDE in
the repo.

## 4. Full wiring (Hard Rule 48; mirrors `--entropy-loo`)

C1 as an opt-in Elo seed arm, default off, **not** in `_HAIL_MARY_FLAGS` until measured.

| Where | Change |
|---|---|
| `core/content_density.py` (new) | `Gate`, `Scores`, `ContentDensity`. Pure, no fuzzer imports |
| `core/schedulers/seed_content_novelty.py` (new) | `ContentNoveltySeedStrategy` (`select`, `to_dict`, `from_dict`) |
| `services/fuzzer.py` ctor | kwarg `content_novelty_seed=False` (next to `entropy_loo=False`, ~L2027); init block `self._content_novelty_seed = None; if ...: ...` (next to `_entropy_loo`, ~L3928) |
| `services/fuzzer.py` seed-arm list | `seeds.append("content-novelty")` (~L10455) and `groups["Seed selection"].append(...)` (~L11211) |
| `services/fuzzer.py` L344 name tuple | add `content_novelty_seed` where `entropy_loo` appears (confirm what the tuple is) |
| `services/seed_picker.py` | `_FALLBACK_ARMS` entry (~L151); `available.append("content_novelty")` (~L686); dispatch lambda (~L766); `_pick_content_novelty_seed()` next to `_pick_entropy_loo_seed` |
| `services/fuzzer.py` admission hook | call strategy `observe(seed)` where `_good_turing_seed.observe` is fed (find with grep) so new seeds are scored once |
| `cli/commands.py` | flag `--content-novelty-seed` (next to `--entropy-loo`, ~L7288) and pass-through `content_novelty_seed=getattr(args, "content_novelty_seed", False)` (~L1384). Not in `_HAIL_MARY_FLAGS` |
| parallel path | mirror wherever `entropy_loo` / `good_turing_seed` are forwarded to workers (grep `good_turing_seed`; `services/parallel.py` does not exist at HEAD, locate the actual module) |
| persistence | strategy `to_dict`/`from_dict` through the existing pickle machinery (Rule 15), same as `GoodTuringSeedStrategy` |
| stats/report | one line in `services/stats.py` (next to the `good_turing` block, ~L272/~L722) showing fit status, n, k, thresholds |
| C2 | `core/mutations/pca_jitter.py` (new), one `REGISTRY` entry in `core/operator_registry.py` with availability predicate (model fitted and data >= `MIN_LEN` and data-field table present), handler `_op_pca_jitter(self, buf, _byte_idx, _data)` on `OperatorEngine` (pattern: `_op_ascii_lone_high`, `services/operators.py`). Nothing else: categories/dispatch derive from `REGISTRY` (Rule 12) |
| docs | `docs/DEEP_DIVE.md` section; `docs/ARCHITECTURE.md` + `docs/architecture.dot` + `architecture.svg` (Rule 44); `CHANGELOG.md`; `docs/TODO.md`; `docs/AB_PENDING.md` |

## 5. Tests (Hard Rules 23, 38, 39, 42, 46)

Write each test first, watch it fail, then implement.

- **Unit**: shapes, `fit` returns False below `MIN_SEEDS`, thresholds monotone in percentile,
  `to_dict`/`from_dict` round trip, `select` deterministic under a scripted RNG.
- **Falsification**: planted outlier (seed from a different generator) scores above all inliers
  under `Gate.NOVEL`; shuffling bytes within each seed destroys the separation (score gap ~ 0).
  Gate with `TYPICAL` rejects the outlier.
- **Adversarial**: empty seed, 1-byte seed, seed longer than `MAX_LEN`, all-zero corpus (singular
  covariance, `RIDGE` must keep it finite), all-identical seeds, n < k, n = `MIN_SEEDS`, corpus
  larger than `MAX_FIT` (subsample path), all-0xFF, mixed lengths 1..10k, NaN/inf never escape
  `score`, `pca_jitter` on data shorter than `MIN_LEN` returns None, never changes length, never
  touches protected fields, never raises.
- **Control (Rule 46)**: fit on two independent draws from one generator; thresholds agree within
  tolerance, and held-out inliers fail the `NOVEL` gate at about the nominal percentile rate. If the
  control fails, the comparison is wrong, not the model.
- **No retry loops (Rule 39)**: inject a scripted RNG for `select` and `pca_jitter`; assert exact
  outputs.
- Run only affected tests (Rule 13 applies to the full suite). `lizard --CCN=15` on each new file
  (Rule 45). Benchmark fit (n=2048, L=256) and per-seed `score`; vectorize after correctness
  (Rule 14); record in the A/B ledger if it touches the hot path (Rule 41).

## 6. Measurement plan

Per `docs/AB_LEDGER.md` conventions: `tools/bench_paired.py` style, arms rotated, `-s` = rep, sign
test two-sided alpha 0.05, plus the self-vs-self control row.

- C1: baseline Elo seed arena vs arena + `content_novelty`. Metric: edges at fixed execs, and arm's
  Elo share.
- C2: op arena with and without `pca_jitter`.
- Targets: need aligned/fixed-record inputs or the operator is gated off. Pick from `targets/`
  after checking input structure; a variable-length text format will say nothing about C2.
- Expectation, stated before measuring: NULL on variable-length formats; possible signal only on
  fixed-record binary formats. If NULL, ledger it and stop (as `op_tang` was).

## 7. Risks and open points

- Bytes are not a smooth manifold. Latent interpolation breaks checksums, lengths, magics; that is
  why C2 is restricted to `data` fields and gated on a field table.
- Overlap risk: `byte_sketch.py`, `mutant_dedup.py`, `byte_entropy.py`, `spectral_kl.py` may already
  build a byte-feature matrix. Read them first; reuse over duplicate.
- Novelty-by-content can favour junk (high Q = random garbage that fails parsing early). Pair with
  coverage: use as a tie-breaker/energy multiplier on seeds that already increased coverage, not as
  a standalone admission rule. Test that on a target with an early-reject path.
- Refit cost grows with corpus; `MAX_FIT` and the cadence bound it. Verify against the ledger's
  edge-matrix budget pattern.
- Location of the runtime format-field table (for C2) and the parallel forwarding module (section
  4) were not traced.

## 8. Not worth porting

- sklearn (`PCA`, `KernelDensity`): fuzzer ships numpy + ppmd. PCA via `np.linalg.eigh`; KDE
  sampling is a 3-line numpy routine.
- Committed `.pkl` models and `pickle.load` of third-party files: arbitrary code execution.
- Image cleaning (bilateral, morphology, component removal), sparsity/contrast/connectivity gate,
  MNIST/Keras loaders, Flask app, notebooks: MNIST-specific. Only revisit for a pixel-domain
  mutator on image formats.
- The target's "first 1000 rows" threshold and silent unfiltered fallback: do not copy.

## 9. Suggested order

1. Read the unread overlap files (section 7); decide reuse.
2. C1 tests, then `core/content_density.py`, then bench; vectorize.
3. `ContentNoveltySeedStrategy` + wiring (section 4), opt-in, off by default.
4. A/B per section 6; ledger the result either way.
5. C2 only if C1 shows signal or the format-field table is readily accessible.
