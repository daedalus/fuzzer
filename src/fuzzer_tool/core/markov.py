"""Byte-level Markov chain for fuzz input generation.

Tracks JS divergence between periodic transition snapshots to detect
plateaus — a flattening JS curve signals the mutation model has stopped
learning from new corpus entries.
"""

import bisect
import collections
import json
import logging
import math
from array import array

from fuzzer_tool.core.dirichlet import AlphaMode, dm_alpha
from fuzzer_tool.core.fisher import alpha_gate
from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool
from fuzzer_tool.core.state_store import restore_atomic

log = logging.getLogger(__name__)

MARKOV_SECTION = "markov"  # StateStore section name

# Safety cap on number of unique context→counter entries per chain.
# Prevents unbounded memory growth from high-order ensembles or very
# large corpora. When exceeded, the least-used contexts (lowest total
# transition count) are evicted.
MAX_TRANSITIONS = 200_000

# Categories of the next-byte distribution.
_BYTE_VALUES = 256

# One-sided 95% standard normal quantile: plateau null upper bound.
_Z95 = 1.6448536269514722

# Cache marker for a context not yet tabled (None means: no counts).
_NO_TABLE = object()


class MarkovChain:
    """Byte-level Markov chain for fuzz input generation.

    Learns byte-level transition probabilities from training data and
    generates new inputs that follow the learned statistical patterns.

    Args:
        order: Number of previous bytes to use as context (n-gram order).
        smoothing: Laplace smoothing factor to avoid zero probabilities.
        alpha_mode: LEARNED refits *smoothing* as the Dirichlet MLE of the
            transition counts (``core.dirichlet.dm_alpha``).

    Examples:
        >>> mc = MarkovChain(order=1)
        >>> mc.train(b"HTTP")
        >>> mc.is_trained()
        True
        >>> sample = mc.generate(4)
        >>> len(sample)
        4
    """

    def __init__(
        self,
        order: int = 1,
        smoothing: float = 0.01,
        rng: RandPool | None = None,
        alpha_mode: AlphaMode = AlphaMode.FIXED,
    ):
        self.order = order
        self.smoothing = smoothing
        self.alpha_mode = alpha_mode
        # Last GATED refit outcome (None until the first refit runs).
        # Consumers (report, status line) read it without recomputing.
        self._alpha_gate = None
        self.transitions: dict[bytes, collections.Counter] = collections.defaultdict(
            collections.Counter
        )
        self._contexts_seen = 0
        # The threshold this chain's last plateau decision used. Published so
        # consumers gate on the same number the decision was made with instead
        # of recomputing one from a different sample size.
        self.last_plateau_threshold = 0.0
        self._prev_snapshot: dict[bytes, dict[int, float]] | None = None
        self._prev_totals: dict[bytes, int] = {}
        self.last_js_divergence: float = 0.0
        self._snapshot_interval: int = 50  # snapshot every N train_corpus calls
        self._trains_since_snapshot: int = 0
        self._global_freq: collections.Counter = collections.Counter()
        self._rng = rng or get_default_rand_pool()
        # Per-generator stats for report integration
        self.generator_stats: dict[str, int | float] = {
            "is_trained": False,
            "contexts_seen": 0,
            "last_js_divergence": 0.0,
            "last_plateau_threshold": 0.0,
            "generation_rate": 0.0,
            "population_size": 1,
            "order": self.order,
        }

    def train(self, data: bytes) -> None:
        """Learn byte transitions from a single input.

        Args:
            data: Raw bytes to train on.
        """
        for i in range(len(data)):
            ctx = bytes(data[max(0, i - self.order) : i]) if self.order else b""
            self.transitions[ctx][data[i]] += 1
            self._contexts_seen += 1
        # Track global byte frequency for fallback generation
        self._global_freq.update(data)
        self._maybe_prune_transitions()
        # Update generator_stats
        self.generator_stats["contexts_seen"] = self._contexts_seen
        self.generator_stats["is_trained"] = self.is_trained()

    def _maybe_prune_transitions(self) -> None:
        """Trim least-used contexts when MAX_TRANSITIONS is exceeded.

        Evicts contexts with the lowest total transition count so the
        most informative patterns survive. Runs at most once per train()
        call.
        """
        if len(self.transitions) <= MAX_TRANSITIONS:
            return
        # Sort contexts by total count ascending, evict bottom 25%
        target = max(MAX_TRANSITIONS * 3 // 4, 1)
        sorted_ctx = sorted(
            self.transitions,
            key=lambda ctx: sum(self.transitions[ctx].values()),
        )
        for ctx in sorted_ctx[: len(self.transitions) - target]:
            del self.transitions[ctx]

    def train_corpus(self, corpus: list[bytes]) -> None:
        """Train on multiple inputs.

        Args:
            corpus: List of byte sequences to train on.
        """
        for data in corpus:
            self.train(data)
        self.refit_alpha()

    def refit_alpha(self) -> None:
        """Refit *smoothing* to the Dirichlet MLE of the counts (LEARNED/GATED).

        Peaked contexts (format grammar) drive it far below the 0.01 default,
        so generation stops spending mass on bytes the format never emits.

        GATED additionally keeps the MLE only when its observed information
        pins it (``core.fisher.alpha_gate``): a monotone likelihood (the MLE
        is a boundary clamp) or a wider-than-halving CI keeps the current
        smoothing instead — the learned-alpha A/B null showed the
        likelihood-optimal α is not exploration-optimal on thin counts.
        """
        if self.alpha_mode is AlphaMode.LEARNED:
            rows = (counts.values() for counts in self.transitions.values())
            self.smoothing = dm_alpha(rows, _BYTE_VALUES, self.smoothing)
        elif self.alpha_mode is AlphaMode.GATED:
            rows = (counts.values() for counts in self.transitions.values())
            self._alpha_gate = alpha_gate(rows, _BYTE_VALUES, fallback=self.smoothing)
            self.smoothing = self._alpha_gate.alpha

    def generate(self, length: int) -> bytes:
        """Generate a new input of specified length from learned distribution.

        Args:
            length: Number of bytes to generate.

        Returns:
            Generated byte sequence.
        """
        tables = self._sample_tables()
        result = bytearray()
        ctx = b"\x00" * self.order
        for _ in range(length):
            result.append(self._sample(tables, ctx))
            ctx = bytes(result[max(0, len(result) - self.order) :])
        return bytes(result)

    def sample_byte(self, ctx: bytes) -> int:
        """Sample a single byte given a context window.

        Args:
            ctx: Context bytes (length should match order).

        Returns:
            Sampled byte value (0-255).
        """
        return self._sample(self._sample_tables(), ctx)

    # Sampling tables: per context (keys, cumulative weights, total), plus
    # the global mode byte. Rebuilt lazily when the stamp moves: train()
    # bumps _contexts_seen (prune runs inside it), refit_alpha rewrites
    # smoothing, loaders swap the transitions object. Class defaults cover
    # chains unpickled from before the cache existed.
    _tables_stamp: tuple | None = None
    _tables: dict | None = None
    _mode_byte: int | None = None

    def _sample_tables(self) -> dict:
        """Per-context tables, rebuilt if the chain changed since last use."""
        stamp = (self.transitions, self.smoothing, self._contexts_seen, len(self._global_freq))
        if self._tables_stamp is not None and all(
            a is b or a == b for a, b in zip(stamp, self._tables_stamp, strict=True)
        ):
            return self._tables
        self._tables = {}
        freq = self._global_freq
        self._mode_byte = freq.most_common(1)[0][0] if freq else None
        self._tables_stamp = stamp
        return self._tables

    def _table(self, tables: dict, ctx: bytes):
        """(keys, cumulative, total) for *ctx*, or None when it has no counts."""
        entry = tables.get(ctx, _NO_TABLE)
        if entry is not _NO_TABLE:
            return entry
        counts = self.transitions.get(ctx)
        if not counts:
            tables[ctx] = None
            return None
        # Same float accumulation order as the per-byte loop it replaces,
        # so bisect lands on the same byte for the same draw.
        keys = list(counts)
        cumulative = []
        acc = 0.0
        for k in keys:
            acc += counts[k] + self.smoothing
            cumulative.append(acc)
        entry = (keys, cumulative, sum(counts.values()) + self.smoothing * 256)
        tables[ctx] = entry
        return entry

    def _sample(self, tables: dict, ctx: bytes) -> int:
        entry = self._table(tables, ctx)
        if entry is None:
            # Fallback: global byte frequency mode, else uniform.
            if self._mode_byte is not None:
                return self._mode_byte
            return self._rng.randint(0, 255)
        keys, cumulative, total = entry
        i = bisect.bisect_left(cumulative, self._rng.random() * total)
        if i < len(keys):
            return keys[i]
        return self._rng.randint(0, 255)

    def codelength(self, data: bytes) -> float:
        """Compute cross-entropy of input under the trained model (in bits).

        This is the MDL codelength: sum(-log2(P(byte|context))) for each byte.
        An input that the model considers "surprising" has high codelength —
        it's structurally novel relative to what the corpus has taught the model.
        An input the model can explain well has low codelength.

        Returns:
            Total codelength in bits. Higher = more surprising to the model.
        """
        if not self.transitions or not data:
            return len(data) * 8.0  # fall back to raw bit count

        tables = self._sample_tables()
        total_bits = 0.0
        ctx = b"\x00" * self.order
        for i, byte_val in enumerate(data):
            entry = self._table(tables, ctx)
            if entry is None:
                total_bits += 8.0  # uniform: log2(256) = 8 bits
            else:
                p = (self.transitions[ctx].get(byte_val, 0) + self.smoothing) / entry[2]
                total_bits += -math.log2(p)
            # Slide context window
            ctx = data[max(0, i + 1 - self.order) : i + 1]
        return total_bits

    def codelength_ratio(self, data: bytes) -> float:
        """Codelength per byte, normalized to [0, 8].

        0 = model predicts every byte perfectly (zero surprise).
        8 = model has no information (uniform random).
        > 8 = model is actively surprised (assigns low probability).
        """
        if not data:
            return 0.0
        return self.codelength(data) / len(data)

    def perplexity(self, data: bytes) -> float:
        """Perplexity of input under the trained model.

        PP = 2^(codelength_per_byte). Equivalent to: the model is as
        confused as if choosing uniformly from PP distinct outcomes.

        Returns:
            Perplexity in [1, 256+] range.
            1 = perfect prediction, 256 = uniform random byte,
            >256 = model is actively surprised.
        """
        if not data:
            return 1.0
        return 2.0 ** self.codelength_ratio(data)

    def corpus_perplexity(self, corpus: list[bytes]) -> dict:
        """Compute perplexity statistics across a corpus.

        Returns dict with:
          - mean: average perplexity
          - median: median perplexity
          - p10/p90: percentile values
          - low_surprise_count: seeds with PP < 10 (well-predicted)
          - high_surprise_count: seeds with PP > 200 (model is lost)
        """
        if not corpus:
            return {
                "mean": 0,
                "median": 0,
                "p10": 0,
                "p90": 0,
                "low_surprise_count": 0,
                "high_surprise_count": 0,
            }

        pps = [self.perplexity(seed) for seed in corpus[:200]]
        pps_sorted = sorted(pps)
        n = len(pps_sorted)

        return {
            "mean": sum(pps) / n,
            "median": pps_sorted[n // 2],
            "p10": pps_sorted[n // 10],
            "p90": pps_sorted[-n // 10],
            "low_surprise_count": sum(1 for p in pps if p < 10),
            "high_surprise_count": sum(1 for p in pps if p > 200),
        }

    def is_trained(self) -> bool:
        """Check if the chain has learned any transitions.

        Returns:
            True if any training data has been observed.
        """
        return self._contexts_seen > 0

    def snapshot_and_check_plateau(self) -> bool:
        """Snapshot current transitions and check if learning has plateaued.

        Computes JS divergence between the current transition distribution
        and the previous snapshot. A flattening JS curve (divergence → 0
        after initial high values) signals the model has stopped learning.

        Returns:
            True if a previous snapshot exists, more than 2 snapshot
            intervals of bytes were seen, and JS <= its sampling-noise null
            (see _js_null_threshold); False otherwise.
        """
        self._trains_since_snapshot += 1
        if self._trains_since_snapshot < self._snapshot_interval:
            return False
        self._trains_since_snapshot = 0
        self.refit_alpha()

        has_previous = self._prev_snapshot is not None
        prev = self._prev_snapshot
        self._prev_snapshot = None  # allow old snapshot to be GC'd before building new one
        snapshot = self._build_snapshot()  # only one large dict in memory at a time
        totals = {ctx: sum(self.transitions[ctx].values()) for ctx in snapshot}
        threshold = 0.0
        if has_previous and prev is not None:
            self.last_js_divergence = self._js_between_snapshots(prev, snapshot)
            threshold = self._js_null_threshold(self._prev_totals, totals, snapshot)
        self._prev_snapshot = snapshot
        self._prev_totals = totals

        # Plateau: JS divergence is within what sampling noise alone would
        # produce — the distribution isn't meaningfully changing. Requires a
        # previous snapshot to compare against (not the first one). '<=' so a
        # deterministic model (null 0, JS 0) can plateau.
        self.last_plateau_threshold = threshold
        self.generator_stats["last_js_divergence"] = self.last_js_divergence
        self.generator_stats["last_plateau_threshold"] = threshold
        return (
            has_previous
            and self.last_js_divergence <= threshold
            and self._contexts_seen > self._snapshot_interval * 2
        )

    @staticmethod
    def _js_null_threshold(
        prev_totals: dict[bytes, int],
        totals: dict[bytes, int],
        snapshot: dict[bytes, dict[int, float]],
    ) -> float:
        """Upper 95% of mean per-context JS under "no change in the source".

        Adding m draws to n in a K-symbol context moves the empirical
        distribution by sampling noise alone; to second order
        JS ~ chi2(K-1) * m / (8 n N), N = n + m. Averaged over the same
        contexts _js_between_snapshots averages, then mean + z95 * sd (CLT).
        New contexts (n = 0) and shrunk ones (pruned, m <= 0) add no null
        mass: their JS is real learning, not noise.

        Example: n=4, m=2, K=2 -> scale 1/96, threshold (1 + 1.645 * sqrt 2) / 96.
        """
        n_ctx = len(set(prev_totals) | set(snapshot))
        if n_ctx == 0:
            return 0.0

        mean = 0.0
        var = 0.0
        for ctx, dist in snapshot.items():
            n = prev_totals.get(ctx, 0)
            big_n = totals.get(ctx, 0)
            m = big_n - n
            if n <= 0 or m <= 0:
                continue
            dof = len(dist) - 1
            scale = m / (8.0 * n * big_n)
            mean += dof * scale
            var += 2.0 * dof * scale * scale

        return (mean + _Z95 * math.sqrt(var)) / n_ctx

    def _build_snapshot(self) -> dict[bytes, dict[int, float]]:
        """Build a normalized snapshot of current transition distributions."""
        snapshot: dict[bytes, dict[int, float]] = {}
        for ctx, counts in self.transitions.items():
            total = sum(counts.values())
            if total > 0:
                snapshot[ctx] = {b: c / total for b, c in counts.items()}
        return snapshot

    @staticmethod
    def _js_between_snapshots(
        p: dict[bytes, dict[int, float]], q: dict[bytes, dict[int, float]]
    ) -> float:
        """JS divergence between two transition snapshots.

        Averages per-context JS across all contexts in either snapshot.
        """
        all_ctx = set(p) | set(q)
        js_values = array("d")
        for ctx in all_ctx:
            p_dist = p.get(ctx, {})
            q_dist = q.get(ctx, {})
            if not p_dist and not q_dist:
                continue
            m: dict[int, float] = {}
            for b in set(p_dist) | set(q_dist):
                m[b] = 0.5 * (p_dist.get(b, 0.0) + q_dist.get(b, 0.0))

            def kl(a: dict[int, float], b: dict[int, float]) -> float:
                return sum(
                    pa * math.log(pa / b[k])
                    for k, pa in a.items()
                    if pa > 0.0 and b.get(k, 0.0) > 0.0
                )

            js_values.append(0.5 * kl(p_dist, m) + 0.5 * kl(q_dist, m))
        return sum(js_values) / len(js_values) if js_values else 0.0

    def to_dict(self) -> dict:
        """Serialize chain state to a dict (for StateStore pickle)."""
        return {
            "order": self.order,
            "smoothing": self.smoothing,
            "contexts_seen": self._contexts_seen,
            "transitions": {ctx.hex(): dict(counts) for ctx, counts in self.transitions.items()},
            "global_freq": dict(self._global_freq),
        }

    def from_dict(self, data: dict) -> None:
        """Restore chain state, or raise ValueError and keep the current one."""
        restore_atomic(MARKOV_SECTION, data, self._apply_dict, self.to_dict)

    def _apply_dict(self, data: dict) -> None:
        """Restore chain state from a serialized dict."""
        self.order = data.get("order", self.order)
        self.smoothing = data.get("smoothing", self.smoothing)
        self._contexts_seen = data.get("contexts_seen", 0)
        self.transitions = collections.defaultdict(collections.Counter)
        for ctx_hex, counts in data.get("transitions", {}).items():
            ctx = bytes.fromhex(ctx_hex)
            self.transitions[ctx] = collections.Counter({int(k): v for k, v in counts.items()})
        self._global_freq = collections.Counter(
            {int(k): v for k, v in data.get("global_freq", {}).items()}
        )

    def save(self, path: str) -> bool:
        """Save chain state to a JSON file (legacy interface).

        Args:
            path: File path to write.

        Returns:
            True on success.
        """
        try:
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, separators=(",", ":"))
            log.info("Markov chain saved: %s (%d contexts)", path, self._contexts_seen)
            return True
        except OSError as e:
            log.warning("Failed to save Markov chain: %s", e)
            return False

    def load(self, path: str) -> bool:
        """Load chain state from a JSON file.

        Args:
            path: File path to read.

        Returns:
            True on success.
        """
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            log.debug("Failed to load Markov chain: %s", e)
            return False
        self.from_dict(data)
        log.info("Markov chain loaded: %s (%d contexts)", path, self._contexts_seen)
        return True


class MarkovEnsemble:
    """Ensemble of Markov chains with different orders, trained simultaneously.

    During generation, a random order is selected weighted by each chain's
    information content (higher-order chains that have learned useful
    transitions get more weight). This produces diverse inputs that
    capture both local byte patterns (low order) and longer-range
    structure (high order).

    Args:
        orders: List of n-gram orders to use (e.g. [0, 1, 2]).
        smoothing: Laplace smoothing factor for each chain.
        alpha_mode: Passed to each chain (see MarkovChain).
        blend: If True, blend probability distributions instead of
               selecting a single order. Produces smoother output but
               is slower.

    Examples:
        >>> ens = MarkovEnsemble(orders=[0, 1, 2])
        >>> ens.train(b"HTTP/1.1 200 OK")
        >>> sample = ens.generate(20)
        >>> len(sample)
        20
    """

    def __init__(
        self,
        orders: list[int] | None = None,
        smoothing: float = 0.01,
        blend: bool = False,
        rng: RandPool | None = None,
        alpha_mode: AlphaMode = AlphaMode.FIXED,
    ):
        if orders is None:
            orders = [0, 1, 2]
        self.orders = orders
        self.blend = blend
        self._rng = rng or get_default_rand_pool()
        self.alpha_mode = alpha_mode
        self.chains: dict[int, MarkovChain] = {
            o: MarkovChain(order=o, smoothing=smoothing, rng=self._rng, alpha_mode=alpha_mode)
            for o in orders
        }
        # Convenience attributes for compatibility with single-chain code
        self.order = orders[0] if orders else 0
        self.smoothing = smoothing
        self.transitions = self.chains[self.order].transitions
        self._contexts_seen = 0
        # Per-generator stats for report integration
        self.generator_stats: dict[str, int | float] = {
            "is_trained": False,
            "contexts_seen": 0,
            "last_js_divergence": 0.0,
            "last_plateau_threshold": 0.0,
            "population_size": len(orders),
            "orders": ",".join(str(o) for o in orders),
            "blend": blend,
        }
        self.last_js_divergence = 0.0
        self.last_plateau_threshold = 0.0
        self._snapshot_interval = 50
        self._trains_since_snapshot = 0

    def train(self, data: bytes) -> None:
        """Train all chains on the same input."""
        for chain in self.chains.values():
            chain.train(data)
        self._contexts_seen += len(data)
        self.transitions = self.chains[self.order].transitions
        # Update generator_stats
        self.generator_stats["contexts_seen"] = self._contexts_seen
        self.generator_stats["is_trained"] = self.is_trained()

    def train_corpus(self, corpus: list[bytes]) -> None:
        """Train all chains on multiple inputs."""
        for data in corpus:
            self.train(data)
        for chain in self.chains.values():
            chain.refit_alpha()

    def _select_chain(self) -> MarkovChain:
        """Select a chain weighted by information content (contexts learned).

        Chains that have learned more transitions are more useful — they
        capture real patterns rather than falling back to random bytes.
        """
        if len(self.chains) == 1:
            return list(self.chains.values())[0]

        # Weight by contexts_seen (proxy for information content)
        weights = []
        for order in self.orders:
            chain = self.chains[order]
            # Higher-order chains need more data to be useful — boost
            # their weight proportionally to avoid starvation
            w = max(chain._contexts_seen, 1) * (1 + order * 0.5)
            weights.append(w)

        total = sum(weights)
        r = self._rng.random() * total
        cumulative = 0.0
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                self.order = self.orders[i]
                self.transitions = self.chains[self.order].transitions
                return self.chains[self.order]
        self.order = self.orders[-1]
        self.transitions = self.chains[self.order].transitions
        return self.chains[self.order]

    def generate(self, length: int) -> bytes:
        """Generate a new input using a randomly selected chain order."""
        chain = self._select_chain()
        return chain.generate(length)

    def sample_byte(self, ctx: bytes) -> int:
        """Sample a single byte from a randomly selected chain."""
        chain = self._select_chain()
        # Adjust context to match chain's order
        if chain.order > 0:
            ctx = ctx[-chain.order :] if len(ctx) >= chain.order else ctx
        return chain.sample_byte(ctx)

    def is_trained(self) -> bool:
        """True if any chain has learned transitions."""
        return any(c.is_trained() for c in self.chains.values())

    def perplexity(self, data: bytes) -> float:
        """Compute perplexity using the best-fitting chain."""
        if not self.chains:
            return float("inf")
        # Use the chain with lowest perplexity (most predictive), not most contexts
        best = min(self.chains.values(), key=lambda c: c.perplexity(data))
        return best.perplexity(data)

    def codelength(self, data: bytes) -> float:
        """Compute codelength using the best-fitting chain."""
        if not self.chains:
            return len(data) * 8.0
        best = min(self.chains.values(), key=lambda c: c.codelength(data))
        return best.codelength(data)

    def codelength_ratio(self, data: bytes) -> float:
        """Codelength per byte, normalized to [0, 8]."""
        if not data:
            return 0.0
        return self.codelength(data) / len(data)

    def corpus_perplexity(self, corpus: list[bytes]) -> dict:
        """Perplexity statistics across corpus using the best chain."""
        if not self.chains:
            return {
                "mean": 0,
                "median": 0,
                "p10": 0,
                "p90": 0,
                "low_surprise_count": 0,
                "high_surprise_count": 0,
            }
        # Use the chain with lowest average perplexity
        best = min(self.chains.values(), key=lambda c: c.corpus_perplexity(corpus)["mean"])
        return best.corpus_perplexity(corpus)

    def _selection_weights(self) -> dict[int, float]:
        """The weights _select_chain draws with, normalised.

        Aggregating the per-chain plateau signal has to use the same weights
        generation samples with, or the reported number describes a chain that
        generation rarely draws from.
        """
        raw = {
            order: max(self.chains[order]._contexts_seen, 1) * (1 + order * 0.5)
            for order in self.orders
        }
        total = sum(raw.values())
        if total <= 0:
            n = max(1, len(raw))
            return dict.fromkeys(raw, 1.0 / n)
        return {order: w / total for order, w in raw.items()}

    def snapshot_and_check_plateau(self) -> bool:
        """Check whether the ensemble, as generation samples it, has plateaued.

        This returned ``any(results)`` while setting ``last_js_divergence`` to
        the ``max`` across chains -- the flag came from the most converged chain
        and the number from the least converged one, so the boolean and the
        scalar answered opposite questions about the same object. Measured on
        high-entropy input with orders 0/1/2: returned True (order-0 had
        converged) while reporting JS=0.0886 against order-2's own threshold of
        0.0124. corpus_manager logged "plateau detected (JS=0.0886)" for a chain
        that by this code's own test had not plateaued, and seed_picker -- gating
        on that same field -- evaluated 0.0886 < 0.0124 as False and kept the
        generation rate high. The two consumers of one field disagreed by
        construction.

        Both are now derived from the selection-weighted mean, so the flag and
        the number agree, and the threshold that produced the flag is published
        alongside it.
        """
        results = {
            order: chain.snapshot_and_check_plateau() for order, chain in self.chains.items()
        }
        weights = self._selection_weights()
        self.last_js_divergence = sum(
            weights[order] * self.chains[order].last_js_divergence for order in self.orders
        )
        self.last_plateau_threshold = sum(
            weights[order] * self.chains[order].last_plateau_threshold for order in self.orders
        )
        # A chain that has not yet judged itself (no previous snapshot) carries
        # threshold 0.0; any() still requires at least one chain to have
        # judged itself a plateau. '<=' so a deterministic ensemble can.
        return any(results.values()) and self.last_js_divergence <= self.last_plateau_threshold

    def to_dict(self) -> dict:
        """Serialize all chains to a dict (for StateStore pickle)."""
        data = {
            "orders": self.orders,
            "blend": self.blend,
            "chains": {},
        }
        for order, chain in self.chains.items():
            data["chains"][str(order)] = {
                "order": chain.order,
                "smoothing": chain.smoothing,
                "contexts_seen": chain._contexts_seen,
                "transitions": {
                    ctx.hex(): dict(counts) for ctx, counts in chain.transitions.items()
                },
                "global_freq": dict(chain._global_freq),
            }
        return data

    def from_dict(self, data: dict) -> None:
        """Restore ensemble state, or raise ValueError and keep the current one."""
        restore_atomic(MARKOV_SECTION, data, self._apply_dict, self.to_dict)

    def _apply_dict(self, data: dict) -> None:
        """Restore ensemble state from a serialized dict.

        Handles both legacy single-chain format and ensemble format.
        """
        # Detect format: ensemble has "chains" key, legacy has "transitions"
        if "chains" in data:
            # Ensemble format
            self.orders = data.get("orders", self.orders)
            self.blend = data.get("blend", False)
            self.chains = {}
            for order_str, chain_data in data["chains"].items():
                order = int(order_str)
                chain = MarkovChain(
                    order=order,
                    smoothing=chain_data.get("smoothing", 1e-6),
                    rng=self._rng,
                    alpha_mode=self.alpha_mode,
                )
                chain._contexts_seen = chain_data.get("contexts_seen", 0)
                chain.transitions = collections.defaultdict(collections.Counter)
                for ctx_hex, counts in chain_data.get("transitions", {}).items():
                    ctx = bytes.fromhex(ctx_hex)
                    chain.transitions[ctx] = collections.Counter(
                        {int(k): v for k, v in counts.items()}
                    )
                chain._global_freq = collections.Counter(
                    {int(k): v for k, v in chain_data.get("global_freq", {}).items()}
                )
                self.chains[order] = chain
            self.order = self.orders[0] if self.orders else 0
            self.transitions = self.chains.get(self.order, MarkovChain()).transitions
        else:
            # Legacy single-chain format — upgrade to ensemble
            chain = MarkovChain(
                order=data.get("order", 1),
                smoothing=data.get("smoothing", 1e-6),
                rng=self._rng,
                alpha_mode=self.alpha_mode,
            )
            chain._contexts_seen = data.get("contexts_seen", 0)
            chain.transitions = collections.defaultdict(collections.Counter)
            for ctx_hex, counts in data.get("transitions", {}).items():
                ctx = bytes.fromhex(ctx_hex)
                chain.transitions[ctx] = collections.Counter({int(k): v for k, v in counts.items()})
            self.chains = {chain.order: chain}
            self.orders = [chain.order]
            self.order = chain.order
            self.transitions = chain.transitions

    def save(self, path: str) -> bool:
        """Save all chains to a JSON file (legacy interface)."""
        try:
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, separators=(",", ":"))
            log.info("Markov ensemble saved: %s (%d orders)", path, len(self.chains))
            return True
        except OSError as e:
            log.warning("Failed to save Markov ensemble: %s", e)
            return False

    def load(self, path: str) -> bool:
        """Load ensemble state from a JSON file. Handles legacy format."""
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            log.warning("Failed to load Markov ensemble: %s", e)
            return False
        self.from_dict(data)
        total_ctx = sum(c._contexts_seen for c in self.chains.values())
        log.info(
            "Markov ensemble loaded: %s (%d orders, %d total contexts)",
            path,
            len(self.chains),
            total_ctx,
        )
        return True
