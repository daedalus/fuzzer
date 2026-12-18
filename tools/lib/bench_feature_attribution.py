#!/usr/bin/env python3
"""Feature attribution of persisted seed metadata against a discovery label.

Reads one or more corpus state stores (``StateStore`` -> ``"corpus"`` ->
``"seed_meta"``, written by a normal fuzzing run) and asks, for every numeric
per-seed field already saved, how well it ranks seeds by a binary label.

The label is a saved field binarised at its median (default
``coverage_edges``: a seed that discovered any edge at all), or its ratio over
a denominator (``--per fuzz_count``: edges per fuzzing round, the efficiency
question). This is descriptive attribution, not causation: a factor can rank
seeds well only because it is another view of the same fuzzed count.

Per feature it reports the rank AUC, a permutation p-value and the
Benjamini-Hochberg q-value, then two combinations, the point of the whole
exercise: a product of rank percentiles (what the seed weight does today)
and an additive rank sum oriented by each feature's sign on the *other*
corpora (a crude leave-one-corpus-out, so the sign is not fitted on the data
it scores). When features disagree in direction the product cancels and the
additive wins; that is the failure mode to look for.

Controls run first (Hard Rule 46): AUC invariance under the rank transform,
and the permutation null must straddle 0.5. A failed control aborts with
exit 1 rather than printing numbers nobody should trust.

Usage:
    python tools/bench_feature_attribution.py CORPUS [CORPUS ...]
        [--label coverage_edges] [--per fuzz_count] [--cut median|zero|X]
        [--min-fuzz N] [--exclude f1,f2] [--perms N] [--seed N] [--out CSV]

CORPUS is the corpus directory holding the state file (the one passed as -d).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fuzzer_tool.core.multiple_testing import benjamini_hochberg
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.rank_stats import average_ranks, rank_auc
from fuzzer_tool.core.state_store import StateStore

DEFAULT_LABEL = "coverage_edges"
DEFAULT_PER = "fuzz_count"
DEFAULT_EXCLUDE = ("added_at",)  # wall clock, not a seed heuristic
DEFAULT_PERMS = 200
DEFAULT_SEED = 0
ALPHA = 0.05
# The permutation null must sit around a coin flip, or the AUC is miscomputed.
NULL_MEDIAN_TOL = 0.1
_NULL_Q = (0.05, 0.95)
# Label-mask cells per null-AUC matmul block (8 MiB of pointers): bounds memory.
_NULL_CHUNK_CELLS = 1 << 20


@dataclass
class Dataset:
    """One corpus's feature columns and binary labels, aligned row per seed."""

    features: dict[str, list[float]]
    labels: list[int]
    cut: float = 0.0

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def positives(self) -> int:
        return sum(self.labels)


@dataclass
class Row:
    """One feature's attribution within a corpus."""

    name: str
    auc: float
    p: float
    null_median: float
    q: float = 1.0


@dataclass
class Corpus:
    """Attribution result for one corpus directory."""

    path: Path
    data: Dataset
    rows: list[Row] = field(default_factory=list)
    product_auc: float = float("nan")
    additive_auc: float = float("nan")
    additive_note: str = ""


def load_seed_meta(corpus_dir: Path) -> dict[str, dict]:
    """Saved per-seed metadata from a corpus state store; empty when absent."""
    corpus = StateStore(corpus_dir).get("corpus", {}) or {}
    return corpus.get("seed_meta", {}) or {}


def numeric_fields(meta: dict[str, dict]) -> list[str]:
    """Fields holding an int or float (not bool) in every seed entry."""
    if not meta:
        return []
    names: set[str] | None = None
    for entry in meta.values():
        numeric = {
            k for k, v in entry.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        names = numeric if names is None else names & numeric
    return sorted(names or ())


def build_dataset(
    meta: dict[str, dict],
    label: str = DEFAULT_LABEL,
    per: str | None = DEFAULT_PER,
    cut: str | float = "median",
    min_fuzz: int = 1,
    exclude: tuple[str, ...] = DEFAULT_EXCLUDE,
) -> Dataset:
    """Feature columns and labels from saved seed metadata.

    Label value is ``label`` itself, or ``label / max(per, 1)`` when *per* is
    given. Seeds below *min_fuzz* rounds are dropped (never fuzzed, no
    outcome). The label field and *per* are never their own features.
    """
    seeds = [e for e in meta.values() if e.get(DEFAULT_PER, 0) >= min_fuzz]
    missing = sum(1 for e in seeds if label not in e)
    if missing:
        raise ValueError(f"label field {label!r} missing from {missing} seed entries")
    fields = numeric_fields(meta)
    skipped = set(exclude) | {label, per or DEFAULT_PER}

    features = {name: [float(e[name]) for e in seeds] for name in fields if name not in skipped}
    values = [
        float(e[label]) / max(float(e.get(per, 0)), 1.0) if per else float(e[label]) for e in seeds
    ]

    threshold = _cut_value(values, cut)
    labels = [1 if v > threshold else 0 for v in values]
    return Dataset(features=features, labels=labels, cut=threshold)


def _cut_value(values: list[float], cut: str | float) -> float:
    """Binarisation threshold: ``median`` (balanced), ``zero``, or a number."""
    if isinstance(cut, (int, float)):
        return float(cut)
    if cut == "zero":
        return 0.0
    return float(np.median(values)) if values else 0.0


def rank_pct(column: list[float]) -> list[float]:
    """Rank percentile in (0, 1] with ties averaged; scale-free input to products."""
    if not column:
        return []
    ranks = average_ranks(np.asarray(column, dtype=np.float64)) + 1.0
    return (ranks / len(column)).tolist()


def attribution(
    features: dict[str, list[float]], labels: list[int], perms: int, rng: RandPool
) -> list[Row]:
    """AUC, two-sided permutation p and null median per feature."""
    rows: list[Row] = []
    shuffled = list(labels)
    for name, column in features.items():
        observed = rank_auc(np.asarray(column), np.asarray(labels))
        null = _null_aucs(np.asarray(column, dtype=np.float64), shuffled, perms, rng)
        rows.append(
            Row(
                name=name,
                auc=float(observed),
                p=_perm_p(observed, null),
                null_median=float(np.median(null)) if null else float("nan"),
            )
        )
    _apply_bh(rows)
    return rows


def _null_aucs(column: np.ndarray, shuffled: list[int], perms: int, rng: RandPool) -> list[float]:
    """AUC of *column* under *perms* label shuffles; *shuffled* is shuffled in place.

    Ranks depend on the scores only, so they are computed once and each
    shuffle costs a rank sum over its positives (one matmul for all of them)
    instead of a re-sort. Half-integer rank sums are exact in float64, so the
    values equal per-shuffle ``rank_auc`` bit for bit. Ported from
    hiv_research ``permutation_auc_p``.
    """
    n1 = sum(1 for v in shuffled if v)
    n0 = len(shuffled) - n1
    ranks = average_ranks(column) if n1 and n0 else None

    # Shuffles go through a (chunk, n) mask block, one matmul per block:
    # matmul speed with memory capped at _NULL_CHUNK_CELLS, not perms * n.
    chunk = max(1, _NULL_CHUNK_CELLS // max(1, len(shuffled)))
    sums: list[float] = []
    block: list[list[int]] = []
    for _ in range(perms):
        rng.shuffle(shuffled)
        block.append(list(shuffled))
        if len(block) == chunk:
            sums.extend(_rank_sums(block, ranks))
            block = []
    sums.extend(_rank_sums(block, ranks))
    if ranks is None:
        return [float("nan")] * perms

    # U = positives' 0-based rank sum less its minimum n1 (n1 - 1) / 2.
    return ((np.asarray(sums) - n1 * (n1 - 1) / 2.0) / (n1 * n0)).tolist()


def _rank_sums(block: list[list[int]], ranks: np.ndarray | None) -> list[float]:
    """Positives' rank sum per shuffled label row; nothing when there is no rank."""
    if not block or ranks is None:
        return []
    return (np.asarray(block, dtype=bool) @ ranks).tolist()


def _perm_p(observed: float, null: list[float]) -> float:
    """Two-sided permutation p-value; +1 on both sides (never p = 0)."""
    if not null:
        return 1.0
    extreme = sum(1 for v in null if abs(v - 0.5) >= abs(observed - 0.5) - 1e-12)
    return (1 + extreme) / (1 + len(null))


def _apply_bh(rows: list[Row]) -> None:
    """Fill each row's q-value from the BH correction over the family."""
    corrected = {c.name: c for c in benjamini_hochberg({r.name: r.p for r in rows})}
    for row in rows:
        row.q = corrected[row.name].adjusted if corrected[row.name].adjusted is not None else 1.0


def product_auc(features: dict[str, list[float]], labels: list[int]) -> float:
    """AUC of the product of rank percentiles (the current weight-stack shape)."""
    if len(features) < 2:
        return float("nan")
    cols = [rank_pct(col) for col in features.values()]
    combined = np.ones(len(labels))
    for col in cols:
        combined *= np.asarray(col)
    return float(rank_auc(combined, np.asarray(labels)))


def additive_auc(
    features: dict[str, list[float]], labels: list[int], signs: dict[str, int]
) -> float:
    """AUC of the sign-oriented rank-percentile sum."""
    if not features:
        return float("nan")
    cols = [np.asarray(rank_pct(col)) * signs.get(name, 1) for name, col in features.items()]
    return float(rank_auc(np.sum(cols, axis=0), np.asarray(labels)))


def _cross_corpus_signs(corpora: list[Corpus], skip: int) -> dict[str, int]:
    """Feature sign from the mean AUC on every corpus except *skip*."""
    signs: dict[str, int] = {}
    for name in corpora[skip].data.features:
        others = [
            row.auc
            for i, c in enumerate(corpora)
            if i != skip
            for row in c.rows
            if row.name == name
        ]
        if others:
            signs[name] = 1 if sum(others) / len(others) >= 0.5 else -1
    return signs


def control_failures(data: Dataset, rows: list[Row]) -> list[str]:
    """Hard Rule 46 controls that must pass before any number is trusted.

    - AUC is rank-based, so it must not move under the rank transform.
    - The permutation null must straddle 0.5: a null centred elsewhere means
      the AUC or the shuffle is wrong, not that the feature is a find.
    """
    failures = [
        f"rank invariance: {row.name} AUC moved under rank transform"
        for row in rows
        if row.auc == row.auc  # NaN AUC: one label class absent, nothing to check
        and rank_auc(np.asarray(data.features[row.name]), np.asarray(data.labels)) != row.auc
    ]
    failures.extend(
        f"permutation null: {row.name} median {row.null_median:.3f} not near 0.5"
        for row in rows
        if row.null_median == row.null_median
        and abs(row.null_median - 0.5) > NULL_MEDIAN_TOL  # NaN median: perms=0
    )
    return failures


def _null_interval(rows: list[Row]) -> str:
    values = sorted(r.null_median for r in rows if r.null_median == r.null_median)
    if not values:
        return "n/a"
    lo = values[int(_NULL_Q[0] * (len(values) - 1))]
    hi = values[int(_NULL_Q[1] * (len(values) - 1))]
    return f"[{lo:.2f}, {hi:.2f}]"


def _print_corpus(c: Corpus, failures: list[str]) -> None:
    n, pos = len(c.data), c.data.positives
    print(f"\n== {c.path} (n={n}, positives={pos}, cut={c.data.cut:g}) ==")
    if failures:
        print("  CONTROL FAILED, numbers below are not trustworthy:")
        for msg in failures:
            print(f"    {msg}")
    if not c.rows:
        print("  no numeric features")
        return
    print(f"  {'feature':<28} {'AUC':>5} {'p(perm)':>8} {'q(BH)':>6} {'null med':>8}")
    for r in c.rows:
        print(f"  {r.name:<28} {r.auc:>5.3f} {r.p:>8.3f} {r.q:>6.3f} {r.null_median:>8.3f}")
    print(f"  null medians {_null_interval(c.rows)} (want around 0.5)")
    print(f"  product(rank)   {c.product_auc:.3f}")
    print(f"  additive(rank)  {c.additive_auc:.3f}  {c.additive_note}")


def _write_csv(path: Path, corpora: list[Corpus]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["corpus", "kind", "feature", "auc", "p", "q"])
        for c in corpora:
            for r in c.rows:
                writer.writerow(
                    [c.path, "feature", r.name, f"{r.auc:.6f}", f"{r.p:.6f}", f"{r.q:.6f}"]
                )
            writer.writerow([c.path, "combined", "product", f"{c.product_auc:.6f}", "", ""])
            writer.writerow([c.path, "combined", "additive", f"{c.additive_auc:.6f}", "", ""])


def _parse_corpora(dirs: list[Path], args: argparse.Namespace, rng: RandPool) -> list[Corpus]:
    corpora: list[Corpus] = []
    for directory in dirs:
        meta = load_seed_meta(directory)
        if not meta:
            print(f"warning: no seed metadata under {directory}", file=sys.stderr)
            continue
        data = build_dataset(
            meta,
            label=args.label,
            per=args.per or None,
            cut=args.cut,
            min_fuzz=args.min_fuzz,
            exclude=tuple(args.exclude),
        )
        rows = attribution(data.features, data.labels, args.perms, rng)
        corpora.append(
            Corpus(
                path=directory,
                data=data,
                rows=rows,
                product_auc=product_auc(data.features, data.labels),
            )
        )
    return corpora


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("corpora", nargs="+", type=Path, metavar="CORPUS")
    ap.add_argument("--label", default=DEFAULT_LABEL, help="saved field to binarise")
    ap.add_argument("--per", default=DEFAULT_PER, help="ratio denominator ('' to disable)")
    ap.add_argument("--cut", default="median", help="median | zero | a number")
    ap.add_argument("--min-fuzz", type=int, default=1, help="drop seeds below this fuzz_count")
    ap.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE), help="extra fields to skip")
    ap.add_argument("--perms", type=int, default=DEFAULT_PERMS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, help="CSV output")
    args = ap.parse_args(argv)

    with contextlib.suppress(ValueError):
        args.cut = float(args.cut)
    args.exclude = [e for e in args.exclude.split(",") if e]

    rng = RandPool(args.seed)
    corpora = _parse_corpora(args.corpora, args, rng)
    if not corpora:
        return 1

    failed = False
    for i, c in enumerate(corpora):
        signs = _cross_corpus_signs(corpora, i) if len(corpora) > 1 else {}
        c.additive_auc = additive_auc(c.data.features, c.data.labels, signs)
        c.additive_note = "signs from other corpora" if signs else "in-sample signs (one corpus)"
        failures = control_failures(c.data, c.rows)
        failed |= bool(failures)
        _print_corpus(c, failures)

    if args.out:
        _write_csv(args.out, corpora)
        print(f"\nwrote {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
