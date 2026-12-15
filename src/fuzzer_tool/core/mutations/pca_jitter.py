"""Corpus-conditioned PCA jitter: mutate along the corpus's own directions.

Independent byte noise moves one byte at a time, off the manifold the corpus
occupies. This operator projects the input into the content model's latent
space, perturbs each principal coordinate by a fraction of its own spread,
reconstructs, and writes the result back only where the format table says
``data``::

    data ──project──> z ──z + scale * sigma * N(0, 1)──> z'
         ──reconstruct──> L bytes, clip [0,1], *255, round
         ──splice into `data` fields only──> same-length output

Magic, length, CRC and padding fields keep their original bytes, so the
mutated input stays structurally valid; without a field table the operator
declines rather than corrupting headers.

The model is :class:`fuzzer_tool.core.content_density.ContentDensity`, owned by
the ``--content-novelty-seed`` arm (``core/schedulers/seed_content_novelty.py``);
this operator is available only while that model is fitted.

Handover: ``docs/handover/handover_content_density_port_2026-12-14.md`` (C2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

#: Shorter inputs have no structure worth preserving.
MIN_LEN = 8


class JitterScale(Enum):
    """Perturbation size in units of each component's standard deviation."""

    SMALL = 0.5
    MEDIUM = 1.0
    LARGE = 2.0


@dataclass(frozen=True)
class FieldSpan:
    """One format field: offsets are byte positions in the seed."""

    offset: int
    width: int
    field_type: str


def _coerce_fields(fields: Any) -> list[FieldSpan]:
    """Accept FieldSpan, dicts, or duck-typed hypothesis objects; skip junk."""
    try:
        items = list(fields or ())
    except TypeError:
        return []
    out = []
    for item in items:
        try:
            if isinstance(item, dict):
                offset, width = item["offset"], item["width"]
                kind = item.get("field_type") or item.get("type") or "unknown"
            else:
                offset, width = item.offset, item.width
                kind = getattr(item, "field_type", "unknown")
            out.append(FieldSpan(int(offset), int(width), str(kind)))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return out


def data_mask(fields: Any, n: int) -> np.ndarray | None:
    """Boolean mask of ``[0, n)`` inside a ``data`` field, or None if none.

    Overlapping fields union; spans are clipped to the input.
    """
    mask = np.zeros(n, dtype=bool)
    for span in _coerce_fields(fields):
        if span.field_type != "data":
            continue
        lo, hi = max(0, span.offset), min(n, span.offset + span.width)
        if lo < hi:
            mask[lo:hi] = True
    return mask if mask.any() else None


def _randn(rng: Any, n: int) -> np.ndarray:
    """Standard normals via Box-Muller over RandPool draws.

    Same math as ``op_cmaes._randn``: both Box-Muller branches are kept so one
    uniform pair yields two normals, and ``log1p(-u)`` needs no ``log(0)``
    guard.
    """
    pairs = (n + 1) // 2
    u = rng.random_list(2 * pairs)
    u1 = np.array(u[0::2], dtype=float)
    theta = (2.0 * math.pi) * np.array(u[1::2], dtype=float)
    radius = np.sqrt(-2.0 * np.log1p(-u1))
    out = np.empty(2 * pairs)
    np.multiply(radius, np.cos(theta), out=out[:pairs])
    np.multiply(radius, np.sin(theta), out=out[pairs:])
    return out[:n]


def pca_jitter(
    data: bytes,
    model: Any,
    rng: Any,
    fields: Any = None,
    scale: JitterScale = JitterScale.MEDIUM,
) -> bytes | None:
    """Jitter *data* along the model's principal directions; None to decline.

    Args:
        data: Input bytes; the output has the same length.
        model: A fitted ``ContentDensity`` (None or unfitted declines).
        rng: A ``RandPool`` (Box-Muller reads ``random_list``).
        fields: Format fields (FieldSpan, dicts, or hypotheses) marking
            which offsets may change. No ``data`` span declines.
        scale: Perturbation size.

    Returns:
        The spliced bytes, or None when nothing could change.
    """
    if model is None or not model.fitted or len(data) < MIN_LEN:
        return None
    mask = data_mask(fields, len(data))
    if mask is None:
        return None

    z = model.project(data)
    if z is None:
        return None
    z = z + scale.value * model.component_sigma() * _randn(rng, z.size)
    recon = np.frombuffer(model.reconstruct(z), dtype=np.uint8)

    span = min(len(data), recon.size)
    out = np.frombuffer(data, dtype=np.uint8).copy()
    writable = mask[:span]
    out[:span][writable] = recon[:span][writable]
    result = out.tobytes()
    return None if result == data else result
