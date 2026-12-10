"""Homology-mapped cross-seed edits: ``align_splice`` and ``align_xplant``.

``splice`` and ``splice_diff_located`` cut both seeds at positional offsets, so
one insert makes every later byte of the donor a mismatch. These align the pair
first (``core/align_chain``) and cut only at matched offsets::

    data   HEADER ....... BODY-BODY-BODY
    donor  HEADER ..XTRA.. BODY-BODY-BODY-TAIL
                  cut i ──► j = to_b(i)         out = data[:i] + donor[j:]

- ``align_splice``: one cut, ``data[:i] + donor[j:]``.
- ``align_xplant``: two cuts; the donor span ``[j1:j2]`` replaces the data span
  ``[i1:i2]``. The spans can differ in length (an inserted or dropped chunk).

Cost: one alignment per (data, donor) pair, bounded by ``OP_MAX_CELLS``, kept in
a small LRU. Pairs with no shared run of ``MIN_RUN`` bytes decline.

Donors are drawn uniformly from the corpus; ``--splice-donor gravity`` lives on
``OperatorEngine`` and does not reach class-based mutators.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, cast

from fuzzer_tool.core.align_chain import Homology, Span, align_global
from fuzzer_tool.core.mutator_interface import MutationContext, MutatorBase
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.core.rand_pool import RandPool

# DP table per alignment (~256 x 256): a few ms on a cache miss.
OP_MAX_CELLS = 1 << 16

# Larger inputs are not aligned inline.
_MAX_BYTES = 1 << 16

# Donors sampled per call before declining.
_DONOR_TRIES = 4

# Cached pairs, and the largest pair (bytes) worth keeping.
_CACHE_MAX = 64
_CACHE_PAIR_BYTES = 1 << 17

_CACHE: OrderedDict[tuple[bytes, bytes], Homology] = OrderedDict()


def _homology(data: bytes, donor: bytes) -> Homology:
    """Homology of *data* against *donor*, memoised per pair."""
    key = (data, donor)
    hom = _CACHE.get(key)
    if hom is not None:
        _CACHE.move_to_end(key)
        return hom

    hom = Homology.of(align_global(data, donor, max_cells=OP_MAX_CELLS))
    if len(data) + len(donor) > _CACHE_PAIR_BYTES:
        return hom

    _CACHE[key] = hom
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)

    return hom


class _AlignMutator(MutatorBase):
    """Draws donors and maps cuts; subclasses build the output from the cuts."""

    category = "structural"

    def is_available(self, context: MutationContext, data: bytes) -> bool:
        return len(context.corpus) >= 2 and 0 < len(data) <= _MAX_BYTES

    def mutate(
        self,
        data: bytes,
        rng: RandPool,
        max_len: int = 0,
        *,
        context: MutationContext | None = None,
        **ctx: Any,
    ) -> bytes | None:
        if context is None or not self.is_available(context, data):
            return None

        data = bytes(data)
        corpus = context.corpus
        for _ in range(_DONOR_TRIES):
            donor = bytes(corpus[rng.randint(0, len(corpus) - 1)])
            if donor == data or not donor or len(donor) > _MAX_BYTES:
                continue

            out = self._edit(data, donor, _homology(data, donor), rng)
            if out is None or out == data:
                continue

            return out[:max_len] if max_len else out

        return None

    def _edit(self, data: bytes, donor: bytes, hom: Homology, rng: RandPool) -> bytes | None:
        raise NotImplementedError


class AlignSpliceMutator(_AlignMutator):
    """``data[:i] + donor[j:]`` with ``j`` the donor offset homologous to ``i``."""

    name = "align_splice"

    def _edit(self, data: bytes, donor: bytes, hom: Homology, rng: RandPool) -> bytes | None:
        cut = hom.pick(rng)
        if cut is None:
            return None

        i, j = cut
        return data[:i] + donor[j:]


class AlignXplantMutator(_AlignMutator):
    """Replace a span of *data* by the homologous span of the donor."""

    name = "align_xplant"

    def _edit(self, data: bytes, donor: bytes, hom: Homology, rng: RandPool) -> bytes | None:
        first = hom.pick(rng)
        if first is None:
            return None

        # Non-empty runs: the second pick is never None.
        second = cast("Span", hom.pick(rng))
        (i1, j1), (i2, j2) = sorted((first, second))
        return data[:i1] + donor[j1:j2] + data[i2:]


def _register() -> None:
    for mutator in (AlignSpliceMutator(), AlignXplantMutator()):
        if mutator.name not in REGISTRY.names():
            REGISTRY.register_mutator(mutator)


_register()

__all__ = ["AlignSpliceMutator", "AlignXplantMutator"]
