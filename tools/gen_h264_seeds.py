#!/usr/bin/env python3
"""Write hand-coded H.264 seeds for inter-prediction paths the other seeds miss.

corpus_mp4.py seeds hold one I-frame each, so weighted prediction, reference
list edits and MMCO start uncovered. Each seed here is a 32x32 Annex B stream
(CAVLC, Main profile, no residual) small enough for the default --max-len:

  SPS PPS | IDR (I_PCM) | P / B pictures, one feature per seed

Usage:
    python tools/gen_h264_seeds.py [--out DIR]

Seeds go to <out>/seeds/ (the layout load_corpus reads), named h264_<feature>.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

# Make the `tools` namespace package importable when run as a script
# (cwd-independent), as in tools/gen_ffmpeg_gst_seeds.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.gen_ffmpeg_gst_seeds import write_seeds  # noqa: E402

from fuzzer_tool.core.mutations.bitrec import se_bits as se  # noqa: E402
from fuzzer_tool.core.mutations.bitrec import ue_bits as ue  # noqa: E402
from fuzzer_tool.core.mutations.h264_ps import START_CODE, escape  # noqa: E402

DEFAULT_OUT = os.path.expanduser("~/fuzzing/corpus_h264")
PREFIX = "h264_"
MAX_SEED_BYTES = 4096  # the fuzzer's default --max-len

MB = 16
SIDE_MBS = 2
SIDE = SIDE_MBS * MB
N_MBS = SIDE_MBS * SIDE_MBS
LUMA_BYTES = MB * MB
PCM_BYTES = LUMA_BYTES * 3 // 2  # 4:2:0
CHROMA_MID = 128

# NAL header bytes: nal_ref_idc << 5 | nal_unit_type.
NAL_SPS, NAL_PPS, NAL_IDR, NAL_REF, NAL_NONREF = 0x67, 0x68, 0x65, 0x41, 0x01

PROFILE_MAIN, LEVEL_5 = 77, 50  # level 5 allows 16 references at this size
NUM_BITS = 8  # frame_num and pic_order_cnt_lsb width
MAX_FRAME_NUM = 1 << NUM_BITS
MAX_REFS = 16
MV_BITS = 14  # log2_max_mv_length in the VUI

S8_MIN, S8_MAX = -128, 127  # weight and offset range
MAX_DENOM = 7  # largest log2_weight_denom


class SliceType(IntEnum):
    """slice_type."""

    P = 0
    B = 1
    I = 2  # noqa: E741


class Bipred(IntEnum):
    """weighted_bipred_idc."""

    AVERAGE = 0
    EXPLICIT = 1
    IMPLICIT = 2


class Direct(IntEnum):
    """direct_spatial_mv_pred_flag."""

    TEMPORAL = 0
    SPATIAL = 1


class Reorder(IntEnum):
    """modification_of_pic_nums_idc."""

    SUB = 0
    ADD = 1
    LONG = 2
    END = 3


class Mmco(IntEnum):
    """memory_management_control_operation."""

    END = 0
    DROP_SHORT = 1
    DROP_LONG = 2
    TO_LONG = 3
    MAX_LONG = 4
    RESET = 5
    SELF_LONG = 6


# I_PCM mb_type: the intra types follow the inter types of each slice type.
PCM_TYPE = {SliceType.P: 30, SliceType.B: 48, SliceType.I: 25}

# One macroblock: PCM samples, an already coded inter MB, or a run of skips.
MbCode = bytes | str | int
Mv = tuple[int, int]  # quarter-pel (x, y); coded as mvd
WeightRow = tuple[int, int]  # weight, offset

ZERO: Mv = (0, 0)
NO_CBP = ue(0)  # coded_block_pattern 0 for inter MBs: no residual follows


@dataclass(frozen=True)
class Weights:
    """pred_weight_table: per list, per ref, (luma, cb, cr) rows."""

    denom: int
    rows: tuple[tuple[tuple[WeightRow, WeightRow, WeightRow], ...], ...]


@dataclass(frozen=True)
class BiWeight:
    """Explicit weights of one bipredicted block, same for all planes."""

    w0: int
    o0: int
    w1: int
    o1: int
    denom: int

    def table(self) -> Weights:
        rows = (((self.w0, self.o0),) * 3,), (((self.w1, self.o1),) * 3,)
        return Weights(self.denom, rows)


@dataclass(frozen=True)
class Slice:
    """One slice; *refs* and *reorder* hold one entry per reference list."""

    kind: SliceType
    mbs: tuple[MbCode, ...]
    first: int = 0
    refs: tuple[int, ...] = (1, 1)
    reorder: tuple[tuple[tuple[int, int], ...], ...] = ((), ())
    weights: Weights | None = None
    direct: Direct = Direct.SPATIAL

    def lists(self) -> int:
        """Reference lists in use: I 0, P 1, B 2."""
        return {SliceType.I: 0, SliceType.P: 1, SliceType.B: 2}[self.kind]


def _u(value: int, width: int) -> str:
    return format(value, f"0{width}b")


def _nal(header: int, bits: str) -> bytes:
    """Frame RBSP *bits*: stop bit, zero pad, emulation prevention."""
    bits += "1"
    bits += "0" * (-len(bits) % 8)
    rbsp = int(bits, 2).to_bytes(len(bits) // 8, "big")
    return b"\0" + START_CODE + bytes([header]) + escape(rbsp)


# ── Macroblocks ───────────────────────────────────────────────────────


def _te(ref: int, n_refs: int) -> str:
    """ref_idx te(v): absent for one ref, one inverted bit for two."""
    if n_refs == 1:
        return ""
    return str(1 - ref) if n_refs == 2 else ue(ref)


def _mvd(*mvs: Mv) -> str:
    return "".join(se(x) + se(y) for x, y in mvs)


def p_mb(mv: Mv = ZERO, ref: int = 0, n_refs: int = 1) -> str:
    """P_L0_16x16."""
    return ue(0) + _te(ref, n_refs) + _mvd(mv) + NO_CBP


def b_mb(mv0: Mv = ZERO, mv1: Mv = ZERO) -> str:
    """B_Bi_16x16 with one reference per list."""
    return ue(3) + _mvd(mv0, mv1) + NO_CBP


B_DIRECT = ue(0) + NO_CBP  # B_Direct_16x16


def code_mbs(kind: SliceType, mbs: tuple[MbCode, ...], bits: str) -> str:
    """Append slice data to the header *bits*.

    P/B slices put mb_skip_run before every coded MB:
      (2, "mb", pcm) -> run=2 mb | run=0 pcm
    """
    run = 0
    parts = [bits]
    size = len(bits)

    for mb in mbs:
        if isinstance(mb, int):
            run += mb
            continue

        code = "" if kind is SliceType.I else ue(run)
        run = 0
        if isinstance(mb, str):
            code += mb
        else:
            if len(mb) != PCM_BYTES:
                raise ValueError(f"PCM macroblock needs {PCM_BYTES} bytes, got {len(mb)}")
            code += ue(PCM_TYPE[kind])
            code += "0" * (-(size + len(code)) % 8)  # pcm_alignment_zero_bit
            code += _u(int.from_bytes(mb, "big"), 8 * PCM_BYTES)

        parts.append(code)
        size += len(code)

    if run:
        parts.append(ue(run))
    return "".join(parts)


def _flat(value: int) -> bytes:
    """PCM macroblock: flat luma, mid chroma."""
    return bytes([value]) * LUMA_BYTES + bytes([CHROMA_MID]) * (PCM_BYTES - LUMA_BYTES)


def _ramp(mb: int) -> bytes:
    """PCM macroblock with gradients, so a wrong vector changes samples."""
    return bytes((7 * i + 31 * (i >> 4) + 53 * mb) & 0xFF for i in range(PCM_BYTES))


IDR_MBS = tuple(_ramp(i) for i in range(N_MBS))


# ── Parameter sets and slice headers ──────────────────────────────────


def _sps(refs: int) -> bytes:
    bits = _u(PROFILE_MAIN, 8) + _u(0, 8) + _u(LEVEL_5, 8)
    bits += ue(0) + ue(NUM_BITS - 4)  # sps id, frame_num width
    bits += ue(0) + ue(NUM_BITS - 4)  # poc type 0, poc lsb width
    bits += ue(refs) + "0"  # no frame_num gaps
    bits += ue(SIDE_MBS - 1) * 2
    bits += "110"  # frame_mbs_only, direct_8x8_inference, no cropping

    # VUI with bitstream_restriction alone: a stated reorder depth keeps the
    # decoder from guessing one and dropping early B pictures.
    bits += "1" + "0" * 8 + "1"
    bits += "1" + ue(0) * 2 + ue(MV_BITS) * 2
    bits += ue(1) + ue(refs)  # num_reorder_frames, max_dec_frame_buffering
    return _nal(NAL_SPS, bits)


def _pps(bipred: Bipred) -> bytes:
    bits = ue(0) * 2 + "00"  # ids, CAVLC, no bottom-field POC
    bits += ue(0) * 3  # one slice group, one default ref per list
    bits += "1" + _u(bipred, 2)  # weighted_pred_flag, weighted_bipred_idc
    bits += se(0) * 3 + "100"  # QPs; deblocking control present
    return _nal(NAL_PPS, bits)


def _ref_lists(s: Slice) -> str:
    """direct flag, num_ref_idx override, ref_pic_list_modification."""
    n = s.lists()
    if n == 0:
        return ""

    bits = str(int(s.direct)) if s.kind is SliceType.B else ""
    bits += "1" + "".join(ue(r - 1) for r in s.refs[:n])
    for edits in s.reorder[:n]:
        bits += "1" if edits else "0"
        if edits:
            bits += "".join(ue(op) + ue(arg) for op, arg in edits) + ue(Reorder.END)
    return bits


def _weight_table(s: Slice) -> str:
    """pred_weight_table; without *weights*, every flag is 0 (identity)."""
    n = s.lists()
    if s.weights is None:
        return ue(0) * 2 + "00" * sum(s.refs[:n])

    bits = ue(s.weights.denom) * 2
    for rows in s.weights.rows[:n]:
        for luma, cb, cr in rows:
            bits += "1" + _mvd(luma) + "1" + _mvd(cb, cr)
    return bits


def _marking(mmco: tuple[tuple[int, ...], ...]) -> str:
    """dec_ref_pic_marking of a non-IDR reference picture."""
    if not mmco:
        return "0"
    ops = "".join(ue(v) for op in mmco for v in op)
    return "1" + ops + ue(Mmco.END)


@dataclass
class Stream:
    """Annex B stream under construction; tracks frame_num across pictures."""

    refs: int = 4
    bipred: Bipred = Bipred.EXPLICIT
    last_num: int = 0  # frame_num of the last reference picture
    out: bytearray = field(default_factory=bytearray)

    def __post_init__(self) -> None:
        self.out += _sps(self.refs) + _pps(self.bipred)

    def idr(self, mbs: tuple[MbCode, ...] = IDR_MBS) -> None:
        """IDR picture, POC 0."""
        self.last_num = 0
        # no_output_of_prior_pics_flag, long_term_reference_flag
        self._emit(NAL_IDR, Slice(SliceType.I, mbs), 0, 0, "00")

    def ref(self, poc: int, *slices: Slice, mmco: tuple[tuple[int, ...], ...] = ()) -> None:
        """Reference picture, one or more slices."""
        num = self.last_num + 1
        for s in slices:
            self._emit(NAL_REF, s, num, poc, _marking(mmco))

        # MMCO 5 makes this picture frame 0 of a new numbering.
        self.last_num = 0 if (Mmco.RESET,) in mmco else num

    def nonref(self, poc: int, *slices: Slice) -> None:
        """Picture no other picture refers to."""
        for s in slices:
            self._emit(NAL_NONREF, s, self.last_num + 1, poc, "")

    def _emit(self, nal: int, s: Slice, num: int, poc: int, marking: str) -> None:
        bits = ue(s.first) + ue(s.kind) + ue(0) + _u(num, NUM_BITS)
        if nal == NAL_IDR:
            bits += ue(0)  # idr_pic_id
        bits += _u(poc, NUM_BITS) + _ref_lists(s)

        explicit = s.kind is SliceType.B and self.bipred is Bipred.EXPLICIT
        if explicit or s.kind is SliceType.P:
            bits += _weight_table(s)

        bits += marking + se(0) + ue(1)  # slice_qp_delta, deblocking off
        self.out += _nal(nal, code_mbs(s.kind, s.mbs, bits))

    def done(self) -> bytes:
        return bytes(self.out)


# ── Seeds ─────────────────────────────────────────────────────────────


def _same(row: WeightRow, denom: int = 0) -> Weights:
    """One L0 reference, *row* on all planes."""
    return Weights(denom, (((row,) * 3,),))


def _p(*mbs: MbCode, **kw) -> Slice:
    return Slice(SliceType.P, mbs or (p_mb(),) * N_MBS, **kw)


def _b(*mbs: MbCode, **kw) -> Slice:
    return Slice(SliceType.B, mbs or (b_mb(),) * N_MBS, **kw)


def _shade(offset: int) -> Slice:
    """Copy of the last reference shifted by *offset*: a cheap distinct ref."""
    return _p(weights=_same((1, offset)))


def flat_bipred(a: int, b: int, w: BiWeight) -> bytes:
    """Flat refs *a* (POC 0) and *b* (POC 4), one weighted B between them."""
    s = Stream(refs=2)
    s.idr((_flat(a),) * N_MBS)
    s.ref(4, _p(*(_flat(b),) * N_MBS))
    s.nonref(2, _b(weights=w.table()))
    return s.done()


def _weightp() -> bytes:
    """P weights and offsets at the signed 8-bit edges, all denominators."""
    s = Stream()
    s.idr()
    edges = ((S8_MIN, S8_MAX), (S8_MAX, S8_MIN), (0, S8_MAX), (-1, S8_MAX), (1, 0), (64, -1))
    poc = 0
    for denom in range(MAX_DENOM + 1):
        poc += 2
        s.ref(poc, _p(weights=_same(edges[denom % len(edges)], denom)))
    return s.done()


def _bipred_edges() -> bytes:
    """Explicit B weights at the edges; some sums leave the spec range."""
    s = Stream()
    s.idr()
    s.ref(20, _shade(-40))
    edges = (
        BiWeight(S8_MAX, S8_MAX, S8_MAX, S8_MAX, 0),
        BiWeight(S8_MIN, S8_MIN, S8_MIN, S8_MIN, 0),
        BiWeight(S8_MAX, S8_MIN, S8_MIN, S8_MAX, MAX_DENOM),
        BiWeight(S8_MIN, S8_MAX, S8_MAX, S8_MIN, MAX_DENOM),
        BiWeight(1, 0, -1, 0, 0),
        BiWeight(0, 1, 0, 0, 3),
    )
    for i, w in enumerate(edges, 1):
        s.nonref(2 * i, _b(weights=w.table()))
    return s.done()


def _uneven_poc(bipred: Bipred) -> bytes:
    """Bipred without a weight table; implicit weights follow POC distance."""
    s = Stream(bipred=bipred)
    s.idr()
    s.ref(40, _shade(-40))
    for poc in (2, 10, 20, 38):
        s.nonref(poc, _b())
    return s.done()


def _ref_reorder() -> bytes:
    """Reordered lists, one picture listed twice with different weights."""
    s = Stream()
    s.idr()
    for poc in (2, 4, 6):
        s.ref(poc, _shade(poc * 5))

    # Current frame_num 4. SUB 2 -> pic 1, ADD 1 -> pic 3, then a full wrap
    # -> pic 3 again: entries 1 and 2 are the same picture.
    edits = ((Reorder.SUB, 2), (Reorder.ADD, 1), (Reorder.SUB, MAX_FRAME_NUM - 1))
    rows = tuple(((1, 10 * i),) * 3 for i in range(4))
    mbs = tuple(p_mb(ref=i, n_refs=4) for i in range(4))
    s.ref(8, _p(*mbs, refs=(4,), reorder=(edits,), weights=Weights(0, (rows,))))

    # Both B lists edited: L0 -> newest, L1 -> oldest still held.
    lists = ((Reorder.SUB, 0),), ((Reorder.SUB, 3),)
    s.nonref(10, _b(reorder=lists, weights=BiWeight(1, 0, -1, 0, 0).table()))
    return s.done()


def _mmco_short() -> bytes:
    """MMCO 1 drops a reference; MMCO 5 clears all and restarts numbering."""
    s = Stream()
    s.idr()
    s.ref(2, _shade(20))
    s.ref(4, _shade(20), mmco=((Mmco.DROP_SHORT, 1),))  # drops the IDR
    s.ref(6, _shade(-30), mmco=((Mmco.DROP_SHORT, 0), (Mmco.DROP_SHORT, 1)))
    s.ref(8, _shade(5), mmco=((Mmco.RESET,),))
    s.ref(2, _shade(5))
    s.ref(4, _shade(5))
    return s.done()


def _mmco_long() -> bytes:
    """Long-term references: MMCO 2, 3, 4, 6, and a list edit that picks one."""
    s = Stream()
    s.idr()
    s.ref(2, _shade(20), mmco=((Mmco.MAX_LONG, 3), (Mmco.TO_LONG, 0, 0)))  # IDR -> long 0
    s.ref(4, _shade(20), mmco=((Mmco.SELF_LONG, 1),))

    pick = ((Reorder.LONG, 0), (Reorder.LONG, 1))
    mbs = tuple(p_mb(ref=i & 1, n_refs=2) for i in range(N_MBS))
    s.ref(6, _p(*mbs, refs=(2,), reorder=(pick,)), mmco=((Mmco.DROP_LONG, 0),))

    s.ref(8, _shade(9), mmco=((Mmco.MAX_LONG, 0),))  # no long-term left
    s.ref(10, _shade(9))
    return s.done()


def _direct(mode: Direct) -> bytes:
    """B_Skip and B_Direct over a moving co-located picture."""
    s = Stream()
    s.idr()
    s.ref(8, _p(p_mb((4, 0)), p_mb((-9, 6)), 1, p_mb((3, -5))))
    s.nonref(2, _b(N_MBS, direct=mode))  # all B_Skip
    s.nonref(4, _b(b_mb((5, 3), (-6, 2)), 2, B_DIRECT, direct=mode))
    s.nonref(6, _b(B_DIRECT, 1, b_mb((1, 1), (2, 2)), B_DIRECT, direct=mode))
    return s.done()


def _partitions() -> bytes:
    """16x8, 8x16 and 8x8 bipred with sub-partitions down to 4x4."""
    s = Stream()
    s.idr()
    s.ref(8, _p(p_mb((2, 1)), N_MBS - 1))

    mvs = ((1, 2), (-3, 1))
    bi_16x8 = ue(20) + _mvd(*mvs, *mvs) + NO_CBP
    bi_8x16 = ue(21) + _mvd(*mvs, *mvs) + NO_CBP
    # sub_mb_type: direct, Bi 8x8, L0 4x4, Bi 4x4. L0 vectors 1+4+4, L1 1+4.
    sub_types = "".join(ue(t) for t in (0, 3, 10, 12))
    small = [(i - 4, 3 - i) for i in range(9)]
    b_8x8 = ue(22) + sub_types + _mvd(*small, *small[:5]) + NO_CBP

    weights = BiWeight(3, -2, -1, 4, 1).table()
    s.nonref(4, _b(bi_16x8, bi_8x16, b_8x8, B_DIRECT, weights=weights))
    return s.done()


def _mv_far() -> bytes:
    """Vectors far outside the picture: edge emulation on every side."""
    s = Stream()
    s.idr()
    far = ((-2047, 3), (4094, -2), (1, 2045), (-2, -4091))
    s.ref(8, _p(*(p_mb(mv) for mv in far)))
    s.nonref(4, _b(*(b_mb(mv, far[3 - i]) for i, mv in enumerate(far))))
    return s.done()


def _pcm_inter() -> bytes:
    """I_PCM inside P and B slices, between inter and skipped MBs."""
    s = Stream()
    s.idr((_ramp(0), _flat(0), _flat(255), _ramp(3)))
    s.ref(4, _p(1, _ramp(5), p_mb((2, 2)), 1))
    s.nonref(2, _b(b_mb(), 1, _ramp(9), B_DIRECT))
    return s.done()


def _refs16() -> bytes:
    """Sixteen references, then lists of 16 whose last entries are used."""
    s = Stream(refs=MAX_REFS)
    s.idr()
    for i in range(1, MAX_REFS):
        s.ref(2 * i, _shade(3 * i))

    rows = tuple(((1, i - 8),) * 3 for i in range(MAX_REFS))
    mbs = tuple(p_mb(ref=r, n_refs=MAX_REFS) for r in (0, 7, 14, 15))
    s.ref(2 * MAX_REFS, _p(*mbs, refs=(MAX_REFS,), weights=Weights(0, (rows,))))
    return s.done()


def _multislice() -> bytes:
    """One slice per MB, each with its own weights and slice type."""
    s = Stream()
    s.idr()
    s.ref(8, *(_p(p_mb(), first=i, weights=_same((1, 20 * i))) for i in range(N_MBS)))

    minus = BiWeight(1, 0, -1, 0, 0).table()
    s.nonref(
        4,
        _b(b_mb(), first=0, weights=minus),
        _p(p_mb((4, 4)), first=1),
        Slice(SliceType.I, (_ramp(2),), first=2),
        _b(b_mb((4, 0), (0, 4)), first=3, weights=BiWeight(2, 0, 2, 0, 1).table()),
    )
    return s.done()


SEEDS: dict[str, Callable[[], bytes]] = {
    "weightp": _weightp,
    "bipred_average": lambda: _uneven_poc(Bipred.AVERAGE),
    "bipred_edges": _bipred_edges,
    "bipred_implicit": lambda: _uneven_poc(Bipred.IMPLICIT),
    "ref_reorder": _ref_reorder,
    "mmco_short": _mmco_short,
    "mmco_long": _mmco_long,
    "direct_spatial": lambda: _direct(Direct.SPATIAL),
    "direct_temporal": lambda: _direct(Direct.TEMPORAL),
    "partitions": _partitions,
    "mv_far": _mv_far,
    "pcm_inter": _pcm_inter,
    "refs16": _refs16,
    "multislice": _multislice,
}


def generate(seeds_dir: Path) -> list[Path]:
    """Write every seed to *seeds_dir*; their paths."""
    seeds_dir.mkdir(parents=True, exist_ok=True)
    write_seeds(str(seeds_dir), SEEDS, prefix=PREFIX)
    return [seeds_dir / f"{PREFIX}{name}" for name in SEEDS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help="corpus root; seeds go to <out>/seeds/ (default: %(default)s)",
    )
    args = ap.parse_args()

    written = generate(Path(args.out) / "seeds")
    print(f"[*] {len(written)} H.264 seeds in {args.out}/seeds/")


if __name__ == "__main__":
    main()
