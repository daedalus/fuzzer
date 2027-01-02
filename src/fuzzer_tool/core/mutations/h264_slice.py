"""H.264 slice-header mutator (FFmpeg ``h264_slice.c``, ``h264_refs.c``).

``h264_ps_mutate`` edits the PPS alone, so a changed ``weighted_bipred_idc``
makes every slice header misparse. This op reads a slice header with the
SPS/PPS in force, makes one edit that keeps the syntax consistent and writes
it back in front of the untouched slice data:

  Annex B slice ──unescape──► RBSP ──parse (SPS, PPS)──► sections | data
    head | counts | reorder | weights | marking | tail
                      one edit
  spliced back ◄──escape──── sections + realigned data + stop bit

A header that changes length shifts the data. CAVLC does not care; CABAC
data and a leading I_PCM macroblock are byte-aligned, so their padding is
recomputed. I_PCM behind a coded MB is not tracked and desyncs.

Declined: slice groups, scaling matrices in the SPS (``parse_ps`` stops
there), slices whose parameter sets are missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TypeVar, cast

from fuzzer_tool.core.mutations.bitrec import (
    BitReader,
    Field,
    FieldParser,
    Kind,
    field_bits,
)
from fuzzer_tool.core.mutations.h264_ps import (
    FORBIDDEN_BIT,
    NAL_TYPE_MASK,
    PPS_TYPE,
    SE_EDGES,
    SPS_TYPE,
    UE_EDGES,
    escape,
    parse_ps,
    sniff_h264_ps,
    unescape,
)
from fuzzer_tool.core.rand_pool import RandPool

SLICE_TYPE, IDR_TYPE = 1, 5  # nal_unit_type
REF_IDC_SHIFT = 5
P, B, I, SP, SI = range(5)  # noqa: E741  (slice_type % 5)
N_SLICE_KINDS = 5

MAX_REFS = 32  # fields: twice the 16 frames
MAX_PS_ID = 255
# Bytes parsed per unit. The largest legal header (two 32-entry weight tables)
# is under 1 KiB; the cap keeps a megabyte slice from becoming a bit string.
HEAD_BYTES = 2048
PS_BYTES = 512

COLOUR_444, MONOCHROME = 3, 0
EXPLICIT = 1  # weighted_bipred_idc
BIPRED_MODES = (0, 1, 2)
REORDER_END = 3
MMCO_END = 0
MMCO_ARGS = (0, 1, 1, 2, 1, 0, 1)  # arguments of MMCO 0-6
DEBLOCK_OFF = 1
# I_PCM mb_type: the intra types follow the inter types of each slice kind.
PCM_TYPE = {P: 30, SP: 30, B: 48, I: 25, SI: 26}

WEIGHT_EDGES = (-128, 127, -1, 1, 0, 64, 128, -129)  # last two: past int8
DENOM_EDGES = (7, 8, 0, 1, 5)  # 8: past the limit
REF_EDGES = (0, 1, 2, 3, 15, 16, 31, 32, 255, 65535, 2**32 - 2)
COUNT_EDGES = (0, 1, 2, 15, 16, 31, 32)  # 32: one past MAX_REFS
DEBLOCK_MODES = (0, 1, 2, 3)  # 3: undefined
DEBLOCK_EDGES = (-6, 6, 0, -7, 7)
MAX_LIST_EDITS = 4

# Fields whose value decides which fields follow: only structured edits
# change them. slice_type also selects the macroblock syntax.
STRUCTURAL = frozenset(
    {
        "slice_type",
        "field_pic_flag",
        "num_ref_idx_active_override_flag",
        "num_ref_idx_l0_active_minus1",
        "num_ref_idx_l1_active_minus1",
        "ref_pic_list_modification_flag",
        "modification_of_pic_nums_idc",
        "luma_weight_flag",
        "chroma_weight_flag",
        "adaptive_ref_pic_marking_mode_flag",
        "memory_management_control_operation",
        "disable_deblocking_filter_idc",
    }
)
WEIGHT_FIELDS = frozenset({"luma_weight", "luma_offset", "chroma_weight", "chroma_offset"})

_UNIT = re.compile(rb"\x00\x00\x01(.)", re.DOTALL)
_SLICE_UNIT = re.compile(rb"\x00\x00\x01[\x01\x21\x41\x61\x05\x25\x45\x65]")

_T = TypeVar("_T")
Ps = dict[str, int]  # parameter set: field name -> value


class Edit(IntEnum):
    """One structure-keeping header edit."""

    SCALAR = 0
    COUNTS = 1
    REORDER = 2
    WEIGHTS = 3
    MARKING = 4
    DEBLOCK = 5
    PRED_MODE = 6


class DataKind(IntEnum):
    """How slice data depends on its bit position."""

    PLAIN = 0  # CAVLC: none
    CABAC = 1  # cabac_alignment_one_bit, then bytes
    PCM = 2  # first coded MB is I_PCM: zero pad, then bytes


@dataclass(frozen=True)
class Span:
    """Payload of one NAL unit, without header byte and trailing zeros."""

    start: int
    end: int


@dataclass(frozen=True)
class SliceRef(Span):
    """A slice and the parameter sets in force where it stands."""

    nal: int
    pps_map: dict[int, tuple[Span, Ps]]
    sps_map: dict[int, Ps]


@dataclass
class Header:
    """Parsed slice header; ``fields()`` is bitstream order."""

    kind: int
    idr: bool
    pps: Ps
    pps_span: Span
    chroma: bool  # weight table carries chroma rows
    head: list[Field]
    counts: list[Field]
    reorder: list[list[Field]]  # one per reference list
    denoms: list[Field]
    rows: list[list[list[Field]]]  # [list][ref] -> flags and weights
    marking: list[Field]
    tail: list[Field]
    data: DataKind = DataKind.PLAIN
    size: int = 0  # header bits as parsed
    pcm_at: int = 0  # data offset where the I_PCM padding starts

    def fields(self) -> list[Field]:
        out = [*self.head, *self.counts]
        for edits in self.reorder:
            out += edits
        out += self.denoms
        for rows in self.rows:
            for row in rows:
                out += row
        return [*out, *self.marking, *self.tail]

    def lists(self) -> int:
        return n_lists(self.kind)


def n_lists(kind: int) -> int:
    """Reference lists in use: I/SI 0, P/SP 1, B 2."""
    if kind == B:
        return 2
    return 1 if kind in (P, SP) else 0


def _u(name: str, value: int, width: int = 1) -> Field:
    return Field(name, Kind.FIXED, width, value)


def _ue(name: str, value: int) -> Field:
    return Field(name, Kind.UE, 0, value)


def _se(name: str, value: int) -> Field:
    return Field(name, Kind.SE, 0, value)


# ── Units ─────────────────────────────────────────────────────────────


def _read_ps(nal_type: int, data: bytes, span: Span) -> Ps | None:
    parsed = parse_ps(nal_type, unescape(data[span.start : min(span.end, span.start + PS_BYTES)]))
    return None if parsed is None else {f.name: f.value for f in parsed[0]}


def _add_ps(table: dict[int, _T], ps: Ps, key: str, value: _T) -> dict[int, _T]:
    """*table* plus one set; a new dict, since earlier slices hold the old one."""
    if ps.get(key, MAX_PS_ID + 1) > MAX_PS_ID:
        return table
    return {**table, ps[key]: value}


def find_slices(data: bytes) -> list[SliceRef]:
    """Every slice unit with the SPS/PPS sent before it (last one wins)."""
    pps_map: dict[int, tuple[Span, Ps]] = {}
    sps_map: dict[int, Ps] = {}
    found: list[SliceRef] = []
    units = list(_UNIT.finditer(data))

    for i, m in enumerate(units):
        start = m.end()
        end = units[i + 1].start() if i + 1 < len(units) else len(data)
        nal = data[start - 1]
        nal_type = nal & NAL_TYPE_MASK
        if nal & FORBIDDEN_BIT or nal_type not in (SLICE_TYPE, IDR_TYPE, SPS_TYPE, PPS_TYPE):
            continue

        while end > start and data[end - 1] == 0:
            end -= 1
        span = Span(start, end)
        if nal_type in (SLICE_TYPE, IDR_TYPE):
            found.append(SliceRef(start, end, nal, pps_map, sps_map))
            continue

        ps = _read_ps(nal_type, data, span)
        if ps is None:
            continue
        if nal_type == SPS_TYPE:
            sps_map = _add_ps(sps_map, ps, "seq_parameter_set_id", ps)
        else:
            pps_map = _add_ps(pps_map, ps, "pic_parameter_set_id", (span, ps))
    return found


# ── Parse ─────────────────────────────────────────────────────────────


@dataclass
class _Parser:
    """Slice-header reader; each method returns the fields it consumed."""

    p: FieldParser
    sps: Ps
    pps: Ps
    nal: int
    kind: int
    mark: int = 0
    refs: list[int] = field(default_factory=list)

    def _cut(self) -> list[Field]:
        out = self.p.fields[self.mark :]
        self.mark = len(self.p.fields)
        return out

    def head(self) -> list[Field]:
        """frame_num to direct_spatial_mv_pred_flag."""
        p, sps = self.p, self.sps
        if sps.get("separate_colour_plane_flag"):
            p.u("colour_plane_id", 2)
        p.u("frame_num", sps["log2_max_frame_num_minus4"] + 4)

        frame = True
        if not sps["frame_mbs_only_flag"] and p.u("field_pic_flag", 1):
            p.u("bottom_field_flag", 1)
            frame = False
        if self.nal & NAL_TYPE_MASK == IDR_TYPE:
            p.ue("idr_pic_id")

        self._poc(frame)
        if self.pps["redundant_pic_cnt_present_flag"]:
            p.ue("redundant_pic_cnt")
        if self.kind == B:
            p.u("direct_spatial_mv_pred_flag", 1)
        return self._cut()

    def _poc(self, frame: bool) -> None:
        p, sps = self.p, self.sps
        both = frame and self.pps["bottom_field_pic_order_in_frame_present_flag"]
        poc_type = sps["pic_order_cnt_type"]
        if poc_type == 0:
            p.u("pic_order_cnt_lsb", sps["log2_max_pic_order_cnt_lsb_minus4"] + 4)
            if both:
                p.se("delta_pic_order_cnt_bottom")
        elif poc_type == 1 and not sps["delta_pic_order_always_zero_flag"]:
            p.se("delta_pic_order_cnt_0")
            if both:
                p.se("delta_pic_order_cnt_1")

    def counts(self) -> list[Field]:
        n = n_lists(self.kind)
        self.refs = [self.pps[f"num_ref_idx_l{i}_default_active_minus1"] + 1 for i in range(n)]
        if n and self.p.u("num_ref_idx_active_override_flag", 1):
            self.refs = [self.p.ue(f"num_ref_idx_l{i}_active_minus1") + 1 for i in range(n)]
        if max(self.refs, default=0) > MAX_REFS + 1:  # +1: COUNT_EDGES writes it
            raise ValueError("reference count out of range")
        return self._cut()

    def reorder(self) -> list[list[Field]]:
        out = []
        for _ in range(n_lists(self.kind)):
            more = self.p.u("ref_pic_list_modification_flag", 1)
            while more:
                op = self.p.ue("modification_of_pic_nums_idc")
                if op > REORDER_END:
                    raise ValueError("unknown list modification")
                more = op != REORDER_END
                if more:
                    self.p.ue("modification_arg")
            out.append(self._cut())
        return out

    def weights(self, chroma: bool) -> tuple[list[Field], list[list[list[Field]]]]:
        if not explicit(self.kind, self.pps):
            return [], []
        self.p.ue("luma_log2_weight_denom")
        if chroma:
            self.p.ue("chroma_log2_weight_denom")
        denoms = self._cut()
        return denoms, [[self._row(chroma) for _ in range(n)] for n in self.refs]

    def _row(self, chroma: bool) -> list[Field]:
        for plane, pairs in (("luma", 1), ("chroma", 2))[: 1 + chroma]:
            if self.p.u(f"{plane}_weight_flag", 1):
                for _ in range(pairs):
                    self.p.se(f"{plane}_weight")
                    self.p.se(f"{plane}_offset")
        return self._cut()

    def marking(self) -> list[Field]:
        p = self.p
        if not self.nal >> REF_IDC_SHIFT:
            return []
        if self.nal & NAL_TYPE_MASK == IDR_TYPE:
            p.u("no_output_of_prior_pics_flag", 1)
            p.u("long_term_reference_flag", 1)
            return self._cut()

        more = p.u("adaptive_ref_pic_marking_mode_flag", 1)
        while more:
            more = p.ue("memory_management_control_operation")
            if more >= len(MMCO_ARGS):
                raise ValueError("unknown MMCO")
            for _ in range(MMCO_ARGS[more]):
                p.ue("mmco_arg")
        return self._cut()

    def tail(self) -> list[Field]:
        p = self.p
        if self.pps["entropy_coding_mode_flag"] and self.kind not in (I, SI):
            p.ue("cabac_init_idc")
        p.se("slice_qp_delta")
        if self.kind == SP:
            p.u("sp_for_switch_flag", 1)
        if self.kind in (SP, SI):
            p.se("slice_qs_delta")
        if (
            self.pps["deblocking_filter_control_present_flag"]
            and p.ue("disable_deblocking_filter_idc") != DEBLOCK_OFF
        ):
            p.se("slice_alpha_c0_offset_div2")
            p.se("slice_beta_offset_div2")
        return self._cut()


def explicit(kind: int, pps: Ps) -> bool:
    """A pred_weight_table follows in slices of *kind*."""
    if kind == B:
        return pps["weighted_bipred_idc"] == EXPLICIT
    return kind in (P, SP) and bool(pps["weighted_pred_flag"])


def _pcm_first(reader: BitReader, kind: int) -> bool:
    """True when the first coded MB is I_PCM; *reader* ends past mb_type."""
    try:
        if kind not in (I, SI):
            reader.ue()  # mb_skip_run
        return reader.ue() == PCM_TYPE[kind]
    except ValueError:
        return False  # truncated slice data


def _locate(head: Header, reader: BitReader, sps: Ps) -> None:
    """Set how the slice data must be realigned after an edit."""
    if head.pps["entropy_coding_mode_flag"]:
        head.data = DataKind.CABAC
        return
    if sps.get("mb_adaptive_frame_field_flag"):
        return  # mb_field_decoding_flag comes first: I_PCM not tracked

    begin = reader.pos
    if _pcm_first(reader, head.kind):
        head.data = DataKind.PCM
        head.pcm_at = reader.pos - begin


def parse_slice(data: bytes, s: SliceRef) -> Header | None:
    """Header of slice *s*, or None when it does not parse."""
    p = FieldParser(unescape(data[s.start : min(s.end, s.start + HEAD_BYTES)]))
    try:
        p.ue("first_mb_in_slice")
        kind = p.ue("slice_type") % N_SLICE_KINDS
        pps_span, pps = s.pps_map[p.ue("pic_parameter_set_id")]
        sps = s.sps_map[pps["seq_parameter_set_id"]]

        r = _Parser(p, sps, pps, s.nal, kind)
        idc = sps.get("chroma_format_idc", 1)
        chroma = idc != MONOCHROME and not sps.get("separate_colour_plane_flag")
        head, counts, reorder = r.head(), r.counts(), r.reorder()
        denoms, rows = r.weights(chroma)
        marking, tail = r.marking(), r.tail()
    except (ValueError, KeyError):
        return None  # truncated, a bad codeword, or a set that is not there

    idr = s.nal & NAL_TYPE_MASK == IDR_TYPE
    out = Header(
        kind, idr, pps, pps_span, chroma, head, counts, reorder, denoms, rows, marking, tail
    )
    out.size = p.reader.pos
    _locate(out, p.reader, sps)
    return out


# ── Write back ────────────────────────────────────────────────────────


def _realign(head: Header, new_size: int, rest: str) -> str:
    """Slice data *rest* with its alignment padding fit to *new_size*."""
    if head.data is DataKind.PLAIN:
        return rest
    at = head.pcm_at
    fill = "1" if head.data is DataKind.CABAC else "0"
    old_pad = -(head.size + at) % 8
    return rest[:at] + fill * (-(new_size + at) % 8) + rest[at + old_pad :]


def _payload(bits: str) -> bytes:
    """NAL payload of RBSP *bits*: stop bit, zero pad, emulation prevention."""
    bits += "1"
    bits += "0" * (-len(bits) % 8)
    return escape(int(bits, 2).to_bytes(len(bits) // 8, "big"))


def _rbsp_bits(data: bytes, span: Span) -> str:
    """Payload bits without the stop bit. int -> binary is linear."""
    rbsp = unescape(data[span.start : span.end])
    bits = format(int.from_bytes(rbsp, "big"), f"0{8 * len(rbsp)}b").rstrip("0")
    return bits[:-1]


def _slice_payload(data: bytes, s: Span, head: Header) -> bytes:
    """New payload of slice *s*: *head* in front of the old slice data."""
    bits = field_bits(head.fields())
    rest = _rbsp_bits(data, s)[head.size :]
    return _payload(bits + _realign(head, len(bits), rest))


def rebuild(data: bytes, s: Span, head: Header) -> bytes:
    """*data* with the header of slice *s* rewritten from *head*."""
    return data[: s.start] + _slice_payload(data, s, head) + data[s.end :]


# ── Edits ─────────────────────────────────────────────────────────────


def scalars(head: Header) -> list[Field]:
    """Fields an edge value cannot desync."""
    return [f for f in head.fields() if f.name not in STRUCTURAL]


def _pick(rng: RandPool, values: list[int] | tuple[int, ...]) -> int:
    return cast("int", rng.choice(values))


def _other(values: tuple[int, ...], current: int, rng: RandPool) -> int:
    """An edge that differs from *current*."""
    return _pick(rng, [v for v in values if v != current])


def _scalar(head: Header, rng: RandPool) -> None:
    fields = scalars(head)
    f = fields[rng.randint(0, len(fields) - 1)]
    if f.name in WEIGHT_FIELDS:
        f.value = _other(WEIGHT_EDGES, f.value, rng)
    elif f.kind is Kind.FIXED:
        f.value ^= rng.randint(1, (1 << f.width) - 1) if f.width > 1 else 1
    else:
        f.value = _other(UE_EDGES if f.kind is Kind.UE else SE_EDGES, f.value, rng)


def _flat_row(chroma: bool) -> list[Field]:
    """Table entry without weights."""
    return [_u("luma_weight_flag", 0), _u("chroma_weight_flag", 0)][: 1 + chroma]


def _counts(head: Header, rng: RandPool) -> None:
    """New list sizes; the weight table is cut or padded to match."""
    sizes = [f.value for f in head.counts[1:]]
    sizes += [-1] * (head.lists() - len(sizes))  # -1: PPS default in force
    sizes = [_other(COUNT_EDGES, n, rng) for n in sizes]
    head.counts = [_u("num_ref_idx_active_override_flag", 1)]
    head.counts += [_ue(f"num_ref_idx_l{i}_active_minus1", n) for i, n in enumerate(sizes)]

    for i, rows in enumerate(head.rows):
        want = sizes[i] + 1
        pad = [_flat_row(head.chroma) for _ in range(want - len(rows))]
        head.rows[i] = rows[:want] + pad


def _reorder(head: Header, rng: RandPool) -> None:
    """Replace one list's modifications by 1-4 drawn ones."""
    at = rng.randint(0, 1) if len(head.reorder) > 1 else 0
    edits = [_u("ref_pic_list_modification_flag", 1)]
    for _ in range(rng.randint(1, MAX_LIST_EDITS)):
        edits.append(_ue("modification_of_pic_nums_idc", rng.randint(0, REORDER_END - 1)))
        edits.append(_ue("modification_arg", _pick(rng, REF_EDGES)))
    edits.append(_ue("modification_of_pic_nums_idc", REORDER_END))
    head.reorder[at] = edits


def _drawn_row(chroma: bool, rng: RandPool) -> list[Field]:
    """Table entry with one drawn (weight, offset) on every plane."""
    w, o = _pick(rng, WEIGHT_EDGES), _pick(rng, WEIGHT_EDGES)
    row = [_u("luma_weight_flag", 1), _se("luma_weight", w), _se("luma_offset", o)]
    if chroma:
        row.append(_u("chroma_weight_flag", 1))
        row += [_se("chroma_weight", w), _se("chroma_offset", o)] * 2
    return row


def _weights(head: Header, rng: RandPool) -> None:
    """Draw a whole table: one denominator, a row per reference."""
    denom = _pick(rng, DENOM_EDGES)
    head.denoms = [_ue("luma_log2_weight_denom", denom)]
    if head.chroma:
        head.denoms.append(_ue("chroma_log2_weight_denom", denom))

    sizes = [f.value for f in head.counts[1:]] or [
        head.pps[f"num_ref_idx_l{i}_default_active_minus1"] for i in range(head.lists())
    ]
    head.rows = [[_drawn_row(head.chroma, rng) for _ in range(n + 1)] for n in sizes]


def _marking(head: Header, rng: RandPool) -> None:
    """Replace dec_ref_pic_marking by 1-4 drawn MMCOs."""
    ops = [_u("adaptive_ref_pic_marking_mode_flag", 1)]
    for _ in range(rng.randint(1, MAX_LIST_EDITS)):
        op = rng.randint(1, len(MMCO_ARGS) - 1)
        ops.append(_ue("memory_management_control_operation", op))
        ops += [_ue("mmco_arg", _pick(rng, REF_EDGES)) for _ in range(MMCO_ARGS[op])]
    ops.append(_ue("memory_management_control_operation", MMCO_END))
    head.marking = ops


def _deblock(head: Header, rng: RandPool) -> None:
    """Another deblocking mode, with the offsets that mode carries."""
    at = next(i for i, f in enumerate(head.tail) if f.name == "disable_deblocking_filter_idc")
    mode = _other(DEBLOCK_MODES, head.tail[at].value, rng)
    head.tail = [*head.tail[:at], _ue("disable_deblocking_filter_idc", mode)]
    if mode != DEBLOCK_OFF:
        for name in ("slice_alpha_c0_offset_div2", "slice_beta_offset_div2"):
            head.tail.append(_se(name, _pick(rng, DEBLOCK_EDGES)))


_HEADER_EDITS = {
    Edit.SCALAR: _scalar,
    Edit.COUNTS: _counts,
    Edit.REORDER: _reorder,
    Edit.WEIGHTS: _weights,
    Edit.MARKING: _marking,
    Edit.DEBLOCK: _deblock,
}


def offered(head: Header) -> list[Edit]:
    """Edits that apply to this slice."""
    out = [Edit.SCALAR]
    if head.lists():
        out += [Edit.COUNTS, Edit.REORDER]
    if head.denoms:
        out.append(Edit.WEIGHTS)
    if head.marking and not head.idr:
        out.append(Edit.MARKING)
    if head.pps["deblocking_filter_control_present_flag"]:
        out.append(Edit.DEBLOCK)
    if head.lists():
        out.append(Edit.PRED_MODE)
    return out


def _pps_payload(data: bytes, span: Span, name: str, value: int) -> bytes:
    """PPS payload with one field that ``parse_ps`` already found changed."""
    bits = _rbsp_bits(data, span)
    fields, _ = parse_ps(PPS_TYPE, unescape(data[span.start : span.end])) or ([], "")
    size = len(field_bits(fields))
    for f in fields:
        if f.name == name:
            f.value = value
    return _payload(field_bits(fields) + bits[size:])


def _pred_mode(data: bytes, chosen: Header, rng: RandPool) -> bytes:
    """Switch the PPS prediction mode and fix every slice that uses it.

    Explicit mode gives each slice a drawn table, other modes drop it. New
    payloads are joined once, so many slices do not copy the input each.
    """
    name = "weighted_bipred_idc" if chosen.kind == B else "weighted_pred_flag"
    now = chosen.pps[name]
    mode = _other(BIPRED_MODES, now, rng) if chosen.kind == B else now ^ 1
    span = chosen.pps_span
    kinds = (B,) if chosen.kind == B else (P, SP)
    changed = {**chosen.pps, name: mode}
    new: list[tuple[Span, bytes]] = [(span, _pps_payload(data, span, name, mode))]

    for s in find_slices(data):
        head = parse_slice(data, s)
        if head is None or head.pps_span != span or head.kind not in kinds:
            continue
        if explicit(head.kind, changed):
            _weights(head, rng)
        else:
            head.denoms, head.rows = [], []
        new.append((s, _slice_payload(data, s, head)))

    # A PPS precedes the slices that use it, so *new* is in stream order.
    parts, at = [], 0
    for where, payload in new:
        parts += [data[at : where.start], payload]
        at = where.end
    return b"".join([*parts, data[at:]])


def apply_edit(data: bytes, s: SliceRef, head: Header, edit: Edit, rng: RandPool) -> bytes:
    """Run *edit* on slice *s*, whose parsed header is *head*."""
    if edit is Edit.PRED_MODE:
        return _pred_mode(data, head, rng)
    _HEADER_EDITS[edit](head, rng)
    return rebuild(data, s, head)


def sniff_h264_slice(data: bytes) -> bool:
    """Annex B stream with a parameter set and a slice."""
    return sniff_h264_ps(data) and _SLICE_UNIT.search(data) is not None


def mutate_h264_slice(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    """Make one consistent slice-header edit; None if declined.

    Draw order: slice index, edit index, then the edit's own draws.
    """
    if not sniff_h264_slice(data):
        return None
    slices = [s for s in find_slices(data) if s.pps_map and s.sps_map]
    if not slices:
        return None

    s = slices[rng.randint(0, len(slices) - 1)]
    head = parse_slice(data, s)
    if head is None:
        return None
    edits = offered(head)
    edit = edits[rng.randint(0, len(edits) - 1)]
    out = apply_edit(data, s, head, edit, rng)[:max_len]
    return None if out == data else out
