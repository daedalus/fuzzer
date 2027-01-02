"""Operator dispatcher: single source of truth for mutation operators.

Every mutation operator (name, category, handler method, availability
predicate) is registered here exactly once. All consumers derive from
``REGISTRY`` instead of maintaining their own lists:

- ``OperatorEngine.build_dispatch()`` -> ``REGISTRY.dispatch(engine)``
- ``OperatorEngine.build_ops(data)``  -> ``REGISTRY.available(fuzzer, data)``
- ``core/operator_categories.OPERATOR_CATEGORIES`` -> ``REGISTRY.categories()``
- ``Fuzzer._register_arms()``         -> ``REGISTRY.names()``

Schedulers learn which operators exist through the services layer, which
queries this dispatcher; they never hardcode operator lists themselves.
Adding an operator means one registration here plus a ``_op_<name>`` handler
on ``OperatorEngine`` — nothing else.
"""

import contextlib
import dis
import logging
import math
import re
import struct
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import compress

from fuzzer_tool.core.crc_forge import MIN_LEN as _CRC_FORGE_MIN
from fuzzer_tool.core.crypto_consts import CryptoAlgo
from fuzzer_tool.core.hashing import hash64
from fuzzer_tool.core.mutations.ac3 import sniff_ac3 as _sniff_ac3
from fuzzer_tool.core.mutations.ape import sniff_ape as _sniff_ape
from fuzzer_tool.core.mutations.base64 import parse_base64
from fuzzer_tool.core.mutations.caf import sniff_caf as _sniff_caf
from fuzzer_tool.core.mutations.dca import sniff_dca as _sniff_dca
from fuzzer_tool.core.mutations.der_stream import sniff_der_stream as _sniff_der_stream
from fuzzer_tool.core.mutations.ecdsa import sniff_der_sig as _sniff_der_sig
from fuzzer_tool.core.mutations.ecdsa import sniff_ec_point as _sniff_ec_point
from fuzzer_tool.core.mutations.exif import sniff_exif as _sniff_exif
from fuzzer_tool.core.mutations.ext import sniff_ext2 as _sniff_ext2
from fuzzer_tool.core.mutations.ext import sniff_ext4 as _sniff_ext4
from fuzzer_tool.core.mutations.fat import sniff_fat as _sniff_fat
from fuzzer_tool.core.mutations.flac_frame import sniff_flac_frame as _sniff_flac_frame
from fuzzer_tool.core.mutations.flv_fields import sniff_flv_fields as _sniff_flv_fields
from fuzzer_tool.core.mutations.fndsa import sniff_fndsa as _sniff_fndsa
from fuzzer_tool.core.mutations.g711 import find_payload as _g711_payload
from fuzzer_tool.core.mutations.h264_ps import sniff_h264_ps as _sniff_h264_ps
from fuzzer_tool.core.mutations.h264_slice import sniff_h264_slice as _sniff_h264_slice
from fuzzer_tool.core.mutations.hevc_ps import sniff_hevc_ps as _sniff_hevc_ps
from fuzzer_tool.core.mutations.hevc_tiles import sniff_hevc_tiles as _sniff_hevc_tiles
from fuzzer_tool.core.mutations.id3 import id3v2_len
from fuzzer_tool.core.mutations.inet_forms import has_quad as _inet_has_quad
from fuzzer_tool.core.mutations.ivf import sniff_ivf as _sniff_ivf
from fuzzer_tool.core.mutations.mkv_codec_cfg import sniff_mkv_codec_cfg as _sniff_mkv_codec_cfg
from fuzzer_tool.core.mutations.mldsa_sig import sniff_mldsa_sig as _sniff_mldsa_sig
from fuzzer_tool.core.mutations.mlkem import sniff_mlkem_key as _sniff_mlkem_key
from fuzzer_tool.core.mutations.ntfs import sniff_ntfs as _sniff_ntfs
from fuzzer_tool.core.mutations.oid_sibling import sniff_oid as _sniff_oid
from fuzzer_tool.core.mutations.opus import sniff_opus as _sniff_opus
from fuzzer_tool.core.mutations.ossl_conf import sniff_ossl_conf as _sniff_ossl_conf
from fuzzer_tool.core.mutations.ossl_surface import sniff_ossl_surface as _sniff_ossl_surface
from fuzzer_tool.core.mutations.pca_jitter import MIN_LEN as _PCA_MIN_LEN
from fuzzer_tool.core.mutations.pca_jitter import data_mask as _data_mask
from fuzzer_tool.core.mutations.pem_armor import sniff_pem as _sniff_pem
from fuzzer_tool.core.mutations.per import parse_per
from fuzzer_tool.core.mutations.riff_fields import sniff_avi as _sniff_avi
from fuzzer_tool.core.mutations.riff_fields import sniff_wav as _sniff_wav
from fuzzer_tool.core.mutations.rlp import sniff_rlp as _sniff_rlp
from fuzzer_tool.core.mutations.rpl import sniff_rpl as _sniff_rpl
from fuzzer_tool.core.mutations.rsa import sniff_pkcs1_pad as _sniff_pkcs1_pad
from fuzzer_tool.core.mutations.rsa import sniff_rsa_key as _sniff_rsa_key
from fuzzer_tool.core.mutations.seq_mutate import split_msgs as _split_msgs
from fuzzer_tool.core.mutations.slhdsa import sniff_slhdsa_sig as _sniff_slhdsa_sig
from fuzzer_tool.core.mutations.tcpip import sniff_tcpip as _sniff_tcpip
from fuzzer_tool.core.mutations.tls_record import sniff_tls as _sniff_tls
from fuzzer_tool.core.mutations.tlul import sniff_tlul as _sniff_tlul
from fuzzer_tool.core.mutations.vobsub_idx import sniff_vobsub_idx as _sniff_vobsub_idx
from fuzzer_tool.core.mutations.vorbis import sniff_vorbis as _sniff_vorbis
from fuzzer_tool.core.mutations.vpx import sniff_vpx as _sniff_vpx
from fuzzer_tool.core.mutations.wavpack import sniff_wavpack as _sniff_wavpack
from fuzzer_tool.core.mutations.zfs import sniff_zfs as _sniff_zfs
from fuzzer_tool.core.mutator_interface import Availability, MutationContext
from fuzzer_tool.core.tree_mutator import has_bracket_delimiter as _tree_mutator_has_delims

log = logging.getLogger(__name__)

# Category taxonomy, kept here so it lives next to the operators it classifies.
# Every operator must appear in exactly one category set.
_CATEGORIES: dict[str, set[str]] = {
    "bit": {
        "bit_flip",
        "bit_offset_flip",
        "bit_offset_span",
        "bit_transpose_8",
        "bit_transpose_16",
        "bit_transpose_32",
        "bit_transpose_64",
        "bit_rotate",
        "bit_shift",
        "span_invert",
        "bit_repack",
        # zzuf -r: one arm per decade of flip ratio, 1e-5 .. 1e-1
        "ratio_flip_e5",
        "ratio_flip_e4",
        "ratio_flip_e3",
        "ratio_flip_e2",
        # zzuf set / unset modes: monotone (0->1 only, 1->0 only), content-gated
        "bit_set",
        "bit_clear",
        "or_mask",
        "bit_swap_8",
        "bit_swap_16",
        "bit_swap_32",
        "bit_swap_64",
        "rev_circuit",
        "rightmost_clear",
        "rightmost_isolate",
        "rightmost_propagate",
        "rightmost_run_clear",
    },
    "byte": {
        "byte_flip",
        "interesting_8",
        "interesting_16",
        "interesting_32",
        "arithmetic",
        "random_bytes",
        "radamsa_num",
        "byte_shuffle",
        "byte_delete",
        "byte_insert",
        "swap_bytes",
        "endianness_swap",
        "insert_repeated_bytes",
        "sort_bytes",
        "leb128_encode",
        "sleb128_encode",
        "varsize",
        "value",
        "vu64_encode",
        "zigzag_encode",
        "float16_edge",
    },
    "block": {
        "block_insert",
        "tail_append",
        "ltl_prefix",
        "block_delete",
        "block_duplicate",
        "swap_regions",
        "repeat_clone",
        "truncate",
        "length_grow",
        "length_shrink",
        "length_boundary",
        "transpose_16",
        "transpose_32",
        "transpose_64",
        "simd_boundary",
        "block_shuffle_variable",
        # TSP neighbourhood (opt-in via --op-span-reverse / --op-span-relocate)
        "span_reverse",
        "span_relocate",
    },
    "dict": {
        "dict_insert",
        "dict_replace",
        "dict_overwrite",
        "dict_prepend",
        "dict_append",
        "checksum_repair",
        "token_dup",
        "dict_compound",
        "literal_mismatch",
        "token_repair",
        "token_tile",
    },
    "structural": {
        "seq_mutate",
        "seq_rule",
        "splice",
        "splice_diff_located",
        "bit_cross",
        "arith_mid",
        "geo_mid",
        "power_mid",
        "lineage_step",
        "diff_evo",
        "bit_majority",
        "field_median",
        "line_blend",
        "field_minmax",
        "nm_reflect",
        "opposition",
        "varint_reencode",
        "sign_extend",
        "bcd_pack",
        "negabinary",
        "reversible_chain",
        "reversible_op",
        "bit_compress",
        "bit_matrix_transpose",
        "timestamp_specials",
        "line_ending_swap",
        "nul_inject",
        "masked_merge",
        "position_marginal",
        "elite_fuse",
        "crossover",
        "type_replace",
        "ascii_num",
        "ascii_num_arithmetic",
        "insert_ascii_num",
        "ascii_num_replace",
        "digit_replace",
        "tlv_mutate",
        "token_shuffle",
        "chunk_shuffle",
        "region_shuffle",
        "punctuation_insert",
        "special_strings",
        "c_source_mutate",
        "magic_values",
        "splice_common_prefix",
        "corpus_literal_insert",
        "insert_range_from_other",
        "versifier_generate",
        # Weizz P2/P3 — field/chunk/repair; availability gated on seed tags
        "weizz_field_havoc",
        "weizz_chunk_dup",
        "weizz_chunk_delete",
        "weizz_chunk_swap",
        "weizz_tag_repair",
        # Text-layer decoders: transport encodings, escapes, strtod
        "encoding_wrap",
        "escape_mutate",
        "ascii_float",
        # inet_aton(3) IPv4 spellings: short forms, octal/hex parts, wrap skews
        "inet_forms",
        # Line codes (--op-line-code): Manchester, NRZI, bit/byte stuffing
        "line_code",
        # CRC of the whole input held or solved (--op-crc-forge)
        "crc_forge",
        # Grimoire (--grimoire): token recombination from generalized inputs
        "grimoire_extend",
        "grimoire_recurse",
        "grimoire_string",
        # Corpus-conditioned PCA jitter (--content-novelty-seed's model)
        "pca_jitter",
    },
    "radamsa": {
        "fuse_this",
        "fuse_next",
        "fuse_old",
        "tree_mutate",
        "tree_generate",
        "line_mutate",
        "utf8_widen",
        "utf8_insert",
        "utf8_seq_mutate",
        "utf16_transcode",
        "nest_bomb",
    },
    "format": {
        "png_chunk_mutate",
        "png_crc_fix",
        "poly1305_fix",
        "hash_len_ext",
        "reverse_hash",
        "sha1_collide",
        "rs_fix",
        "ldpc_fix",
        "turbo_fix",
        "jpeg_chunk_mutate",
        "jpeg_crc_fix",
        "bmp_chunk_mutate",
        "gzip_chunk_mutate",
        "zlib_chunk_mutate",
        "format_lock",
        "pgs_chunk_mutate",
        "isobmff_chunk_mutate",
        "nal_chunk_mutate",
        "mpegts_chunk_mutate",
        "mpegps_chunk_mutate",
        "adts_chunk_mutate",
        "mp3_chunk_mutate",
        "ogg_chunk_mutate",
        "flv_chunk_mutate",
        "asf_chunk_mutate",
        "riff_chunk_mutate",
        "rlp_chunk_mutate",
        "avif_chunk_mutate",
        "sqlite_chunk_mutate",
        "protobuf_chunk_mutate",
        "gif_chunk_mutate",
        "webp_chunk_mutate",
        "webm_chunk_mutate",
        "zip_chunk_mutate",
        "x86_chunk_mutate",
        "arm_chunk_mutate",
        "elf_chunk_mutate",
        "recompress_zlib",
        "recompress_gzip",
        "deflate_struct_mutate",
        "field_repair",
        "tlv_nest_mutate",
        "tlv_reshape",
        "der_len_mutate",
        "der_tag_mutate",
        "der_tlv_reorder",
        "der_tlv_insert",
        "x509_field_mutate",
        "ber_form_mutate",
        "cer_form_mutate",
        "der_canon_mutate",
        "asn1_value_mutate",
        "per_len_mutate",
        # openssl_read.c surfaces besides single DER objects
        "oid_sibling_mutate",
        "der_stream_mutate",
        "pem_armor_mutate",
        "ossl_conf_mutate",
        "tls_record_mutate",
        "ossl_surface_mutate",
        "jpeg2000_chunk_mutate",
        "magicyuv_chunk_mutate",
        "av1_rtp_chunk_mutate",
        "rasc_chunk_mutate",
        "ffconcat_chunk_mutate",
        "tiff_chunk_mutate",
        "exif_mutate",
        "dvbsub_chunk_mutate",
        "cfhd_chunk_mutate",
        "shorten_chunk_mutate",
        "flac_chunk_mutate",
        "montgomery_mutate",
        "montgomery_word_mutate",
        "lz4_chunk_mutate",
        "rar_chunk_mutate",
        "json_mutate",
        "sql_mutate",
        "ecdsa_field_mutate",
        "mldsa_sig_mutate",
        "mlkem_key_mutate",
        "slhdsa_sig_mutate",
        "fndsa_mutate",
        "ecdsa_sig_mutate",
        "ec_point_mutate",
        "rsa_key_mutate",
        "rsa_pad_mutate",
        "tlul_mutate",
        "recompress_lz4",
        "recompress_png_idat",
        "base64_chunk_mutate",
        "g711_mutate",
        "ivf_chunk_mutate",
        "ac3_frame_mutate",
        "dca_frame_mutate",
        "vorbis_hdr_mutate",
        "opus_toc_mutate",
        "vpx_frame_mutate",
        "ape_frame_mutate",
        "wavpack_blk_mutate",
        "h264_ps_mutate",
        "h264_slice_mutate",
        "hevc_ps_mutate",
        "hevc_tile_mutate",
        "flac_frame_mutate",
        "mkv_codec_cfg_mutate",
        "vobsub_idx_mutate",
        "mp4_codec_cfg_mutate",
        "mp4_stsd_mutate",
        "mp4_atom_mutate",
        "mp4_atom_transplant",
        "mp4_box_grow",
        "mkv_elem_grow",
        "mkv_ebml_mutate",
        "mov_atom_mutate",
        "jxl_mutate",
        "jp2_struct_mutate",
        "avi_chunk_grow",
        "aac_asc_mutate",
        "caf_chunk_mutate",
        "rpl_chunk_mutate",
        "avi_field_mutate",
        "wav_field_mutate",
        "flv_field_mutate",
        # Filesystem images and network packets (checksums/fixups repaired).
        "fat_field_mutate",
        "ntfs_record_mutate",
        "ext2_field_mutate",
        "ext4_field_mutate",
        "zfs_label_mutate",
        "tcpip_packet_mutate",
    },
    # Constructive inverses of the diehard/dieharder statistical tests: each
    # one builds a buffer whose test statistic sits in a tail the uniform
    # null essentially never reaches. Kept out of "structural" (which is
    # about a format's own structure) because these impose a *statistical*
    # regularity that is format-independent -- see mutations/structured.py.
    "regularity": {
        "gcd_worst_case",
        "monotone_fill",
        "kmer_saturate",
        "kmer_saturate_bits",
        "kmer_starve",
        "rank_deficient",
        "perm_lock",
        "cycle_lock",
        "lag_correlate",
        "spectral_peak",
        "birthday_collide",
        "invariant_break",
        "degenerate_geometry",
        "float_squeeze",
        "popcount_lock",
        "lmn_lock",
        "feistel_scramble",
        "skipjack_scramble",
        "mtf",
        "bwt",
        "rle",
        "delta_encode",
        "delta_sigma",
        "bitcast_float",
        "bitcast_int32",
        "size_field_overflow",
        # glibc smallbin-range SIZE-field probes (Phrack #73 "Poor Little Chunks", Ax)
        "smallbin_size",
        "chunk_overlap",
        "bpe",
        "golomb",
        "naf_scalar_mutate",
        "ntt_poly_mutate",
        "prime_inject",
        "lsystem_expand",
        "lsystem_stochastic",
        "lsystem_ctx",
        "endian_convert",
        "count_overflow",
        "zero_run_amplify",
        "zero_run_suppress",
        "type_promote",
        "length_miscalculate",
        "elias_gamma",
        "elias_delta",
        "simd_shuffle",
        "bit_interleave",
        "gray_code",
        "lz_dict_mutate",
        "huffman_tree_mutate",
        "cusum_bias_run",
        "apen_short_period",
        "template_saturate",
        "overlapping_template_flood",
        "maurer_dictionary_collapse",
        "excursion_square_wave",
        "crc_advanced",
        "murmurhash3",
        "swar_lane",
        "ascii_lone_high",
        "div_trap",
        "overflow_pair",
        "rational_pair",
        "sum_shift",
        "multiset_next",
        "haar_coef",
        "revbin_permute",
        "hilbert_patch",
        "hadamard_oa",
        "fib_encode",
        "pairing_fn",
        "same_popcount_next",
        "same_popcount_prev",
        "parity_lock",
        "parity_break",
        # Transform-domain edit of a region (DCT coefficients), sibling of haar_coef.
        "dct_coeff",
    },
    "adaptive": {
        "markov_bytes",
        "cem_bytes",
        "colorization",
        "taint_boost",
        "skipdet_probe",
        "afl_det",
        "auto_extras",
        "redqueen_xform",
        "gradient_cmp",
        "cmp_solve",
        "gradient_descent",
        "fox_newton",
        "condstmt_solve",
        "magic_byte_search",
        "climb_hill",
        "path_negate",
        "length_offset_goal",
        "redqueen",
        "redqueen_batch",
        "havoc",
        "overwrite_copy",
        "overwrite_fixed",
        "clone_fixed",
        "regex_bomb",
        "grammar_mutate",
        "grammar_tree_mutate",
        "gramatron_random",
        "gramatron_splice",
        "gramatron_recurse",
        "fsm_regen",
        "crc_learn",
        "prng_predict",
        "saliency_ladder",
        "coupled_pair",
        "hmm_segment",
    },
}


def _has_cmplog_pairs(fuzzer, _data) -> bool:
    return bool(getattr(fuzzer, "_cmplog", None) and fuzzer._cmplog.pairs)


def _has_secant_fit(fuzzer, _data) -> bool:
    """--fox-newton logged two runs of some compare site that fit a line."""
    log = getattr(fuzzer, "_secant_log", None)
    return bool(log is not None and log.ready())


def _has_branch_records(fuzzer, _data) -> bool:
    """Needs recorded outcomes *and* an enabled solver (--path-negation)."""
    cmplog = getattr(fuzzer, "_cmplog", None)
    if not (cmplog and getattr(cmplog, "_pair_cmp", None)):
        return False
    return getattr(fuzzer, "_path_solver", None) is not None


def _has_color_taints(fuzzer, data) -> bool:
    """--colorize already proved some of this seed's bytes path-irrelevant."""
    if not isinstance(getattr(fuzzer, "_colorize_taint_cache", None), dict):
        return False
    return bool(fuzzer._cached_taints(data))


def _redqueen_available(fuzzer, data) -> bool:
    seed_meta = getattr(fuzzer, "seed_meta", None)
    parent_meta = seed_meta.get(data) if hasattr(seed_meta, "get") else None
    return bool(
        parent_meta and (parent_meta.get("redqueen_matches") or parent_meta.get("redqueen_offsets"))
    )


def _has_redqueen_matches(fuzzer, data) -> bool:
    """redqueen_batch colors match spans; bare offsets have none."""
    seed_meta = getattr(fuzzer, "seed_meta", None)
    parent_meta = seed_meta.get(data) if hasattr(seed_meta, "get") else None
    return bool(parent_meta and parent_meta.get("redqueen_matches"))


# corpus_invariants() defaults to this many samples before it will call an
# offset invariant; below it, every offset looks fixed by coincidence and the
# operator would scribble over the whole file.
_INVARIANT_MIN_SAMPLES = 16


def _has_corpus_samples(fuzzer, _data) -> bool:
    corpus = getattr(fuzzer, "corpus", None)
    return bool(corpus) and len(corpus) >= _INVARIANT_MIN_SAMPLES


# ── Format-relevance gating ────────────────────────────────────────────
#
# The format operators (png/jpeg/webm/...) parse the input and, when it is
# NOT that format, fall back to generating a whole random file of that
# format from scratch. That fallback is a legitimate bootstrap when the
# target really does parse that format and the corpus has not picked one up
# yet — but when the target has nothing to do with the format (fuzzing a
# text parser with the jpeg operator enabled), it burns a large share of the
# execution budget building random JPEGs that the target rejects instantly.
#
# Measured on a non-image target: format operators consumed ~50% of total
# runtime, and gating them doubled throughput (2213 -> 4469 eps).
#
# The gate keeps both cases working:
#   * once any input has parsed as format F, F is "live" and stays fully
#     available for the rest of the run (real files must be mutable);
#   * until then F is still offered, but only on a small fraction of
#     selections, so bootstrap-from-garbage-corpus still happens — it just
#     no longer dominates the budget.
def _sniff_der(d: bytes) -> bool:
    """True when d starts like a BER/DER structure: SEQUENCE/SET tag plus a
    plausible length byte (short form, indefinite, or long form with <= 4
    length bytes)."""
    return (
        len(d) >= 2
        and d[0] in (0x30, 0x31)
        and (d[1] < 0x80 or d[1] in (0x80, 0x81, 0x82, 0x83, 0x84))
    )


def _sniff_per(d: bytes) -> bool:
    """True when d is exactly a chain of PER length-prefixed fields
    (``02 ab 03 xyz``). Rejects on the first bad determinant."""
    return parse_per(d) is not None


# DER long-form length bytes allowed for a certificate's outer SEQUENCE (<= 16 MiB).
_X509_LONG_FORMS = (0x81, 0x82, 0x83)


def _sniff_x509(d: bytes) -> bool:
    """True when d opens like X.509 (cert/CRL/CSR): a definite-length
    SEQUENCE whose first child is another SEQUENCE (tbsCertificate).
    Example: ``30 82 03 a1 30 82 02 89 ...``."""
    if len(d) < 4 or d[0] != 0x30:
        return False

    first = d[1]
    if first >= 0x80 and first not in _X509_LONG_FORMS:
        return False

    hdr = 2 if first < 0x80 else 2 + (first & 0x7F)
    return len(d) > hdr + 1 and d[hdr] == 0x30


# ── Format gating for the "regularity" (statistical) mutation band ───────
#
# Most regularity operators (kmer_saturate, birthday_collide, ...) impose a
# distributional property that is meaningful for any byte stream, so they
# stay unconditionally available. A few instead target a structural property
# that only certain formats have, and burn budget building it into inputs
# that can't use it -- see docs/TODO.md's "Per-format tuning of the
# regularity band" item. These three get the same sniffer-gate treatment as
# the format band above:
#   * spectral_peak imposes a strong frequency-domain peak, relevant to
#     DCT/DST-transform-coded data (JPEG stills, and MP4/WebM containers,
#     which typically carry AVC/HEVC/VP8/VP9 video using the same transform);
#   * degenerate_geometry constructs near-collinear/near-coplanar point
#     sets, relevant to vector/mesh geometry formats (SVG, STL);
#   * rank_deficient constructs a rank-deficient matrix, relevant to
#     erasure-coded formats -- RAR's recovery-record feature is the only
#     erasure-coded format this project targets (unrar_read.c).
def _sniff_dct_transform_coded(d: bytes) -> bool:
    return (
        d[:2] == b"\xff\xd8"  # JPEG
        or d[4:8] == b"ftyp"  # MP4/ISOBMFF
        or d[:4] == b"\x1a\x45\xdf\xa3"  # WebM/Matroska
    )


def _sniff_mesh_or_vector_geometry(d: bytes) -> bool:
    if d[:5] == b"<?xml" or d[:4] == b"<svg":  # SVG
        return True
    if d[:5] == b"solid":  # ASCII STL
        return True
    # Binary STL: 80-byte header, then a uint32 triangle count, then exactly
    # count * 50 bytes of triangle data -- no magic bytes, so check the
    # length invariant instead.
    if len(d) >= 84:
        (tri_count,) = struct.unpack_from("<I", d, 80)
        if len(d) == 84 + tri_count * 50:
            return True
    return False


def _sniff_rar(d: bytes) -> bool:
    return d[:6] == b"Rar!\x1a\x07"


def _sniff_lz4_frame(d: bytes) -> bool:
    """lz4_read.c: even mode byte 0 selects the frame path, magic at 1."""
    return len(d) >= 8 and not d[0] & 1 and d[1:5] == b"\x04\x22\x4d\x18"


def _sniff_base64(d: bytes) -> bool:
    """libbase64_read.c: decode-mode header (mode byte, stream seed) + base64 payload."""
    return parse_base64(d) is not None


# JSON documents open with an object or array after optional whitespace.
_JSON_SNIFF_WINDOW = 64


def _sniff_json(d: bytes) -> bool:
    return d[:_JSON_SNIFF_WINDOW].lstrip()[:1] in (b"{", b"[")


# sqlite_read.c feeds any non-image input to the SQL parser; claim it only
# when it starts like a statement ("selection" must not match "select").
_SQL_LEAD = re.compile(
    rb"\s*(?:SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|WITH|PRAGMA|BEGIN|"
    rb"VALUES|EXPLAIN|ATTACH|REPLACE|ANALYZE|VACUUM|REINDEX|COMMIT|SAVEPOINT)\b",
    re.I,
)
_SQLITE_IMAGE_MAGIC = b"SQLite format 3\x00"


def _sniff_sql(d: bytes) -> bool:
    return not d.startswith(_SQLITE_IMAGE_MAGIC) and _SQL_LEAD.match(d) is not None


# secp256k1_read.c: byte 0 arms surfaces (bits 0-4), payload at byte 2
# opens with a pubkey prefix (02/03/04/06/07) or a DER SEQUENCE (0x30).
_SECP_MODE_MASK = 0x1F
_SECP_PAYLOAD_LEADS = frozenset((0x02, 0x03, 0x04, 0x06, 0x07, 0x30))
_SECP_MIN_LEN = 34


def _sniff_secp_payload(d: bytes) -> bool:
    return len(d) >= _SECP_MIN_LEN and 0 < d[0] <= _SECP_MODE_MASK and d[2] in _SECP_PAYLOAD_LEADS


# First box of an MP4/MOV file: `ftyp` normally; `styp`/`moof`/`sidx` open
# fMP4/DASH segments; `moov`/`mdat`/`free`/`skip`/`wide` open older QuickTime.
_ISOBMFF_HEAD_TYPES = frozenset(
    (b"ftyp", b"styp", b"moof", b"sidx", b"moov", b"mdat", b"free", b"skip", b"wide")
)

_START_CODE_3 = b"\x00\x00\x01"
_START_CODE_4 = b"\x00\x00\x00\x01"
_NAL_FORBIDDEN_BIT = 0x80


def _sniff_nal(d: bytes) -> bool:
    """Annex B start code then an H.264/HEVC header with forbidden_zero_bit 0.

    The bit rejects MPEG-1/2 video, MPEG-PS and MPEG-4 Part 2, whose start
    codes (`00 00 01 B3`, `BA`, `B6`, ...) are all >= 0x80.
    """
    if d[:4] == _START_CODE_4:
        return len(d) > 4 and not d[4] & _NAL_FORBIDDEN_BIT
    return d[:3] == _START_CODE_3 and len(d) > 3 and not d[3] & _NAL_FORBIDDEN_BIT


def _is_adts(d: bytes, k: int) -> bool:
    """ADTS AAC header at offset *k*: 12-bit syncword plus layer fixed at 0 --
    MPEG-TS's sync byte is a single 0x47, so the layer check keeps unrelated
    0xFF pairs out."""
    return len(d) >= k + 7 and d[k] == 0xFF and (d[k + 1] & 0xF6) == 0xF0


def _is_mp3(d: bytes, k: int) -> bool:
    """MP3 header at offset *k*: 11-bit syncword with non-reserved version
    (!= 01) and layer (!= 00) -- narrows past ADTS's 12-bit sync, which the
    all-1s prefix would otherwise also match."""
    if len(d) < k + 4 or d[k] != 0xFF:
        return False
    b1 = d[k + 1]
    return (b1 & 0xE0) == 0xE0 and ((b1 >> 3) & 0x03) != 0x01 and ((b1 >> 1) & 0x03) != 0x00


def _sniff_avif(d: bytes) -> bool:
    """Leading ftyp box declaring an AVIF-family brand.

    Deliberately a *narrower* case of ``isobmff_chunk_mutate``'s bare
    ``ftyp`` check rather than a disjoint one -- unlike the riff/webp pair,
    these two operators do different work on the same file: the generic box
    mutator walks the box tree, while the AVIF mutator understands that
    ``meta`` is a FullBox and reaches the iloc/iinf/iprp fields the generic
    parser mis-parses. Both being available on an AVIF input is the point.

    The compatible-brands scan is 4-aligned and bounded by the box's own
    declared size, so a hostile ftyp cannot make this walk the whole buffer.
    """
    if len(d) < 16 or d[4:8] != b"ftyp":
        return False
    if d[8:12] in (b"avif", b"avis"):
        return True
    size = struct.unpack_from(">I", d, 0)[0]
    end = min(size, len(d), 256)
    return any(d[i : i + 4] in (b"avif", b"avis") for i in range(16, max(16, end - 3), 4))


# ── Format gating for bit_repack ────────────────────────────────────────
#
# bit_repack is in the bit band, not the format band, but it gets the same
# sniffer treatment for the reason the format comment above gives: it is
# mechanically applicable to any byte stream and *meaningful* only where the
# target parses sub-byte packed samples. Left ungated it would score ~100%
# change% in tools/measure_operators.py -- a repack almost always changes
# bytes -- while producing input a non-packed parser rejects immediately.
# That is the inverse of the byte_shuffle failure: high change%, no value,
# and it is invisible to the no-op sweep. The measured cost of getting this
# wrong is in the format comment above: ungated format ops took ~50% of
# runtime on a target that could not use them.
def _sniff_bit_packed_samples(d: bytes) -> bool:
    return (
        d[:8] == b"\x89PNG\r\n\x1a\n"  # sample depths 1/2/4/8/16
        or d[:2] == b"BM"  # BMP: 1/4/8/16/24/32 bpp, sub-byte modes packed
        or d[:6] in (b"GIF87a", b"GIF89a")  # LZW code stream is bit-packed
        or d[:4] in (b"II*\x00", b"MM\x00*")  # TIFF: 1/2/4/8/10/12/14/16-bit
    )


def _sniff_word_modulus(d: bytes) -> bool:
    # Imported on first use: montgomery.py pulls in mutations.structured.
    from fuzzer_tool.core.mutations.montgomery import sniff_word_modulus

    return sniff_word_modulus(d)


_FORMAT_SNIFFERS: dict[str, Callable[[bytes], bool]] = {
    "png_chunk_mutate": lambda d: d[:8] == b"\x89PNG\r\n\x1a\n",
    "png_crc_fix": lambda d: d[:8] == b"\x89PNG\r\n\x1a\n",
    "jpeg_chunk_mutate": lambda d: d[:2] == b"\xff\xd8",
    "jpeg_crc_fix": lambda d: d[:2] == b"\xff\xd8",
    "bmp_chunk_mutate": lambda d: d[:2] == b"BM",
    "gzip_chunk_mutate": lambda d: d[:2] == b"\x1f\x8b",
    "zlib_chunk_mutate": lambda d: len(d) > 1 and d[0] == 0x78,
    "gif_chunk_mutate": lambda d: d[:3] == b"GIF",
    "webp_chunk_mutate": lambda d: d[:4] == b"RIFF" and d[8:12] == b"WEBP",
    "webm_chunk_mutate": lambda d: d[:4] == b"\x1a\x45\xdf\xa3",
    "zip_chunk_mutate": lambda d: d[:2] == b"PK",
    "isobmff_chunk_mutate": lambda d: d[4:8] in _ISOBMFF_HEAD_TYPES,
    "pgs_chunk_mutate": lambda d: d[:2] == b"PG",
    "nal_chunk_mutate": _sniff_nal,
    # MPEG-TS: 0x47 sync byte on a 188-byte grid. Require it at both offset 0
    # and offset 188 (not just one sync byte) so a coincidental 0x47 in
    # otherwise-random data doesn't falsely sniff as TS.
    "mpegts_chunk_mutate": lambda d: len(d) >= 376 and d[0] == 0x47 and d[188] == 0x47,
    # MPEG-PS: pack header start code (disjoint from nal: 0xBA has bit 7 set).
    "mpegps_chunk_mutate": lambda d: d[:4] == b"\x00\x00\x01\xba",
    # ADTS / MP3 frames, after an optional ID3v2 tag.
    "adts_chunk_mutate": lambda d: _is_adts(d, id3v2_len(d)),
    "mp3_chunk_mutate": lambda d: _is_mp3(d, id3v2_len(d)),
    "ogg_chunk_mutate": lambda d: d[:4] == b"OggS",
    "flv_chunk_mutate": lambda d: d[:3] == b"FLV",
    "asf_chunk_mutate": lambda d: (
        len(d) >= 16 and d[:16] == bytes.fromhex("3026B2758E66CF11A6D900AA0062CE6C")
    ),
    # RIFF: same container magic as webp_chunk_mutate, but declines the
    # WEBP form so the two operators don't overlap on the same input.
    "riff_chunk_mutate": lambda d: len(d) >= 12 and d[:4] == b"RIFF" and d[8:12] != b"WEBP",
    # RLP has no magic: a list-rooted stream that parses to the last byte.
    "rlp_chunk_mutate": _sniff_rlp,
    "avif_chunk_mutate": _sniff_avif,
    # SQLite: the 16-byte magic is exact and self-terminating (it ends in a
    # NUL), so no secondary check is needed -- but the file header is 100
    # bytes and every mutator here indexes into it, so require that much.
    "sqlite_chunk_mutate": lambda d: len(d) >= 100 and d[:16] == b"SQLite format 3\x00",
    # ELF: magic + a valid class/endianness byte pair. Cheap enough to run on
    # every selection; the mutator itself never touches non-ELF input.
    "elf_chunk_mutate": lambda d: (
        len(d) >= 64 and d[:4] == b"\x7fELF" and d[4] in (1, 2) and d[5] in (1, 2)
    ),
    # Recompression operators reuse the same header checks as the in-place
    # zlib/gzip mutators, but additionally require enough bytes for a trailer
    # — there is nothing to round-trip through an empty stream.
    "recompress_zlib": lambda d: (
        len(d) >= 6 and (d[0] & 0x0F) == 8 and ((d[0] << 8) | d[1]) % 31 == 0
    ),
    "recompress_gzip": lambda d: len(d) >= 18 and d[:3] == b"\x1f\x8b\x08",
    # Same containers as the recompress operators, reusing the same header
    # checks -- this one mutates the DEFLATE bitstream's own structure
    # (block headers, the dynamic-Huffman code tables, back-references)
    # rather than the plaintext, so it needs nothing extra to be applicable.
    "deflate_struct_mutate": lambda d: (
        (len(d) >= 6 and (d[0] & 0x0F) == 8 and ((d[0] << 8) | d[1]) % 31 == 0)
        or (len(d) >= 18 and d[:3] == b"\x1f\x8b\x08")
    ),
    # Only formats with modelled derived fields; PNG for now.
    "field_repair": lambda d: len(d) >= 8 and d[:8] == b"\x89PNG\r\n\x1a\n",
    # BER/DER: a SEQUENCE (0x30) / SET (0x31) leading tag with a plausible
    # length byte — short form, indefinite (BER), or long form with <= 4
    # length bytes. Covers X.509 / EC-key / ECDSA-signature material.
    "der_len_mutate": _sniff_der,
    "der_tag_mutate": _sniff_der,
    "der_tlv_reorder": _sniff_der,
    "der_tlv_insert": _sniff_der,
    # X.509 cert/CRL/CSR: SEQUENCE whose first child is a SEQUENCE (tbs).
    "x509_field_mutate": _sniff_x509,
    # ASN.1 encoding-rule ops: BER/CER/DER encodings and values ride on TLV.
    "ber_form_mutate": _sniff_der,
    "cer_form_mutate": _sniff_der,
    "der_canon_mutate": _sniff_der,
    "asn1_value_mutate": _sniff_der,
    # PER: no tags; input is an exact chain of length-prefixed fields.
    "per_len_mutate": _sniff_per,
    # Known-family OID TLV anywhere (keys, CMS, PKCS#12, bare extensions).
    "oid_sibling_mutate": _sniff_oid,
    # Two or more back-to-back SEQUENCE/SET objects: cert || cert || key.
    "der_stream_mutate": _sniff_der_stream,
    "pem_armor_mutate": _sniff_pem,
    # Text with a known X.509v3 extension line or an ASN.1 template.
    "ossl_conf_mutate": _sniff_ossl_conf,
    # A whole TLS/DTLS record at offset 0.
    "tls_record_mutate": _sniff_tls,
    # openssl_read.c surface selector with in-range configuration bytes.
    "ossl_surface_mutate": _sniff_ossl_surface,
    # regularity band: format-shaped ops (see comment above their sniffers)
    "spectral_peak": _sniff_dct_transform_coded,
    "degenerate_geometry": _sniff_mesh_or_vector_geometry,
    "rank_deficient": _sniff_rar,
    # bit band: format-shaped op (see comment above its sniffer)
    "bit_repack": _sniff_bit_packed_samples,
    # New format mutators from survey:
    "jpeg2000_chunk_mutate": lambda d: (
        (len(d) >= 12 and d[:4] == b"\x00\x00\x00\x0c" and d[4:12] == b"jP\x0d\x0a\x87\x0a")
        or (len(d) >= 2 and d[:2] == b"\xff\x4f")
    ),
    "magicyuv_chunk_mutate": lambda d: len(d) >= 12 and d[8:12] in (b"BMH5", b"BMH6"),
    "av1_rtp_chunk_mutate": lambda d: (
        (len(d) >= 3 and d[:3] == b"\x00\x00\x01") or (len(d) >= 1 and (d[0] & 0xF8) == 0x28)
    ),
    "rasc_chunk_mutate": lambda d: len(d) >= 12 and d[8:12] == b"RASC",
    "tiff_chunk_mutate": lambda d: len(d) >= 8 and d[:4] in (b"II*\x00", b"MM\x00*"),
    "exif_mutate": _sniff_exif,
    "dvbsub_chunk_mutate": lambda d: len(d) >= 4 and d[:4] == b"\x1a\x45\xdf\xa3",
    "cfhd_chunk_mutate": lambda d: len(d) >= 4 and d[:4] == b"CFHD",
    "shorten_chunk_mutate": lambda d: len(d) >= 4 and d[:4] == b"ajkg",
    "flac_chunk_mutate": lambda d: len(d) >= 4 and d[:4] == b"fLaC",
    # ffconcat playlist: starts with a comment or a path/URL line. The
    # distinctive signal is "ffconcat" on its own line (case-insensitive),
    # which is what the demuxer looks for before parsing anything else.
    "ffconcat_chunk_mutate": lambda d: b"ffconcat" in d[:256].lower(),
    # lz4_read.c spends byte 0 on a mode selector (even = frame decode), so
    # the frame magic sits at offset 1.
    "lz4_chunk_mutate": _sniff_lz4_frame,
    "base64_chunk_mutate": _sniff_base64,
    "rar_chunk_mutate": _sniff_rar,
    "recompress_lz4": _sniff_lz4_frame,
    "recompress_png_idat": lambda d: d[:8] == b"\x89PNG\r\n\x1a\n",
    # A-law/µ-law WAV (fmt tag 6/7) or AU (.snd enc 27/1) with a sample payload.
    "g711_mutate": lambda d: _g711_payload(d) is not None,
    # IVF magic + 32-byte header; AC-3 / DTS sync with a whole first frame
    # (two chained frames when the sync is not at offset 0).
    "ivf_chunk_mutate": _sniff_ivf,
    "ac3_frame_mutate": _sniff_ac3,
    "dca_frame_mutate": _sniff_dca,
    "vorbis_hdr_mutate": _sniff_vorbis,
    "opus_toc_mutate": _sniff_opus,
    "vpx_frame_mutate": _sniff_vpx,
    "ape_frame_mutate": _sniff_ape,
    "wavpack_blk_mutate": _sniff_wavpack,
    # Annex B at offset 0 holding an H.264 SPS/PPS unit.
    "h264_ps_mutate": _sniff_h264_ps,
    # Same, plus a slice unit whose header the sets describe.
    "h264_slice_mutate": _sniff_h264_slice,
    # Annex B at offset 0 holding an H.265 VPS/SPS/PPS unit.
    "hevc_ps_mutate": _sniff_hevc_ps,
    # Annex B at offset 0 holding an H.265 PPS with tiles enabled
    # (FFmpeg DXVA tile-parameter overflow, CVE-2026-125239).
    "hevc_tile_mutate": _sniff_hevc_tiles,
    # Strict CRC-8-valid frame header at offset 0 or after fLaC metadata.
    "flac_frame_mutate": _sniff_flac_frame,
    # Matroska track codec config: FLAC/Xiph CodecPrivate, bz2 ContentCompAlgo
    # (GStreamer matroskademux CVE-2026-39043 / -17072 / SA-2026-0089).
    "mkv_codec_cfg_mutate": _sniff_mkv_codec_cfg,
    # VobSub index: header line plus id/timestamp lines (FFmpeg vobsub demuxer
    # stream-table overflow, CVE-2026-64830).
    "vobsub_idx_mutate": _sniff_vobsub_idx,
    # ISO-BMFF holding a decoder config box (substring scan, C speed).
    "mp4_codec_cfg_mutate": lambda d: (
        d[4:8] in _ISOBMFF_HEAD_TYPES and any(t in d for t in (b"avcC", b"hvcC", b"esds"))
    ),
    "aac_asc_mutate": lambda d: d[4:8] in _ISOBMFF_HEAD_TYPES and b"esds" in d,
    # ISO-BMFF holding a sample description table.
    "mp4_stsd_mutate": lambda d: d[4:8] in _ISOBMFF_HEAD_TYPES and b"stsd" in d,
    # ISO-BMFF with a movie box: atom havoc / donor transplant.
    "mp4_atom_mutate": lambda d: d[4:8] in _ISOBMFF_HEAD_TYPES and (b"moov" in d or b"moof" in d),
    "mp4_atom_transplant": lambda d: (
        d[4:8] in _ISOBMFF_HEAD_TYPES and (b"moov" in d or b"moof" in d)
    ),
    # Any ISO-BMFF head: growing needs no existing moov (it adds one).
    "mp4_box_grow": lambda d: d[4:8] in _ISOBMFF_HEAD_TYPES,
    # EBML magic / RIFF AVI: growing needs only the header (it adds the rest).
    "mkv_elem_grow": lambda d: d[:4] == b"\x1a\x45\xdf\xa3",
    # EBML with a Segment: unknown sizes, CRC-32, Void, seek fields, rare masters.
    "mkv_ebml_mutate": lambda d: d[:4] == b"\x1a\x45\xdf\xa3",
    # QuickTime atoms (cmov, rdrf, ctab, tmcd, chpl, wave, ...): any ISO-BMFF head.
    "mov_atom_mutate": lambda d: d[4:8] in _ISOBMFF_HEAD_TYPES,
    # JPEG XL: bare codestream (FF 0A) or container signature.
    "jxl_mutate": lambda d: d[:2] == b"\xff\x0a" or d[:12] == b"\x00\x00\x00\x0cJXL \r\n\x87\n",
    # JP2 container signature: header boxes, tile-parts, rare marker segments.
    "jp2_struct_mutate": lambda d: d[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n",
    "avi_chunk_grow": _sniff_avi,
    # CAF magic + one chunk header; ARMovie signature + 20 header lines.
    "caf_chunk_mutate": _sniff_caf,
    "rpl_chunk_mutate": _sniff_rpl,
    # Nested AVI/WAV chunk fields and FLV tag-payload fields (GStreamer demuxers).
    "avi_field_mutate": _sniff_avi,
    "wav_field_mutate": _sniff_wav,
    "flv_field_mutate": _sniff_flv_fields,
    # FAT/NTFS boot sector or MFT/INDX record; ext superblock magic (ext4: + ext4-only
    # feature); ZFS uberblock or XDR nvlist; raw IP / Ethernet / pcap packet.
    "fat_field_mutate": _sniff_fat,
    "ntfs_record_mutate": _sniff_ntfs,
    "ext2_field_mutate": _sniff_ext2,
    "ext4_field_mutate": _sniff_ext4,
    "zfs_label_mutate": _sniff_zfs,
    "tcpip_packet_mutate": _sniff_tcpip,
    "json_mutate": _sniff_json,
    "sql_mutate": _sniff_sql,
    "ecdsa_field_mutate": _sniff_secp_payload,
    # FIPS 204 signature at the input tail: canonical hint block, z in bound.
    "mldsa_sig_mutate": _sniff_mldsa_sig,
    # FIPS 203 key at the input tail: dk by H(ek), ek by coefficients < q.
    "mlkem_key_mutate": _sniff_mlkem_key,
    # FIPS 205 signature size at the tail (<= 64-byte header), high entropy.
    "slhdsa_sig_mutate": _sniff_slhdsa_sig,
    # FIPS 206 signature (canonical s2 in its size window) or pk at the tail.
    "fndsa_mutate": _sniff_fndsa,
    # DER ECDSA-Sig-Value anywhere; uncompressed secp256k1 / P-256 point anywhere.
    "ecdsa_sig_mutate": _sniff_der_sig,
    "ec_point_mutate": _sniff_ec_point,
    # PKCS#1 RSA key DER anywhere; v1.5 block type 1 anywhere, type 2 at offset 0.
    "rsa_key_mutate": _sniff_rsa_key,
    "rsa_pad_mutate": _sniff_pkcs1_pad,
    # TL-UL hardware fuzzing instructions: no magic, the frames must decode.
    "tlul_mutate": _sniff_tlul,
    # known 32/64-bit modulus literal (NTT primes, 2^31-1, Goldilocks, ...), either endianness.
    "montgomery_word_mutate": _sniff_word_modulus,
    # secp256k1 field prime or curve order as a BE 32-byte literal.
    "montgomery_mutate": lambda d: (
        b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"
        b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xfe\xff\xff\xfc\x2f"
        in d
        or b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xfe"
        b"\xba\xae\xdc\xe6\xaf\x48\xa0\x3b\xbf\xd2\x5e\x8c\xd0\x36\x41\x41"
        in d
    ),
}

# Distinct inputs whose format sniff results are remembered (per plan).
# Must cover the corpus: 256 thrashed at 470 seeds (fuzzgoat, 18% misses,
# build_ops 71 -> 60 us at 4096). ~1.1 MB when full.
_SNIFF_CACHE_MAX = 4096

# Fraction of selections on which a not-yet-seen format is still offered.
_FORMAT_BOOTSTRAP_RATE = 0.02
_LOG_MISS = math.log(1.0 - _FORMAT_BOOTSTRAP_RATE)

# available() calls between re-checks of context gates that ignore the input
# (per fuzzer). In-run they cost ~51 of ~128 us per mutate and change a few
# times per campaign; an operator they enable shows up <= this many calls late.
PRED_REFRESH_CALLS = 64


def _live_formats(fuzzer) -> set:
    """The fuzzer's set of formats seen in real input, created on first use."""
    live = getattr(fuzzer, "_live_formats", None)
    if live is None:
        live = set()
        with contextlib.suppress(AttributeError):
            fuzzer._live_formats = live
    return live


def _trickle(rng, k: int) -> list[bool]:
    """*k* independent bootstrap coin flips at ``_FORMAT_BOOTSTRAP_RATE``.

    Draws geometric gaps between hits, not one coin per format: successes + 1
    draws (~2 for 54 formats) instead of *k*. Same distribution, different
    stream than per-format coins. Permissive (all True) without an rng or
    with a mock that does not return floats.

        u -> gap = floor(log(1 - u) / log(1 - p))   failures before a hit
    """
    if rng is None:
        return [True] * k
    keep = [False] * k
    try:
        pos = -1
        while True:
            pos += int(math.log(1.0 - float(rng.random())) / _LOG_MISS) + 1
            if pos >= k:
                return keep
            keep[pos] = True
    except (TypeError, ValueError, AttributeError):
        # Mock/stub fuzzer in tests -- stay permissive rather than
        # silently hiding operators.
        return [True] * k


def _reads_input(fn: Callable) -> bool:
    """Whether a ``(fuzzer, data)`` gate can read *data* (True when unsure).

    From the bytecode: the second parameter is loaded, or captured by a
    nested function. Anything without a code object counts as reading it.
    """
    code = getattr(fn, "__code__", None)
    if code is None or code.co_argcount < 2:
        return code is None
    name = code.co_varnames[1]
    if name in code.co_cellvars:
        return True
    for ins in dis.get_instructions(code):
        if not ins.opname.startswith("LOAD_FAST"):
            continue
        arg = ins.argval
        if arg == name or (isinstance(arg, tuple) and name in arg):
            return True
    return False


def _split_gates(groups) -> tuple[list, list]:
    """``(fn, slots)`` gates split into (reads the input, input-free)."""
    per_call, steady = [], []
    for fn, slots in groups:
        (per_call if _reads_input(fn) else steady).append((fn, tuple(slots)))
    return per_call, steady


@dataclass
class _GateCache:
    """Steady gate results for one fuzzer, valid for one plan and `left` calls."""

    plan: "_Plan"
    left: int
    oks: list[bool]


# Distinct sniff results whose format masks one fuzzer remembers. Few exist
# (most seeds match no format); the cap only bounds a pathological corpus.
_FORMAT_MEMO_MAX = 64
# Distinct per-call gate results whose op lists one format memo keeps.
_OP_LIST_MAX = 64


@dataclass
class _FormatMemo:
    """Format mask for one sniff result (see ``_format_mask``)."""

    plan: "_Plan"
    live: set
    live_len: int
    mask: list[bool]
    pending: list[int]
    # Steady gate results applied to `mask` (identity = gate epoch).
    gates: "_GateCache | None" = None
    # per-call gate results -> (slots, names) of the ops they enable
    ops: dict = field(default_factory=dict)


def _format_available(name: str) -> Callable[[object, bytes], bool]:
    sniff = _FORMAT_SNIFFERS[name]

    def _check(fuzzer, data) -> bool:
        if fuzzer is None:
            return True
        live = _live_formats(fuzzer)
        # Check live first: once a format has been confirmed live, every
        # later call for that op is a plain set lookup instead of re-running
        # sniff() (a struct.unpack for STL, a chained byte-prefix check for
        # others) on every exec -- and live is the steady-state case for the
        # rest of a real fuzzing run once any matching seed has been seen.
        # Equivalent to the old sniff-first order: sniff() re-matching an
        # already-live format was always a same-result no-op add() before.
        if name in live:
            return True
        if data and sniff(data):
            live.add(name)  # real file of this format seen — keep it live
            return True
        # Never seen this format: keep a thin bootstrap trickle so a target
        # that does parse it can still be reached from a garbage corpus.
        return _trickle(getattr(fuzzer, "_rng", None), 1)[0]

    # Lets OperatorRegistry plan this op as format-gated and batch its draw.
    _check.format_name = name
    return _check


# Detected crypto -> format ops live from the first exec: the target carries
# the algorithm, so its inputs are worth the op before any seed sniffs.
_CRYPTO_FORMATS: dict[CryptoAlgo, tuple[str, ...]] = {
    CryptoAlgo.MLDSA: ("mldsa_sig_mutate",),
    CryptoAlgo.MLKEM: ("mlkem_key_mutate",),
    CryptoAlgo.SLHDSA: ("slhdsa_sig_mutate",),
    CryptoAlgo.FNDSA: ("fndsa_mutate",),
    CryptoAlgo.SECP256K1: ("ecdsa_sig_mutate", "ec_point_mutate"),
    CryptoAlgo.P256: ("ecdsa_sig_mutate", "ec_point_mutate"),
}


def arm_crypto(fuzzer, algos) -> None:
    """Mark the format ops of every detected algorithm live on *fuzzer*.

    Example: ``arm_crypto(f, {CryptoAlgo.MLDSA})`` offers ``mldsa_sig_mutate``
    on every input, as if a signature seed had already been seen.
    """
    live = _live_formats(fuzzer)
    for algo in algos:
        live.update(_CRYPTO_FORMATS.get(algo, ()))


def format_gate_matches(name: str, data: bytes) -> bool | None:
    """Did *name*'s own format sniffer match *data*?

    ``None`` for an operator that is not sniffer-gated -- it is applicable
    to anything, which is a different answer from "no".

    Exists because availability and applicability are not the same thing,
    and per-operator success rates were quietly dividing by the wrong one.
    An operator is *offered* on inputs it cannot possibly act on, by two
    separate mechanisms in ``_format_available``: the bootstrap trickle
    offers a never-seen format on non-matching input, and -- much larger on
    a mixed corpus -- once a format has been seen once, ``name in live``
    short-circuits and the operator is offered on *every* input for the
    rest of the run, matching or not. One PNG in the corpus makes
    png_chunk_mutate available on every JPEG thereafter.

    Both are deliberate: the gate is about whether a format is relevant to
    this target, and the mutators decline on input they cannot parse. But
    counting those selections in an operator's denominator measures the
    corpus, not the operator. On a corpus containing none of its format an
    operator's reported rate is essentially the trickle rate, which says
    nothing about whether it works.
    """
    sniff = _FORMAT_SNIFFERS.get(name)
    if sniff is None:
        return None
    if not data:
        return False
    try:
        return bool(sniff(data))
    except Exception:  # pragma: no cover - a sniffer must not break accounting
        return False


def _weizz_tags_available(f, data: bytes) -> bool:
    """True when --weizz-tags is on and *data* has a usable StructureMap."""
    if not getattr(f, "weizz_tags", False):
        return False
    meta = getattr(f, "seed_meta", None)
    if not meta:
        return False
    # seed_meta may be keyed by bytes or by seed key string; try both.
    entry = meta.get(data)
    if entry is None:
        key_fn = getattr(f, "_seed_key", None)
        if key_fn is not None:
            entry = meta.get(key_fn(data))
    if not entry:
        return False
    if entry.get("weizz_tags_dirty"):
        return False
    return bool(entry.get("weizz_tags_rle"))


def _has_dictionary(f, _d) -> bool:
    return bool(getattr(f, "dictionary", None))


def _has_literals(f, d) -> bool:
    """Dictionary or cmplog tokens (literal_mismatch)."""
    return _has_dictionary(f, d) or bool(getattr(getattr(f, "_cmplog", None), "tokens", None))


def _has_grammar(f, _d) -> bool:
    return bool(getattr(f, "grammar", None))


def _is_text_input(_f, d) -> bool:
    """c_source_mutate: source-level rules only make sense on text."""
    from fuzzer_tool.core.mutations.generic import InputMode, input_mode  # noqa: PLC0415

    return input_mode(d) is InputMode.TEXT


def _has_delims(_f, d) -> bool:
    return _tree_mutator_has_delims(d)


def _region_sized(_f, d) -> bool:
    # Needs a parent region profile to confine itself to; _REGION_MIN_LEN in
    # services/operators.py is the same 512, kept as a literal here so the
    # registry stays free of a services import.
    return len(d) >= 512


def _has_msgs(_f, d) -> bool:
    return _split_msgs(d) is not None


def _has_quad(_f, d) -> bool:
    """inet_forms: a canonical dotted-quad IPv4 literal."""
    return _inet_has_quad(d)


def _pca_jitter_available(f, d) -> bool:
    """Needs a fitted content model (--content-novelty-seed) and a format
    table marking at least one ``data`` span over this input."""
    novelty = getattr(f, "_content_novelty", None)
    model = getattr(novelty, "model", None)
    if model is None or not model.fitted or len(d) < _PCA_MIN_LEN:
        return False
    learner = getattr(f, "_format_learner", None)
    return _data_mask(getattr(learner, "hypotheses", None), len(d)) is not None


# Input-only gates: available() caches them per input content.
_has_delims.availability = Availability.INPUT
_has_quad.availability = Availability.INPUT
_has_msgs.availability = Availability.INPUT
_region_sized.availability = Availability.INPUT
_is_text_input.availability = Availability.INPUT


def _grimoire_book(f):
    stage = getattr(f, "_grimoire", None)
    return None if stage is None else stage.book


# Availability predicates mirror the historic build_ops() conditions.
_AVAILABLE: dict[str, Callable[[object, bytes], bool] | None] = {
    # format ops — gated on the format being relevant to this target
    **{n: _format_available(n) for n in _FORMAT_SNIFFERS},
    # dictionary ops — only when a dictionary is loaded
    "dict_insert": _has_dictionary,
    "dict_replace": _has_dictionary,
    "dict_overwrite": _has_dictionary,
    "dict_prepend": _has_dictionary,
    "dict_append": _has_dictionary,
    "token_dup": _has_dictionary,
    "dict_compound": _has_dictionary,
    "literal_mismatch": _has_literals,
    "token_repair": _has_literals,
    "token_tile": _has_literals,
    "inet_forms": _has_quad,
    "pca_jitter": _pca_jitter_available,
    # model / engine-gated ops
    # bit_cross and arith_mid use parent_key only to skip ancestors/descendants
    # as donors (recorded under --lineage). Without it the ancestor test is a
    # no-op and _recombine still declines children equal to either parent, so
    # they are always available. geo_mid/power_mid stay gated: they trail
    # arith_mid on every synthetic gate and are unmeasured on real targets.
    "geo_mid": lambda f, _d: bool(getattr(f, "_use_lineage", False)),
    "power_mid": lambda f, _d: bool(getattr(f, "_use_lineage", False)),
    # needs the parent_key -> bytes chain; the 3-seed operators need no lineage
    "lineage_step": lambda f, _d: bool(getattr(f, "_use_lineage", False)),
    "markov_bytes": lambda f, _d: bool(getattr(f, "markov_trained", False)),
    "cem_bytes": lambda f, _d: bool(
        getattr(f, "mc", None)
        and getattr(f, "mc_cem", False)
        and getattr(f.mc, "cem_fitted", False)
    ),
    "grammar_mutate": _has_grammar,
    "grammar_tree_mutate": _has_grammar,
    "gramatron_random": _has_grammar,
    "gramatron_splice": _has_grammar,
    "gramatron_recurse": _has_grammar,
    "fsm_regen": lambda f, _d: bool(getattr(f, "fsm", None)),
    "region_shuffle": _region_sized,
    # sequence edits need a message-boundary model; sniffed from the input
    "seq_mutate": _has_msgs,
    "seq_rule": _has_msgs,
    "redqueen_xform": _has_cmplog_pairs,
    "gradient_cmp": _has_cmplog_pairs,
    "cmp_solve": _has_cmplog_pairs,
    "gradient_descent": _has_cmplog_pairs,
    "fox_newton": _has_secant_fit,
    "condstmt_solve": _has_cmplog_pairs,
    "magic_byte_search": _has_cmplog_pairs,
    "climb_hill": _has_cmplog_pairs,
    # Needs recorded comparison *outcomes*, not just operand pairs: the
    # shim only emits the result field in trace mode, and without it there
    # is no predicate to negate.
    "path_negate": _has_branch_records,
    # per-input ops
    "redqueen": _redqueen_available,
    "redqueen_batch": _has_redqueen_matches,
    # Revizor boosting: needs this seed's colorization taints (cached only).
    "taint_boost": _has_color_taints,
    # regularity op that measures the corpus rather than the seed
    "invariant_break": _has_corpus_samples,
    # learned checksum model (gated on a recovered GF(2) polynomial OR a
    # recovered integer-modulus model -- an Adler/Fletcher target would
    # otherwise recover a model the operator could never use)
    "crc_learn": lambda f, _d: bool(
        getattr(f, "checksum_learner", None) and f.checksum_learner.ensure_model()
    ),
    # learned taus88-family PRNG state (see core/prng_state_learner.py) --
    # gated on an already-recovered, verified state; recovery itself runs
    # off cmplog observations in the fuzz loop, not here.
    "prng_predict": lambda f, _d: bool(
        getattr(f, "prng_state_learner", None) and f.prng_state_learner.has_state()
    ),
    # NEUZZ-style sign-directed ladder: needs a FITTED saliency model
    # (core/schedulers/pos_saliency.py). warm() also gives a first refit its chance,
    # so the operator can come alive even if the position arena rarely draws the arm.
    "saliency_ladder": lambda f, _d: bool(
        getattr(f, "_pos_saliency", None) is not None and f._pos_saliency.warm()
    ),
    # Second-order coupled bytes: needs --byte-interaction pairs for this parent.
    "coupled_pair": lambda f, d: bool(
        getattr(f, "_byte_interaction", None) is not None and f._byte_interaction.has_data(d)
    ),
    # Viterbi fields: needs --field-hmm and at least two spans in this parent.
    "hmm_segment": lambda f, d: bool(
        getattr(f, "_field_hmm", None) is not None and f._field_hmm.has_spans(d)
    ),
    # flag-gated base op
    "regex_bomb": lambda f, _d: bool(getattr(f, "enable_regex_bomb", False)),
    "x86_chunk_mutate": lambda f, _d: bool(getattr(f, "enable_x86_mutator", False)),
    "arm_chunk_mutate": lambda f, _d: bool(getattr(f, "enable_arm_mutator", False)),
    # TSP neighbourhood (Phase 1 / C2) — off until --op-span-reverse / --op-span-relocate
    "span_reverse": lambda f, _d: bool(getattr(f, "op_span_reverse", False)),
    # AFL deterministic sweep as an arbitrated arm (T1-1); --op-afl-det
    "afl_det": lambda f, d: bool(d) and bool(getattr(f, "op_afl_det", False)),
    "span_relocate": lambda f, _d: bool(getattr(f, "op_span_relocate", False)),
    # Append-only insert for linear instruction inputs; --op-append
    "tail_append": lambda f, _d: bool(getattr(f, "op_append", False)),
    # Poly1305 tag repair needs the one-time key; --poly1305-key
    "poly1305_fix": lambda f, _d: getattr(f, "poly1305_key", None) is not None,
    # Merkle-Damgard length extension needs the hash and key length; --hlx-algo
    "hash_len_ext": lambda f, _d: getattr(f, "hlx_algo", None) is not None,
    # Closed-form single-round SHA-256 inversion needs a target; --rhx-target-word
    "reverse_hash": lambda f, _d: getattr(f, "rhx_target_word", None) is not None,
    # Truncated SHA-1 second preimage needs a prefix width; --sha1-collide-bits
    "sha1_collide": lambda f, _d: getattr(f, "sha1_collide_bits", None) is not None,
    # Reed-Solomon parity repair / symbol errors need the parity length; --rs-nsym
    "rs_fix": lambda f, _d: getattr(f, "rs_nsym", None) is not None,
    # LDPC / turbo codeword streams have no magic: --ldpc-alist / --turbo-k.
    "ldpc_fix": lambda f, _d: getattr(f, "ldpc_code", None) is not None,
    "turbo_fix": lambda f, _d: getattr(f, "turbo_k", None) is not None,
    # Manchester and friends; --op-line-code
    "line_code": lambda f, _d: bool(getattr(f, "op_line_code", False)),
    # CRC forging; --op-crc-forge. Shorter inputs cannot be solved.
    "crc_forge": lambda f, d: bool(getattr(f, "op_crc_forge", False)) and len(d) >= _CRC_FORGE_MIN,
    "c_source_mutate": _is_text_input,
    # Grimoire (--grimoire): extend/string need generalized inputs in the book;
    # recurse also needs this parent to be one of them.
    "grimoire_extend": lambda f, _d: _grimoire_book(f) is not None and _grimoire_book(f).seeds > 0,
    "grimoire_string": lambda f, _d: (
        _grimoire_book(f) is not None and _grimoire_book(f).string_count >= 2
    ),
    "grimoire_recurse": lambda f, d: (
        _grimoire_book(f) is not None and _grimoire_book(f).items_of(d) is not None
    ),
    # Keep the prefix that reached an automaton frontier state; --ltl
    "ltl_prefix": lambda f, _d: bool(getattr(f, "ltl", None)),
    # dispatch-only, never selectable
    # colorization: gated on cmplog pairs. The handler is a byte randomizer
    # that prefers offsets appearing in comparison operands (CmplogColorizer),
    # and without pairs it degrades to picking offsets at random -- weaker
    # than havoc, which already covers that. Gating it on the signal it needs
    # is what makes it worth a selection slot.
    #
    # It was `_never` before, which the comment justified only as "keeps
    # historic build_ops behavior". That behaviour was an accident, not a
    # decision: colorization sat in the dispatch table and in no op list, so
    # nothing could ever draw it, and the registry refactor preserved the
    # accident faithfully enough to pin it with a test.
    #
    # Note this operator is not colorization in the AFL++ sense -- it does not
    # hold the execution path fixed, because a mutation operator has no way to
    # execute anything. The real pass is core/colorization.py, driven by
    # Fuzzer._colorize_seed() under --colorize.
    "colorization": lambda f, _d: bool(getattr(getattr(f, "_cmplog", None), "pairs", None)),
    # Weizz P2/P3 field/chunk/repair operators — only when the feature is
    # enabled and the parent seed already carries a non-dirty StructureMap.
    "weizz_field_havoc": _weizz_tags_available,
    "weizz_chunk_dup": _weizz_tags_available,
    "weizz_chunk_delete": _weizz_tags_available,
    "weizz_chunk_swap": _weizz_tags_available,
    "weizz_tag_repair": _weizz_tags_available,
    # Synthesizes a fresh balanced-delimiter fragment via the cycle lemma
    # (core/tree_mutator.cycle_lemma_dyck_bytes) rather than mutating the
    # existing tree; only worth a slot when the seed already has nesting
    # delimiters to blend in with. See P2-2,
    # docs/handover/handover_generators_2026-09-20.md.
    "tree_generate": _has_delims,
    "nest_bomb": _has_delims,
}


def _mutator_adapter(mutator, engine) -> Callable:
    """Adapt MutatorBase.mutate() to the `_op_*` handler signature.

    Handlers are called as ``(buf, byte_idx, data)`` and return a
    bytearray replacement or None. MutatorBase works in bytes and takes
    the rng explicitly, so the adapter bridges the two and applies the
    max_len clamp centrally -- implementations must not be trusted to do
    it themselves, since an operator that silently grows the buffer past
    max_len is exactly the class of bug that has bitten this codebase
    before.

    The adapter is also the only place that sees the ``Fuzzer``: it
    projects it onto a ``MutationContext`` so a third-party mutator gets a
    declared four-field surface rather than the whole instance. Rebuilt
    per call rather than cached on the closure, because ``max_len`` moves
    under adaptive length capping and a stale cap would silently defeat
    the clamp below.
    """

    def _handler(buf, _byte_idx, data):
        f = engine.f
        context = MutationContext.from_fuzzer(f)
        max_len = context.max_len
        try:
            result = mutator.mutate(bytes(buf), f._rng, max_len=max_len, context=context)
        except Exception:  # noqa: BLE001 - third-party mutator
            log.warning("mutator %r raised during mutate()", mutator, exc_info=True)
            return None
        if not result or result == bytes(buf):
            return None
        return bytearray(result[:max_len] if max_len else result)

    _handler.__name__ = f"_op_{mutator.name}"
    return _handler


@dataclass(frozen=True)
class OperatorSpec:
    """Static registration metadata for one mutation operator.

    ``handler_name`` names a ``_op_<name>`` method on ``OperatorEngine``
    for the function-based operators (all the built-ins). ``mutator``
    is set instead for class-based mutators registered through
    ``register_mutator()``; exactly one of the two applies, and
    ``dispatch()`` resolves whichever is present.
    """

    name: str
    category: str
    handler_name: str
    available: Callable[[object, bytes], bool] | None = None
    mutator: object | None = None


@dataclass
class _Plan:
    """available()'s precomputed layout: names in registry order, the
    ungated mask, and each gated op's slot grouped by gate kind."""

    names: tuple[str, ...]
    always: list[bool]
    # context gate -> its slots (one call per distinct gate); steady gates
    # ignore the input and are re-checked every PRED_REFRESH_CALLS calls
    predicates: list[tuple[Callable, tuple[int, ...]]]
    formats: list[tuple[int, str, Callable[[bytes], bool]]]
    mutators: list[tuple[int, object]]
    # Availability.INPUT gates and mutators, cached per input in `sniffed`
    input_gates: list[tuple[Callable, tuple[int, ...]]] = field(default_factory=list)
    input_mutators: list[tuple[int, object]] = field(default_factory=list)
    input_slots: tuple[int, ...] = ()
    # input hash -> slots whose sniffer or input gate matched it (bounded,
    # _SNIFF_CACHE_MAX)
    sniffed: dict[int, frozenset[int]] = field(default_factory=dict)
    steady: list[tuple[Callable, tuple[int, ...]]] = field(default_factory=list)
    # last immutable input and its `sniffed` result: one parent feeds many calls
    last_data: bytes | None = None
    last_matched: frozenset[int] = frozenset()


def _input_hits(plan: _Plan, data: bytes) -> frozenset[int]:
    """Slots that *data* alone enables: matched sniffers, input-only gates."""
    hits = [i for i, _n, sniff in plan.formats if data and sniff(data)]
    for fn, slots in plan.input_gates:
        if fn(None, data):
            hits.extend(slots)
    hits.extend(i for i, m in plan.input_mutators if m.is_available(None, data))
    return frozenset(hits)


def _merge(plan: _Plan, slots: list[int], names: list[str], extra: list[int]) -> list[str]:
    """*names* plus the ops at ascending slots *extra*, kept in registry order.

    slots [2, 5, 9] + extra [7] -> insert at bisect_left(slots, 7) = 2.
    Inserted last-first so earlier insert points stay valid.
    """
    out = names.copy()
    for i in reversed(extra):
        out.insert(bisect_left(slots, i), plan.names[i])
    return out


class OperatorRegistry:
    """Registry/dispatcher of mutation operators (single source of truth)."""

    def __init__(self) -> None:
        self._ops: dict[str, OperatorSpec] = {}
        self._categories_cache: dict[str, set[str]] | None = None
        # available()'s plan, keyed on (registrations, table size): size
        # catches the direct ``_ops.pop`` some test teardowns do.
        self._version = 0
        self._plan: _Plan | None = None
        self._plan_key: tuple | None = None

    def register(self, spec: OperatorSpec) -> None:
        if spec.name in self._ops:
            raise ValueError(f"duplicate operator registration: {spec.name!r}")
        self._ops[spec.name] = spec
        self._categories_cache = None
        self._version += 1

    def register_mutator(self, mutator) -> None:
        """Register a ``MutatorBase`` instance as an operator.

        Lets a self-contained mutator class join the operator table without
        adding a ``_op_<name>`` method to ``OperatorEngine`` — see
        ``core/mutator_interface``. Existing function-based operators are
        unaffected; the two kinds coexist in one table and schedulers
        cannot tell them apart, which is the point.
        """
        name = getattr(mutator, "name", "")
        if not name:
            raise ValueError(f"mutator {mutator!r} has no name")
        if not callable(getattr(mutator, "mutate", None)):
            raise TypeError(f"mutator {name!r} has no callable mutate()")
        self.register(
            OperatorSpec(
                name=name,
                category=getattr(mutator, "category", "adaptive"),
                handler_name="",  # resolved via the mutator, not the engine
                # The predicate is handed the same narrow context as
                # mutate(), not the fuzzer -- see core/mutator_interface.
                available=lambda f, d, _m=mutator: _m.is_available(
                    MutationContext.from_fuzzer(f), d
                ),
                mutator=mutator,
            )
        )

    def mutators(self) -> list[object]:
        """Every registered ``MutatorBase`` instance (not function ops)."""
        return [s.mutator for s in self._ops.values() if s.mutator is not None]

    def notify_new_coverage(self, seed: bytes, new_edges: int) -> None:
        """Fan out a new-coverage event to every registered mutator.

        Exceptions are contained: a misbehaving third-party mutator must
        not take down the fuzz loop over a feedback hook.
        """
        for mutator in self.mutators():
            try:
                mutator.on_new_coverage(seed, new_edges)
            except Exception:  # noqa: BLE001 - third-party hook
                log.warning("on_new_coverage failed for %r", mutator, exc_info=True)

    def names(self) -> list[str]:
        """All registered operator names, in registration order."""
        return list(self._ops)

    def specs(self) -> list[OperatorSpec]:
        """All registered specs, in registration order."""
        return list(self._ops.values())

    def dispatch(self, engine) -> dict[str, Callable]:
        """Map every registered operator name to its handler on *engine*.

        Function-based operators resolve to their ``_op_<name>`` method;
        raises AttributeError if one is registered without a handler,
        since that is a bug. Class-based mutators resolve to an adapter
        that presents the same ``(buf, byte_idx, data)`` signature.
        """
        table: dict[str, Callable] = {}
        for name, spec in self._ops.items():
            if spec.mutator is not None:
                table[name] = _mutator_adapter(spec.mutator, engine)
            else:
                table[name] = getattr(engine, spec.handler_name)
        return table

    def available(self, fuzzer, data: bytes, ctx: MutationContext | None = None) -> list[str]:
        """Operator names whose availability predicate passes for *fuzzer*.

        Mirrors the historic build_ops() conditions (dictionary, markov,
        cem, grammar, cmplog, per-input redqueen). *ctx* is the caller's
        round snapshot (``OperatorEngine.mutate``); None builds one.
        """
        # One pass per gate kind over a precomputed mask, then one C-level
        # compress: no per-op kind dispatch (was ~44 of 73 us per call).
        plan = self._current_plan()
        # Gate kinds own disjoint slots: steady gates ride in the format mask.
        gates = self._steady_cache(plan, fuzzer, data)
        mask, pending, memo = self._format_mask(plan, fuzzer, data, gates)

        # Context gates (slow path): each distinct gate once.
        oks = tuple(bool(fn(fuzzer, data)) for fn, _slots in plan.predicates)
        if plan.mutators:
            # One fuzzer snapshot per call, not one per class-based mutator.
            if ctx is None:
                ctx = MutationContext.from_fuzzer(fuzzer)
            oks += tuple(bool(m.is_available(ctx, data)) for _i, m in plan.mutators)

        slots, names = self._op_list(plan, mask, oks, memo)
        if not pending:
            return names.copy()

        # One batched draw for every unseen format, in registry order.
        keep = _trickle(getattr(fuzzer, "_rng", None), len(pending))
        extra = [i for i, ok in zip(pending, keep, strict=True) if ok]
        return _merge(plan, slots, names, extra)

    @staticmethod
    def _op_list(
        plan: "_Plan", mask: list, oks: tuple, memo: "_FormatMemo | None"
    ) -> tuple[list[int], list[str]]:
        """Slots and names *mask* enables once per-call gate results *oks* land.

        Memoized per format memo on *oks*: most calls repeat the previous
        call's gates, so the 390-slot fan-out and compress run once
        (fuzzgoat: ~8 of 40 us per call). Callers copy before editing.
        """
        cache = memo.ops if memo is not None else None
        hit = cache.get(oks) if cache is not None else None
        if hit is not None:
            return hit

        full = mask.copy()
        n_pred = len(plan.predicates)
        for (_fn, slots), ok in zip(plan.predicates, oks, strict=False):
            for i in slots:
                full[i] = ok
        for (i, _m), ok in zip(plan.mutators, oks[n_pred:], strict=True):
            full[i] = ok

        hit = (list(compress(range(len(full)), full)), list(compress(plan.names, full)))
        if cache is not None:
            if len(cache) >= _OP_LIST_MAX:
                cache.clear()
            cache[oks] = hit
        return hit

    @staticmethod
    def _steady_cache(plan: "_Plan", fuzzer, data: bytes) -> "_GateCache":
        """Input-free context gates, re-run every PRED_REFRESH_CALLS calls.

        Cached on the fuzzer (like ``_live_formats``), so two fuzzers never
        share results; a new plan or a fuzzer without attributes re-runs.
        Format memos key on its identity: a refresh whose results changed is
        a new object; an unchanged one keeps the object and the memos.
        """
        cache = getattr(fuzzer, "_gate_cache", None)
        if cache is not None and cache.plan is plan and cache.left > 0:
            cache.left -= 1
            return cache

        oks = [bool(fn(fuzzer, data)) for fn, _slots in plan.steady]
        if cache is not None and cache.plan is plan and cache.oks == oks:
            cache.left = PRED_REFRESH_CALLS - 1
            return cache

        cache = _GateCache(plan, PRED_REFRESH_CALLS - 1, oks)
        with contextlib.suppress(AttributeError):
            fuzzer._gate_cache = cache
        return cache

    @staticmethod
    def _apply_steady(plan: "_Plan", mask: list, cache: "_GateCache") -> None:
        """Write *cache*'s steady results into their slots."""
        for (_fn, slots), ok in zip(plan.steady, cache.oks, strict=True):
            for i in slots:
                mask[i] = ok

    def _format_mask(
        self, plan: "_Plan", fuzzer, data: bytes, gates: "_GateCache"
    ) -> tuple[list, list[int], "_FormatMemo | None"]:
        """``plan.always``, the format pass and the steady gates; memoized per fuzzer.

        The pass depends on the input only through its sniff result, and most
        seeds share one (fuzzgoat: none match), so the mask is kept per
        result: plan, live-format set, sniff and gate epoch equal -> same
        mask. The pass walked every format slot per call; the steady fan-out
        wrote 40 slots per call. The mask is shared with the memo: read only.
        """
        live = getattr(fuzzer, "_live_formats", None)
        memos = getattr(fuzzer, "_format_memo", None)
        if live is None or not isinstance(memos, dict):
            mask = plan.always.copy()
            pending = self._sniff_formats(plan, mask, fuzzer, data)
            self._apply_steady(plan, mask, gates)
            self._init_memo(fuzzer)
            return mask, pending, None

        matched = self._matched(plan, data)
        memo = memos.get(matched)
        # live only grows in place (add), so identity + size pin its contents.
        fresh = memo is not None and memo.plan is plan and memo.live is live
        if fresh and memo.live_len == len(live) and memo.gates is gates:
            return memo.mask, memo.pending, memo

        mask = plan.always.copy()
        pending = self._sniff_formats(plan, mask, fuzzer, data, matched)
        self._apply_steady(plan, mask, gates)
        if len(memos) >= _FORMAT_MEMO_MAX:
            memos.clear()
        memo = _FormatMemo(plan, live, len(live), mask, pending, gates)
        memos[matched] = memo
        return mask, pending, memo

    @staticmethod
    def _init_memo(fuzzer) -> None:
        """Give *fuzzer* an empty memo table; stubs without attributes skip it."""
        if fuzzer is None:
            return
        with contextlib.suppress(AttributeError):
            fuzzer._format_memo = {}

    @staticmethod
    def _matched(plan: "_Plan", data: bytes) -> frozenset[int]:
        """Slots *data* enables by content, cached per hash in ``plan.sniffed``."""
        # Sniffers and input-only gates are pure in the input, and one
        # parent seed feeds many execs: evaluate each content once (keyed by
        # hash, so big seeds are not pinned).
        # Same immutable object as last call: skip the hash (bytes only, a
        # bytearray can change in place under the same identity).
        if data is plan.last_data:
            return plan.last_matched

        key = hash64(data) if data else 0
        matched = plan.sniffed.get(key)
        if matched is None:
            matched = _input_hits(plan, data)
            if len(plan.sniffed) >= _SNIFF_CACHE_MAX:
                plan.sniffed.clear()
            plan.sniffed[key] = matched
        if type(data) is bytes:
            plan.last_data, plan.last_matched = data, matched
        return matched

    @staticmethod
    def _sniff_formats(
        plan: "_Plan", mask: list, fuzzer, data: bytes, matched: frozenset[int] | None = None
    ) -> list[int]:
        """Mark live or sniffed formats and input-only gates; return slots
        awaiting the trickle. Formats keep applying hits to this fuzzer's
        live set."""
        formats = plan.formats
        if matched is None:
            matched = OperatorRegistry._matched(plan, data)
        for i in plan.input_slots:
            mask[i] = i in matched

        if fuzzer is None:
            for i, _name, _sniff in formats:
                mask[i] = True
            return []

        live = _live_formats(fuzzer)
        pending = []
        for i, name, _sniff in formats:
            if name in live:
                mask[i] = True
            elif i in matched:
                live.add(name)  # real file of this format seen -- keep it live
                mask[i] = True
            else:
                pending.append(i)
        return pending

    def _current_plan(self) -> "_Plan":
        key = (self._version, len(self._ops))
        if key != self._plan_key:
            self._plan = self._build_plan()
            self._plan_key = key
        return self._plan

    def _build_plan(self) -> "_Plan":
        """Registry-ordered names plus per-gate slot lists, built once.

        Gates are grouped by function identity (one call per distinct gate)
        and split by what they read (see ``Availability``).
        """
        plan = _Plan(names=tuple(self._ops), always=[], predicates=[], formats=[], mutators=[])
        groups: dict[int, tuple[Callable, list[int]]] = {}
        input_groups: dict[int, tuple[Callable, list[int]]] = {}
        for i, spec in enumerate(self._ops.values()):
            plan.always.append(spec.available is None)
            fmt = getattr(spec.available, "format_name", None)
            if spec.available is None:
                continue
            if spec.mutator is not None:
                if spec.mutator.availability is Availability.INPUT:
                    plan.input_mutators.append((i, spec.mutator))
                else:
                    plan.mutators.append((i, spec.mutator))
            elif fmt is not None:
                plan.formats.append((i, spec.name, _FORMAT_SNIFFERS[fmt]))
            else:
                pure = getattr(spec.available, "availability", None) is Availability.INPUT
                target = input_groups if pure else groups
                target.setdefault(id(spec.available), (spec.available, []))[1].append(i)

        plan.predicates, plan.steady = _split_gates(groups.values())
        plan.input_gates = [(fn, tuple(slots)) for fn, slots in input_groups.values()]
        plan.input_slots = tuple(
            [i for _fn, slots in plan.input_gates for i in slots]
            + [i for i, _m in plan.input_mutators]
        )
        return plan

    def categories(self) -> dict[str, set[str]]:
        """Derived category -> operator-names taxonomy."""
        if self._categories_cache is None:
            cats: dict[str, set[str]] = {}
            for spec in self._ops.values():
                cats.setdefault(spec.category, set()).add(spec.name)
            self._categories_cache = cats
        return self._categories_cache

    def category_of(self, name: str) -> str:
        return self._ops[name].category


REGISTRY = OperatorRegistry()

# Deterministic registration order: category-band order (the historic taxonomy
# band order, bit first) with operator names sorted within each band. Set
# iteration order is hash-dependent, so registration must not rely on it —
# REGISTRY.names()/available() ordering feeds scheduler arm creation and the
# op list handed to select_op, which must be reproducible for a fixed seed.
for _cat in _CATEGORIES:
    for _op in sorted(_CATEGORIES[_cat]):
        REGISTRY.register(
            OperatorSpec(
                name=_op,
                category=_cat,
                handler_name=f"_op_{_op}",
                available=_AVAILABLE.get(_op),
            )
        )

# Class-based Weizz P2 mutators (MutatorBase). Import triggers self-register
# via REGISTRY.register_mutator; is_available stays False until --weizz-tags.
# Kept separate from the static _CATEGORIES table so the function-based
# weizz_field_havoc / weizz_chunk_* ops coexist under different names.
# FormatFuzzer structural mutators (MutatorBase). Self-register on import;
# is_available stays False until --formatfuzzer is set and the matching
# binary is present. See docs/handover/handover_done_2026-09-06.md.
import fuzzer_tool.core.mutations.align_splice  # noqa: E402,F401
import fuzzer_tool.core.mutations.formatfuzzer  # noqa: E402,F401
import fuzzer_tool.core.mutations.weizz_structural  # noqa: E402,F401
