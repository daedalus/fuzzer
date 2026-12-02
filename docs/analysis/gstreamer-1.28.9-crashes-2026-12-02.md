# GStreamer 1.28.9 Crash Analysis

**Target**: `/home/dclavijo/fuzzing/builds/gstreamer_read_1.28.9_noasan.so`
**SHA256**: `378137c40c362b96` (latest; older crashes: `d3589f256ebb5741`, `cfdfee4805763f32`)
**Crashes analyzed**: 13 `.txt` reports in `~/fuzzing/gstreamer_read_1.28.9_noasan.so/crashes/`
**Date**: 2026-12-02

---

## Summary by Signal

| Signal | Count | Type |
|--------|-------|------|
| SIGABRT (6) | 9 | GLib assertion / `g_critical` (fatal) |
| SIGTRAP (5) | 1 | GLib assertion (`int3` in `g_logv`) |
| SIGSEGV (11) | 3 | Null pointer dereference |

**All 10 abort/trap crashes share `g_log` in the stack** — the build treats GLib warnings/criticals as fatal (`G_DEBUG=fatal-warnings` or assertions enabled).

---

## Group A: Assertion Failures (`g_log` → SIGABRT/SIGTRAP) — 10 crashes

| # | File | Parser | Crash Site | Input Format |
|---|------|--------|------------|--------------|
| 1 | `fab43d88` | subparse | `gst_adapter_map` ← `gst_sub_parse_chain:1615` | Subtitle |
| 2 | `91a8655d` | qtdemux | `gst_util_uint64_scale_int_round` ← `gst_isoff_qt_sidx_parser_add_data:134` | MP4 (`ftypiso5`) |
| 3 | `26440e20` | qtdemux | `gst_codec_utils_aac_caps_set_level_and_profile:538` ← `gst_qtdemux_handle_esds:18745` | MP4 (`ftypiso5`) |
| 4 | `e4669039` | auparse | `gst_au_parse_chain:379` | AU audio (`.snd`) |
| 5 | `57706fcc` | matroska | `gst_matroska_track_init_audio_context:96` | WebM/Matroska |
| 6 | `e3a075a1` | qtdemux | `qtdemux_parse_moof:4127` | MP4 (`ftypiso5`) |
| 7 | `7c754c56` | flvdemux | `gst_pad_push_data:4859` ← `gst_flv_demux_parse_tag_video:2718` | FLV |
| 8 | `8960c92d` | avidemux | `gst_element_add_pad` ← `gst_avi_demux_expose_streams:1925` | AVI (RIFF) |
| 9 | `3ffc39ed` | matroska | `gst_pad_push_data:4864` ← `gst_matroska_demux_parse_blockgroup_or_simpleblock:5343` | WebM/Matroska |
| 10 | `662bd857` | qtdemux | `g_realloc` ← `g_ptr_array_sized_new` ← `qtdemux_parse_sgpd:4008` (SIGTRAP) | MP4 (`ftypisom`) |

**Root cause**: Malformed input triggers `g_assert` / `g_return_if_fail` in GStreamer or GLib. In a release build without fatal masks, these would log and continue; here they abort.

---

## Group B: Null Pointer Dereference (SIGSEGV) — 3 crashes

| # | File | Crash Site | Fault Addr | Input | Note |
|---|------|------------|------------|-------|------|
| 11 | `85f9a51b` | `matroska-demux.c:3810` | `0x0` | WebM | `exec_count=8`, similarity 1.00 to seed_7 |
| 12 | `74b34fa7` | `matroska-demux.c:3810` | `0x0` | WebM | `exec_count=8`, identical input to #11, older build (`d3589f`) |
| 13 | `6d28d0df` | `matroska-demux.c:3810` | `0x1` | WebM | `exec_count=10`, similarity 1.00 to seed_9, oldest build (`cfdfee`) |

**Root cause**: `gst_matroska_demux_parse_blockgroup_or_simpleblock` dereferences a null/invalid pointer (likely missing track or stream context). True memory-safety bug.

---

## Format Distribution

| Format | Count |
|--------|-------|
| Matroska/WebM | 5 |
| MP4/ISOBMFF (qtdemux) | 4 |
| FLV | 1 |
| AVI | 1 |
| AU | 1 |
| Subtitle | 1 |

---

## Mutation Ops Observed

`template_saturate`, `checksum_repair`, `bit_clear`, `hadamard_oa`, `radamsa_num`, `ratio_flip_e3`, `ratio_flip_e5`, `negabinary`, `chunk_overlap`, `swap_regions`, `nest_bomb`, `pairing_fn`, `length_shrink`, `truncate`, `dict_replace`.

No single mutator is responsible — crashes span the full operator set.

---

## Key Takeaways

1. **Matroska demuxer is the most crash-prone** (5/13), including all 3 hard SIGSEGVs.
2. **`qtdemux` assertion failures dominate MP4 crashes** (4/4): `sgpd`, `sidx`, `esds`, `moof`.
3. **The 3 SIGSEGVs are the same bug** across builds (same line `matroska-demux.c:3810`, seeds 7/9). Rediscovered after each rebuild.
4. **No ASAN means heap overflows/UAFs are invisible** unless they hit an unmapped page. The 10 assertion crashes likely mask deeper corruption ASAN would catch.
5. **Mutation diversity is high** — no single mutator dominates.
