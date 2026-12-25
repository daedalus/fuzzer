"""LOCKED evaluation set for paired benchmarking.

Frozen once so arms cannot be tuned against a moving target. Changing
anything here invalidates comparison against results recorded before the
change -- add a new named set instead of editing an existing one, and say
in the commit which set a number came from.

Why a fixed matrix rather than "run the bench script again": the existing
harnesses (``tools/lib/bench.sh``, ``tools/lib/bench_sweep.sh``) run one unseeded
campaign per arm on ``targets/png_read`` and compare raw edge counts. That
is a single sample of a stochastic process, so the difference between two
arms is mostly the difference between two draws. A locked ``(target, seed)``
matrix makes the comparison *paired*: every arm sees exactly the same
starting conditions, and the unit of analysis becomes the per-cell
win/loss rather than the aggregate.

Selection criteria for the targets:

* mixed structure. ``png_read`` and ``jpeg_read`` are chunked/segmented
  formats where dictionary and grammar operators matter; ``zlib_read``
  and ``lz4_read`` are compressed streams where they do not; ``grep_read``
  is text; ``secp256k1_read`` is dense fixed-width equality and range
  checks over keys and signatures; ``cmplog_exercise`` is a synthetic
  comparison ladder that isolates the cmplog operators these ports touch.
* buildable from ``tools/build_targets.sh``. png/jpeg/zlib/grep need only
  system libraries; lz4 and secp256k1 need ``tools/vendor_lz4.sh`` and
  ``tools/vendor_secp256k1.sh`` to have been run first. A cell whose
  binary is missing is skipped by the harness, not silently scored zero.
* not saturated at the default budget. A target every arm solves
  completely measures nothing; see the p-bit study's note about retiring
  its first semiprime set once the leading arm hit 97%.
"""

from __future__ import annotations

from pathlib import Path

# ── Target sets ────────────────────────────────────────────────────────

# Default: broad, seven targets. ~7 x n_seeds x n_arms campaigns.
LOCKED_TARGETS: list[tuple[str, str]] = [
    # (target path, extra flags)
    ("targets/png_read", "-D dictionaries/png.dict"),
    ("targets/jpeg_read", "-D dictionaries/jpeg.dict"),
    ("targets/zlib_read", ""),
    ("targets/lz4_read", ""),
    ("targets/grep_read", ""),
    ("targets/secp256k1_read", ""),
    ("targets/cmplog_exercise", "--cmplog"),
]

# Focused: for arms that only touch the cmplog operand-matching path
# (gradient_descent, climb_hill, magic_byte_search). Running the broad set
# for those spends most of the budget on targets the change cannot reach,
# which dilutes the paired test rather than strengthening it.
CMPLOG_TARGETS: list[tuple[str, str]] = [
    ("targets/cmplog_exercise", "--cmplog"),
    ("targets/png_read", "--cmplog -D dictionaries/png.dict"),
    ("targets/zlib_read", "--cmplog"),
    # secp256k1 parses fixed-width keys and signatures through dense
    # equality and range checks, so it is close to a natural cmplog
    # benchmark: almost every branch the fuzzer needs is an operand match.
    ("targets/secp256k1_read", "--cmplog"),
]

# direct_lite: the same targets as `locked`, as .so rather than executables.
#
# A new set rather than an edit to `locked`, per the rule at the top of this
# file: results are not comparable across the two, and every number quoted
# from here must say so.
#
# The reason it exists is that `locked` cannot resolve any arm whose effect
# depends on per-seed execution cost. Measured on png_read, mean cost per seed
# across a campaign's corpus:
#
#     targets/png_read     (subprocess)   p90/p10 1.06x   CV 0.023
#     targets/png_read.so  (direct_lite)  p90/p10 4.32x   CV 1.455
#
# ~9 ms of fork/exec dominates ~0.2 ms of decode, so in subprocess mode every
# seed costs the same to within noise and the signal is gone before any arm
# sees it. An arm read against `locked` would come back "no difference" whether
# or not it has one -- a false negative, not a null result.
#
# Cost is also why the whole matrix is affordable here: 22 s per cell against
# 217 s, a 10x speedup, because process spawn was most of the old budget.
#
# -m 65536 on the format targets: the 4096 default truncates away exactly the
# large inputs whose decode cost varies, so the default is not a neutral
# choice for a cost-sensitive arm -- it is one that suppresses the quantity
# under test. Measured on png_read.so, raising the cap moves p90/p10 from
# 2.00x to 4.32x. The compressed-stream targets keep the default.
DIRECT_LITE_TARGETS: list[tuple[str, str]] = [
    ("targets/png_read.so", "-D dictionaries/png.dict -m 65536"),
    ("targets/jpeg_read.so", "-D dictionaries/jpeg.dict -m 65536"),
    ("targets/zlib_read.so", ""),
    ("targets/lz4_read.so", ""),
    ("targets/grep_read.so", ""),
    ("targets/gzip_read.so", ""),
]

# direct_lite_signal: the three targets of `direct_lite` that can carry a
# result, meant to be run with replicated cells (bench_paired --reps).
#
# Again a new set, not an edit, per the rule at the top of this file.
#
# `direct_lite` fixed the flat-cost problem that disqualified `locked`, but
# it left a second one in place: it assumed a cell is a fixed function of
# its seed. It is not. The fuzzer carries wall-clock state -- `age = now -
# added_at`, and `mean_exec` itself -- so re-running one cell under the
# *same* arm does not reproduce its edge count. Measured, same arm, same
# seed, 5 replicates each:
#
#     target          spread                CV
#     png_read.so     45-63 / 39-66         0.118 / 0.189
#     jpeg_read.so    201-206 / 196-209     0.010 / 0.026
#     grep_read.so    792-803 (3 reps)      0.007
#     zlib_read.so    12 flat               0
#     lz4_read.so     12 flat               0
#     gzip_read.so    36 flat               0
#
# Two separate problems are visible there.
#
# Half the set carries no information at all. zlib, lz4 and gzip are
# bit-for-bit reproducible and saturated -- 12, 12 and 36 edges on every
# replicate of every seed. They cannot produce a discordant pair for any
# arm, so their 60 cells per arm are pure cost. The handover predicted
# zlib and gzip would be no-ops from the flat-cost identity; the real
# reason is stronger and applies to lz4 too, which that argument missed.
#
# The rest is noisy enough to matter. Across replicate pairs of the *same*
# arm, 46% differ -- each one a pair McNemar would have scored as a win or
# a loss had the two replicates carried different arm labels. That does not
# invalidate the test: arm assignment is independent of the noise, so the
# discordant pairs still split 50/50 under the null and the type I error is
# controlled. What it destroys is power. One replicate per cell on png puts
# a ~7-edge standard deviation against an unknown and probably smaller arm
# effect.
#
# Note what cannot be done about it. The obvious repair is to virtualise the
# clock so cells reproduce exactly, and it is unavailable: `effective_fuzz_count`
# is `total_time / mean_exec`, which under constant per-execution cost reduces
# to `fuzz_count` exactly -- the same identity that disqualifies `locked`. A
# deterministic clock would collapse the two arms into the same computation.
# The timing variance *is* the quantity under test, so the only way to buy
# power is replication.
#
# Hence: drop the three saturated targets, and spend the freed budget on
# replicates of the three that move. grep carries its own caveat -- it is the
# best cost-signal carrier in the set now that it runs its engines in-process
# (753 edges of real DFA work, cost varying with pattern complexity) but it is
# ~250 s per cell against ~22 s, so it is priced in seeds rather than reps.
DIRECT_LITE_SIGNAL_TARGETS: list[tuple[str, str]] = [
    ("targets/png_read.so", "-D dictionaries/png.dict -m 65536"),
    ("targets/jpeg_read.so", "-D dictionaries/jpeg.dict -m 65536"),
    ("targets/grep_read.so", ""),
]

# container_signal: the direct_lite_signal shape, restricted to what a
# clean container can build without vendoring, and using the build-root
# artifact names rather than the legacy in-tree ones.
#
# A new set rather than an edit, per the rule at the top of this file:
# grep_read is absent (it needs tools/vendor_grep.sh), so numbers from here
# are NOT comparable with direct_lite_signal, and any figure quoted from it
# must name this set. zlib and gzip are excluded for the reason recorded
# above -- bit-for-bit reproducible and saturated at 12 and 36 edges on
# every replicate, so they cannot produce a discordant pair for any arm and
# their cells are pure cost.
CONTAINER_SIGNAL_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/png_read_noasan.so", "-D dictionaries/png.dict -m 65536"),
    ("/root/fuzzing/builds/jpeg_read_noasan.so", "-D dictionaries/jpeg.dict -m 65536"),
]

# fuzzgoat: small, fast, bimodal; the calibration target until 2026-12-25, now
# `ffmpeg` (AGENTS.md Hard Rule 52). Clang build from
# tools/build_targets.sh. noasan: run_cell launches `python -m fuzzer_tool`,
# not the wrapper that preloads libasan, so the ASAN .so ran at 51 eps vs 330
# here. A new set, not comparable with others.
FUZZGOAT_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/fuzzgoat_read_noasan.so", "-D dictionaries/json.dict"),
]

# fuzzgoat_asan: same target, ASAN build; run_cell preloads libasan through
# the LD_PRELOAD wrapper. Not comparable with the noasan set.
FUZZGOAT_ASAN_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/fuzzgoat_read_asan.so", "-D dictionaries/json.dict"),
]

# fuzzgoat_katz: trace-pc fuzzgoat (tools/build_targets.sh --distance), the
# build the Katz node channel needs; noasan for the reason above. Not
# comparable with the fuzzgoat set (different instrumentation).
FUZZGOAT_KATZ_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/fuzzgoat_read_dist.so", "-D dictionaries/json.dict"),
]

# fuzzgoat_tcg: trace-cmp in the library object (build_tracecmp_targets);
# the fuzzgoat set logs no compares, so cmplog A/Bs run here. noasan; not
# comparable with the fuzzgoat set (different instrumentation).
FUZZGOAT_TCG_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/fuzzgoat_read_tcg.so", "-D dictionaries/json.dict"),
]

# png_tcg: png_read over libpng/zlib rebuilt with trace-cmp (build_targets.sh
# --vendor-tracecmp). png_read_noasan.so links the system libpng, whose compares
# never reach cmplog (0 redqueen patches in 5k execs). Flags as container_signal.
PNG_TCG_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/png_read_tracecmp.so", "-D dictionaries/png.dict -m 65536"),
]

# fuzzgoat_dir279 / fuzzgoat_dir258: ASAN trace-pc fuzzgoat (build_targets.sh
# --distance), directed at one planted bug; read with analyse --metric tte_<kind>:
# fuzzgoat.c:279 -> tte_bad-free (empty string), :258 -> tte_heap-buffer-overflow
# (object length). Line numbers are fuzzgoat master as vendored by
# tools/vendor_fuzzgoat.sh. --clock virtual makes the aflgo anneal count execs
# (1 ms each): --t-x 0.1 min = 6k execs to exploitation.
_FUZZGOAT_DIRECTED = "-D dictionaries/json.dict --schedule aflgo --clock virtual --t-x 0.1"
FUZZGOAT_DIR279_TARGETS: list[tuple[str, str]] = [
    (
        "/root/fuzzing/builds/fuzzgoat_read_dist_asan.so",
        f"{_FUZZGOAT_DIRECTED} --target-functions fuzzgoat.c:279",
    ),
]
FUZZGOAT_DIR258_TARGETS: list[tuple[str, str]] = [
    (
        "/root/fuzzing/builds/fuzzgoat_read_dist_asan.so",
        f"{_FUZZGOAT_DIRECTED} --target-functions fuzzgoat.c:258",
    ),
]

# ffmpeg: the calibration target (AGENTS.md Hard Rule 52). FFmpeg 9.0.2 clang
# build (FFMPEG_VERSIONS=9.0.2 tools/vendor_ffmpeg.sh --top=1, then
# tools/build_targets.sh --ffmpeg-opts=noasan); noasan for the reason above.
# Cells start from an empty corpus like every set. Not comparable with others.
FFMPEG_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/ffmpeg_read_9.0.2_noasan.so", "-D dictionaries/wav.dict"),
]

# ffmpeg_91: FFmpeg 9.1 clang build (FFMPEG_VERSIONS=9.1 tools/vendor_ffmpeg.sh
# --top=1, then FFMPEG_VERSIONS=9.1 tools/build_targets.sh --nosan). Empty-corpus
# cells like `ffmpeg`. Not comparable with other sets.
FFMPEG_91_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/ffmpeg_read_9.1_noasan.so", "-D dictionaries/wav.dict"),
]

# ffmpeg_ijon: the same build with -DFUZZ_IJON (tools/build_targets.sh
# --ffmpeg-opts=ijon): IJON_SET stream log and output formats, IJON_STATE per
# container. Edge ids differ from ffmpeg's by construction: compare the two
# sets on --metric blocks.
FFMPEG_IJON_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/ffmpeg_read_9.0.2_ijon.so", "-D dictionaries/wav.dict"),
]

# ffmpeg_asan: FFmpeg 9.0.2 ASAN (tools/build_targets.sh --ffmpeg-opts=asan),
# libasan preloaded by run_cell's wrapper. Not comparable with others.
FFMPEG_ASAN_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/ffmpeg_read_9.0.2_asan.so", "-D dictionaries/wav.dict"),
]

# ffmpeg_803: FFmpeg 8.0.3 (FFMPEG_VERSIONS=8.0.3 tools/vendor_ffmpeg.sh
# --top=1, then tools/build_targets.sh), seeded with the crash seeds of
# tools/gen_ffmpeg_803_seeds.py: a target whose cells reach crashes, for
# crash-reward A/Bs. Not comparable with the empty-corpus sets.
FFMPEG_803_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/ffmpeg_read_8.0.3_noasan.so", "-D dictionaries/wav.dict"),
]

# gstreamer: GStreamer 1.28.9 noasan (tools/vendor_gstreamer.sh, then
# tools/build_targets.sh). Same dictionary as `ffmpeg`, so the two media sets
# differ by library alone. Empty-corpus cells. Not comparable with others.
GSTREAMER_TARGETS: list[tuple[str, str]] = [
    ("/root/fuzzing/builds/gstreamer_read_1.28.9_noasan.so", "-D dictionaries/wav.dict"),
]

# sqlite_ijon: the vendored SQLite target with -DFUZZ_IJON
# (tools/build_targets.sh → build_sqlite_ijon), for A/Bs of `--ijon`. Its
# annotations change coverage even without `--ijon`, so compare arms on this
# set only. Paths follow $HOME (the /root sets assume the bench user's home is
# /root; here it is not). Seeded from the sqlite_ijon corpus pack.
SQLITE_IJON_TARGETS: list[tuple[str, str]] = [
    (
        str(Path.home() / "fuzzing" / "builds" / "sqlite_read_ijon.so"),
        "-D dictionaries/sqlite.dict",
    ),
]

# sqlite_ijon_b: same target and flags, an alias so a replication run (Hard
# Rule 68: different corpus, disjoint seeds) writes its own results file
# instead of mixing rows with sqlite_ijon's. Pass --seed-dir for the second
# corpus; SEED_DIRS alone still serves sqlite_ijon's pack.
SQLITE_IJON_B_TARGETS: list[tuple[str, str]] = list(SQLITE_IJON_TARGETS)

# Target -> seed pack (holds seeds/, the layout load_corpus reads). Listed
# targets start each cell from a copy of it instead of an empty corpus.
SEED_DIRS: dict[str, Path] = {
    FFMPEG_803_TARGETS[0][0]: Path.home() / "fuzzing" / "ffmpeg_803_potential_crashes",
    SQLITE_IJON_TARGETS[0][0]: Path.home() / "fuzzing" / "corpus_sqlite_ijon",
    # Even-indexed half of tools/corpus_png.py's (deterministic) output; the odd
    # half, pack_png_tcg_b, is the replication corpus (Hard Rule 68).
    PNG_TCG_TARGETS[0][0]: Path.home() / "fuzzing" / "pack_png_tcg_a",
}

TARGET_SETS: dict[str, list[tuple[str, str]]] = {
    "locked": LOCKED_TARGETS,
    "cmplog": CMPLOG_TARGETS,
    "direct_lite": DIRECT_LITE_TARGETS,
    "direct_lite_signal": DIRECT_LITE_SIGNAL_TARGETS,
    "container_signal": CONTAINER_SIGNAL_TARGETS,
    "fuzzgoat": FUZZGOAT_TARGETS,
    "fuzzgoat_asan": FUZZGOAT_ASAN_TARGETS,
    "fuzzgoat_katz": FUZZGOAT_KATZ_TARGETS,
    "fuzzgoat_tcg": FUZZGOAT_TCG_TARGETS,
    "png_tcg": PNG_TCG_TARGETS,
    "fuzzgoat_dir279": FUZZGOAT_DIR279_TARGETS,
    "fuzzgoat_dir258": FUZZGOAT_DIR258_TARGETS,
    "ffmpeg": FFMPEG_TARGETS,
    "ffmpeg_91": FFMPEG_91_TARGETS,
    "ffmpeg_ijon": FFMPEG_IJON_TARGETS,
    "ffmpeg_asan": FFMPEG_ASAN_TARGETS,
    "ffmpeg_803": FFMPEG_803_TARGETS,
    "gstreamer": GSTREAMER_TARGETS,
    "sqlite_ijon": SQLITE_IJON_TARGETS,
    "sqlite_ijon_b": SQLITE_IJON_B_TARGETS,
}

# ── Seeds ──────────────────────────────────────────────────────────────

# Campaign seeds. 20 is enough to resolve a ~10-point difference in per-cell
# win rate on the broad set (120 paired cells); it is not enough for a
# 2-point difference, and the harness prints the achieved cell count so
# that is visible rather than assumed.
SEEDS: list[int] = list(range(20))

# Execution budget per campaign, in execs. Budget is counted in execs and
# not wall-clock on purpose: an arm that is slower per exec would otherwise
# be penalized twice, and an arm that is faster would bank the difference
# as extra attempts. Wall-clock is recorded separately so a cost-aware
# comparison is still possible after the fact.
DEFAULT_ITERS = 10000


def cells(target_set: str = "locked", seeds: list[int] | None = None):
    """Yield every ``(target, flags, seed)`` cell in the matrix."""
    targets = TARGET_SETS[target_set]
    for target, flags in targets:
        for seed in seeds if seeds is not None else SEEDS:
            yield target, flags, seed
