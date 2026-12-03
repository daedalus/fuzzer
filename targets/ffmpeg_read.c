/* Fuzz target for FFmpeg — exercises the full demux→decode pipeline.
 *
 * Feeds arbitrary data through:
 *   avformat_open_input → avformat_find_stream_info → av_read_frame
 *   → avcodec_send_packet → avcodec_receive_frame → close
 *
 * Covers all registered demuxers, decoders, parsers, and BSFs.
 * Core library paths (buffer mgmt, packet lifecycle, error recovery)
 * account for ~80% of executable code; per-format leaf functions ~20%.
 *
 * Compile standalone:
 *   gcc -O2 -g -fsanitize=address -include src/fuzzer_tool/adapters/afl_shim.c \
 *       -o targets/ffmpeg_read targets/ffmpeg_read.c -lavformat -lavcodec -lavutil -lswresample -lm
 *
 * Compile shared library (for inprocess modes):
 *   gcc -O2 -g -shared -fPIC -fsanitize-coverage=trace-cmp \
 *       -include src/fuzzer_tool/adapters/afl_shim.c \
 *       src/fuzzer_tool/adapters/cmplog_shim.c -ldl \
 *       -o targets/ffmpeg_read.so targets/ffmpeg_read.c \
 *       -lavformat -lavcodec -lavutil -lswresample -lm -Wl,--export-dynamic
 */
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/mem.h>
#include <malloc.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* AFL edge coverage — provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

/* I/O buffer size for AVIOContext (256KB) */
#ifndef FFMPEG_IO_BUF_SIZE
#define FFMPEG_IO_BUF_SIZE (256 * 1024)
#endif

/* ── In-memory I/O for avformat ──────────────────────────────────── */

typedef struct {
    const unsigned char *data;
    size_t size;
    size_t offset;
} FuzzIOState;

/* Read every byte of a demuxer-produced buffer so a bogus length is observed
 * rather than merely trusted. volatile + the returned sum stop the optimizer
 * from eliding the loop; the result is deliberately unused by callers. */
static unsigned fuzz_touch(const unsigned char *p, int n) {
    unsigned sum = 0;
    if (!p || n <= 0) return 0;
    for (int i = 0; i < n; i++) sum += ((const volatile unsigned char *)p)[i];
    return sum;
}

static int fuzz_read_packet(void *opaque, unsigned char *buf, int buf_size) {
    FuzzIOState *st = (FuzzIOState *)opaque;
    int avail = (int)(st->size - st->offset);
    if (avail <= 0) return AVERROR_EOF;
    if (buf_size > avail) buf_size = avail;
    memcpy(buf, st->data + st->offset, buf_size);
    st->offset += buf_size;
    return buf_size;
}

/* ── Persistent decoder pool ──────────────────────────────────────── */

#define FUZZ_MAX_DECODERS 128

/* Decode work is bounded by pixels, not frame count: cost is frames x size
 * (2 s clip, 6 ms at 320x240, 39 ms at 720p, 81 ms at 1080p). A call stops
 * once its decoded video frames sum past the budget, so small frames still
 * reach later-frame paths and a 1080p stream ends after two frames. */
#ifndef FUZZ_PIXEL_BUDGET
#define FUZZ_PIXEL_BUDGET (4 * 1024 * 1024)
#endif
#if FUZZ_PIXEL_BUDGET < 1
#error "FUZZ_PIXEL_BUDGET must be >= 1"
#endif

/* Largest single frame a decoder may allocate (as FFmpeg's own decoder
 * fuzzer does): a fuzzed header must not demand a gigapixel buffer. */
#ifndef FUZZ_MAX_FRAME_PIXELS
#define FUZZ_MAX_FRAME_PIXELS (4096 * 4096)
#endif
#if FUZZ_MAX_FRAME_PIXELS < 1
#error "FUZZ_MAX_FRAME_PIXELS must be >= 1"
#endif

/* malloc_trim(0) costs ~1.3 ms per call; running it every call was ~25% of a
 * small-seed execution. Every FUZZ_TRIM_EVERY calls keeps RSS bounded. */
#ifndef FUZZ_TRIM_EVERY
#define FUZZ_TRIM_EVERY 16
#endif
#if FUZZ_TRIM_EVERY < 1
#error "FUZZ_TRIM_EVERY must be >= 1"
#endif

/* find_stream_info byte window. FFmpeg probes every PCM_S16LE wav stream for
 * MP3/AC3/DTS-in-WAV by buffering up to 32 packets (128 KB) and rescanning
 * them at each power-of-two size; the MP3 probe tries every byte offset.
 * That was 8.4 of 8.7 ms per wav call (9.0.2 sancov). The probe also ends
 * once this many bytes are buffered: 64 KiB gave 3.0 ms, 32 KiB 1.3 ms.
 * Container detection uses format_probesize, left at its default. */
#ifndef FFMPEG_PROBESIZE
#define FFMPEG_PROBESIZE (64 * 1024)
#endif
#if FFMPEG_PROBESIZE < 1
#error "FFMPEG_PROBESIZE must be >= 1"
#endif

/* Pixels one frame adds to the budget; 0 for audio and bad sizes. */
static inline int64_t fuzz_frame_pixels(int w, int h) {
    if (w <= 0 || h <= 0) return 0;
    return (int64_t)w * h;
}

/* Decode API a decoder accepts. NONE is 0 so a zeroed slot decodes nothing. */
typedef enum {
    DECODE_API_NONE = 0,  /* no decode contract: touch packets only */
    DECODE_API_FRAME,     /* avcodec_send_packet / avcodec_receive_frame */
    DECODE_API_SUBTITLE,  /* avcodec_decode_subtitle2 */
} DecodeApi;

/* IJON (--ijon): per codec, the most frames one input decoded, so the
 * input that drives a decoder furthest is kept and scheduled
 * (adapters/ijon.h). Slot = hashed codec id: raw ids alias at the 512-slot
 * wrap (PCM_S16LE 0x10000 -> slot 0). Inert without --ijon; compiled out
 * without the shim (frontier _cov build). */
#if defined(__AFL_EDGE) && __AFL_EDGE
#define FUZZ_IJON_MAX(slot, v) ijon_max(ijon_hashint(0, (uint32_t)(slot)), (uint64_t)(v))
#else
#define FUZZ_IJON_MAX(slot, v) ((void)0)
#endif

/* IJON variant (-DFUZZ_IJON, build_targets.sh ffmpeg OPTS "ijon"). These
 * change coverage with or without --ijon, so default builds leave them out:
 *
 *   stream log  IJON_SET over the last 4 packet stream indices: a new
 *               interleaving is coverage (paper §III-D, state-change log).
 *               e.g. streams 0,1,0 and 0,0,1 visit the same edges.
 *   output fmt  IJON_SET per (codec, frame format, size or channel/rate
 *               bucket): decoded output shape is data, not edges.
 *   container   IJON_STATE(hash(demuxer name)) over the packet loop: the
 *               same decoder edge behind another demuxer is a new edge
 *               (paper §III-E). Moves the process off the FAST edge path.
 *
 * Helpers are __AFL_NO_COV: their bodies add no guard sites, so the variant
 * and the default build count blocks over the same sites. */
#define IJON_SALT_STREAMS 0x53544d53u   /* "STMS" */
#define IJON_SALT_FORMAT  0x464d5453u   /* "FMTS" */
#define IJON_SALT_DEMUX   0x444d5558u   /* "DMUX" */
#define IJON_STREAM_BITS  8

#if defined(FUZZ_IJON) && defined(__AFL_EDGE) && __AFL_EDGE
/* Bucket by bit length: 640 and 700 share one, 640 and 1280 do not. */
__AFL_NO_COV static uint32_t fuzz_ijon_log2b(int64_t x) {
    return x > 0 ? 64u - (uint32_t)__builtin_clzll((uint64_t)x) : 0u;
}

__AFL_NO_COV static void fuzz_ijon_stream(uint32_t *log, int si) {
    *log = (*log << IJON_STREAM_BITS) | ((uint32_t)si & 0xFFu);
    ijon_map_set(ijon_hashint(IJON_SALT_STREAMS, *log));
}

__AFL_NO_COV static void fuzz_ijon_frame(int codec_id, const AVFrame *f) {
    uint32_t shape = f->width > 0
        ? (fuzz_ijon_log2b(f->width) << 8) | fuzz_ijon_log2b(f->height)
        : ((uint32_t)f->ch_layout.nb_channels << 8) | fuzz_ijon_log2b(f->sample_rate);
    uint32_t key = ijon_hashint(ijon_hashint(IJON_SALT_FORMAT, (uint32_t)codec_id),
                                (uint32_t)f->format);
    ijon_map_set(ijon_hashint(key, shape));
}

/* xor in on entry, the same value out on exit: state is 0 outside. */
__AFL_NO_COV static uint32_t fuzz_ijon_demux(const AVFormatContext *fmt) {
    const char *name = fmt->iformat && fmt->iformat->name ? fmt->iformat->name : "";
    uint32_t st = ijon_hashstr(IJON_SALT_DEMUX, (char *)name);
    ijon_xor_state(st);
    return st;
}

#define FUZZ_IJON_STREAM(log, si) fuzz_ijon_stream((log), (si))
#define FUZZ_IJON_FRAME(codec, f) fuzz_ijon_frame((codec), (f))
#define FUZZ_IJON_DEMUX_ON(fmt) fuzz_ijon_demux(fmt)
#define FUZZ_IJON_DEMUX_OFF(st) ijon_xor_state(st)
#else
#define FUZZ_IJON_STREAM(log, si) ((void)(log), (void)(si))
#define FUZZ_IJON_FRAME(codec, f) ((void)0)
#define FUZZ_IJON_DEMUX_ON(fmt) 0u
#define FUZZ_IJON_DEMUX_OFF(st) ((void)(st))
#endif

typedef struct {
    AVCodecContext *ctx;
    int              codec_id;
    DecodeApi        api;          /* bound at open from codec->type */
} DecoderSlot;

/* Map a decoder to the API libavcodec accepts for it.
 *
 * Keyed on codec->type, the decoder's own type and what libavcodec
 * dispatches on; codecpar->codec_type is input-controlled and is copied into
 * the context on reuse without avcodec_open2's mismatch check. The frame API
 * is a whitelist: a subtitle decoder driven through it aborts in
 * decode_simple_internal on any payload (FFmpeg#23945, closed as harness
 * misuse). Enforced by tests/test_regression_ffmpeg_api_contract.py. */
static DecodeApi fuzz_decode_api(const AVCodec *codec) {
    switch (codec->type) {
    case AVMEDIA_TYPE_VIDEO:
    case AVMEDIA_TYPE_AUDIO:    return DECODE_API_FRAME;
    case AVMEDIA_TYPE_SUBTITLE: return DECODE_API_SUBTITLE;
    default:                    return DECODE_API_NONE;
    }
}

static AVPacket    *g_pkt          = NULL;
static AVFrame     *g_frame        = NULL;
/* Lives for the whole run, not just fuzz_open_input(): avio_alloc_context
 * stores this pointer as the AVIOContext's `opaque` and fuzz_read_packet
 * dereferences it on every read issued by avformat_find_stream_info() and
 * av_read_frame(), both of which run *after* fuzz_open_input() returns.
 * Freed by fuzz_release_io_state() once the format context is closed. */
static FuzzIOState *g_io_state     = NULL;
/* Our AVIOContext, when ffmpeg kept it as fmt_ctx->pb. Setting pb before
 * avformat_open_input makes ffmpeg set AVFMT_FLAG_CUSTOM_IO, which means
 * avformat_close_input will NOT free it -- we own it and must. Released by
 * fuzz_release_io_state() after the format context is closed. */
static AVIOContext *g_avio_ctx     = NULL;
/* The open input, once avformat_open_input succeeded. Global so a call the
 * guard abandons mid-decode is closed by the next one instead of leaking.
 * Not set during the open: FFmpeg frees a failed open through the caller's
 * pointer, and a half-built context cannot be closed safely (g_fmt_opening). */
static AVFormatContext *g_fmt_ctx  = NULL;
/* The context avformat_open_input is building. Set from alloc until the open
 * returns, so a jump out of the probe or read_header leaves it to the next
 * call (fuzz_reclaim_opening) instead of leaking it. */
static AVFormatContext *g_fmt_opening = NULL;
/* The open's options dict, global for the same reason. */
static AVDictionary    *g_open_opts   = NULL;
static int          fuzz_network_inited = 0;
static int          fuzz_reset_counter = 0;
static unsigned     fuzz_trim_counter  = 0;
static DecoderSlot  g_decs[FUZZ_MAX_DECODERS];

/* Release the run-scoped AVIO opaque. Safe to call more than once, and safe
 * to call before the first open. Must not run until the AVFormatContext that
 * reads through it has been closed. */
static void fuzz_release_io_state(void) {
    /* Each global is cleared before its free: a jump (crash or timeout)
     * between the two would make the next call free it again. */
    if (g_avio_ctx) {
        /* avio_context_free frees the context but NOT its buffer, so the
         * buffer goes first. Read it from the context rather than caching the
         * original pointer: ffmpeg may have reallocated it during probing. */
        AVIOContext *avio = g_avio_ctx;
        g_avio_ctx = NULL;
        av_freep(&avio->buffer);
        avio_context_free(&avio);
    }
    if (g_io_state) {
        FuzzIOState *io = g_io_state;
        g_io_state = NULL;
        av_free(io);
    }
}

/* ASAN: already freed? (a jump after FFmpeg's failure free returned). Other
 * builds trust the sentinel below; the private heap forgets instead. */
#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    include <sanitizer/asan_interface.h>
#    define fuzz_is_freed(p) __asan_address_is_poisoned(p)
#  endif
#endif
#ifndef fuzz_is_freed
#  define fuzz_is_freed(p) 0
#endif

/* Free a context a jump stranded inside avformat_open_input. FFmpeg's own
 * failure path frees with avformat_free_context, whose first step
 * (av_opt_free) NULLs protocol_whitelist, which we always set. So:
 *   whitelist set  -> FFmpeg never started freeing: free it the same way
 *                     (no read_close: a half-initialized demuxer is unsafe)
 *   whitelist NULL -> the jump landed in FFmpeg's free: leak, never re-free */
static void fuzz_reclaim_opening(void) {
    AVDictionary *opts = g_open_opts;
    g_open_opts = NULL;
    av_dict_free(&opts);

    AVFormatContext *fmt = g_fmt_opening;
    g_fmt_opening = NULL;
    if (!fmt || fuzz_is_freed(&fmt->protocol_whitelist)) return;
    if (!fmt->protocol_whitelist) return;
    avformat_free_context(fmt);
}

/* Close the input, then the I/O state it reads through. Also reclaims an
 * input a jumped call left open or half-opened. Cleared before freeing. */
static void fuzz_close_input(void) {
    fuzz_reclaim_opening();
    if (g_fmt_ctx) {
        AVFormatContext *fmt = g_fmt_ctx;
        g_fmt_ctx = NULL;
        avformat_close_input(&fmt);
    }
    fuzz_release_io_state();
}

/* In-process with the private heap, a call that crashes, exits or times out
 * has every slot it allocated freed behind our back. The globals above then
 * dangle: the next call tears them down (g_io_state, g_avio_ctx, g_pkt,
 * decoders) and the heap reports a double free, on that call and on every
 * one after it, because the abort leaves the globals as they were. Drop them
 * without freeing when the shim says a call was abandoned. What is left
 * live is a few hundred bytes (g_pkt, g_frame); decoders and io state are
 * released at the end of each call, so none of those survive to here. */
#if __AFL_PRIVATE_HEAP
static uint32_t g_abandon_seen;
static void fuzz_forget_abandoned_state(void) {
    uint32_t now = __afl_ph_abandon_count();
    if (now == g_abandon_seen) return;
    g_abandon_seen = now;
    g_pkt = NULL;
    g_frame = NULL;
    g_io_state = NULL;
    g_avio_ctx = NULL;
    g_fmt_ctx = NULL;
    g_fmt_opening = NULL;
    g_open_opts = NULL;
    memset(g_decs, 0, sizeof(g_decs));
}
#else
#define fuzz_forget_abandoned_state() ((void)0)
#endif

/* Empty the slot, then free its decoder (cleared first, see
 * fuzz_release_io_state). */
static void fuzz_free_decoder(DecoderSlot *slot) {
    AVCodecContext *ctx = slot->ctx;
    slot->ctx      = NULL;
    slot->codec_id = 0;
    avcodec_free_context(&ctx);
}

static void fuzz_cleanup_decoders(void) {
    for (int i = 0; i < FUZZ_MAX_DECODERS; i++) {
        if (g_decs[i].ctx) fuzz_free_decoder(&g_decs[i]);
    }
}

static int fuzz_ensure_initialized(void) {
    if (!g_pkt) {
        g_pkt = av_packet_alloc();
        if (!g_pkt) return 0;
    }
    if (!g_frame) {
        g_frame = av_frame_alloc();
        if (!g_frame) return 0;
    }
    if (!fuzz_network_inited) {
        avformat_network_init();
        fuzz_network_inited = 1;
    }
    return 1;
}

/* ── Filename hint ────────────────────────────────────────────────
 *
 * avformat_open_input() was called with a NULL url, so AVProbeData.filename
 * was always empty. Any demuxer gated on an extension was therefore
 * unreachable by construction, no matter what bytes we fed it:
 *
 *   - 27 demuxers have no read_probe at all (g722, g729, sbc, rawvideo, the
 *     s16le/u8/alaw raw family, ...). Extension is their *only* selector, so
 *     they had never been fuzzed at all.
 *   - Others have a probe that itself requires an extension or mime type.
 *     hls is the motivating case: hls_probe() returns 0 unless the filename
 *     matches m3u8/m3u to rule out non-standard extensions.
 *
 * Measured on the vendored FFmpeg 9.0.1: 172 of 355 demuxers declare
 * extensions, and only 8 declare a mime type, so the filename is the only
 * hint that reaches them.
 *
 * The hint is NOT taken from the input bytes. A tail/footer protocol was
 * tried before (285d0fa) and reverted; beyond that, deriving the extension
 * from content would make a one-byte mutation change which demuxer runs,
 * which destabilises exactly the edge signal the scheduler reads. Instead:
 *
 *   1. FUZZ_FFMPEG_EXT pins an extension for a whole campaign. This is the
 *      upstream idiom -- FFmpeg builds one target_dem_fuzzer binary per
 *      demuxer via -DFFMPEG_DEMUXER -- and is how the 27 headerless raw
 *      formats get reached, since they have no magic to sniff.
 *   2. Otherwise a magic-byte sniff, only for formats that are gated on the
 *      extension *and* carry a signature. These inputs are rejected outright
 *      today, so a hint here can only add coverage, never move an input off
 *      a demuxer it currently reaches.
 *   3. Otherwise no hint, byte-identical to the old behaviour.
 */
#define FUZZ_EXT_MAX 16

/* Read the env override once: getenv() on every execution shows up in the
 * hot path, and a campaign cannot change it mid-run anyway. */
static const char *fuzz_ext_override(void) {
    static const char *cached;
    static int         looked_up;
    if (!looked_up) {
        const char *v = getenv("FUZZ_FFMPEG_EXT");
        looked_up = 1;
        if (v && v[0] && strlen(v) < FUZZ_EXT_MAX && !strchr(v, '/') &&
            !strchr(v, '\\') && !strchr(v, '.'))
            cached = v;
    }
    return cached;
}

/* Magic → extension, for demuxers whose probe demands the extension. Keep
 * this table small and literal: every entry silently redirects which demuxer
 * an input reaches, so an over-eager match costs coverage elsewhere. */
static const char *fuzz_sniff_ext(const unsigned char *buf, size_t size) {
    if (size >= 7 && !memcmp(buf, "#EXTM3U", 7)) return "m3u8";
    return NULL;
}

/* Build "fuzz.<ext>", or an empty string when there is no hint. Empty (not
 * NULL) keeps av_match_ext()/ff_match_url_ext() on their no-match path
 * rather than reintroducing a NULL filename. */
static void fuzz_build_url(char *out, size_t out_size,
                           const unsigned char *buf, size_t size) {
    const char *ext = fuzz_ext_override();
    if (!ext) ext = fuzz_sniff_ext(buf, size);
    if (ext) snprintf(out, out_size, "fuzz.%s", ext);
    else     out[0] = '\0';
}

/* Sub-resource budget. A playlist demuxer will retry a failing segment in a
 * loop with a sleep between attempts -- FFmpeg's own fuzzer carries the same
 * note ("HLS uses a loop with sleep, we thus must breakout or we timeout")
 * and bounds it the same way. The watchdog below would fire eventually, but
 * an interrupt callback lets the demuxer unwind and free its own state,
 * which keeps the run clean under ASAN instead of dying mid-allocation. */
#define FUZZ_INTERRUPT_BUDGET 256
static int fuzz_interrupt_budget = FUZZ_INTERRUPT_BUDGET;
static int fuzz_interrupt_cb(void *opaque) {
    (void)opaque;
    return --fuzz_interrupt_budget < 0;
}

/* Open an input from an in-memory buffer. Each call gets its own
 * AVIOContext buffer because ffmpeg's probe path may free the buffer
 * during avformat_open_input. */
static AVFormatContext *fuzz_open_input(const unsigned char *buf, size_t size) {
    /* Reclaim the previous run's state before overwriting the slot. */
    fuzz_close_input();

    FuzzIOState *io_state = av_malloc(sizeof(*io_state));
    if (!io_state) return NULL;
    io_state->data = buf;
    io_state->size = size;
    io_state->offset = 0;
    g_io_state = io_state;

    unsigned char *io_buffer = av_malloc(FFMPEG_IO_BUF_SIZE);
    if (!io_buffer) { fuzz_release_io_state(); return NULL; }

    AVIOContext *avio_ctx = avio_alloc_context(
        io_buffer, FFMPEG_IO_BUF_SIZE, 0,
        io_state, fuzz_read_packet, NULL, NULL);
    if (!avio_ctx) {
        av_free(io_buffer);
        fuzz_release_io_state();
        return NULL;
    }
    /* Take ownership here, not on the success path. Every exit below runs
     * through fuzz_release_io_state(), so claiming it now is what makes the
     * *failure* paths release it too -- and open_input failing is the common
     * case under a fuzzer, not the rare one. */
    g_avio_ctx = avio_ctx;

    AVFormatContext *fmt_ctx = avformat_alloc_context();
    if (!fmt_ctx) {
        fuzz_release_io_state();
        return NULL;
    }
    g_fmt_opening = fmt_ctx;
    fmt_ctx->max_analyze_duration = 300000; /* 300 ms probe cap */
    fmt_ctx->probesize = FFMPEG_PROBESIZE; /* stream_info byte window */
    fmt_ctx->pb = avio_ctx;

    fuzz_interrupt_budget = FUZZ_INTERRUPT_BUDGET;
    fmt_ctx->interrupt_callback.callback = fuzz_interrupt_cb;
    fmt_ctx->interrupt_callback.opaque   = NULL;

    char url[8 + FUZZ_EXT_MAX];
    fuzz_build_url(url, sizeof(url), buf, size);

    /* Empty protocol whitelist. Once the filename hint is live, a playlist
     * demuxer will try to open the segments it just parsed -- relative to
     * our url, so through the file protocol. That would let an input pull an
     * arbitrary local path into the run, and would make coverage depend on
     * the filesystem rather than on the bytes. Blocking every protocol keeps
     * the target hermetic; the parse itself is what we want reached, and it
     * still runs. Our own input is unaffected: pb is set, so AVFMT_FLAG_CUSTOM_IO
     * means the url is never opened as a protocol. */
    av_dict_set(&g_open_opts, "protocol_whitelist", "", 0);

    /* Bound the playlist reload loops. These are the sleeps FFmpeg's own
     * fuzzer warns about: with the defaults (max_reload=1000), one hls input
     * costs 10.0 s of wall clock retrying a segment it can never open, which
     * trips the watchdog and reports a timeout instead of a result. Measured
     * on the vendored 9.0.1: 10026 ms -> 8 ms with max_reload alone. The
     * interrupt callback above does not help here, because the wait is an
     * av_usleep() the demuxer does not poll through. m3u8_hold_counters
     * bounds the same wait for a live playlist whose segment has not
     * appeared yet. Both are hls-private AVOptions: when another demuxer is
     * selected they are simply left in the dict, which we free. */
    av_dict_set(&g_open_opts, "max_reload", "0", 0);
    av_dict_set(&g_open_opts, "m3u8_hold_counters", "0", 0);

    int open_rc = avformat_open_input(&fmt_ctx, url, NULL, &g_open_opts);
    /* Hand over: FFmpeg freed a failed context; an opened one moves to
     * g_fmt_ctx. Clear first: a jump between leaks, never two owners. */
    g_fmt_opening = NULL;
    if (open_rc >= 0) g_fmt_ctx = fmt_ctx;
    fuzz_reclaim_opening(); /* now only frees the options */

    if (open_rc < 0) {
        avformat_close_input(&fmt_ctx);
        /* Nothing reads through the opaque any more — safe to reclaim here. */
        fuzz_release_io_state();
        return NULL;
    }

    if (fmt_ctx->pb != avio_ctx) {
        /* ffmpeg swapped in its own pb (ffio_rewind_with_probe_data) and owns
         * whatever it built; ours is unreferenced. Disown before freeing so
         * fuzz_release_io_state() cannot double-free it, and free only the
         * struct -- the probe path may already have taken or released
         * io_buffer, so a double free is worse than leaking on this branch. */
        g_avio_ctx = NULL;
        av_free(avio_ctx);
    }
    /* Otherwise g_avio_ctx still holds it: AVFMT_FLAG_CUSTOM_IO means
     * avformat_close_input leaves pb alone, so the context and its 256 KB
     * buffer are ours to release -- but only after the format context is
     * closed, since it reads through them. */
    /* g_io_state stays live: fmt_ctx still reads through it in
     * avformat_find_stream_info() and av_read_frame(). fuzz_close_input()
     * releases both. */
    return fmt_ctx;
}

/* ── Per-iteration phase timers ──────────────────────────────────── */

typedef struct {
    struct timespec t_open;
    struct timespec t_stream_info;
    struct timespec t_decode;
    struct timespec t_cleanup;
} FuzzPhaseTimers;

static inline void fuzz_ts_now(struct timespec *ts) {
    clock_gettime(CLOCK_MONOTONIC, ts);
}

static inline long long fuzz_ts_ns(const struct timespec *start,
                                    const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000000000LL +
           (end->tv_nsec - start->tv_nsec);
}

static FuzzPhaseTimers fuzz_phase_timers;
static int fuzz_phase_stats_initialized = 0;
static int fuzz_phase_profile_enabled = 0;

/* All diagnostic output is behind this. It used to be unconditional: six
 * stderr lines and 226 bytes per execution, each fflush'd, in the same loop
 * the Python side was optimizing at microsecond scale. */
#define FUZZ_LOG(...)                                   \
    do {                                                \
        if (fuzz_phase_profile_enabled) {               \
            fprintf(stderr, __VA_ARGS__);               \
            fflush(stderr);                             \
        }                                               \
    } while (0)

static void fuzz_report_phase(const char *phase, long long ns) {
    FUZZ_LOG("[ffmpeg phase] %s %.2f ms\n", phase, ns / 1e6);
}

/* ── Watchdog ─────────────────────────────────────────────────────────
 * One process-wide POSIX timer, armed and disarmed per phase, replacing a
 * pthread_create/cancel/join per phase (two phases per execution, so six
 * thread-lifecycle operations plus two stack mmaps on every input).
 *
 * SIGRTMIN rather than SIGALRM, and timer_create rather than setitimer,
 * because InProcessRunner enforces *its own* timeout with SIGALRM +
 * ITIMER_REAL (inprocess.py:465-472, 545-553). There is one ITIMER_REAL and
 * one SIGALRM disposition per process: arming either here would silently
 * cancel the fuzzer's timeout and replace its handler. POSIX per-process
 * timers are independent of both.
 *
 * Disabled entirely when something else in the process is already managing
 * timeouts -- see fuzz_watchdog_init. That is the in-process case, where
 * _exit(124) would kill the fuzzer itself rather than the test case.        */

#define FUZZ_WATCHDOG_SIG (SIGRTMIN + 3)

static timer_t g_watchdog_timer;
static _Atomic int g_watchdog_enabled = 0;  /* read from the signal handler */
static int g_watchdog_ready = 0;
static long long g_outer_deadline_ns = 0;
static long g_watchdog_budget_ms = 900;  /* per-execution outer budget */

static long long fuzz_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* Async-signal-safe: write(2) and _exit(2) only. The old handler called
 * fprintf/fflush from signal context, which is not. */
static void fuzz_watchdog_fire(int sig) {
    (void)sig;
    static const char msg[] = "[ffmpeg watchdog] timeout, exiting\n";
    ssize_t r = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)r;
    _exit(124);
}

static void fuzz_watchdog_init(void) {
    /* FFMPEG_WATCHDOG_MS sets the per-execution budget; 0 disables entirely.
     * Also the hook the tests use to make the watchdog observable. */
    const char *env = getenv("FFMPEG_WATCHDOG_MS");
    if (env && env[0]) {
        long v = strtol(env, NULL, 10);
        if (v <= 0) return;
        g_watchdog_budget_ms = v;
    }

    /* Stand down if the host process already installed a SIGALRM handler.
     * That is InProcessRunner, which times the target out itself and can
     * recover; killing the process from here would take the whole campaign
     * down over a single slow input. A forkserver/subprocess child has no
     * such handler and does need the watchdog, since nothing inside it can
     * escape a hung demuxer. */
    struct sigaction cur;
    if (sigaction(SIGALRM, NULL, &cur) == 0 &&
        cur.sa_handler != SIG_DFL && cur.sa_handler != SIG_IGN) {
        return;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = fuzz_watchdog_fire;
    sigemptyset(&sa.sa_mask);
    if (sigaction(FUZZ_WATCHDOG_SIG, &sa, NULL) != 0) return;

    struct sigevent sev;
    memset(&sev, 0, sizeof sev);
    sev.sigev_notify = SIGEV_SIGNAL;
    sev.sigev_signo = FUZZ_WATCHDOG_SIG;
    if (timer_create(CLOCK_MONOTONIC, &sev, &g_watchdog_timer) != 0) return;

    g_watchdog_ready = 1;
    g_watchdog_enabled = 1;
}

/* Two syscalls per execution (arm + disarm) in place of the thread churn. */
static void fuzz_watchdog_arm_ns(long long ns) {
    if (!g_watchdog_ready || !g_watchdog_enabled) return;
    if (ns < 1000LL) ns = 1000LL;  /* 1 us floor: an all-zero it_value disarms */
    struct itimerspec its;
    memset(&its, 0, sizeof its);
    its.it_value.tv_sec = ns / 1000000000LL;
    its.it_value.tv_nsec = ns % 1000000000LL;
    timer_settime(g_watchdog_timer, 0, &its, NULL);
}

static void fuzz_watchdog_disarm(void) {
    if (!g_watchdog_ready) return;
    struct itimerspec its;
    memset(&its, 0, sizeof its);
    timer_settime(g_watchdog_timer, 0, &its, NULL);
}

/* Open the outer budget for one execution. */
static void fuzz_start_watchdog(long timeout_ms) {
    g_outer_deadline_ns = fuzz_now_ns() + timeout_ms * 1000000LL;
    fuzz_watchdog_arm_ns(timeout_ms * 1000000LL);
}

static void fuzz_cancel_watchdog(void) {
    g_outer_deadline_ns = 0;
    fuzz_watchdog_disarm();
}

/* Run *fn* under a tighter inner budget, then restore whatever remains of
 * the outer one. The previous version ran a second concurrent thread for
 * this; a single timer cannot hold two deadlines, so the outer deadline is
 * tracked as a timestamp and re-armed against the clock afterwards. Net
 * semantics are unchanged: the inner phase is bounded by *timeout_ms* and
 * the execution as a whole by the outer budget measured from its start. */
static int fuzz_with_watchdog(long timeout_ms, int (*fn)(void *), void *arg) {
    long long inner_ns = timeout_ms * 1000000LL;
    long long remaining = g_outer_deadline_ns ? g_outer_deadline_ns - fuzz_now_ns() : 0;
    if (remaining > 0 && remaining < inner_ns) inner_ns = remaining;

    fuzz_watchdog_arm_ns(inner_ns);
    int rc = fn(arg);

    if (g_outer_deadline_ns) {
        long long left = g_outer_deadline_ns - fuzz_now_ns();
        if (left <= 0) left = 1000LL;
        fuzz_watchdog_arm_ns(left);
    } else {
        fuzz_watchdog_disarm();
    }
    return rc;
}

static int fuzz_run_find_stream_info(void *arg) {
    AVFormatContext **p = (AVFormatContext **)arg;
    return avformat_find_stream_info(p[0], NULL);
}

static void fuzz_init_phase_stats(void) {
    if (fuzz_phase_stats_initialized) return;
    fuzz_phase_stats_initialized = 1;
    fuzz_phase_profile_enabled = getenv("FFMPEG_PROFILE") != NULL;
    fuzz_watchdog_init();
}

#define FUZZ_PHASE_START(ts) fuzz_ts_now(&(ts))
#define FUZZ_PHASE_END(ts, accum) \
    do { \
        struct timespec _end; \
        fuzz_ts_now(&_end); \
        (accum) += fuzz_ts_ns(&(ts), &_end); \
    } while (0)

/* Forward declarations for functions defined after their callers. */
void fuzz_write_profile(void);
void fuzz_print_phase_stats(void);
static int fuzz_run_find_stream_info(void *arg);

/* Global stats accumulated across all calls. */
static struct {
    int calls;
    long long t_open_ns;
    long long t_stream_info_ns;
    long long t_decode_ns;
    long long t_cleanup_ns;
    int avio_alloc;
    int decoder_opens;
} fuzz_phase_stats;

/* ── Core fuzz function ──────────────────────────────────────────── */

__attribute__((visibility("default")))
int fuzz_ffmpeg(const unsigned char *buf, size_t size) {
    __afl_map_edge(0x1000);
    if (size < 16) { __afl_map_edge(0x1001); return 0; }

    fuzz_forget_abandoned_state();

    /* Silence FFmpeg's internal logging */
    av_log_set_level(AV_LOG_QUIET);

    fuzz_init_phase_stats();

    fuzz_start_watchdog(g_watchdog_budget_ms);
    if (!fuzz_ensure_initialized()) {
        __afl_map_edge(0x1003);
        fuzz_cancel_watchdog();
        return 0;
    }

    /* Tear down any previous input; decoders are freed below after
     * we know the new stream layout so cleanup stays O(nb_streams). */
    av_packet_unref(g_pkt);
    fuzz_cleanup_decoders();

    /* Open input using the reusable probe buffer. */
    struct timespec t_open_start, t_info_start, t_decode_start, t_cleanup_start;
    FUZZ_PHASE_START(t_open_start);
    __afl_map_edge(0x1002);

    AVFormatContext *fmt_ctx = fuzz_open_input(buf, size);
    if (!fmt_ctx) {
        __afl_map_edge(0x1006);
        FUZZ_PHASE_END(t_open_start, fuzz_phase_stats.t_open_ns);
        fuzz_report_phase("open", fuzz_phase_stats.t_open_ns);
        fuzz_phase_stats.calls++;
        fuzz_cancel_watchdog();
        return 0;
    }
    FUZZ_PHASE_END(t_open_start, fuzz_phase_stats.t_open_ns);
    fuzz_report_phase("open", fuzz_phase_stats.t_open_ns);
    fuzz_phase_stats.avio_alloc++;
    __afl_map_edge(0x1010);

    /* Find stream info — runs codec probing for each stream */
    FUZZ_PHASE_START(t_info_start);
    FUZZ_LOG("[ffmpeg debug] before avformat_find_stream_info\n");
    int ret = fuzz_with_watchdog(150, fuzz_run_find_stream_info, &fmt_ctx);
    FUZZ_LOG("[ffmpeg debug] after avformat_find_stream_info ret=%d\n", ret);
    FUZZ_PHASE_END(t_info_start, fuzz_phase_stats.t_stream_info_ns);
    fuzz_report_phase("stream_info", fuzz_phase_stats.t_stream_info_ns);
    if (ret < 0) {
        __afl_map_edge(0x1011);
        fuzz_close_input();
        fuzz_phase_stats.calls++;
        fuzz_cancel_watchdog();
        return 0;
    }
    __afl_map_edge(0x1020);

    /* Iterate packets and decode each stream */
    unsigned nb_streams = fmt_ctx->nb_streams;
    if (nb_streams > FUZZ_MAX_DECODERS) nb_streams = FUZZ_MAX_DECODERS;

    unsigned total_packets = 0;
    unsigned total_frames  = 0;
    int64_t  total_pixels  = 0;
    unsigned stream_frames[FUZZ_MAX_DECODERS] = {0};   /* IJON progress */
    uint32_t stream_log = 0;                           /* IJON stream log */

    /* Per-stream decoder contexts, opened fresh every call. */
    for (unsigned i = 0; i < nb_streams; i++) {
        const AVCodecParameters *par = fmt_ctx->streams[i]->codecpar;
        /* Audio, video and subtitles are all decoded -- but not through the
         * same API, which is the whole point of DecoderSlot.api.
         *
         * avcodec_send_packet/avcodec_receive_frame is the frame-based API
         * for audio and video only. A subtitle decoder driven through it
         * reaches decode_simple_internal, which returns 0 without filling
         * frame->buf[0], and libavcodec's `if (!ret) av_assert0(frame->buf[0])`
         * aborts -- a SIGABRT manufactured by the harness rather than a
         * finding in the library. Subtitles go through
         * avcodec_decode_subtitle2 in the packet loop instead.
         *
         * Data and attachment streams have no decoder contract at all and
         * stay excluded. */
        if (par->codec_type != AVMEDIA_TYPE_VIDEO &&
            par->codec_type != AVMEDIA_TYPE_AUDIO &&
            par->codec_type != AVMEDIA_TYPE_SUBTITLE) {
            /* Data and attachment streams have no decoder, but the demuxer
             * still parsed something for them and that output was previously
             * discarded untouched. Observe it so a bad length or a truncated
             * payload is actually read rather than merely allocated.
             *
             * Attachments (embedded fonts, cover art in Matroska) carry their
             * whole payload in extradata, so nothing in the packet loop would
             * ever reach it. */
            __afl_map_edge(0x1800 + (par->codec_type & 0x0F));
            if (par->extradata && par->extradata_size > 0) {
                __afl_map_edge(0x1810);
                fuzz_touch(par->extradata, par->extradata_size);
            }
            continue;
        }
        const AVCodec *codec = avcodec_find_decoder(par->codec_id);
        if (!codec) { continue; }

        /* Every slot is empty here: decoders are freed at entry and exit of
         * each call, so there is nothing to reuse (TLA+ SlotEmptyAtOpen).
         * A non-NULL ctx means the decoder opened. */
        DecoderSlot *slot = &g_decs[i];
        slot->ctx = avcodec_alloc_context3(codec);
        if (!slot->ctx) continue;
        avcodec_parameters_to_context(slot->ctx, par);
        slot->ctx->max_pixels = FUZZ_MAX_FRAME_PIXELS;
        ret = avcodec_open2(slot->ctx, codec, NULL);
        if (ret < 0) {
            fuzz_free_decoder(slot);
            continue;
        }
        slot->codec_id = par->codec_id;
        slot->api      = fuzz_decode_api(slot->ctx->codec);
        fuzz_phase_stats.decoder_opens++;
        __afl_map_edge(0x1100 + (i & 0xFF));
    }

    /* Read and decode frames */
    FUZZ_PHASE_START(t_decode_start);
    uint32_t demux_state = FUZZ_IJON_DEMUX_ON(fmt_ctx);
    while (av_read_frame(fmt_ctx, g_pkt) >= 0) {
        total_packets++;
        __afl_map_edge(0x1200 + (g_pkt->stream_index & 0x1F));

        int si = g_pkt->stream_index;
        FUZZ_IJON_STREAM(&stream_log, si);
        int valid = si >= 0 && (int)si < (int)nb_streams;
        DecodeApi api = valid && g_decs[si].ctx
                      ? g_decs[si].api : DECODE_API_NONE;
        if (api != DECODE_API_NONE) {
            if (api == DECODE_API_SUBTITLE) {
                /* Subtitles use the packet-in/AVSubtitle-out API. Driving
                 * them through send_packet/receive_frame trips
                 * av_assert0(frame->buf[0]) inside decode_simple_internal. */
                AVSubtitle sub;
                memset(&sub, 0, sizeof(sub));
                int got_sub = 0;
                ret = avcodec_decode_subtitle2(g_decs[si].ctx, &sub, &got_sub, g_pkt);
                if (ret >= 0 && got_sub) {
                    total_frames++;
                    FUZZ_IJON_MAX(g_decs[si].codec_id, ++stream_frames[si]);
                    __afl_map_edge(0x1600 + (si & 0xFF));
                    /* Touch the decoded rects so a corrupt region descriptor
                     * is actually observed rather than just allocated. */
                    for (unsigned r = 0; r < sub.num_rects; r++) {
                        const AVSubtitleRect *rect = sub.rects[r];
                        if (!rect) continue;
                        __afl_map_edge(0x1700 + (rect->type & 0x0F));
                        if (rect->w > 0 && rect->h > 0) __afl_map_edge(0x1710);
                        if (rect->nb_colors > 0)        __afl_map_edge(0x1711);
                    }
                }
                /* avcodec_decode_subtitle2 allocates rects on success; the
                 * struct is zeroed above so this is safe on failure too.
                 * Omitting it leaks every decoded subtitle, per execution. */
                avsubtitle_free(&sub);
            } else if (api == DECODE_API_FRAME) {
                ret = avcodec_send_packet(g_decs[si].ctx, g_pkt);
                if (ret >= 0) {
                    while (avcodec_receive_frame(g_decs[si].ctx, g_frame) >= 0) {
                        total_frames++;
                        FUZZ_IJON_MAX(g_decs[si].codec_id, ++stream_frames[si]);
                        FUZZ_IJON_FRAME(g_decs[si].codec_id, g_frame);
                        total_pixels += fuzz_frame_pixels(g_frame->width, g_frame->height);
                        __afl_map_edge(0x1400 + (si & 0xFF));
                    }
                }
            }
        } else if (valid) {
            /* A packet on a stream with no decoder -- data, attachment, or a
             * codec we could not open. The demuxer still produced it, so read
             * the payload and its side data instead of dropping the packet
             * unexamined. This is demuxer output, which is exactly the layer
             * this target exists to exercise. */
            __afl_map_edge(0x1820);
            fuzz_touch(g_pkt->data, g_pkt->size);
            for (int sd = 0; sd < g_pkt->side_data_elems; sd++) {
                __afl_map_edge(0x1830 + (g_pkt->side_data[sd].type & 0x1F));
                fuzz_touch(g_pkt->side_data[sd].data,
                           (int)g_pkt->side_data[sd].size);
            }
        }

        av_packet_unref(g_pkt);

        if ((total_packets & 1023) == 0) {
            FUZZ_LOG("[ffmpeg decode] packets=%u frames=%u\n", total_packets, total_frames);
        }

        /* Guard against pathological inputs */
        if (total_packets > 500 || total_frames > 500 ||
            total_pixels > FUZZ_PIXEL_BUDGET) break;
    }
    FUZZ_IJON_DEMUX_OFF(demux_state);
    FUZZ_PHASE_END(t_decode_start, fuzz_phase_stats.t_decode_ns);
    fuzz_report_phase("decode", fuzz_phase_stats.t_decode_ns);

    FUZZ_PHASE_START(t_cleanup_start);
    fuzz_close_input();
    /* Nothing per-input may outlive the call: an abandoned call frees its
     * heap (see fuzz_forget_abandoned_state), so a decoder kept for the next
     * call could not be told apart from a stale one. */
    av_packet_unref(g_pkt);
    fuzz_cleanup_decoders();

    /* Ask glibc to release free top arena pages back to the kernel. */
    if (++fuzz_trim_counter % FUZZ_TRIM_EVERY == 0)
        malloc_trim(0);
    FUZZ_PHASE_END(t_cleanup_start, fuzz_phase_stats.t_cleanup_ns);
    fuzz_report_phase("cleanup", fuzz_phase_stats.t_cleanup_ns);

    fuzz_phase_stats.calls++;
    __afl_map_edge(0x1500);
    fuzz_cancel_watchdog();

    if (++fuzz_reset_counter >= 1000) {
        fuzz_reset_counter = 0;
        if (fuzz_network_inited) {
            avformat_network_deinit();
            fuzz_network_inited = 0;
        }
        FUZZ_LOG("[ffmpeg reset] global state cleared after %d calls\n", fuzz_phase_stats.calls);
    }

    return 0;
}

#ifdef __AFL_HAVE_MANUAL_CONTROL
int main(void) {
    __AFL_INIT();
    unsigned char *buf = __AFL_FUZZ_TEST_CASE_BUF;
    while (__AFL_LOOP(1000)) {
        int len = __AFL_FUZZ_TEST_CASE_LEN;
        fuzz_ffmpeg(buf, len);
    }
    fuzz_print_phase_stats();
    return 0;
}
#else
int main(int argc, char **argv) {
    if (argc == 2) {
        FILE *f = fopen(argv[1], "rb");
        if (!f) return 1;
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        rewind(f);
        unsigned char *buf = malloc(size);
        if (buf) {
            fread(buf, 1, size, f);
            int rc = fuzz_ffmpeg(buf, size);
            free(buf);
            fclose(f);
            fuzz_print_phase_stats();
            return rc;
        }
        fclose(f);
        return 1;
    } else {
        unsigned char buf[65536];
        size_t n = fread(buf, 1, sizeof(buf), stdin);
        if (n > 0) return fuzz_ffmpeg(buf, n);
    }
    return 0;
}
#endif

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) {
    return fuzz_ffmpeg(buf, size);
}

/* Write accumulated phase stats to a CSV for post-run analysis. */
__attribute__((visibility("default")))
void fuzz_write_profile(void) {
    const char *path = getenv("FFMPEG_PROFILE_OUT");
    if (!path || !path[0]) return;

    static int atexit_registered = 0;
    if (!atexit_registered) {
        atexit_registered = 1;
        atexit(fuzz_write_profile);
    }
    /* The atexit handler will flush on normal exit. Also flush now so the
     * wrapper can read intermediate data if it checks before exit. */
    {
        FILE *f = fopen(path, "w");
        if (!f) return;
        fprintf(f, "phase,calls_ns,total_ns,avg_ns\n");
        if (fuzz_phase_stats.calls > 0) {
            fprintf(f, "open_input,%d,%lld,%lld\n",
                    fuzz_phase_stats.avio_alloc,
                    fuzz_phase_stats.t_open_ns,
                    fuzz_phase_stats.t_open_ns / fuzz_phase_stats.calls);
            fprintf(f, "stream_info,%d,%lld,%lld\n",
                    fuzz_phase_stats.calls,
                    fuzz_phase_stats.t_stream_info_ns,
                    fuzz_phase_stats.t_stream_info_ns / fuzz_phase_stats.calls);
            fprintf(f, "decode,%d,%lld,%lld\n",
                    fuzz_phase_stats.calls,
                    fuzz_phase_stats.t_decode_ns,
                    fuzz_phase_stats.t_decode_ns / fuzz_phase_stats.calls);
            fprintf(f, "cleanup,%d,%lld,%lld\n",
                    fuzz_phase_stats.calls,
                    fuzz_phase_stats.t_cleanup_ns,
                    fuzz_phase_stats.t_cleanup_ns / fuzz_phase_stats.calls);
        }
        fprintf(f, "allocations,%d,%d\n",
                fuzz_phase_stats.avio_alloc,
                fuzz_phase_stats.decoder_opens);
        fclose(f);
    }
}

__attribute__((visibility("default")))
void fuzz_print_phase_stats(void) {
    printf("[fuzz_ffmpeg phases] calls=%d\n", fuzz_phase_stats.calls);
    if (fuzz_phase_stats.calls > 0) {
        printf("  open_input_av: %.1f ms total, %.2f ms/call\n",
               fuzz_phase_stats.t_open_ns / 1e6,
               fuzz_phase_stats.t_open_ns / (double)fuzz_phase_stats.calls / 1e6);
        printf("  stream_info:   %.1f ms total, %.2f ms/call\n",
               fuzz_phase_stats.t_stream_info_ns / 1e6,
               fuzz_phase_stats.t_stream_info_ns / (double)fuzz_phase_stats.calls / 1e6);
        printf("  decode:        %.1f ms total, %.2f ms/call\n",
               fuzz_phase_stats.t_decode_ns / 1e6,
               fuzz_phase_stats.t_decode_ns / (double)fuzz_phase_stats.calls / 1e6);
        printf("  cleanup:       %.1f ms total, %.2f ms/call\n",
               fuzz_phase_stats.t_cleanup_ns / 1e6,
               fuzz_phase_stats.t_cleanup_ns / (double)fuzz_phase_stats.calls / 1e6);
    }
    printf("  avio_alloc: %d, decoder_opens: %d\n",
           fuzz_phase_stats.avio_alloc,
           fuzz_phase_stats.decoder_opens);
}
