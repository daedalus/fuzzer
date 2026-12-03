"""gstreamer_read IJON variant (-DFUZZ_IJON): calls against GStreamer and IJON stubs.

    state    IJON_STATE(hash(demuxer)) over push/drain/EOS, balanced at exit
    stream   IJON_SET per (demuxer, pad caps name)
    tracks   IJON_MAX per demuxer: pads exposed this exec
    buffers  IJON_MAX per demuxer: buffers reaching drop sinks, capped

Hashes are stubbed (``_hint``/``_hstr`` below) so expected keys derive in Python.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_regression_gstreamer_caps import GST_H, TARGET, TYPEFIND_H

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "tools" / "build_targets.sh"
IJON_H = ROOT / "src" / "fuzzer_tool" / "adapters" / "ijon.h"

MASK32 = 0xFFFFFFFF
FNV_PRIME = 0x01000193
SALT_DEMUX = 0x444D5558  # "DMUX"
SALT_CAPS = 0x43415053  # "CAPS"
SALT_TRACKS = 0x54524B53  # "TRKS"
SALT_BUFS = 0x42554653  # "BUFS"
CAP = 256
QT = ("video/quicktime", "qtdemux")
MKV = ("video/x-matroska", "matroskademux")
H264 = "video/x-h264"

HARNESS = r"""
#include <gst/gst.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int fuzz_gstreamer(const unsigned char *, size_t);

/* Scenario: typefind caps, demuxer pads (+ their caps), buffers to drop sinks. */
static const char *sc_type;
static const char *sc_caps;
static int sc_pads, sc_bufs, pushed, caps_live;
static GstCaps pad_caps;
static void (*pad_cb)(GstElement *, GstPad *, gpointer);
static GstFlowReturn (*chain_fn)(GstPad *, GstObject *, GstBuffer *);
static gboolean (*event_fn)(GstPad *, GstObject *, GstEvent *);
static int sc_late;   /* caps "@name": pads expose none, a CAPS event carries them */
typedef struct { GstEvent ev; GstCaps *caps; } CapsEvent;
void gst_event_parse_caps(GstEvent *e, GstCaps **c) { *c = ((CapsEvent *)e)->caps; }
static GstElement *demux;

/* IJON record. */
#define MAX_KEYS 64
static unsigned state, state_push, n_sets, n_max, n_calls;
static unsigned sets[MAX_KEYS], max_key[MAX_KEYS];
static unsigned long long max_val[MAX_KEYS];

uint32_t ijon_hashint(uint32_t old, uint32_t val) { n_calls++; return (old * 0x01000193u) ^ val; }
uint32_t ijon_hashstr(uint32_t old, char *s) {
    n_calls++;
    for (; *s; s++) old = (old * 0x01000193u) ^ (uint8_t)*s;
    return old;
}
void ijon_xor_state(uint32_t v) { n_calls++; state ^= v; }
void ijon_map_set(uint32_t a) { n_calls++; if (n_sets < MAX_KEYS) sets[n_sets++] = a; }
void ijon_max(uint32_t a, uint64_t v) {
    n_calls++;
    for (unsigned i = 0; i < n_max; i++)
        if (max_key[i] == a) { if (v > max_val[i]) max_val[i] = v; return; }
    if (n_max < MAX_KEYS) { max_key[n_max] = a; max_val[n_max++] = v; }
}

void __afl_map_edge(unsigned int id) { (void)id; }
void g_setenv(const gchar *a, const gchar *b, gboolean c) { (void)a; (void)b; (void)c; }
const gchar *g_getenv(const gchar *a) { (void)a; return NULL; }
void g_log_set_default_handler(GLogFunc f, gpointer d) { (void)f; (void)d; }
void g_log_set_handler(const gchar *a, GLogLevelFlags b, GLogFunc f, gpointer d)
{ (void)a; (void)b; (void)f; (void)d; }
void g_test_log_set_fatal_handler(GTestLogFatalFunc f, gpointer d) { (void)f; (void)d; }
GPrintFunc g_set_print_handler(GPrintFunc f) { return f; }
GPrintFunc g_set_printerr_handler(GPrintFunc f) { return f; }
void g_log(const gchar *a, GLogLevelFlags b, const gchar *c, ...) { (void)a; (void)b; (void)c; }
void gst_init(int *a, char ***b) { (void)a; (void)b; }
static GstCaps *new_caps(const char *name) {
    GstCaps *c = calloc(1, sizeof *c);
    c->name = name; c->tracked = 1;
    caps_live++;
    return c;
}
GstCaps *gst_type_find_helper_for_data(GstObject *o, const guint8 *d, gsize n,
                                       GstTypeFindProbability *p)
{ (void)o; (void)d; (void)n; *p = GST_TYPE_FIND_NONE; return sc_type ? new_caps(sc_type) : NULL; }
GstStructure *gst_caps_get_structure(const GstCaps *c, guint8 i) { (void)i; return (GstStructure *)c; }
const gchar *gst_structure_get_name(const GstStructure *s) { return ((const GstCaps *)s)->name; }
GstCaps *gst_caps_from_string(const gchar *s) { return new_caps(s); }
void gst_caps_unref(GstCaps *c) { if (c->tracked) { caps_live--; free(c); } }
static StubObj *new_obj(void) { StubObj *o = calloc(1, sizeof *o); o->refs = 1; return o; }
GstElement *gst_element_factory_make(const gchar *a, const gchar *b)
{ (void)a; (void)b; GstElement *e = new_obj(); e->sinkpad = new_obj(); return e; }
GstElement *gst_element_factory_create(GstElementFactory *f, const gchar *n)
{ (void)f; (void)n; return NULL; }
void g_signal_connect(gpointer a, const gchar *b, GCallback c, gpointer d)
{ (void)b; (void)d; demux = a; pad_cb = (void (*)(GstElement *, GstPad *, gpointer))c; }
GstPad *gst_pad_new(const gchar *a, GstPadDirection d) { (void)a; (void)d; return new_obj(); }
GstPadDirection gst_pad_get_direction(const GstPad *p) { (void)p; return GST_PAD_SRC; }
void gst_pad_set_chain_function_full(GstPad *p, GstFlowReturn (*f)(GstPad *, GstObject *, GstBuffer *), gpointer d)
{ (void)p; (void)d; chain_fn = f; }
void gst_pad_set_event_function_full(GstPad *p, gboolean (*f)(GstPad *, GstObject *, GstEvent *), gpointer d)
{ (void)p; (void)d; event_fn = f; }
void gst_pad_set_active(GstPad *p, gboolean a) { (void)p; (void)a; }
GstPad *gst_element_get_static_pad(GstElement *e, const gchar *n)
{ return strcmp(n, "sink") == 0 ? e->sinkpad : NULL; }
GstPadLinkReturn gst_pad_link(GstPad *a, GstPad *b) { (void)a; (void)b; return GST_PAD_LINK_OK; }
GstStateChangeReturn gst_element_set_state(GstElement *e, GstState s) { (void)e; (void)s; return 0; }
void gst_segment_init(GstSegment *s, GstFormat f) { (void)s; (void)f; }
gboolean gst_pad_push_event(GstPad *p, GstEvent *e) { (void)p; free(e); return TRUE; }
static GstEvent *new_event(int type) { GstEvent *e = malloc(sizeof *e); e->type = type; return e; }
GstEvent *gst_event_new_stream_start(const gchar *id) { (void)id; return new_event(EVENT_STREAM_START); }
GstEvent *gst_event_new_segment(const GstSegment *s) { (void)s; return new_event(EVENT_SEGMENT); }
GstEvent *gst_event_new_caps(GstCaps *c) { (void)c; return new_event(EVENT_CAPS); }
GstEvent *gst_event_new_eos(void) { return new_event(EVENT_EOS); }
void gst_event_unref(GstEvent *e) { free(e); }
GstBuffer *gst_buffer_new_memdup(gconstpointer d, gsize n) { (void)d; (void)n; return calloc(1, sizeof(GstBuffer)); }
GstBuffer *gst_buffer_new(void) { return gst_buffer_new_memdup(NULL, 0); }
void gst_buffer_unref(GstBuffer *b) { free(b); }
void g_object_unref(gpointer p) { (void)p; }   /* leaks are not under test here */
gpointer gst_object_ref_sink(gpointer p) { return p; }
GList *gst_element_factory_list_get_elements(GstElementFactoryListType t, GstRank r)
{ (void)t; (void)r; return NULL; }
GList *gst_element_factory_list_filter(GList *l, const GstCaps *c, GstPadDirection d, gboolean s)
{ (void)l; (void)c; (void)d; (void)s; return NULL; }
void gst_plugin_feature_list_free(GList *l) { (void)l; }
GList *g_list_sort(GList *l, GCompareFunc f) { (void)f; return l; }
int gst_plugin_feature_rank_compare_func(const void *a, const void *b) { (void)a; (void)b; return 0; }
GstCaps *gst_pad_get_current_caps(GstPad *p)
{ return p->caps ? new_caps(((GstCaps *)p->caps)->name) : NULL; }
gboolean gst_caps_is_any(const GstCaps *c) { return c->any; }

/* First push: the demuxer exposes its pads, then sends buffers downstream. */
GstFlowReturn gst_pad_push(GstPad *p, GstBuffer *b)
{
    (void)p;
    gst_buffer_unref(b);
    state_push |= state;
    if (pushed++) return GST_FLOW_OK;
    pad_caps.name = sc_caps;
    for (int i = 0; i < sc_pads; i++) {
        StubObj *dp = new_obj();
        dp->caps = sc_caps && !sc_late ? &pad_caps : NULL;
        pad_cb(demux, dp, NULL);
    }
    for (int i = 0; i < sc_pads && sc_late && event_fn; i++) {
        CapsEvent *ce = malloc(sizeof *ce);   /* the sink's event function frees it */
        ce->ev.type = EVENT_CAPS;
        ce->caps = &pad_caps;
        event_fn(NULL, NULL, &ce->ev);
    }
    for (int i = 0; i < sc_bufs && chain_fn; i++)
        chain_fn(NULL, NULL, gst_buffer_new());
    return GST_FLOW_OK;
}

static void reset(void) { state_push = n_sets = n_max = n_calls = 0; pushed = 0; caps_live = 0; }

static void report(void) {
    printf("state_push=%u state_end=%u caps_live=%d calls=%u sets=", state_push, state,
           caps_live, n_calls);
    for (unsigned i = 0; i < n_sets; i++) printf("%s%u", i ? "," : "", sets[i]);
    printf(" max=");
    for (unsigned i = 0; i < n_max; i++) printf("%s%u:%llu", i ? "," : "", max_key[i], max_val[i]);
    printf("\n");
}

/* argv: [type pads caps bufs]... one exec per group; report the last one. */
int main(int argc, char **argv)
{
    unsigned char buf[64] = {0};
    for (int a = 1; a + 3 < argc; a += 4) {
        reset();
        sc_type = argv[a];
        sc_pads = atoi(argv[a + 1]);
        sc_caps = strcmp(argv[a + 2], "-") == 0 ? NULL : argv[a + 2];
        sc_late = sc_caps && sc_caps[0] == '@';
        if (sc_late) sc_caps++;
        sc_bufs = atoi(argv[a + 3]);
        fuzz_gstreamer(buf, sizeof buf);
    }
    report();
    return 0;
}
"""


def _hint(old: int, val: int) -> int:
    return ((old * FNV_PRIME) & MASK32) ^ val


def _hstr(old: int, s: str) -> int:
    for b in s.encode():
        old = _hint(old, b)
    return old


def _demux(elem: str) -> int:
    return _hstr(SALT_DEMUX, elem)


def _compile(d: Path, defines: list[str]) -> Path:
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang not available")
    (d / "gst" / "base").mkdir(parents=True)
    (d / "gst" / "gst.h").write_text(GST_H.replace("#endif\n", EVENT_H, 1))
    (d / "gst" / "base" / "gsttypefindhelper.h").write_text(TYPEFIND_H)
    (d / "harness.c").write_text(HARNESS)
    exe = d / "probe"
    cmd = [clang, "-std=c11", "-O0", "-g", "-Wall", "-I", str(d), *defines]
    cmd += ["-include", str(IJON_H), "-o", str(exe), str(d / "harness.c"), str(TARGET)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return exe


# Late-caps event API the stub header lacks (real gst.h has both).
EVENT_H = """
#define GST_EVENT_CAPS EVENT_CAPS
void gst_event_parse_caps(GstEvent *, GstCaps **);
#endif
"""

IJON_DEFS = ["-DFUZZ_IJON", "-D__AFL_EDGE=1", "-D__AFL_NO_COV="]


@pytest.fixture(scope="module")
def ijon_exe(tmp_path_factory) -> Path:
    return _compile(tmp_path_factory.mktemp("gst_ijon"), IJON_DEFS)


@pytest.fixture(scope="module")
def plain_exe(tmp_path_factory) -> Path:
    """Default build: shim present (__AFL_EDGE), no -DFUZZ_IJON."""
    return _compile(tmp_path_factory.mktemp("gst_plain"), ["-D__AFL_EDGE=1", "-D__AFL_NO_COV="])


def run(exe: Path, *execs: tuple[str, int, str | None, int]) -> dict:
    """Run *execs* (type caps, pads, pad caps, buffers) in one process; parse the last."""
    args = [str(exe)]
    for typ, pads, caps, bufs in execs:
        args += [typ, str(pads), caps or "-", str(bufs)]
    line = subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()
    kv = dict(p.split("=", 1) for p in line.split())
    sets = [int(x) for x in kv["sets"].split(",") if x]
    pairs = (x.split(":") for x in kv["max"].split(",") if x)
    maxes = {int(k): int(v) for k, v in pairs}
    ints = {k: int(kv[k]) for k in ("state_push", "state_end", "caps_live", "calls")}
    return ints | {"sets": sets, "max": maxes}


def test_state_wraps_push_and_is_balanced(ijon_exe):
    r = run(ijon_exe, (QT[0], 1, H264, 1))
    assert r["state_push"] == _demux(QT[1])
    assert r["state_end"] == 0


def test_state_differs_per_demuxer(ijon_exe):
    qt = run(ijon_exe, (QT[0], 1, H264, 1))
    mkv = run(ijon_exe, (MKV[0], 1, H264, 1))
    assert mkv["state_push"] == _demux(MKV[1])
    assert qt["state_push"] != mkv["state_push"]


def test_stream_set_per_demuxer_and_caps(ijon_exe):
    r = run(ijon_exe, (MKV[0], 2, H264, 0))
    key = _hstr(_hint(SALT_CAPS, _demux(MKV[1])), H264)
    assert set(r["sets"]) == {key}
    assert r["caps_live"] == 0


def test_tracks_and_buffers_max(ijon_exe):
    d = _demux(QT[1])
    r = run(ijon_exe, (QT[0], 3, H264, 5))
    assert r["max"][_hint(SALT_TRACKS, d)] == 3
    assert r["max"][_hint(SALT_BUFS, d)] == 5


def test_counters_reset_per_exec(ijon_exe):
    """A second exec reports its own counts, not the previous exec's."""
    d = _demux(QT[1])
    r = run(ijon_exe, (QT[0], 4, H264, 9), (QT[0], 1, H264, 2))
    assert r["max"][_hint(SALT_TRACKS, d)] == 1
    assert r["max"][_hint(SALT_BUFS, d)] == 2


def test_falsify_default_build_has_no_ijon_calls(plain_exe):
    r = run(plain_exe, (QT[0], 3, H264, 5))
    assert r["calls"] == 0
    assert (r["sets"], r["max"], r["state_push"]) == ([], {}, 0)


def test_adversarial_buffer_flood_is_capped(ijon_exe):
    d = _demux(QT[1])
    r = run(ijon_exe, (QT[0], 1, H264, CAP * 4))
    assert r["max"][_hint(SALT_BUFS, d)] == CAP


def test_adversarial_capless_pad_sets_nothing(ijon_exe):
    """A pad with no current caps still counts as a track, sets no stream key."""
    d = _demux(QT[1])
    r = run(ijon_exe, (QT[0], 2, None, 0))
    assert r["sets"] == []
    assert r["max"][_hint(SALT_TRACKS, d)] == 2
    assert r["caps_live"] == 0


def test_adversarial_typefind_miss_uses_fallback_demuxer(ijon_exe):
    """No typefind caps: the state is the fallback demuxer's (byte 0 = 0 -> qtdemux)."""
    r = run(ijon_exe, ("", 0, None, 0))
    assert r["state_push"] == _demux(QT[1])


def test_build_wires_ijon_variant():
    text = BUILD.read_text()
    start = text.index("build_gstreamer_version_ijon() {")
    fn = text[start : text.index("\n}\n", start)]
    assert "-DFUZZ_IJON" in fn
    assert '"_ijon"' in fn
    nosan = text[text.index('if [ "$BUILD_NOSAN" -eq 1 ]; then') :]
    assert "build_gstreamer_version_ijon\n" in nosan


def test_regression_static_pad_caps_from_event(ijon_exe):
    """wavparse's static src pad has no caps when linked; they arrive as a
    CAPS event at the drop sink. Real 1.28.9 WAV run: no stream key before."""
    r = run(ijon_exe, (QT[0], 1, "@audio/x-raw", 0))
    key = _hstr(_hint(SALT_CAPS, _demux(QT[1])), "audio/x-raw")
    assert set(r["sets"]) == {key}
