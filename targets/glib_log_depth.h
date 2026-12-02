/* Repair GLib's per-thread g_log depth after a guard escape.
 *
 * g_logv bumps a per-thread depth (static GPrivate g_log_depth) around each
 * handler call. A guard siglongjmp inside that window skips the decrement;
 * from then on every g_log on the thread is G_LOG_FLAG_RECURSION and GLib
 * routes it to _g_log_fallback_handler, bypassing installed handlers:
 *   "(process:N): GStreamer-CRITICAL (recursed) **: ..." on stderr, forever.
 *
 * The GPrivate is a pthread key (Linux). Find it once: inside a probe
 * handler it holds 1, outside NULL. Then clear it before each exec.
 *
 *   log_depth_find()   once, before any guarded exec (depth sane)
 *   log_depth_reset()  per exec, on the exec's thread
 *
 * Needs GLib types in scope (include after <glib.h> / <gst/gst.h>).
 */
#ifndef FUZZ_GLIB_LOG_DEPTH_H
#define FUZZ_GLIB_LOG_DEPTH_H

#include <limits.h>
#include <pthread.h>

#ifndef PTHREAD_KEYS_MAX              /* hidden under strict -std=c11 */
#define PTHREAD_KEYS_MAX 1024         /* glibc */
#endif

#define LOG_DEPTH_DOMAIN "fuzz-log-depth"
#define LOG_DEPTH_PROBES 2u                   /* keys at 1 in every probe */
#define LOG_DEPTH_NO_KEY PTHREAD_KEYS_MAX

static unsigned log_depth_key = LOG_DEPTH_NO_KEY;
static unsigned char log_depth_hits[PTHREAD_KEYS_MAX];

/* Inside g_logv: mark every key whose value is exactly depth 1. */
static void log_depth_mark(const gchar *d, GLogLevelFlags l, const gchar *m, gpointer u) {
    (void)d; (void)l; (void)m; (void)u;
    for (unsigned k = 0; k < PTHREAD_KEYS_MAX; k++)
        log_depth_hits[k] += pthread_getspecific((pthread_key_t)k) == (void *)1;
}

/* Unique key at 1 in every probe and NULL outside; ambiguity keeps NO_KEY. */
static void log_depth_find(void) {
    g_log_set_handler(LOG_DEPTH_DOMAIN, G_LOG_LEVEL_MESSAGE, log_depth_mark, NULL);
    for (unsigned i = 0; i < LOG_DEPTH_PROBES; i++)
        g_log(LOG_DEPTH_DOMAIN, G_LOG_LEVEL_MESSAGE, "probe");

    unsigned found = LOG_DEPTH_NO_KEY;
    for (unsigned k = 0; k < PTHREAD_KEYS_MAX; k++) {
        if (log_depth_hits[k] != LOG_DEPTH_PROBES) continue;
        if (pthread_getspecific((pthread_key_t)k)) continue;
        if (found != LOG_DEPTH_NO_KEY) return;
        found = k;
    }
    log_depth_key = found;
}

/* Clear a depth left behind by an abandoned exec. */
static void log_depth_reset(void) {
    if (log_depth_key == LOG_DEPTH_NO_KEY) return;
    pthread_key_t key = (pthread_key_t)log_depth_key;
    if (pthread_getspecific(key)) pthread_setspecific(key, NULL);
}

#endif
