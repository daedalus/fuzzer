/* Silence g_print/g_printerr process-wide, restorably.
 *
 * g_assert() failures bypass log handlers: g_assertion_message writes
 * "**\nERROR:..." via g_printerr and "Bail out! ERROR:..." via g_print, then
 * aborts. The SIGABRT still reaches the fuzzer as a crash; only the text,
 * repeated every exec that hits it, is dropped.
 *
 * Needs GLib types in scope (include after <glib.h> / <gst/gst.h>). */
#ifndef GLIB_QUIET_PRINT_H
#define GLIB_QUIET_PRINT_H

static void drop_print(const gchar *msg) { (void)msg; }

/* The host's handlers, kept so loud_print() (or unloading the target) can
 * hand them back: in-process, the handlers are process-wide. */
static GPrintFunc saved_print, saved_printerr;
static int print_quieted;

static void quiet_print(void) {
    GPrintFunc p = g_set_print_handler(drop_print);
    GPrintFunc e = g_set_printerr_handler(drop_print);
    if (print_quieted) return;  /* a second call must not save our own no-op */
    saved_print = p;
    saved_printerr = e;
    print_quieted = 1;
}

/* Restore the host's handlers; also runs when the target is unloaded. */
__attribute__((destructor)) static void loud_print(void) {
    if (!print_quieted) return;
    g_set_print_handler(saved_print);
    g_set_printerr_handler(saved_printerr);
    print_quieted = 0;
}

#endif
