/* Silence g_print/g_printerr process-wide.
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

static void quiet_print(void) {
    g_set_print_handler(drop_print);
    g_set_printerr_handler(drop_print);
}

#endif
