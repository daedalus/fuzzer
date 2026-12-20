/* Fuzz target for Damn Vulnerable C Program (hardik05) — in-memory wrapper.
 *
 * Upstream ProcessImage(filename) fopen()s a file, fread()s 24-byte
 * struct Image records { header[4], width, height, data[10] } and plants
 * one bug per arithmetic path (overflow, double free, UAF, /0, OOB, stack
 * exhaustion). compile_dvcp_object renames three calls in dvcp.c:
 *
 *   fopen  -> dvcp_fopen   serve the fuzz buffer via fmemopen (no disk I/O)
 *   printf -> dvcp_printf  format into a scratch buffer, drop it; ASAN's
 *                          vsnprintf interceptor still checks %s (header
 *                          over-read stays findable)
 *   main   -> dvcp_main    the wrapper owns main
 *
 * Compile (see tools/build_targets.sh for the real flags):
 *   clang -O2 -fsanitize=address -Dmain=dvcp_main -Dfopen=dvcp_fopen \
 *       -Dprintf=dvcp_printf -c dvcp.c -o /tmp/dvcp.o
 *   clang -O2 -fsanitize=address -include src/fuzzer_tool/adapters/afl_shim.c \
 *       -o dvcp_read targets/dvcp_read.c /tmp/dvcp.o
 */
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

/* AFL edge coverage — provided by afl_shim.c */
extern void __afl_map_edge(unsigned int cur_loc);

int ProcessImage(char *filename);

/* Input of the current exec, read by dvcp_fopen. */
static const unsigned char *cur_buf;
static size_t cur_len;

/* Holds one formatted record line; truncation is harmless (output dropped). */
#define PRINT_SCRATCH 256

__attribute__((visibility("default")))
FILE *dvcp_fopen(const char *path, const char *mode)
{
    (void)path;
    FILE *fp = fmemopen((void *)cur_buf, cur_len, mode);
    if (fp)
        return fp;

    /* NULL makes ProcessImage call exit(0), killing an in-process run. */
    __afl_map_edge(0x2003);
    return fopen("/dev/null", "r");
}

__attribute__((visibility("default")))
int dvcp_printf(const char *fmt, ...)
{
    char scratch[PRINT_SCRATCH];
    va_list ap;

    va_start(ap, fmt);
    int n = vsnprintf(scratch, sizeof scratch, fmt, ap);
    va_end(ap);
    return n;
}

__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size)
{
    __afl_map_edge(0x2000);

    /* fmemopen rejects size 0 on older glibc. */
    if (size == 0) {
        __afl_map_edge(0x2001);
        return 0;
    }

    cur_buf = buf;
    cur_len = size;
    ProcessImage("dvcp-input");
    __afl_map_edge(0x2002);
    return 0;
}

#ifdef __AFL_HAVE_MANUAL_CONTROL
int main(void)
{
    __AFL_INIT();
    unsigned char *buf = __AFL_FUZZ_TEST_CASE_BUF;
    while (__AFL_LOOP(1000)) {
        int len = __AFL_FUZZ_TEST_CASE_LEN;
        fuzz_shm_run(buf, len);
    }
    return 0;
}
#else
int main(int argc, char **argv)
{
    if (argc != 2) {
        static unsigned char buf[65536];
        size_t n = fread(buf, 1, sizeof(buf), stdin);
        return fuzz_shm_run(buf, n);
    }

    FILE *f = fopen(argv[1], "rb");
    if (!f)
        return 1;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);

    unsigned char *buf = malloc(size > 0 ? size : 1);
    size_t n = buf ? fread(buf, 1, size, f) : 0;
    fclose(f);
    int rc = buf ? fuzz_shm_run(buf, n) : 1;
    free(buf);
    return rc;
}
#endif
