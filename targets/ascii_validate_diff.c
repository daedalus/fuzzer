/* ascii_validate_diff.c -- differential tester for word/vector ASCII validators,
 * after modulovalue.com/blog/vectorizing-ascii-decoding (2026-12-05).
 *
 * Oracle: scalar loop, any byte >= 0x80 is non-ASCII.
 * Under test, each shaped like the article's steps:
 *   swar : 8-byte words, scalar head to 8-alignment, scalar tail   (step 2)
 *   vec16: 16-byte vectors, OR-accumulate, 8x unrolled body (128 B),
 *          scalar head to 16-alignment, scalar tail             (steps 6-7)
 * Head, body and tail are separate code paths; a lone high byte exercises
 * exactly one of them, chosen by its position and the pointer alignment.
 *
 *   ./ascii_validate_diff exh            : sweep offset x size x position, report failures
 *   ./ascii_validate_diff [fuzz] [file]  : fuzz entry (stdin or file), aborts on mismatch
 *
 * Input layout: buf[0] = byte offset into a 64-aligned arena (mod 64),
 * buf[1..] = the data validated (capped at MAX_DATA).
 *
 * -DASCII_BUG=n plants a bug so the comparison can be shown to fail (Hard Rule 46):
 *   1  head skipped in both validators
 *   2  last vector of each unrolled block dropped (vec16)
 *   3  tail skipped in both validators
 *
 * Build: cc -O2 -g -fsanitize=address,undefined -o ascii_validate_diff targets/ascii_validate_diff.c
 */
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef ASCII_BUG
#define ASCII_BUG 0
#endif

#define BUG_HEAD 1
#define BUG_BODY 2
#define BUG_TAIL 3

#define HIGH_BIT 0x80
#define ARENA_ALIGN 64
#define MAX_DATA 8192
#define SWAR_MASK 0x8080808080808080ULL
#define VEC 16
#define UNROLL 8
#define BLOCK (VEC * UNROLL)
#define EXH_MAX_SIZE 270
#define MAXID 8

typedef uint8_t v16u __attribute__((vector_size(VEC)));

static const char *names[MAXID];
static unsigned long fails[MAXID];
static char first[MAXID][96];
static int nids = 0, fuzzmode = 0;

static void record(int id, const char *nm, int off, int size, int pos) {
    if (fails[id]++ == 0)
        snprintf(first[id], sizeof first[id], "offset=%d size=%d pos=%d", off, size, pos);
    if (fuzzmode) {
        fprintf(stderr, "MISMATCH %s: %s\n", nm, first[id]);
        raise(SIGABRT);
    }
}
#define CHK(nm, cond, off, size, pos) do { enum { ID = __COUNTER__ }; names[ID] = nm; \
    if (ID + 1 > nids) { nids = ID + 1; } \
    if (!(cond)) { record(ID, nm, off, size, pos); } } while (0)

/* ---- oracle ---- */
static int ref_ascii(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (p[i] >= HIGH_BIT) return 0;
    return 1;
}

/* Bytes before *p* reaches a multiple of *a*, capped at *n*. */
static size_t head_len(const uint8_t *p, size_t n, size_t a) {
    size_t h = (size_t)(-(uintptr_t)p) & (a - 1);
    return h < n ? h : n;
}

static int swar_ascii(const uint8_t *p, size_t n) {
    uint64_t acc = 0;
    size_t i = 0, h = head_len(p, n, sizeof acc);
    if (ASCII_BUG != BUG_HEAD)
        for (; i < h; i++) acc |= p[i];
    i = h;
    for (; i + sizeof acc <= n; i += sizeof acc) {
        uint64_t w;
        memcpy(&w, p + i, sizeof w);
        acc |= w;
    }
    if (ASCII_BUG != BUG_TAIL)
        for (; i < n; i++) acc |= p[i];
    return (acc & SWAR_MASK) == 0;
}

static inline v16u load16(const uint8_t *p) {
    v16u v;
    memcpy(&v, p, sizeof v);
    return v;
}

static int vec16_ascii(const uint8_t *p, size_t n) {
    uint8_t tail = 0;
    v16u acc = {0};
    size_t i = 0, h = head_len(p, n, VEC);
    if (ASCII_BUG != BUG_HEAD)
        for (; i < h; i++) tail |= p[i];
    i = h;
    for (; i + BLOCK <= n; i += BLOCK) {
        v16u t0 = load16(p + i) | load16(p + i + 1 * VEC);
        v16u t1 = load16(p + i + 2 * VEC) | load16(p + i + 3 * VEC);
        v16u t2 = load16(p + i + 4 * VEC) | load16(p + i + 5 * VEC);
        v16u t3 = ASCII_BUG == BUG_BODY ? load16(p + i + 6 * VEC)
                                        : load16(p + i + 6 * VEC) | load16(p + i + 7 * VEC);
        acc |= (t0 | t1) | (t2 | t3);
    }
    for (; i + VEC <= n; i += VEC) acc |= load16(p + i);
    if (ASCII_BUG != BUG_TAIL)
        for (; i < n; i++) tail |= p[i];
    for (int k = 0; k < VEC; k++) tail |= acc[k];
    return (tail & HIGH_BIT) == 0;
}

static _Alignas(ARENA_ALIGN) uint8_t arena[ARENA_ALIGN + MAX_DATA + ARENA_ALIGN];

static void check(int off, const uint8_t *data, size_t n, int pos) {
    uint8_t *p = arena + (off % ARENA_ALIGN);
    memcpy(p, data, n);
    int ref = ref_ascii(p, n);
    CHK("swar vs scalar", swar_ascii(p, n) == ref, off, (int)n, pos);
    CHK("vec16 vs scalar", vec16_ascii(p, n) == ref, off, (int)n, pos);
}

static void report(void) {
    int bad = 0;
    for (int i = 0; i < nids; i++) {
        if (fails[i]) { bad++; printf("FAIL  %-20s %lu  first: %s\n", names[i], fails[i], first[i]); }
        else printf("ok    %s\n", names[i]);
    }
    printf("%d / %d checks failing\n", bad, nids);
}

static int sweep(void) {
    static const uint8_t vals[] = {HIGH_BIT, 0xFF};
    uint8_t data[EXH_MAX_SIZE];
    for (int off = 0; off < ARENA_ALIGN; off++) {
        for (int n = 0; n <= EXH_MAX_SIZE; n++) {
            memset(data, 'A', sizeof data);
            check(off, data, (size_t)n, -1);
            for (int pos = 0; pos < n; pos++) {
                for (size_t v = 0; v < sizeof vals; v++) {
                    data[pos] = vals[v];
                    check(off, data, (size_t)n, pos);
                }
                data[pos] = 'A';
            }
        }
    }
    report();
    for (int i = 0; i < nids; i++)
        if (fails[i]) return 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "exh")) return sweep();

    fuzzmode = 1;
    const char *path = argc > 2 ? argv[2] : (argc > 1 && strcmp(argv[1], "fuzz") ? argv[1] : NULL);
    FILE *f = path ? fopen(path, "rb") : stdin;
    if (!f) return 1;
    static uint8_t buf[1 + MAX_DATA];
    size_t got = fread(buf, 1, sizeof buf, f);
    if (path) fclose(f);
    if (got < 1) return 0;
    check(buf[0], buf + 1, got - 1, -1);
    return 0;
}
