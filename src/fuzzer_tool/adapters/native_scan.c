/*
 * Per-exec scan kernels, called through ctypes by adapters/native_scan.py.
 *
 * Each replaces a chain of small numpy calls whose fixed dispatch cost
 * dominated on small maps (fuzzgoat: ~15 numpy calls per coverage scan).
 *
 *   SHM edge table --fs_live / fs_live_touched--> ids[], counts[]
 *   ids[], counts[] --fs_fold--> virgin[], maxc[] updated + candidates
 *   SHM edge table --fs_live_fold--> both of the above in one call
 *   cmplog counters --fs_drain_counts / fs_drain_sites--> deltas, zeroed
 *   input bytes --fs_mi_bump--> CrashMITracker histograms + running sums
 *   sorted keys (S+ tree) + queries --fs_splus_lb--> lower_bound per query
 *   function bytes --fs_cfg--> basic blocks, edges, calls (startup only)
 *   two inputs --fs_gotoh--> affine-gap alignment traceback matrix
 *
 * Layouts mirror adapters/shm.py (_ENTRY_DTYPE) and adapters/cmp_shm.py
 * (_SITE). Pure code, no state: not linked into targets.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GEN_SHIFT 56          /* generation byte: top byte of the 8-byte entry */
#define COUNT_MASK 0xFFFFFFu  /* hit count below the generation byte */
#define BUCKET_CLAMP 255u     /* bucket table has 256 rows */

enum { ST_TRANSITIONS, ST_OLD_MOVED, ST_GAIN, ST_LIVE, ST_FIELDS };

/* Live entry: generation byte matches and edge_id != 0. */
static inline long take(uint64_t w, uint8_t gen, uint32_t *ids, uint32_t *counts, long k) {
    uint32_t id = (uint32_t)w;
    if ((uint8_t)(w >> GEN_SHIFT) != gen || id == 0)
        return k;
    ids[k] = id;
    counts[k] = (uint32_t)(w >> 32);
    return k + 1;
}

/* Walk the whole table; ascending slot order. Returns live count. */
long fs_live(const uint64_t *table, long n, uint32_t gen, uint32_t *ids, uint32_t *counts) {
    uint8_t g = (uint8_t)gen;
    long k = 0;
    for (long i = 0; i < n; i++)
        k = take(table[i], g, ids, counts, k);
    return k;
}

/* Visit only slots whose touched bit is set; padding bits past n dropped. */
long fs_live_touched(const uint64_t *table, long n, uint32_t gen, const uint64_t *words,
                     long nwords, uint32_t *ids, uint32_t *counts) {
    uint8_t g = (uint8_t)gen;
    long k = 0;
    for (long w = 0; w < nwords; w++) {
        uint64_t bits = words[w];
        while (bits) {
            long slot = w * 64 + __builtin_ctzll(bits);
            bits &= bits - 1;
            if (slot >= n)
                return k;
            k = take(table[slot], g, ids, counts, k);
        }
    }
    return k;
}

/*
 * Fold one exec into the virgin bucket map and per-edge maxima.
 *
 * Candidates are ids whose virgin byte was 0 before the fold: every new id
 * is one (virgin bits are only set for seen ids), so the caller's set
 * lookup runs on these alone. A bucket move on a non-candidate is an old
 * edge moving (ST_OLD_MOVED). Max gain needs cnt >= prev * factor in
 * double: prev * 1.5 wraps u32 near the 24-bit ceiling.
 *
 * Returns the candidate count, or -1 (nothing written) when an id is past
 * either array: the caller grows them and retries.
 */
long fs_fold(const uint32_t *ids, const uint32_t *counts, long n, uint8_t *virgin, long vsize,
             uint32_t *maxc, long msize, const uint8_t *bucket, double factor,
             uint32_t *cand_ids, uint8_t *cand_bits, uint64_t *stats) {
    uint32_t hi = 0;
    for (long i = 0; i < n; i++)
        hi = ids[i] > hi ? ids[i] : hi;
    if (n && ((long)hi >= vsize || (long)hi >= msize))
        return -1;

    uint64_t trans = 0, moved = 0, gain = 0;
    long nc = 0;
    for (long i = 0; i < n; i++) {
        uint32_t id = ids[i];
        uint32_t c = counts[i] & COUNT_MASK;
        uint8_t bits = bucket[c > BUCKET_CLAMP ? BUCKET_CLAMP : c];
        uint8_t prev = virgin[id];

        if (prev == 0) {
            cand_ids[nc] = id;
            cand_bits[nc++] = bits;
        }
        if (bits & (uint8_t)~prev) {
            trans++;
            moved |= prev != 0;
            virgin[id] = prev | bits;
        }

        uint32_t pm = maxc[id];
        gain += pm && (double)c >= (double)pm * factor;
        if (c > pm)
            maxc[id] = c;
    }

    stats[ST_TRANSITIONS] = trans;
    stats[ST_OLD_MOVED] = moved;
    stats[ST_GAIN] = gain;
    return nc;
}

/* fs_live_fold's bound arrays (native_scan.LiveScan); rebound on any swap. */
struct fold_state {
    uint32_t *ids, *counts;       /* gather scratch, >= n entries */
    uint32_t *cand_ids;           /* separate from ids: fold reads ids */
    uint8_t *cand_bits;
    uint64_t *stats;              /* ST_FIELDS words */
    const uint8_t *bucket;
    uint8_t *virgin;
    long vsize;
    uint32_t *maxc;
    long msize;
    double factor;
};

/*
 * Gather the live entries (table walk, or the touched bitmap when words is
 * non-NULL), then fold them. stats[ST_LIVE] = live count, written even when
 * the fold refuses (-1): the caller grows its arrays and refolds the gather.
 */
long fs_live_fold(const struct fold_state *st, const uint64_t *table, long n, uint32_t gen,
                  const uint64_t *words, long nwords) {
    long k = words ? fs_live_touched(table, n, gen, words, nwords, st->ids, st->counts)
                   : fs_live(table, n, gen, st->ids, st->counts);
    st->stats[ST_LIVE] = (uint64_t)k;
    return fs_fold(st->ids, st->counts, k, st->virgin, st->vsize, st->maxc, st->msize,
                   st->bucket, st->factor, st->cand_ids, st->cand_bits, st->stats);
}

/* Per-callback counters: emit (index, fired, hit) where fired != 0; zero them. */
long fs_drain_counts(uint64_t *fired, uint64_t *hit, long n, int64_t *idx, int64_t *f_out,
                     int64_t *h_out) {
    long k = 0;
    for (long i = 0; i < n; i++) {
        if (!fired[i])
            continue;
        idx[k] = i;
        f_out[k] = (int64_t)fired[i];
        h_out[k++] = (int64_t)hit[i];
        fired[i] = hit[i] = 0;
    }
    return k;
}

/* Mirrors cmp_shm._SITE: {pc u64, fired u64, hit u64, id u32, pad u32}. */
struct site {
    uint64_t pc, fired, hit;
    uint32_t id, pad;
};

/* Site table: emit (slot, fired, hit) where fired != 0; zero counters, keep keys. */
long fs_drain_sites(struct site *sites, long n, int64_t *slots, int64_t *f_out, int64_t *h_out) {
    long k = 0;
    for (long i = 0; i < n; i++) {
        if (!sites[i].fired)
            continue;
        slots[k] = i;
        f_out[k] = (int64_t)sites[i].fired;
        h_out[k++] = (int64_t)sites[i].hit;
        sites[i].fired = sites[i].hit = 0;
    }
    return k;
}

/*
 * CrashMITracker state (analyzer_crash_eta.py); bound once per array swap.
 * total/crash are (rows, 256) uint32 histograms, the rest one per row.
 */
struct mi_state {
    uint32_t *total, *crash;
    uint64_t *pos_counts, *crash_rows;
    double *s_total, *s_crash, *s_clean;
    const double *step; /* f(k + 1) - f(k), f(k) = k log2 k */
    long step_size;
};

/* f(k + 1) - f(k): table below step_size, else the formula (0 log 0 = 0). */
static inline double mi_step(const struct mi_state *st, uint32_t k) {
    if (k < (uint64_t)st->step_size)
        return st->step[k];
    double kf = (double)k;
    return (kf + 1.0) * log2(kf + 1.0) - kf * log2(kf);
}

/*
 * One exec: for each position p < n with byte v, cell = p * 256 + v.
 * Adds the f-step of the cell's old count to the row sums, then counts it.
 * Positions are distinct, so each cell is touched once. Mirrors
 * CrashMITracker._bump_sums plus the position count.
 */
long fs_mi_bump(const uint8_t *v, long n, long is_crash, const struct mi_state *st) {
    uint32_t *total = st->total, *crash = st->crash;

    /* Ifs up: one loop per outcome. */
    if (is_crash) {
        for (long p = 0; p < n; p++) {
            long cell = p * 256 + v[p];
            uint32_t c = crash[cell];
            st->s_total[p] += mi_step(st, total[cell]);
            st->s_crash[p] += mi_step(st, c);
            st->crash_rows[p]++;
            crash[cell] = c + 1;
            total[cell]++;
            st->pos_counts[p]++;
        }
        return n;
    }

    for (long p = 0; p < n; p++) {
        long cell = p * 256 + v[p];
        uint32_t t = total[cell];
        st->s_total[p] += mi_step(st, t);
        st->s_clean[p] += mi_step(st, t - crash[cell]);
        total[cell] = t + 1;
        st->pos_counts[p]++;
    }
    return n;
}

/*
 * Gotoh affine-gap DP, row by row. Mirrors core/local_align.py: the scores,
 * the traceback bits and every tie-break of _fill_numpy.
 *
 *   ptr   (n + 1) x (m + 1) traceback bytes; the caller sets row 0 and column 0
 *   rows  2 * (m + 1) int32 scratch: H of the last row, then F
 *   out   best score, its row, its column (local: first row, then first column)
 *
 *   F[j] = max(F'[j] + EXTEND, H'[j] + OPEN)       ' = row above
 *   E[j] = max(E[j-1] + EXTEND, H0[j-1] + OPEN)    H0 = max(diagonal, F, floor)
 *   H[j] = max(H0[j], E[j])
 */
enum { G_MATCH = 2, G_MISMATCH = -3, G_OPEN = -5, G_EXTEND = -1, G_NEG = -(1 << 30) };
enum { G_ZERO, G_DIAG, G_GAP_E, G_GAP_F, G_E_EXT = 4, G_F_EXT = 8 };

static inline int32_t max32(int32_t a, int32_t b) { return a > b ? a : b; }

/* `global` is a constant at both call sites, so each mode gets its own loop. */
static inline __attribute__((always_inline)) void gotoh(
    const uint8_t *a, long n, const uint8_t *b, long m, const int global,
    uint8_t *ptr, int32_t *rows, int64_t *out) {
    int32_t *h = rows, *f = rows + m + 1;
    int32_t best = 0;
    long best_i = 0, best_j = 0;

    h[0] = 0;
    for (long j = 1; j <= m; j++) {
        h[j] = global ? G_OPEN + (int32_t)(j - 1) * G_EXTEND : 0;
        f[j] = G_NEG;
    }

    for (long i = 1; i <= n; i++) {
        uint8_t *row = ptr + i * (m + 1), c = a[i - 1];
        int32_t up_left = h[0];
        h[0] = global ? G_OPEN + (int32_t)(i - 1) * G_EXTEND : 0;
        int32_t h0_left = h[0], h_left = h[0], e = G_NEG;

        for (long j = 1; j <= m; j++) {
            int32_t f_ext = f[j] + G_EXTEND, f_open = h[j] + G_OPEN;
            int32_t fj = max32(f_ext, f_open);
            int32_t diag = up_left + (c == b[j - 1] ? G_MATCH : G_MISMATCH);
            int32_t h0 = max32(diag, fj);
            if (!global)
                h0 = max32(h0, 0);

            /* E's extend bit compares against H; the first column never extends. */
            uint8_t e_bit = j > 1 && e + G_EXTEND > h_left + G_OPEN ? G_E_EXT : 0;
            e = max32(e + G_EXTEND, h0_left + G_OPEN);

            uint8_t src = diag >= fj ? G_DIAG : G_GAP_F;
            if (!global && h0 == 0)
                src = G_ZERO;
            if (e > h0)
                src = G_GAP_E;
            row[j] = src | e_bit | (f_ext > f_open ? G_F_EXT : 0);

            up_left = h[j];
            f[j] = fj;
            h0_left = h0;
            h[j] = h_left = max32(h0, e);
            if (!global && h_left > best) {
                best = h_left;
                best_i = i;
                best_j = j;
            }
        }
    }

    out[0] = global ? h[m] : best;
    out[1] = global ? n : best_i;
    out[2] = global ? m : best_j;
}

long fs_gotoh(const uint8_t *a, long n, const uint8_t *b, long m, long global, uint8_t *ptr,
              int32_t *rows, int64_t *out) {
    if (global)
        gotoh(a, n, b, m, 1, ptr, rows, out);
    else
        gotoh(a, n, b, m, 0, ptr, rows, out);
    return n;
}

/*
 * S+ tree lower_bound (curiouscoding.nl/posts/static-search-tree), x86 AVX2.
 *
 *   tree = [root level | ... | last internal level | leaf]   (64-byte aligned)
 *   off[l] = start of level l in int64s; off[h] = leaf.
 *
 * Leaf = the sorted keys padded to SP_B with INT64_MAX. Internal node k of a
 * level holds the first key of children 1..8 (child 0 needs none); its
 * children are nodes 9k..9k+8 of the next level. Per node: count keys < q
 * (two cmpgt + movemask + popcount), child = 9k + count. Fixed depth, no
 * data-dependent branch; the answer is leaf_node * 8 + count, because leaves
 * are contiguous: "all 8 below q" lands on the next leaf's first slot.
 *
 * SP_LANES queries walk in lockstep so their cache misses overlap.
 * fs_splus_ok() gates the call: 0 off x86 or without AVX2/POPCNT.
 */
#define SP_B 8
#define SP_LANES 16

#if defined(__x86_64__)
#include <immintrin.h>

#define SP_TARGET __attribute__((target("avx2,popcnt")))

SP_TARGET static inline long sp_count(const int64_t *node, __m256i x) {
    __m256i lo = _mm256_load_si256((const __m256i *)node);
    __m256i hi = _mm256_load_si256((const __m256i *)(node + 4));
    int m = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(x, lo)))
          | _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(x, hi))) << 4;
    return __builtin_popcount(m);
}

/* One query, for the tail that does not fill a lockstep batch. */
SP_TARGET static long sp_one(const int64_t *tree, const int64_t *off, long h, int64_t q) {
    __m256i x = _mm256_set1_epi64x(q);
    long k = 0;
    for (long l = 0; l < h; l++)
        k = k * (SP_B + 1) + sp_count(tree + off[l] + k * SP_B, x);
    return k * SP_B + sp_count(tree + off[h] + k * SP_B, x);
}

SP_TARGET long fs_splus_lb(const int64_t *tree, const int64_t *off, long h,
                           const int64_t *q, long m, int64_t *out) {
    const int64_t *leaf = tree + off[h];
    long j = 0;

    for (; j + SP_LANES <= m; j += SP_LANES) {
        long k[SP_LANES];
        __m256i x[SP_LANES];
        for (int i = 0; i < SP_LANES; i++) {
            k[i] = 0;
            x[i] = _mm256_set1_epi64x(q[j + i]);
        }

        /* One level for every lane, then prefetch each lane's next node. */
        for (long l = 0; l < h; l++) {
            const int64_t *level = tree + off[l], *next = tree + off[l + 1];
            for (int i = 0; i < SP_LANES; i++) {
                k[i] = k[i] * (SP_B + 1) + sp_count(level + k[i] * SP_B, x[i]);
                __builtin_prefetch(next + k[i] * SP_B);
            }
        }

        for (int i = 0; i < SP_LANES; i++)
            out[j + i] = k[i] * SP_B + sp_count(leaf + k[i] * SP_B, x[i]);
    }

    for (; j < m; j++)
        out[j] = sp_one(tree, off, h, q[j]);
    return m;
}

long fs_splus_ok(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt");
}

#else

long fs_splus_lb(const int64_t *tree, const int64_t *off, long h,
                 const int64_t *q, long m, int64_t *out) {
    (void)tree, (void)off, (void)h, (void)q, (void)m, (void)out;
    return -1;
}

long fs_splus_ok(void) { return 0; }

#endif

/*
 * fs_cfg: basic blocks of many x86-64 functions in one call (startup, not
 * per exec). Mirrors core/elf.py:_decode_x86_64 + core/cfg.py byte for byte,
 * gaps included; tests/test_native_cfg.py holds the two together.
 *
 *   code --decode--> insns --leaders--> blocks --> starts/ends, edges, calls
 */
enum { K_FALL, K_JCC, K_JMP, K_CALL, K_RET };

#define NO_TARGET INT64_MIN
#define CFG_NOMEM (-1)
#define INSN_OVERRUN 8 /* a cut instruction can end past the code */

struct cfg_in {
    const uint8_t *elf;
    const int64_t *off, *size, *va; /* per function */
    long n_funcs, max_size, max_insns;
};

struct cfg_out {
    int64_t *starts, *ends;     /* cap */
    int64_t *edge_u, *edge_v;   /* 2 * cap */
    int64_t *call_u, *call_to;  /* cap */
    int64_t *n_blocks;          /* per function */
    long cap, blocks, edges, calls;
};

struct insn {
    int64_t target; /* offset from the function start, or NO_TARGET */
    uint32_t at, end;
    uint8_t kind;
};

static inline long imm(long pc, long n, int width) {
    return pc + width <= n ? pc + width : pc;
}

/* ModR/M + SIB + displacement; 0 at the end of the code. */
static int modrm(const uint8_t *t, long n, long *pc, int *ext) {
    if (*pc >= n)
        return 0;
    uint8_t m = t[(*pc)++];
    int mod = m >> 6, base = m & 7;
    *ext = (m >> 3) & 7;
    if (mod != 3 && base == 4 && *pc < n)
        base = t[(*pc)++] & 7;
    if (mod == 1)
        *pc = imm(*pc, n, 1);
    else if (mod == 2 || (mod == 0 && base == 5))
        *pc = imm(*pc, n, 4);
    return 1;
}

/* Relative branch; a cut displacement reads as 0. */
static long rel(const uint8_t *t, long n, long pc, int width, int kind, struct insn *in) {
    int64_t disp = 0;
    if (pc + width <= n) {
        if (width == 1)
            disp = (int8_t)t[pc];
        else
            disp = (int32_t)((uint32_t)t[pc] | (uint32_t)t[pc + 1] << 8 |
                             (uint32_t)t[pc + 2] << 16 | (uint32_t)t[pc + 3] << 24);
        pc += width;
    }
    in->kind = (uint8_t)kind;
    in->target = pc + disp;
    return pc;
}

/* Operand bytes of one opcode; returns the new pc. */
static long operands(const uint8_t *t, long n, long pc, uint8_t op, int rex_w, struct insn *in) {
    int ext = 0;
    switch (op) {
    case 0xB8: case 0xB9: case 0xBA: case 0xBB:
    case 0xBC: case 0xBD: case 0xBE: case 0xBF:
        return imm(pc, n, rex_w ? 8 : 4);
    case 0xC3: case 0xCB:
        in->kind = K_RET;
        return pc;
    case 0xEB:
        return rel(t, n, pc, 1, K_JMP, in);
    case 0xE9:
        return rel(t, n, pc, 4, K_JMP, in);
    case 0xE8:
        return rel(t, n, pc, 4, K_CALL, in);
    case 0x70: case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: case 0x77:
    case 0x78: case 0x79: case 0x7A: case 0x7B: case 0x7C: case 0x7D: case 0x7E: case 0x7F:
        return rel(t, n, pc, 1, K_JCC, in);
    case 0xCD:
        return imm(pc, n, 1);
    case 0x05: case 0x0D: case 0x25: case 0x2D: case 0xA9:
        return imm(pc, n, 4);
    case 0x0F:
        if (pc >= n)
            return pc;
        op = t[pc++];
        if (op >= 0x80 && op <= 0x8F)
            return rel(t, n, pc, 4, K_JCC, in);
        if (op == 0x1E || op == 0x1F || op == 0xB1)
            modrm(t, n, &pc, &ext);
        return pc;
    case 0xF6: case 0xF7:
        if (!modrm(t, n, &pc, &ext) || ext != 0)
            return pc;
        return op == 0xF7 ? imm(pc, n, 4) : pc + 1; /* imm8 is not bounds-checked there */
    case 0x81: case 0xC7:
        return modrm(t, n, &pc, &ext) ? imm(pc, n, 4) : pc;
    case 0x83:
        return modrm(t, n, &pc, &ext) ? imm(pc, n, 1) : pc;
    case 0x01: case 0x03: case 0x09: case 0x0B: case 0x21: case 0x23: case 0x29: case 0x2B:
    case 0x31: case 0x33: case 0x39: case 0x3B: case 0x85: case 0x89: case 0x8B: case 0x8D:
        modrm(t, n, &pc, &ext);
        return pc;
    case 0xFF:
        if (modrm(t, n, &pc, &ext) && (ext == 2 || ext == 4))
            in->kind = ext == 2 ? K_CALL : K_JMP;
        return pc;
    default:
        return pc;
    }
}

/* cfg.py:_scan_fixups: ret imm16 and loop/jcxz, which the decoder skips. */
static void fixup(const uint8_t *t, long n, long at, struct insn *in) {
    uint8_t b = t[at];
    if (b == 0xC2 || b == 0xCA) {
        in->kind = K_RET;
        in->end = (uint32_t)at + 3;
    } else if (b >= 0xE0 && b <= 0xE3) {
        in->kind = K_JCC;
        in->end = (uint32_t)at + 2;
        in->target = at + 1 < n ? at + 2 + (int8_t)t[at + 1] : at;
    }
}

/* Decode one function; returns the instruction count. */
static long decode(const uint8_t *t, long n, long max_insns, struct insn *out) {
    long pc = 0, k = 0, skip_until = -1;
    while (pc < n) {
        long at = pc;
        while (pc < n && (t[pc] == 0xF3 || t[pc] == 0xF2 || t[pc] == 0x66 || t[pc] == 0x67))
            pc++;
        int rex_w = 0;
        if (pc < n && (t[pc] & 0xF0) == 0x40)
            rex_w = t[pc++] & 0x08;

        struct insn in = {NO_TARGET, (uint32_t)at, (uint32_t)at + 1, K_FALL};
        if (pc < n) {
            uint8_t op = t[pc++];
            pc = operands(t, n, pc, op, rex_w, &in);
            in.end = (uint32_t)pc;
        }
        if (at < skip_until || k >= max_insns)
            continue;
        if (in.end - in.at == 1 && in.kind == K_FALL) {
            fixup(t, n, at, &in);
            if (in.end - in.at > 1)
                skip_until = in.end;
        }
        out[k++] = in;
    }
    return k;
}

static inline void edge(struct cfg_out *o, const uint8_t *is_start, int64_t va, long n, long u,
                        int64_t v) {
    if (v < 0 || v >= n || !is_start[v])
        return;
    o->edge_u[o->edges] = va + u;
    o->edge_v[o->edges++] = va + v;
}

/* Split k instructions into blocks. lead: a block may begin here; is_start: one does. */
static void emit(struct cfg_out *o, const struct insn *in, long k, uint8_t *lead,
                 uint8_t *is_start, int64_t va, long n) {
    memset(lead, 0, (size_t)n + INSN_OVERRUN);
    memset(is_start, 0, (size_t)n + INSN_OVERRUN);
    for (long i = 0; i < k; i++) {
        if (in[i].kind != K_FALL)
            lead[in[i].end] = 1;
        if ((in[i].kind == K_JCC || in[i].kind == K_JMP) && in[i].target >= 0 && in[i].target < n)
            lead[in[i].target] = 1;
    }

    /* Starts before edges: a successor counts only when a block begins there. */
    for (long i = 0; i < k; i++)
        is_start[in[i].at] = i == 0 || lead[in[i].at];

    long start = 0;
    for (long i = 0; i < k; i++) {
        const struct insn *x = &in[i];
        if (is_start[x->at])
            start = x->at;
        if (x->kind == K_CALL && x->target != NO_TARGET) {
            o->call_u[o->calls] = va + start;
            o->call_to[o->calls++] = va + x->target;
        }
        if (i + 1 < k && !is_start[in[i + 1].at])
            continue;

        o->starts[o->blocks] = va + start;
        o->ends[o->blocks++] = va + x->end;
        if (x->kind == K_JCC || x->kind == K_JMP)
            edge(o, is_start, va, n, start, x->target);
        if (x->kind != K_JMP && x->kind != K_RET)
            edge(o, is_start, va, n, start, x->end);
    }
}

/* Functions [first, n_funcs) until the buffers may overflow; returns the next
 * undone function, or CFG_NOMEM. cap >= max_size guarantees progress. */
long fs_cfg(const struct cfg_in *in, long first, struct cfg_out *o) {
    struct insn *insns = malloc(((size_t)in->max_size + 1) * sizeof *insns);
    size_t map = (size_t)in->max_size + INSN_OVERRUN;
    uint8_t *marks = malloc(2 * map);
    long f = first;
    o->blocks = o->edges = o->calls = 0;
    if (!insns || !marks)
        f = CFG_NOMEM;

    for (; f >= 0 && f < in->n_funcs; f++) {
        long k = decode(in->elf + in->off[f], in->size[f], in->max_insns, insns);
        if (o->blocks + k > o->cap || o->calls + k > o->cap)
            break;
        long before = o->blocks;
        emit(o, insns, k, marks, marks + map, in->va[f], in->size[f]);
        o->n_blocks[f] = o->blocks - before;
    }
    free(insns);
    free(marks);
    return f;
}
