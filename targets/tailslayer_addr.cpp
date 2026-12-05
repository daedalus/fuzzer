/* Fuzz target for tailslayer's address math (HedgedReader, N=2) with oracles.
 *
 * Complements tailslayer_read.cpp (which drives the real read path): this one
 * never starts worker threads and never needs a hugetlb page, so it runs fast
 * in-process and checks the replica address arithmetic directly.
 * Findings: docs/FINDINGS/tailslayer/tailslayer.md
 *
 * Input: [T-sel][channel_bit][channel_offset u16 LE][num_channels][n_inserts]
 *        [8-byte probe indices ...]
 * Oracles (abort on violation): every replica address is inside the 1 GiB
 * mapping and aligned; distinct (replica,index) pairs never alias; inserted
 * values read back from every replica.
 *
 * Build (tools/build_targets.sh does this; TAILSLAYER_DIR or vendor/tailslayer).
 * The shim cannot be compiled as C++, so this TU is built to an object and the
 * C entry file carries the shim (same discipline as the lz4_read.c wiring):
 *   g++ -O2 -g -fPIC -std=c++17 -I$TAILSLAYER/include -c targets/tailslayer_addr.cpp -o /tmp/ts_addr.o
 *   cc  -O2 -g -shared -fPIC -Wl,-Bsymbolic -include src/fuzzer_tool/adapters/afl_shim.c \
 *       -o targets/tailslayer_addr.so targets/tailslayer_addr_entry.c /tmp/ts_addr.o \
 *       -lstdc++ -lpthread -Wl,--export-dynamic
 * Add -DTS_STRICT (to the g++ line) to skip configs whose channel_offset/sizeof(T) is not a
 * power of two (TS-01), so the campaign can look for other bugs.
 */
#include <iostream>
#include <array>
#include <thread>
#include <atomic>
#include <cstdint>
#include <cassert>
#include <cstring>
#include <vector>
#include <algorithm>
#include <sys/mman.h>
#include <sched.h>
#include <unistd.h>
extern "C" void ts_edge(unsigned int); /* defined in tailslayer_addr_entry.c (shim lives there) */
static void *h_mmap(void*, size_t len, int, int, int, off_t) {
    void *p = mmap(nullptr, len, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE, -1, 0);
    return p;
}
#define mmap(a,l,p,f,fd,o) h_mmap(a,l,p,f,fd,o)
#define mlock(a,l) 0
/* The constructor memsets the 1 GiB page; skip that (pages stay lazy). The
 * header calls std::memset, so the macro lands as std::ts_memset. */
namespace std { inline void *ts_memset(void *p, int v, size_t n) { return n >= (1ULL << 30) ? p : ::memset(p, v, n); } }
#define memset ts_memset
#define private public
#include "tailslayer/hedged_reader.hpp"
#undef private
#undef memset

static inline std::size_t nowait() { return 0; }
template <typename T> static inline void nowork(T) {}

struct Rec { std::uintptr_t addr; int r; std::size_t idx; };

template <typename T>
static int run(const unsigned char *p, size_t n, int ch_off, int ch_bit, size_t nch, unsigned nins) {
    using R = tailslayer::HedgedReader<T, nowait, nowork<T>>;
    if (ch_off % (int)sizeof(T) != 0) { ts_edge(0x3101); return 0; }       // library assert
    if (tailslayer::DEFAULT_NUM_REPLICAS > nch) { ts_edge(0x3102); return 0; } // library assert
#ifdef TS_STRICT
    { size_t e = ch_off / sizeof(T); if (e == 0 || (e & (e-1))) { ts_edge(0x3104); return 0; } }
#endif
    R *rd = new R(ch_off, ch_bit, nch);
    if (!rd->replica_page_) { ts_edge(0x3103); delete rd; return 0; }
    ts_edge(0x3110);
    std::vector<Rec> recs;
    std::size_t cap = rd->capacity();
    auto base = (std::uintptr_t)rd->replica_page_;
    auto check = [&](std::size_t idx, int r) {
        T *a = rd->get_next_logical_index_address(r, idx);
        auto ad = (std::uintptr_t)a;
        if (ad < base || ad + sizeof(T) > base + tailslayer::SUPERPAGE_SIZE) {
            ts_edge(0x3120);
            fprintf(stderr, "ORACLE oob idx=%zu r=%d off=%d T=%zu nch=%zu\n", idx, r, ch_off, sizeof(T), nch);
            abort();
        }
        if (ad % sizeof(T)) { ts_edge(0x3121); fprintf(stderr, "ORACLE misaligned\n"); abort(); }
        recs.push_back({ad, r, idx});
    };
    for (unsigned i = 0; i < nins && rd->size() + 1 < cap; i++) {
        T v = (T)(0x80 + i);
        rd->insert(v);
        for (int r = 0; r < 2; r++) check(i, r);
        ts_edge(0x3130 + (i & 3));
    }
    for (size_t o = 0; o + 8 <= n && recs.size() < 128; o += 8) {
        std::uint64_t x; memcpy(&x, p + o, 8);
        std::size_t idx = cap ? x % cap : 0;
        for (int r = 0; r < 2; r++) check(idx, r);
        ts_edge(0x3140 + (x & 7));
    }
    if (cap) for (int r = 0; r < 2; r++) check(cap - 1, r);
    std::sort(recs.begin(), recs.end(), [](const Rec&a, const Rec&b){ return a.addr < b.addr; });
    for (size_t i = 1; i < recs.size(); i++)
        if (recs[i].addr == recs[i-1].addr && (recs[i].idx != recs[i-1].idx || recs[i].r != recs[i-1].r)) {
            ts_edge(0x3150);
            fprintf(stderr, "ORACLE alias (r%d,i%zu)==(r%d,i%zu) off=%d T=%zu nch=%zu\n",
                    recs[i-1].r, recs[i-1].idx, recs[i].r, recs[i].idx, ch_off, sizeof(T), nch);
            abort();
        }
    // readback of inserted values
    for (unsigned i = 0; i < nins && i < rd->size(); i++)
        for (int r = 0; r < 2; r++)
            if (*rd->get_next_logical_index_address(r, i) != (T)(0x80 + i)) {
                ts_edge(0x3160);
                fprintf(stderr, "ORACLE readback i=%u r=%d off=%d T=%zu\n", i, r, ch_off, sizeof(T));
                abort();
            }
    ts_edge(0x3170);
    delete rd;
    return 0;
}

extern "C" int tailslayer_addr_fuzz(const unsigned char *b, size_t n) {
    ts_edge(0x3000);
    if (n < 6) { ts_edge(0x3001); return 0; }
    int ch_off = b[2] | (b[3] << 8);
    int ch_bit = b[1];
    size_t nch = b[4];
    unsigned nins = b[5] & 0x7f;
    if (ch_off == 0 || nch == 0) { ts_edge(0x3002); return 0; } // div-by-zero in ctor (reported separately)
    const unsigned char *p = b + 6; size_t pn = n - 6;
    switch (b[0] & 3) {
        case 0: return run<uint8_t>(p, pn, ch_off, ch_bit, nch, nins);
        case 1: return run<uint16_t>(p, pn, ch_off, ch_bit, nch, nins);
        case 2: return run<uint32_t>(p, pn, ch_off, ch_bit, nch, nins);
        default: return run<uint64_t>(p, pn, ch_off, ch_bit, nch, nins);
    }
}
