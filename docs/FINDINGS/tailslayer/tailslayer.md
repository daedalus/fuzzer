# Tailslayer Fuzzing Findings

---

## Target

[tailslayer](https://github.com/LaurieWired/tailslayer) at `c38e2b2` ("Fix non-x86 compilation for lib + example") — header-only C++ library that replicates data across DRAM channels and issues hedged reads to cut refresh-stall tail latency. Only `include/tailslayer/hedged_reader.hpp` (221 lines) is the library; `discovery/` holds benchmarks.

| Library / Component | Version |
|---------------------|---------|
| tailslayer | c38e2b2 (main, 2026-12-04) |
| Fuzzer | daedalus/fuzzer master 0ecfaaed |
| Compiler | Ubuntu clang 18.1.3 |

---

## Fuzz Target(s)

`targets/tailslayer_addr.cpp` + `targets/tailslayer_addr_entry.c` — in-process target over `HedgedReader<T, wait, work>` (N=2) that checks the replica address math. It complements the existing `targets/tailslayer_read.cpp` (which drives the real read path) and is built by `tools/build_targets.sh` as `tailslayer_addr<_noasan|_asan>.so` when `vendor/tailslayer` or `TAILSLAYER_DIR` is present.

| Target | Attack Surface | Input Format |
|--------|---------------|--------------|
| `tailslayer_addr.so` (`fuzz_shm_run`) | constructor parameters, `insert()`, `get_next_logical_index_address()` | `[T-sel][channel_bit][channel_offset u16][num_channels][n_inserts][8-byte probe indices...]` |
| `tailslayer_addr_strict.so` (manual build, `-DTS_STRICT`) | same, but skips configs whose `channel_offset/sizeof(T)` is not a power of two | same |

**Harness adaptations** (the library cannot run unmodified under a fuzzer): `mmap` is redirected to a lazy anonymous `MAP_NORESERVE` mapping (no 1 GiB hugetlb page), the 1 GiB `memset` and `mlock` are neutralised by macros (the upstream header is used unmodified), `private` is made `public` to reach the address function, and threads (`start_workers`) are not started. The library's two `assert`s are mirrored as early returns, and `channel_offset==0` / `num_channels==0` are skipped (constructor SIGFPE, reported as TS-02).

**Oracles** (abort on violation): (1) every replica address lies inside `[page, page+SUPERPAGE_SIZE)`, (2) is aligned to `sizeof(T)`, (3) distinct `(replica, index)` pairs never alias, (4) values written by `insert` read back from every replica. Probes include random indices below `capacity()` and `capacity()-1`.

**Compilation flags**: `g++ -O2 -std=c++17 -fPIC -c` for the C++ target (the shim cannot be compiled as C++), then the C entry file with `-include afl_shim.c -shared -fPIC -Wl,-Bsymbolic`, linked with `-lstdc++ -lpthread`. The campaigns below used clang 18 for both steps at `-O1`/`-O2`. No sanitizer, no trace-cmp; coverage is hand-placed `__afl_map_edge` landmarks, so edge counts are low (~130 edges).

---

## Fuzzing Configuration

- **Engine**: `fuzzer-tool fuzz ... --inprocess-direct --lightweight -m 256`
- **Coverage**: AFL SHM bitmap via manual landmarks (shim reports "call-context looks collapsed", expected for a single-function harness)
- **Inputs generated**: 6 hand-made seeds (one per T width and offset), then mutation
- **Iterations / Duration**: run 1 = 200,000 execs, ~2,300 eps; run 2 (strict) = 150,000 execs, ~1,450 eps. Run 2 reused run 1's grown corpus (792 seeds)

---

## Results

| Metric | Value |
|--------|-------|
| Total crashes discovered | 16,333 (unique signatures: 10) in run 1; 0 in strict run 2 |
| Crash input size | 6 bytes minimized (original 8 B) |
| Crash input type | constructor parameters |
| Trigger | `HedgedReader` constructed with `channel_offset/sizeof(T)` not a power of two, then `insert()` / address calculation |
| Crash type | oracle abort (OOB address), SIGSEGV on `insert` |
| Severity | **LOW–MEDIUM** (API misuse that is never validated; memory corruption when it happens) |
| Exploitability | Local; needs attacker control of the constructor's `channel_offset` |

All 10 signatures are one root cause (TS-01). TS-02 and TS-03 were found by manual follow-up after the campaign, not by the fuzzer, because the harness excludes those inputs.

| ID | Title | Found by | Signal |
|----|-------|----------|--------|
| TS-01 | Non-power-of-two chunk size breaks mask/shift address math | fuzzer (16,333 hits) | oracle abort / SIGSEGV |
| TS-02 | `channel_offset == 0` divides by zero in the constructor | manual, from code review of the skipped input | SIGFPE |
| TS-03 | Hugetlb `mmap` failure is ignored; `insert()` dereferences null | manual | SIGSEGV |

---

## Bug TS-01: Non-power-of-two `channel_offset/sizeof(T)` corrupts address calculation

**File**: `include/tailslayer/hedged_reader.hpp:90-100, 178-185`
**Severity**: MEDIUM — out-of-bounds write on `insert()`, replica aliasing, capacity overstated
**Root cause**: the constructor derives `chunk_mask_ = e - 1` and `chunk_shift_ = ctz(e)` from `e = channel_offset/sizeof(T)`, which are only consistent when `e` is a power of two; the only checks are `channel_offset % sizeof(T) == 0` and `N <= num_channels`.
**Discovered by**: fuzzer-tool, `--inprocess-direct`, oracle abort in harness

### Description

```cpp
std::size_t elements_per_chunk = channel_offset_ / sizeof(T);
chunk_mask_  = elements_per_chunk - 1;                  // valid only for powers of two
chunk_shift_ = __builtin_ctzll(elements_per_chunk);     // log2 only for powers of two
...
capacity_ = max_strides * elements_per_chunk;           // assumes chunk_idx = idx / e
...
std::size_t chunk_idx = logical_index >> chunk_shift_;
std::size_t offset_in_chunk = logical_index & chunk_mask_;
std::size_t element_offset = (chunk_idx * stride_in_elements_) + offset_in_chunk;
```

With `e` odd, `chunk_shift_ = 0`, so every logical index lands in its own chunk and advances a whole stride (`num_channels * channel_offset` bytes). `capacity_` still claims `max_strides * e` elements. For the minimized input (`T=uint8_t`, `channel_offset=16705`, `num_channels=65`): stride = 1,085,825 B, 988 strides fit in 1 GiB, but `capacity()` reports 16,504,540. Any index >= ~988 is outside the mapping. With `e` even but not a power of two (e.g. 192) the mask has holes and indices alias or skip slots.

### Trigger Chain

1. **Construction** — caller passes `channel_offset` (any multiple of `sizeof(T)`) and `num_channels >= 2`. Both asserts pass.
2. **Derived constants** — `chunk_shift_`/`chunk_mask_` computed from a non-power-of-two `e`; `capacity_` overstated.
3. **Use** — `insert()` writes through `get_next_logical_index_address()`; an index past the real mapping segfaults, or two logical slots map to the same address.

### Crash Input

Minimized by `fuzzer-tool tmin` (8 -> 6 bytes); recreate with `python3 -c "open('min.bin','wb').write(bytes.fromhex('a44141414141'))"`:

```
00000000  a4 41 41 41 41 41                                 |.AAAAA|
```

- Byte 0: `0xa4` — `& 3 == 0` selects `T = uint8_t`
- Byte 1: `0x41` — `channel_bit` (unused by the library)
- Bytes 2-3: `0x4141` = 16705 — `channel_offset` (odd, so `e = 16705`)
- Byte 4: `0x41` = 65 — `num_channels`
- Byte 5: `0x41 & 0x7f` = 65 — inserts, followed by probe indices up to `capacity()-1`

A 93-byte variant (`T=uint16_t`, `channel_offset=64766`, `num_channels=255`) crashes with a real SIGSEGV during `insert` (shim-less replay exit -11, fault address `0x7ffff8384308` in the sidecar):

```
00000000: fdfc fefc fffc 00fc fce9 efe9 1090 fe25  ...............%
00000010: 5345 025f ffc2 5a02 03f2 f250 97b4 aba0  SE._..Z....P....
00000020: fcfc fdfc fefc fffc 00fc fce9 efe9 988d  ................
00000030: 2c6d d76e aa26 f2d7 d738 fb71 250b eea8  ,m.n.&...8.q%...
00000040: 76f9 fb84 f627 dee3 c259 0000 0000 0000  v....'...Y......
00000050: 0029 0000 0000 0000 002a 5a7b ae         .).......*Z{.
```

### Crash Evidence

```
$ fuzzer-tool replay targets/tailslayer_addr.so min.bin --inprocess-direct
[+] Crash reproduced: signal 6
```

The oracle message (`ORACLE oob idx=16504539 r=0 off=16705 T=1 nch=65`) and the SIGSEGV of the 93-byte input were seen with a shim-less replay driver (an 8-line `main` calling the target function); `fuzzer-tool replay` reports the signal only.

All 10 sidecars: `returncode -6`, `sanitizer ""`, same `target_sha256` (`3efbd81d73d9...`), 23-24 frames, no sanitizer report. Two of the ten carry a fault address (`0x7ffff8384308`, `0x7ffff76407f8`). Params of every saved crash: `elems_per_chunk` not a power of two (offsets 3748, 6912, 13368, 16705, 16804, 32256, 53672, 53940, 59484, 64766).

### Crash Metadata

| Field | Value |
|-------|-------|
| Signal | `SIGABRT` (oracle) / `SIGSEGV` (insert) |
| Fault address / RIP | `0x7ffff8384308` (93-byte case) |
| Execs to find | within the first 200,000 (16,333 total hits) |
| Corpus at find | 322 entries at end of run 1 |
| Target SHA256 | `3efbd81d73d98545...` |

### Exploitability Assessment

| Factor | Assessment |
|--------|-----------|
| Crash determinism | Deterministic |
| Trigger depth | Shallow — constructor + one `insert` |
| Preconditions | Caller supplies a non-power-of-two `channel_offset` (the example uses 256, the default) |
| Signal type | SIGSEGV / silent aliasing |
| Memory safety | OOB write to a 1 GiB private mapping's neighbors; aliased replicas defeat hedging |
| Reach | Any code that forwards a user-controlled offset to the constructor; default config unaffected |
| Severity | **MEDIUM** — misuse is easy, silent, and unchecked, but default parameters are safe |

### Suggested Fix

Validate in the constructor with an exception (asserts vanish under `NDEBUG`):

```diff
-        assert(channel_offset_ % sizeof(T) == 0 && "Channel offset must be a multiple of sizeof(T)");
-        assert(N <= num_channels_ && "Can't have more replicas than memory channels");
+        if (channel_offset_ <= 0 || num_channels_ == 0 || N > num_channels_ ||
+            channel_offset_ % sizeof(T) != 0)
+            throw std::invalid_argument("tailslayer: invalid channel offset / channel count");
+        std::size_t e = channel_offset_ / sizeof(T);
+        if (e & (e - 1))
+            throw std::invalid_argument("tailslayer: channel_offset/sizeof(T) must be a power of two");
```

**Why this fix is correct:**

- It restores the invariant the mask/shift arithmetic needs.
- The strict campaign (power-of-two only, 150,000 execs) found 0 crashes, so no other violation was seen with valid configs.
- It also covers TS-02.

**Alternative approaches**:

| Approach | Pros | Cons |
|----------|------|------|
| Keep `assert`, add power-of-two assert | zero overhead | disappears under `NDEBUG`; silent corruption in release |
| Replace mask/shift with `/` and `%` | any offset works | adds a division to the hot path the library exists to keep short |
| Round `channel_offset` up to a power of two | no exception | silently changes the channel layout the user asked for |

### Regression Test

```cpp
/* Trigger: channel_offset/sizeof(T) is not a power of two. */
using R = tailslayer::HedgedReader<uint8_t, w, k>;
/* Expect after fix: construction throws std::invalid_argument. */
EXPECT_THROW(R(16705, 8, 65), std::invalid_argument);
EXPECT_THROW(R(192, 8, 2), std::invalid_argument);
```

### Upstream Status

Not reported upstream at the time of discovery.

**To report**: verify against current `main` (done at `c38e2b2`), open an issue at https://github.com/LaurieWired/tailslayer/issues with the 6-byte input, the parameters above, and the regression test.

---

## Bug TS-02: `channel_offset == 0` divides by zero in the constructor

**File**: `include/tailslayer/hedged_reader.hpp:97-99`
**Severity**: LOW — SIGFPE on a degenerate configuration
**Root cause**: `stride_bytes = num_channels * channel_offset` is 0, then `SUPERPAGE_SIZE / stride_bytes`; the assert `0 % sizeof(T) == 0` passes. `num_channels == 0` hits the same division.
**Discovered by**: code review while writing the harness; the harness skips these inputs

### Crash Evidence

```cpp
#include "tailslayer/hedged_reader.hpp"
static size_t w(){return 0;} static void k(uint8_t){}
int main(int c,char**){ tailslayer::HedgedReader<uint8_t,w,k> r(c==1?0:256, 8, 2); return 0; }
```

```
$ g++ -std=c++17 -I tailslayer/include ts02.cpp -o ts02 -lpthread
$ ./ts02          # channel_offset = 0
Floating point exception    # exit 136
$ ./ts02 x        # offset 256 baseline
exit 0
```

### Suggested Fix

Same constructor validation as TS-01 (`channel_offset_ <= 0 || num_channels_ == 0` rejected).

### Regression Test

```cpp
EXPECT_THROW((tailslayer::HedgedReader<uint8_t, w, k>(0, 8, 2)), std::invalid_argument);
```

---

## Bug TS-03: Failed hugepage `mmap` is ignored; `insert()` dereferences null

**File**: `include/tailslayer/hedged_reader.hpp:102, 197-205, 109-120`
**Severity**: MEDIUM — crash on any machine without a free 1 GiB hugepage, which is the default
**Root cause**: `setup_memory()` returns `false` and nulls `replica_page_` on failure, but the constructor discards the result; `replicas_[i]` stay null and `insert()` writes `nullptr + offset`.
**Discovered by**: manual; seen as the `mmap 1GB hugepage (replicas): Cannot allocate memory` message in the sandbox

### Crash Evidence

```cpp
#include "tailslayer/hedged_reader.hpp"
static size_t w(){return 0;} static void k(uint8_t){}
int main(){ tailslayer::HedgedReader<uint8_t,w,k> r; r.insert(1); return 0; }
```

```
$ g++ -std=c++17 -I tailslayer/include ts03.cpp -o ts03 -lpthread && ./ts03
mmap 1GB hugepage (replicas): Cannot allocate memory
Segmentation fault          # exit 139
```

The fuzzer never reaches this: the harness replaces `mmap` so the allocation always succeeds.

### Suggested Fix

```diff
-        setup_memory();
+        if (!setup_memory())
+            throw std::runtime_error("tailslayer: failed to map 1 GiB hugepage");
```

Alternatively expose `bool ok() const` and make `insert`/`start_workers` no-ops when false.

### Regression Test

Run the `ts03` program above on a host with `vm.nr_hugepages_1G == 0`; expect an exception, not SIGSEGV.

---

## Limitations

- Only the address math is fuzzed. `start_workers`, thread pinning (`CORE_MEAS_*` are hard-coded cores 11, 12, 14 and `pin_to_core` is unchecked), and the actual hedged-read timing are not exercised.
- The target uses a non-hugetlb mapping, so TS-03 and any hugetlb-specific behavior are only reproduced by hand.
- `N` is fixed to 2 and `T` to the four unsigned widths.
- Coverage is manual landmarks only (~130 edges); the plateau at 2.03 -> 0.00 edges/kexec after 10,000 execs reflects the harness, not exhaustive coverage of the header.
- The shim warned that call-context looks collapsed; ignore for a one-call-site harness.
- No ASAN/UBSAN run of the fuzz campaign. The ASAN replay of the 6-byte input aborted on the oracle before any sanitizer report.

---

## See Also

- **[gstreamer findings](../gstreamer/)** — another target added by a hand-written harness.
- `targets/tailslayer_read.cpp` — the existing tailslayer target (real read path, optional hugepage).
