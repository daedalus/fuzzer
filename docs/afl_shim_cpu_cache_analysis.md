# Does `afl_shim.c` benefit from "Exploring CPU Caches"?

**Analyzed:** `src/fuzzer_tool/adapters/afl_shim.c` (9,958 lines) of [daedalus/fuzzer](https://github.com/daedalus/fuzzer), clone at commit `9966a31f71b45b9945762ebff92f61e5852cd830` (2026-12-28), against David Álvarez Rosa's post ["Exploring CPU Caches"](https://david.alvarezrosa.com/posts/exploring-cpu-caches/).

**Supporting repo evidence read:** `docs/afl_shim_hotpath_analysis.md`, `docs/DEEP_DIVE.md` (§Performance, probe sections), `docs/handover/handover_funnel_elastic_hashing_2026-11-05.md`, `src/fuzzer_tool/adapters/shm.py`, `src/fuzzer_tool/core/edge_tracker.py`, `src/fuzzer_tool/core/elf.py`.

---

## 1. Verdict

**Yes, but the benefit is almost entirely conceptual and methodological. The shim has already independently derived, applied, and — critically — *measured* every lesson the post teaches, usually to a depth beyond the post itself.** Several of the post's "obvious" prescriptions (exploit line granularity, vectorize across the line, align to the line) were benchmarked in this codebase and **rejected** because the fuzzer's real workload (hot edge streams) inverts the assumptions of generic streaming benchmarks.

What remains actionable from the post is small and specific:

1. Use the post's **latency staircase as a cost model for map sizing** (§5.1) — the sizing logic today is load-factor-driven and host-blind.
2. Kill the **touched-bitmap clear**, the last whole-structure sweep on the per-exec path (§5.2).
3. **Align the edge table to a 64-byte boundary** — measured noise for single-threaded targets, but a latent false-sharing edge for multithreaded ones (§5.3).
4. Adopt the post's **staircase microbenchmark as a host-calibration tool** (§5.4).

Sections 3–4 show where the post's model already matches the code (with the shim's own numbers cross-walking onto the post's latency table). Section 6 lists what the post does *not* cover — which is where the shim's real remaining costs actually live.

---

## 2. What the post provides

Three concepts, measured on a Zen 4 host (Ryzen 7 PRO 8700GE):

| Concept | Post's measurement |
|---|---|
| **Latency staircase** (L1 → L2 → L3 → DRAM) | L1d 0.79 ns, L2 2.61 ns, L3 9.79 ns, DRAM 107 ns. Sizes: 32 KiB L1d, 1 MiB L2, 16 MiB L3 |
| **Cache-line granularity** (64 B = 16 × u32) | Strided walk over a 64M-element `uint32` array: flat runtime for strides K=1..16 (~38 ms), then falling: K=32 → 25.2 ms, K=64 → 10.4 ms, K=1024 → 2.79 ms. Work within a line is nearly free; cost is per *line touched* |
| **Contiguity beats pointer chasing** | Sorted (prefetcher-hostile) `std::list<uint32_t>` traversal: ~0.54–0.95 ns/node while it fits L1d, ~2.13–4.23 ns (L2), ~8.41–32.6 ns (L3), ~75.7–107 ns (DRAM) |

Two methodological points: defeat the hardware prefetcher when microbenchmarking (randomize access order), and prevent compiler elision (`DoNotOptimize` / `ClobberMemory`). Takeaways quoted: *"Squeezing those last nanos is more about optimizing data access rather than optimizing the computation"* and *"Long live contiguous memory!"*

That is the full content of the post. It does **not** cover associativity, false sharing, prefetching strategy, RFO/write policy, atomics, TLB, or anything about shared memory or fuzzing workloads.

---

## 3. The shim's per-edge hot path, read through the post

One edge fire (`__sanitizer_cov_trace_pc_guard`, `afl_shim.c:2738`) touches, in order:

```
*guard               → cur_loc            (guard array, code-ordered)
frame walk           → caller ctx         (2–3 dependent stack loads)
__afl_prev_loc       → prev               (one hot global)
edge_id = ctx^prev^cur_loc                (ALU)
__afl_gen_word       → generation tag     (SHM offset 4)
home_slot = fib-hash(edge_id)              (ALU, no divide, :2000)
area[pos]            → 8-byte entry load  (SHM table, one line)
area[pos].count += 1 → 4-byte store       (same line)
*__afl_path_hash     → 8-byte store       (SHM offset 8, per edge)
__afl_prev_loc       → store              (same hot global)
```

The table is the post's subject matter in its purest form: an open-addressing hash table of 8-byte `{edge_id, count}` entries (`:378`), in SHM at offset 32, indexed pseudo-randomly by the edge hash — a data-dependent random probe into a region whose **size relative to the cache hierarchy entirely determines the per-edge cost**. Everything else on the path is a handful of hot globals and stack slots that live permanently in L1.

Cross-walk of the shim's own measurements (their hosts) against the post's staircase:

| Shim measurement (from repo docs) | Post's explanation |
|---|---|
| Home-slot hit, hot stream: **2.82 ns/edge** (`docs/DEEP_DIVE.md` §SIMD probe A/B, 2^18 entries) | ≈ one L2-class hit (2.61 ns on the post's Zen 4) + arithmetic. The hit path is *at the memory-latency floor* — there is nothing left to compute-optimize |
| Full path, cache-resident map (8192 entries): **5.99 ns/edge** (`docs/afl_shim_hotpath_analysis.md`) | Two dependent L2-class accesses (entry line + ctx walk) + arithmetic |
| Uniform random stream, 2^18 entries, load 0.77: **20.85 ns/edge**; at 2^19: **16.2 ns/edge** | Cold lines from a table that no longer fits L2 on the measuring host → L3-class latency (9.79 ns) × probe steps. The post's staircase predicts both the tier and the direction of the 2^18→2^19 result |
| "Hot" vs "uniform" split exists at all (4.67 vs 6.09 ns at load 0.13) | Exactly the post's prefetcher/cache-residency axis; the shim's benchmarks implement the post's "defeat the prefetcher" discipline as their *uniform* mode |

The post also explains a design decision the shim made for other reasons: **linear probing** means steps 2–8 after a first miss on a line are nearly free (the post's flat K≤16 region) — 8 entries share one 64-byte line, and the probe walks them contiguously. The rejected odd-step variant (`__AFL_PROBE_MSI`, `:2170`) makes *every* step land on a different line; the code comment says exactly this: "a step gives up the contiguous run … and each extra probe lands on its own cache line."

---

## 4. Where the post's lessons are already institutionalized

This is not a codebase that needs convincing that caches exist. Evidence, per concept:

### 4.1 Contiguity ("Long live contiguous memory!")

- The entire design replaces per-edge pointer chasing with one contiguous 8-byte-entry table and a contiguous probe run. The window is even split into two straight runs once, instead of a per-slot wrap ternary — measured −7% to −11% ns/edge (`:2275`, `docs/DEEP_DIVE.md` §Edge-table probe, 2026-10-14).
- `tools/sim_funnel_probe.py` simulates **cache lines per hit/miss** for the linear probe vs funnel hashing, elastic hashing (arXiv 2501.02305) and a hybrid of line-aligned 8-entry buckets. Result (2026-11-05): linear wins, **1.02–1.10 lines/hit** on ffmpeg-measured weights vs 1.14–1.63 for the hybrid. The post's line-granularity lesson is a *measured simulator output* here, not a heuristic.
- The classic "one 8-byte load" probe step (`:2093`), home slot computed by multiply (no `%`, `:2000`), and the distance probe's `& mask` replacing a 64-bit division (29.7 → 19.3 ns/lookup, `:3905`).

### 4.2 Latency staircase (keep the working set in the cheap tiers)

- **The generation-tag reset is the staircase applied to the reset path**: instead of memsetting the table every exec, the fuzzer bumps a 4-byte generation word; stale entries are filtered by an 8-bit tag stored in each entry's count byte (`:755`). Full wipe only on 256-wrap, ~0.34 µs/exec amortized vs ~2.2 µs saved every exec (`:4029`). Python's `reset_edge_map` mirrors this (`shm.py:1017`).
- **The touched-slot bitmap** (`:733`) makes the Python-side read touched-lines-only; "large maps use the touched scan by default" — the fallback full walk doubles (288 → 528 µs).
- **The ctx cache**: instead of calling `dladdr` (link-map walk, hundreds of ns) per edge, a one-entry `{last_ra → last_ctx}` cache in plain globals serves 91% of consecutive ffmpeg edges (`:1723`); measured −5.5 Ir/edge. The ASLR-mode base cache (`:1607`) is 16,384 × 16 B = 256 KiB — a size chosen by measured EPS plateau (256–1024 slots lose 10–22% EPS; 16384 sits on the plateau, "larger tables only add page-fault cost"). That plateau is the staircase: 256 KiB fits the L2 tier where the misses it avoids stop mattering, and past it nothing improves.
- **Measured nulls, published as nulls** (callgrind cache-sim, D1 48 KiB, LL 2 MiB): map 2^16 vs 2^19 → L2 misses 120k vs 218k ≈ 0.5% of cycles; hot globals packed from 8 cache lines into 3 → misses unchanged (they were L1-resident); hugetlb table pages → null. Remaining misses identified: table entry load, touched-bitmap OR, guard array. This is the post's mindset — measure the data access, not the intuition — carried further than the post does.

### 4.3 Line granularity (and its honest rejection)

- The SIMD probe options (`-D__AFL_PROBE_ISA=1|2`, `:2141`) implement the post's "16 u32s per line" observation as code: SSE2/AVX2 compare 2/4 entries per instruction (a quarter/half of a line), with a scalar first-slot check because hot edges hit their home slot. **Default is scalar** — measured: AVX2 −24% at load 0.77 on uniform streams but **+15–40% on every hot stream**; ledger #230 has the full cutoff matrix. Real targets fire hot loops, so hot numbers decide.
- **Cache-line bucket homes** (`pos & ~7`) were measured and rejected: slower everywhere (12.33 ns at load 0.13 uniform) with *more* drops (0.061% vs 0.044%) — "even with a 64-byte-aligned table, which the real one (offset 32) is not" (`docs/DEEP_DIVE.md`).
- The stepped probe (§3 above) is opt-in only, +11.2% ns/call in the microbenchmark, null in-run.

### 4.4 Microbenchmark methodology

The post's two techniques (defeat the prefetcher; prevent elision) map onto existing discipline: pinned runs, min-of-N, interleaved A/B/**A/A controls** (`docs/AB_LEDGER.md`, Hard Rules 46/58/68 of the repo's `AGENTS.md`), and — most relevant — the repo's own recorded caveat that *"warm microbenchmarks overstate memory-bound code: a 17–20% gain on the coverage-map walk measured 0–1% in-run."* The post would have supplied the vocabulary ("your uniform mode is the prefetcher-defeated staircase; your hot mode is the resident-set measurement"), not the practice.

---

## 5. Where the post still adds value (ranked)

### 5.1 Map sizing has no cache-geometry term — the post's staircase is the missing cost model

Today: `recommended_map_size()` triggers on load factor > 0.7 or any dropped edge (`edge_tracker.py:3476`); `MAP_SIZE_MAX = 524288` entries (`elf.py:2364`), i.e. a **4 MiB** table, chosen for drop rate and uniform-probe cost — not for where 4 MiB sits in the hierarchy of the host it will run on.

On the post's Zen 4: 4 MiB is 4× L2, so every cold/uniform probe edge pays the L3 tier (~9.8 ns) instead of L2 (~2.6 ns); on hosts with smaller last levels it pays DRAM-class (~107 ns) — per the staircase, up to a ~40× difference per cold line touched. The repo's own cache-sim measured this as ~0.5% of cycles *on its Xeon host* — which is the correct answer for that host and the wrong generalization: the tier boundaries move 8× between hosts (post's L2 = 1 MiB vs the sim's LL = 2 MiB; DRAM tier entry differs likewise).

**Recommendation:** derive sizing tiers from the host's actual cache sizes (`/sys/devices/system/cpu/cpu*/cache/index*/size`): keep the load-factor trigger, but document/select map sizes as (a) L2-tier `entries ≤ L2_bytes / 8` when the distinct-edge count fits, (b) L3-tier above it, and never default into the DRAM tier silently. Expected wall-clock effect: small (their own in-run evidence says 0–1%); the value is predictability across hosts and a principled answer to "how big can the map get before it hurts."

### 5.2 The touched-bitmap clear is the last whole-structure sweep on the per-exec path

Every reset clears the entire bitmap: `map_size / 8` bytes — 1 KiB at the default 8192 entries, **64 KiB at 2^19**. This is the measured cause of the "Python reset + touched scan 13.9 → 16.0 µs/exec" regression when `MAP_SIZE_MAX` doubled. It is also the exact anti-pattern the post's section 2 teaches at code level: paying for lines you did not need to touch.

**Recommendation:** the scan already reads every touched word — clear each word as it is consumed in the same pass, and drop the separate reset clear (the clear lives on the Python side, `__afl_map_reset`'s copy has no caller — `shm.py:1036`), so this is a one-sided Python change, no `__AFL_SHM_LAYOUT` bump. Bound on the win: ~2 µs/exec at 2^19 entries — negligible for fat targets, real at high eps on lean ones. Measure with the paired benchmark; land per Hard Rule 59. (The 1-in-256 table wipe, ~4 MiB at 2^19, could use non-temporal stores for the same reason, but at ~1.4 µs/exec amortized it is not worth the code.)

### 5.3 The table is not 64-byte aligned — cheap insurance for multithreaded targets

`SHM_TABLE_OFFSET = 32` (`:629`) with a 32-byte header means the first **64-byte line of the segment holds both the per-edge header stores** (`path_hash`, `edge_count` — written on every edge / every claim) **and entries 0–3**, which are CAS'd under contention (`__afl_slot_claim`, `:2055`). Single-threaded, this is measured noise (a table at offset 28 cost +0.4% against a 14–24% spread, `:616`). Multithreaded, header stores and entry CASes on that one line bounce it between cores for the whole run — textbook false sharing, of the exact kind the post stops short of covering but its line-granularity concept points straight at.

Moving the table to offset 64 also makes the table base line-aligned — a prerequisite the bucket-home experiment explicitly lacked ("which the real one, offset 32, is not"), so future line-granularity experiments would at last run on a fair baseline.

**Recommendation:** pad `SHM_TABLE_OFFSET` to 64. Cost: `__AFL_SHM_LAYOUT` bump (repo Hard Rule 53), `SHM_METADATA_SIZE` sync in `shm.py`, `test_shim_layout.py` update, rebuild targets. Expected single-thread effect: none (say so in the ledger row); the justification is the MT case and experimental hygiene.

### 5.4 Adopt the post's staircase as a host-calibration tool

The repo benchmarks on whatever host it lands on; the post's 30-line strided/list-walk benchmarks would pin *that host's* actual tiers before a campaign. Wire a `staircase` mode into `tools/benchmark.py` (fresh random order per rep — the post's prefetcher-defeating trick, which the repo's uniform mode already embodies). This directly feeds 5.1.

### 5.5 Explicit non-actions (so nobody re-proposes them)

- **Software prefetch is a non-lever**: the home-slot load depends on the edge hash, which depends on the ctx walk — a serial dependency chain with nothing to overlap; probe continuation is contiguous (hardware prefetcher covers it); the guard array is code-ordered. The post doesn't advocate prefetching anyway, and the code's dependency structure confirms it.
- **Keep the scalar probe default, keep MSI off, keep the one-entry ctx cache** — all measured in §4.3; the post's generic reasoning would not overturn ledger rows.

---

## 6. What the post does not cover — and where the shim's costs actually are

The honest answer to "does it benefit" requires saying what the post *cannot* help with, because the measured costs live there:

- **Atomics under threading**: the touched-bitmap atomic `fetch_or` costs **+16–24% per exec** when a second thread exists (`:2008`) — an order of magnitude larger than any line-layout effect measured. The single-threaded fast path (plain OR via `__libc_single_threaded`, −15.6% per exec) is the payoff of *avoiding* the coherence traffic the post never discusses.
- **Instruction count, not just stalls**: the currency of this codebase's optimization record is callgrind Ir/guard-call (182.3 → 84.4, −44% total; `__tls_get_addr` alone 12 Ir/edge in `.so` targets). Several of those wins (leaf guard, fused `__afl_fast` flag, out-of-line claims) are branch/codegen stories, invisible to a cache-only model.
- **Cross-process SHM coherence**: the Python fuzzer reads the table between execs; the first touch of each live line per exec is a cross-core transfer the post's single-process model does not describe. The generation scheme already minimizes this to the touched set.
- **Perspective on scale**: for ffmpeg_read (~41k guard calls/exec at ~9.8 µs of target work per edge) the shim's ~6 ns/edge is ~0.06% of exec time — the repo's own in-run A/B numbers (0–1%) reflect this. The per-edge cache story is decisive in the microbenchmarks and in tight in-process replays (~5% there), and near-irrelevant for target-bound campaigns. Any change motivated by the post must be judged in-run, per the repo's Hard Rule 58 — which the recommendations above respect by stating their expected effect sizes honestly.

---

## 7. Conclusion

`afl_shim.c` is what "Exploring CPU Caches" looks like after it has been internalized, weaponized, and then disciplined by A/B ledgers: a contiguous 8-byte-entry table with a latency-floor hot path (2.82 ns home-hit ≈ one L2 hit), a reset that touches four bytes instead of the table, a working set kept deliberately in the cheap tiers, and cache-line-granularity tricks that were tried, measured, and — where the hot-stream workload disagreed with the textbook — rejected with published numbers.

The post's marginal contribution to this file is a clean external vocabulary and latency table for what the codebase already does, plus four concrete openings: cache-geometry-aware map sizing (§5.1), the touched-bitmap clear folded into the scan (§5.2), 64-byte table alignment as multithreading insurance (§5.3), and the staircase as a host-calibration tool (§5.4). All four are small, bounded, and measurable with the repo's existing harnesses (`tools/shim-micro-benchmark.c`, `tools/benchmark.py paired`, `tools/sim_funnel_probe.py`) — and per this repo's own rules, none should be believed until its row is in `docs/AB_LEDGER.md`.

---

### Appendix: repro pointers (from the repo, unmodified)

```bash
# per-edge microbenchmark used for the ns/edge figures
tools/build-shim-bench.sh
./shim-micro-benchmark full 8192 2000 50000000 7 41000 50 0.0098

# cache lines per hit/miss for probe designs
python tools/sim_funnel_probe.py --mode real ...

# cache-sim of a real replay
valgrind --tool=callgrind --cache-sim=yes ...   # D1 48K, LL 2M config used in the docs
```

*Sources: [Exploring CPU Caches](https://david.alvarezrosa.com/posts/exploring-cpu-caches/) (David Álvarez Rosa), [daedalus/fuzzer](https://github.com/daedalus/fuzzer) at `9966a31`.*
