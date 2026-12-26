# In-Process Fuzzing — Limitations & Design Notes

## Overview

The fuzzer supports in-process execution modes that bypass the default
subprocess-per-iteration model. Each trades off speed, crash isolation, and
coverage support differently. A `.so` target auto-selects direct_lite; an
executable passed with `--inprocess` runs in exec mode instead.

| Mode | Flag | execs/sec | Crash isolation | Coverage |
|------|------|-----------|-----------------|----------|
| direct_lite | none (auto for `.so`) | ~124k (png_read_asan.so) | None; `__afl_guarded_call` escape | Yes* |
| Direct ctypes | `--inprocess-direct` | ~2k–34k | None; `__afl_guarded_call` escape | Yes* |
| Persistent subprocess | `--inprocess` | ~2.9k | Full (fork per call) | Yes* |
| Per-call subprocess | `--inprocess` (fallback) | ~21 | Full | Yes* |

\* For `afl_shim.c` builds (`tools/build_targets.sh`): the target writes edges
straight into the fuzzer's SHM (`__AFL_SHM_ID`). Sancov-only `.so` builds still
get none (see Coverage section below).

---

## Direct ctypes (`--inprocess-direct`)

**How it works:** Loads the target `.so` via `ctypes.CDLL` and calls
`LLVMFuzzerTestOneInput` directly in the fuzzer process. A minimal C shim
provides the undefined `__sanitizer_cov_8bit_counters_init` symbol so the
`.so` can load.

**Speed:** 2,000–34,000 execs/sec depending on target complexity. The
overhead is only the ctypes FFI call + target execution time.

**Limitations:**

- **No crash isolation.** A SIGSEGV, SIGABRT, or any other signal in the
  target kills the fuzzer process immediately. The target *must* handle
  errors internally via `setjmp`/`longjmp` (like our libpng wrapper does)
  or be compiled with sanitizers that trap via `__asan_on_error` instead
  of signals. *Resolved for `afl_shim.c` builds:* `__afl_guarded_call`
  siglongjmps out of the fault and returns `-sig`.

- **No coverage.** *(Resolved for `afl_shim.c` builds, which write SHM edges.)* The sanitizer's inline instrumentation requires the
  sanitizer runtime to be linked, which doesn't happen when loading a `.so`
  via ctypes. A no-op shim provides the `__sanitizer_cov_8bit_counters_init`
  symbol but the inline code never initializes. The coverage bitmap
  remains all zeros.

- **Thread safety.** Each fuzzer process gets its own `ctypes.CDLL`
  handle, so concurrent instances over one corpus directory do not share
  target state through the library itself -- but a target that keeps
  state outside its own address space (a temp file at a fixed path, a
  lock, a socket) still needs to tolerate several instances at once.

- **`longjmp` across FFI.** If the target uses `longjmp` to recover from
  errors (as our libpng shim does), the jump must not cross the ctypes
  FFI boundary in a way that corrupts the Python stack. Our shim handles
  this correctly by keeping `setjmp`/`longjmp` within the same C function.

---

## Persistent Subprocess (`--inprocess`, `.so` target)

**How it works:** Spawns one Python subprocess that stays alive across
all iterations. The fuzzer sends input data via stdin and receives the
return code + coverage bitmap via stdout. This eliminates Python startup
and `ctypes.CDLL` load overhead on every iteration.

**Speed:** ~2,900 execs/sec — 130× faster than per-call subprocess.

**Limitations:**

- **Coverage bitmap is empty.** The subprocess loads the target `.so` via
  ctypes, which means the sanitizer runtime is not linked. The no-op
  `__sanitizer_cov_8bit_counters_init` shim prevents the sanitizer from
  initializing inline instrumentation. The bitmap is returned (correct
  size) but all bytes are zero. *Resolved for `afl_shim.c` builds:* the
  target writes SHM directly; the pipe's `bmp_len` is always 0.

- **Single-threaded.** The persistent subprocess is a single process;
  running several fuzzer instances means several such subprocesses.

- **Pipe overhead.** Each iteration still involves stdin/stdout pipe I/O
  (~50μs per round-trip). This is the bottleneck vs direct ctypes.

---

## Coverage Limitations

Applies only to sancov-only (`inline-8bit-counters`) `.so` builds; `afl_shim.c`
builds get SHM edge coverage in every in-process mode.

**Root cause:** Sanitizer coverage (`-fsanitize-coverage=inline-8bit-counters`)
requires the sanitizer runtime to be linked into the binary. When a `.so` is
loaded via `ctypes.CDLL`, the runtime is not linked — only the `.so`'s own
undefined symbols need resolution.

The shim provides `__sanitizer_cov_8bit_counters_init` so the `.so` can load,
but this function is a no-op. The sanitizer's inline instrumentation (compiled
into the `.so` by clang) calls this function during library initialization.
With a no-op, the inline code never sets up the bitmap pointer, so all
counter writes go nowhere.

**What would fix this:**

1. **Link the sanitizer runtime statically** into the target `.so`. This
   requires `-static-libsan` or equivalent, which clang doesn't support
   for coverage-only builds.

2. **Use a standalone executable** instead of a `.so`. When compiled as
   an executable with `-fsanitize-coverage=inline-8bit-counters`, the
   linker automatically links the sanitizer runtime. The fuzzer can then
   run it as a subprocess and read the `.profraw` file.

3. **Use a custom coverage mechanism** that doesn't depend on the sanitizer
   runtime — e.g., Intel Pin, DynamoRIO, or manual edge instrumentation.

**Current workaround:** Build with `afl_shim.c` (`tools/build_targets.sh`), or
compile the target as a standalone executable (not a `.so`) and use the
fuzzer's default subprocess mode (coverage is on by default; `-c` is a no-op).

---

## Platform Requirements

- **Linux x86_64** host. In-process modes need a host-order target; big-endian
  executables run spawn-per-exec (DEEP_DIVE §Big-endian targets).
- **clang** required for sanitizer-instrumented targets. GCC does not
  support `-fsanitize-coverage=inline-8bit-counters`.
- **Python 3.11+** required (`requires-python` in `pyproject.toml`).

---

## Known Issues

1. **Per-call subprocess is slow (~21 execs/sec).** The persistent loader
   optimizes this to ~2,900 execs/sec but only activates with `-c`. Without
   coverage, each iteration spawns a new Python process.
   *Resolved:* the persistent loader now starts for any `.so` target;
   per-call is only the fallback when it fails to start.

2. **`--inprocess-direct` + `-c` doesn't populate the bitmap.** The shim
   factory builds a minimal shim, but the sanitizer's inline instrumentation
   doesn't initialize. The fuzzer runs but coverage-guided decisions are
   based on an empty bitmap. *Resolved for `afl_shim.c` builds (SHM edges).*

3. **The `shm-edges` display shows 0.** This is cosmetic — the bitmap
   from the persistent loader is 0 bytes of actual coverage data because
   the sanitizer isn't initialized. The fuzzer still runs and finds crashes
   via signal detection. *Resolved for `afl_shim.c` builds (SHM edges).*

4. **ELF parsing fragility.** The shim factory (`core/elf.py::parse_sancov_offsets`) parses ELF symbol
   tables to find `__start___sancov_cntrs`. This works
   for standard clang-built `.so` files but may fail for:
   - Stripped binaries (no `.symtab`)
   - LTO-built binaries (different symbol layout)
   - Binaries with custom linker scripts

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────┐
│  Fuzzer Process                                     │
│                                                     │
│  ┌──────────────────────────────────────────────┐   │
│  │  InProcessRunner                              │   │
│  │                                               │   │
│  │  direct=True ──► ctypes.CDLL ──► fn_ptr()    │   │
│  │                  (shim preload via RTLD_GLOBAL)│   │
│  │                                               │   │
│  │  direct=False ─► PersistentLoader             │   │
│  │                   │                           │   │
│  │                   ▼                           │   │
│  │            ┌─────────────┐                    │   │
│  │            │ Subprocess  │ stdin/stdout pipes  │   │
│  │            │ Python +    │                     │   │
│  │            │ ctypes.CDLL │                     │   │
│  │            └─────────────┘                    │   │
│  └──────────────────────────────────────────────┘   │
│                                                     │
│  ┌──────────────────────────────────────────────┐   │
│  │  ShimFactory                                  │   │
│  │  • Inspects target ELF for sancov symbols     │   │
│  │  • Builds minimal C shim (one-time)           │   │
│  └──────────────────────────────────────────────┘   │
│                                                     │
│  ┌──────────────────────────────────────────────┐   │
│  │  Coverage (SHM bitmap)                        │   │
│  │  • reset before each call                     │   │
│  │  • read bitmap after each call                │   │
│  │  • copy into SHM for fuzz_one() decisions     │   │
│  └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

---

## Coverage: Working Approach (Standalone Executables + C Loader)

*Superseded:* `fuzz_loader.c` no longer reads a bitmap file (no C code writes
`_COV_BITMAP_OUT`); `afl_shim.c` targets write SHM directly. An executable
passed with `--inprocess` now runs in exec mode, not in-process.

Coverage-guided fuzzing now works by:

1. Compiling the target as a standalone executable with `-fsanitize-coverage=inline-8bit-counters`
2. Adding a coverage dump shim (intercepts `__sanitizer_cov_8bit_counters_init`, writes bitmap to `_COV_BITMAP_OUT`)
3. Using the C loader (`fuzz_loader.c`) which forks+execs the target and reads the bitmap file

**Performance:** ~350 execs/sec with libpng + coverage (17x faster than per-call subprocess).

**Usage:**
```bash
# Build target with coverage dump shim
clang -O1 -fsanitize-coverage=inline-8bit-counters \
  -o fuzz_target fuzz_target.c -lpng -lz

# Fuzz with coverage
fuzzer-tool fuzz ./fuzz_target --inprocess -d corpus/ -D png.dict
```

**Target must implement coverage dump:**
```c
static uint8_t *cov_bitmap = NULL;
static size_t cov_size = 0;
void __sanitizer_cov_8bit_counters_init(uint8_t *start, uint8_t *stop) {
    cov_bitmap = start; cov_size = stop - start;
}
int main(void) {
    // ... run target ...
    const char *out = getenv("_COV_BITMAP_OUT");
    if (out && cov_bitmap) {
        FILE *f = fopen(out, "wb");
        fwrite(cov_bitmap, 1, cov_size, f);
        fclose(f);
    }
}
```
