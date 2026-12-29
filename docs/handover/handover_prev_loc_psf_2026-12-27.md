# Handover: predictive store forwarding and the shim guard (2026-12-27)

Source: https://hexrat.cc/pages/blog/2026_12_23 (Zen 3+).

- Finding: clang -O2 folded the `__afl_prev_loc` load into `xor`.
- Change: `__afl_load_prev()` keeps it a plain `mov`. Edge ids unchanged.
- Measured: Intel Xeon VM, 1M guard calls on 64 guards with SHM attached,
  9 runs: TSC ticks per call old min 13.62 / median 14.04, new min 13.29 /
  median 14.1. No difference.
- Measured: AMD Ryzen 3 PRO 5350GE (Zen 3), FFmpeg 9.0.2 noasan clang,
  empty corpus (seeds 1201-1208 × 3 reps × 3 arms) and WAV pack
  (seeds 1301-1308 × 3 reps × 3 arms), 10k execs per cell, one CPU per run,
  `--lock`, `--push-on-crash https://ntfy.sh/daedalus_fuzzer`,
  `-D dictionaries/wav.dict`, A/A control `old2` vs `old`.
  `new` vs `old` cpu_user: med −20.3% p=0.0547 (empty, borderline not sig), +0.2% p=0.5469 (WAV),
  pooled −8.3% p=0.3484; edges med +1.1% p=0.8999 pooled (empty +0.4% p=0.74; WAV +1.1% p=0.9453).
  r0035 (perf, empty corpus)
  no consistent reduction (~1.7B/1500 execs ffmpeg STLF traffic dominates).
  Codegen confirmed: 164 insns `xor` (old) vs 165 insns `mov` (new).
- Verdict: NULL — inside the A/A spread (`old2` vs `old` med +0.2% p=0.78).
  Separate `mov` keeps edge ids, but wall/cpu unchanged on Zen 3.
  Revert if you want less code; otherwise keep (zero cost, ids unchanged).
