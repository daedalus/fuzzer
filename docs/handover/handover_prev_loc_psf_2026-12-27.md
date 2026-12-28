# Handover: predictive store forwarding and the shim guard (2026-12-27)

Source: https://hexrat.cc/pages/blog/2026_12_23 (Zen 3+).

- Finding: clang -O2 folded the `__afl_prev_loc` load into `xor`.
- Change: `__afl_load_prev()` keeps it a plain `mov`. Edge ids unchanged.
- Measured: Intel Xeon VM, 1M guard calls on 64 guards with SHM attached,
  9 runs: TSC ticks per call old min 13.62 / median 14.04, new min 13.29 /
  median 14.1. No difference.
- Not measured: any AMD CPU. Expected gain is small, since the next
  `prev_loc` does not depend on the loaded value.
- Next: A/B on Zen 3+ with an A/A control. Rebuild targets first
  (Hard Rule 56). Revert if there is no gain and you want less code.
