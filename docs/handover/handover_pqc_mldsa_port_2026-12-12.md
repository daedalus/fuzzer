# Handover: cienvita/pqc analysis and port candidates (2026-12-12)

Source: `cienvita/pqc` @ `cc74ae4`, MIT. SHA-3/SHAKE (FIPS 202) and ML-DSA-44/65/87 (FIPS 204) in C11, Rust, C#/.NET 10; ~4.7k lines. Author states: AI-written (Claude Fable 5.2), unaudited, no side-channel review.

**Evidence level: code reading only.** Nothing was built or run. The ASAN/UBSAN build failed: this container's clang 18 lacks `libclang_rt.asan-x86_64.a`.

## Repo layout

| Path | Contents |
| --- | --- |
| `c/` | C11, CMake, no deps; `harness/harness.c` |
| `rust/` | Rust 2024, no unsafe; near line-for-line port of C |
| `dotnet/` | C#, AVX2 NTT; `test/Pqc.Harness` |
| `spec/reference/` | Python FIPS 202/204 reference (test oracle) |
| `spec/vectors/` | NIST ACVP samples: 15 keygen, 18 siggen, 15 sigver |
| `spec/tests/conformance.py` | Drives every harness over a stdin line protocol |

## Findings

No FIPS 204 deviation and no attacker-reachable crash in any library's verify.

Checked correct, all three: hint unpacking (strict increase, `end ≤ ω`, zero padding), `‖z‖∞ < γ1−β`, length and `ctx ≤ 255` checks before parsing, constant-time c̃ compare, int32 ranges (inverse NTT peaks at 256·Q < 2³¹).

| # | Sev | Where | Finding |
| --- | --- | --- | --- |
| 1 | Low | `dotnet/test/Pqc.Harness/Program.cs:46` | `int.Parse` throws `OverflowException`; catch (line 23) misses it; process dies. Repro: `shake SHAKE128 00 99999999999`. Fix: `int.TryParse`. Verified in source. |
| 2 | Low | `c/include/pqc/mldsa.h:51` | `pqc_mldsa_sign` takes no sk/sig length (verify does): short buffer overruns. |
| 3 | Low | `c/include/pqc/mldsa.h:24` | Params struct public, not opaque: caller-built `k > 8` overflows `K_MAX` stack arrays. |
| 4 | Low | `c/src/mldsa.c:478-486`, `dotnet/src/Pqc/MLDsa.cs:63,96,268-277` | Not wiped: `w`, `r`, `r1`, `c`, rejected `z`; .NET also t0 in `t`, `tmp` (c·t0), `rnd`. Rust `wipe` = `fill` + `black_box` (best effort); `Vec` secrets not zeroed on drop. .NET `Array.Clear` misses GC-moved copies. |
| 5 | Info | `c/src/mldsa.c:563,572`, all `rej_bounded_poly` | Secret-dependent early exits and rejection branches. Same as Dilithium reference; README admits it. |
| 6 | Info | `dotnet/src/Pqc/MLDsa.cs:280` | Signing loop uncapped (FIPS allows). s1/s2 range-checked; odd t0 could slow it. |
| 7 | Info | `c/harness/harness.c:128` | Leaks `pk` or `sk` when one malloc fails. |
| 8 | Info | `c/src/shake.c`, `mldsa.c:369` | SHAKE absorb-after-squeeze unguarded (documented). `sample_in_ball` squeezes 1 byte/call; Keccak uses `%` in loops. |

### Test gaps

- 15 sigver vectors, 3 per reason. Generated checks flip 1 bit at 7 fixed offsets.
- No targeted hint-encoding cases (reordered/duplicate index, nonzero padding, `end > ω`), none for z exactly at γ1−β.
- Malformed-sk path not exercised by conformance.
- Shared oracle: Rust copies C, Python reference from the same AI. Cross-language agreement proves less than it looks.

## Port candidates (ranked)

Already present: Keccak RC detection (`core/crypto_consts.py`), generic `ntt_poly_mutate`, Dilithium q in `core/mutations/montgomery.py:161`, `services/differential.py` + `targets/*_diff.c`.

1. **Target `targets/mldsa_read.c` + `tools/vendor_pqc.sh`.** Vendor `c/` (~840 lines, no deps). Fuzz `pqc_mldsa_verify` under ASAN/UBSAN. Oracles (SIGABRT, as `ec_pubkey_diff.c`): own signature must verify; accepted signature must re-encode byte-identical (malleability). Wire via `tools/build_targets.sh`, shim, `.so` with `fuzz_shm_run`. Keep the mode byte off offset 0 (AGENTS.md target step 6).
2. **Mutator `core/mutations/mldsa_sig.py`.** Layout `c̃ | z packed | hints (ω+k)`. Ops: hint reorder/duplicate, nonzero padding, row end `> ω` or decreasing; z coefficient at ±(γ1−β) and γ1; sk s1/s2 coefficient `> 2η`. Sniffer: length 2420/3309/4627, gated by item 4. Register in `REGISTRY` only (Hard Rule 12).
3. **`ntt_poly` real PQ params.** Add (8380417, 1753) ML-DSA and (3329, 17) ML-KEM; today only `DEFAULT_MOD`/`DEFAULT_ROOT`.
4. **`crypto_consts` ML-DSA signature.** Zetas int32 `25847, -2608894, -518909, 237124` (`c/src/mldsa.c:42`) → `CryptoAlgo.MLDSA`; arms item 2 like `resolve_hlx` arms `hash_len_ext`.
5. **Seeds `tools/corpus_mldsa.py`.** NIST vectors → valid pk/sig seeds in `~/fuzzing/corpus_mldsa/`.

Recommended: 1 + 2 + 5 as one feature (each weak alone); 3 and 4 as follow-ups.

**Status (2026-12-12): 2, 3, 4 shipped** (`mldsa_sig_mutate`, `ntt_poly` PQ fields, `CryptoAlgo.MLDSA` + `arm_crypto`; DEEP_DIVE). Not in 2: the sk coefficient edit. Open: 1 and 5.

Skip: Keccak (have hashing, `rand_pool`), C-vs-Rust differential (same design), Python reference per exec (too slow; offline seed generation only), wipe helpers, line protocol.

Licence: vendor-script fetch avoids copying; code copied into `src/` needs the MIT notice.

## Next steps

- Install clang ASAN runtime, then build `c/` with `-fsanitize=address,undefined` and run `spec/tests/conformance.py --no-build c`.
- Plan items 1, 2, 5 with code sketches and full wiring (Hard Rule 48) before code.
- Optional upstream report: finding 1 (harness crash).
