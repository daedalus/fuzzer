# Division by Zero: `int size3 = img.width / img.height`

**File**: `dvcp.c:82`
**Severity**: MEDIUM — SIGFPE (DoS)
**Root cause**: `height` is used as a divisor without a zero check.
**Discovered by**: fuzzer-tool with ASAN on `dvcp_read_asan` (exec 366, mutated from `seed_3`)

## Description

```c
int size3 = img.width / img.height;   // line 82
```

Any record with `height = 0` raises SIGFPE. `size3` then feeds
`malloc(size3)` and the `buff3[size3]` / `buff4[size3]` accesses below.

## Crash Input

```
00000000  00 00 00 00 3b 80 00 01 00 00 00 00 00 00 00 00   |....;...........|
00000010  00 00 00 00 00 00 00 00                           |........|
```

- `width = 0x0100803b`, `height = 0`.

## ASAN Output

```
ERROR: AddressSanitizer: FPE on unknown address ...
    #0 ProcessImage dvcp.c:82:24
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Cluster | `c8bdc471` |
| Execs to find | 366 |
| Mutations | `ntt_poly_mutate` |
| Exploitability | MEDIUM |

## Note

DVCP is an intentionally vulnerable training program; this is planted by
design, not an upstream bug to report.
