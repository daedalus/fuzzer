# Use-After-Free Write `buff1[0]='a'` After `free(buff1)`

**File**: `dvcp.c:67`
**Severity**: CRITICAL — write into freed memory; SEGV for large allocations
**Root cause**: the `else` branch of the double-free check writes through `buff1` after it was freed at line 59.
**Discovered by**: fuzzer-tool with ASAN on `dvcp_read_asan` (exec 21, mutated from `seed_0`)

## Description

```c
free(buff1);                    // line 59
if (size1 % 2 == 0) { free(buff1); }
else if (size1 % 3 == 0) { buff1[0]='a'; }   // line 67, write after free
```

Odd `size1` divisible by 3 reaches the write. A small allocation stays in the
ASAN quarantine and is reported as `heap-use-after-free`; a huge one is
unmapped on free and faults as a plain `SEGV`.

## Crash Inputs

Use-after-free (small, `size1 = 5 + 16900 = 16905`, odd, divisible by 3):

```
00000000  49 4d 47 00 05 00 00 00 04 42 00 00 00 00 00 42   |IMG......B.....B|
00000010  42 42 42 42 42 42 42 42 00 00 00 42 42 42 42 42   |BBBBBBBB...BBBBB|
00000020  42 42 42 42 42 00 00                              |BBBBB..|
```

SEGV (huge, cluster `ea43c1ec`): `width = 0`, `height = 0x6fffffff`.

```
00000000  49 4d 47 00 00 00 00 00 ff ff ff 6f 44 44 44 44   |IMG........oDDDD|
00000010  44 44 44 44 44 44 00 00                           |DDDDDD..|
```

## ASAN Output

```
ERROR: AddressSanitizer: heap-use-after-free ... WRITE of size 1
    #0 ProcessImage dvcp.c:67:14
freed by:
    #1 ProcessImage dvcp.c:59:4
allocated by:
    #1 ProcessImage dvcp.c:55:23
```

For the huge variant: `SEGV on unknown address ... in ProcessImage dvcp.c:67:14`.

## Crash Metadata

| Field | Value |
|-------|-------|
| Clusters | `ca005bb0` (UAF), `ea43c1ec` (SEGV) |
| Execs to find | 21 / 13 |
| Mutations | `fuse_this, token_tile` (UAF); `ratio_flip_e3` (SEGV) |
| Exploitability | CRITICAL |

## Note

DVCP is an intentionally vulnerable training program; this is planted by
design, not an upstream bug to report.
