# Double Free of `buff1` When `size1` Is Even

**File**: `dvcp.c:59-62`
**Severity**: CRITICAL — double free; on large allocations, SEGV inside the ASAN allocator
**Root cause**: `buff1` is freed unconditionally, then freed again when `size1 % 2 == 0`.
**Discovered by**: fuzzer-tool with ASAN on `dvcp_read_asan` (exec 3, corpus seed)

## Description

```c
free(buff1);              // line 59
if (size1 % 2 == 0){
    free(buff1);          // line 62
}
else if (size1 % 3 == 0){
    buff1[0]='a';         // line 67, UAF (see use_after_free_buff1.md)
}
```

Two manifestations, same bug:

- Small allocation -> ASAN reports `attempting double-free`.
- Huge allocation (`width + height` near 2 GB) -> ASAN unmaps the region on the
  first free; the second free faults on the chunk header (`bad-free`,
  `SEGV` in `__asan::Allocator::Deallocate`).

## Crash Inputs

Small (double-free):

```
00000000  49 4d 47 00 0a 00 00 00 14 00 00 00 41 41 41 41   |IMG.........AAAA|
00000010  41 41 41 41 41 41 00 00                           |AAAAAA..|
```

- `width = 10`, `height = 20` -> `size1 = 30`, even.

Huge (bad-free, cluster `856615a6`):

```
00000000  49 4d 47 00 00 00 00 7c 00 00 00 00 46 00 00 00   |IMG....|....F...|
```

- `width = 0x7c000000` (2 GB), `height = 0` -> `malloc(2 GB)` succeeds, second
  free faults after the first unmaps it.

## ASAN Output

```
ERROR: AddressSanitizer: attempting double-free on 0x5030000000a0
    #1 free
    #2 ProcessImage dvcp.c:62:5
freed by:
    #1 ProcessImage dvcp.c:59:4
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Clusters | `ca421583` (double-free), `856615a6` (bad-free) |
| Execs to find | 3 / 17 |
| Mutations | `length_miscalculate` (bad-free) |
| Exploitability | CRITICAL |

## Note

DVCP is an intentionally vulnerable training program; this is planted by
design, not an upstream bug to report.
