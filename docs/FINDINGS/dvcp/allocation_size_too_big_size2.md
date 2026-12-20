# Allocation-Size-Too-Big: `size2 = width - height + 100` Underflows

**File**: `dvcp.c:73-76`
**Severity**: MEDIUM — ASAN abort (DoS); with `allocator_may_return_null` it becomes a NULL-deref path
**Root cause**: signed arithmetic on `int` produces a negative size that is converted to a huge `size_t`.
**Discovered by**: fuzzer-tool with ASAN on `dvcp_read_asan` (exec 2, corpus seed)

## Description

```c
int size2 = img.width - img.height + 100;   // line 73
char* buff2=(char*)malloc(size2);           // line 76, negative -> 0xffffffff...
memcpy(buff2,img.data,sizeof(img.data));    // line 79
```

`width = 0`, `height = 0x7fffffff` gives `size2 = 0xffffffff80000065`.

## Crash Input

```
00000000  49 4d 47 00 00 00 00 00 ff ff ff 7f 44 44 44 44   |IMG.........DDDD|
00000010  44 44 44 44 44 44 00 00                           |DDDDDD..|
```

## ASAN Output

```
ERROR: AddressSanitizer: requested allocation size 0xffffffff80000065
(0xffffffff80001068 after adjustments for alignment, red zones etc.)
exceeds maximum supported size of 0x10000000000
    #1 ProcessImage dvcp.c:76:23
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Cluster | `9d1eaab9` |
| Execs to find | 2 |
| Exploitability | MEDIUM |

## Note

DVCP is an intentionally vulnerable training program; this is planted by
design, not an upstream bug to report.
