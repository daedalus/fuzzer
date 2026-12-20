# Heap-Buffer-Overflow: `memcpy` 10 Bytes into `malloc(width + height)`

**File**: `dvcp.c:55-58`
**Severity**: CRITICAL — heap write past a sized allocation
**Root cause**: the destination is sized `width + height` but the copy is always `sizeof(img.data)` (10).
**Discovered by**: fuzzer-tool with ASAN on `dvcp_read_asan` (exec 1, corpus seed)

## Description

`size1 = img.width + img.height` is used as the allocation size, then 10 bytes
are copied into it. Any record with `width + height < 10` overflows the heap.

```c
int size1 = img.width + img.height;
char* buff1=(char*)malloc(size1);   // line 55
...
memcpy(buff1,img.data,sizeof(img.data));  // line 58, always 10 bytes
free(buff1);
```

## Crash Input

```
00000000  49 4d 47 00 05 00 00 00 04 00 00 00 42 42 42 42   |IMG.........BBBB|
00000010  42 42 42 42 42 42 00 00                           |BBBBBB..|
```

- `width = 5`, `height = 4` -> `malloc(9)`, then a 10-byte write.

## ASAN Output

```
ERROR: AddressSanitizer: heap-buffer-overflow ... WRITE of size 10
    #0 memcpy
    #1 ProcessImage dvcp.c:58:4
0x... is located 0 bytes after 9-byte region
allocated by:
    #1 ProcessImage dvcp.c:55:23
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Cluster | `0395ff95` |
| Execs to find | 1 |
| Exploitability | CRITICAL |
| Target | `dvcp_read_asan` |

## Note

DVCP is an intentionally vulnerable training program; this is planted by
design, not an upstream bug to report.
