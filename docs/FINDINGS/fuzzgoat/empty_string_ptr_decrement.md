# Bad-Free: Empty-String Pointer Decrement Before `mem_free`

**File**: `fuzzgoat.c:278-280` (in `json_value_free_ex`)
**Severity**: MEDIUM — invalid free (SEGV inside the allocator for small chunks)
**Root cause**: for a zero-length string, `ptr--` moves the pointer off the allocation before it is freed.
**Discovered by**: fuzzer-tool with ASAN on `fuzzgoat_read_asan` (100k execs)

## Description

```c
if (!value->u.string.length){
   value->u.string.ptr--;        // line 279
}
settings->mem_free (value->u.string.ptr, ...);   // frees ptr-1
```

For `""`, `ptr` points at the allocated NUL byte; decrementing frees the byte
before the allocation. Planted (`WARNING: Fuzzgoat Vulnerability`).

## Crash Inputs

```
00000000  22 22                                             |""|
```

```
00000000  22 22 00 00 00 00 00 00 00 00 00 00 00 00 00      |"".............|
```

## ASAN Output

Two manifestations of the same free:

```
ERROR: AddressSanitizer: attempting free on address which was not malloc()-ed: 0x50200000006f
    #0 free
    #1 json_value_free_ex fuzzgoat.c
0x50200000006f is located 1 bytes before 1-byte region [0x502000000070,0x502000000071)
```

```
ERROR: AddressSanitizer: SEGV ... in __asan::Allocator::Deallocate
    #0 __asan::Allocator::Deallocate
    #1 free
    #2 json_value_free_ex fuzzgoat.c
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Clusters | `24b02789` (exec 2), `dba7aadc` (exec 8273) |
| Mutations | `revbin_permute, simd_boundary` (bad-free) |
| Exploitability | MEDIUM |
| Campaign | 100k execs, 302 crashes, 9 signatures |
