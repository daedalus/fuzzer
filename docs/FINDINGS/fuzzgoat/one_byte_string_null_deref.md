# NULL-Pointer Dereference on a One-Byte String

**File**: `fuzzgoat.c:296-299` (in `json_value_free_ex`)
**Severity**: MEDIUM — SIGSEGV (DoS)
**Root cause**: a deliberately NULL pointer is dereferenced when `string.length == 1`.
**Discovered by**: fuzzer-tool with ASAN on `fuzzgoat_read_asan` (100k execs, 2 inputs)

## Description

```c
if (value->u.string.length == 1) {
   char *null_pointer = NULL;
   printf ("%d", *null_pointer);    // line 298
}
```

Planted (`WARNING: Fuzzgoat Vulnerability`). Any one-byte JSON string
reaches it during the free walk.

## Crash Inputs

```
00000000  22 41 22                                          |"A"|
```

```
00000000  22 7b 22 00 22                                    |"{"."|
```

- The second parses as the one-byte string `{`.

## ASAN Output

```
ERROR: AddressSanitizer: SEGV on unknown address 0x000000000000
    #0 json_value_free_ex fuzzgoat.c:298:29
    #1 json_value_free fuzzgoat.c:1080:4
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Clusters | `51fd3e3c` (exec 6), `87256ab1` (exec 660) |
| Mutations | `multiset_next` (SEGV variant) |
| Exploitability | MEDIUM |
| Campaign | 100k execs, 302 crashes, 9 signatures |
