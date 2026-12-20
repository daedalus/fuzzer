# Heap-Use-After-Free: `free(*top)` on an Empty Array

**File**: `fuzzgoat.c:137` (in `new_value`), read at `fuzzgoat.c:643`
**Severity**: HIGH — use-after-free of a `json_value` during parsing
**Root cause**: the empty-array branch frees `*top` but leaves it as the current parse node.
**Discovered by**: fuzzer-tool with ASAN on `fuzzgoat_read_asan` (100k execs, 22 hits)

## Description

```c
case json_array:
   if (value->u.array.length == 0)
   {
      free(*top);      // line 137
      break;
   }
```

Parsing `[]` frees the array value, and the parser keeps using `top` afterwards
(`top->type == json_array` at line 643). This is one of Fuzzgoat's planted
vulnerabilities (marked `WARNING: Fuzzgoat Vulnerability` in the source).

## Crash Input

```
00000000  5b 5d                                             |[]|
```

## ASAN Output

```
ERROR: AddressSanitizer: heap-use-after-free on address 0x5040000002d8
READ of size 4
    #0 json_parse_ex fuzzgoat.c:643:35
    #1 json_parse fuzzgoat.c:1073:11
freed by:
    #1 new_value fuzzgoat.c:137:16
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Cluster | `7e540d5f` |
| Execs to find | 4 |
| Exploitability | HIGH |
| Campaign | 100k execs, 302 crashes, 9 signatures |
