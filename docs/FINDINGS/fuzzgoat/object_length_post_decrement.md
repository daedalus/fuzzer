# Heap-Buffer-Overflow: Post-Decrement of `object.length` in the Free Walk

**File**: `fuzzgoat.c:258` (in `json_value_free_ex`)
**Severity**: HIGH — out-of-bounds read of the object values array
**Root cause**: `values[length--]` reads index `length` (one past the end) before decrementing.
**Discovered by**: fuzzer-tool with ASAN on `fuzzgoat_read_asan` (100k execs, 93 hits)

## Description

```c
if (!value->u.object.length)
{
   settings->mem_free (value->u.object.values, settings->user_data);
   break;
}
value = value->u.object.values [value->u.object.length--].value;   // line 258
```

Should be `[--value->u.object.length]`. With `length = N` the read is
`values[N]`, one past the N-entry allocation; the next iteration frees the
already-freed values array. Planted (`WARNING: Fuzzgoat Vulnerability`).

## Crash Input

Any valid JSON object; the campaign's first hit was the full seed:

```
00000000  7b 22 61 22 3a 5b 31 2c 32 2c 33 5d 2c 22 62 22   |{"a":[1,2,3],"b"|
00000010  3a 22 73 74 72 22 2c 22 63 22 3a 74 72 75 65 2c   |:"str","c":true,|
00000020  22 64 22 3a 6e 75 6c 6c 7d                        |"d":null}|
```

## ASAN Output

```
ERROR: AddressSanitizer: heap-buffer-overflow on address 0x50b0000000b0
READ of size 8
    #0 json_value_free_ex fuzzgoat.c:258:71
    #1 json_value_free fuzzgoat.c:1080:4
0x50b0000000b0 is located 8 bytes after 104-byte region
allocated by:
    #1 json_alloc fuzzgoat.c:99:11
    #2 new_value fuzzgoat.c:159:67
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Clusters | `c61b02df` (exec 1), `c7985ffa` (exec 956) |
| Exploitability | HIGH |
| Campaign | 100k execs, 302 crashes, 9 signatures |
