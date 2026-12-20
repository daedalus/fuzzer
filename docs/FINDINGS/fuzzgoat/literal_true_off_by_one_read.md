# Off-By-One Read Past the Input in the `true` Literal Check

**File**: `fuzzgoat.c:717-718` (in `json_parse_ex`)
**Severity**: MEDIUM — one-byte out-of-bounds read of the input buffer
**Root cause**: the bounds check reserves 3 bytes but the code then reads 3 bytes *after* `'t'` (4 including it).
**Discovered by**: fuzzer-tool with ASAN on `fuzzgoat_read_asan` (exec 22117, mutated from `seed_1`)

## Description

```c
case 't':
   if ((end - state.ptr) < 3 || *(++ state.ptr) != 'r' ||
       *(++ state.ptr) != 'u' || *(++ state.ptr) != 'e')   // line 718
   {
      goto e_unknown_value;
   }
```

`state.ptr` points at `'t'`. With exactly 3 bytes left (`"tru"`), the check
passes, and the three pre-incremented reads touch indices 1, 2 and 3 — index 3
is one past the input. The correct guard is `< 4`.

Not one of the marked Fuzzgoat vulnerabilities: the same check is in
`fuzzgoatNoVulns.c`, so it is base parser code (udp/json-parser lineage).
It is only visible because the harness poisons the tail of the input buffer;
`use-after-poison` is ASAN naming that poisoned redzone, not a freed object.

## Crash Input

```
00000000  74 72 75                                          |tru|
```

## ASAN Output

```
ERROR: AddressSanitizer: use-after-poison on address 0x7ffff59f6007
READ of size 1
    #0 json_parse_ex fuzzgoat.c:718:55
    #1 json_parse fuzzgoat.c:1073:11
Address 0x7ffff59f6007 is a wild pointer inside of access range of size 0x000000000001.
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Cluster | `9071a410` |
| Mutations | `block_delete, interesting_32` |
| Exploitability | MEDIUM |
| Campaign | 100k execs, 302 crashes, 9 signatures |
