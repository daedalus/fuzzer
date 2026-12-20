# SEGV in Parse-Error Cleanup: Tree Freed, Then Walked Again

**File**: `fuzzgoat.c:1057-1065` (in `json_parse_ex`, `e_failed`)
**Severity**: MEDIUM — SIGSEGV (DoS) on malformed input
**Root cause**: the error path frees every node in the allocation chain, then calls `json_value_free_ex(root)` on the same tree.
**Discovered by**: fuzzer-tool with ASAN on `fuzzgoat_read_asan` (exec 82286)

## Description

```c
while (alloc)
{
   top = alloc->_reserved.next_alloc;
   state.settings.mem_free (alloc, state.settings.user_data);  // free every node
   alloc = top;
}

if (!state.first_pass)
   json_value_free_ex (&state.settings, root);   // line 1065: walk the freed tree
```

`root` points into the chain just freed, so the free walk dereferences freed
nodes. Not one of the marked Fuzzgoat vulnerabilities: this error path is in
`fuzzgoatNoVulns.c` as well (lines 943-944). Reached here because the trailer
flags enable the error buffer and make allocation #4 fail, and the JSON body
(`[66\n,3]` followed by NULs) is then rejected.

## Crash Input

```
00000000  5b 36 36 0a 2c 33 5d 00 00 00 00 00 00 00 00 3c   |[66.,3]........<|
```

- Bytes 0-6: `[66\n,3]`; byte 15 = `\0` selects the settings trailer.
- Trailer `0x3c`: error buffer (`0x04`) + allocation #4 fails (`0x08`, nibble 3).

## ASAN Output

```
ERROR: AddressSanitizer: SEGV on unknown address 0x000000000008
    #0 json_value_free_ex fuzzgoat.c
    #1 json_parse_ex fuzzgoat.c:1065:7
    #2 parse_trailer fuzzgoat_read.c:161:25
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Cluster | `b8c540f6` |
| Mutations | `overlapping_template_flood, utf8_seq_mutate, float16_edge` |
| Exploitability | MEDIUM |
| Campaign | 100k execs, 302 crashes, 9 signatures |
