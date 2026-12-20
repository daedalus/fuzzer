# Stack-Buffer-Over-Read: `printf("%s")` on Non-Terminated `header[4]` / `data[10]`

**File**: `dvcp.c:48`
**Severity**: HIGH — unbounded stack read
**Root cause**: `%s` requires NUL termination, but both fields are fixed-size arrays that `fread` fills with arbitrary bytes.
**Discovered by**: fuzzer-tool with ASAN on `dvcp_read_asan` (exec 47, mutated from `seed_0`)

## Description

```c
printf("\n\t%s\t%d\t%d\t%s\r\n", img.header, img.width, img.height, img.data);  // line 48
```

`header[4]` and `data[10]` are printed as C strings. When neither contains a
NUL, `vsnprintf` walks past the `struct Image` on the stack. The wrapper's
`dvcp_printf` formats into a scratch buffer; ASAN's `vsnprintf` interceptor
still checks the source range.

## Crash Input

```
00000000  49 4d 47 00 05 00 00 00 04 00 00 00 42 42 42 42   |IMG.........BBBB|
00000010  42 42 42 ff ff ff ff ff ff ff ff ff ff ff ff ff   |BBB.............|
00000020  ff ff ff ff ff ff ff ff ff ff ff ff ff 42 42 42   |.............BBB|
00000030  00 00                                             |..|
```

- `data = 42 42 42 42 42 42 42 ff ff ff`, no NUL in the 10 bytes.

## ASAN Output

```
ERROR: AddressSanitizer: stack-buffer-overflow ... READ of size 13
    #0 printf_common
    #1 vsnprintf
    #2 dvcp_printf
    #3 ProcessImage dvcp.c:48:4
```

## Crash Metadata

| Field | Value |
|-------|-------|
| Cluster | `7703ed56` |
| Execs to find | 47 |
| Mutations | `tlv_reshape, clone_fixed` |
| Exploitability | HIGH |

## Note

DVCP is an intentionally vulnerable training program; this is planted by
design, not an upstream bug to report.
