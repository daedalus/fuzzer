# Handover: fuzzer coverage per exec vs busy beaver (2026-12-28)

## Question
How do edges per exec compare with busy beaver states per exec?

Repo: github.com/daedalus/fuzzer (master 4c520f35). Its "edges/exec" in services/stats.py is a discovery rate across execs, not per-input coverage.

## Method
clang -O0 -fsanitize-coverage=trace-pc-guard, custom runtime (rt.c) with exact counters.
U = unique edges, H = edge hits, per exec.

| Exec | U | H | U/H |
|---|---|---|---|
| BB(2) | 7 | 7 | 1 |
| BB(3) | 8 | 12 | 0.67 |
| BB(4) | 13 | 75 | 0.17 |
| BB(5) | 15 | 47,154,417 | 3.2e-7 |
| fuzzgoat 24 B | 115 | 364 | 0.32 |
| fuzzgoat 2,301 B | 115 | 32,440 | 3.5e-3 |
| fuzzgoat 230,001 B | 115 | 3,240,040 | 3.5e-5 |
| fuzzgoat 23,000,001 B | 115 | 324,000,040 | 3.5e-7 |

## Findings
- U/H alone cannot tell a large repetitive input from a busy beaver.
- fuzzgoat stays near 14 H per input byte at large sizes. BB(5) takes no input.

## Limits
- Not measured through afl_shim.c.
- One parser, one repeated input shape.
- The "last new edge" counter equals H in every run (probably the exit path), so it says nothing about when discovery plateaus.
- H counts instrumented edges, not Turing machine steps.

## Next steps
1. Run the BB targets and fuzzgoat through afl_shim.c; compare its U with these (collisions, context hashing, saturating counts).
2. Log U, H and H per byte per input in the fuzzer; flag high H per byte as hang or complexity candidates.
3. Vary input shape (deep nesting, long strings, many distinct keys) and check for superlinear H.
4. Record the last new edge excluding the exit path.
5. Try a fuzzing run that rewards max H (PerfFuzz-style) and see whether it finds slow inputs.
6. Add more targets before generalising.

## Reproduce
Get fuzzgoat: git clone https://github.com/fuzzstati0n/fuzzgoat (commit 4a75a74)

```sh
python3 gen.py
clang -O2 -c rt.c
F="-O0 -fsanitize-coverage=trace-pc-guard"
for n in 2 3 4 5; do clang $F -c bb$n.c && clang bb$n.o rt.o -o bb$n && ./bb$n; done
clang $F -Ifuzzgoat -c fuzzgoat/fuzzgoat.c -o g.o
clang $F -Ifuzzgoat -c h.c
clang h.o g.o rt.o -lm -o goat
for k in 1 100 10000 1000000; do
  python3 -c "print('['+','.join(['{\"a\":[1,true,\"x\",2.5]}']*$k)+']',end='')" > in
  ./goat < in
done
```

### rt.c

```c
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#define N 8192
static uint8_t seen[N][N];static uint32_t prev,ng;static uint64_t H,U,last;
void __sanitizer_cov_trace_pc_guard_init(uint32_t*a,uint32_t*b){if(a==b||*a)return;while(a<b)*a++=++ng;if(ng>=N)abort();}
void __sanitizer_cov_trace_pc_guard(uint32_t*g){H++;if(!seen[prev][*g]){seen[prev][*g]=1;U++;last=H;}prev=*g;}
__attribute__((destructor))static void rep(void){fprintf(stderr,"U=%lu H=%lu last=%lu\n",U,H,last);}
```

### gen.py

```python
M={2:"1RB1LB_1LA1RZ",3:"1RB1RZ_1LB0RC_1LC1LA",4:"1RB1LB_1LA0LC_1RZ1LD_1RD0RA",5:"1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA"}
for n,m in M.items():
    c="#include <stdio.h>\nstatic unsigned char T[1<<17];\nint main(){unsigned char*p=T+(1<<16);long s=0;goto A;\n"
    for i,t in enumerate(m.split('_')):
        q="ABCDE"[i];c+=f"{q}: s++;\n"
        for b in (1,0):
            w,d,x=t[3*b:3*b+3]
            body=f"*p={w};p{'+' if d=='R' else '-'}{'+' if d=='R' else '-'};goto {'halt' if x=='Z' else x};"
            c+=f"if(*p){{{body}}}\n" if b else body+"\n"
    open(f"bb{n}.c","w").write(c+'halt: printf("steps=%ld\\n",s);return 0;}\n')
```

### h.c

```c
#include <stdio.h>
#include <stdlib.h>
#include "fuzzgoat.h"
static char b[1<<26];
__attribute__((no_sanitize("coverage")))int main(){size_t n=fread(b,1,sizeof b,stdin);json_value*v=json_parse(b,n);if(!v)return 1;return 0;}
```
