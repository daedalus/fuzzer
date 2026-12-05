/* C entry for tailslayer_addr.cpp: carries the AFL shim (-include afl_shim.c),
 * which cannot be compiled as C++. See the build recipe in tailslayer_addr.cpp. */
#include <stddef.h>

extern int tailslayer_addr_fuzz(const unsigned char *b, size_t n);

__attribute__((visibility("default"))) void ts_edge(unsigned int id) { __afl_map_edge(id); }

/* Standard in-process entry point for fuzzer-tool .so mode */
__attribute__((visibility("default")))
int fuzz_shm_run(const unsigned char *buf, size_t size) { return tailslayer_addr_fuzz(buf, size); }
