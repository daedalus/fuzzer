/* Jump out of fuzz_ffmpeg at a chosen harness call site, then call it again
 * (tests/test_regression_ffmpeg_jump_ownership.py). --wrap applies to
 * ffmpeg_read.o's own references only, never libav's. */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct AVCodecContext; struct AVPacket; struct AVFormatContext; struct AVInputFormat;
struct AVDictionary;
int fuzz_ffmpeg(const unsigned char *buf, size_t size);
void *__real_av_malloc(size_t n);
void __real_av_free(void *p);
int __real_avcodec_send_packet(struct AVCodecContext *c, const struct AVPacket *p);
int __real_avformat_open_input(struct AVFormatContext **ps, const char *url,
                               const struct AVInputFormat *fmt, struct AVDictionary **opts);
void *__real___asan_memcpy(void *d, const void *s, size_t n);
enum { JUMP_NONE, JUMP_IO_FREE, JUMP_DECODE, JUMP_OPEN };
static int mode, armed, in_open;
static void *io_state;
static sigjmp_buf jb;
void *__wrap_av_malloc(size_t n) {
    void *p = __real_av_malloc(n);
    if (n < 64) io_state = p;  /* FuzzIOState: the harness's only small av_malloc */
    return p;
}
void __wrap_av_free(void *p) {
    __real_av_free(p);
    if (armed && mode == JUMP_IO_FREE && p && p == io_state) { armed = 0; siglongjmp(jb, 1); }
}
int __wrap_avcodec_send_packet(struct AVCodecContext *c, const struct AVPacket *p) {
    if (armed && mode == JUMP_DECODE) { armed = 0; siglongjmp(jb, 1); }
    return __real_avcodec_send_packet(c, p);
}
/* Inside avformat_open_input the harness's only memcpy is fuzz_read_packet's
 * (ASAN rewrites it to __asan_memcpy): jump there, mid-probe. */
int __wrap_avformat_open_input(struct AVFormatContext **ps, const char *url,
                               const struct AVInputFormat *fmt, struct AVDictionary **opts) {
    in_open = 1;
    int rc = __real_avformat_open_input(ps, url, fmt, opts);
    in_open = 0;
    return rc;
}
void *__wrap___asan_memcpy(void *d, const void *s, size_t n) {
    if (armed && mode == JUMP_OPEN && in_open) { armed = 0; in_open = 0; siglongjmp(jb, 1); }
    return __real___asan_memcpy(d, s, n);
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    static unsigned char buf[1 << 20];
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    mode = !strcmp(argv[2], "io")       ? JUMP_IO_FREE
         : !strcmp(argv[2], "decode")   ? JUMP_DECODE
         : !strcmp(argv[2], "open")     ? JUMP_OPEN
                                        : JUMP_NONE;
    armed = mode != JUMP_NONE;
    int jumped = 0;
    if (sigsetjmp(jb, 1) == 0) fuzz_ffmpeg(buf, n);
    else jumped = 1;
    fuzz_ffmpeg(buf, n);
    printf("jumped=%d\n", jumped);
    fflush(stdout); /* LeakSanitizer exits without flushing stdio */
    return 0;
}
