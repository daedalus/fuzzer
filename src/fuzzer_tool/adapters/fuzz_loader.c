/* fuzz_loader.c — Minimal C loader for coverage-guided fuzzing.

Compiles once, reuses across all iterations. Loads a target (shared library
via dlopen or standalone executable via fork+exec) and reports the child's
exit status and stderr.

Coverage is NOT carried over this protocol. The loader is started with
__AFL_SHM_ID / AFL_MAP_SIZE in its environment; every exec'd child inherits
them and afl_shim.c's constructor attaches to that segment on its own, so
the target writes edges straight into the parent fuzzer's SHM. The parent
resets the map before each RUN and reads it after — exactly as it does on
the direct_lite path. An earlier version round-tripped a bitmap through a
file, which was disconnected from the SHM the target actually wrote to.

Protocol (stdin/stdout binary):
  Argv:   "ARG <value>\n" (0..MAX_ARGS lines, before INIT) -- the
          executable's argv[1..]; none means `<target> <input_file>`.
          Values may hold spaces, not newlines (one line each).
  Init:   "INIT <target> <func> <input_file> <timeout>\n"
          NOTE: paths must not contain whitespace (%s sscanf).
  Run:    "RUN <len>\n<data>"
  Retune: "TIMEOUT <seconds>\n"        -> "TIMEOUT_OK <seconds>\n"
  Quit:   "QUIT\n"
  Reply:  "RC <rc> <err_len>\n<err>"
  Ready:  "READY <mode> [capability ...]\n"   (mode: forkserver|exec|dlopen)

<input_file> mirrors run_target_fast()'s temp file: the loader writes each
input there and execs `<target> <input_file>` with stdin redirected from it,
so targets that take argv[1] and targets that read stdin both see the data.

Execution modes (executable targets):
  forkserver — preferred. The target is exec'd ONCE; afl_shim.c's
               constructor then serves fork requests over fds 198/199, so
               each input costs a fork() from a fully initialised process
               rather than a fresh ELF load + linker + libc + ASAN init.
  fork+exec  — fallback for targets built without a forkserver-capable
               shim. One exec per input, i.e. no better than posix_spawn.

Return codes: >=0 exit status, -<signum> fatal signal, -1 timeout,
-2 loader-side failure.

Timeout enforcement:
  .so targets: the shim's __afl_guarded_call_timeout when the target exports
               it (also reports a crash as -sig); else sigsetjmp/siglongjmp
               via SIGALRM, deferred while the pc is in libc / libasan / vDSO.
  executables: fork+exec with SIGALRM — the handler SIGKILLs the child, and
               the timeout is reported as -1 rather than the -SIGKILL the
               status would otherwise show (which reads as a crash).
*/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* dl_iterate_phdr, REG_RIP */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <setjmp.h>
#include <fcntl.h>
#include <errno.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <link.h>
#include <ucontext.h>
#include <pthread.h>
#ifdef __GLIBC__
#include <gnu/libc-version.h>
#endif

/* Inputs arrive over the stdin pipe and are consumed immediately by
   read_bytes(), so there is no pipe-buffer deadlock and no need for the
   old 56KB cap. The ceiling only bounds the loader's own allocation; an
   oversized RUN is still drained in full so the protocol stays in sync. */
#define MAX_DATA (16 * 1024 * 1024)
/* Matches the 65536 that run_target_fast() reads back from its stderr pipe. */
#define MAX_ERR 65536
/* Testcase segment capacity; = __AFL_SHM_FUZZ_BYTES in afl_shim.c. */
#define SHM_FUZZ_BYTES (1u << 20)

typedef int (*fuzz_fn)(const uint8_t *, size_t);
/* afl_shim.c __afl_guarded_call_timeout: entry, data, size, budget in us. */
typedef int (*guard_fn)(fuzz_fn, const uint8_t *, size_t, uint64_t);

static fuzz_fn target_fn = NULL;
static guard_fn target_guard = NULL;
static int is_executable = 0;

static sigjmp_buf timeout_jmp;
static volatile sig_atomic_t timed_out = 0;

/* Read a line from stdin (up to newline, not including it).
   Uses raw read() syscall to avoid stdio buffering issues across fork(). */
static int read_line(char *buf, int maxlen) {
    int i = 0;
    while (i < maxlen - 1) {
        char c;
        ssize_t r = read(0, &c, 1);
        if (r <= 0 || c == '\n') break;
        buf[i++] = c;
    }
    buf[i] = '\0';
    return i;
}

/* Read exactly n bytes from stdin into buf (or discard them if buf is NULL).
   Discarding still consumes the bytes: leaving them in the pipe would
   desynchronise every subsequent command. */
static int read_bytes(uint8_t *buf, size_t n) {
    uint8_t sink[4096];
    size_t got = 0;
    while (got < n) {
        size_t want = n - got;
        ssize_t r;
        if (buf) {
            r = read(0, buf + got, want);
        } else {
            r = read(0, sink, want < sizeof(sink) ? want : sizeof(sink));
        }
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return 0;
        got += (size_t)r;
    }
    return 1;
}

/* Write exactly n bytes to stdout */
static void write_bytes(const uint8_t *buf, size_t n) {
    size_t written = 0;
    while (written < n) {
        ssize_t w = write(1, buf + written, n - written);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) break;
        written += w;
    }
}

static char target_path_global[256] = {0};
static char input_path[256] = {0};

/* argv for exec'd targets: [target, ARG..., NULL], or [target, input, NULL]. */
#define MAX_ARGS 64
#define MAX_LINE 4096
static char *exec_argv[MAX_ARGS + 2];
static int n_args = 0;

/* "ARG <value>" -> exec_argv[1 + n]; 0 when the table is full. */
static int add_arg(const char *value) {
    if (n_args >= MAX_ARGS) return 0;
    exec_argv[1 + n_args++] = strdup(value);
    return 1;
}

/* Finish exec_argv once target and input are known (after INIT). */
static void build_argv(void) {
    exec_argv[0] = target_path_global;
    if (n_args == 0) exec_argv[1 + n_args++] = input_path;
    exec_argv[1 + n_args] = NULL;
}
static int input_fd = -1;
static double timeout_seconds = 5.0;

/* alarm() takes whole seconds, so it cannot express the sub-second timeouts a
 * fast in-process target wants (a p99 exec of ~29ms suggests ~0.04s). Every
 * alarm() site below goes through this instead. Values are clamped to a 1ms
 * floor: setitimer with an all-zero it_value disarms the timer rather than
 * firing immediately, which would silently mean "no timeout at all". */
static void arm_timeout(double seconds) {
    struct itimerval tv;
    if (!(seconds > 0.0)) seconds = 5.0;
    if (seconds < 0.001) seconds = 0.001;
    tv.it_value.tv_sec = (time_t)seconds;
    tv.it_value.tv_usec = (suseconds_t)((seconds - (double)(time_t)seconds) * 1e6);
    tv.it_interval.tv_sec = 0;
    tv.it_interval.tv_usec = 0;
    setitimer(ITIMER_REAL, &tv, NULL);
}

static void disarm_timeout(void) {
    struct itimerval tv;
    tv.it_value.tv_sec = 0;
    tv.it_value.tv_usec = 0;
    tv.it_interval.tv_sec = 0;
    tv.it_interval.tv_usec = 0;
    setitimer(ITIMER_REAL, &tv, NULL);
}

/* ── Runtime deferral for the SIGALRM jump (targets without the shim) ──
 * A jump with the pc inside glibc's allocator or a shared ASAN runtime left
 * its lock held; the next malloc, the loader's own included, waited forever.
 * So an expiry there re-ticks every FAST_TICK_US until the pc leaves, at most
 * LIBC_DEFER_TICKS times (~205 ms), then jumps anyway (CPU-bound in libc).
 * A thread blocked in a syscall (sleep, read, futex wait) holds no allocator
 * lock and jumps at once: returning would only EINTR its sleep. A completed
 * one (ASAN's madvise under its region mutex) defers.
 * A stdio FILE lock held by the thread (blocked in a flush, or flockfile)
 * defers wherever the pc is: a jump leaked it, and any other thread using
 * that FILE then waited forever. Re-ticks every STDIO_TICK_US, at most
 * STDIO_DEFER_TICKS times (~1 s), then jumps anyway (a lock never released).
 * Same spans and constants as afl_shim.c's timer (__AFL_TIMEOUT_*). */
#define FAST_TICK_US      50
#define LIBC_DEFER_TICKS  4096
#define STDIO_TICK_US     1000
#define STDIO_DEFER_TICKS 1000

enum { RT_LIBC, RT_VDSO, RT_SAN, RT_SPANS };
static uintptr_t rt_lo[RT_SPANS], rt_hi[RT_SPANS];
static volatile sig_atomic_t libc_deferred = 0;
/* 1 from just before the timer is armed until the target returns. A tick
 * after that is spent: the loader's own disarm (setitimer) is libc code, and
 * the deferral took a tick there for the target in libc, re-armed past the
 * disarm, and the restored SIG_DFL then killed the loader with SIGALRM. */
static volatile sig_atomic_t in_target = 0;
static volatile sig_atomic_t stdio_deferred = 0;

/* dl_iterate_phdr argument: the object holding fn fills span rt. */
struct rt_span {
    uintptr_t fn;
    int rt;
};

/* Union of the executable PT_LOADs of the object holding span->fn. */
static int rt_phdr(struct dl_phdr_info *info, size_t size, void *arg) {
    (void)size;
    struct rt_span *span = arg;
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    int owns = 0;

    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD || !(ph->p_flags & PF_X)) continue;

        uintptr_t s = info->dlpi_addr + ph->p_vaddr, e = s + ph->p_memsz;
        if (span->fn >= s && span->fn < e) owns = 1;
        if (s < lo) lo = s;
        if (e > hi) hi = e;
    }
    if (!owns) return 0;

    /* ASAN linked into an executable: target code lives there too. */
    if (span->rt == RT_SAN && !info->dlpi_name[0]) return 1;
    rt_lo[span->rt] = lo;
    rt_hi[span->rt] = hi;
    return 1;
}

/* Once, after dlopen (a target's libasan.so is mapped by then). */
static void map_runtime_spans(void) {
    struct rt_span spans[RT_SPANS] = {
#ifdef __GLIBC__
        [RT_LIBC] = {(uintptr_t)&gnu_get_libc_version, RT_LIBC},
#endif
        [RT_VDSO] = {(uintptr_t)getauxval(AT_SYSINFO_EHDR), RT_VDSO},
        [RT_SAN]  = {(uintptr_t)dlsym(RTLD_DEFAULT, "__asan_report_present"), RT_SAN},
    };

    for (int i = 0; i < RT_SPANS; i++) {
        if (!spans[i].fn) continue;
        dl_iterate_phdr(rt_phdr, &spans[i]);
    }
}

/* Start of the runtime span holding pc; 0 = target code. */
static uintptr_t in_runtime(uintptr_t pc) {
    for (int i = 0; i < RT_SPANS; i++)
        if (pc - rt_lo[i] < rt_hi[i] - rt_lo[i]) return rt_lo[i];
    return 0;
}

/* Interrupted pc; 0 (never in a span) where unknown. */
static uintptr_t pc_of(void *uc) {
#if defined(__x86_64__)
    return (uintptr_t)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
    return (uintptr_t)((ucontext_t *)uc)->uc_mcontext.pc;
#else
    (void)uc;
    return 0;
#endif
}

/* Syscalls that park the thread: a restarted one holds no allocator lock.
 * Fast ones (mmap, madvise, munmap) are absent: ASAN issues them under its
 * region mutex, and a tick landing just before one also sees the pc on the
 * syscall instruction. Unlisted: defer, capped by LIBC_DEFER_TICKS.
 * futex is op-aware: only the waiting ops park (FUTEX_WAIT / WAIT_BITSET /
 * LOCK_PI); a fast FUTEX_WAKE / CMP_REQUEUE returning under a runtime lock
 * must defer like any other fast call (PR #568 review). */
static const long parking_nrs[] = {
    SYS_read, SYS_readv, SYS_pread64, SYS_nanosleep, SYS_clock_nanosleep,
    SYS_restart_syscall, SYS_ppoll, SYS_pselect6, SYS_epoll_pwait, SYS_wait4, SYS_waitid,
    SYS_accept, SYS_accept4, SYS_recvfrom, SYS_recvmsg, SYS_connect, SYS_rt_sigsuspend,
    SYS_rt_sigtimedwait, SYS_msgrcv, SYS_semtimedop, SYS_flock,
#ifdef SYS_poll
    SYS_poll, SYS_select, SYS_epoll_wait, SYS_pause,
#endif
};

#if defined(__x86_64__) || defined(__aarch64__)
#ifdef SYS_futex
static const long parking_futex_ops[] = {0 /* FUTEX_WAIT */, 6 /* LOCK_PI */, 9 /* WAIT_BITSET */};

static int parks_futex(void *uc) {
#    ifdef __x86_64__
    long op = (long)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RSI];
#    else
    long op = (long)((ucontext_t *)uc)->uc_mcontext.regs[1];
#    endif
    op &= 0x7f;  /* FUTEX_PRIVATE_FLAG, FUTEX_CLOCK_REALTIME are OR-ed in */
    for (size_t i = 0; i < sizeof parking_futex_ops / sizeof *parking_futex_ops; i++)
        if (parking_futex_ops[i] == op) return 1;
    return 0;
}
#    define PARKS_FUTEX_BODY \
        if (nr == SYS_futex) return parks_futex(uc);
#else
#    define PARKS_FUTEX_BODY
#endif

static int parks(void *uc, long nr) {
    PARKS_FUTEX_BODY
    (void)uc;
    for (size_t i = 0; i < sizeof parking_nrs / sizeof *parking_nrs; i++)
        if (parking_nrs[i] == nr) return 1;
    return 0;
}
#else
static int parks(void *uc, long nr) {
    (void)uc;
    for (size_t i = 0; i < sizeof parking_nrs / sizeof *parking_nrs; i++)
        if (parking_nrs[i] == nr) return 1;
    return 0;
}
#endif

/* The signal interrupted a blocking syscall: pc is on the syscall
 * instruction with a parking syscall pending restart (x86_64: RAX, aarch64:
 * x8). Past the instruction returning -EINTR the number is gone on x86_64
 * (RAX holds the return), so nothing there can be certified parked and it
 * defers; on aarch64 x8 survives, and the allowlist applies. Text bytes,
 * always readable; pc - 4 checked against the span start lo. */
static int blocked_in_syscall(void *uc, uintptr_t pc, uintptr_t lo) {
#if defined(__x86_64__)
    const uint8_t *p = (const uint8_t *)pc;   /* syscall = 0f 05 */
    long ret = (long)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RAX];
    if (p[0] == 0x0f && p[1] == 0x05) return parks(uc, ret);
    /* Just past a syscall returning -EINTR: the number is gone, but only an
     * interruptible wait returns -EINTR. Fast calls (mmap, madvise,
     * FUTEX_WAKE) never do, so this is a parked wait: jump. Deferring here
     * let an interrupted usleep() return before the deadline cut it. */
    return pc - 2 >= lo && p[-2] == 0x0f && p[-1] == 0x05 && ret == -EINTR;
#elif defined(__aarch64__)
    const uint32_t *p = (const uint32_t *)pc; /* svc #0 = d4000001 */
    long ret = (long)((ucontext_t *)uc)->uc_mcontext.regs[0];
    if (p[0] == 0xd4000001u) return parks(uc, (long)((ucontext_t *)uc)->uc_mcontext.regs[8]);
    /* x8 keeps the syscall number after return: the allowlist applies. */
    return pc - 4 >= lo && p[-1] == 0xd4000001u && ret == -EINTR
           && parks(uc, (long)((ucontext_t *)uc)->uc_mcontext.regs[8]);
#else
    (void)uc;
    (void)pc;
    (void)lo;
    return 1;   /* unknown arch: jump, as before the deferral */
#endif
}

#ifdef __GLIBC__
/* glibc's open FILEs, linked through _chain (libio's _IO_list_all), and the
 * layout of a FILE's _lock (_IO_lock_t, stable since 2.2.5). */
extern FILE *_IO_list_all;
struct io_lock {
    int lock;
    int cnt;
    void *owner;   /* THREAD_SELF == pthread_self() */
};
#define IO_USER_LOCK  0x8000   /* _IO_USER_LOCK: the FILE has no lock */
#define MAX_OPEN_FILES 4096    /* walk bound: a torn _chain cannot loop us */

/* 1 when this thread owns some open FILE's lock. Read-only walk; a FILE
 * being linked in right now is missed (fopen holds no FILE lock then). */
static int holds_stdio_lock(void) {
    void *self = (void *)pthread_self();
    FILE *f = _IO_list_all;
    for (int n = 0; f && n < MAX_OPEN_FILES; f = f->_chain, n++) {
        if (f->_flags & IO_USER_LOCK || !f->_lock) continue;
        if (((struct io_lock *)f->_lock)->owner == self) return 1;
    }
    return 0;
}
#else
#define holds_stdio_lock() 0
#endif

/* Re-tick period while a jump from here could leave a lock held; 0 = jump. */
static long defer_tick(void *uc) {
    if (holds_stdio_lock())
        return ++stdio_deferred <= STDIO_DEFER_TICKS ? STDIO_TICK_US : 0;

    uintptr_t pc = pc_of(uc), lo = in_runtime(pc);
    if (!lo || blocked_in_syscall(uc, pc, lo)) return 0;
    return ++libc_deferred <= LIBC_DEFER_TICKS ? FAST_TICK_US : 0;
}

/* SIGALRM handler for direct .so timeout — longjmps back to caller, unless
 * the pc is in a runtime (see above). setitimer is async-signal-safe. */
static void timeout_handler(int sig, siginfo_t *si, void *uc) {
    (void)sig;
    (void)si;
    if (!in_target) return;   /* the target returned: nothing left to cut */
    long tick_us = defer_tick(uc);
    if (tick_us) {
        struct itimerval tv = {.it_value = {.tv_sec = 0, .tv_usec = tick_us}};
        setitimer(ITIMER_REAL, &tv, NULL);
        return;
    }
    timed_out = 1;
    in_target = 0;
    siglongjmp(timeout_jmp, 1);
}

/* SIGKILL *pid*'s process group, else *pid* alone. Async-signal-safe.

   Every child leads its own group (setpgid in the child and the parent), so
   the group reaches what the target spawned. Killing only the pid let a
   Chalmers "Escaping the Fuzz" Listing 5 wrapper (main in a forked child)
   leave the grandchild running: it held the stderr pipe past the deadline
   and leaked. A target built against an older shim keeps its run children
   in the forkserver's group; -pid then fails with ESRCH and the fallback
   kills the child only, never the server. */
static void kill_tree(pid_t pid) {
    if (kill(-pid, SIGKILL) < 0) kill(pid, SIGKILL);
}

/* SIGALRM handler for fork/exec path — kills the child's tree, then waitpid reaps */
static pid_t exec_child_pid = -1;

static void exec_alarm_handler(int sig) {
    (void)sig;
    timed_out = 1;
    if (exec_child_pid > 0) {
        kill_tree(exec_child_pid);
    }
}

/* Stage *data* into the shared input file, rewound and truncated so the
   child sees exactly this input. Returns 0 on failure. */
/* Point the calling process's stdout at /dev/null.  Called in every child
   between fork() and exec().

   stdout is the loader's half of the RUN/RC protocol.  A target that prints
   anything at all inherits that fd and its output lands in the reply stream,
   where the adapter parses the target's own text as an "RC <rc> <err_len>"
   header, fails to match, and returns -2 for a run that in fact succeeded.
   The desync is silent and permanent for the rest of the session.

   /dev/null rather than the stderr pipe: ExecutionRunner.is_crash scans
   stderr for sanitizer reports, and folding stdout in would let ordinary
   target chatter be read as a crash. */
static void redirect_stdout_to_null(void) {
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull < 0) return;
    dup2(devnull, STDOUT_FILENO);
    if (devnull != STDOUT_FILENO) close(devnull);
}

/* {u32 len; u8 data[]} the target reads via __AFL_FUZZ_TEST_CASE_*;
   NULL unless the fuzzer set __AFL_SHM_FUZZ=1 (harness uses the macros). */
static uint8_t *shm_fuzz = NULL;

/* Create the testcase segment and export its id to the target. Marked for
   removal at once: Linux still lets the target attach it by id, and it is
   freed when the last process detaches, so a crash cannot leak it. */
static void setup_shm_fuzz(void) {
    const char *on = getenv("__AFL_SHM_FUZZ");
    if (!on || strcmp(on, "1") != 0) return;

    int id = shmget(IPC_PRIVATE, sizeof(uint32_t) + SHM_FUZZ_BYTES, IPC_CREAT | 0600);
    if (id < 0) return;
    void *p = shmat(id, NULL, 0);
    shmctl(id, IPC_RMID, NULL);
    if (p == (void *)-1) return;

    char idbuf[16];
    snprintf(idbuf, sizeof(idbuf), "%d", id);
    setenv("__AFL_SHM_FUZZ_ID", idbuf, 1);
    shm_fuzz = p;
}

static int stage_input(const uint8_t *data, size_t len) {
    if (shm_fuzz) {
        /* Truncate rather than overrun; the length word goes last. */
        uint32_t n = len > SHM_FUZZ_BYTES ? SHM_FUZZ_BYTES : (uint32_t)len;
        memcpy(shm_fuzz + sizeof(uint32_t), data, n);
        __atomic_store_n((uint32_t *)shm_fuzz, n, __ATOMIC_RELEASE);
        return 1;
    }
    if (input_fd < 0) return 0;
    if (lseek(input_fd, 0, SEEK_SET) < 0) return 0;
    size_t written = 0;
    while (written < len) {
        ssize_t w = write(input_fd, data + written, len - written);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return 0;
        written += (size_t)w;
    }
    if (ftruncate(input_fd, (off_t)len) < 0) return 0;
    return lseek(input_fd, 0, SEEK_SET) == 0;
}

/* Drain *fd* to EOF, keeping at most maxlen bytes. Reading to EOF before
   waitpid() matters: a child that writes more than the pipe buffer holds
   (an ASAN report runs to several KB) would otherwise block on write()
   while we block on waitpid(), and only the timeout would break the tie. */
/* One read() from fd into buf, keeping the LAST maxlen bytes: a sanitizer
   report is printed after whatever noise came first. Returns read()'s result. */
static ssize_t read_tail(int fd, uint8_t *buf, int maxlen, int *got) {
    if (*got < maxlen) {
        ssize_t r = read(fd, buf + *got, (size_t)(maxlen - *got));
        if (r > 0) *got += (int)r;
        return r;
    }

    uint8_t sink[4096];
    ssize_t r = read(fd, sink, sizeof(sink));
    if (r <= 0) return r;

    memmove(buf, buf + r, (size_t)(maxlen - r));
    memcpy(buf + maxlen - r, sink, (size_t)r);
    return r;
}

static int drain_stderr(int fd, uint8_t *buf, int maxlen) {
    int got = 0;
    while (1) {
        ssize_t r = read_tail(fd, buf, maxlen, &got);
        if (r < 0 && errno == EINTR) continue;  /* SIGALRM — keep draining */
        if (r <= 0) break;
    }
    return got;
}

/* ── Forkserver client ────────────────────────────────────────────────
 *
 * Mirrors afl_shim.c's __afl_start_forkserver(). The target is exec'd once
 * with the control pipes on AFL's fd numbers; from then on each input is a
 * 4-byte request and two 4-byte replies, with the fork happening inside the
 * already-initialised target.                                              */

#define AFL_FORKSRV_FD 198

static pid_t forksrv_pid = -1;
static int fsrv_ctl_fd = -1;   /* loader -> target: run one */
static int fsrv_st_fd = -1;    /* target -> loader: pid, then status */
static int fsrv_err_fd = -1;   /* target's stderr, held open for the session */
static int use_forksrv = 0;

/* Read exactly n bytes from a fd; 0 on short read/EOF. */
static int read_full(int fd, void *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, (uint8_t *)buf + got, n - got);
        if (r < 0 && errno == EINTR) {
            if (timed_out) return 0;
            continue;
        }
        if (r <= 0) return 0;
        got += (size_t)r;
    }
    return 1;
}

/* Drain whatever the target has written to its stderr pipe since the last
   call. The pipe outlives every child, so EOF never arrives and the
   read-to-EOF trick used by the fork+exec path does not apply; the child is
   already reaped by the time we get here, so everything it wrote is sitting
   in the buffer and a non-blocking drain is exact. */
static void drain_stderr_nonblock(uint8_t *buf, int maxlen, int *got) {
    while (1) {
        ssize_t r = read_tail(fsrv_err_fd, buf, maxlen, got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;   /* EAGAIN on an empty non-blocking pipe */
    }
}

/* Read the child's 4-byte status while draining its stderr: a child writing
   more than the pipe buffer blocks until it is read, and used to sit there
   until the timeout. Returns 0 on EOF, error or an interrupting timeout. */
static int read_status_draining(int *status, uint8_t *err, int *err_len) {
    struct pollfd fds[2] = {{fsrv_st_fd, POLLIN, 0}, {fsrv_err_fd, POLLIN, 0}};
    while (1) {
        if (poll(fds, 2, -1) < 0) {
            if (errno == EINTR && !timed_out) continue;
            return 0;
        }

        if (fds[1].revents & POLLIN) drain_stderr_nonblock(err, MAX_ERR, err_len);
        if (fds[0].revents) return read_full(fsrv_st_fd, status, 4);
    }
}

/* --rss-limit-mb (env __FUZZ_RSS_LIMIT_MB): cap the target's address space
   before exec. Unset or 0 = no limit. Never set for sanitizer targets. */
static void apply_rss_limit(void) {
    const char *v = getenv("__FUZZ_RSS_LIMIT_MB");
    long mb = v ? atol(v) : 0;
    if (mb <= 0) return;
    struct rlimit rl = {(rlim_t)mb << 20, (rlim_t)mb << 20};
    setrlimit(RLIMIT_AS, &rl);
}

/* Exec the target once and complete the forkserver handshake.
   Returns 1 if the target speaks the protocol, 0 to fall back. */
static int start_forkserver(void) {
    int ctl[2], st[2], errp[2];
    if (pipe(ctl) < 0) return 0;
    if (pipe(st) < 0) { close(ctl[0]); close(ctl[1]); return 0; }
    if (pipe(errp) < 0) {
        close(ctl[0]); close(ctl[1]); close(st[0]); close(st[1]);
        return 0;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(ctl[0]); close(ctl[1]); close(st[0]); close(st[1]);
        close(errp[0]); close(errp[1]);
        return 0;
    }

    if (pid == 0) {
        /* Opt in to the shim's forkserver loop.  This is set *here*, in the
           child, and nowhere else: afl_shim.c gates __afl_start_forkserver()
           on this variable, and every other place the shim gets loaded must
           not see it.  Putting it in the loader's own environment would make
           the dlopen() path below enter the forkserver loop and hang the
           loader, and would do the same to every run_executable() child. */
        setenv("__AFL_FORKSRV", "1", 1);
        /* Resolve every PLT slot once, before the fork loop, so children
           inherit bound slots instead of each re-resolving lazily. Child
           only: the fork+exec fallback would pay it on every exec. A
           caller's own value wins (overwrite = 0). */
        setenv("LD_BIND_NOW", "1", 0);
        setpgid(0, 0);
        dup2(ctl[0], AFL_FORKSRV_FD);
        dup2(st[1], AFL_FORKSRV_FD + 1);
        close(ctl[0]); close(ctl[1]);
        close(st[0]); close(st[1]);
        close(errp[0]);
        dup2(input_fd, STDIN_FILENO);
        dup2(errp[1], STDERR_FILENO);
        close(errp[1]);
        redirect_stdout_to_null();
        signal(SIGCHLD, SIG_DFL);
        signal(SIGALRM, SIG_DFL);
        apply_rss_limit();
        execv(target_path_global, exec_argv);
        _exit(127);
    }

    close(ctl[0]); close(st[1]); close(errp[1]);
    setpgid(pid, pid);   /* both sides: no window where kill_tree misses */

    /* Bound the handshake: a target without the forkserver runs to
       completion instead of answering, and we must not hang on it. */
    struct sigaction sa;
    sa.sa_handler = exec_alarm_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGALRM, &sa, NULL);
    timed_out = 0;
    exec_child_pid = -1;   /* do not let the handler kill the target here */
    arm_timeout(timeout_seconds);

    char hello[4];
    int ok = read_full(st[0], hello, 4);

    disarm_timeout();
    signal(SIGALRM, SIG_DFL);

    if (!ok) {
        kill_tree(pid);
        waitpid(pid, NULL, 0);
        close(ctl[1]); close(st[0]); close(errp[0]);
        return 0;
    }

    forksrv_pid = pid;
    fsrv_ctl_fd = ctl[1];
    fsrv_st_fd = st[0];
    fsrv_err_fd = errp[0];
    fcntl(fsrv_err_fd, F_SETFL, O_NONBLOCK);
    return 1;
}

/* Return code for a death by sig: -sig, or 128+sig for SIGHUP/SIGINT, whose
   -sig would read as the -1 timeout / -2 failure sentinels. */
static int signal_rc(int sig) {
    return (sig == SIGHUP || sig == SIGINT) ? 128 + sig : -sig;
}

static int run_forkserver(const uint8_t *data, size_t len, uint8_t *err, int *err_len) {
    *err_len = 0;
    if (!stage_input(data, len)) return -2;

    char cmd[4] = {0, 0, 0, 0};
    if (write(fsrv_ctl_fd, cmd, 4) != 4) return -2;

    pid_t child = -1;
    if (!read_full(fsrv_st_fd, &child, 4)) return -2;

    struct sigaction sa;
    sa.sa_handler = exec_alarm_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGALRM, &sa, NULL);
    timed_out = 0;
    exec_child_pid = child;   /* handler SIGKILLs this run's child only */
    arm_timeout(timeout_seconds);

    int status = 0;
    int ok = read_status_draining(&status, err, err_len);

    if (timed_out) {
        /* The handler killed the child; the forkserver still owes us the
           status of the corpse, and skipping it would desync the pipe. */
        if (!ok) ok = read_full(fsrv_st_fd, &status, 4);
    }

    disarm_timeout();
    signal(SIGALRM, SIG_DFL);
    exec_child_pid = -1;

    drain_stderr_nonblock(err, MAX_ERR, err_len);

    if (timed_out) return -1;
    if (!ok) return -2;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return signal_rc(WTERMSIG(status));
    return -2;
}

static int run_executable(const uint8_t *data, size_t len, uint8_t *err, int *err_len) {
    *err_len = 0;
    if (!stage_input(data, len)) return -2;

    int errfd[2];
    if (pipe(errfd) < 0) return -2;

    pid_t pid = fork();
    if (pid < 0) { close(errfd[0]); close(errfd[1]); return -2; }

    if (pid == 0) {
        setpgid(0, 0);
        close(errfd[0]);
        dup2(input_fd, STDIN_FILENO);
        dup2(errfd[1], STDERR_FILENO);
        close(errfd[1]);
        redirect_stdout_to_null();
        signal(SIGCHLD, SIG_DFL);
        signal(SIGALRM, SIG_DFL);
        /* exec_argv: `<target> <input>` by default (argv[1] = input, stdin =
           same file, as run_target_fast), or the ARG template. */
        apply_rss_limit();
        execv(target_path_global, exec_argv);
        _exit(127);
    }

    close(errfd[1]);
    setpgid(pid, pid);

    exec_child_pid = pid;
    timed_out = 0;
    struct sigaction sa;
    sa.sa_handler = exec_alarm_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  /* NO SA_RESTART — we want read()/waitpid() interrupted */
    sigaction(SIGALRM, &sa, NULL);
    arm_timeout(timeout_seconds);

    *err_len = drain_stderr(errfd[0], err, MAX_ERR);
    close(errfd[0]);

    int status = 0;
    int waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR && !timed_out);

    disarm_timeout();
    signal(SIGALRM, SIG_DFL);
    exec_child_pid = -1;

    if (timed_out) {
        /* The handler SIGKILL'd the child; reap it and report the timeout as
           -1. Reporting -SIGKILL instead would land in the crash codes and
           file every slow input as a fatal signal. */
        kill_tree(pid);
        waitpid(pid, NULL, 0);
        return -1;
    }
    if (waited < 0) return -2;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return signal_rc(WTERMSIG(status));
    return -2;
}

/* Shared library by extension, not execute permission: .so/.dylib files
   often have +x set but must be loaded via dlopen, not exec. Only truly
   standalone ELF binaries use the exec path. */
static int is_shared_lib(const char *path) {
    size_t tlen = strlen(path);
    if (tlen >= 3 && strcasecmp(path + tlen - 3, ".so") == 0) return 1;
    if (tlen >= 6 && strcasecmp(path + tlen - 6, ".dylib") == 0) return 1;
    if (tlen >= 4 && strcasecmp(path + tlen - 4, ".dll") == 0) return 1;
    return 0;
}

/* Exec path: open the staging file, try the forkserver handshake.
   Returns 0 on fatal error (already reported on stderr). */
static int setup_exec(void) {
    input_fd = open(input_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (input_fd < 0) {
        fprintf(stderr, "open input file failed: %s\n", input_path);
        return 0;
    }
    setup_shm_fuzz();
    use_forksrv = start_forkserver();
    if (!use_forksrv)
        fprintf(stderr, "forkserver handshake failed, using fork+exec\n");
    return 1;
}

/* dlopen path: resolve func_name into target_fn. Returns 0 on failure. */
static int setup_dlopen(const char *func_name) {
    void *handle = dlopen(target_path_global, RTLD_NOW);
    if (!handle) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 0;
    }
    target_fn = (fuzz_fn)dlsym(handle, func_name);
    if (!target_fn) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 0;
    }
    /* Shim-built target: its guard times out (and catches crashes) safely. */
    target_guard = (guard_fn)dlsym(handle, "__afl_guarded_call_timeout");
    map_runtime_spans();
    return 1;
}

/* TIMEOUT <seconds> reply; non-positive values keep the current deadline. */
static void retune_timeout(const char *arg) {
    double t = strtod(arg, NULL);
    if (t > 0.0) timeout_seconds = t;
    printf("TIMEOUT_OK %.6f\n", timeout_seconds);
    fflush(stdout);
}

/* recv_payload() outcomes. */
enum { PAYLOAD_OK, PAYLOAD_REJECTED, PAYLOAD_EOF };

/* Error reply for a RUN that cannot be executed. */
static void reply_reject(void) {
    printf("RC -2 0\n");
    fflush(stdout);
}

/* Read a RUN body of data_len bytes into *data, sized exactly data_len.
   REJECTED means a reply was already sent and the pipe is back in sync.
   Exact, not grow-only: after a 64-byte input an 8-byte one left in the
   64-byte block hides buf[8] from ASAN's redzone (stale bytes instead). */
static int recv_payload(long data_len, uint8_t **data, size_t *data_cap) {
    /* A zero-length input is a legitimate test case, and every RUN must
       produce exactly one reply regardless: `continue` here left the
       caller blocking on a reply that never came, and it tore the
       loader down and restarted it on the join timeout. */
    if (data_len < 0) {
        reply_reject();
        return PAYLOAD_REJECTED;
    }
    if (data_len > MAX_DATA) {
        /* Drain the payload anyway, then answer: skipping it silently
           would leave the body in the pipe and desync every later RUN. */
        read_bytes(NULL, (size_t)data_len);
        reply_reject();
        return PAYLOAD_REJECTED;
    }
    if (*data == NULL || (size_t)data_len != *data_cap) {
        /* malloc(0) still yields a redzoned block under ASAN. */
        free(*data);
        *data = malloc((size_t)data_len);
        *data_cap = *data ? (size_t)data_len : 0;
        if (!*data && data_len > 0) {
            read_bytes(NULL, (size_t)data_len);
            reply_reject();
            return PAYLOAD_REJECTED;
        }
    }
    if (data_len > 0 && !read_bytes(*data, (size_t)data_len)) return PAYLOAD_EOF;
    return PAYLOAD_OK;
}

/* Direct call with a timeout — no fork overhead.
   Shim-built targets go through the shim's guard: -1 timeout, -sig crash.
   NOTE: otherwise SIGSEGV in the target kills fuzz_loader. For crash
   isolation on such .so targets, use the persistent_loader adapter
   (which forks per-call) or compile with ASAN. The target's
   stderr is the loader's own stderr here, which the adapter
   drains separately — nothing to report back inline. */
static int run_direct(const uint8_t *data, size_t len) {
    if (target_guard) {
        uint64_t us = (uint64_t)(timeout_seconds * 1e6);
        return target_guard(target_fn, data, len, us ? us : 1);
    }

    int rc;
    struct sigaction sa_new, sa_old;
    sa_new.sa_sigaction = timeout_handler;
    sigemptyset(&sa_new.sa_mask);
    sa_new.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGALRM, &sa_new, &sa_old);

    timed_out = 0;
    libc_deferred = 0;
    stdio_deferred = 0;
    if (sigsetjmp(timeout_jmp, 1) == 0) {
        in_target = 1;
        arm_timeout(timeout_seconds);
        rc = target_fn(data, len);
        in_target = 0;
        disarm_timeout();
    } else {
        /* Longjmp from timeout_handler */
        rc = -1;
    }

    sigaction(SIGALRM, &sa_old, NULL);
    return rc;
}

/* Closing the control pipe makes the forkserver's read() return 0
   and the target exit on its own. */
static void stop_forkserver(void) {
    if (fsrv_ctl_fd >= 0) close(fsrv_ctl_fd);
    if (forksrv_pid > 0) {
        kill(forksrv_pid, SIGKILL);
        waitpid(forksrv_pid, NULL, 0);
    }
    if (fsrv_st_fd >= 0) close(fsrv_st_fd);
    if (fsrv_err_fd >= 0) close(fsrv_err_fd);
}

/* Command loop: RUN / TIMEOUT until QUIT or EOF on stdin. */
static void serve(void) {
    char line[512];
    uint8_t *data = NULL;
    size_t data_cap = 0;
    uint8_t err[MAX_ERR];

    while (1) {
        if (!read_line(line, sizeof(line))) break;
        if (strcmp(line, "QUIT") == 0) break;

        /* TIMEOUT <seconds> -- retune the deadline mid-run.
           The timeout arrives in INIT and every arm site reads this global,
           so updating it is the whole of the change. Without this the only
           way to retune was to tear the loader down and re-handshake, which
           discards the forkserver and its warmed target.
           It replies, rather than being fire-and-forget: an unrecognised
           command hits the `continue` below and is silently ignored, so a
           caller talking to an older loader would believe it had tightened
           a deadline that never moved -- the same silent substitution the
           atoi()/alarm() timeout bug was. The caller only sends this when
           READY advertised "retune", and then waits for TIMEOUT_OK. */
        if (strncmp(line, "TIMEOUT ", 8) == 0) {
            retune_timeout(line + 8);
            continue;
        }

        if (strncmp(line, "RUN ", 4) != 0) continue;

        long data_len = atol(line + 4);
        int got = recv_payload(data_len, &data, &data_cap);
        if (got == PAYLOAD_EOF) break;
        if (got == PAYLOAD_REJECTED) continue;

        int rc = -2;
        int err_len = 0;

        if (is_executable) {
            rc = use_forksrv ? run_forkserver(data, (size_t)data_len, err, &err_len)
                             : run_executable(data, (size_t)data_len, err, &err_len);
        } else if (target_fn) {
            rc = run_direct(data, (size_t)data_len);
        }

        printf("RC %d %d\n", rc, err_len);
        fflush(stdout);
        if (err_len > 0) write_bytes(err, (size_t)err_len);
    }

    free(data);
}

int main(void) {
    char line[MAX_LINE];

    /* Disable stdio buffering on stdin — fork() inherits the buffer and
       _exit() in the child discards the copy, losing read-ahead data. */
    setvbuf(stdin, NULL, _IONBF, 0);

    /* Optional ARG lines precede INIT. */
    if (!read_line(line, sizeof(line))) return 1;
    while (strncmp(line, "ARG ", 4) == 0) {
        if (!add_arg(line + 4)) {
            fprintf(stderr, "too many ARG lines (max %d)\n", MAX_ARGS);
            return 1;
        }
        if (!read_line(line, sizeof(line))) return 1;
    }
    char func_name[256];
    char timeout_str[16] = "5";
    sscanf(line, "INIT %255s %255s %255s %15s", target_path_global, func_name, input_path,
           timeout_str);
    /* strtod, not atoi: the sender may pass a fractional timeout, and atoi
     * truncated anything under one second to 0 -- which this fallback then
     * turned into 5s. A requested 0.04s silently became 5s, 125x larger and
     * the opposite of what tightening the timeout is for. */
    timeout_seconds = strtod(timeout_str, NULL);
    if (!(timeout_seconds > 0.0)) timeout_seconds = 5.0;

    build_argv();
    is_executable = !is_shared_lib(target_path_global);
    if (!(is_executable ? setup_exec() : setup_dlopen(func_name))) return 1;

    /* The mode is reported because it is otherwise externally invisible:
       forkserver and fork+exec produce byte-identical results over this
       protocol, so a silently-failing handshake degrades throughput with
       nothing observable to assert on.  The suffix is optional by protocol
       -- older callers compare the line against "READY" and still match on
       the first token. */
    /* Trailing space-separated capability tokens after the mode. Purely
       additive: callers that only compare the first token, or only read
       parts[1], are unaffected, and a caller that wants TIMEOUT can detect
       support instead of guessing from a binary it did not build. */
    printf("READY %s retune argv%s\n", is_executable ? (use_forksrv ? "forkserver" : "exec") : "dlopen",
           shm_fuzz ? " shmfuzz" : "");
    fflush(stdout);

    serve();

    if (use_forksrv) stop_forkserver();
    if (input_fd >= 0) close(input_fd);
    return 0;
}
