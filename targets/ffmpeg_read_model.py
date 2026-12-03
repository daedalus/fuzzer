"""Hand model of ffmpeg_read.c's per-call ownership, as a ``@tla.machine`` class.

One ``call`` entry is one ``fuzz_ffmpeg`` execution. ``self._step()`` marks every
point where the call may be abandoned (crash, exit or timeout jump through the
shim guard or fuzz_loader's SIGALRM longjmp); TLC explores a jump at each one.

    python tools/tla_extract.py ffmpeg_read --check [--c-drift]

Abandonment, per build (``_ph``, chosen once):

    private heap   everything this call allocated is reclaimed; pointers dangle
                   until fuzz_forget_abandoned_state() drops them next call
    plain          nothing is freed; the next call frees what the globals hold

Heap objects are three booleans: ``_X_ptr`` (global non-NULL), ``_X_live``
(memory valid), ``_X_cur`` (allocated by this call). One decoder slot stands for
g_decs; g_frame behaves as g_pkt. Not modeled: the pb-swap branch of
fuzz_open_input, io_buffer, IJON, phase timers, malloc_trim, network init
(FFmpeg is built --disable-network).

A context mid-open is held by g_fmt_opening and reclaimed next call with
avformat_free_context, unless FFmpeg's own failure free already began (its
av_opt_free NULLs protocol_whitelist, ``_wl``). Leaks left by design (``_opening``,
``_closing``): a jump before the whitelist is set, inside FFmpeg's free, or
between a global's clear and its free. Not modeled: FFmpeg's own locals stranded
mid-open (probe buffer, options copy), and plain non-ASAN builds reading the
freed struct after a jump in the last instructions of FFmpeg's free.
"""

from fuzzer_tool.core import tla


class _Jump(Exception):
    """The guard (or loader) jumped out of fuzz_ffmpeg."""


_B = tla.Kind.BOOL


@tla.machine(
    state={
        "_ph": _B,  # __AFL_PRIVATE_HEAP build
        "_host_alarm": _B,  # host had a SIGALRM handler at the first call
        "_dead": _B,  # a jump ended the process (host without SIGALRM recovers none)
        "_inited": _B,  # fuzz_phase_stats_initialized
        "_wd_on": _B,  # g_watchdog_ready && g_watchdog_enabled
        "_wd_armed": _B,  # the watchdog timer is armed
        "_abandoned": _B,  # __afl_ph_abandon_count() moved since g_abandon_seen
        "_io_ptr": _B,
        "_io_live": _B,
        "_io_cur": _B,
        "_avio_ptr": _B,
        "_avio_live": _B,
        "_avio_cur": _B,
        "_pkt_ptr": _B,
        "_pkt_live": _B,
        "_pkt_cur": _B,
        "_ref": _B,  # g_pkt holds a packet reference
        "_ref_live": _B,
        "_dec_ptr": _B,
        "_dec_live": _B,
        "_dec_cur": _B,
        "_fmt_ptr": _B,  # g_fmt_ctx: owns the context once avformat_open_input succeeded
        "_fmt_live": _B,
        "_fmt_cur": _B,
        "_open_ptr": _B,  # g_fmt_opening: the context avformat_open_input is building
        "_wl": _B,  # fmt_ctx->protocol_whitelist set (FFmpeg's free has not begun)
        "_dfree": _B,  # ghost: a free of dead memory
        "_uaf": _B,  # ghost: a read through dead memory
        "_opening": _B,  # ghost: a mid-open window where a jump leaks by design
        "_closing": _B,  # ghost: g_fmt_ctx cleared, avformat_close_input not yet done
        "_leak": _B,  # ghost: a jump dropped a built fmt_ctx no global owns (plain heap)
        "_overwrite": _B,  # ghost: the stream loop found its slot already open
    },
    invariants={
        "NoDoubleFree": "not self._dfree",
        "NoUseAfterFree": "not self._uaf",
        # A global may dangle only between an abandoned call and the next forget.
        "DanglingOnlyAbandoned": (
            "self._dead or self._abandoned or ((not self._io_ptr or self._io_live)"
            " and (not self._avio_ptr or self._avio_live)"
            " and (not self._pkt_ptr or self._pkt_live)"
            " and (not self._dec_ptr or self._dec_live)"
            " and (not self._fmt_ptr or self._fmt_live))"
        ),
        # Between calls the watchdog must be disarmed: a later fire _exit(124)s the host.
        "NoArmedIdle": "self._dead or not self._wd_armed",
        # A jump must not strand the demuxer context (unbounded over a campaign).
        "NoFmtLeak": "not self._leak",
        # The stream loop allocates into the slot unchecked: an open slot would leak.
        "SlotEmptyAtOpen": "not self._overwrite",
    },
    init=tla.Init.ASSUMED,
)
class FfmpegRead:
    """fuzz_ffmpeg() over its globals; the environment picks faults and outcomes."""

    def __init__(self):
        self._ph = False

    @tla.opaque(True, False)
    def _fault(self):
        """The call is abandoned here."""

    @tla.opaque(True, False)
    def _ok(self):
        """An allocation or FFmpeg call succeeds."""

    @tla.opaque(True, False)
    def _choose(self):
        """An environment choice fixed for the run."""

    def _step(self):
        if self._fault():
            raise _Jump()

    # ── heap ─────────────────────────────────────────────────────────

    def _free_io(self):
        if not self._io_live:
            self._dfree = True
        self._io_live = False

    def _free_avio(self):
        if not self._avio_live:
            self._dfree = True
        self._avio_live = False

    def _free_dec(self):
        if not self._dec_live:
            self._dfree = True
        self._dec_live = False

    def _free_fmt(self):
        if not self._fmt_live:
            self._dfree = True
        self._fmt_live = False

    def _reclaim(self):
        """__afl_ph_reclaim: free what this call allocated."""
        if self._io_cur:
            self._io_live = False
        if self._avio_cur:
            self._avio_live = False
        if self._pkt_cur:
            self._pkt_live = False
        if self._dec_cur:
            self._dec_live = False
        if self._fmt_cur:
            self._fmt_live = False
        self._ref_live = False  # packet data is always this call's

    # ── ffmpeg_read.c ────────────────────────────────────────────────

    @tla.entry(tla.Phase.SETUP)
    def start(self):
        """Build and host, fixed for the process."""
        if self._choose():
            self._ph = True
        if self._choose():
            self._host_alarm = True
        return True

    def _forget(self):
        """fuzz_forget_abandoned_state (private heap only)."""
        if not self._ph or not self._abandoned:
            return
        self._abandoned = False
        self._pkt_ptr = False
        self._ref = False
        self._io_ptr = False
        self._avio_ptr = False
        self._dec_ptr = False
        self._fmt_ptr = False
        self._open_ptr = False  # g_fmt_opening = NULL (forget)

    def _init_stats(self):
        """fuzz_init_phase_stats -> fuzz_watchdog_init: stands down under a host SIGALRM."""
        if self._inited:
            return
        self._inited = True
        if not self._host_alarm:
            self._wd_on = True

    def _arm(self):
        """fuzz_watchdog_arm_ns."""
        if self._wd_on:
            self._wd_armed = True

    def _cancel(self):
        """fuzz_cancel_watchdog."""
        self._wd_armed = False

    def _ensure(self):
        """fuzz_ensure_initialized."""
        if self._pkt_ptr:
            return True
        if not self._ok():
            return False
        self._pkt_ptr = True
        self._pkt_live = True
        self._pkt_cur = True
        self._ref = False
        return True

    def _pkt_unref(self):
        """av_packet_unref(g_pkt)."""
        if not self._pkt_live:
            self._uaf = True
        if self._ref:
            if not self._ref_live:
                self._dfree = True
            self._ref = False

    def _cleanup_decoders(self):
        """fuzz_cleanup_decoders."""
        if self._dec_ptr:
            self._free_decoder()

    def _free_decoder(self):
        """fuzz_free_decoder: clear the slot, then free."""
        self._dec_ptr = False
        self._step()
        self._free_dec()

    def _release_io(self):
        """fuzz_release_io_state."""
        if self._avio_ptr:
            self._avio_ptr = False  # g_avio_ctx = NULL
            self._step()
            self._free_avio()  # av_freep(&avio->buffer); avio_context_free(&avio)
        if self._io_ptr:
            self._io_ptr = False  # g_io_state = NULL
            self._step()
            self._free_io()  # av_free(io)

    def _reclaim_opening(self):
        """fuzz_reclaim_opening: free a context stranded mid-open, unless FFmpeg began to."""
        if not self._open_ptr:
            return
        self._open_ptr = False
        if not self._fmt_live:
            if self._ph:
                self._uaf = True  # no ASAN poison check: reads the freed struct
            return
        if not self._wl:
            return  # inside FFmpeg's free: leak, never re-free
        self._closing = True
        self._step()
        if not self._wl:
            self._dfree = True  # av_opt_free already freed the option strings
        self._free_fmt()  # avformat_free_context(fmt)
        self._closing = False

    def _close_input(self):
        """fuzz_close_input: reclaim a half-open context, close g_fmt_ctx, release I/O."""
        self._reclaim_opening()
        if self._fmt_ptr:
            self._fmt_ptr = False
            self._closing = True
            self._step()
            self._free_fmt()
            self._closing = False
        self._release_io()

    def _read_io(self):
        """FFmpeg reads through pb -> g_io_state."""
        if not self._avio_ptr or not self._io_ptr or not self._avio_live or not self._io_live:
            self._uaf = True

    def _open_input(self):
        """fuzz_open_input; True with g_fmt_ctx open."""
        self._close_input()  # also reclaims what a jumped call left open
        if not self._ok():
            return False
        self._io_ptr = True
        self._io_live = True
        self._io_cur = True
        self._step()
        if not self._ok():
            self._release_io()  # avio_alloc_context failed
            return False
        self._avio_ptr = True
        self._avio_live = True
        self._avio_cur = True
        self._step()
        if not self._ok():
            self._release_io()  # avformat_alloc_context failed
            return False
        self._fmt_live = True
        self._fmt_cur = True
        self._wl = False
        self._open_ptr = True  # g_fmt_opening = fmt_ctx
        self._opening = True
        self._step()  # before av_opt_set_dict: whitelist unset, leaks by design
        self._opening = False
        self._wl = True  # avformat_open_input: av_opt_set_dict
        self._read_io()  # probes through pb
        self._step()  # probe / read_header: the next call reclaims it
        if not self._ok():
            self._ffmpeg_free_failed()
            self._open_ptr = False  # g_fmt_opening = NULL
            self._release_io()
            return False
        self._open_ptr = False  # g_fmt_opening = NULL
        self._fmt_ptr = True  # g_fmt_ctx = fmt_ctx
        return True

    def _ffmpeg_free_failed(self):
        """avformat_open_input's failure path: avformat_free_context(s); *ps = NULL."""
        self._wl = False  # av_opt_free
        self._opening = True
        self._step()
        self._free_fmt()
        self._opening = False
        self._step()  # freed; g_fmt_opening still points at it

    def _open_decoder(self):
        """Per-stream decoder setup: alloc, open2, free on failure."""
        if self._dec_ptr:
            self._overwrite = True  # slot->ctx = avcodec_alloc_context3(...) over a live decoder
        if not self._ok():
            return
        self._dec_ptr = True
        self._dec_live = True
        self._dec_cur = True
        self._step()
        if not self._ok():
            self._free_decoder()  # avcodec_open2 failed

    def _packet(self):
        """One av_read_frame -> decode -> av_packet_unref iteration."""
        self._read_io()
        self._ref = True
        self._ref_live = True
        self._step()
        if self._dec_ptr and not self._dec_live:
            self._uaf = True
        self._step()
        self._pkt_unref()

    def _body(self):
        self._forget()
        self._init_stats()
        self._arm()  # fuzz_start_watchdog
        if not self._ensure():
            self._cancel()
            return
        self._step()
        self._pkt_unref()
        self._cleanup_decoders()
        self._step()

        if not self._open_input():
            self._cancel()
            return
        self._read_io()  # avformat_find_stream_info
        self._step()
        if not self._ok():
            self._close_input()
            self._cancel()
            return

        self._open_decoder()
        if self._ok():
            self._packet()
        if self._ok():
            self._packet()

        self._close_input()
        self._pkt_unref()
        self._cleanup_decoders()
        self._step()
        self._cancel()

    @tla.entry(tla.Phase.CALL, requires="not self._dead")
    def call(self):
        """fuzz_ffmpeg(buf, size >= 16)."""
        self._io_cur = False
        self._avio_cur = False
        self._pkt_cur = False
        self._dec_cur = False
        self._fmt_cur = False
        try:
            self._body()
        except _Jump:
            self._jumped()

    def _jumped(self):
        """After the jump: the host either dies or reclaims (private heap) or leaks."""
        if not self._host_alarm:
            self._dead = True
            return
        if self._ph:
            self._reclaim()
            self._abandoned = True
            return
        # Stranded by this call: built, unreclaimable, not in a by-design window.
        # (g_fmt_opening with the whitelist set: the next call reclaims it.)
        if (
            self._fmt_cur
            and self._fmt_live
            and not self._fmt_ptr
            and not (self._open_ptr and self._wl)
            and not self._opening
            and not self._closing
        ):
            self._leak = True
        self._opening = False
        self._closing = False


# ── C drift (tools/c_frontend.py) ──────────────────────────────────

C_SOURCE = "targets/ffmpeg_read.c"
C_VARS = {
    "g_io_state",
    "g_avio_ctx",
    "g_fmt_ctx",
    "g_fmt_opening",
    "g_open_opts",
    "g_pkt",
    "g_frame",
    "g_decs",
    "g_abandon_seen",
}
# Owned globals: freed only through a local copy after the global is cleared,
# or a jump between free and clear frees them again next call.
_OWNED = (
    "g_io_state",
    "g_avio_ctx",
    "g_fmt_ctx",
    "g_fmt_opening",
    "g_open_opts",
    "g_decs",
    "slot->ctx",
)
_FREES = (
    "av_free",
    "av_dict_free",
    "avformat_free_context",
    "av_freep",
    "avio_context_free",
    "avformat_close_input",
    "avcodec_free_context",
)
C_CALLS = {
    "av_free",
    "av_dict_free",
    "avformat_free_context",
    "av_freep",
    "avio_context_free",
    "avcodec_free_context",
    "avformat_close_input",
    "av_packet_unref",
    "fuzz_watchdog_arm_ns",
    "fuzz_watchdog_disarm",
}
_S, _C = "set", "call"
# function -> (effects, modeled?). Unmodeled entries are known gaps.
C_EFFECTS: dict[str, tuple[set[tuple[str, str]], bool]] = {
    "fuzz_ffmpeg": ({(_C, "av_packet_unref")}, True),
    "fuzz_open_input": (
        {
            (_C, "av_free"),
            (_C, "avformat_close_input"),
            (_S, "g_avio_ctx"),
            (_S, "g_io_state"),
            (_S, "g_fmt_ctx"),
            (_S, "g_fmt_opening"),
        },
        True,
    ),
    "fuzz_reclaim_opening": (
        {
            (_C, "av_dict_free"),
            (_C, "avformat_free_context"),
            (_S, "g_fmt_opening"),
            (_S, "g_open_opts"),
        },
        True,
    ),
    "fuzz_release_io_state": (
        {
            (_C, "av_free"),
            (_C, "av_freep"),
            (_C, "avio_context_free"),
            (_S, "g_avio_ctx"),
            (_S, "g_io_state"),
        },
        True,
    ),
    "fuzz_close_input": ({(_C, "avformat_close_input"), (_S, "g_fmt_ctx")}, True),
    "fuzz_free_decoder": ({(_C, "avcodec_free_context")}, True),
    "fuzz_ensure_initialized": ({(_S, "g_frame"), (_S, "g_pkt")}, True),
    "fuzz_forget_abandoned_state": (
        {
            (_S, "g_abandon_seen"),
            (_S, "g_avio_ctx"),
            (_S, "g_frame"),
            (_S, "g_io_state"),
            (_S, "g_pkt"),
            (_S, "g_fmt_ctx"),
            (_S, "g_fmt_opening"),
            (_S, "g_open_opts"),
        },
        True,
    ),
    "fuzz_start_watchdog": ({(_C, "fuzz_watchdog_arm_ns")}, True),
    "fuzz_cancel_watchdog": ({(_C, "fuzz_watchdog_disarm")}, True),
    # not modeled: the inner find_stream_info budget re-arms the same timer
    "fuzz_with_watchdog": ({(_C, "fuzz_watchdog_arm_ns"), (_C, "fuzz_watchdog_disarm")}, False),
}


def check_c(parsed) -> list[str]:
    """Drift between the model and the parsed C; empty when they agree."""
    bad: list[str] = []
    seen: set[str] = set()
    for name, defs in parsed.functions.items():
        for d in defs:
            eff = {(e.kind, e.name) for e in parsed.effects(d, C_VARS, C_CALLS)}
            if not eff:
                continue
            seen.add(name)
            if name not in C_EFFECTS:
                bad.append(
                    f"{name}: new function touches {sorted(eff)}; model it or list it in C_EFFECTS"
                )
            elif eff != C_EFFECTS[name][0]:
                want = C_EFFECTS[name][0]
                bad.append(f"{name}: effects changed, +{sorted(eff - want)} -{sorted(want - eff)}")
    bad += [f"{n}: in C_EFFECTS but gone or effect-free" for n in C_EFFECTS if n not in seen]
    bad += _frees_through_global(parsed)
    bad += _sentinel_before_free(parsed)
    return bad


def _sentinel_before_free(parsed) -> list[str]:
    """fuzz_reclaim_opening returns on a NULL protocol_whitelist before it frees (``_wl``)."""
    defs = parsed.functions.get("fuzz_reclaim_opening")
    if not defs:
        return []
    frees = parsed.calls_of(defs[0], "avformat_free_context")
    guard = "!fmt->protocol_whitelist"
    body = parsed.text(defs[0])
    at = body.find(guard)
    if not frees or at < 0 or defs[0].start_byte + at > frees[0].start_byte:
        return ["fuzz_reclaim_opening: no protocol_whitelist check before avformat_free_context"]
    return []


def _frees_through_global(parsed) -> list[str]:
    """A free whose argument names an owned global (model: clear, step, free)."""
    bad = []
    for name, defs in parsed.functions.items():
        for d in defs:
            for free in _FREES:
                for call in parsed.calls_of(d, free):
                    args = parsed.text(call.child_by_field_name("arguments"))
                    owned = [g for g in _OWNED if g in args]
                    if owned:
                        bad.append(f"{name}: {free}{args} frees through {owned[0]}; clear it first")
    return bad
