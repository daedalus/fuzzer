------------------------- MODULE KillChildren -------------------------
(* Hand-written model of the SIGTERM/SIGINT teardown in services/fuzzer.py
   (_kill_children) against the tracked-pid set in adapters/process.py
   (_TRACKED_PIDS + _TRACKED_PIDS_LOCK). tools/tla_extract.py cannot express
   a handler that interrupts its own thread, so this is a separate module.

   Threads of control: main (spawn/track loop), worker (takes the lock
   briefly, e.g. an _untrack), and the handler, which runs ON the main
   thread: main is suspended for as long as it runs (hpc # "idle").

   Constants
     PlainLock  TRUE = threading.Lock (the old bug), FALSE = RLock (current)
     Guard      TRUE = the own_pgid check in _kill_children
     LockFree   TRUE = _child_pids() takes no lock (current): the handler
                never waits on _TRACKED_PIDS_LOCK
     Fixed      TRUE = a guarded (pre-setsid) live direct child is killed by
                pid alone instead of skipped (current). A reused pid is not
                our child, so it is left alone; that case is not modeled
                as a kill.
     N          children the main loop may spawn

   Abstractions: set.add / list(set) are single C calls, so each is one
   atomic step (a torn read of the set is not modeled). grp "parent" stands
   for "getpgid(pid) == fuzzer's own pgid": recorded before setsid, or pid
   reused. Run:  java -cp tla2tools.jar tlc2.TLC -config X.cfg KillChildren *)
EXTENDS Naturals, FiniteSets

CONSTANTS PlainLock, Guard, LockFree, Fixed, N
Pids == 1..N

VARIABLES alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled,
          mpc, cur, mdepth, wHolds, wpc,
          hpc, hsnap, hcur, hgp
vars == <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled,
          mpc, cur, mdepth, wHolds, wpc, hpc, hsnap, hcur, hgp>>

Init == /\ alive = [p \in Pids |-> FALSE]
        /\ grp = [p \in Pids |-> "none"]
        /\ spawned = {} /\ tracked = {}
        /\ shutdown = FALSE /\ sig = FALSE /\ atexitDone = FALSE /\ fkilled = FALSE
        /\ mpc = "spawn" /\ cur = 1 /\ mdepth = 0 /\ wHolds = FALSE /\ wpc = "w0"
        /\ hpc = "idle" /\ hsnap = {} /\ hcur = 0 /\ hgp = "none"

MainFree == hpc = "idle"
LockFreeForMain == ~wHolds /\ mdepth = 0

(* ---- main thread: spawn, then track under the lock ---- *)
Spawn == /\ MainFree /\ mpc = "spawn"
         /\ alive' = [alive EXCEPT ![cur] = TRUE]
         /\ grp' = [grp EXCEPT ![cur] = "parent"]
         /\ spawned' = spawned \cup {cur}
         /\ mpc' = "acq"
         /\ UNCHANGED <<tracked, shutdown, sig, atexitDone, fkilled, cur, mdepth, wHolds, wpc, hpc, hsnap, hcur, hgp>>
TAcq == /\ MainFree /\ mpc = "acq" /\ LockFreeForMain
        /\ mdepth' = 1 /\ mpc' = "add"
        /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, cur, wHolds, wpc, hpc, hsnap, hcur, hgp>>
TAdd == /\ MainFree /\ mpc = "add"
        /\ tracked' = tracked \cup {cur} /\ mpc' = "rel"
        /\ UNCHANGED <<alive, grp, spawned, shutdown, sig, atexitDone, fkilled, cur, mdepth, wHolds, wpc, hpc, hsnap, hcur, hgp>>
TRel == /\ MainFree /\ mpc = "rel"
        /\ mdepth' = 0 /\ mpc' = "chk"
        /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, cur, wHolds, wpc, hpc, hsnap, hcur, hgp>>
Chk  == /\ MainFree /\ mpc = "chk"          \* while not _shutdown
        /\ IF shutdown \/ cur = N THEN /\ mpc' = "exit" /\ cur' = cur
           ELSE /\ mpc' = "spawn" /\ cur' = cur + 1
        /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mdepth, wHolds, wpc, hpc, hsnap, hcur, hgp>>
AtExit == /\ MainFree /\ mpc = "exit" /\ ~atexitDone      \* atexit.register(_kill_children)
          /\ atexitDone' = TRUE /\ hpc' = "shut"
          /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, fkilled, mpc, cur, mdepth, wHolds, wpc, hsnap, hcur, hgp>>
Finish == /\ MainFree /\ mpc = "exit" /\ atexitDone /\ mpc' = "end"
          /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, cur, mdepth, wHolds, wpc, hpc, hsnap, hcur, hgp>>

(* ---- worker: holds the lock for a moment ---- *)
WAcq == /\ wpc = "w0" /\ mdepth = 0 /\ ~wHolds /\ wHolds' = TRUE /\ wpc' = "w1"
        /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, mdepth, hpc, hsnap, hcur, hgp>>
WRel == /\ wpc = "w1" /\ wHolds' = FALSE /\ wpc' = "wdone"
        /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, mdepth, hpc, hsnap, hcur, hgp>>

(* ---- children ---- *)
Setsid(p) == /\ alive[p] /\ grp[p] = "parent" /\ mpc # "end"
             /\ grp' = [grp EXCEPT ![p] = "own"]
             /\ UNCHANGED <<alive, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, mdepth, wHolds, wpc, hpc, hsnap, hcur, hgp>>
Exit(p)   == /\ alive[p] /\ mpc # "end"
             /\ alive' = [alive EXCEPT ![p] = FALSE]
             /\ UNCHANGED <<grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, mdepth, wHolds, wpc, hpc, hsnap, hcur, hgp>>

(* ---- the signal, and the handler body (_kill_children) ---- *)
Signal == /\ ~sig /\ hpc = "idle" /\ mpc \notin {"exit", "end"}
          /\ sig' = TRUE /\ hpc' = "shut"
          /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, atexitDone, fkilled, mpc, cur, mdepth, wHolds, wpc, hsnap, hcur, hgp>>
HShut == /\ hpc = "shut" /\ shutdown' = TRUE /\ hpc' = "acq"      \* _shutdown = True
         /\ UNCHANGED <<alive, grp, spawned, tracked, sig, atexitDone, fkilled, mpc, cur, mdepth, wHolds, wpc, hsnap, hcur, hgp>>
HAcq  == /\ hpc = "acq"
         /\ IF LockFree THEN /\ mdepth' = mdepth /\ hpc' = "snap"     \* no lock taken
            ELSE /\ ~wHolds
                 /\ IF PlainLock THEN mdepth = 0 ELSE TRUE   \* RLock: same thread re-enters
                 /\ mdepth' = mdepth + 1 /\ hpc' = "snap"
         /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, wHolds, wpc, hsnap, hcur, hgp>>
HSnap == /\ hpc = "snap" /\ hsnap' = tracked /\ hpc' = "rel"     \* list(_TRACKED_PIDS)
         /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, mdepth, wHolds, wpc, hcur, hgp>>
HRel  == /\ hpc = "rel" /\ hpc' = "pick"
         /\ mdepth' = IF LockFree THEN mdepth ELSE mdepth - 1
         /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, wHolds, wpc, hsnap, hcur, hgp>>
HPick == /\ hpc = "pick"
         /\ \/ /\ hsnap = {} /\ hpc' = "idle" /\ UNCHANGED <<hsnap, hcur>>
            \/ \E p \in hsnap : hcur' = p /\ hsnap' = hsnap \ {p} /\ hpc' = "pg"
         /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, mdepth, wHolds, wpc, hgp>>
HPg   == /\ hpc = "pg"                                   \* os.getpgid(pid)
         /\ IF alive[hcur] THEN /\ hgp' = grp[hcur] /\ hpc' = "kill"
            ELSE /\ hgp' = hgp /\ hpc' = "pick"          \* ProcessLookupError suppressed
         /\ UNCHANGED <<alive, grp, spawned, tracked, shutdown, sig, atexitDone, fkilled, mpc, cur, mdepth, wHolds, wpc, hsnap, hcur>>
HKill == /\ hpc = "kill" /\ hpc' = "pick"                \* os.killpg(pgid, SIGKILL)
         /\ IF hgp = "parent"
               THEN IF Guard
                       THEN IF Fixed THEN /\ alive' = [alive EXCEPT ![hcur] = FALSE]   \* os.kill(pid)
                                          /\ UNCHANGED fkilled
                            ELSE UNCHANGED <<alive, fkilled>>                          \* continue (leak)
                    ELSE /\ fkilled' = TRUE /\ UNCHANGED alive      \* kills the fuzzer's own group
               ELSE /\ alive' = [alive EXCEPT ![hcur] = FALSE] /\ UNCHANGED fkilled
         /\ UNCHANGED <<grp, spawned, tracked, shutdown, sig, atexitDone, mpc, cur, mdepth, wHolds, wpc, hsnap, hcur, hgp>>

Done == mpc = "end"
Next == \/ Spawn \/ TAcq \/ TAdd \/ TRel \/ Chk \/ AtExit \/ Finish \/ WAcq \/ WRel
        \/ \E p \in Pids : Setsid(p) \/ Exit(p)
        \/ Signal \/ HShut \/ HAcq \/ HSnap \/ HRel \/ HPick \/ HPg \/ HKill
        \/ (Done /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars

(* ---- properties ---- *)
FuzzerSurvives == ~fkilled
LeakFree == Done => \A p \in spawned : ~alive[p]
HeldOnlyMidSection == (mdepth > 0) => mpc \in {"add", "rel"} \/ hpc \in {"snap", "rel"}

(* ---- reachability witnesses (KillChildrenReach.cfg): each must be VIOLATED ----
   LeakFree           -> Reach_Done, Reach_DoneWithChildren
   Fixed branch       -> Reach_KillPreSetsid: the handler reaches a live pre-setsid child
   HeldOnlyMidSection -> Reach_SignalMidSection: the signal lands while main holds the lock *)
Reach_Done             == ~Done
Reach_DoneWithChildren == ~(Done /\ spawned # {})
Reach_KillPreSetsid    == ~(hpc = "kill" /\ hgp = "parent")
Reach_SignalMidSection == ~(mdepth > 0 /\ hpc # "idle")
=====================================================================
