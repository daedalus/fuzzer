---- MODULE CrashPublish ----
\* Hand-written model of how one crash signature reaches disk. Not generated: the code
\* works on files and dicts, which tools/tla_extract.py drops. tests/test_crash_publish_model.py
\* runs TLC on it, runs mutated specs that must each fail a named invariant, and replays
\* the same scenarios (fault at every step) through the real code.
\*
\*   save_crash, _evict_crash          adapters/filesystem.py
\*   _publish_crash, _set_aside, _roll_back   (same file)
\*
\* Covers tests/test_regression_crash_write_atomic.py (staged all-or-nothing write),
\* _crash_evict_order.py (publish first, evict after, spare the new base),
\* _crash_file_protection.py (0444 / 0755 on every visible artifact).
\* Resume resync and hang dedup: the generated crash_publish / hang_dedup machines
\* (tools/tla_extract.py PY_MACHINES).
\*
\* One signature, two possible base names (the same-second collision is base = old base),
\* N artifacts per base (ShIdx is the reproducer script). A file is <<version, mode>>.
\*
\* Faults: an exception (ENOSPC) in a write or a rename runs the handlers in the code
\* (rollback, tmp cleanup, forget the signature). Kill (SIGKILL / OOM / power loss) stops
\* at any step and runs nothing; Kill = FALSE is the claim the code makes, Kill = TRUE the
\* witness for what it does not.
EXTENDS Naturals, FiniteSets

CONSTANTS N, ShIdx, MaxSaves, Kill

\* Bounds and the case each one reaches:
\*   N = 2       two artifacts: a set can be half-published
\*   Bases 2     a new base, or the same-second collision (base = old base)
\*   Sizes 2     "smaller trigger" needs a smaller size
\*   MaxSaves 3  every Reach_* witness is already reached at 2; 3 is margin
\* Assumed: a rollback rename never fails (no RollbackExc). Load-bearing:
\* tests/test_crash_publish_model.py::test_assumption_rollback_never_fails.
Idx   == 1..N
Bases == {1, 2}
Sizes == {1, 2}
Modes == {"ro", "rw", "x"}
Vers  == 1..MaxSaves
NONE  == <<0, "-">>
Files == {NONE} \cup (Vers \X Modes)
Slots == Bases \X Idx

\* behaviour flags: one mutant per flag (flipped by text replacement in the test)
StageFirst        == TRUE
PublishFirst      == TRUE
MemRollback       == TRUE
EvictSparesKeep   == TRUE
ChmodBeforeRename == TRUE
RollbackRestores  == TRUE
FullSetCheck      == TRUE

WantMode(k) == IF k = ShIdx THEN "x" ELSE "ro"
EmptyF == [s \in Slots |-> NONE]

VARIABLES disk, tmp, bak, pc, tb, ver, k, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz
vars == <<disk, tmp, bak, pc, tb, ver, k, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

Present(f)  == \E s \in Slots : f[s] # NONE
Complete(x) == \A i \in Idx : disk[<<x, i>>] # NONE
Empty(x)    == \A i \in Idx : disk[<<x, i>>] = NONE
Coherent(x) == \A i1, i2 \in Idx :
                  (disk[<<x, i1>>] # NONE /\ disk[<<x, i2>>] # NONE) =>
                      disk[<<x, i1>>][1] = disk[<<x, i2>>][1]
Quiet == pc \in {"idle", "failed"}

\* save_crash's on-disk check (_has_full_set); a mutant flips it back to "any file"
FullOnDisk(x) == IF FullSetCheck THEN Complete(x) ELSE ~Empty(x)

AfterPublish == IF rep /\ PublishFirst THEN "evict" ELSE "setmin"

Init == /\ disk = EmptyF /\ tmp = EmptyF /\ bak = EmptyF /\ snap = EmptyF
        /\ pc = "idle" /\ tb = 1 /\ ver = 0 /\ k = 1 /\ d = 0 /\ j = 0
        /\ rep = FALSE /\ prevKnown = FALSE /\ sigKnown = FALSE /\ minSz = 0
        /\ saves = 0 /\ sz = 1

\* classify_crash + the start of save_crash. Known and not smaller: nothing happens.
Save(s, b) ==
    /\ pc = "idle" /\ saves < MaxSaves
    /\ LET r == sigKnown /\ minSz # 0 /\ s < minSz IN
       /\ (~sigKnown \/ r)
       /\ prevKnown' = sigKnown /\ sigKnown' = TRUE
       /\ IF ~r /\ \E x \in Bases : FullOnDisk(x)
          THEN \* "pruned from memory but on disk": return False, the signature stays known
               UNCHANGED <<disk, tmp, bak, pc, tb, ver, k, d, j, rep, minSz, snap, saves, sz>>
          ELSE \* a half set (killed mid-publish) is replaced, then evicted like an old one
               /\ tb' = b /\ ver' = saves + 1 /\ saves' = saves + 1 /\ sz' = s
               /\ rep' = (r \/ Present(disk))
               /\ snap' = disk /\ k' = 1 /\ d' = 0
               /\ pc' = (IF (r \/ Present(disk)) /\ ~PublishFirst THEN "evict" ELSE "stage")
               /\ UNCHANGED <<disk, tmp, bak, j, minSz>>

\* _publish_crash, first loop: write a temp, chmod it
Stage ==
    /\ pc = "stage" /\ k <= N
    /\ IF StageFirst
       THEN tmp' = [tmp EXCEPT ![<<tb, k>>] = <<ver, IF ChmodBeforeRename THEN WantMode(k) ELSE "rw">>]
       ELSE tmp' = tmp
    /\ IF StageFirst THEN disk' = disk
       ELSE disk' = [disk EXCEPT ![<<tb, k>>] = <<ver, WantMode(k)>>]
    /\ IF k = N THEN (pc' = (IF StageFirst THEN "rename_a" ELSE AfterPublish)) /\ (k' = 1)
                ELSE (pc' = "stage") /\ (k' = k + 1)
    /\ UNCHANGED <<bak, tb, ver, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

StageExc ==
    /\ pc = "stage" /\ k <= N
    /\ pc' = "cleanup"
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* _set_aside: the existing artifact moves to .bak (nothing to keep when absent)
RenameA ==
    /\ pc = "rename_a"
    /\ bak' = IF disk[<<tb, k>>] # NONE THEN [bak EXCEPT ![<<tb, k>>] = disk[<<tb, k>>]] ELSE bak
    /\ disk' = [disk EXCEPT ![<<tb, k>>] = NONE]
    /\ d' = k /\ pc' = "rename_b"
    /\ UNCHANGED <<tmp, tb, ver, k, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

RenameAExc ==
    /\ pc = "rename_a"
    /\ pc' = "rollback" /\ j' = d
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* os.replace(tmp, final)
RenameB ==
    /\ pc = "rename_b"
    /\ disk' = [disk EXCEPT ![<<tb, k>>] = tmp[<<tb, k>>]]
    /\ tmp' = [tmp EXCEPT ![<<tb, k>>] = NONE]
    /\ IF ChmodBeforeRename
       THEN (IF k = N THEN (pc' = "drop") /\ (k' = 1) ELSE (pc' = "rename_a") /\ (k' = k + 1))
       ELSE (pc' = "chmod") /\ (k' = k)
    /\ UNCHANGED <<bak, tb, ver, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

RenameBExc ==
    /\ pc = "rename_b"
    /\ pc' = "rollback" /\ j' = d
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* mutant only: chmod after the file is already visible
Chmod ==
    /\ pc = "chmod"
    /\ disk' = [disk EXCEPT ![<<tb, k>>] = <<disk[<<tb, k>>][1], WantMode(k)>>]
    /\ IF k = N THEN (pc' = "drop") /\ (k' = 1) ELSE (pc' = "rename_a") /\ (k' = k + 1)
    /\ UNCHANGED <<tmp, bak, tb, ver, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* _roll_back: newest first, restore the set-aside file or drop the new one
Rollback ==
    /\ pc = "rollback" /\ j >= 1
    /\ IF bak[<<tb, j>>] # NONE /\ RollbackRestores
       THEN /\ disk' = [disk EXCEPT ![<<tb, j>>] = bak[<<tb, j>>]]
            /\ bak' = [bak EXCEPT ![<<tb, j>>] = NONE]
       ELSE /\ disk' = [disk EXCEPT ![<<tb, j>>] = NONE] /\ bak' = bak
    /\ j' = j - 1
    /\ UNCHANGED <<tmp, pc, tb, ver, k, d, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

RollbackDone ==
    /\ pc = "rollback" /\ j = 0
    /\ pc' = "cleanup"
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* temps unlinked, then save_crash forgets the signature (the except handler)
Cleanup ==
    /\ pc = "cleanup"
    /\ tmp' = EmptyF
    /\ sigKnown' = IF MemRollback THEN prevKnown ELSE sigKnown
    /\ pc' = "failed"
    /\ UNCHANGED <<disk, bak, tb, ver, k, d, j, rep, prevKnown, minSz, snap, saves, sz>>

Continue ==
    /\ pc = "failed" /\ pc' = "idle"
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* every rename landed: drop the .bak files
Drop ==
    /\ pc = "drop"
    /\ bak' = [bak EXCEPT ![<<tb, k>>] = NONE]
    /\ IF k = N THEN (pc' = AfterPublish) /\ (k' = 1) ELSE (pc' = "drop") /\ (k' = k + 1)
    /\ UNCHANGED <<disk, tmp, tb, ver, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* _evict_crash: unlink the files of the cluster, one at a time, sparing the new base
Evict ==
    /\ pc = "evict"
    /\ LET E == {s \in Slots : disk[s] # NONE /\ (s[1] # tb \/ ~EvictSparesKeep)} IN
       IF E # {}
       THEN \E s \in E : (disk' = [disk EXCEPT ![s] = NONE]) /\ (pc' = "evict") /\ (k' = k)
       ELSE (disk' = disk) /\ (pc' = (IF PublishFirst THEN "setmin" ELSE "stage")) /\ (k' = 1)
    /\ UNCHANGED <<tmp, bak, tb, ver, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

SetMin ==
    /\ pc = "setmin"
    /\ minSz' = sz /\ pc' = "idle"
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, j, rep, prevKnown, sigKnown, snap, saves, sz>>

\* _prune_crash_data: the signature leaves memory, the files stay
Prune ==
    /\ pc = "idle" /\ sigKnown
    /\ sigKnown' = FALSE /\ minSz' = 0
    /\ UNCHANGED <<disk, tmp, bak, pc, tb, ver, k, d, j, rep, prevKnown, snap, saves, sz>>

\* the process dies: nothing runs, memory is gone, disk keeps what it had
Die ==
    /\ Kill /\ pc \in {"stage", "rename_a", "rename_b", "chmod", "drop", "evict", "setmin",
                       "rollback", "cleanup"}
    /\ pc' = "dead" /\ sigKnown' = FALSE /\ minSz' = 0
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, j, rep, prevKnown, snap, saves, sz>>

Restart ==
    /\ pc = "dead" /\ pc' = "idle"
    /\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

\* The MaxSaves bound is spent: idle may stutter (a model bound, not a halt of the code).
Exhausted == pc = "idle" /\ saves = MaxSaves /\ UNCHANGED vars

Next == \/ \E s \in Sizes, b \in Bases : Save(s, b)
        \/ Stage \/ StageExc \/ RenameA \/ RenameAExc \/ RenameB \/ RenameBExc \/ Chmod
        \/ Rollback \/ RollbackDone \/ Cleanup \/ Continue \/ Drop \/ Evict \/ SetMin
        \/ Prune \/ Die \/ Restart \/ Exhausted

Spec == Init /\ [][Next]_vars

\* Liveness (CrashPublishLive.cfg / CrashPublishLiveWorkOnly.cfg). Fairness per action, so
\* the pair names the steps SaveEnds rests on: the work, then the exits SetMin / Cleanup.
WorkFair == /\ WF_vars(Stage) /\ WF_vars(RenameA) /\ WF_vars(RenameB) /\ WF_vars(Chmod)
            /\ WF_vars(Drop) /\ WF_vars(Evict) /\ WF_vars(Rollback) /\ WF_vars(RollbackDone)
WorkOnlySpec == Spec /\ WorkFair
LiveSpec     == WorkOnlySpec /\ WF_vars(SetMin) /\ WF_vars(Cleanup)

\* a started save ends: published (idle) or rolled back (failed). Kill = FALSE only.
SaveEnds == (pc \notin {"idle", "failed", "dead"}) ~> (pc \in {"idle", "failed"})

TypeOK == /\ disk \in [Slots -> Files] /\ tmp \in [Slots -> Files] /\ bak \in [Slots -> Files]
          /\ sigKnown \in BOOLEAN /\ minSz \in 0..2

\* every visible artifact is read-only (script: executable), at every step
ModesOK == \A s \in Slots : disk[s] # NONE => disk[s][2] = WantMode(s[2])

\* quiescent: a base is a full set or nothing, and all of one save
QuiescentNoPartial == Quiet => \A x \in Bases : Complete(x) \/ Empty(x)
QuiescentCoherent  == Quiet => \A x \in Bases : Coherent(x)

\* a failed save leaves disk as it found it, nothing staged or set aside
FailureLeavesOld == (pc = "failed") => (disk = snap /\ tmp = EmptyF /\ bak = EmptyF)

\* a signature in memory has a full reproducer on disk
KnownImpliesReproducer == (Quiet /\ sigKnown) => \E x \in Bases : Complete(x)

\* the smaller trigger replaces the old cluster: one cluster on disk
OneClusterOnDisk == (pc = "idle" /\ saves > 0) => Cardinality({x \in Bases : ~Empty(x)}) <= 1

\* no dot-file left behind
NoLeftovers == Quiet => (tmp = EmptyF /\ bak = EmptyF)

\* a reader never sees a half-published set (holds only where renames are atomic as a group)
AtomicVisibility == \A x \in Bases : Complete(x) \/ Empty(x)

\* ---- reachability witnesses (CrashPublishReach.cfg) ----
\* Each must be VIOLATED: the violation proves the guard of an invariant above is entered,
\* in the case that matters, so that invariant is not passing vacuously.
\*   FailureLeavesOld        -> Reach_Failed, Reach_FailedOverOld, Reach_RollbackRestores
\*   KnownImpliesReproducer  -> Reach_KnownQuiet
\*   OneClusterOnDisk        -> Reach_ReplacedNewBase, Reach_ReplacedSameBase
\*   QuiescentNoPartial / QuiescentCoherent / NoLeftovers: guard Quiet is Init, so the
\*   witnesses above (all quiet states) cover them.
OtherBase(b) == 3 - b
Reach_Failed           == ~(pc = "failed")
Reach_FailedOverOld    == ~(pc = "failed" /\ Present(snap))
Reach_RollbackRestores == ~(pc = "rollback" /\ j >= 1 /\ bak[<<tb, j>>] # NONE)
Reach_KnownQuiet       == ~(Quiet /\ sigKnown /\ saves >= 1)
Reach_ReplacedNewBase  == ~(pc = "idle" /\ rep /\ \E i \in Idx : snap[<<OtherBase(tb), i>>] # NONE)
Reach_ReplacedSameBase == ~(pc = "idle" /\ rep /\ \E i \in Idx : snap[<<tb, i>>] # NONE)

====
