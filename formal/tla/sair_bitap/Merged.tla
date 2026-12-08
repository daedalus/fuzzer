------------------------------ MODULE Merged -------------------------------
(* Merged kernel near_matches(d, t, k, lo) and its wrappers:               *)
(*   near  : lo=1, size gate        pigeon: lo=1, filter only (None ok)   *)
(*   scan  : lo=1, numpy only       bitap : lo=0, size gate               *)
EXTENDS NearCommon
CONSTANTS Cap, MaxLen, MinPiece   \* PIGEON_MAX_CANDIDATES/_MAX_LEN/_MIN_PIECE
VARIABLES w, d, t, k, pc, todo, cands, j, miss, out, outNone
vars == <<w, d, t, k, pc, todo, cands, j, miss, out, outNone>>
m == Len(t)
lo == IF w = "bitap" THEN 0 ELSE 1
Last == Len(d) - m
n == Len(d) - m + 1
Size == FloorDiv(m, k + 1)

Init == /\ w \in {"near", "pigeon", "scan", "bitap"}
        /\ d \in Words(MaxN) /\ t \in Words(MaxM) /\ k \in Ks
        /\ pc = "guard" /\ todo = {} /\ cands = {} /\ j = 0 /\ miss = <<>>
        /\ out = {} /\ outNone = FALSE

ToScan == pc' = "loop" /\ j' = 0 /\ miss' = [i \in 0..(n - 1) |-> 0]

\* Shared guard: every wrapper is total.
Guard == /\ pc = "guard"
         /\ IF m = 0 \/ k < lo \/ Len(d) < m THEN pc' = "done" /\ UNCHANGED <<j, miss>>
            ELSE IF w = "scan" THEN ToScan
            ELSE pc' = "gate" /\ UNCHANGED <<j, miss>>
         /\ UNCHANGED <<w, d, t, k, todo, cands, out, outNone>>

Gate == /\ pc = "gate"
        /\ IF w = "pigeon" \/ Len(d) <= MaxLen \/ Size >= MinPiece
           THEN pc' = "pieces" /\ UNCHANGED <<j, miss>>
           ELSE ToScan
        /\ UNCHANGED <<w, d, t, k, todo, cands, out, outNone>>

\* No usable pieces: pigeon wrapper reports None, the kernel scans.
Decline == IF w = "pigeon" THEN pc' = "done" /\ outNone' = TRUE /\ UNCHANGED <<j, miss>>
           ELSE ToScan /\ UNCHANGED outNone

Pieces == /\ pc = "pieces"
          /\ IF Size = 0 \/ \E p \in Cuts(t, k, Size) : IsRun(t, p)
             THEN Decline /\ UNCHANGED todo
             ELSE pc' = "collect" /\ todo' = Cuts(t, k, Size) /\ UNCHANGED <<j, miss, outNone>>
          /\ UNCHANGED <<w, d, t, k, cands, out>>

Collect == /\ pc = "collect" /\ todo # {}
           /\ \E p \in todo :
                LET new == cands \cup {i - p[1] : i \in {i \in Occ(d, t, p[1], p[2]) :
                                                        0 <= i - p[1] /\ i - p[1] <= Last}}
                IN /\ todo' = todo \ {p}
                   /\ cands' = new
                   /\ IF Cardinality(new) > Cap THEN Decline
                      ELSE UNCHANGED <<pc, j, miss, outNone>>
           /\ UNCHANGED <<w, d, t, k, out>>

EndCollect == /\ pc = "collect" /\ todo = {} /\ pc' = "verify"
              /\ UNCHANGED <<w, d, t, k, todo, cands, j, miss, out, outNone>>

Verify == /\ pc = "verify"
          /\ out' = {s \in cands : lo <= Ham(d, t, s) /\ Ham(d, t, s) <= k}
          /\ pc' = "done"
          /\ UNCHANGED <<w, d, t, k, todo, cands, j, miss, outNone>>

Step == /\ pc = "loop" /\ j < m
        /\ miss' = [i \in 0..(n - 1) |-> miss[i] + (IF d[i + j] # t[j] THEN 1 ELSE 0)]
        /\ j' = j + 1
        /\ UNCHANGED <<w, d, t, k, pc, todo, cands, out, outNone>>

Finish == /\ pc = "loop" /\ j = m
          /\ out' = {i \in 0..(n - 1) : miss[i] >= lo /\ miss[i] <= k}
          /\ pc' = "done"
          /\ UNCHANGED <<w, d, t, k, todo, cands, j, miss, outNone>>

Work == Guard \/ Gate \/ Pieces \/ Collect \/ EndCollect \/ Verify \/ Step \/ Finish
Halt == pc = "done" /\ UNCHANGED vars
Next == Work \/ Halt
Fair == Init /\ [][Next]_vars /\ WF_vars(Work)

Correct == (pc = "done" /\ ~outNone) => out = Want(d, t, k, lo)
NoneOnlyPigeon == outNone => w = "pigeon"
PigeonLemma == pc = "verify" => Want(d, t, k, lo) \subseteq cands
LoopInv == pc = "loop" =>
    \A i \in 0..(n - 1) : miss[i] = Cardinality({x \in 0..(j - 1) : d[i + x] # t[x]})
Total == pc \in {"guard", "gate", "pieces", "collect", "verify", "loop", "done"}  \* no error state
Terminates == <>(pc = "done")
Vacuous == ~(pc = "verify" /\ Want(d, t, k, 1) # {})   \* violated = a reachable state verifies a real near-hit (non-vacuity witness)
=============================================================================
