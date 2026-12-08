------------------------------ MODULE Pigeon -------------------------------
(* Original _pieces + _pigeon: k+1 cuts, bytes.find candidates, verify.    *)
EXTENDS NearCommon
CONSTANT Cap                                   \* PIGEON_MAX_CANDIDATES
VARIABLES d, t, k, pc, todo, cands, out, outNone
vars == <<d, t, k, pc, todo, cands, out, outNone>>
m == Len(t)
Last == Len(d) - m
Size == FloorDiv(m, k + 1)

Init == /\ d \in Words(MaxN) /\ t \in Words(MaxM) /\ k \in Ks
        /\ pc = "pieces" /\ todo = {} /\ cands = {} /\ out = {} /\ outNone = FALSE

\* _pieces: k = -1 -> ZeroDivisionError; size 0 or a run piece -> None.
Pieces == /\ pc = "pieces"
          /\ IF k + 1 = 0 THEN pc' = "error" /\ UNCHANGED todo
             ELSE IF Size = 0 \/ \E p \in Cuts(t, k, Size) : IsRun(t, p)
                  THEN pc' = "nopieces" /\ UNCHANGED todo
                  ELSE pc' = "collect" /\ todo' = Cuts(t, k, Size)
          /\ UNCHANGED <<d, t, k, cands, out, outNone>>

\* One piece per step, in any order: candidate starts i - off inside [0, Last].
Collect == /\ pc = "collect" /\ todo # {}
           /\ \E p \in todo :
                LET new == cands \cup {i - p[1] : i \in {i \in Occ(d, t, p[1], p[2]) :
                                                        0 <= i - p[1] /\ i - p[1] <= Last}}
                IN /\ todo' = todo \ {p}
                   /\ cands' = new
                   /\ IF Cardinality(new) > Cap THEN pc' = "done" /\ outNone' = TRUE
                      ELSE UNCHANGED <<pc, outNone>>
           /\ UNCHANGED <<d, t, k, out>>

EndCollect == /\ pc = "collect" /\ todo = {} /\ pc' = "verify"
              /\ UNCHANGED <<d, t, k, todo, cands, out, outNone>>

Verify == /\ pc = "verify"
          /\ out' = {s \in cands : 0 < Ham(d, t, s) /\ Ham(d, t, s) <= k}
          /\ pc' = "done"
          /\ UNCHANGED <<d, t, k, todo, cands, outNone>>

Halt == pc \in {"done", "error", "nopieces"} /\ UNCHANGED vars
Next == Pieces \/ Collect \/ EndCollect \/ Verify \/ Halt
Fair == Init /\ [][Next]_vars /\ WF_vars(Pieces \/ Collect \/ EndCollect \/ Verify)

PigeonLemma == pc = "verify" => Want(d, t, k, 1) \subseteq cands  \* filter never drops a hit
Sound == (pc = "done" /\ ~outNone) => out = Want(d, t, k, 1)
ErrorIff == (pc = "error") <=> (k = -1 /\ pc # "pieces")
Terminates == <>(pc \in {"done", "error", "nopieces"})
Vacuous == ~(pc = "verify" /\ Want(d, t, k, 1) # {})   \* violated = a reachable state verifies a real near-hit (non-vacuity witness)
=============================================================================
