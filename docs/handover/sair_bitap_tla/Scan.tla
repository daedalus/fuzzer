------------------------------- MODULE Scan --------------------------------
(* Original _scan: one mismatch counter per offset, one pass per token byte. *)
EXTENDS NearCommon
VARIABLES d, t, k, pc, j, miss, out
vars == <<d, t, k, pc, j, miss, out>>
n == Len(d) - Len(t) + 1

Init == /\ d \in Words(MaxN) /\ t \in Words(MaxM) /\ k \in Ks
        /\ pc = "start" /\ j = 0 /\ miss = <<>> /\ out = {}

\* np.zeros(n) raises "negative dimensions" when n < 0.
Start == /\ pc = "start"
         /\ IF n < 0 THEN pc' = "error" /\ UNCHANGED miss
            ELSE pc' = "loop" /\ miss' = [i \in 0..(n - 1) |-> 0]
         /\ UNCHANGED <<d, t, k, j, out>>

Step == /\ pc = "loop" /\ j < Len(t)
        /\ miss' = [i \in 0..(n - 1) |-> miss[i] + (IF d[i + j] # t[j] THEN 1 ELSE 0)]
        /\ j' = j + 1
        /\ UNCHANGED <<d, t, k, pc, out>>

Finish == /\ pc = "loop" /\ j = Len(t)
          /\ out' = {i \in 0..(n - 1) : miss[i] > 0 /\ miss[i] <= k}
          /\ pc' = "done"
          /\ UNCHANGED <<d, t, k, j, miss>>

Halt == pc \in {"done", "error"} /\ UNCHANGED vars
Next == Start \/ Step \/ Finish \/ Halt
Fair == Init /\ [][Next]_vars /\ WF_vars(Start \/ Step \/ Finish)

LoopInv == pc = "loop" =>
    \A i \in 0..(n - 1) : miss[i] = Cardinality({x \in 0..(j - 1) : d[i + x] # t[x]})
NoOverflow == pc = "loop" => \A i \in DOMAIN miss : miss[i] <= 255   \* uint8 counter
Correct == pc = "done" => out = Want(d, t, k, 1)
ErrorIff == /\ pc = "error" => Len(d) <= Len(t) - 2
            /\ pc = "done" => Len(d) > Len(t) - 2
PreSafe == Len(d) >= Len(t) => pc # "error"
NoError == pc # "error"                    \* expected to FAIL: precondition needed
Terminates == <>(pc \in {"done", "error"})
=============================================================================
