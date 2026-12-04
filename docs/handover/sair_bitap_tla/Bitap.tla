------------------------------- MODULE Bitap -------------------------------
(* Test oracle _bitap: Wu-Manber shift-and, k substitutions; bit vectors   *)
(* are sets of pattern positions (bit i set <=> i \in S).                  *)
EXTENDS NearCommon
VARIABLES d, t, k, pc, j, st, out
vars == <<d, t, k, pc, j, st, out>>
m == Len(t)
Shl(S) == {x + 1 : x \in S} \cup {0}                 \* (s << 1) | 1
Mask(c) == {i \in 0..(m - 1) : t[i] = c}

Init == /\ d \in Words(MaxN) /\ t \in Words(MaxM) /\ k \in Ks
        /\ pc = "start" /\ j = 0 /\ st = <<>> /\ out = {}

\* hit = 1 << (m - 1): m = 0 -> "negative shift count".
Start == /\ pc = "start"
         /\ IF m = 0 THEN pc' = "error" /\ UNCHANGED st
            ELSE pc' = "loop" /\ st' = [x \in 0..k |-> {}]   \* [0] * (k + 1)
         /\ UNCHANGED <<d, t, k, j, out>>

\* k < 0: state == [], state[0] -> IndexError on the first byte.
Step == /\ pc = "loop" /\ j < Len(d)
        /\ IF k < 0 THEN pc' = "error" /\ UNCHANGED <<st, out, j>>
           ELSE LET c == d[j]
                    new == [x \in 0..k |->
                              IF x = 0 THEN Shl(st[0]) \cap Mask(c)
                              ELSE (Shl(st[x]) \cap Mask(c)) \cup Shl(st[x - 1])]
                IN /\ st' = new
                   /\ out' = IF (m - 1) \in new[k] THEN out \cup {j - m + 1} ELSE out
                   /\ j' = j + 1
                   /\ UNCHANGED pc
        /\ UNCHANGED <<d, t, k>>

Finish == pc = "loop" /\ j = Len(d) /\ pc' = "done" /\ UNCHANGED <<d, t, k, j, st, out>>

Halt == pc \in {"done", "error"} /\ UNCHANGED vars
Next == Start \/ Step \/ Finish \/ Halt
Fair == Init /\ [][Next]_vars /\ WF_vars(Start \/ Step \/ Finish)

\* Bit i of state[x] after j bytes <=> t[0..i] ends at byte j-1 with <= x substitutions.
BitInv == (pc = "loop" /\ k >= 0) =>
    \A x \in 0..k, i \in 0..(m - 1) :
        (i \in st[x]) <=> (i <= j - 1 /\ Cardinality({y \in 0..i : t[y] # d[j - 1 - i + y]}) <= x)
Correct == pc = "done" => out = Want(d, t, k, 0)       \* exact INCLUDED
NonNeg == \A p \in out : p >= 0
Crash == m = 0 \/ (k < 0 /\ Len(d) > 0)
ErrorIff == /\ pc = "error" => Crash
            /\ pc = "done" => ~Crash
Terminates == <>(pc \in {"done", "error"})
=============================================================================
