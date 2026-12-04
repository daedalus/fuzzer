---------------------------- MODULE NearCommon ----------------------------
(* Shared SAIR contract for the bitap near-match family.                  *)
(* Words are 0-indexed functions, matching Python byte offsets.           *)
EXTENDS Integers, FiniteSets
CONSTANTS Alpha, MaxN, MaxM, KNeg, KHi   \* k ranges over -KNeg..KHi (cfg has no negative literals)
Ks == (-KNeg)..KHi

Words(N) == UNION {[0..(L - 1) -> Alpha] : L \in 0..N}
Len(w) == Cardinality(DOMAIN w)

\* Substitutions between token t and the window of d starting at i.
Ham(d, t, i) == Cardinality({x \in 0..(Len(t) - 1) : d[i + x] # t[x]})

\* SAIR postcondition: lo <= hamming <= k; empty token -> {}.
Want(d, t, k, lo) ==
    IF Len(t) = 0 THEN {}
    ELSE {i \in 0..(Len(d) - Len(t)) : lo <= Ham(d, t, i) /\ Ham(d, t, i) <= k}

\* Python floor division (also for a negative divisor).
FloorDiv(a, b) == IF b > 0 THEN a \div b ELSE (-a) \div (-b)

\* bytes.find hits of t[off .. off+len-1] in d, overlapping.
Occ(d, t, off, len) ==
    {i \in 0..(Len(d) - len) : \A x \in 0..(len - 1) : d[i + x] = t[off + x]}

\* _pieces: k+1 cuts as <<offset, length>>; caller handles size = 0.
Cuts(t, k, size) ==
    {<<j * size, (IF j = k THEN Len(t) ELSE (j + 1) * size) - j * size>> : j \in 0..k}
IsRun(t, p) == \A x \in 0..(p[2] - 1) : t[p[1] + x] = t[p[1]]
=============================================================================
