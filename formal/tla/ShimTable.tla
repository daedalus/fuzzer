---- MODULE ShimTable ----
\* Hand-written model of afl_shim.c's coverage table (single thread). Not generated:
\* tools/tla_extract.py has no integer / array kinds. Mirrors, by name:
\*   __afl_probe_slot   settle e in a slot: empty -> claim; same edge, live -> bump the
\*                      saturating count; same edge, stale -> reclaim IN PLACE (Reclaim);
\*                      another edge -> next slot of the window
\*   __afl_probe_insert window of Window slots from Home[e], wrapping at Size; a full window
\*                      drops the edge and counts it (dropped)
\*   reset (afl_shim.c ~3962): generation = (gen + 1) mod Gens; when it returns to 0 the
\*                      whole table is wiped (WipeOnWrap). The real tag is 8 bits (Gens = 256);
\*                      Gens is small here so the wrap is reachable.
\* Not modeled: the SIMD probe (placement is identical, tests/test_shim_simd_probe.py), the
\* MSI step, edge_count / iter_edge_count, the touched bitmap, ctx hashing. Edge ids are
\* nonzero: edge_id == 0 is what marks a slot empty.
\*
\* Reclaim = FALSE is the pre-fix probe (a stale same-edge slot is skipped, so every
\* generation inserts a duplicate); WipeOnWrap = FALSE is the pre-fix tag space (an edge
\* that went quiet reads as live again when the tag repeats). Both are negative controls.
EXTENDS Naturals, FiniteSets

CONSTANTS Size, Window, NEdges, Gens, CMax, MaxExec, Home, Reclaim, WipeOnWrap
ASSUME Window <= Size /\ Gens >= 2 /\ CMax >= 1

Edges == 1..NEdges
\* cfg override: e1 and e2 collide at slot 3 (window wraps to 0); e3 homes at 0
HomeDef == [e \in 1..3 |-> IF e = 3 THEN 0 ELSE 3]
Slots == 0..(Size - 1)
Empty == [e |-> 0, g |-> 0, c |-> 0]

VARIABLES tab,      \* slot -> [e, g, c]: edge_id, generation tag, saturating count
          gen,      \* tag in effect
          fired,    \* ghost: edges the target reached this generation
          ever,     \* ghost: distinct edges reached since the last wipe
          dropped,  \* the dropped-edge counter is nonzero
          execs     \* resets so far (bounds the run)
vars == <<tab, gen, fired, ever, dropped, execs>>

Probe(e) == [i \in 0..(Window - 1) |-> (Home[e] + i) % Size]

\* __afl_probe_slot returns 1: empty, or this edge (live; or stale when Reclaim)
Settles(e, s) == \/ tab[s].e = 0
                 \/ tab[s].e = e /\ (Reclaim \/ tab[s].g = gen)

Hits(e) == {i \in 0..(Window - 1) : Settles(e, Probe(e)[i])}

Write(e, s) ==
  IF tab[s].e = 0 \/ tab[s].g # gen
    THEN [e |-> e, g |-> gen, c |-> 1]                       \* claim / reclaim
    ELSE [tab[s] EXCEPT !.c = IF tab[s].c < CMax THEN tab[s].c + 1 ELSE tab[s].c]

Fire(e) ==
  /\ fired' = fired \cup {e}
  /\ ever' = ever \cup {e}
  /\ IF Hits(e) = {}
       THEN /\ dropped' = TRUE
            /\ UNCHANGED tab
       ELSE LET i == CHOOSE k \in Hits(e) : \A j \in Hits(e) : k <= j
                s == Probe(e)[i]
            IN /\ tab' = [tab EXCEPT ![s] = Write(e, s)]
               /\ UNCHANGED dropped
  /\ UNCHANGED <<gen, execs>>

Reset ==
  /\ execs < MaxExec
  /\ gen' = (gen + 1) % Gens
  /\ tab' = IF WipeOnWrap /\ gen' = 0 THEN [s \in Slots |-> Empty] ELSE tab
  /\ ever' = IF WipeOnWrap /\ gen' = 0 THEN {} ELSE ever
  /\ fired' = {}
  /\ execs' = execs + 1
  /\ UNCHANGED dropped

Init == /\ tab = [s \in Slots |-> Empty]
        /\ gen = 0
        /\ fired = {}
        /\ ever = {}
        /\ dropped = FALSE
        /\ execs = 0

Next == (\E e \in Edges : Fire(e)) \/ Reset
Spec == Init /\ [][Next]_vars

TypeOK == \A s \in Slots : /\ tab[s].e \in 0..NEdges /\ tab[s].g \in 0..(Gens - 1)
                           /\ tab[s].c \in 0..CMax

\* An edge owns at most one slot. The pre-fix probe broke this once per generation.
NoDup == \A s1, s2 \in Slots : (s1 # s2 /\ tab[s1].e # 0) => tab[s1].e # tab[s2].e

\* Occupancy is bounded by the distinct edges seen, not by executions.
Occupancy == Cardinality({s \in Slots : tab[s].e # 0}) <= Cardinality(ever)

\* Nothing reads as live that did not fire this generation (no ghost edge).
NoGhost == \A s \in Slots : (tab[s].e # 0 /\ tab[s].g = gen) => tab[s].e \in fired

\* An edge that fired is visible as live, or the drop counter says it was lost.
LiveComplete == \A e \in fired : dropped \/ \E s \in Slots : tab[s].e = e /\ tab[s].g = gen

\* A live slot has a positive count (the bump never wraps to zero).
LiveCounted == \A s \in Slots : (tab[s].e # 0 /\ tab[s].g = gen) => tab[s].c >= 1

\* Reachability witnesses (ShimTableReach.cfg): each must be VIOLATED, proving the guard of
\* an invariant above is entered in the case that matters (not vacuous).
\*   NoGhost / LiveCounted -> Reach_Live, Reach_Stale (a slot from an older generation)
\*   NoDup                 -> Reach_TwoOccupied;  LiveCounted -> Reach_Saturated
\*   LiveComplete          -> Reach_Dropped;      wipe path   -> Reach_Wrapped
Reach_Live        == ~(\E s \in Slots : tab[s].e # 0 /\ tab[s].g = gen)
Reach_Stale       == ~(\E s \in Slots : tab[s].e # 0 /\ tab[s].g # gen)
Reach_TwoOccupied == ~(\E s1, s2 \in Slots : s1 # s2 /\ tab[s1].e # 0 /\ tab[s2].e # 0)
Reach_Saturated   == ~(\E s \in Slots : tab[s].c = CMax)
Reach_Dropped     == ~dropped
Reach_Wrapped     == ~(gen = 0 /\ execs > 0)
====
