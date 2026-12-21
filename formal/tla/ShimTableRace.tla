---- MODULE ShimTableRace ----
\* Two threads firing edges into afl_shim.c's table within one generation.
\* __afl_probe_slot loads the 8-byte entry, decides, then claims the slot.
\*   Cas = TRUE   the code since 95609fe9: __afl_slot_claim is one compare-and-swap against
\*                the loaded entry; on failure the slot is judged again on what is there now
\*                (a different edge: keep probing; this edge: treat as existing).
\*   Cas = FALSE  the code before it (negative control): a plain store after the load, so a
\*                claim that landed in between is overwritten and that edge vanishes with
\*                the dropped counter at 0. TLC finds this in a few steps; the schedule was
\*                replayed on the compiled shim (tests/test_shim_claim_race.py).
\*   GiveUp = TRUE  __afl_probe_run's SSE2/AVX2 loop before 2026-12-21 (negative control):
\*                a claim lost to another edge ended the run, a drop with slots still free.
\*                `dropped` used to be one flag that excused any lost edge, so LiveComplete
\*                could not see it; DropMeansFull does.
\* tools/shim_table_drift.py checks the C still has the CAS. Counts are a plain
\* read-modify-write in both; a lost bump is benign and not an invariant here.
\* Single generation, no wipe: the race needs neither.
EXTENDS Naturals, FiniteSets

CONSTANTS Size, Window, NEdges, CMax, Home, Cas, GiveUp, Threads
Edges == 1..NEdges
\* cfg override: e1 and e2 collide at slot 3 (window wraps to 0); e3 homes at 0
HomeDef == [e \in 1..3 |-> IF e = 3 THEN 0 ELSE 3]
Slots == 0..(Size - 1)
Empty == [e |-> 0, g |-> 0, c |-> 0]

VARIABLES tab, fired, dropped, pc, edge, idx, snap
vars == <<tab, fired, dropped, pc, edge, idx, snap>>

Slot(t) == (Home[edge[t]] + idx[t]) % Size

Start(t, e) ==
  /\ pc[t] = "idle"
  /\ pc' = [pc EXCEPT ![t] = "load"]
  /\ edge' = [edge EXCEPT ![t] = e]
  /\ idx' = [idx EXCEPT ![t] = 0]
  /\ fired' = fired \cup {e}
  /\ UNCHANGED <<tab, dropped, snap>>

Load(t) ==
  /\ pc[t] = "load"
  /\ snap' = [snap EXCEPT ![t] = tab[Slot(t)]]
  /\ pc' = [pc EXCEPT ![t] = "act"]
  /\ UNCHANGED <<tab, fired, dropped, edge, idx>>

Done(t) == pc' = [pc EXCEPT ![t] = "idle"]

\* Decide from the loaded copy, store. Cas: the slot must still equal the copy.
Act(t) ==
  /\ pc[t] = "act"
  /\ LET s == Slot(t)
         e == edge[t]
         sn == snap[t]
         moved == Cas /\ tab[s] # sn
     IN IF moved /\ GiveUp /\ tab[s].e \notin {0, e}
          THEN /\ dropped' = dropped \cup {e}
               /\ Done(t)
               /\ UNCHANGED <<tab, fired, edge, idx, snap>>
          ELSE IF moved
          THEN /\ pc' = [pc EXCEPT ![t] = "load"]            \* retry the same slot
               /\ UNCHANGED <<tab, fired, dropped, edge, idx, snap>>
          ELSE IF sn.e = 0 \/ sn.e = e
            THEN /\ tab' = [tab EXCEPT ![s] = [e |-> e, g |-> 0, c |-> IF sn.e = 0 THEN 1 ELSE IF sn.c < CMax THEN sn.c + 1 ELSE sn.c]]
                 /\ Done(t)
                 /\ UNCHANGED <<fired, dropped, edge, idx, snap>>
            ELSE IF idx[t] + 1 = Window
              THEN /\ dropped' = dropped \cup {e}
                   /\ Done(t)
                   /\ UNCHANGED <<tab, fired, edge, idx, snap>>
              ELSE /\ idx' = [idx EXCEPT ![t] = idx[t] + 1]
                   /\ pc' = [pc EXCEPT ![t] = "load"]
                   /\ UNCHANGED <<tab, fired, dropped, edge, snap>>

Init == /\ tab = [s \in Slots |-> Empty]
        /\ fired = {}
        /\ dropped = {}
        /\ pc = [t \in Threads |-> "idle"]
        /\ edge = [t \in Threads |-> 1]
        /\ idx = [t \in Threads |-> 0]
        /\ snap = [t \in Threads |-> Empty]

Next == \E t \in Threads : (\E e \in Edges : Start(t, e)) \/ Load(t) \/ Act(t)
Spec == Init /\ [][Next]_vars

\* Checked once every thread is between fires: an edge that fired is in the table or counted.
Quiescent == \A t \in Threads : pc[t] = "idle"
LiveComplete == Quiescent => \A e \in fired : e \in dropped \/ \E s \in Slots : tab[s].e = e
\* Slots never empty within a generation, so a justified drop leaves its window full for good.
DropMeansFull == \A e \in dropped : \A i \in 0..(Window - 1) : tab[(Home[e] + i) % Size].e # 0
NoDup == \A s1, s2 \in Slots : (s1 # s2 /\ tab[s1].e # 0) => tab[s1].e # tab[s2].e

\* Reachability witnesses (ShimTableRaceReach.cfg): each must be VIOLATED.
\*   LiveComplete -> Reach_QuiescentFired, Reach_QuiescentCollided (colliding edges fired)
\*   NoDup        -> Reach_TwoOccupied
\*   CAS branch   -> Reach_CasRetry: a thread acts on a stale copy (the race happens)
Reach_QuiescentFired    == ~(Quiescent /\ fired # {})
Reach_QuiescentCollided == ~(Quiescent /\ \E e1, e2 \in fired : e1 # e2 /\ Home[e1] = Home[e2])
Reach_TwoOccupied       == ~(\E s1, s2 \in Slots : s1 # s2 /\ tab[s1].e # 0 /\ tab[s2].e # 0)
\*   DropMeansFull -> Reach_Dropped
Reach_Dropped           == dropped = {}
Reach_CasRetry          == ~(\E t \in Threads : pc[t] = "act" /\ tab[Slot(t)] # snap[t])
====
