---- MODULE MdlSwap ----
\* Hand-written model of --mdl-tiebreak (core/mdl_tiebreak.py +
\* CorpusManager._mdl_swap), per Hard Rule 64; the CovRetry.tla precedent
\* (pure-Python admission state, no C frontend). tests/test_arc_ports_tla_models.py
\* runs TLC over this spec (plus mutated specs that must fail named
\* invariants) and replays the same space through the swap logic.
\*
\* One incumbent seed (covering edges), one newcomer; the cluster is the
\* incumbent alone. swap models _mdl_swap: the newcomer replaces the
\* incumbent only when it compresses strictly better AND the incumbent has
\* no sole edge (the newcomer's edges cover everything the incumbent covered).
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS NEdges
Edges == 1..NEdges

VARIABLES held, newbie, swapped, rejected, choseBetter, had
vars == <<held, newbie, swapped, rejected, choseBetter, had>>

Init == /\ held \in SUBSET Edges
        /\ newbie \in SUBSET Edges
        /\ swapped = FALSE
        /\ rejected = FALSE
        /\ choseBetter = FALSE
        /\ had = {}

\* The oracle: newcomer compresses strictly better than the incumbent.
Better == newbie # held   \* stand-in: distinct content compresses differently

\* _evict_incumbent + admit newcomer as near-dup. choseBetter records
\* the decision-time oracle verdict so OnlyBetter survives the swap's
\* own mutation of `held`.
\* `had` freezes the incumbent's pre-swap coverage so NoEdgeLost stays
\* checkable in the post-swap state (held == newbie there).
\* The swap's two guards, straight from _mdl_swap: strictly-better
\* compression (Better) and the safety valve — the incumbent holds no
\* edge the cluster-minus-itself fails to cover (held \subseteq newbie).
Swap == /\ ~swapped /\ ~rejected /\ Better /\ held \subseteq newbie
        /\ newbie \subseteq Edges
        /\ had' = held
        /\ held' = newbie
        /\ swapped' = TRUE
        /\ choseBetter' = Better
        /\ UNCHANGED <<newbie, rejected>>

\* The REJECT branch with the swap declined.
Keep == /\ ~swapped /\ ~rejected
        /\ rejected' = TRUE
        /\ UNCHANGED <<held, newbie, swapped, choseBetter, had>>

\* Stuttering on the decided state (TLC -deadlock off would also do;
\* kept explicit so the spec is self-contained).
Next == Swap \/ Keep \/ ((swapped \/ rejected) /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars

\* No edge is ever lost by a swap (the incumbent's pre-swap coverage
\* survives in the newcomer).
NoEdgeLost == ~swapped \/ had \subseteq newbie
\* A swap only happens on strictly-better compression (witness recorded at
\* decision time; a swap mutant that ignores the oracle breaks this).
OnlyBetter == ~swapped \/ choseBetter
\* Once decided, never re-decided (a second swap cannot happen).
StableDecision == ~(swapped /\ rejected)

====
