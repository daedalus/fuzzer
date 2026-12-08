---- MODULE MutantRing ----
\* Hand-written model of --mutant-dedup (core/mutant_dedup.py), bound to the
\* real code. Not generated: the ring is Python-side dict/deque state, which
\* tools/tla_extract.py's C frontend does not see; the CovRetry.tla precedent.
\* tests/test_arc_ports_tla_models.py runs TLC over this spec (plus mutated
\* specs that must fail named invariants) and replays the same space through
\* MutantDedup itself.
\*
\* ring: parent -> set of rejected outputs (MAXR per parent; FIFO in the
\* code, arbitrary eviction here — the bound is what the invariant needs).
\* notes: every (parent, output) ever note_reject()ed.
\* lastQ/lastA: the pending Query's (pair, answer); ring untouched by queries.
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS MAXR, MAXP
Parents == {1, 2}
Outputs == {1, 2}

VARIABLES ring, notes, lastQ, lastA, fresh
vars == <<ring, notes, lastQ, lastA, fresh>>

Init == /\ ring = [p \in Parents |-> {}]
        /\ notes = {}
        /\ lastQ = <<0, 0>>
        /\ lastA = FALSE
        /\ fresh = FALSE

\* note_reject(p, o): record that o ran from p and bought nothing.
\* Full ring evicts one element (FIFO in the code; any here — both bounded).
NoteFull(p, o) == \E x \in ring[p] :
    ring' = [ring EXCEPT ![p] = (ring[p] \ {x}) \cup {o}]

NoteFree(p, o) ==
    ring' = [ring EXCEPT ![p] = ring[p] \cup {o}]

Note == \E p \in Parents, o \in Outputs :
        /\ (\/ Cardinality(ring[p]) < MAXR /\ NoteFree(p, o)
            \/ Cardinality(ring[p]) >= MAXR /\ NoteFull(p, o))
        /\ notes' = notes \cup {<<p, o>>}
        /\ fresh' = FALSE
        /\ UNCHANGED <<lastQ, lastA>>

\* is_repeat(p, o): a read-only query recording its answer.
Query == \E p \in Parents, o \in Outputs :
        /\ lastQ' = <<p, o>>
        /\ lastA' = (o \in ring[p])
        /\ fresh' = TRUE
        /\ UNCHANGED <<ring, notes>>

Next == Note \/ Query
Spec == Init /\ [][Next]_vars

\* Every True answer is backed by this parent's live ring at answer time
\* (a ring keyed by output alone — another parent's rejection — must break
\* this). `fresh` scopes the check to the state the Query produced.
AnswerSound == ~fresh \/ ~lastA \/ (lastQ[2] \in ring[lastQ[1]])
\* Memory bounds (Hard Rule 54).
RingBound == \A p \in Parents : Cardinality(ring[p]) <= MAXR
ParentBound == Cardinality(DOMAIN ring) <= MAXP

\* Liveness (checked by the code replay, stated here for the record):
\* after Note(p,o) and before any eviction, Query(p,o) answers TRUE.

====
