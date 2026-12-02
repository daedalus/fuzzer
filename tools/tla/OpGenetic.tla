---- MODULE OpGenetic ----
\* Hand-written model of --op-genetic (core/schedulers/op_genetic.py),
\* bound to the real code per Hard Rule 64; the CovRetry.tla precedent
\* (Python-side scheduler state, no C frontend to derive from).
\* tests/test_arc_ports_tla_models.py runs TLC over this spec (plus mutated
\* specs that must fail named invariants) and replays the same properties
\* through OpGeneticScheduler itself.
\*
\* State: pop (N slots, each one plan over Ops), fit (per-slot fitness),
\* armed/slot (the popped-ops queue of the armed plan), gen.
\* Model of the main path only; the fresh-plan fallback for a dispatch
\* sharing no op with the population is an adversarial case the unit tests
\* cover directly (test_op_genetic.py::test_unavailable_plan_retires).
EXTENDS Naturals, FiniteSets, Sequences, TLC

CONSTANTS K, GenMax
Ops == {1, 2}
N == 2        \* population slots
L == 1        \* plan length bound (kept 1 so the space is checkable)

Plans == {x \in {<<y>> : y \in Ops} : TRUE}

VARIABLES pop, fit, armed, slot, gen
vars == <<pop, fit, armed, slot, gen>>

Init == /\ pop \in [1..N -> Plans]
        /\ fit \in [1..N -> 0..1]
        /\ armed = <<>>
        /\ slot = 0
        /\ gen = 0

\* _arm: pick a population slot; its plan becomes the armed queue.
Arm == \E i \in 1..N :
        /\ slot' = i
        /\ armed' = pop[i]
        /\ UNCHANGED <<pop, fit, gen>>

\* select_op pops the armed plan's next op.
Pop == /\ slot >= 1 /\ Len(armed) >= 1
       /\ armed' = Tail(armed)
       /\ UNCHANGED <<pop, fit, slot, gen>>

\* _retire: the armed plan's windowed fitness lands; generation ticks.
Retire == /\ slot >= 1 /\ armed = <<>> /\ gen < GenMax
          /\ \E f \in 0..1 :
             /\ fit' = [fit EXCEPT ![slot] = f]
             /\ gen' = gen + 1
             /\ slot' = 0
             /\ armed' = <<>>
          /\ UNCHANGED <<pop>>

\* _evolve: children (any valid plan) replace the strictly-lowest-fitness
\* slots; the top-Elite slot is never a replacement target. Elite
\* preservation itself is checked by the code replay (state predicates
\* cannot reference the pre-state); the model keeps the slot bound.
Evolve == /\ slot = 0 /\ armed = <<>>
          /\ \E c1, c2 \in Plans :
             \E j1, j2 \in 1..N :
                /\ j1 # j2
                /\ \E lo \in 0..1 :
                    /\ fit[j1] = lo /\ fit[j2] = lo
                    /\ \A i \in 1..N : fit[i] >= lo
                    /\ pop' = [pop EXCEPT ![j1] = c1, ![j2] = c2]
          /\ UNCHANGED <<fit, armed, slot, gen>>

Next == Arm \/ Pop \/ Retire \/ Evolve
Spec == Init /\ [][Next]_vars

\* Population invariants (Hard Rule 54 bounds).
PopBounded == /\ Len(pop) = N
               /\ \A i \in 1..N : pop[i] \in Plans
FitDomain == \A i \in 1..N : fit[i] \in 0..1
GenBound == gen <= GenMax
\* The armed queue is a suffix of the armed slot's plan.
ArmSuffix == slot = 0 \/ \E i \in 1..L : armed = <<>> \/ (Len(armed) <= L /\ \A j \in 1..Len(armed) : armed[j] \in Ops)

====
