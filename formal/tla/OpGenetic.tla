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

VARIABLES pop, fit, armed, slot, gen, top, evolved
vars == <<pop, fit, armed, slot, gen, top, evolved>>

\* top/evolved: ghost, the best fitness before the last Evolve (TopKept).
Max(f) == CHOOSE m \in {f[i] : i \in 1..N} : \A i \in 1..N : f[i] <= m

Init == /\ pop \in [1..N -> Plans]
        /\ fit \in [1..N -> 0..1]
        /\ armed = <<>>
        /\ slot = 0
        /\ gen = 0
        /\ top = 0
        /\ evolved = FALSE

\* _arm: pick a population slot; its plan becomes the armed queue.
Arm == \E i \in 1..N :
        /\ slot' = i
        /\ armed' = pop[i]
        /\ evolved' = FALSE
        /\ UNCHANGED <<pop, fit, gen, top>>

\* select_op pops the armed plan's next op.
Pop == /\ slot >= 1 /\ Len(armed) >= 1
       /\ armed' = Tail(armed)
       /\ evolved' = FALSE
       /\ UNCHANGED <<pop, fit, slot, gen, top>>

\* _retire: the armed plan's windowed fitness lands; generation ticks.
Retire == /\ slot >= 1 /\ armed = <<>> /\ gen < GenMax
          /\ \E f \in 0..1 :
             /\ fit' = [fit EXCEPT ![slot] = f]
             /\ gen' = gen + 1
             /\ slot' = 0
             /\ armed' = <<>>
          /\ evolved' = FALSE
          /\ UNCHANGED <<pop, top>>

\* _evolve: with N = 2 and elite = 1 one child replaces the lowest-fitness
\* slot (the first on a tie: a stable sort) at fitness 0; the elite slot is
\* never touched. TopKept checks the best fitness survives.
Evolve == /\ slot = 0 /\ armed = <<>>
          /\ \E c \in Plans :
             \E j \in 1..N :
                /\ \A i \in 1..N : fit[i] > fit[j] \/ (fit[i] = fit[j] /\ i >= j)
                /\ pop' = [pop EXCEPT ![j] = c]
                /\ fit' = [fit EXCEPT ![j] = 0]
          /\ top' = Max(fit)
          /\ evolved' = TRUE
          /\ UNCHANGED <<armed, slot, gen>>

Next == Arm \/ Pop \/ Retire \/ Evolve
Spec == Init /\ [][Next]_vars

\* Population invariants (Hard Rule 54 bounds).
PopBounded == /\ Len(pop) = N
               /\ \A i \in 1..N : pop[i] \in Plans
FitDomain == \A i \in 1..N : fit[i] \in 0..1
GenBound == gen <= GenMax
\* The armed queue is a suffix of the armed slot's plan (L = 1: all or nothing).
ArmSuffix == slot = 0 \/ armed = <<>> \/ armed = pop[slot]
\* Evolution never lowers the best fitness (the elite slot survives).
TopKept == ~evolved \/ Max(fit) = top

====
