---- MODULE CovRetry ----
\* Hand-written model of --cov-retry. Not generated: the code works on sets of edge ids,
\* which tools/tla_extract.py drops. tests/test_cov_retry_model.py runs the real
\* functions over the same space and asserts the same invariants.
\*
\*   gate: core/novelty_confirm.py confirm_runs / stable_split,
\*         services/fuzzer.py _rerun_ids (early exit) and _confirm_new_coverage
\*   trim: services/corpus_manager.py _stable_base and _try_cut (probe = edges - variable)
\*
\* A run of one input hits every id in ``stable`` and any subset of the others (flaky).
EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS NIds, MaxRetry
Ids == 1..NIds

VARIABLES stable, first, new, oldb, primed, n, runs, cs, cr, phase
vars == <<stable, first, new, oldb, primed, n, runs, cs, cr, phase>>

Run == {r \in SUBSET Ids : stable \subseteq r}

\* ids in the first run and in the first k reruns / in any of them
Inter(k) == first \cap {i \in Ids : \A j \in 1..k : i \in runs[j]}
Unite(k) == first \cup {i \in Ids : \E j \in 1..k : i \in runs[j]}

\* confirm(): reproduced = original & reruns, minus the ids the parent run also hit
Reproduced(k) == Inter(k) \ primed
Variable(k)   == Unite(k) \ Inter(k)
HasNew(k)     == new \cap Reproduced(k) # {} \/ oldb \/ new = {}

\* _rerun_ids stops once no new id survives (a bucket-only novelty runs them all)
Dead(k) == new # {} /\ ~oldb /\ new \cap Inter(k) = {}
ExitK == IF \E k \in 1..n : Dead(k)
         THEN CHOOSE k \in 1..n : Dead(k) /\ \A j \in 1..(k - 1) : ~Dead(j)
         ELSE n

\* _try_cut: the cut's run, seen through the variable ids of the base runs
Judged == (cr \ Variable(n)) = Inter(n)

Init == /\ stable \in SUBSET Ids
        /\ first \in Run
        /\ new \in SUBSET first
        /\ oldb \in BOOLEAN
        /\ primed \in SUBSET new
        /\ n \in 1..MaxRetry
        /\ runs = <<>>
        /\ cs = {} /\ cr = {}
        /\ phase = "rerun"

\* the N reruns (--cov-retry N), one run per step
Rerun == /\ phase = "rerun" /\ Len(runs) < n
         /\ \E r \in Run : runs' = Append(runs, r)
         /\ UNCHANGED <<stable, first, new, oldb, primed, n, cs, cr, phase>>

\* one trim cut: its own always-hit ids cs, and the run cr the cut gives
Cut == /\ phase = "rerun" /\ Len(runs) = n
       /\ \E c \in SUBSET Ids : \E r \in {x \in SUBSET Ids : c \subseteq x} :
             cs' = c /\ cr' = r
       /\ phase' = "done"
       /\ UNCHANGED <<stable, first, new, oldb, primed, n, runs>>

Next == Rerun \/ Cut \/ (phase = "done" /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars

\* Liveness (CovRetryLive.cfg / CovRetryLiveWorkOnly.cfg): Terminates rests on Cut being taken.
WorkOnlySpec == Spec /\ WF_vars(Rerun)
LiveSpec     == WorkOnlySpec /\ WF_vars(Cut)
Terminates   == <>(phase = "done")

Complete == Len(runs) = n

\* confirm_runs adopts only ids the original and every rerun hit
Sound == Complete => \A j \in 1..n : Reproduced(n) \subseteq first /\ Reproduced(n) \subseteq runs[j]
\* more reruns never adopt more
Monotone == Complete => \A k \in 0..n : Reproduced(n) \subseteq Reproduced(k)
\* an id every run must hit is never lost (a rerun cannot drop it)
KeepsStable == Complete => (stable \ primed) \subseteq Reproduced(n)
\* stable and variable partition the ids the runs saw
Partition == Complete => /\ Variable(n) \cap Inter(n) = {}
                          /\ Variable(n) \cup Inter(n) = Unite(n)
\* the early exit of _rerun_ids never changes the verdict has_new
EarlyExitVerdict == Complete => HasNew(ExitK) = HasNew(n)
\* the early exit never rejects more ids than all N reruns would
EarlyExitRejects == Complete => (first \ Reproduced(ExitK)) \subseteq (first \ Reproduced(n))
\* a cut judged unchanged lost no stable id and hit no id outside stable + variable
NoBadAccept == phase = "done" => (Judged => (Inter(n) \subseteq cr /\ cr \subseteq Inter(n) \cup Variable(n)))

\* Expected to FAIL (CovRetryWitness.cfg): each is a reachable, documented divergence.
\* The early exit returns the ids of fewer reruns, so edge_ids (and the phantoms masked)
\* can differ from the N-rerun result; the verdict (EarlyExitVerdict) does not.
EarlyExitSameIds == Complete => Reproduced(ExitK) = Reproduced(n)
\* A cut that keeps the stable ids is rejected when it hits a flaky id no base run showed.
NoFalseReject == phase = "done" => ~(cs = Inter(n) /\ ~Judged)

\* Reachability witnesses (CovRetryReach.cfg): each must be VIOLATED, proving the guard of
\* an invariant above is entered in the case that matters (not vacuous).
\*   Sound / Monotone / Partition -> Reach_Complete, Reach_FlakyIds
\*   EarlyExitVerdict / Rejects   -> Reach_EarlyExit
\*   KeepsStable                  -> Reach_PrimedAndStable
\*   NoBadAccept                  -> Reach_AcceptWithFlaky, Reach_Reject
Reach_Complete        == ~Complete
Reach_FlakyIds        == ~(Complete /\ Variable(n) # {})
Reach_EarlyExit       == ~(Complete /\ ExitK < n)
Reach_PrimedAndStable == ~(Complete /\ primed # {} /\ stable \ primed # {})
Reach_AcceptWithFlaky == ~(phase = "done" /\ Judged /\ Variable(n) # {})
Reach_Reject          == ~(phase = "done" /\ ~Judged)

====
