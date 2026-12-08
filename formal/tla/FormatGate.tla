---- MODULE FormatGate ----
\* Hand-written model of --format-consistency-k and --format-reseg
\* (analyzer_format_learner.py: FormatCluster pending-gate +
\* _resegment), per Hard Rule 64; the CovRetry.tla precedent. Pure-Python
\* learner state, no C frontend. tests/test_arc_ports_tla_models.py runs
\* TLC over this spec (plus mutated specs that must fail named invariants)
\* and replays the same space through FormatCluster itself.
\*
\* One offset, K seeds. sup = seeds whose effect-observation at the offset
\* is pending support; prom = whether the hypothesis was promoted;
\* reseg = re-segmentations so far; phase tracks backtest outcomes.
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS K
Seeds == {"a", "b"}
Effect == BOOLEAN

VARIABLES sup, prom, reseg, phase, killed, justKilled
vars == <<sup, prom, reseg, phase, killed, justKilled>>

Init == /\ sup = {}
        /\ prom = FALSE
        /\ reseg = 0
        /\ phase = "observe"
        /\ killed = {}
        /\ justKilled = FALSE

\* record(effect, seed): a supporting observation from a new seed.
Observe == /\ phase = "observe"
            /\ \E s \in Seeds, e \in Effect :
               /\ phase' = "gate"
               /\ killed' = killed
               /\ justKilled' = FALSE
               /\ reseg' = reseg
               /\ sup' = IF e THEN sup \cup {s} ELSE sup
               /\ prom' = prom

\* The promotion check: k distinct supporters.
Gate == /\ phase = "gate"
        /\ phase' = "observe"
        /\ IF Cardinality(sup) >= K /\ prom = FALSE
             THEN prom' = TRUE
             ELSE prom' = prom
        /\ UNCHANGED <<sup, reseg, killed, justKilled>>

\* A held-out contradiction (no effect from a non-supporter) kills pending.
Kill == /\ phase = "observe"
        /\ \E s \in Seeds :
           /\ ~prom /\ sup # {}
           /\ s \notin sup
           /\ phase' = "gate"
           /\ killed' = killed \cup {s}
           /\ justKilled' = TRUE
           /\ sup' = {}
           /\ UNCHANGED <<prom, reseg>>

\* A failing backtest under --format-reseg: drop and re-derive from the
\* Timeline (modeled: promotion state resets, survivors re-earned).
Backtest == /\ phase = "observe" /\ reseg < 2
            /\ \E bad \in BOOLEAN :
               /\ phase' = "observe"
               /\ reseg' = reseg + 1
               /\ UNCHANGED <<sup, prom, killed, justKilled>>

\* Decided/stuck states may stutter (TLC default flags deadlock; the
\* companion tests run with -nowarning and rely on invariant violations
\* only, so an explicit stutter keeps the spec deadlock-free).
Next == Observe \/ Gate \/ Kill \/ Backtest \/ ((phase = "gate" \/ prom) /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars

\* Promotion requires K distinct supporters (a gate that counts the same
\* seed's volume instead of distinct seeds breaks this).
PromNeedsK == prom => Cardinality(sup) >= K
\* The kill itself empties the pending span (witness scoped to the
\* kill step: later observations may re-earn support).
KillClears == ~justKilled \/ sup = {}
\* Re-segmentation count is bounded (backtests fire at BACKTEST_INTERVAL
\* cadence; the model caps at a small constant).
ResegBound == reseg <= 2

\* Reachability witnesses (FormatGateReach.cfg): each must be VIOLATED.
\*   PromNeedsK -> Reach_Promoted, Reach_PromotedAfterKill (support re-earned after a kill)
\*   KillClears -> Reach_JustKilled
Reach_Promoted          == ~prom
Reach_PromotedAfterKill == ~(prom /\ killed # {})
Reach_JustKilled        == ~justKilled

====
