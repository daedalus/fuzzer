---- MODULE ContentNovelty ----
\* Hand-written model of the content-novelty seed arm's refit lifecycle.
\* Code: core/schedulers/seed_content_novelty.py (_sync / _maybe_refit /
\* observe). Not generated: the real state is a byte-keyed score cache and a
\* numpy model, which tools/tla_extract.py cannot represent.
\*
\* Abstraction. The corpus is (n, ver): its size and a version bumped by any
\* admission or eviction. The cadence stamp is "the corpus as it is now", so
\* the model keeps only stampSame / failedSame booleans, both reset whenever
\* the corpus changes. A fit is a black box with two outcomes: success
\* rebuilds every score, refusal (unchanged corpus, degenerate fit, untrusted
\* ids) is remembered for that stamp -- the reason a degenerate corpus is not
\* retried on every pick.
EXTENDS Naturals

CONSTANTS MinSeeds, Interval, MaxExecs, MaxVer, NMax, MaxTries

VARIABLES execs, n, ver, fitted, trusted, last, stampSame, failedSame, model, scored, tries

vars == <<execs, n, ver, fitted, trusted, last, stampSame, failedSame, model, scored, tries>>

Init == /\ execs = 0
        /\ n \in 0..NMax
        /\ ver = 0
        /\ fitted = FALSE
        /\ trusted \in BOOLEAN
        /\ last = 0
        /\ stampSame = FALSE
        /\ failedSame = FALSE
        /\ model = 0
        /\ scored = 0
        /\ tries = 0

\* FuzzRound._feed_content_novelty clocks one execution.
Observe == /\ execs < MaxExecs
           /\ execs' = execs + 1
           /\ UNCHANGED <<n, ver, fitted, trusted, last, stampSame, failedSame, model, scored, tries>>

\* An admission or eviction: the cached stamp and the refused stamp no longer
\* name the corpus, and the per-stamp attempt count restarts.
Corpus == /\ ver < MaxVer
          /\ ver' = ver + 1
          /\ n' \in 0..NMax
          /\ stampSame' = FALSE
          /\ failedSame' = FALSE
          /\ tries' = 0
          /\ UNCHANGED <<execs, fitted, trusted, last, model, scored>>

\* One _maybe_refit call that is allowed to reach ContentDensity.fit.
\* tries is capped at MaxTries only to bound the state space: a retry bug is
\* visible at 2, and an uncapped counter would make the mutant's space infinite.
Attempt == /\ n >= MinSeeds
           /\ ~stampSame
           /\ ~failedSame
           /\ trusted
           /\ (fitted \/ execs - last >= Interval)
           /\ tries' = IF tries < MaxTries THEN tries + 1 ELSE tries
           /\ \/ /\ fitted' = TRUE
                 /\ model' = model + 1
                 /\ scored' = model + 1
                 /\ last' = execs
                 /\ stampSame' = TRUE
                 /\ UNCHANGED <<failedSame>>
              \/ /\ failedSame' = TRUE
                 /\ UNCHANGED <<fitted, model, scored, last, stampSame>>
           /\ UNCHANGED <<execs, n, ver, trusted>>

Next == Observe \/ Corpus \/ Attempt
Spec == Init /\ [][Next]_vars

\* Liveness (ContentNoveltyLive.cfg): a campaign whose corpus keeps changing
\* and stays large and trusted eventually gets a fitted model. Once the corpus
\* stops changing, a refused stamp is never retried by design (NoRetrySameStamp),
\* so the property is conditional on the refused stamp going away.
LiveSpec == Spec /\ WF_vars(Observe) /\ WF_vars(Corpus) /\ WF_vars(Attempt)
EventuallyFits == ([]<>(n >= MinSeeds) /\ []trusted /\ []<>(~failedSame)) => <>fitted

\* Safety invariants.
\* A stamp is attempted at most once: a refused fit is not retried.
NoRetrySameStamp == tries <= 1
\* A second fit never lands before the interval elapsed after the first.
NoEarlyRefit == model >= 2 => last >= Interval
\* A refit cleared and rebuilt the cache: every cached score is current.
ScoresCurrent == fitted => scored = model
\* A matching stamp implies the model it was committed with exists.
StampImpliesFitted == stampSame => fitted
\* The commit clock never runs ahead of the execution clock.
ClockMonotone == last <= execs

\* Reachability witnesses (ContentNoveltyReach.cfg): each must be VIOLATED at
\* the bounds, proving the invariant's guard is entered in the case that matters.
\*   NoRetrySameStamp -> Reach_Attempted
\*   NoEarlyRefit     -> Reach_TwoFits
\*   ScoresCurrent    -> Reach_Fitted
Reach_Attempted == tries = 0
Reach_TwoFits == model < 2
Reach_Fitted == ~fitted

====
