# Phase 5C Section 6 — Isolating the source of TD-MPC2 failure

Script: `phase5c_tdmpc2/scripts/section6_oracle_ranking.py` (the offline
oracle experiment). Results: `runs/phase5c_tdmpc2_v1/section6_oracle_ranking.json`.
Checkpoint: Section 4's 10,000-transition single-task checkpoint.

## 6.1 Method

At 5 real decision points from an actual closed-loop rollout on
`fixed_target_regulation`, 40 candidate action sequences (horizon 5,
zero-mean Gaussian in unit action space, clipped acceleration-feasible —
the same population style `ConstrainedMPPIPlanner.plan()` samples
internally) were scored two ways from the IDENTICAL real state:

1. **Learned score**: `ConstrainedMPPIPlanner._latent_rollout_return()`
   — the planner's own dynamics/reward/value pipeline, exactly as used
   in real planning.
2. **Oracle score**: each candidate replayed through the REAL, corrected
   nonlinear simulator (save/restore, never mutating the persistent
   real env — Section 12's convention), real tracking SSE over the
   candidate's horizon.

A Spearman-style rank correlation between the two scores at each
decision point, plus a separate single-step check (model-predicted
reward vs. the REAL reward actually observed for the SAME first action
from the SAME real state — this isolates the reward head from any
multi-step dynamics compounding).

## 6.2 Result: the learned ranking is uncorrelated with reality — and favorable actions are NOT absent

| Tick | Spearman (learned vs oracle) | Single-step reward-pred corr | n oracle-feasible / 40 | Learned top-1's real rank (of 40) | Oracle top-1's learned rank (of 40) |
|---|---|---|---|---|---|
| 0 | 0.055 | -0.016 | 40 | 23 | 14 |
| 1 | 0.345 | -0.097 | 40 | 38 | 24 |
| 2 | -0.062 | 0.091 | 40 | 30 | 4 |
| 3 | -0.150 | -0.031 | 40 | 25 | 39 |
| 4 | -0.119 | -0.026 | 40 | 26 | 11 |
| **Mean** | **0.014** | **-0.016** | 40.0 | 28.4 | 18.4 |

**All 40 candidates were oracle-feasible at every decision point** —
favorable, low-cost actions are genuinely PRESENT in the candidate
population at every one of these 5 decisions (oracle-achievable SSE
ranged 744–974 across the 5 points). The planner's own top choice,
however, lands at an average real rank of **28.4 out of 40** — worse
than the median candidate, not merely "not the best." The mean Spearman
correlation across all 5 points is **0.014** — statistically
indistinguishable from the 0 expected under a RANDOM ranking.

**This directly answers the directive's explicit question**: the
failure is not that favourable actions are absent from the candidate
population (candidate generation is not the demonstrated bottleneck
here — all 40 stayed feasible at every point); it is that the learned
model ranks them essentially no better than chance.

## 6.3 The reward head itself is already uncorrelated with reality — even one step ahead

The single-step check isolates the reward head from any multi-step
dynamics-compounding effect: `model.predicted_reward(z0, a0, task)` for
each candidate's FIRST action, compared against the REAL reward the
environment actually returned for that exact action from that exact real
state. Mean correlation: **-0.016** — also indistinguishable from zero.
This is a stronger, more specific finding than "the multi-step rollout
accumulates error": the breakdown is present from the very first
predicted step, before any dynamics-model error could compound across a
horizon.

## 6.4 Attribution across the 9 directive-named components

| Component | Evidence | Verdict |
|---|---|---|
| Candidate trajectory generation | 6.2: all 40 candidates oracle-feasible at every decision point, with genuinely low achievable cost present | **Not the bottleneck** |
| Candidate feasibility filtering | 6.2: filtering did not need to exclude anything here — nothing favorable was screened out | **Not demonstrated as a bottleneck** (a separate, disclosed limitation: this does not test whether filtering is ever too PERMISSIVE, only that it isn't blocking good options here) |
| **Reward prediction accuracy** | 6.3: single-step reward prediction ≈0 correlation with real reward | **Confirmed bottleneck** |
| Learned dynamics accuracy / multi-step prediction accuracy | 6.2's full-horizon ranking is equally uncorrelated with reality; Phase 5B Section 10's separately-measured prediction-error-accumulation (different checkpoint, cited not re-measured here) found ~54mm RMSE roughly FLAT across depths 1–15 — error is present even at depth 1, not something that only emerges from compounding | **Implicated, consistent with 6.3** |
| Terminal value estimation | Shares the same trained Q/value head whose TD-target depends on the same reward signal shown uncorrelated in 6.3; not isolated independently of the reward/dynamics pipeline in this pass | **Implicated, not independently isolated** |
| Policy-prior quality / action exploration | Section 5: the raw trained actor (same checkpoint family) violated a real constraint when evaluated without the training-time screen; Section 4: `pi_loss` trended upward over 50,000 transitions rather than down | **Implicated by a separate line of evidence (Sections 4–5), not directly tested by the oracle experiment itself** |
| Optimisation and training stability | Section 4.3: 50,000-transition run showed a long (~20,000-transition) regression after an early best, ending no better than the 10,000-transition checkpoint; `pi_loss` trending the wrong way overall | **Confirmed** (already established in Section 4, cited here) |

## 6.5 Conclusion

The dominant, most directly demonstrated failure source is the **reward
prediction / value pipeline** — not candidate generation, not
feasibility filtering. Good actions are available to the planner at
every tested decision point; the model simply does not know which ones
they are, and this is detectable from the very first predicted step, not
only after multi-step compounding. This is consistent with, and helps
explain, Phase 5B Section 11's finding that the full constrained-planner
system does not reliably outperform trivial (zero/random) baselines: a
planner that ranks candidates no better than chance cannot be expected
to choose better than chance either, regardless of how good its
candidate generation or constraint handling is.

## 6.6 AUDIT CORRECTION (appended 2026-12-21, from `phase5c_tdmpc2_v2_audit`)

**Correction 1 — mislabeled cross-reference removed above.** The
original 6.5 cited "Phase 5C Section 5's shared finding that the full
constrained-planner system does not reliably outperform trivial
baselines." Section 5 evaluated the **raw actor**, not the full
constrained planner (see Section 5's own audit correction, 5.6). That
clause has been struck from 6.5 above. The full planner's standing on
this exact task is established for the first time in the audit's §3.

**Correction 2 — "statistically indistinguishable from random" was not
actually tested.** 6.2 describes the mean Spearman correlation (0.014,
n=5 decision points) as "statistically indistinguishable from the 0
expected under a RANDOM ranking." No hypothesis test, confidence
interval, or permutation/bootstrap analysis was computed to support the
word "statistically" — the claim was a numerical observation (0.014 is
numerically close to 0) dressed as a statistical one. With n=5
decision points, the actual per-point correlations (0.055, 0.345,
-0.062, -0.150, -0.119) vary enough that a proper uncertainty treatment
is needed before asserting equivalence to chance with any confidence
level. The qualitative finding (the mean is near zero and the sign
varies across points, including one meaningfully positive point, 0.345
at tick 1) is retained as an observation; the audit's §5 reruns this
experiment with more decision points and an explicit uncertainty
treatment (bootstrap CI over decision points) rather than asserting
"statistically indistinguishable" from a 5-point mean.

**Correction 3 — "all candidates feasible" does not by itself establish
candidate usefulness.** 6.2/6.4 correctly established that candidate
generation is not blocking good options from being PRESENT (all 40
candidates were oracle-feasible), but "present" is not the same as
"usefully differentiated" — if all 40 candidates in the sampled
population happened to have similar oracle returns (little genuine
spread), a near-zero rank correlation would be far less informative
about the model's ranking ability than if the population spanned a wide
range of outcomes. The original write-up did not report the oracle
return range's informativeness this way. 6.2 does report
oracle-achievable SSE ranging 744–974 across the 5 points, i.e. a
~24-33% relative spread at each point — a real but moderate spread, not
dramatic. The audit's §5 explicitly reports, per decision point, the
best candidate's improvement over a zero-action/hold baseline and the
selected candidate's regret against the best achievable, which is a
more direct and interpretable measure of "were useful candidates
present and was the selection good" than rank correlation alone.

**Correction 4 — the `pi_loss` citations in 6.4's table (rows "Policy-
prior quality/action exploration" and "Optimisation and training
stability") rely partly on Section 4's original, overreaching framing
of `pi_loss` as evidence of actor degradation.** Per Section 4's own
audit correction (4.7), `pi_loss`'s upward trend is an ambiguous
observation, not independently demonstrated to reflect deteriorating
actor optimisation (it is also consistent with concurrent critic-output
drift, which this phase's own finding that the critic is poorly
calibrated against reality makes plausible, not merely hypothetical).
The "Optimisation and training stability" row's **Confirmed** verdict
is retained, but on the basis of the directly-measured, non-monotonic
tracking-error trajectory alone (Section 4.3's table), not on the
`pi_loss` trend. The "Policy-prior quality/action exploration" row's
hedge ("implicated by a separate line of evidence... not directly
tested") is unchanged and remains appropriately cautious.
