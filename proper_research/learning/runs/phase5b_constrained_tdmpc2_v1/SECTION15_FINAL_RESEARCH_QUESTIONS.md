# Section 15 — Final research questions

Answered directly, including negative findings and incomplete comparisons,
per the directive's explicit instruction not to soften or omit them.

## 1. Which constraints caused the original RL failures?

A single constraint family, confirmed by direct reproduction (Section 2,
`section2_summary.json`): **all 5 reproduced Phase 5A evaluation episodes
terminated at tick 45 via `geometric_violation_tcp_workspace`**, with the
final TCP-workspace margin already razor-thin (≈0.0024, essentially zero)
at the moment of violation. No other constraint family (joint/insertion box,
velocity) was ever the proximate cause in any reproduced episode.

## 2. Did incomplete planner-level constraint handling contribute to the failures?

Yes, directly confirmed, not inferred. Phase 5A's own planner
(`phase5a_tdmpc2/models/planner.py`) carries an explicit, disclosed scope
limitation in its own docstring: its "independent feasibility check" never
included `tcp_workspace_margin_m` at all — only a one-step Euler
extrapolation against joint/insertion box and velocity margins. It never
propagated candidate trajectories through TCP-workspace checking across any
horizon. This is the exact constraint family Q1 identifies as the actual
failure cause. Section 4's `ConstrainedMPPIPlanner` fixes this with
full-horizon, multi-constraint (box/velocity/acceleration/TCP-workspace)
checking, independently re-verified after elite averaging.

## 3. Did the original reward structure incentivize early termination?

**More precise than a flat yes/no** (Section 5 §5.3, confirmed by explicit
numeric computation, not assumption): early termination does NOT beat
success (an episode failing at tick 20 scores a clearly worse discounted
return, -3.46, than full completion's 0.189). The real, confirmed bug is
narrower: **late failure is nearly indistinguishable from success** under
the trainer's own `gamma=0.95` over 212-tick episodes — perfect tracking to
completion (0.189 discounted) and perfect tracking for 190 ticks followed
by a constraint violation (0.188 discounted) are numerically
indistinguishable, because `gamma**190 ≈ 7e-5` renders the ±10
terminal bonus/penalty functionally worthless by that point in the episode.
A separate, confirmed bug (§5.2): `path_fraction_complete` was computed from
a tick index, not actual instrument progress. Both are real, both are
disclosed, neither is "the reward tells the agent to fail early."

## 4. Can the corrected RL controller complete an entire trajectory requiring genuine magnetic bending?

**No, not demonstrated.** All 6 of Section 9's training runs (3 seeds ×
{scratch, pretrained}, 10,000 transitions each) ended with
`final_stage: "A_point_reaching"` and `highest_stage_mastered: -1` — the
curriculum's own dual-criteria promotion logic (completion rate AND
tracking threshold, Section 8) was never satisfied even once across
~167-169 episodes per run, so training never advanced past Stage A (fixed
insertion, single-point reaching) to any stage requiring sequential
targets, moving references, or the full 25–90mm range. Separately, Section
11 found the resulting controller survives (100% survival, 0 violations
across 10 genuinely varied episodes) but only reaches the 8mm tracking
threshold in 30% of those episodes. **Survival without reliable tracking
success, and no curriculum progression beyond the simplest stage, are both
disclosed as-is.**

## 5. Does supervised dynamics pretraining improve RL learning efficiency?

**No consistent advantage found** (Section 9 §9.8). Comparing pretrained
vs. scratch initialization across all 3 seeds at the matched 10,000-transition
pilot budget showed no seed-robust pattern favoring pretraining — the
figures in `figures/section9_learning_curves.png` show scratch and
pretrained runs interleaved rather than cleanly separated, and policy loss
actually trends upward over training for several runs of both conditions.
This is reported as a negative finding, not reframed as inconclusive-due-to-budget.

## 6. Does predictive planning outperform the actor alone?

**Mixed, reported honestly rather than resolved one way.** Section 11:
`constrained_tdmpc2` (planning) scores better on failure-inclusive cost
(6.10mm vs. `policy_prior_alone`'s 8.94mm — planning wins) but WORSE on
tracking-success rate (30% vs. 40% — the actor alone wins). Both numbers
come from the same 10 genuinely varied episodes. No single clean answer is
supported by this evidence; both metrics are reported rather than picking
whichever favors planning.

## 7. Does the controller operate without a precomputed joint configuration schedule?

**Yes, architecturally confirmed.** `ConstrainedTDMPC2Controller`
(Section 10/11/13) never reads `raw_env.schedule` or `raw_env.analytical` —
it is driven entirely by the learned world model, the live observation, and
the real `DelayAccumulator` state (used only for feasibility screening, per
Section 11's disclosed information-advantage table). This holds regardless
of the controller's measured tracking performance (Q4, Q6, Q8).

## 8. Does TD-MPC2 outperform simple learned predictive control and analytical linearized MPC?

**No** (Section 11). Failure-inclusive score: `constrained_tdmpc2` 6.10mm,
worse than both `model_b_predictive` (5.44mm) and `analytical_linearized_mpc`
(4.24mm). Tracking success: 30% vs. 20% and 80% respectively — TD-MPC2 beats
`model_b_predictive` on success rate but loses on score, and loses to
`analytical_linearized_mpc` on both metrics. This is a clear, disclosed
negative result for the overall claim that the full learned system
outperforms simpler baselines.

## 9. How does it compare with our actual scheduled analytical MPC?

**Far worse, as expected given the large disclosed information
advantage on the other side** (Section 11): `scheduled_analytical_mpc`
scores 0.20mm with 100% tracking success, against `constrained_tdmpc2`'s
6.10mm / 30%. This comparison is not apples-to-apples — the scheduled
controller's offline Jacobian schedule was built with knowledge of the
exact reference it is evaluated against, an advantage no learned controller
has — but the gap is wide enough that closing it is clearly unresolved
regardless of that caveat.

## 10. Can it generalize across different insertion lengths?

**Not tested, and not trained to.** Stage F (25–90mm extended insertion
range) was defined in the Section 8 curriculum but, per Q4's finding, no
training run ever progressed past Stage A, so the extended range was never
exercised during training. Section 10/11/13's evaluations all used the
narrow default reference's own insertion span (~25.0–27.7mm). This question
is answered as **untested**, not as a false negative or false positive.

## 11. Is constrained predictive planning computationally compatible with the 100ms control period?

**No** (Section 13, 1000 real decisions, horizon=4 — the best-performing
horizon per Section 10). The full constrained planner alone misses the
100ms deadline on 15.8% of decisions (median 98.5ms) and misses 70ms on
100%. The realistic combined decide-then-execute loop misses 100ms on
91.6% of decisions (median 127.1ms). This is on a single-process,
non-optimized Python/PyTorch CPU implementation — not a claim about what
optimized/dedicated hardware could achieve — but as built and measured, it
does not meet either stated deadline for the large majority of decisions.

## 12. What remains before introducing vessel contact?

In priority order, given everything found in this campaign:

1. **Get the curriculum to actually progress.** No run reached beyond
   Stage A in 10,000 transitions (Q4) — contact adds substantial task
   complexity on top of a system that has not yet mastered unconstrained
   point-reaching. Understanding why promotion never triggers (budget too
   short, thresholds too strict, or a genuine learning plateau) should
   precede adding contact.
2. **Wire the corrected reward into live training.** Section 5's
   `RewardConfigV2` was designed and unit-tested but never connected to
   Section 9's actual training loop (disclosed limitation,
   `SECTION9_TRAINING_CAMPAIGN.md` §9.1) — Section 9 trained under the
   original V1 reward, including its confirmed late-failure-is-nearly-free
   issue (Q3).
3. **Close the real-time gap.** A controller requiring contact-awareness
   will only need MORE computation per decision, not less; at ~127ms
   combined-loop median already exceeding 100ms by ~27% even at the
   shortest tested horizon, this must be addressed before adding further
   per-tick cost.
4. **Re-run training with the two now-fixed planner bugs in the loop.**
   Section 9's actual training used a separate single-step
   `select_training_action` screening function, not the full
   `ConstrainedMPPIPlanner` (which had its own, separately-discovered
   acceleration-unaware-candidate and NaN-elite bugs, found only while
   building Section 10 — after Section 9's training had already run). A
   fresh training campaign using the corrected planner end-to-end has not
   been done.
5. **Demonstrate a clear win over the simple baselines first.** Q8 found
   the full learned system currently loses to both a memoryless learned
   predictor and a re-linearized analytical controller on this task
   alone — adding contact modeling on top of a system that does not yet
   beat simple free-space baselines would make isolating the cause of any
   future contact-related failure substantially harder.
6. **Validate the extended 25–90mm range** (Q10) at least in simulation
   before any contact work, since contact dynamics are expected to vary
   with insertion depth.

No contact modeling, catheter interaction, hardware execution, or further
architecture search was performed in this campaign, per the directive's
explicit instruction to stop here.
