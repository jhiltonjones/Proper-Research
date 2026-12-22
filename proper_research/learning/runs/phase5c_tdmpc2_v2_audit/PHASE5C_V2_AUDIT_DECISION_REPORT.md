# Phase 5C audit — decision report

Directive: "Phase 5C reconciliation and controlled planner evaluation" (point 8).
All work in this report is simulation-only; no production controller, calibration, or
physical constraint was modified; no checkpoint, result, or report from
`phase5c_tdmpc2_v1` was altered (only append-only corrections were added); all new work
lives under `phase5c_tdmpc2_v2_audit/`; no larger training campaign or new architecture
was implemented; nothing in this audit was committed.

Source hashes: repo HEAD `a2f872da24453241ce63ca8b7e85dac47934c4ec` (branch `rl_train`);
checkpoint `runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt`,
sha256 `c0455553...b769e0c` (full: see `SECTION2_BENCHMARK_VERIFICATION.md`).

## 1. Can the full constrained planner complete the verified fixed-target task?

**No.** Using Section 2's explicit, pre-registered success criteria (constraint survival;
mean tracking error ≤10mm over the full episode, reusing Phase 5B's own Stage-A curriculum
threshold; dwell — last-5-tick mean ≤5mm):

| Controller | Survival | Task success (≤10mm) | Dwell (≤5mm) | All 3? |
|---|---|---|---|---|
| full_constrained_planner | PASS | FAIL (13.04mm) | FAIL (13.58mm) | **No** |
| actor_with_training_screen | PASS | FAIL (13.15mm) | FAIL (14.15mm) | **No** |
| analytical_mpc_teacher | PASS | PASS (5.74mm) | PASS (1.58mm) | **Yes** |
| bc_student | PASS | PASS (5.55mm) | PASS (2.64mm) | **Yes** |
| zero_action | PASS | FAIL (14.82mm) | FAIL (14.82mm) | No |

(Source: `SECTION3_CONTROLLER_COMPARISON.md` §3.3/3.4, identical initial conditions,
seed=0.) The teacher and BC student both pass all three criteria; the full planner does not,
and is statistically indistinguishable from the simpler training-time screen at every matched
window (Section 3 §3.2).

## 2. Are useful candidates present?

**Marginally — a small, quantified, genuine effect, not absent and not large.** Over a
matched 5-tick, terminal-value-excluded horizon, replayed through the real simulator
(`SECTION5_CANDIDATE_RANKING_MATCHED.md`): the best candidate in a 42-candidate pool (40
random + zero + teacher-generated) beats the zero-action candidate's own oracle return by a
mean of **0.030 reward-units**, and zero-action is itself the oracle-best choice at **8/14
(57%)** of tested decision points — more often than the teacher (2/14) or any individual
random sample. This is not evidence that movement is never useful (the teacher achieves
1.55mm tracking over a full episode); it is evidence that at this short horizon, V2's
smoothness penalty dominates the achievable spread between candidates enough that holding is
usually close to optimal by this specific metric.

## 3. Can the model rank candidates using the actual training objective?

**Weakly, and unevenly.** Three separated comparisons, each with a proper bootstrap CI and
per-point significance test over 14 decision points (not a bare "near zero" claim):

| Comparison | Mean Spearman ρ | 90% bootstrap CI | Individually significant (p<0.05) |
|---|---|---|---|
| (a) Immediate reward | 0.218 | [0.140, 0.289] | 4/14 |
| (b) Finite-horizon return, terminal excluded | 0.124 | [0.043, 0.208] | 2/14 |
| (c) Terminal value, vs. a matched zero-action continuation | −0.036 | — | (no signal) |

Both (a) and (b)'s CIs exclude zero — a genuine, small, positive ranking ability exists,
correcting the original Section 6's "statistically indistinguishable from random" (which
rested on 5 points with no uncertainty estimate at all). The terminal value, however, shows
no measurable ranking ability under a matched continuation policy. The immediate-reward
head's own predictions also span a range ~3.2x narrower than the true reward range across
candidates — it under-discriminates, capping its own usefulness even where its sign is
informative.

## 4. Is the main unresolved issue reward prediction, dynamics, terminal value, action handling, exploration, or evaluation?

**Reward and value learning dynamics during online training — specifically, not a dynamics,
action-handling, or evaluation-plumbing defect, and not a basic capacity limit of the reward
head or actor.** Evidence, triangulated across this audit:

- **Action handling, dynamics indexing, observation construction, delay/history restoration,
  termination/truncation value targets**: all 8 independent consistency checks passed
  (`SECTION4_CONSISTENCY_CHECKS.md`) — ruled out.
- **Reward head capacity/scaling/precision**: a freshly-initialized reward head, trained
  supervised on a small fixed real dataset, reaches correlation ≈1.0 — the architecture is
  fully capable (`SECTION6_BOUNDED_ISOLATION.md` §6a) — ruled out as a capacity explanation.
- **Actor optimization mechanics**: with the critic explicitly frozen, pi_loss decreases on
  19/20 consecutive gradient steps on a fixed real batch — the actor's own update is
  mechanically sound (§6b) — ruled out.
- **What remains demonstrably weak**: the *online-trained* reward head's discrimination
  (§5a) and the *online-trained* terminal value's calibration (§5c), neither of which is
  explained by capacity, scaling, or plumbing. This points at the training **process** —
  most plausibly the reward head/critic co-adapting under a moving, non-stationary target
  concurrently with the encoder and policy — as the locus of the defect, consistent with
  (and now narrowing) the original Section 6 finding.

## 5. Does planning improve on the screened actor?

**No, not measurably.** `full_constrained_planner` (mean 13.04mm / final 13.58mm / 7
fallbacks) and `actor_with_training_screen` (mean 13.15mm / final 14.23mm / 4 fallbacks) are
nearly identical at every matched window (first 5/10/20 ticks and full-length,
`SECTION3_CONTROLLER_COMPARISON.md` §3.2/3.4). The planner's added machinery — multi-candidate
sampling, FK-based multi-step constraint checking, CEM-style elite refinement — adds no
measurable benefit over the single-step acceleration/box screen already used during training,
on this task, with this checkpoint. Separately (§5c), the planner's own top-ranked candidate
is independently confirmed feasible only **5/14 (35.7%)** of the time — a meaningful share of
its fallback usage is attributable to the ranking criterion itself preferring infeasible
actions, not only to legitimate near-boundary cases.

## 6. Which results genuinely justify changing architecture?

**None, decisively yet.** The components that make up the current TD-MPC2-style pipeline —
dynamics, action handling, observation/task construction, reward-head architecture, actor
optimizer — are each shown here to work correctly in isolation. What is shown to be weak is
specific to *this checkpoint's online-trained* reward and value estimates. That is evidence for
**debugging/improving the training process of the existing architecture**, not for replacing
it. Per the directive, this inconclusiveness is explicitly **not** treated as grounds to
recommend residual RL or any other new architecture.

What *does* genuinely justify continued investment, independent of architecture: a working,
verified baseline already exists on this task (teacher 1.55mm final, BC student 2.57mm final,
both passing all 3 criteria) — any future learned controller has a real, non-trivial target to
beat, and a real comparison point to detect regressions against.

## Corrected tables (superseding `phase5c_tdmpc2_v1` where they conflict)

See the per-section audit files for full tables:
`SECTION2_BENCHMARK_VERIFICATION.md`, `SECTION3_CONTROLLER_COMPARISON.md`,
`SECTION4_CONSISTENCY_CHECKS.md`, `SECTION5_CANDIDATE_RANKING_MATCHED.md`,
`SECTION6_BOUNDED_ISOLATION.md`, `SECTION7_TIMING_VERIFICATION.md`. Append-only corrections
were also added to the end of each original `phase5c_tdmpc2_v1/SECTION*.md` file and to
`PHASE5C_MANIFEST.md`, quoting the original claim before correcting it.

## Reproduction commands

```
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section2_benchmark_verification.py
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section3_controller_comparison.py
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section4_consistency_checks.py
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section5_candidate_ranking_matched.py
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section6_bounded_isolation.py
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section7_timing_verification.py
```
All scripts are seeded (seed=0 or an explicit per-point seed) and were run once each as
reported; no cherry-picking across runs occurred.

## Remaining limitations

- Section 5/6/7 draw on a single checkpoint and a single task (`fixed_target_regulation`);
  generalization of these specific diagnostic numbers to other checkpoints/tasks is not
  established.
- Section 5's 14 decision points, while a substantial improvement on the original 5, are still
  drawn from one rollout under one policy (`actor_with_training_screen`); a different
  state-visitation distribution could shift the correlation estimates.
- Section 6's reward-head overfit test used the *trained-but-frozen* encoder's z; it does not
  test whether the encoder itself could be retrained to produce an even more informative z —
  only that the existing z is already sufficient for near-perfect offline reward fitting.
- The root cause of *why* online training produces a poorly-discriminating reward head and
  miscalibrated terminal value (as opposed to merely confirming that it does) is not
  established here — that requires a dedicated training-dynamics investigation, out of this
  audit's bounded scope.
- Section 7's plant (`env.step()`) timing is a simulation-specific cost, explicitly not part of
  a real deployed controller's budget; this is flagged in `SECTION7_TIMING_VERIFICATION.md`
  but worth restating here to avoid it being read into any real-time feasibility verdict.

## Retained observation (not further investigated here)

`tdmpc2_from_scratch` (the raw actor) scored best of all 6 controllers tested in the original
Phase 5C Section 8 on `smooth_combined_insertion_and_bending` (7.94mm final, 6.48mm mean),
beating the teacher (32.14mm final) by a wide margin — a single-seed, single-trial anomaly,
not re-investigated here because that task's reachability under Section 2's explicit success
criteria remains **unverified** (per audit §2, the 3 moving tasks' targets/timing were
deliberately left unchanged and unverified). This observation should be revisited once that
task has a verified, passing baseline of its own — not used on its own to argue the raw actor
"works," consistent with Section 5/8.5 of the original report's own framing of it as
single-trial and non-formal.

## Recommended next experiment (smallest supported by this evidence)

**A bounded offline-refit diagnostic, not a new training campaign or architecture:** freeze
the existing trained encoder, and retrain *only* the reward head and critic on the full
existing replay buffer (not a new 108-transition sample) via ordinary supervised/TD regression
with a **stationary** target (no concurrent encoder/policy update), then re-run this audit's
Section 5 matched-objective ranking comparison against the SAME oracle. If discrimination and
terminal-value calibration recover to something close to Section 6a's near-perfect offline
fit, that pinpoints the *online, moving-target, jointly-trained* loop (not data quantity or
architecture) as the cause, and motivates a small, targeted fix (e.g. periodic frozen-target
refitting, a slower critic/encoder learning-rate ratio, or increased replay diversity) before
any larger campaign or architecture decision is made.

## Task status

Task #196 complete. All 8 directive points addressed.
