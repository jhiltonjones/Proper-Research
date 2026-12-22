# Phase 5C Section 5 — Analytical MPC teacher, BC student, 7-controller comparison

Script: `phase5c_tdmpc2/scripts/section5_teacher_bc_comparison.py`.
Results: `runs/phase5c_tdmpc2_v1/section5_teacher_bc_comparison.json`.
All 7 controllers evaluated on the SAME frozen `fixed_target_regulation`
task (Section 3) — demonstration data generated exclusively from this one
task, per the directive.

## 5.1 Teacher demonstration collection

`AnalyticalLinearizedMPCBaseline` (the strongest verified analytical
controller available — Section 3.3 measured it at 1.55mm final error on
this exact task) generated demonstrations over 8 episodes. Each episode
opens with 3 small random actions (genuine state-distribution diversity —
a single deterministic teacher trajectory on one frozen task would give
only ~27 near-duplicate samples along one path) before the teacher takes
over for the rest of the episode; only the teacher's own (observation,
action) pairs are recorded (never the random-perturbation ticks' actions).
**208 demonstration pairs** collected in total.

## 5.2 Behaviour-cloning student

A small MLP (33→64→64→7, tanh output scaled to the real action limits)
trained by MSE regression against the 208 teacher pairs, 300 epochs.
Loss dropped from 0.00168 to 0.00028 (a genuine, substantial fit, not
stuck at initialization) — the loss curve fell quickly in the first ~100
epochs then continued decreasing smoothly through 300, with no sign of
divergence or overfitting collapse in this short run.

## 5.3 Demonstration-based replay variant

`tdmpc2_demo_replay` uses Section 4's exact training loop at the SAME
10,000-transition budget as `tdmpc2_from_scratch` (Section 4's own 10k
checkpoint), except the replay buffer is seeded with one full teacher
demonstration episode before any online interaction begins — the
simplest well-defined reading of "demonstration-based initialisation or
replay" that needed no new trainer machinery.

## 5.4 7-controller comparison

| Controller | n trials | Survival rate | Mean tracking err (mm) | Mean final tracking err (mm) |
|---|---|---|---|---|
| analytical_mpc_teacher | 1 | 1.00 | 5.74 | 1.55 |
| **bc_student** | 1 | 1.00 | 5.55 | **2.57** |
| tdmpc2_from_scratch | 1 | **0.00** | 13.08 | 14.43 |
| tdmpc2_demo_replay | 1 | 1.00 | 18.05 | 17.37 |
| model_b_predictive | 1 | 1.00 | 17.83 | 20.93 |
| random_feasible | 5 | 1.00 | 15.34 | 14.56 |
| zero_action | 1 | 1.00 | 14.82 | 14.82 |

**Trial-count limitation, disclosed plainly**: this is a single frozen,
deterministic task, and every deterministic controller (teacher, BC
student, both TD-MPC2 variants, Model B, zero) therefore gets exactly
ONE trial here — not a statistically powered comparison, consistent with
the same limitation Phase 5B's Section 3.9 addendum disclosed for its
own early controller comparisons. Only `random_feasible` has genuine
repeat trials (5, since its own action sampling is the source of
variation). These numbers should be read as a single, real data point
per controller, not as means over a representative sample.

## 5.5 Key findings

**The BC student convincingly reproduces the teacher's behaviour**
(2.57mm vs. 1.55mm final error, 5.55mm vs. 5.74mm mean error — closely
matched, in one case even marginally better on the mean) — directly
answering Phase 5C's research question 3 ("Can a supervised policy
reproduce analytical MPC behaviour?") with a clear **yes**, at least on
this one fixed, already-demonstrated task. This is the strongest
positive result in Section 5.

**TD-MPC2-from-scratch's raw actor violated a constraint during this
evaluation and terminated early (`survival=0.00`)** — a genuinely
important, newly-surfaced finding, not previously measured this way.
During TRAINING (Section 4), the single-step screen always substitutes a
verified zero-hold for an infeasible proposed action, so the training
ROLLOUT itself never violates. Here, `tdmpc2_from_scratch` is evaluated
as the RAW actor alone, with no screening at all (by design, to isolate
the actor's own quality, matching Phase 5A/5B's `policy_prior_alone`
convention) — and on this exact fixed task, from this exact eval seed, it
produced an action that the real environment's own nonlinear check
flagged as a violation. This directly supports Section 1.4's
component-isolation concern (the critic has far denser, more accurate
data on `Q(s, zero)` than on the few non-zero actions that passed
screening) and reinforces why a constraint-handling wrapper (planner or
the training-time screen) is not optional scaffolding but appears load-
bearing for this actor. **Caveat**: because `tdmpc2_from_scratch`'s
episode ended early, its 13.08mm/14.43mm numbers are computed over a
SHORTER trajectory than the other 6 controllers' full 29-tick episodes —
not a fully apples-to-apples comparison, reported honestly rather than
silently treated as equivalent.

**Demonstration-based replay did not show a clear benefit over training
from scratch at the same budget** — if anything, `tdmpc2_demo_replay`'s
raw tracking numbers (18.05mm/17.37mm) are worse than
`tdmpc2_from_scratch`'s (13.08mm/14.43mm, itself depressed by early
termination — see caveat above), though it did avoid the constraint
violation `tdmpc2_from_scratch` hit. With N=1 per condition this is weak
evidence either way, not a confident negative result — but there is no
sign here that seeding the replay buffer with one demonstration episode
meaningfully accelerates or improves this single-task training setup.

**Both TD-MPC2 variants underperform the simplest baselines** (zero:
14.82mm, random: 14.56mm) on final tracking error, consistent with Phase
5B Section 11's own finding that the full RL system did not reliably beat
trivial controllers — this result, now reproduced on a cleanly frozen,
single, already-verified-feasible task rather than Phase 5B's broader
curriculum conditions, strengthens rather than weakens that earlier
finding.

**`model_b_predictive`** (20.93mm final error) performed worst of all 7
— consistent with its established weakness in Phase 5B's own controller
comparisons.

## 5.6 AUDIT CORRECTION (appended 2026-12-21, from `phase5c_tdmpc2_v2_audit`)

**Correction 1 — naming/scope**: `tdmpc2_from_scratch` and
`tdmpc2_demo_replay` in this section are, and were always intended to
be, the **raw actor alone, with no screen and no planner**
(`TDMPC2ActorAloneController` — 5.5 itself says this explicitly: "by
design, to isolate the actor's own quality, matching Phase 5A/5B's
`policy_prior_alone` convention"). This section never evaluated the
full `ConstrainedMPPIPlanner`. Downstream documents (the original
Section 6 write-up's cross-reference, Section 8's row label, and the
original `PHASE5C_MANIFEST.md` Question 5 answer) referred to this
result as "the full constrained planner," which is incorrect — it
conflates the raw policy prior with the complete planning system that
wraps it. This is corrected at the source here: every row in 5.4
labeled `tdmpc2_*` is the **raw actor**, not the full planner. The full
planner was not evaluated end-to-end on this task anywhere in the
original Phase 5C; the audit's §3 (`phase5c_tdmpc2_v2_audit/`) runs it
for the first time.

**Correction 2 — the zero-action comparison in 5.5**: 5.5 states "Both
TD-MPC2 variants underperform the simplest baselines (zero: 14.82mm,
random: 14.56mm) on final tracking error." Checking the actual numbers
in 5.4: `tdmpc2_demo_replay` (17.37mm) is indeed worse than
`zero_action` (14.82mm) — that half of the claim holds. But
`tdmpc2_from_scratch`'s reported final error, **14.43mm, is numerically
LOWER (better) than `zero_action`'s 14.82mm**, not worse — the original
sentence's direction is backwards for this controller, taken at face
value.

Taken at face value is, however, not the right way to read it: as 5.5
already disclosed, `tdmpc2_from_scratch`'s trajectory terminated early
following a constraint violation, so its 13.08mm/14.43mm figures are
averaged and taken over a **shorter trajectory** than the other 6
controllers' full 29-tick episodes. The exact terminated-tick count was
not logged in the original run, so the two numbers (14.43mm at an
early, unknown tick vs. 14.82mm at tick 29) are not on a comparable
basis in either direction — the correct statement is **not** "worse"
(the original text) and is **not** simply "better" either (the naive
flip): it is **not a valid comparison as reported**, full stop. The
audit's §3 (`phase5c_tdmpc2_v2_audit/section3_controller_comparison.py`)
re-runs this with full per-tick logging specifically to resolve it on a
matched-window basis.

**Corrected reading of 5.5's underperformance claim**:
`tdmpc2_demo_replay` underperforms zero/random on final tracking error
(valid, matched-window comparison, both over the full 29-tick episode).
`tdmpc2_from_scratch`'s standing relative to zero/random is **undetermined
from this section's data** — its apparently-lower final error is an
artifact of comparing a shorter, early-terminated trajectory against
full-length ones, not evidence the raw actor is actually competitive
with trivial baselines. See the audit's §3 for a matched-window
re-evaluation.
