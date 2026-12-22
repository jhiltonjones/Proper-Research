# Phase 5C Section 8 — Generalization evaluation

Script: `phase5c_tdmpc2/scripts/section8_generalization.py`. Results:
`runs/phase5c_tdmpc2_v1/section8_generalization.json`.

## 8.1 Scoping decision (disclosed)

The directive's own Section 8 heading says to evaluate generalisation
**only after competency is demonstrated**. Sections 4–6 did not
demonstrate reliable single-task competency for TD-MPC2: single-task
training showed only a small, early, non-durable tracking-error
improvement that regressed with more data (Section 4); even the best
checkpoint lost to zero-action and random-feasible baselines in
closed-loop evaluation (Section 5); and the planner's candidate ranking
was shown statistically indistinguishable from random, with the reward
head itself uncorrelated with reality even one step ahead (Section 6).
Running a full 3-independent-seed TD-MPC2 retraining-and-generalization
campaign on top of that evidence would be a large compute expenditure
unlikely to produce an interpretable signal, and would risk implying
more confidence in the method than is warranted.

Instead: the two methods that showed genuine competence in Section
5 — `bc_student` and `analytical_mpc_teacher` — are the ones treated as
"progressing to formal comparison" here. `bc_student` is cheap to
retrain, so it gets the directive's 3-independent-seed treatment (same
208 shared teacher demonstrations, 3 independently-seeded trainings).
`analytical_mpc_teacher` is deterministic (no seed dependence) and
included as the reference. `tdmpc2_from_scratch` (Section 4's existing
10,000-transition checkpoint) is included as a **single-seed, explicitly
bounded check, not a formal comparison** — it costs nothing extra (no
new training) and is directly informative either way, but conclusions
from it are held to a lower evidentiary standard than the 3-seed BC
results. `model_b_predictive`/`random_feasible`/`zero_action` are
included as before.

## 8.2 Held-out tasks

All 3 of Section 3's frozen benchmark tasks never used for any training
or demonstration-collection in this phase — `straight_insertion_tracking`,
`single_direction_lateral_bending`, `smooth_combined_insertion_and_bending`
— all within the established 25–90mm simulation-only insertion envelope.
(`fixed_target_regulation`, the 4th frozen task, is the one used for all
training/demonstration-collection throughout Sections 4–6 and is
excluded here as not held-out.)

## 8.3 Results

### straight_insertion_tracking (teacher's own Section 3.3 number: mean 8.23mm / final 14.98mm — reproduced here)

| Controller | Survival | Mean tracking error (mm) | Final error (mm) |
|---|---|---|---|
| bc_student (3 seeds) | 1.00 | 10.51 (per-seed 10.94/10.56/10.02) | **24.81** |
| analytical_mpc_teacher | 1.00 | 8.23 | 14.98 |
| tdmpc2_from_scratch (1 seed) | 1.00 | 9.24 | 15.15 |
| model_b_predictive | 1.00 | 8.24 | 14.97 |
| random_feasible (n=5) | 1.00 | 8.45 | 15.14 |
| zero_action | 1.00 | 8.26 | 15.00 |

### single_direction_lateral_bending (teacher's own Section 3.3 number: mean 5.63mm / final 10.96mm — reproduced here)

| Controller | Survival | Mean tracking error (mm) | Final error (mm) |
|---|---|---|---|
| bc_student (3 seeds) | 1.00 | 6.22 (per-seed 6.38/7.30/4.98) | **17.24** |
| analytical_mpc_teacher | 1.00 | 5.63 | 10.96 |
| tdmpc2_from_scratch (1 seed) | 1.00 | 8.58 | 10.62 |
| model_b_predictive | 1.00 | 9.72 | 19.00 |
| random_feasible (n=5) | 1.00 | 7.78 | 12.49 |
| zero_action | 1.00 | 6.87 | 11.35 |

### smooth_combined_insertion_and_bending (teacher's own Section 3.3 number: mean 14.36mm / final 32.14mm — reproduced here)

| Controller | Survival | Mean tracking error (mm) | Final error (mm) |
|---|---|---|---|
| bc_student (3 seeds) | 1.00 | 19.83 (per-seed 18.74/20.10/20.66) | **46.91** |
| analytical_mpc_teacher | 1.00 | 14.36 | 32.14 |
| tdmpc2_from_scratch (1 seed) | 1.00 | **6.48** | **7.94** |
| model_b_predictive | 1.00 | 15.88 | 33.54 |
| random_feasible (n=5) | 1.00 | 10.55 | 25.08 |
| zero_action | 1.00 | 11.45 | 26.83 |

## 8.4 Verdict: the BC student does NOT generalize — it overfit to the single demonstrated task

On its training task (`fixed_target_regulation`, Section 5), `bc_student`
closely reproduced the teacher: 2.57mm final error vs. the teacher's
1.55mm. On all 3 held-out tasks, consistently across all 3 independent
seeds, `bc_student` is the **worst or near-worst** of all 6 controllers:
24.81mm, 17.24mm, and 46.91mm final error respectively — losing to
`zero_action` on 2 of 3 held-out tasks (straight_insertion: 24.81 vs
15.00; combined: 46.91 vs 26.83) and to `random_feasible` on all 3. This
is the plausible overfitting concern flagged when Section 5's BC student
was first trained on only 208 demonstration pairs collected from a
single task: a small MLP trained by pure behavior-cloning regression on
one narrow state distribution has no mechanism to extrapolate to states
it never saw, and the numbers here confirm it does not. **This is a
real, checked result, not an assumption**: the degradation is large,
consistent across all 3 independent training seeds, and consistent
across all 3 held-out tasks — not a single noisy outlier.

## 8.5 A single-seed anomaly worth flagging, not overturning Sections 4–6

On `smooth_combined_insertion_and_bending` — the hardest of the 3
held-out tasks for every other controller, including the teacher
(32.14mm final error, its worst showing anywhere in this phase) — the
single-seed `tdmpc2_from_scratch` checkpoint scored **best of all 6
controllers** (7.94mm final, 6.48mm mean), beating the teacher by a wide
margin. This is a genuinely surprising, single-trial (N=1), non-formal
result (per the Section 8.1 scoping decision) and is reported as such:
it does not overturn Sections 4–6's evidence that this same checkpoint
family fails to reliably rank candidates better than chance and loses
to trivial baselines on its OWN training task. Plausible explanations
include simple chance on one episode, or some property of the combined
task's dynamics happening to suit whatever degenerate, smoothness-biased
behavior the undertrained policy settled into — not a demonstration of
real competence, since the same checkpoint was shown in Section 5 to
violate a constraint when evaluated without the training-time screen on
its OWN training task. On the other 2 held-out tasks the same checkpoint
is unremarkable (essentially tied with zero_action on
straight_insertion_tracking; worse on mean tracking error than the
teacher on lateral_bending, though marginally better on final error).
No further investigation of this anomaly was performed in this phase;
noting it is more honest than either suppressing it or treating it as
evidence of hidden competence.

## 8.6 Summary

Neither method claimed competence on a single held-out task survives
unqualified. The BC student's apparent competence (Section 5) was
narrow, task-specific imitation, not generalizable skill. The analytical
MPC teacher is the most consistently reasonable controller across all 3
held-out tasks, best or near-best on 2 of 3, consistent with it being a
privileged, re-linearizing classical controller rather than a learned
one. TD-MPC2 remains, on the weight of this phase's evidence (Sections
4, 5, 6, and the overfitting pattern confirmed here for BC), not a
demonstrated competent controller for this problem in its current form
— the one contrary single-trial data point in Section 8.5 is noted but
does not change that conclusion.

## 8.7 AUDIT CORRECTION (appended 2026-12-21, from `phase5c_tdmpc2_v2_audit`)

**Original claim treated as established** (8.6, now struck above): "the
analytical MPC teacher remains the most consistently reasonable
controller across all 3 held-out tasks (**never worse than the trivial
baselines**, and best or near-best on 2 of 3)."

**Checked against 8.3's own table, this is false for the third task.**
On `smooth_combined_insertion_and_bending`, `analytical_mpc_teacher`'s
final tracking error is **32.14mm**, while `zero_action` is **26.83mm**
and `random_feasible` is **25.08mm** — the teacher is **worse than both
trivial baselines** on this task, by 5.3mm and 7.1mm respectively. Its
mean tracking error (14.36mm) is also worse than both baselines'
(11.45mm and 10.55mm) on this same task. The parenthetical "never worse
than the trivial baselines" should not have been written without
re-checking it against 8.3's own numbers, which were already present in
the same document.

**Corrected summary**: the analytical MPC teacher is best or near-best
on 2 of the 3 held-out tasks (`straight_insertion_tracking`:
8.23/14.98mm, tied with the other reasonable controllers;
`single_direction_lateral_bending`: 5.63/10.96mm, the best of all 6),
but is the **worst of all 6 controllers by final error** on
`smooth_combined_insertion_and_bending` (32.14mm, vs. 25.08–33.54mm for
the others — only `model_b_predictive` at 33.54mm is worse). This is
consistent with, not contrary to, Section 3.3's own already-disclosed
limitation: `AnalyticalLinearizedMPCBaseline` has no reference-velocity
feedforward and structurally lags a continuously moving target, and
`smooth_combined_insertion_and_bending` is the fastest-moving,
most-aggressive reference among the 3 held-out tasks. The teacher's
generalization is therefore better characterized as "reasonable on
tasks with slow or primarily single-axis reference motion, degrading on
fast combined-motion references" rather than "never worse than trivial
baselines."
