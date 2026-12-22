# Phase 5C audit, Section 3 — 7-way controller comparison, full diagnostics

Script: `phase5c_tdmpc2_v2_audit/scripts/section3_controller_comparison.py`.
Results: `runs/phase5c_tdmpc2_v2_audit/section3_controller_comparison.json`
(full per-tick log for every controller, every tick: proposed/screened/
applied actions, fallback reason, independent feasibility re-check,
constraint margins, pending delayed-command count, termination reason).
Same checkpoint (Section 4's 10,000-transition one), same task
(`fixed_target_regulation`), same reset seed (0) as Section 2.

**This is the first time in Phase 5C (original or audit) that the full
`ConstrainedMPPIPlanner` is run end-to-end, closed-loop, on this
benchmark task** — every prior reference to "the full planner" in the
original write-ups actually described the raw actor alone (corrected in
SECTION5 §5.6 and SECTION6 §6.6 of the original run).

## 3.1 Training-procedure deviation, confirmed and precisely characterized

Section 4's single-task training used `select_training_action` — one
stochastic actor sample, acceleration-clipped, single-step-feasibility-
screened, with an **unverified** zero-hold fallback — for every
training-time action. The full multi-candidate `ConstrainedMPPIPlanner`
was never invoked during training data collection (re-confirmed by
direct source reading here, matching the original Section 1.3 finding).

This is a genuine structural deviation from the official TD-MPC2 online
procedure (Hansen et al.), which plans with MPPI/CEM — multiple sampled
candidates, latent rollout, iterative elite refinement — for every
action during online data collection, not a single raw policy sample.
**This deviation is reported as a disclosed structural difference, not
assumed to explain Section 6's ranking-failure finding** — that finding
was established independently, via direct oracle comparison on saved
states, and does not depend on this training/eval procedural difference
for its validity.

**A further, previously undocumented asymmetry found in this audit**:
the training screen's zero-hold fallback (`select_training_action`)
substitutes zero **without independently verifying that zero itself is
feasible** at that state. The full planner's own fallback chain
(`constrained_planner.py`) **does** independently verify zero's
feasibility before using it, with an explicit `infeasibility_termination`
flag if even zero fails. The training screen and the evaluation-time
planner are not just differently-scoped (single-step vs. multi-
candidate) — they differ in how carefully they verify their own
fallback.

## 3.2 Matched-window comparison (first 5 / 10 / 20 ticks — avoids the original Section 5 early-termination confound)

Mean tracking error (mm) / final-tick error (mm) within the window:

| Controller | First 5 ticks | First 10 ticks | First 20 ticks |
|---|---|---|---|
| raw_actor | 13.53 / 12.34 | 13.38 / 13.31 | 12.79 / 12.94 |
| actor_with_training_screen | 13.83 / 12.38 | 13.46 / 13.52 | 12.85 / 12.67 |
| full_constrained_planner | 13.83 / 12.38 | 13.46 / 13.52 | 12.85 / 12.66 |
| analytical_mpc_teacher | 15.05 / 15.32 | 13.18 / 6.73 | 7.60 / 1.74 |
| bc_student | 14.09 / 12.70 | 10.97 / 4.08 | 6.83 / 2.77 |
| zero_action | 14.82 / 14.82 | 14.82 / 14.82 | 14.82 / 14.82 |
| random_feasible (mean of 5) | 15.14 / 14.82 | 15.54 / 15.81 | 16.05 / 16.79 |

**The full planner and the simple training-time screen are nearly
identical at every window** (e.g. first 20 ticks: 12.85/12.66mm vs.
12.85/12.67mm) — the multi-candidate predictive-planning machinery adds
essentially no measurable improvement over the cheap single-step screen
on this task, at any point in the trajectory, not just at the end.

**The teacher and BC student start no better than the TD-MPC2 variants
(first 5 ticks: all 4 are within ~12–15mm of each other) but pull
decisively ahead starting around tick 10–20**, converging toward
1.7–2.8mm by tick 20, while the TD-MPC2 variants remain flat around
12–13mm throughout and never converge further. This is the clearest,
most directly comparable demonstration in Phase 5C of the competency
gap between the analytical/imitation methods and TD-MPC2, on identical
initial conditions with no early-termination confound.

## 3.3 Full-length outcomes (29 ticks, where reached) and termination reasons

| Controller | Ticks reached | Outcome | Fallbacks used | Mean track err (mm) | Final track err (mm) | Dwell (last-5 mean, mm) |
|---|---|---|---|---|---|---|
| raw_actor | **27 / 29** | **`terminated`: geometric_violation_tcp_workspace** | 0 (no screening at all) | 13.08 (over 27 ticks, not comparable to the 29-tick rows) | 14.43 (likewise) | 14.11 |
| actor_with_training_screen | 29 / 29 | truncated (survived) | 4 | 13.15 | 14.23 | 14.15 |
| full_constrained_planner | 29 / 29 | truncated (survived) | 7 | 13.04 | 13.58 | 13.58 |
| analytical_mpc_teacher | 29 / 29 | truncated (survived) | 0 | 5.74 | 1.55 | 1.58 |
| bc_student | 29 / 29 | truncated (survived) | 0 | 5.55 | 2.57 | 2.64 |
| zero_action | 29 / 29 | truncated (survived) | 0 | 14.82 | 14.82 | 14.82 |
| random_feasible (mean of 5) | 29 / 29 | truncated (survived) | n/a | 15.50 | 14.32 | 18.23 |

**The raw actor's violation occurs near the very end of the episode**
(tick 27 of 29, flagged as `geometric_violation_tcp_workspace` by the
independent, non-learned checker) — not early and not catastrophically:
its matched-window numbers through tick 20 (3.2) are comparable to, if
anything slightly better than, the screened/planned variants. This
refines the original Section 5 framing ("the raw actor violates a
constraint") with a more precise picture: the raw actor tracks
reasonably for most of the episode, then produces a TCP-workspace
violation close to the end — consistent with, though not proof of,
accumulated drift in an actor whose own reward/value signal (Section 6)
is poorly calibrated.

**Corrected relative standing against trivial baselines**: on this
matched, properly-terminated comparison, `actor_with_training_screen`
(14.23mm final) and `full_constrained_planner` (13.58mm final) are
both **slightly better than, not worse than**, `zero_action` (14.82mm)
on final tracking error — the opposite of the original Section 5's
claim for the (mislabeled) "both TD-MPC2 variants underperform the
simplest baselines," which that section's own audit correction (§5.6)
already flagged as invalid due to the raw actor's early termination.
With a verified, matched comparison now available: **the screened/
planned TD-MPC2 variants are not reliably worse than zero/random on raw
tracking error, but remain far worse than the teacher or BC student**
(13–14mm vs. 1.5–2.6mm).

## 3.4 Section 2's explicit success criteria, applied to all 7

| Controller | Constraint survival | Task success (mean ≤10mm) | Dwell (last-5 mean ≤5mm) | All 3 pass? |
|---|---|---|---|---|
| raw_actor | **FAIL** (terminated, tcp_workspace violation, tick 27) | FAIL (13.08mm, over a truncated window — not a valid comparison to the 10mm threshold either) | FAIL (14.11mm) | **No** |
| actor_with_training_screen | PASS | FAIL (13.15mm) | FAIL (14.15mm) | **No** |
| full_constrained_planner | PASS | FAIL (13.04mm) | FAIL (13.58mm) | **No** |
| analytical_mpc_teacher | PASS | PASS (5.74mm) | PASS (1.58mm) | **Yes** |
| bc_student | PASS | PASS (5.55mm) | PASS (2.64mm) | **Yes** |
| zero_action | PASS | FAIL (14.82mm) | FAIL (14.82mm) | **No** |
| random_feasible | PASS | FAIL (15.50mm) | FAIL (18.23mm) | **No** |

## 3.5 Direct answers to this audit's framing questions

**Can the full constrained planner complete the verified
`fixed_target_regulation` task?** It survives it (no constraint
violation across 29 ticks, 7 fallback substitutions along the way), but
it does **not** achieve task success under either explicit criterion
from Section 2 (13.04mm mean vs. the 10mm threshold; 13.58mm dwell vs.
the 5mm threshold). "Completes" in the sense of "runs to the time limit
without violating a constraint" — yes. "Completes" in the sense of
"successfully regulates to the target" — no.

**Does planning improve on the screened actor?** No, not on this
evidence. The full planner and the simple single-step training screen
are statistically indistinguishable at every matched window measured
(3.2) and in the full-length outcome (13.04/13.58mm vs. 13.15/14.23mm
mean/final — a difference smaller than the spread across
`random_feasible`'s own 5 trials). The additional candidate generation,
latent rollout, and value-based elite selection the full planner adds
over the screen produces no measurable benefit here — directly
consistent with, and now additionally confirmed by, Section 6's finding
that the planner's own ranking mechanism is near-chance.

## 3.6 Reproduction command

```
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section3_controller_comparison.py
```
