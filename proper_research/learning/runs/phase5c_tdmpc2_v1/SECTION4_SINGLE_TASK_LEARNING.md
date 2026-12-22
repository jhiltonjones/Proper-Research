# Phase 5C Section 4 — Single-task learning demonstration

Script: `phase5c_tdmpc2/scripts/section4_single_task_training.py`.
Task: `fixed_target_regulation` (Section 3), reward V2 (Section 2).
Logs: `section4_training_log_budget{2000,10000,50000}_seed0.json`.
Checkpoints: `world_model_section4_budget{2000,10000,50000}_seed0.pt`.

A real performance bug was found and fixed before the 10k/50k runs:
the original script rebuilt (re-scanned from disk) the frozen task on
every single episode reset instead of once — confirmed directly from a
live run's growing per-episode wall time (67s→175s per 10 episodes
early in the 2,000-step run). Fixed by caching the built task once
(`_TASK_CACHE`); the 2,000-step run's own numbers are unaffected by the
bug (same computation, just slower), so they are still reported as-is.

## 4.1 2,000 transitions

69 episodes, 658s wall time. `final_tracking_error_mm` and
`tracking_rmse_mm` both drifted steadily **worse** over the entire run
(no improvement at any point): ending at 18.40mm final error / 18.10mm
RMSE, having started the post-warmup phase around 17mm. `screened_frac`
(action-rejection/fallback rate) rose from near 0 to ~0.62–0.66 by the
end, i.e. roughly two-thirds of proposed actions were being screened to
a zero-hold fallback by the time the run ended — the policy was
proposing increasingly INFEASIBLE actions as training proceeded, not
increasingly competent ones. `completed_without_violation` stayed at
1.00 throughout (no violation during training — because the screen
always substitutes a verified zero-hold for an infeasible proposal, this
is a property of the SCREEN, not evidence the actor itself respects
constraints — see 4.4).

**Verdict at this budget: no learning progress; if anything, mild
regression.**

## 4.2 10,000 transitions

345 episodes, 1068s wall time (with the fix). Non-monotonic trajectory,
in 10-episode chunks:

| Episode range | Step | Final err (mm) | RMSE (mm) | Screened frac |
|---|---|---|---|---|
| 0–50 | ~1450 | 17–37 (noisy, worst ~37) | 16–32 | 0.00–0.39 |
| 50–100 | 1740–2900 | 17.86 (identical 5 chunks in a row) | 17.43 | 0.379 (identical) |
| 100–120 | 3190–3480 | 13.7–16.9 | 13.2–16.5 | 0.21–0.38 |
| 120–210 | 3770–6090 | 13.3–14.9 | 13.2–14.8 | 0.17–0.56 |
| 210–270 | 6380–7830 | **13.0–13.7 (best region)** | 13.8–14.1 | 0.03–0.23 |
| 270–345 (end) | 8120–10005 | 13.6–15.1 | 13.1–14.0 | 0.00–0.34 |

A genuine, measurable improvement DID occur, concentrated around
episodes 100–120 (final error dropped from ~17mm to ~13–14mm) — but it
then **plateaued hard**: episodes 120 through 345 (roughly 6,500 of the
10,000 transitions, i.e. 65% of the whole budget) show no further
improvement, oscillating in a 13–15mm band with no trend. The
"identical 5 chunks in a row" at episodes 50–100 (confirmed from the raw
per-episode series, not a rolling-window artifact — five independent,
non-overlapping 10-episode chunks all averaging to the exact same
number) indicates the policy was producing essentially frozen, repeated
behaviour during that stretch.

**Verdict at this budget: a real, modest, EARLY improvement (18mm→13mm)
that does not continue with more data within the same run.**

## 4.3 50,000 transitions — not monotonic improvement; substantial instability

1,725 episodes, 6,400s wall time (~107 min). The FULL trajectory (20-
episode chunks, not just the tail) shows the clearest picture in this
whole section: **performance is highly non-monotonic across the entire
50k budget**, not steadily improving and not simply plateauing:

| Step range | Final err (mm) | Character |
|---|---|---|
| 580–2320 | 18.8–29.3 | early, noisy, generally poor |
| 2900–9280 | **9.4–18.8, improving to a run-wide BEST of ~9.4–13mm around step 6960–8700** | best region of the entire 50k run |
| 9860–20880 | 13.7–20.9, rising | **regression begins** |
| 21460–32480 | 18.1–26.7, worst sustained region | **sustained regression — worse than the 10,000-transition checkpoint's own plateau** |
| 33060–44660 | 16.3–26.7, noisy, slowly recovering | partial recovery, still worse than the step-7000 best |
| 45240–50025 (final) | **12.0–14.3** | recovers to roughly the SAME 13–14mm level the 10,000-transition run had already reached by step 3500 |

The run-end checkpoint (step 50,025, final error 14.32mm) is **not the
best checkpoint seen during this run** — step ~7540 reached 10.43mm, a
materially better result that was then lost to a ~20,000-transition-long
regression before partially recovering. Trainer losses over the same
span (sampled at steps 9000/13000/20000/26000/33000/40000/45000/50000):
`value_loss` stays in a flat 1.2–1.7 band with no clear trend;
`reward_loss` stays flat ~0.9–1.2; **`pi_loss` (the actor loss) trends
upward overall, from ~7.8 near step 9000 to ~9.2 by step 50000** — since
this loss is being minimized, a sustained upward drift means the actor
is moving AWAY from maximizing the critic's own Q-estimate over the
course of training, not toward it, consistent with Phase 5B's own
Section 14 learning-curve finding that `pi_loss` increases over several
training runs. `wm_grad_norm`/`pi_grad_norm` are noisy (spiking to
3–4 in the middle of the run, settling back below 1 by the end) rather
than smoothly decaying — consistent with an unstable, not a steadily
converging, optimization process.

**Verdict at this budget: 50,000 transitions did not produce a
checkpoint better than what 10,000 had already found; the training
process shows real instability (a long, measurable regression followed
by partial recovery) rather than steady improvement, and the actor loss
itself trends in the wrong direction overall.**

## 4.4 Cross-reference: the trained actor violates constraints without the training-time screen

Section 5's evaluation of this exact 10,000-transition checkpoint
(`tdmpc2_from_scratch`), run as the RAW actor with no screening (matching
how it is actually deployed as "the policy alone"), terminated early from
a real constraint violation (`survival_rate=0.00`). This directly
explains why `completed_without_violation=1.00` throughout both training
runs is not evidence the actor has learned to respect constraints — it is
evidence the SCREEN (a verified zero-hold substitution) is doing that
job, every time, regardless of what the actor proposes.

## 4.5 Summary across all three budgets

| Budget | Best final err seen (mm) | End-of-run final err (mm) | Trend |
|---|---|---|---|
| 2,000 | ~17 (start) | 18.40 | Worsens steadily |
| 10,000 | ~13.0 (ep 210–270) | 14.17 (ep 340–345, end of run) | Early improvement, then hard plateau |
| 50,000 | ~9.4 (step ~7540) | 14.32 (step 50,025) | Improves, regresses substantially, partially recovers — ends no better than the 10k checkpoint |

## 4.6 Verdict on single-task learning competency (feeds research question 1)

Evidence does **not** support "TD-MPC2 reliably learns this simple,
single, already-feasibility-verified task." There is a real, measurable,
but **small, early, and non-durable** improvement (roughly 18mm→13mm,
achieved within the first ~3,500–8,500 transitions in both the 10k and
50k runs) — so the system is not entirely incapable of learning signal on
this task. But: (a) that improvement does not continue with substantially
more data — 50,000 transitions found a transiently better checkpoint
than 10,000 did, then lost it to a long regression, ending no better than
10,000; (b) the actor's own loss trends in the wrong direction overall
over 50,000 transitions; (c) even the best checkpoint evaluated in
closed loop (Section 5) loses to zero-action and random-feasible
baselines on final tracking error; (d) the raw actor, unprotected by the
training-time screen, actually violates a real constraint in closed-loop
evaluation. Combined, this is evidence of limited, unstable, and
ultimately not practically useful single-task learning under this
exact setup (reward V2, single-step training screen, no planner in the
training loop) — not evidence that the task itself is unsolvable (Section
3.3 and Section 5's own `analytical_mpc_teacher`/`bc_student` results
show it clearly IS solvable, even by simple non-RL methods on the same
observation-equivalent inputs).

## 4.7 AUDIT CORRECTION (appended 2026-12-21, from `phase5c_tdmpc2_v2_audit`)

**Original claim treated as established** (4.3, 4.6(b)): "the actor
loss itself trends in the wrong direction overall" and "a sustained
upward drift means the actor is moving AWAY from maximizing the
critic's own Q-estimate" was presented as evidence of **deteriorating
actor optimisation**.

**Correction — distinguishing observation from hypothesis**:

- **Observation (not in dispute)**: `pi_loss` rose from ~7.8 (step
  9000) to ~9.2 (step 50000) over the 50,000-transition run. This
  number is real and was read correctly off the trainer's own logs.
- **Hypothesis, not demonstrated**: that this rise means the actor is
  getting worse at its own objective. `pi_loss = entropy_coef *
  log_prob − Q_pi(s, a)` is evaluated against a **critic that is itself
  being updated concurrently**, on a **training-state distribution that
  is itself shifting** as the actor's own behaviour changes over the
  run. A rise in this scalar is consistent with at least three
  different, un-disentangled explanations: (a) the actor genuinely
  getting worse at maximizing Q; (b) the critic's own output scale or
  sign convention drifting over training (e.g. `Q` becoming more
  negative on average as the visited-state distribution shifts, which
  would raise `−Q_pi` even for an unchanged or improving actor); or (c)
  the entropy term (`entropy_coef * log_prob`) shifting as the policy's
  own stochasticity changes. This phase did not decompose `pi_loss` into
  these components, and Section 6 separately found the critic's own
  value estimates are poorly calibrated against ground truth — meaning
  explanation (b) cannot be ruled out, and `pi_loss`'s trend cannot by
  itself be read as a clean, independent signal of actor degradation.
- **What remains independently demonstrated, without relying on this
  loss-interpretation issue at all**: the DIRECT behavioural metric —
  `final_tracking_error_mm` itself — is non-monotonic over the 50,000-
  transition run (early noise, a best region ~9.4–13mm around step
  6960–8700, then a ~20,000-transition regression to 18–27mm, then
  partial recovery to 12–14mm by the end, per 4.3's own table). This is
  a direct measurement of task performance, not a loss whose
  interpretation depends on the critic's own unverified calibration,
  and it alone is sufficient to support 4.6's verdict ("no durable
  single-task competency") without invoking `pi_loss` at all.

**Revised 4.6(b)**: replace "the actor's own loss trends in the wrong
direction overall" with: *the actor loss (`pi_loss`) trends upward over
the run, an observation consistent with deteriorating actor
optimisation but not demonstrated to be caused by it, since the same
trend is also consistent with concurrent drift in the critic's own
output distribution (not separately ruled out — see 4.7). The
non-monotonic, non-durable improvement in the directly-measured
tracking error (4.3) is the demonstrated basis for this verdict; the
`pi_loss` trend is corroborating but ambiguous, not independently
load-bearing.*
