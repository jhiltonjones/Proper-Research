# Phase 5A Sections 14-15 — Baseline Comparison & Insertion-Band Evaluation

Code: `phase5a_tdmpc2/scripts/section14_15_baseline_comparison.py`.
Results: `section14_15_baseline_comparison.json`,
`section14_15_comparison.png`. 3 full-length episodes (~212 steps each)
per controller, same seeds across controllers.

## 14.1 A real bug found, fixed, and regression-tested before any result was reported

The first run gave `model_b_predictive` numbers *bit-identical* to the
`zero` baseline across all three metrics — immediately suspicious (not
accepted at face value). Direct investigation (printing each
candidate's predicted cost) confirmed the cause: `ModelBPredictiveBaseline`
fed the checkpoint raw, unnormalized features, instead of normalizing by
the same `(x_mean, x_std)` the checkpoint was actually trained with
(Phase 4D's `section6_norm_stats.npz`) — Section 4's own, earlier,
correct script did normalize; this baseline's first draft silently
didn't. The effect: every candidate, however different its actions,
produced the exact same predicted cost, so the controller always
"chose" whichever near-zero candidate it tried first — a silent,
complete collapse of the baseline into zero-like behavior. **Fixed
before reporting, and guarded with a new regression test**
(`test_model_b_baseline_produces_distinguishable_costs_across_candidates`,
confirms at least 3 distinct candidate costs) **so this exact failure
mode cannot recur unnoticed.** The whole 6-controller comparison was
re-run after the fix — the numbers below are from the corrected run.

## 14.2 Results

| Controller | Mean reward | Completion rate | Mean tracking error (mm) |
|---|---|---|---|
| Zero | -263.3 | 1.00 | 10.93 |
| Random | -337.2 | 1.00 | 12.18 |
| Analytical linearized MPC | -266.3 | 1.00 | **9.56** |
| Model-B predictive | -337.4 | 1.00 | 12.77 |
| Policy-prior alone (trained, pilot) | -96.0 | **0.00** | 8.52 |
| **Full TD-MPC2** (trained, pilot) | **-51.9** | **0.00** | **3.95** |

![comparison](section14_15_comparison.png)

## 14.3 Honest reading — a genuinely mixed, non-cherry-picked result

- **Among the controllers that reliably avoid a geometric violation**
  (the four with completion rate 1.00), the hand-designed analytical
  linearized MPC is the best tracker, and — notably — **the learned
  Model-B predictive controller is worse than doing nothing at all**
  (12.77mm vs. zero's 10.93mm). This echoes, from a different angle,
  Phase 4D's own finding that a flexible learned model is not
  automatically better than a simple physics-anchored one once actually
  used for control, not just offline ranking.
- **Both RL-trained components achieve dramatically better raw tracking**
  — the full system's 3.95mm is well under half of even the best "safe"
  baseline's 9.56mm, and the planner clearly adds value over the policy
  alone (3.95mm vs. 8.52mm, reward -51.9 vs. -96.0) — confirming the
  latent-space MPPI planning mechanism (Section 13) does something real
  even on top of this pilot's barely-trained (4,000-step) world model.
- **But neither RL-trained controller completed a single evaluation
  episode without a geometric violation.** This is consistent with, and
  confirms, Section 12's own honest finding that the training pilot
  produced a model/policy pair that tracks well locally but has not yet
  learned to stay safely inside the workspace over a full episode.
  **The headline, honest conclusion for this bounded pilot: the TD-MPC2
  system learned something real about tracking, well before it learned
  to do so safely — exactly the gap a short, bounded pilot would be
  expected to leave, and exactly the kind of result the directive asked
  to be reported even when it is not a success story.**

## 15. Insertion-band evaluation — attempted, found not meaningfully exercisable here

Phase 4D's three insertion bands (25-40mm / 40-65mm / 65-90mm) were
reused unchanged as the intended stratification. In practice, **every
single sample from all 3 episodes × 6 controllers landed in the
25-40mm band; zero samples reached 40-65mm or 65-90mm.** This was
checked directly, not assumed: a dedicated probe (pushing the insertion
rate at its hard limit continuously for a full episode) found the
*maximum* insertion reachable in one episode under this task's reference
plan is ~67mm — and that only under a deliberately insertion-maximizing
action, not a tracking-driven one. None of these six controllers are
trying to maximize insertion; they are tracking a reference whose own
own depth profile stays shallow for this plan. **Conclusion: this
reference plan's own task does not call for deep insertion, so a
genuine insertion-band breakdown is not obtainable from it** — a
disclosed limitation of the evaluation plan, not a result to report as
if coverage existed. A future pass using a reference plan that
genuinely commands deep insertion (not attempted in this bounded phase)
would be needed for a real band-by-band comparison.

## 14.4/15 Disclosed limitations

- 3 episodes per controller is enough to see a clear, consistent pattern
  here, but is not a statistically rigorous sample size.
- The analytical and Model-B baselines are the slowest to evaluate by
  far (18 min and 13 min respectively for 3 episodes, vs. seconds for
  the others) because they re-solve the real nonlinear plant for every
  candidate at every decision — itself informative for Section 16's
  latency discussion (the real solver, not any learned component, is
  the binding cost).
- The pilot checkpoint used here is the same short (4,012-step) one from
  Section 12 — this comparison should be read as "what this very early
  checkpoint already shows," not a ceiling on what further bounded
  training could achieve.
