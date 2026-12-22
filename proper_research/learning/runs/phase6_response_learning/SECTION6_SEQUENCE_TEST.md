# Section 7 — short-sequence testing (prescribed sequences only, no planner/policy)

Script: `phase6_response_learning/scripts/section6_sequence_test.py`
Data: `runs/phase6_response_learning/section6_sequence_test.json`

## Method

18 prescribed sequences (9 held-out test configurations × 2 fixed random joint-velocity
directions, each at 60% of the actuator's 0.10 rad/s velocity limit — a clearly feasible,
not edge-of-limit, constant command applied for the whole sequence). The real
`DelayAccumulator` (the same 2-sample joint delay model every other phase uses) and analytical
FK (`magnet_pose_base`) propagate the true future magnet configuration at each tick; the model
only ever receives this FK-derived configuration, never the nonlinear solver's output and
never a future measured tip (open-loop throughout). Horizons 1, 3, 5, and 15 (15 included
because the shorter horizons were useful enough to justify it, below).

**Note on h=1**: with a 2-sample actuator delay, the true physical joint configuration is
identical at ticks 0, 1, and 2 (the command hasn't "arrived" yet) — so h=1's zero error below
is the delay model correctly showing through, not a trivial or broken result. This separates
cleanly from the equilibrium-model's own error, which only becomes visible from h≈3 onward
once the physical configuration has actually started to move.

## Results (model A, seed 0; model B is statistically indistinguishable, see below)

| Horizon | Absolute forecast (mm) | Anchored forecast (mm) | Trivial "hold" baseline (mm) |
|---|---|---|---|
| 1 | 14.9 | 0.0 | 0.0 |
| 3 | 15.1 | 0.80 | 0.86 |
| 5 | 15.6 | 2.46 | 2.67 |
| 15 | 19.3 | 10.73 | 12.79 |

Model B: 14.7 / 14.9 / 15.3 / 19.0 (absolute) and 0.0 / 0.80 / 2.46 / 10.68 (anchored) —
indistinguishable from model A at this precision, consistent with Section 5's finding of no
clear A-vs-B difference.

## Two honest readings of the same numbers

**Anchored vs. absolute**: anchoring is dramatically better (97–99% error reduction at
h=3–5, 44% at h=15) — but this is exactly the previously-established anchoring convention
(Phase 5D), reused here, not a new discovery. It mainly reflects that the trivial anchor point
(the true current tip) is a very strong prior, not that the model has learned a precise
equilibrium map.

**Anchored vs. the trivial "hold" baseline (predict zero displacement from the current tip)**:
this is the comparison that actually isolates the model's own contribution, and it is far less
flattering — the model only modestly beats "assume nothing moved": 0.80mm vs. 0.86mm at h=3
(7% better), 2.46mm vs. 2.67mm at h=5 (8% better), 10.73mm vs. 12.79mm at h=15 (16% better).
**The model's learned contribution to short-horizon forecasting is real but small**, consistent
with Section 5's direction-cosine finding (0.4–0.6, not near 1.0) — it adds a modest,
non-trivial amount of useful signal beyond the trivial baseline, not a large one.

**Correction/cross-reference**: Section 5's own fair vector-displacement-error comparison
(added after this section was first written) makes the connection explicit rather than just
analogous — on genuinely unseen configurations, the model's vector displacement error (1.08–
1.13mm) is close to, not clearly better than, simply predicting zero displacement (1.13mm).
This sequence test's modest 7–16% anchored-vs-hold advantage is the direct downstream
consequence of that single-step finding, not an independent result arrived at separately.

## Task status

Done (#216). Proceeding to #217: pre-registered readiness criteria and the final assessment.
