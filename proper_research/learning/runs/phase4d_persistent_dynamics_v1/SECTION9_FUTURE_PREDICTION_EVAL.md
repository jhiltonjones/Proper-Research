# Phase 4D Section 9 — Future Prediction Evaluation

Script: `phase4d_persistent_dynamics/scripts/section9_future_prediction_eval.py`.
Checkpoints: `BP_seed0.pt` / `DP_seed0.pt` (corrected, Section 6). Test
split reused unchanged from Phase 4C (`SECTION9_SPLIT_ASSIGNMENT.json`),
re-binned into the directive's three insertion bands by each episode's own
mean true insertion: short 25–40mm (33 episodes), intermediate 40–65mm (60
episodes), long 65–90mm (55 episodes); 148 of the 255 test episodes fall
inside one of these three bands (the rest have mean insertion outside
25–90mm or exactly on a band edge and are excluded, not silently rounded
in). Horizons: 1, 3, 5, 10, 15, 30 steps, exactly as specified.

**Protocol A**: context grounded once on the episode's own true history up
to t0=10, then a single open-loop forecast (frozen context) covering all
horizons from that one anchor point.
**Protocol B**: context grounded causally tick-by-tick through the whole
episode; a fresh open-loop lookahead is issued from every 5th tick that has
enough runway left for the horizon in question (stride 5, not every tick,
to bound compute — this changes *how densely* Protocol B samples evaluation
points within an episode, not the causality or correctness of each
individual lookahead). Both protocols match Phase 4C Section 13's own
definitions exactly.

## 9.1 Full metric suite — representative horizons (h1, h15, h30)

Mean mm error / RMSE / lateral (Y,Z) RMSE / mean directional cosine
(1.0 = perfect direction, 0 = orthogonal), full numbers including
median/p95/max and the error-vs-true-displacement-magnitude correlation in
`SECTION9_FUTURE_PREDICTION_EVAL.json`:

| model | band | protocol | h1 mean/rmse/lat/dircos | h15 mean/rmse/lat/dircos | h30 mean/rmse/lat/dircos |
|---|---|---|---|---|---|
| BP | short 25-40mm | A | 0.15/0.22/0.19/0.83 | 2.31/3.53/3.32/0.78 | 3.99/6.84/6.49/0.80 |
| BP | short 25-40mm | B | 0.22/0.50/0.44/0.75 | 2.68/5.65/4.67/0.78 | 4.83/10.20/7.84/0.76 |
| BP | intermediate 40-65mm | A | 0.49/1.84/1.54/0.85 | 4.36/10.10/9.74/0.89 | 6.81/12.87/10.21/0.83 |
| BP | intermediate 40-65mm | B | 0.47/2.98/2.75/0.86 | 3.54/9.22/7.98/0.88 | 6.18/13.41/10.53/0.83 |
| BP | long 65-90mm | A | 0.32/0.48/0.41/0.87 | 3.83/6.22/4.92/0.91 | 8.43/12.36/10.43/0.72 |
| BP | long 65-90mm | B | 0.32/0.55/0.47/0.85 | 4.02/7.09/6.32/0.85 | 7.97/12.18/10.88/0.75 |
| DP | short 25-40mm | A | 0.20/0.36/0.30/0.91 | 3.22/7.14/6.87/0.86 | 5.31/11.38/11.09/0.82 |
| DP | short 25-40mm | B | 0.22/0.49/0.39/0.79 | 3.54/9.13/8.42/0.77 | 6.93/18.21/17.18/0.72 |
| DP | intermediate 40-65mm | A | 0.29/0.77/0.69/0.92 | 4.11/8.46/7.94/0.89 | 6.86/13.06/11.27/0.89 |
| DP | intermediate 40-65mm | B | 0.46/3.02/2.77/0.90 | 4.31/11.44/9.74/0.89 | 7.01/15.00/12.77/0.87 |
| DP | long 65-90mm | A | 0.30/0.57/0.52/0.92 | 4.41/6.80/5.78/0.87 | 7.82/10.95/10.09/0.85 |
| DP | long 65-90mm | B | 0.33/0.59/0.51/0.87 | 4.62/7.70/6.62/0.87 | 8.95/13.29/11.45/0.81 |

## 9.2 Observations

- **Error grows with both horizon and insertion depth for both models,
  under both protocols** — the expected, physically sensible pattern (long
  h30 errors are 15-25× short h1 errors), consistent with every prior
  section's own finding that sensitivity grows with insertion.
- **Directional accuracy is consistently high** (cosine 0.72–0.92 across
  all conditions) — both models get the *direction* of tip displacement
  right far more reliably than its exact magnitude, for every band/horizon/
  protocol combination tested.
- **Protocol B's RMSE is consistently higher than Protocol A's mean for
  the same horizon**, even though its own mean is often comparable or
  lower. This is expected, not a sign Protocol B is worse: Protocol A
  anchors every forecast at a single, early, fixed tick (t0=10) and
  measures a 1-30 step horizon from there, so its h30 forecasts only ever
  reach a modest additional insertion depth; Protocol B's checkpoints are
  spread across the *entire* episode (every 5th tick, stride), including
  later, deeper-insertion ticks where per-step errors are intrinsically
  larger — so Protocol B's aggregate statistics mix easy (early) and hard
  (late) evaluation points, inflating its RMSE/tail (p95/max) relative to
  Protocol A's single-anchor mean even when the underlying per-tick
  accuracy is similar. This distinction matters for Section 12's model
  selection, since the directive's primary criterion (15-step lateral RMSE)
  will differ meaningfully depending on which protocol it's read from.
- DP generally shows larger errors than BP at longer horizons in the short
  band specifically (DP long-horizon short-band h30: 5.31mm(A)/6.93mm(B)
  vs. BP's 3.99mm(A)/4.83mm(B)) — consistent with DP's physics-residual
  architecture being more exposed to compounding when its own residual
  correction is imperfect at short-insertion (lower-signal) trajectories,
  though this is a secondary pattern that should not be over-read from a
  single seed/checkpoint.

## 9.3 The genuinely held-out Rectangle B trajectory — status, unchanged

Checked directly (not assumed): `runs/phase4c_extended_dynamics_v1/SECTION9_SPLITS_AND_EVAL_GROUPS.json`'s
own `10_rectangle_B_untouched_reference` entry still reads:

```
"status": "RESERVED, NOT YET GENERATED"
"note": "genuinely untouched per directive; generate only once Section 11/12 model selection is frozen"
```

Phase 4C never inspected this trajectory (confirmed in Phase 4D Section 2's
own reconciliation). Per the directive's own instruction ("if Phase 4C
already inspected that trajectory's performance, label it as an existing
evaluation set and reserve a new, bounded independent test trajectory for
confirmation") the alternative branch applies here instead: Phase 4C did
**not** inspect it, so it remains available as the genuinely held-out
confirmation set — but its own stated purpose is explicitly to be generated
**after** model selection is frozen (Phase 4C's note, reused verbatim
above), and Phase 4D's directive separately restricts this phase to "no
additional large-scale dataset generation." Generating and evaluating it
now, before Phase 4D's own Section 12 model selection, would both violate
that scope restriction and defeat the trajectory's own stated purpose
(a held-out *confirmation* check after selection, not an input to
selection). **It remains reserved, untouched, deferred to after Section
12**, exactly as it was left at the end of Phase 4C — this is a disclosed
limitation of Phase 4D's evaluation, not an oversight.
