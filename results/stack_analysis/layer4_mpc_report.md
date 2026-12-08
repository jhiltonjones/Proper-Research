# Layer 4 — MPC tracking

## Verdict

- **PASS** — Closed-loop tip tracking is comfortably inside tolerance. peak 0.011 mm against 1.50 mm, i.e. 0.01 of budget. Micron-scale roughness upstream is invisible at this scale — worth remembering before spending effort smoothing a planner path the controller cannot even resolve.
- **NOTE** — Most of the closed-loop error was inherited from the plan. 568% of the rms. Tuning controller weights cannot fix this; the fix is upstream or in the output feedback.
- **WARN** — The offline Jacobian predicts poorly one step ahead. prediction error is 1.00x the tip motion it is trying to predict. That is the case for relinearising online (SQP) rather than trusting the reference-point Jacobian.
- **WARN** — 5 QP solve(s) exceeded the sample period. worst 37.4 ms against 10.0 ms. In simulation this is invisible; on hardware it is a missed deadline. Report worst-case, not mean, solve time when comparing controllers.


## Closed-loop tracking

| quantity | tolerance | max | p95 | rms | budget p95 |
|---|---|---|---|---|---|
| tip position | 1.500 mm | 0.0108 mm | 0.0042 mm | 0.0019 mm | 0.003x |
| tip tangent | 90.0 deg | 26.870 deg | 26.246 deg | 16.878 deg | 0.292x |


## Whose error is it?

Total measured tip error contains an error the plan already had. The controller cannot remove it by tracking the plan better — only by using beam feedback, which is exactly what the beam-output variant does.

| component | rms [mm] | max [mm] | share of total rms |
|---|---|---|---|
| planning (plan's own tip error) | 0.01072 | 0.01296 | 568.2% |
| total measured (closed loop) | 0.001887 | 0.0108 | 100% |


## Quality of the affine beam model

The controller predicts the next tip position from `p_nom + J (z - z_ref) + d_hat`, where J was linearised offline at the reference configuration. Comparing that prediction with what the plant actually did is the direct test of whether an offline Jacobian is sufficient.

- One-step prediction error: rms 38.06 um, max 42.44 um.
- Tip motion per step: rms 38.04 um.
- Relative prediction error: 1.000.


## Solver health and real-time feasibility

- QP success 100.0% (0 failures).
- Solve time mean 1.06 ms, p95 2.27 ms, max 37.39 ms against a 10.0 ms sample period.
