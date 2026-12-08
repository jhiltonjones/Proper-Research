# Control stack — end-to-end analysis

## Verdict

- **NOTE** — Planner tip roughness is 0.8% of the controller's tolerance. peak L2 tip excursion 11.3 um against a controller tolerance of 1.50 mm. At this ratio the planner's tip jaggedness cannot be the cause of any tracking problem you observe — look for the real cause in the constraint and convergence findings instead.
- **FAIL** — [L2] The keep-out constraint is violated after smoothing. reconstructed minimum margin -0.000 mm against an L1 minimum of -2.156e-09 mm. The global layer imposes no exclusion constraint at all, so a constraint that was active and load-bearing at L1 simply disappeared. This matters far more than the tip jaggedness: re-impose it in the global layer, or clamp the smoothing to states that preserve it.
- **WARN** — [L3] Actuator limits were inferred from the trajectory itself. utilisation is then 1.0 by construction on the peak axis. Pass --limits-json (an MPC summary works) for a meaningful reading.
- **WARN** — [L3] Velocity limits are rarely active (19% of samples). the traversal is not limited by this actuator bound, so a smoother geometric path will not make it faster. Look for a jerk cap, a safety factor, or a fixed duration instead.
- **WARN** — [L3] Acceleration limits are rarely active (1% of samples). the traversal is not limited by this actuator bound, so a smoother geometric path will not make it faster. Look for a jerk cap, a safety factor, or a fixed duration instead.
- **WARN** — [L4] The offline Jacobian predicts poorly one step ahead. prediction error is 1.00x the tip motion it is trying to predict. That is the case for relinearising online (SQP) rather than trusting the reference-point Jacobian.
- **WARN** — [L4] 5 QP solve(s) exceeded the sample period. worst 37.4 ms against 10.0 ms. In simulation this is invisible; on hardware it is a missed deadline. Report worst-case, not mean, solve time when comparing controllers.


## The stack on one axis

Each row is a layer's tip-position error against *its own* tolerance. The budget column is the comparable one: it is the fraction of the allowance each layer spends. Error growing from L1 to L2 is the design working as written — L1 minimises this quantity, L2 only bounds it — but growth beyond a budget of 1 is a constraint violation, not a trade.

| layer | tolerance [m] | rms [m] | p95 [m] | max [m] | budget p95 | task error is a... |
|---|---|---|---|---|---|---|
| L1 inverse (nodes) | 5.000e-04 | 1.086e-05 | 1.119e-05 | 1.128e-05 | 0.02237 | cost |
| L2 global (nodes) | 5.000e-04 | 1.086e-05 | 1.119e-05 | 1.128e-05 | 0.02237 | hard constraint |
| L2 global (between nodes) | 5.000e-04 | 1.092e-05 | 1.178e-05 | 1.457e-05 | 0.02356 | unconstrained |
| L3 timed reference | n/a | 1.076e-05 | n/a | 1.296e-05 | n/a | inherited |
| L4 MPC (closed loop) | 0.0015 | 1.887e-06 | 4.165e-06 | 1.080e-05 | 0.002777 | cost + feedback |


## Per-layer verdicts

**L1 — Layer 1 — offline inverse configuration**

- **PASS** — Every node is inside the position tolerance. worst 11.28 um of 500.0 um.
- **NOTE** — The tangent tolerance is slack. peak tangent error is only 0.33 of the 80 deg allowance, so the task is effectively position-constrained only. Anything downstream that trades against 'the task tolerance' is really trading against position.
- **NOTE** — The keep-out constraint is load-bearing. 15 node(s) are exactly on the boundary, so this constraint is actively shaping the L1 solution. Any later layer that drops it will move the magnet into the lumen.
- **NOTE** — L dominates the first-derivative demand. peak scaled |dchi/ds| = 100.1, 14x the median coordinate. This is the axis most likely to bind during time parameterisation, so it is the one whose smoothness matters most.

**L2 — Layer 2 — global constrained configuration smoothing**

- **NOTE** — Typical tip error grew 1.0x while joints were smoothed. rms 10.86 um -> 10.86 um (p95 11.19 -> 11.19 um). This is the formulation working as written, not a bug: tip error inside tolerance is free, joint roughness is not.
- **PASS** — Tip-path jaggedness is not materially worse. turning-angle rms 1.13 deg -> 1.13 deg.
- **FAIL** — The keep-out constraint is violated after smoothing. reconstructed minimum margin -0.000 mm against an L1 minimum of -2.156e-09 mm. The global layer imposes no exclusion constraint at all, so a constraint that was active and load-bearing at L1 simply disappeared. This matters far more than the tip jaggedness: re-impose it in the global layer, or clamp the smoothing to states that preserve it.

**L3 — Layer 3 — time parameterisation**

- **WARN** — Actuator limits were inferred from the trajectory itself. utilisation is then 1.0 by construction on the peak axis. Pass --limits-json (an MPC summary works) for a meaningful reading.
- **NOTE** — q1 binds the velocity limit. peak 1.00 of its limit, and it is the closest-to-limit axis for 1% of samples. Geometric smoothness on this axis is what buys traversal time; smoothing the others does not.
- **WARN** — Velocity limits are rarely active (19% of samples). the traversal is not limited by this actuator bound, so a smoother geometric path will not make it faster. Look for a jerk cap, a safety factor, or a fixed duration instead.
- **NOTE** — q1 binds the acceleration limit. peak 1.00 of its limit, and it is the closest-to-limit axis for 31% of samples. Geometric smoothness on this axis is what buys traversal time; smoothing the others does not.
- **WARN** — Acceleration limits are rarely active (1% of samples). the traversal is not limited by this actuator bound, so a smoother geometric path will not make it faster. Look for a jerk cap, a safety factor, or a fixed duration instead.
- **NOTE** — No baseline trajectory supplied. run this script with --baseline-dir pointing at the timed result of the un-smoothed path to turn the smoothness proxies into an actual traversal-time claim.

**L4 — Layer 4 — MPC tracking**

- **PASS** — Closed-loop tip tracking is comfortably inside tolerance. peak 0.011 mm against 1.50 mm, i.e. 0.01 of budget. Micron-scale roughness upstream is invisible at this scale — worth remembering before spending effort smoothing a planner path the controller cannot even resolve.
- **NOTE** — Most of the closed-loop error was inherited from the plan. 568% of the rms. Tuning controller weights cannot fix this; the fix is upstream or in the output feedback.
- **WARN** — The offline Jacobian predicts poorly one step ahead. prediction error is 1.00x the tip motion it is trying to predict. That is the case for relinearising online (SQP) rather than trusting the reference-point Jacobian.
- **WARN** — 5 QP solve(s) exceeded the sample period. worst 37.4 ms against 10.0 ms. In simulation this is invisible; on hardware it is a missed deadline. Report worst-case, not mean, solve time when comparing controllers.


## What each layer is for, and how to tell it is doing its job

| layer | decides | healthy when | failure signature |
|---|---|---|---|
| L1 inverse | chi(s) node by node, with continuation | task error far below tolerance; few multistarts; keep-out margin > 0 | step halving, rank-deficient Jacobians, nodes at the tolerance |
| L2 global | a smoother chi(s) inside the same tolerance | converged, feasible at nodes AND between them, all L1 constraints still enforced | iteration cap hit, violation > tolerance, dense samples outside tolerance, constraints silently dropped |
| L3 time | s_dot(s) under actuator limits | some actuator at a limit almost everywhere | low saturation (something else is limiting), non-monotone s(t) |
| L4 MPC | velocity commands from measured beam feedback | tracking well inside tolerance, every QP solved within one sample period | QP overruns, saturated acceleration, one-step prediction error comparable to per-step motion |
