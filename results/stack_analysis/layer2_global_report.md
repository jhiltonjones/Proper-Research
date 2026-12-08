# Layer 2 — global constrained configuration smoothing

## Verdict

- **NOTE** — Typical tip error grew 1.0x while joints were smoothed. rms 10.86 um -> 10.86 um (p95 11.19 -> 11.19 um). This is the formulation working as written, not a bug: tip error inside tolerance is free, joint roughness is not.
- **PASS** — Tip-path jaggedness is not materially worse. turning-angle rms 1.13 deg -> 1.13 deg.
- **FAIL** — The keep-out constraint is violated after smoothing. reconstructed minimum margin -0.000 mm against an L1 minimum of -2.156e-09 mm. The global layer imposes no exclusion constraint at all, so a constraint that was active and load-bearing at L1 simply disappeared. This matters far more than the tip jaggedness: re-impose it in the global layer, or clamp the smoothing to states that preserve it.


## Did the solve actually converge?

| field | value |
|---|---|
| optimizer_success | False |
| globally_feasible | True |
| termination_reason | hard_constraints_and_dense_validation_satisfied |
| iterations / maximum | 0 / 100 |
| refinement rounds / maximum | 0 / 1 |
| normalized constraint violation | 3.593e-11 |
| constraint tolerance | 1.000e-08 |


## Where the tip error went: budget migration

L1 treats task error as a cost and drives it toward zero; L2 treats the same quantity as a hard constraint, which is free until it binds. The table below is the quantitative form of 'the beam path looks more jagged': the tip has moved from the middle of the tolerance ball to its surface.

| stage | max [um] | p95 [um] | rms [um] | budget p95 | >=80% of budget | over tolerance |
|---|---|---|---|---|---|---|
| L1 seed (node) | 11.28 | 11.19 | 10.86 | 0.02x | 0.0% | 0.0% |
| L2 optimised (node) | 11.28 | 11.19 | 10.86 | 0.02x | 0.0% | 0.0% |
| L2 optimised (between nodes) | 14.57 | 11.78 | 10.92 | 0.02x | 0.0% | 0.0% |


## Tip-path jaggedness

Turning angle is the angle between consecutive chords of the tip polyline. It is the metric that matches the eye: a path can have a tiny total excursion and still look ragged if it changes direction at every node. The desired centreline row is the floor — any excess over it was introduced by the planner.

| path | turning rms [deg] | turning p95 [deg] | total turning [deg] | tortuosity |
|---|---|---|---|---|
| L1 seed | 1.134 | 2.618 | 73.37 | 1.043 |
| L2 optimised | 1.134 | 2.618 | 73.37 | 1.043 |
| desired centreline | 1.09 | 2.519 | 60 | 1.043 |


## Which coordinates paid for the smoothing

| coordinate | max|d1| before | after | change | max|d2| before | after | change |
|---|---|---|---|---|---|---|
| q1 | 14.19 | 14.19 | +0.0% | 3.4e+04 | 3.4e+04 | +0.0% |
| q2 | 7.325 | 7.325 | +0.0% | 2.924e+04 | 2.924e+04 | +0.0% |
| q3 | 14.06 | 14.06 | +0.0% | 5.683e+04 | 5.683e+04 | +0.0% |
| q4 | 5.574 | 5.574 | +0.0% | 2.341e+04 | 2.341e+04 | +0.0% |
| q5 | 3.853 | 3.853 | +0.0% | 1.863e+04 | 1.863e+04 | +0.0% |
| q6 | 6.235 | 6.235 | +0.0% | 2.267e+04 | 2.267e+04 | +0.0% |
| L | 100.1 | 100.1 | +0.0% | 1.63e+04 | 1.63e+04 | +0.0% |


## Constraints that exist at L1 but not at L2

- **source-magnet / lumen keep-out** — enforced as a hard inequality at L1, absent from the L2 objective and constraint set.


## What to change, in order

- Fix convergence before anything else — an unconverged iterate is not evidence about the formulation.
- Re-impose any constraint listed above as dropped.
- If the tip path still matters after that, add an explicit task-space term. The cheapest is a small quadratic pull toward the centre of the tolerance ball using the linearised tip, which costs one extra block-diagonal term in the same QP; the alternative is to shrink the tolerance the global layer is allowed to spend, e.g. 0.5x the physical tolerance, leaving the rest as margin for the controller.
- Re-balance the per-coordinate smoothing weights so the axis that binds downstream is not the one that pays.
