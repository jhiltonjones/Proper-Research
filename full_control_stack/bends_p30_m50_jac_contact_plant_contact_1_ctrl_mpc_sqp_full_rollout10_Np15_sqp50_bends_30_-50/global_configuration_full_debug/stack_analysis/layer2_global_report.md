# Layer 2 — global constrained configuration smoothing

## Verdict

- **NOTE** — Typical tip error grew 0.6x while joints were smoothed. rms 44.24 um -> 25.55 um (p95 48.03 -> 45.71 um). This is the formulation working as written, not a bug: tip error inside tolerance is free, joint roughness is not.
- **WARN** — Tip path is 2.5x more jagged than the seed's. turning-angle rms 1.64 deg -> 4.03 deg. Confirms the complaint numerically; see the budget-migration table for why.
- **WARN** — Second-derivative demand on L got worse by 613%. 1.57e+04 -> 1.12e+05. Under a fixed quadratic objective, smoothing is a trade: the coordinate whose term contributes least to the cost is the one that pays. Check whether this coordinate is the one that binds during time parameterisation — if it is, the smoothing made the traversal slower, not faster. Raise its second_difference_weight, or reduce its configuration_scale, to rebalance.


## Did the solve actually converge?

| field | value |
|---|---|
| optimizer_success | False |
| globally_feasible | True |
| termination_reason | hard_constraints_and_dense_validation_satisfied |
| iterations / maximum | 34 / 100 |
| refinement rounds / maximum | 1 / 2 |
| normalized constraint violation | 0 |
| constraint tolerance | 1.000e-08 |


## Where the tip error went: budget migration

L1 treats task error as a cost and drives it toward zero; L2 treats the same quantity as a hard constraint, which is free until it binds. The table below is the quantitative form of 'the beam path looks more jagged': the tip has moved from the middle of the tolerance ball to its surface.

| stage | max [um] | p95 [um] | rms [um] | budget p95 | >=80% of budget | over tolerance |
|---|---|---|---|---|---|---|
| L1 seed (node) | 54.53 | 48.03 | 44.24 | 0.29x | 0.0% | 0.0% |
| L2 optimised (node) | 51.93 | 45.71 | 25.55 | 0.28x | 0.0% | 0.0% |
| L2 optimised (between nodes) | 67.56 | 44.07 | 25.57 | 0.27x | 0.0% | 0.0% |


## Tip-path jaggedness

Turning angle is the angle between consecutive chords of the tip polyline. It is the metric that matches the eye: a path can have a tiny total excursion and still look ragged if it changes direction at every node. The desired centreline row is the floor — any excess over it was introduced by the planner.

| path | turning rms [deg] | turning p95 [deg] | total turning [deg] | tortuosity |
|---|---|---|---|---|
| L1 seed | 1.637 | 3.352 | 124 | 1.067 |
| L2 optimised | 4.026 | 7.646 | 207.2 | 1.067 |
| desired centreline | 2.476 | 6.022 | 80 | 1.067 |


## Which coordinates paid for the smoothing

| coordinate | max|d1| before | after | change | max|d2| before | after | change |
|---|---|---|---|---|---|---|
| q1 | 29.21 | 29.36 | -0.5% | 6.808e+04 | 6.226e+04 | +8.6% |
| q2 | 14.22 | 14.4 | -1.2% | 3.781e+04 | 4.191e+04 | -10.9% |
| q3 | 28.65 | 27.67 | +3.4% | 8.235e+04 | 8.829e+04 | -7.2% |
| q4 | 5.907 | 5.42 | +8.3% | 1.237e+04 | 1.127e+04 | +8.9% |
| q5 | 5.54 | 5.187 | +6.4% | 1.464e+04 | 1.477e+04 | -0.9% |
| q6 | 3.86 | 3.491 | +9.6% | 6467 | 6809 | -5.3% |
| L | 106.2 | 104.2 | +1.9% | 1.565e+04 | 1.117e+05 | -613.4% |


## Constraints that exist at L1 but not at L2

- **source-magnet / lumen keep-out** — enforced as a hard inequality at L1, absent from the L2 objective and constraint set.


## What to change, in order

- Fix convergence before anything else — an unconverged iterate is not evidence about the formulation.
- Re-impose any constraint listed above as dropped.
- If the tip path still matters after that, add an explicit task-space term. The cheapest is a small quadratic pull toward the centre of the tolerance ball using the linearised tip, which costs one extra block-diagonal term in the same QP; the alternative is to shrink the tolerance the global layer is allowed to spend, e.g. 0.5x the physical tolerance, leaving the rest as margin for the controller.
- Re-balance the per-coordinate smoothing weights so the axis that binds downstream is not the one that pays.
