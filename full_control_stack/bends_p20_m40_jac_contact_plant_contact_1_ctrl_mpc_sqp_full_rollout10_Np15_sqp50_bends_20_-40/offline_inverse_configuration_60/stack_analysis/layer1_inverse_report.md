# Layer 1 — offline inverse configuration

## Verdict

- **PASS** — Every node is inside the position tolerance. worst 11.28 um of 500.0 um.
- **NOTE** — The tangent tolerance is slack. peak tangent error is only 0.33 of the 80 deg allowance, so the task is effectively position-constrained only. Anything downstream that trades against 'the task tolerance' is really trading against position.
- **NOTE** — The keep-out constraint is load-bearing. 15 node(s) are exactly on the boundary, so this constraint is actively shaping the L1 solution. Any later layer that drops it will move the magnet into the lumen.
- **NOTE** — L dominates the first-derivative demand. peak scaled |dchi/ds| = 100.1, 14x the median coordinate. This is the axis most likely to bind during time parameterisation, so it is the one whose smoothness matters most.


## What the layer achieved against its tolerances

Task error is an objective term here, not a constraint, so a healthy L1 solve sits well inside its budget. A budget near 1 means the least-squares solve is saturating and the node is only marginally reachable.

| quantity | tolerance | max | p95 | rms | budget p95 | over tolerance |
|---|---|---|---|---|---|---|
| tip position | 500.0 um | 11.28 um | 11.19 um | 10.86 um | 0.02x | 0.0% |
| tip tangent | 80.0 deg | 26.78 deg | 25.79 deg | 16.48 deg | 0.32x | 0.0% |


## Continuation health

- Arc-length step: median 0.250 mm, range 0.249–0.250 mm (1 shortened steps, i.e. retries after a failed node).
- Largest node-to-node joint jump 0.0054 rad, insertion jump 0.250 mm.
- Multistart was needed at 0 node(s); worst case 1 attempts.


## Source-magnet / lumen keep-out

- Exclusion radius 120.0 mm.
- Minimum margin -0.0000 mm across 113 nodes.
- 15 node(s) sit on the constraint boundary (margin <= 1 nm).


## Geometric path quality (time-parameterisation proxies)

A time parameteriser sees `q_dot = q'(s) s_dot` and `q_ddot = q''(s) s_dot^2 + q'(s) s_ddot`, so these per-coordinate derivatives — not the tip path — set how fast the path can be traversed.

| coordinate | max |dchi/ds| (scaled) | rms | max |d2chi/ds2| (scaled) | rms |
|---|---|---|---|---|
| q1 | 14.19 | 5.324 | 3.4e+04 | 4652 |
| q2 | 7.325 | 2.25 | 2.924e+04 | 3487 |
| q3 | 14.06 | 4.321 | 5.683e+04 | 6722 |
| q4 | 5.574 | 1.075 | 2.341e+04 | 3597 |
| q5 | 3.853 | 0.8005 | 1.863e+04 | 2842 |
| q6 | 6.235 | 0.7656 | 2.267e+04 | 3318 |
| L | 100.1 | 95.95 | 1.63e+04 | 2351 |
