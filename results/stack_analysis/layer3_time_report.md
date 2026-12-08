# Layer 3 — time parameterisation

## Verdict

- **WARN** — Actuator limits were inferred from the trajectory itself. utilisation is then 1.0 by construction on the peak axis. Pass --limits-json (an MPC summary works) for a meaningful reading.
- **NOTE** — q1 binds the velocity limit. peak 1.00 of its limit, and it is the closest-to-limit axis for 1% of samples. Geometric smoothness on this axis is what buys traversal time; smoothing the others does not.
- **WARN** — Velocity limits are rarely active (19% of samples). the traversal is not limited by this actuator bound, so a smoother geometric path will not make it faster. Look for a jerk cap, a safety factor, or a fixed duration instead.
- **NOTE** — q1 binds the acceleration limit. peak 1.00 of its limit, and it is the closest-to-limit axis for 31% of samples. Geometric smoothness on this axis is what buys traversal time; smoothing the others does not.
- **WARN** — Acceleration limits are rarely active (1% of samples). the traversal is not limited by this actuator bound, so a smoother geometric path will not make it faster. Look for a jerk cap, a safety factor, or a fixed duration instead.
- **NOTE** — No baseline trajectory supplied. run this script with --baseline-dir pointing at the timed result of the un-smoothed path to turn the smoothness proxies into an actual traversal-time claim.


## Traversal

- Duration **7.480 s** over 749 samples (dt = 10.00 ms).
- Path length 28.00 mm, mean path speed 3.743 mm/s.


## Which axis binds

A time-optimal profile is bang-bang: some actuator should be at a limit almost everywhere. The binding axis is the one whose geometric smoothness actually buys traversal time — smoothing anything else is free of benefit here.

| coordinate | velocity limit | peak v/vmax | acceleration limit | peak a/amax |
|---|---|---|---|---|
| q1 | 0.05738 | 1 | 0.3064 | 1 |
| q2 | 0.02482 | 1 | 0.2044 | 1 |
| q3 | 0.04741 | 1 | 0.3964 | 1 |
| q4 | 0.01566 | 1 | 0.2807 | 1 |
| q5 | 0.01185 | 1 | 0.2586 | 1 |
| q6 | 0.01899 | 1 | 0.3512 | 1 |
| L | 0.004192 | 1 | 0.01188 | 1 |
