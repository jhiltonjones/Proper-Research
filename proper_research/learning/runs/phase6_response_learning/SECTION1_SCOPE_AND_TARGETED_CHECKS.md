# Phase 6: nominal magnet-to-beam response learning

**This is supervised physical-model learning, not policy learning or adaptive control.**
It learns the beam's quasi-static *equilibrium response* to a magnet configuration — not
friction, hysteresis, buckling, or any other time-dependent mechanics absent from the
simulator. All work below is simulation-only, fixed nominal mechanical properties, no contact.

## Environment

- Checkout: `/Users/jackhilton-jones/Proper-Research`
- Branch: `rl_train`
- HEAD at start of this phase: `a2f872da24453241ce63ca8b7e85dac47934c4ec`
- New code: `proper_research/learning/phase6_response_learning/`
- New reports/data: `proper_research/learning/runs/phase6_response_learning/`
- No commits made during this phase; no production controller, calibration, constraint, or
  shared-default files touched. All of Phase 3A–5D's datasets, checkpoints, and reports are
  left untouched.

## Targeted checks (not a broad framework audit)

**1. The plant still passes FK-derived `p7` into the nonlinear solver, not raw `state7`.**
Re-confirmed directly in `phase3a_sim/plant.py:81-93`: `solve()` computes
`p7 = self.p7_from_state7(state7)` (via the production robot-joint adapter's own
`magnet_transform`) and calls `self.model.solve(p7, ...)` — never `state7` itself. The
in-code comment documents the original Phase 3E/3F bug this guards against (passing raw joint
angles as if they were a magnet pose). Still correct; no regression.

**2. Magnetic-moment magnitude is fixed, not a per-configuration variable.**
`NonlinearFreeSpacePlant.m_body` (the source magnet's dipole moment in its own body frame) is
set once at model construction (`forward_model_optimized.py`) and never varies across solves.
Measured directly: `m_body = [455.15, -206.98, 0.193]`, magnitude **500.0 A·m²** (fixed,
body-frame convention `[0, 0, source_moment]` pre-rotation). Per the directive's conditional
("include magnetic-moment magnitude explicitly if it is not fixed"), it is **not** included as
a model input — it would be a constant, uninformative feature, consistent with "fixed nominal
mechanical properties" being this phase's explicit scope. This is recorded here, not assumed
silently.

## The physical mapping this phase learns

```
tip_position_base_m = f(
    magnet_position_base_m,      # magnet position relative to the beam base frame, meters
    magnet_dipole_direction_base, # unit vector, beam-base frame (magnitude fixed at 500 A*m^2, see above)
    insertion_length_m,          # scalar, meters
)
```

- **Frame**: beam-base frame throughout (`BeamBaseFrame`, the same convention Phase 1/2 and
  every prior Phase 3–5 learned predictor used for its own inputs/outputs).
- **Units**: meters for position/insertion; dimensionless unit vector for dipole direction;
  outputs reported in mm for readability in all evaluation tables.
- **Normalization**: fit from training data only (Section 5); the fixed-insertion feature
  (constant within this phase's single-insertion regime, Section 3) is handled explicitly —
  not divided by a near-zero std.
- **What is excluded by design**: no task target, reward, or future-measurement leaks into
  this predictor's inputs or labels. No solver-internal force/torque/strain/privileged
  mechanical parameter is used as an inference input. Primary output is tip position; full
  beam shape (the plant's `node_positions_base_m`) is recorded only for the visual demo
  (Section 9), not as a separate output the model is trained to predict.

## Task status

Done (#211). Proceeding to Section 2 (#212): audit existing datasets, select the single fixed
insertion length and the 180-280mm magnet-workspace band.
