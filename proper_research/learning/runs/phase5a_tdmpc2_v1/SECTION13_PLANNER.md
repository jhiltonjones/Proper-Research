# Phase 5A Section 13 — Sampling-Based Predictive Planner

Code: `phase5a_tdmpc2/models/planner.py` (`MPPIPlanner`). Tests:
`tests/test_planner.py`, 6/6 pass.

## 13.1 Structure (matches official TD-MPC2's confirmed planner, Section 3)

Per decision: encode the current observation once, then `iterations`
rounds of — sample `num_samples` Gaussian candidate action sequences
around a warm-started mean/std plus `num_pi_trajs` policy-prior-seeded
trajectories, roll every candidate forward **in latent space only**
(`model.dynamics`/`model.predicted_reward`/`model.predicted_q` — no real
simulator call), score each by discounted reward-sum + bootstrapped
terminal Q, keep the top `num_elites`, refit mean/std from them. Only
the first action of the final mean trajectory is returned; the
(shifted) mean is carried into the next `plan()` call as a warm start —
exactly the official method's execute-first-then-replan pattern.
Disclosed deviations: elite refit is a plain mean/std (not the
official's score-weighted softmax average) and all sample counts are
far smaller (16–64 vs. official 512) — appropriate for this problem's
7-dim action space, not claimed equivalent to the official tuning.

## 13.2 Independent feasibility checking — verified structurally, not just by test

The directive's explicit requirement: the chosen action must be checked
by something that does **not** trust the learned model's own
assessment. `_independent_feasibility_check()` takes only
`(obs_flat, action)` — confirmed by a dedicated test that inspects its
own source for any reference to `self.model` and fails if one is found.
It works by a trusted one-step Euler extrapolation
(`q_next ≈ q + u·dt`, the real `CONTROL_PERIOD_S=0.1`) through the
existing, reused `constraints.py` margin functions
(`joint_insertion_box_margin`, `velocity_margin`) and the real deployed
`ActuatorLimits` — no new constraint math, no learned prediction
involved. On a violation, it falls back to the zero action (hold) rather
than trusting the chosen candidate. Verified directly: an action at
1.5× the velocity limit is correctly vetoed and replaced with zero; a
genuinely small, safe action passes through unchanged.

**Disclosed scope limitation**: `tcp_workspace_margin_m` is not included
in this check, since it needs the magnet position in the ROBOT frame,
while this phase's `ObservableState` only carries the beam-BASE-frame
position (Section 6) — wiring the frame transform was scoped out of
this bounded pilot, consistent with `constraints.py`'s own documented
scope limits (it similarly omits the magnet-exclusion-radius margin).

## 13.3 Measured planning latency

10 consecutive plan+step decisions (`horizon=3, num_samples=32,
num_pi_trajs=4, num_elites=6, iterations=2`): 52 ms/decision total,
of which ~37 ms is the real environment's own QP solve (measured
separately, Section 16 will benchmark this split properly) — leaving
roughly 15 ms of actual planner overhead for this configuration, well
within the kind of control-period budget (100 ms) the directive asks
Section 16 to check against formally.

## 13.4 Disclosed limitations

- Planner configuration (`horizon=3-4`, sample counts) has not been
  tuned against actual tracking performance yet — Section 14/15's
  comparisons will be the first real test of whether this configuration
  is adequate.
- The task vector (desired tip/preview) is held fixed across the
  planning horizon rather than itself evolving — reasonable for a few
  steps (the reference moves slowly relative to the control period) but
  disclosed as a simplification, not verified to be negligible at longer
  horizons.
