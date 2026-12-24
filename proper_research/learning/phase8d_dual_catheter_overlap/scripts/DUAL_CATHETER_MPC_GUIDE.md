# Phase 8D: dual-catheter joint-space MPC (`dual_catheter_mpc_sim.py`)

Extends the dual-catheter work in this folder with an MPC whose
configuration is **8-dimensional**: the UR robot's 6 joint angles plus
the two catheters' insertion lengths (`L_inner`, `L_outer`), driving
**both** catheter tips (inner + outer) along a prescribed path.

## Why this is a new, separate file -- not a subclass of your existing
## `proper_research/controllers/mpc_delay_aware/` framework

You asked to extend your MPC framework but not overwrite it. Before
writing any code, I had a sub-agent read through
`proper_research/controllers/mpc_delay_aware/delay_aware_mpc.py`
(1514 lines, the base class), `stagewise_task_nullspace.py`,
`insertion_anchor_mpc.py`, and `beam_jacobian_providers.py` to check
whether the 7-state/3-output shape there is a parameter or a hard
assumption. It is **hard-coded as literals in the base class itself**,
not just in subclasses:

- `delay_aware_mpc.py`: `stage_rows = slice(j * self.n, j * self.n + 6)`
  -- the literal `+6` (6 joint rows then 1 insertion row) appears at
  (at least) 6 separate call sites in the base class body.
- `stagewise_task_nullspace.py` builds its task/nullspace projectors as
  fixed `(N,7,7)` arrays and its Jacobian schedule as `(-1,3,7)`.
- The robot-FK + beam-model adapter (`beam_jacobian_providers.py`)
  declares a fixed `output_indices=(0,1,2,3,4,5)` -- 6 rows for ONE
  tip's position+tangent, not expandable to two tips without changing
  that declaration and every caller that reads it.
- `stagewise_task_nullspace.py`'s own code comment documents a real,
  previously-shipped bug where a subclass overriding
  `_dynamic_qp_terms_exec` without calling `super()` silently dropped
  several cost terms for an unknown period live on hardware --
  discovered only via an A/B test that produced bit-identical
  trajectories at two different weight settings. This framework has a
  demonstrated history of subtle breakage from exactly the kind of
  "extend by subclassing" approach that was the first thing considered
  here.

Going from 7->9 states and 3->6 output rows would mean editing literals
inside the base class that every existing single-catheter controller
depends on -- directly conflicting with "do not overwrite this." So
this file is new, additive code, sized to the new (8-state, 6-output)
problem, that reuses the real pieces that **do** generalise cleanly:

- the real UR forward-kinematics/geometric-Jacobian utility
  (`proper_research.hardware.ur_magnet_ik_jacobian_validation`, the
  exact module the real framework's `beam_jacobian_providers.py` uses),
  with the same default flange-to-magnet transform convention as
  `ik_convertor.find_initial_joint_state` (so this file's q0 and its
  own `q_to_output()` agree on the same magnet-mounting assumption);
- the same solver choice (OSQP) and the same style of condensed linear
  MPC QP (locally-linearised affine output prediction over a short
  horizon, input-magnitude and input-RATE regularisation) as the real
  framework;
- this project's own `dual_catheter_model.py` coupled-pair beam physics
  (`solve_coupled_equilibrium`), completely unchanged.

Nothing under `proper_research/controllers/mpc_delay_aware/` is
imported, subclassed, or modified.

## What's simplified relative to the real framework, and why

This is an **offline test of the idea**, not a hardware-facing
replacement:

- No process isolation / worker subprocess / 70ms real-time deadline --
  there's no real robot here to miss a deadline against.
- No delay-sample compensation -- irrelevant without real
  communication/compute latency.
- The Jacobian (`linearize()`) is obtained by **finite difference on
  the genuine nonlinear beam-equilibrium solve** for the field-and-
  length directions (`d(output)/d(r_src)`, `d(output)/d(m_src)`,
  `d(output)/dL_inner`, `d(output)/dL_outer` -- 8 extra equilibrium
  solves), then **chained with the exact analytic UR geometric
  Jacobian** for the 6 joint directions (`d(r_src,m_src)/dq`), rather
  than finite-differencing q directly -- a direct q perturbation would
  be numerically noisy here, since a small `dq` induces only a tiny FK
  pose change, easily smaller than the equilibrium solver's own
  convergence tolerance. ~9 beam-equilibrium solves per re-
  linearisation (~2.5-3s), fine for an offline demo, far too slow for a
  70ms real-time loop.
- The horizon (`HORIZON=4`) uses **one frozen Jacobian**, re-linearised
  once per actual MPC step and held constant across the horizon stages
  -- simpler than the real framework's per-stage schedule of distinct
  (pre-computed) Jacobians, but standard and well-justified for a short
  horizon against a slowly-moving reference.
- The "plant" being driven in the simulation loop **is this same
  forward model** -- there's no independent, higher-fidelity physics
  engine to simulate against here. This tests the *controller's logic*
  (does the QP correctly drive the 8-dim state to track a path within
  its own model), not robustness to controller/plant model mismatch.
- The EPM's magnetisation axis is **assumed** aligned with the magnet
  frame's local +Z axis (`_M_BODY_AXIS_LOCAL` in the code) -- not read
  from real hardware calibration (that lives in config this pass didn't
  read), flagged explicitly as an assumption, the same way
  `instrument_spec_dual.py` already flags its own assumed values.

## Reference path

Generated by smoothly sweeping `dual_catheter_model.py`'s own reduced
actuation parameterisation (`p_forward`, `p_lateral`, `alpha`,
`L_inner`, `L_outer`) and recording the resulting feasible tip
positions -- this guarantees the path is physically reachable (it comes
directly from valid equilibria) without needing a joint-space reference
at every point. The MPC only ever tracks tip OUTPUT positions (6-dim:
inner tip xyz + outer tip xyz); the initial joint state `q0` is seeded
with a single one-time IK solve (reusing
`ik_convertor.find_initial_joint_state`, the same helper
`dual_catheter_model.solve_dual` already uses) against the path's own
starting configuration, then the control loop runs entirely in joint
space with no further IK calls.

## QP formulation (`build_and_solve_qp`)

Decision variable: `V = [v_0, ..., v_{N-1}]`, each `v_j` an 8-vector
state INCREMENT (not a velocity -- there's no physical timestep here,
just a sequence of MPC steps). `z_cum_j = z_now + sum_{i<=j} v_i`
(built via a block lower-triangular cumulative-sum matrix `L`).
Predicted output: `p_hat_j = p_nom + J @ (z_cum_j - z_now)` (frozen `J`
from the current re-linearisation). Cost: squared tracking error
against the reference path (weight `W_TRACK`), squared input magnitude
(`W_INPUT`), squared input RATE against the previous step's applied
increment (`W_RATE`). Constraints: per-step rate box
(`V_JOINT_MAX`/`V_LENGTH_MAX`), absolute joint/length box, and
`L_inner - L_outer >= L_GAP_MIN` (both as linear inequalities on the
cumulative state). Solved with OSQP.

## Result of the test run

16 MPC steps, all converged (both the beam equilibria and the QP).
Tracking error starts at 9.7mm (inner) / 0.9mm (outer) and ends at
1.1mm / 1.5mm. There's a transient spike around step 12 (inner error
briefly rises to 6.4mm, outer to 4.3mm, both recovering within 2-3
steps) -- a local re-linearisation error from the frozen-Jacobian/
short-horizon approximation at that particular configuration, corrected
by the next step's fresh linearisation (the model-predictive
re-linearisation doing exactly what it's for). Insertion lengths
increase smoothly and monotonically throughout (`L_inner`: 22mm ->
36.5mm, `L_outer`: 14mm -> 25mm); joint trajectories stay smooth and
well within the generous box limits used here.

## Running it

```bash
cd /Users/jackhilton-jones/Proper-Research   # or this worktree
python3 proper_research/learning/phase8d_dual_catheter_overlap/scripts/dual_catheter_mpc_sim.py
```

Outputs land in `proper_research/learning/runs/phase8d_dual_catheter_overlap/mpc_sim/`:
- `mpc_path_tracking.png` -- 4 panels: x-y path tracking (both tips vs
  reference), tracking error vs step, joint trajectories, insertion
  lengths vs step.
- `mpc_sim_results.json` -- the full state/output/error trajectory.

Expect a one-time ~2-3s pause before each of the 16 steps prints (the
finite-difference relinearisation's 9 beam-equilibrium solves), total
runtime a couple of minutes.
