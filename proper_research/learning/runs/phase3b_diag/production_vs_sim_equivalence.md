# Phase 3B step 4 — production-controller vs. simulation equivalence audit

Compared against `proper_research/hardware/online/rectangle_stage_a/run_mpc_delay_aware_nullq_r700.py`
— the actual script used for the live `gamma=0`/R700 rectangle run cited
throughout `CONTROLLER_JUSTIFICATION.md` — by reading its own construction
code directly (not CLI flags or docs), and comparing against the
INSTANTIATED attributes of the controller `phase3a_sim/analytical_predictor.py`
actually builds (printed directly from a live instance, not assumed).

| aspect | production (`run_mpc_delay_aware_nullq_r700.py`) | simulation (`analytical_predictor.py`) | match? |
|---|---|---|---|
| controller class | `StagewiseTaskNullspaceDelayAwareMPC` (per its own docstring, line 7) | `StagewiseTaskNullspaceDelayAwareMPC` | ✅ |
| gamma | `_GAMMA = 0.0` | `GAMMA = 0.0` | ✅ |
| horizon N | `args.horizon` (default matches `mpc_prediction_horizon`, 15 in the validated run) | `HORIZON_N = 15` | ✅ |
| dt | `1.0/control_hz` = 0.1s | `reference.sample_period_s` ≈ 0.1s | ✅ |
| input_tracking_weight (R) | `_INPUT_TRACKING_WEIGHT = 7.0` | `INPUT_TRACKING_WEIGHT_R700 = 7.0` | ✅ |
| input_increment_weight | `_INPUT_INCREMENT_WEIGHT = 1.0e-3` | `build_mpc_config` default `1.0e-3` | ✅ |
| input_increment_scale | explicitly `dt * acceleration_limit` per channel (comment: pinned "rather than relying on auto-derivation", citing a past "offline FREE-BOTH" bug) | `replay_common.build_mpc_config`'s own formula is the IDENTICAL `dt*a` tuple | ✅ |
| delay_samples | `2` | `DELAY_SAMPLES = 2` | ✅ |
| beta_d | `1.0` | `BETA_D = 1.0` | ✅ |
| V_f (terminal cost) | `use_dare_terminal_cost=False` | same, hard-enforced by the base class (raises otherwise) | ✅ |
| directional_damping | `0.0` | `0.0` (build_beam_config default) | ✅ |
| position_error_scale_mm | CLI default `0.5` (line 228) | `build_beam_config` default `0.5` | ✅ |
| position_tracking_weight | CLI default `1.0` | `1.0` | ✅ |
| joint_velocity_limit_rad_s | `0.1` (common default) | `0.1` | ✅ |
| joint_acceleration_limit_rad_s2 | `common.JOINT_ACCELERATION_LIMIT_RAD_S2 = 0.40` | `JOINT_ACCELERATION_LIMIT_RAD_S2 = 0.40` | ✅ |
| insertion_rate_limit_m_s | `_INSERTION_RATE_LIMIT_M_S` (2e-3, matching `CONTROLLER_JUSTIFICATION.md`) | `build_mpc_config` default `2.0e-3` | ✅ |
| state_min/max (insertion bound) | `(-0.05, 0.20)` | `build_mpc_config` default `(-0.05, 0.20)` | ✅ |
| nominal_reference_positions_m | not overridden | not overridden; confirmed by instance inspection to equal `reference.desired_position_m` | ✅ |
| residual/disturbance estimator | `_estimate_output_residual`, default (no override visible in the script) | same, default | ✅ |
| jacobian_adaptation | not passed (absent from the construction call) | not passed; `ctrl._jac_adapt is None` confirmed by instance inspection | ✅ |
| **magnet_exclusion** | **not passed** in this script | **not passed**; `ctrl._magnet_excl_radius is None` confirmed | ✅ (both absent) |
| **magnet_workspace** | **not passed** in this script | **not passed**; `ctrl._magnet_ws_z_min/max is None` confirmed | ✅ (both absent) |
| **tcp_workspace** | **not passed** in this script, nor in `replay_common.py` or `close_loop_path_follow.py`'s shared builders (grepped directly); the live run's own `summary.json` has no `tcp_workspace_kwargs` field, only documentary `config/workspace_xyz_min_m`/`max_m` | **not passed**; `ctrl._tcp_ws_min is None` confirmed | ✅ (both absent — see step 5) |
| solver backend | not explicitly inspected in the script; `single_threaded=True` passed to the worker (process-level threading, not a solver-numerics setting) | `backend == "osqp"` (instance-confirmed) | assumed ✅; threading setting is a performance knob, not expected to change the QP solution |
| reference indexing (desired_position offset) | uses the same `ConfigurationReference`/`solve_delay_aware` machinery | identical (same classes, same call) | ✅ |
| warm-start behaviour | OSQP `.warm_start()` inside `solve_delay_aware` (shared code) | identical (same shared code path) | ✅ |

## Finding

**No configuration difference was found** between the simulation's
controller instantiation and the real, live-validated
`nullq_r700` script, down to the instantiated attribute level (not just
CLI defaults) — including the joint acceleration limit (the one place
Phase 3A found a convenience-helper default mismatch, already corrected
before any baseline run).

**The one notable shared property, not a difference**: NEITHER the
simulation NOR the actual production/live script configures
`tcp_workspace`, `magnet_exclusion`, or `magnet_workspace` as QP
constraint rows. These are optional kwargs of
`DelayAwareBeamOutputTrackingMPC.__init__` that are used elsewhere in
the codebase (`worker_process.py`, a few learning scripts) but NOT by
the specific validated rectangle run this project's own evidence is
built on. `workspace_xyz_min_m`/`max_m` appear in the real run's
`summary.json` purely as documentary config fields, not as anything
that was ever threaded into a `tcp_workspace=` constraint. See step 5
for why this means the TCP margin finding is a property shared with
production, not a simulation-only defect.
