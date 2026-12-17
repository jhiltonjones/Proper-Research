"""Phase 3F Part 4: repeat the original closed-loop MPC baseline with the
CORRECTED plant (2026-12-14 state7/p7 fix applied to plant.py). Two
separate, clearly-labeled configs:

  CONFIG 1 -- original Phase 3A config: N=15, dt=0.1s, delay_samples=2,
  gamma=0, original frozen gains (reference_position_jacobians schedule
  frozen offline, same as run_mpc_baseline.py). No parameter tuning.

  CONFIG 2 -- the production rectangle_stage_a "insertion_anchor" runner's
  default geometric constraints, ADDED on top of the identical gamma=0/
  N=15/delay_samples=2 controller (same mpc_config/beam_config
  construction as config 1): the in-QP magnet-exclusion keep-out sphere
  around the beam base (233mm = 230mm reviewed boundary +3mm robust
  margin, see rectangle_stage_a/common.py
  MAGNET_BEAM_BASE_REVIEWED_BOUNDARY_MM/MAGNET_EXCLUSION_ROBUST_MARGIN_MM),
  linearized the same way build_magnet_exclusion_schedule() does in
  run_mpc_delay_aware_insertion_anchor.py. insertion_state_anchor_weight
  in that production script is 0.0 by default (its own "restored to 0"
  comment) so it contributes nothing here either -- config 2's only real
  addition over config 1 is the magnet-exclusion QP constraint. The
  process-isolated MPCWorkerHandle subprocess wrapper, RTDE/serial I/O,
  and live frame-mismatch correction in that script are hardware-specific
  and are NOT reproduced here (out of this phase's bounded scope; no
  hardware execution).

Does NOT tune gamma or any other controller parameter.

Run: python -m proper_research.learning.phase3a_sim.scripts.phase3f_mpc_baseline
"""
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3f_corrected_baseline")
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def build_magnet_exclusion_kwargs(reference, beam_base_xyz_r: np.ndarray) -> dict:
    """Same construction as run_mpc_delay_aware_insertion_anchor.py's
    build_magnet_exclusion_schedule() + its default radius (230mm+3mm)."""
    from proper_research.hardware import ur_magnet_ik_jacobian_validation as urik
    from proper_research.planning.planning_context import make_robot_config
    from proper_research.simulation.simulations.controller_factory_joint_space import (
        _resolve_robot_kinematics,
    )

    robot_kin = _resolve_robot_kinematics(make_robot_config())
    q = np.asarray(reference.state[:, :6], dtype=float)
    jacobians = np.empty((q.shape[0], 3, 6), dtype=float)
    positions = np.empty((q.shape[0], 3), dtype=float)
    for i in range(q.shape[0]):
        fk = urik.forward_kinematics(q[i], robot_kin.dh, robot_kin.T_F_M)
        positions[i] = fk.T_R_target[:3, 3]
        jacobians[i] = urik.geometric_jacobian(q[i], robot_kin.dh, robot_kin.T_F_M)[:3, :]
    radius_m = (230.0 + 3.0) * 1.0e-3
    return dict(
        position_jacobians=jacobians, nominal_positions_m=positions,
        lumen_C_m=beam_base_xyz_r.reshape(1, 3), radius_m=radius_m,
    )


def build_env_with_controller(*, magnet_exclusion: bool) -> "FreeSpaceMPCEnv":  # noqa: F821
    from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
    from proper_research.learning.phase3a_sim import analytical_predictor as ap

    env = FreeSpaceMPCEnv()
    if magnet_exclusion:
        from proper_research.controllers.mpc_delay_aware.stagewise_task_nullspace import (
            StagewiseTaskNullspaceDelayAwareMPC,
        )
        from proper_research.hardware.online.rectangle_stage_a.common import (
            _calibrated_default_initial_poses_for_guard,
        )
        beam_base_xyz_r = _calibrated_default_initial_poses_for_guard()
        magnet_excl_kwargs = build_magnet_exclusion_kwargs(env.reference, beam_base_xyz_r)
        dt = float(env.reference.sample_period_s)
        import proper_research.studies.mpc_ablations.replay_common as rc
        mpc_config = rc.build_mpc_config(
            dt=dt, horizon=ap.HORIZON_N, input_tracking_weight=ap.INPUT_TRACKING_WEIGHT_R700,
            joint_acceleration_limit_rad_s2=ap.JOINT_ACCELERATION_LIMIT_RAD_S2,
        )
        beam_config = rc.build_beam_config()
        new_controller = StagewiseTaskNullspaceDelayAwareMPC(
            gamma=ap.GAMMA, reference=env.reference, config=mpc_config, beam_config=beam_config,
            reference_position_jacobians=env.schedule, delay_samples=ap.DELAY_SAMPLES, beta_d=ap.BETA_D,
            magnet_exclusion=magnet_excl_kwargs,
        )
        env.analytical.controller = new_controller
        env._beam_base_xyz_r = beam_base_xyz_r
        env._magnet_excl_radius_m = magnet_excl_kwargs["radius_m"]
    else:
        # Not enforced in the QP for config 1, but still computed and
        # reported below (unconstrained) for a direct before/after
        # comparison against config 2's enforced margin.
        from proper_research.hardware.online.rectangle_stage_a.common import (
            _calibrated_default_initial_poses_for_guard,
        )
        env._beam_base_xyz_r = _calibrated_default_initial_poses_for_guard()
        env._magnet_excl_radius_m = (230.0 + 3.0) * 1.0e-3
    return env


def run_one(label: str, magnet_exclusion: bool) -> dict:
    env = build_env_with_controller(magnet_exclusion=magnet_exclusion)
    from proper_research.learning.phase3a_sim.reward import ConfigurableReward
    reward_fn = ConfigurableReward(env.reference.path_coordinate_m)
    env.reward_fn = reward_fn

    obs = _quiet(env.reset, seed=0)
    reward_fn.reset()
    q0 = obs.z_meas[:6].copy()

    n_ticks = env.reference.sample_count - 1
    print(f"[{label}] running {n_ticks} ticks, magnet_exclusion={magnet_exclusion}...")

    tip_errors_mm, xyz_err_mm = [], []
    joint_dev_deg, magnet_pos_m, magnet_rotvec_rad, insertion_mm = [], [], [], []
    magnet_to_beam_base_mm = []
    tcp_margin_m, joint_ins_margin = [], []
    solve_times_ms, solver_success = [], []
    final_termination_reason = "none"
    k = 0
    for k in range(n_ticks):
        with contextlib.redirect_stdout(_buf):
            pred = env.analytical_default_action()
            step = env.step(pred.command)
        desired = (step.observation.reference_preview_positions_m[0]
                   if step.observation.reference_preview_positions_m.size else np.full(3, np.nan))
        xe = step.observation.measured_tip_r_m - desired
        xyz_err_mm.append((xe * 1000).tolist())
        tip_errors_mm.append(float(np.linalg.norm(xe)) * 1000)
        joint_dev_deg.append(float(np.degrees(np.max(np.abs(step.observation.z_meas[:6] - q0)))))
        insertion_mm.append(float(step.observation.z_meas[6]) * 1000)
        tcp_margin_m.append(float(step.info["tcp_margin_m"]))
        joint_ins_margin.append(float(step.info["joint_insertion_margin"]))
        solve_times_ms.append(float(pred.solve_time_s) * 1000)
        solver_success.append(bool(pred.success))

        with contextlib.redirect_stdout(_buf):
            p7 = env.plant.p7_from_state7(np.concatenate([step.observation.z_meas[:6], [step.observation.z_meas[6]]]))
        magnet_pos_m.append(p7[0:3].tolist())
        magnet_rotvec_rad.append(p7[3:6].tolist())
        if env._beam_base_xyz_r is not None:
            magnet_to_beam_base_mm.append(float(np.linalg.norm(p7[0:3] - env._beam_base_xyz_r)) * 1000)
        else:
            magnet_to_beam_base_mm.append(float("nan"))

        if step.terminated or step.truncated:
            final_termination_reason = step.info.get("termination_reason", "none")
            print(f"[{label}] episode ended at tick {k}: terminated={step.terminated} "
                  f"truncated={step.truncated} reason={final_termination_reason}")
            break
    else:
        k = n_ticks - 1

    tip_errors_mm = np.array(tip_errors_mm)
    joint_dev_deg = np.array(joint_dev_deg)
    magnet_to_beam_base_mm = np.array(magnet_to_beam_base_mm)
    n_completed = len(tip_errors_mm)
    report = {
        "label": label, "magnet_exclusion_enabled": magnet_exclusion,
        "n_ticks_run": n_completed, "n_ticks_total": n_ticks,
        "path_completion_frac": n_completed / n_ticks,
        "final_termination_reason": final_termination_reason,
        "tracking_mean_mm": float(np.mean(tip_errors_mm)),
        "tracking_rms_mm": float(np.sqrt(np.mean(tip_errors_mm ** 2))),
        "tracking_max_mm": float(np.max(tip_errors_mm)),
        "tracking_final_mm": float(tip_errors_mm[-1]),
        "max_joint_posture_deviation_deg": float(np.max(joint_dev_deg)),
        "final_joint_posture_deviation_deg": float(joint_dev_deg[-1]),
        "min_magnet_workspace_margin_m": float(np.min(tcp_margin_m)),
        "min_joint_insertion_margin": float(np.min(joint_ins_margin)),
        "min_magnet_to_beam_base_margin_mm": float(
            np.nanmin(magnet_to_beam_base_mm) - env._magnet_excl_radius_m * 1000
        ),
        "magnet_exclusion_margin_enforced_in_qp": magnet_exclusion,
        "min_magnet_to_beam_base_distance_mm": float(np.nanmin(magnet_to_beam_base_mm)),
        "magnet_exclusion_radius_mm": float(env._magnet_excl_radius_m * 1000),
        "solver_infeasible_count": int(sum(1 for s in solver_success if not s)),
        "solve_time_ms": {
            "mean": float(np.mean(solve_times_ms)), "max": float(np.max(solve_times_ms)),
            "p95": float(np.percentile(solve_times_ms, 95)),
        },
        "insertion_range_mm": [float(min(insertion_mm)), float(max(insertion_mm))],
        "note_on_qp_active_rows": (
            "Per-row active-constraint-set detail is not exposed by AnalyticalDelayAwareMPC's "
            "wrapper (solve_delay_aware's return carries command/objective/success, not OSQP's "
            "internal active-set indices) -- reported instead: per-tick margins for every "
            "constraint that IS tracked (magnet/TCP workspace box, joint/insertion box, and, for "
            "config 2, the magnet-exclusion sphere), which show whether and when each binds."
        ),
    }
    report["_series"] = {
        "tip_errors_mm": tip_errors_mm.tolist(), "xyz_err_mm": xyz_err_mm,
        "joint_dev_deg": joint_dev_deg.tolist(), "magnet_pos_m": magnet_pos_m,
        "magnet_rotvec_rad": magnet_rotvec_rad, "insertion_mm": insertion_mm,
        "tcp_margin_m": tcp_margin_m, "joint_ins_margin": joint_ins_margin,
        "magnet_to_beam_base_mm": magnet_to_beam_base_mm.tolist(),
        "solve_times_ms": solve_times_ms, "solver_success": solver_success,
    }
    print(f"[{label}] DONE: completion={report['path_completion_frac']:.3f} "
          f"tracking_mean={report['tracking_mean_mm']:.3f}mm max_posture_dev={report['max_joint_posture_deviation_deg']:.2f}deg "
          f"min_magnet_ws_margin={report['min_magnet_workspace_margin_m']:.4f}m reason={final_termination_reason}")
    return report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = {}
    reports["config1_original_phase3a"] = run_one("config1_original_phase3a", magnet_exclusion=False)
    reports["config2_insertion_anchor_magnet_exclusion"] = run_one(
        "config2_insertion_anchor_magnet_exclusion", magnet_exclusion=True
    )
    out_path = OUT_DIR / "part4_mpc_baseline_corrected.json"
    out_path.write_text(json.dumps(reports, indent=1))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
