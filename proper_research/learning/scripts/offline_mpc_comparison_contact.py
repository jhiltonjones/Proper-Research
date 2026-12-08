"""CLI: offline, simulation-only closed-loop comparison INSIDE the real
CONTACT-aware MPC, with the production magnet_exclusion/magnet_workspace/
tcp_workspace QP constraints ENABLED (not the constraint-disabled
isolation test ``offline_mpc_comparison.py`` ran for the no-contact
phase -- per the task's explicit instruction, that earlier test is a
separate baseline only and does not substitute for this one).

Drives the EXACT deployed controller class
(``ExactQNZeroTaskNullspaceDelayAwareMPC``) with the EXACT constraint
configuration the real ``vessel_contact_condition_A`` hardware run used
-- not re-derived from scratch, but read directly from that run's own
``close_loop_logs/vessel_contact_condition_A/.../controller_metadata.json``
(``argv``, ``magnet_exclusion_radius_m``, ``magnet_z_bounds_m``) plus
``run_mpc_delay_aware_vessel.py``'s own documented argparse DEFAULTS for
the three flags that run's argv did not override
(``--magnet-exclusion-robust-margin-mm 0.0``,
``--magnet-workspace-robust-margin-mm 3.0`` [explicit in that run's own
argv], ``--tcp-workspace-robust-margin-mm 15.0``). ``live_relinearize``
is False for all three constraints, matching that run's argv (no
``--*-live-relinearize`` flag was passed) -- live relinearization is a
separate experiment, not this one.

The magnet-exclusion/z-workspace FK+Jacobian schedule and the TCP-
workspace FK+Jacobian schedule use the SAME two helper recipes
``run_mpc_delay_aware_vessel.py`` uses (``_resolve_robot_kinematics(
make_robot_config())`` for the beam-centric magnet frame;
``urik.corrected_dh_from_config(urik.CONFIG)`` + the flange-to-TCP
offset for the literal robot-base TCP frame -- see
``delay_aware_mpc.py``'s ``_configure_tcp_workspace`` docstring for why
these must NOT be swaped) -- reimplemented here directly (both are pure
kinematics, no hardware I/O) rather than importing the hardware runner
module itself, which this offline learning package does not depend on.

Compares the same three Jacobian sources as ``offline_mpc_comparison.py``
(ground_truth / learned_full / learned_cheap), now against the
contact-aware nonlinear plant and along the authoritative contact plan
(``plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from proper_research.controllers.mpc_delay_aware.exact_qn_zero_mpc import (
    ExactQNZeroTaskNullspaceDelayAwareMPC,
)
from proper_research.hardware import ur_magnet_ik_jacobian_validation as urik
from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    DEFAULT_INPUT_FEATURE_NAMES,
    BeamBaseFrame,
    assemble_input_vector,
    expand_scale_vector,
    extract_features,
)
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.planning.planning_context import make_robot_config
from proper_research.simulation.simulations.controller_factory_joint_space import _resolve_robot_kinematics
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.rig_calibration import BEAM_BASE_XYZ_M
from proper_research.simulation.simulations.initial_conditions import make_initial_poses
from proper_research.simulation.simulations.simulate_time_parameterized_beam_output_mpc import (
    BeamOutputMPCConfig,
    precompute_reference_beam_jacobians,
    simulate_time_parameterized_beam_output_mpc,
)
from proper_research.simulation.simulations.simulate_time_parameterized_configuration_mpc import (
    ConfigurationMPCConfig,
    ConfigurationSimulationConfig,
    load_configuration_reference,
)

CONTROL_HZ = 10.0
JOINT_VELOCITY_LIMIT_RAD_S = 0.10
JOINT_ACCELERATION_LIMIT_RAD_S2 = 0.40

# Read from close_loop_logs/vessel_contact_condition_A/vessel_contact_condition_A_20261124T205234Z/controller_metadata.json
# and run_mpc_delay_aware_vessel.py's own argparse defaults -- see module docstring.
MAGNET_EXCLUSION_POINT_R_M = np.asarray(BEAM_BASE_XYZ_M, dtype=float)  # == metadata's magnet_exclusion_point_R
MAGNET_EXCLUSION_RADIUS_POSTHOC_M = 0.205
MAGNET_EXCLUSION_ROBUST_MARGIN_M = 0.0  # --magnet-exclusion-robust-margin-mm default, not overridden in that run
MAGNET_EXCLUSION_RADIUS_QP_M = MAGNET_EXCLUSION_RADIUS_POSTHOC_M + MAGNET_EXCLUSION_ROBUST_MARGIN_M

MAGNET_Z_BOUNDS_POSTHOC_M = (-0.07968319644627811, 0.0003168035537218991)
MAGNET_WORKSPACE_ROBUST_MARGIN_M = 0.003  # --magnet-workspace-robust-margin-mm 3.0, explicit in that run's argv
MAGNET_Z_BOUNDS_QP_M = (
    MAGNET_Z_BOUNDS_POSTHOC_M[0] + MAGNET_WORKSPACE_ROBUST_MARGIN_M,
    MAGNET_Z_BOUNDS_POSTHOC_M[1] - MAGNET_WORKSPACE_ROBUST_MARGIN_M,
)

TCP_WORKSPACE_XYZ_MIN_POSTHOC_M = (0.270, -0.880, 0.170)
TCP_WORKSPACE_XYZ_MAX_POSTHOC_M = (0.660, -0.530, 0.500)
TCP_WORKSPACE_ROBUST_MARGIN_M = 0.015  # --tcp-workspace-robust-margin-mm default, not overridden in that run


def build_magnet_exclusion_schedule(reference) -> tuple[np.ndarray, np.ndarray]:
    """Same recipe as run_mpc_delay_aware_vessel.py's own
    build_magnet_exclusion_schedule: beam-centric FK/Jacobian over every
    reference sample, position rows only (0:3) since magnet position is
    insertion-independent."""
    robot_kin = _resolve_robot_kinematics(make_robot_config())
    q = np.asarray(reference.state[:, :6], dtype=float)
    jacobians = np.empty((q.shape[0], 3, 6), dtype=float)
    positions = np.empty((q.shape[0], 3), dtype=float)
    for i in range(q.shape[0]):
        fk = urik.forward_kinematics(q[i], robot_kin.dh, robot_kin.T_F_M)
        positions[i] = fk.T_R_target[:3, 3]
        jacobians[i] = urik.geometric_jacobian(q[i], robot_kin.dh, robot_kin.T_F_M)[:3, :]
    return jacobians, positions


def build_tcp_workspace_schedule(reference) -> tuple[np.ndarray, np.ndarray]:
    """Same recipe as run_mpc_delay_aware_vessel.py's TCP-workspace block:
    the LITERAL robot-base TCP frame (urik.CONFIG's corrected DH + the
    flange-to-TCP offset), deliberately NOT the beam-centric frame above
    -- see delay_aware_mpc.py's _configure_tcp_workspace docstring."""
    tcp_dh = urik.corrected_dh_from_config(urik.CONFIG)
    tcp_T_F_TCP = urik.pose6_to_T(urik.CONFIG.offline_active_T_flange_tcp_pose6)
    q = np.asarray(reference.state[:, :6], dtype=float)
    jacobians = np.zeros((q.shape[0], 3, 6))
    positions = np.zeros((q.shape[0], 3))
    for i in range(q.shape[0]):
        res = urik.forward_kinematics(q[i], tcp_dh, tcp_T_F_TCP)
        positions[i] = res.T_R_target[:3, 3]
        jacobians[i] = urik.geometric_jacobian(q[i], tcp_dh, tcp_T_F_TCP)[:3, :6]
    return jacobians, positions


def build_mpc_config(insertion_max_m: float) -> ConfigurationMPCConfig:
    dt = 1.0 / CONTROL_HZ
    insertion_rate_limit_m_s = 0.002
    accel = [JOINT_ACCELERATION_LIMIT_RAD_S2] * 6 + [10.0 * insertion_rate_limit_m_s]
    return ConfigurationMPCConfig(
        sample_period_s=dt, prediction_horizon=15,
        state_min=tuple([-2.0 * np.pi] * 6 + [0.0]), state_max=tuple([2.0 * np.pi] * 6 + [insertion_max_m]),
        velocity_limit=tuple([JOINT_VELOCITY_LIMIT_RAD_S] * 6 + [insertion_rate_limit_m_s]),
        acceleration_limit=tuple(accel), input_tracking_weight=7.0, input_increment_weight=0.001,
        input_increment_scale=tuple(dt * a for a in accel),
    )


def build_beam_config() -> BeamOutputMPCConfig:
    return BeamOutputMPCConfig(
        position_error_scale_m=(0.5e-3, 0.5e-3, 0.5e-3), position_tracking_weight=1.0,
        use_dare_terminal_cost=False, directional_damping=0.0, wall_avoidance_gain=0.0,
    )


def ground_truth_provider(controller_pack):
    adapter = controller_pack["plant_joint_adapter"]
    return lambda state: adapter.continuous_output_jacobian(state)


def learned_provider(checkpoint_path: Path, feature_names, controller_pack, base_frame: BeamBaseFrame):
    model = MLPJacobianModel.load(checkpoint_path)
    plant_model = controller_pack["plant_model_owned"]
    adapter = controller_pack["plant_joint_adapter"]
    is_cheap = feature_names == CHEAP_INPUT_FEATURE_NAMES

    def provider(state):
        if is_cheap:
            T = adapter.magnet_transform(state)
            J_M = adapter.magnet_geometric_jacobian(state)
            from proper_research.learning.feature_schema import _rotation_matrix_to_canonical_quat

            magnet_pos_base = base_frame.point_to_base(T[:3, 3])
            magnet_rot_base = base_frame.rotation_to_base(T[:3, :3])
            quat = _rotation_matrix_to_canonical_quat(magnet_rot_base)
            J_M_base = np.vstack([base_frame.R_r_to_base.T @ J_M[:3, :], base_frame.R_r_to_base.T @ J_M[3:, :]])
            sv = np.linalg.svd(J_M, compute_uv=False)
            features = {
                "q_joint_rad": state[:6], "insertion_m": state[6], "magnet_position_base_m": magnet_pos_base,
                "magnet_orientation_base_quat_wxyz": quat, "robot_jacobian_flat": J_M_base.reshape(-1),
                "robot_jacobian_manipulability": float(np.prod(sv[:3])), "robot_jacobian_cond": float(sv[0] / max(sv[-1], 1e-12)),
                "gravity_in_beam_frame": np.zeros(3), "magnet_to_base_origin_vector_base_m": -magnet_pos_base,
                "magnet_moment_body_A_m2": plant_model.m_body,
            }
        else:
            adapter.forward_output(state, commit=True)
            solve_result = plant_model.solve(state, commit=True, reuse_cache=True)
            features = extract_features(
                state7=state, model=plant_model, adapter=adapter, solve_result=solve_result,
                base_frame=base_frame, source_moment_body_A_m2=plant_model.m_body,
            )
        x = assemble_input_vector(features, feature_names) / expand_scale_vector(features, feature_names)
        J_base = model.predict_jacobian(x[None, :])[0]
        return base_frame.R_r_to_base @ J_base

    return provider


def _slice_reference(reference, start_index: int, end_index: int | None = None):
    """Return a NEW ``ConfigurationReference`` over ``reference``'s own
    ``[start_index:end_index]`` trajectory window, time re-zeroed
    (``validate()`` requires ``time_s[0]==0``). Additive-only, used so
    the closed-loop test below can start partway into a plan -- e.g.
    where contact is about to begin -- without the controller's own
    progress counter (``OfflineControllerConfig(progress_mode=
    "counter")``, which counts calls from 0) mismatching which physical
    trajectory point the plant is actually initialized at.
    ``end_index`` (optional) additionally bounds ``precompute_reference_
    beam_jacobians``'s cost, which always solves the FULL reference it
    is given regardless of how many ticks the closed loop actually
    runs -- trimming the tail this audit's window never reaches avoids
    paying for nonlinear contact solves at samples that will never be
    used. Does not mutate ``reference``."""
    import dataclasses

    if start_index <= 0 and end_index is None:
        return reference
    sl = slice(start_index, end_index)
    t0 = float(np.asarray(reference.time_s, dtype=float)[start_index])
    return dataclasses.replace(
        reference,
        time_s=np.asarray(reference.time_s, dtype=float)[sl] - t0,
        path_coordinate_m=np.asarray(reference.path_coordinate_m, dtype=float)[sl],
        state=np.asarray(reference.state, dtype=float)[sl],
        input=np.asarray(reference.input, dtype=float)[sl],
        acceleration=np.asarray(reference.acceleration, dtype=float)[sl],
        desired_position_m=np.asarray(reference.desired_position_m, dtype=float)[sl],
        desired_tangent=np.asarray(reference.desired_tangent, dtype=float)[sl],
        planned_beam_feasible=np.asarray(reference.planned_beam_feasible, dtype=bool)[sl],
        planned_position_error_m=np.asarray(reference.planned_position_error_m, dtype=float)[sl],
        planned_tangent_error_rad=np.asarray(reference.planned_tangent_error_rad, dtype=float)[sl],
    )


def run_delay_aware_closed_loop(
    *, controller, controller_pack, reference, dt: float, max_control_steps: int,
    joint_velocity_limit_rad_s: float, max_joint_step_rad: float,
    joint_acceleration_limit_rad_s2: float, insertion_rate_limit_m_s: float,
    track_contact: bool = False,
) -> dict:
    """Drive `controller.solve_delay_aware(...)` directly through
    `DelayAwareOfflineControllerAdapter` -- the SAME accumulator-seam
    adapter class the real vessel hardware runner's offline/online path
    uses (`online_adapter.py` / `process_isolated_adapter.py`), rather
    than `simulate_time_parameterized_beam_output_mpc`'s generic
    `controller.solve(...)` dispatch.

    Root-cause note (2026-12-04): `ExactQNZeroTaskNullspaceDelayAwareMPC`
    and its parents only ever override `solve_delay_aware`, never the
    generic `solve()` that `simulate_time_parameterized_beam_output_mpc`
    calls -- so that harness silently falls back to the UNRELATED base
    `BeamOutputTrackingMPC.solve()` method (different constraint-bound
    builder, no delay compensation, no Q_N=0 task-nullspace term), which
    also mismatches `self.A`'s row count once magnet_exclusion/magnet_
    workspace/tcp_workspace are enabled (extra rows `_setup_osqp_with_
    magnet_exclusion` sized the solver for, that the generic bound-builder
    never produces) -- this is what caused OSQP's "Problem data
    validation" error on every tick and the resulting chaotic, run-to-run
    non-reproducible closed-loop numbers. This function replaces that
    harness call entirely for this controller family; no shared production
    file was changed."""
    from proper_research.controllers.mpc_delay_aware.online_adapter import DelayAwareOfflineControllerAdapter
    from proper_research.hardware.online.controller_adapters import OfflineControllerConfig
    from proper_research.hardware.online.messages import StateEstimate

    adapter = DelayAwareOfflineControllerAdapter(
        controller=controller, reference=reference,
        joint_velocity_limit_rad_s=joint_velocity_limit_rad_s, max_joint_step_rad=max_joint_step_rad,
        config=OfflineControllerConfig(progress_mode="counter", terminal_hold_steps=15),
    )
    plant_adapter = controller_pack["plant_joint_adapter"]
    plant_model = controller_pack["plant_model_owned"]

    q = np.asarray(reference.state[0, :6], dtype=float).copy()
    L = float(reference.state[0, 6])
    joint_err_deg, insertion_err_mm, beam_err_mm = [], [], []
    velocity_ratio, acceleration_ratio = [], []
    gap_min_m_trace, contact_force_max_n_trace = [], []
    control_tick_wall_s = []
    n_infeasible = 0
    prev_qd = np.zeros(6, dtype=float)
    for k in range(max_control_steps):
        state7 = np.concatenate([q, [L]])
        tip_pos = np.asarray(plant_adapter.forward_output(state7, commit=True), dtype=float).reshape(3)
        if track_contact:
            sr = plant_model.solve(state7, commit=True, reuse_cache=True)
            parts = sr.info.get("parts", {})
            gap_min_m_trace.append(float(parts.get("gap_min", float("nan"))))
            f_nodes = np.asarray(parts.get("F_nodes", np.zeros((3, 1))))
            fmag = np.linalg.norm(f_nodes, axis=0) if f_nodes.shape[0] == 3 else np.linalg.norm(f_nodes, axis=1)
            contact_force_max_n_trace.append(float(fmag.max()) if fmag.size else 0.0)
        estimate = StateEstimate(
            t_monotonic=k * dt, x_meas=np.zeros(6), tip_position_m=tip_pos,
            tip_tangent=np.array([1.0, 0.0, 0.0]), insertion_length_m=L, robot_joints=q,
        )
        tick_t0 = time.perf_counter()
        result = adapter(estimate, dt)
        control_tick_wall_s.append(time.perf_counter() - tick_t0)
        n_infeasible += int(result.infeasible)
        command = np.asarray(result.u0, dtype=float).reshape(7)

        ref_idx = min(k, int(reference.sample_count) - 1)
        q_ref = np.asarray(reference.state[ref_idx, :6], dtype=float)
        L_ref = float(reference.state[ref_idx, 6])
        p_ref = np.asarray(reference.desired_position_m[ref_idx], dtype=float)
        joint_err_deg.append(float(np.max(np.abs(q - q_ref))) * 180.0 / np.pi)
        insertion_err_mm.append(abs(L - L_ref) * 1.0e3)
        beam_err_mm.append(float(np.linalg.norm(tip_pos - p_ref)) * 1.0e3)

        qd = np.clip(command[:6], -joint_velocity_limit_rad_s, joint_velocity_limit_rad_s)
        velocity_ratio.append(float(np.max(np.abs(qd))) / joint_velocity_limit_rad_s)
        acceleration_ratio.append(float(np.max(np.abs((qd - prev_qd) / dt))) / joint_acceleration_limit_rad_s2)
        prev_qd = qd

        q = q + np.clip(qd * dt, -max_joint_step_rad, max_joint_step_rad)
        L = float(np.clip(L + command[6] * dt, 0.005, 0.20))

    return {
        "n_control_steps": max_control_steps,
        "n_infeasible_ticks": n_infeasible,
        "maximum_absolute_joint_error_deg": max(joint_err_deg),
        "mean_absolute_joint_error_deg": float(np.mean(joint_err_deg)),
        "maximum_absolute_insertion_error_mm": max(insertion_err_mm),
        "mean_absolute_insertion_error_mm": float(np.mean(insertion_err_mm)),
        "maximum_beam_position_error_mm": max(beam_err_mm),
        "mean_beam_position_error_mm": float(np.mean(beam_err_mm)),
        "final_beam_position_error_mm": beam_err_mm[-1],
        "maximum_velocity_limit_ratio": max(velocity_ratio),
        "maximum_acceleration_limit_ratio": max(acceleration_ratio),
        "mean_control_tick_wall_s": float(np.mean(control_tick_wall_s)),
        "max_control_tick_wall_s": float(np.max(control_tick_wall_s)),
        "contact_tracking": (
            {
                "gap_min_m_trace": gap_min_m_trace,
                "contact_force_max_n_trace": contact_force_max_n_trace,
                "n_ticks_genuinely_contacting": int(sum(1 for f in contact_force_max_n_trace if f > 1.0e-3)),
                "n_ticks_total": len(contact_force_max_n_trace),
                "max_contact_force_n": max(contact_force_max_n_trace) if contact_force_max_n_trace else None,
                "min_gap_min_m": min(gap_min_m_trace) if gap_min_m_trace else None,
            }
            if track_contact else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", default="plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540/time_parameterized_configuration_path")
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.2)
    parser.add_argument("--full-checkpoint", type=Path, required=True)
    parser.add_argument("--cheap-checkpoint", type=Path, required=True)
    parser.add_argument("--max-control-steps", type=int, default=60)
    parser.add_argument(
        "--contact-window-start-index", type=int, default=0,
        help=(
            "Start the closed loop at this sample of --plan-dir's reference "
            "instead of 0 (time re-zeroed via _slice_reference, additive -- "
            "see that function's docstring). Use this to select a window "
            "that demonstrably enters and sustains contact (scanned via "
            "this plan's own gap_min trace) instead of always testing "
            "whatever happens to be the plan's first --max-control-steps "
            "ticks, which may be mostly free space."
        ),
    )
    parser.add_argument(
        "--track-contact", action="store_true",
        help="Record gap_min/contact-force per tick (one extra model.solve "
             "per tick) so the run's actual contact activity can be "
             "verified, not merely assumed from the reference's own trace.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--only", choices=["ground_truth", "learned_full", "learned_cheap"], default=None,
        help=(
            "Run only this one Jacobian-source provider's closed-loop simulation "
            "in THIS process, writing just its own result to --output (as a "
            "single-key JSON {label: summary}). Required because running all "
            "three providers' controllers sequentially in ONE process, sharing "
            "the SAME controller_pack/reference objects, was found to leak "
            "state between runs: a fresh isolated run of learned_cheap alone "
            "showed maximum_velocity_limit_ratio~1.0 (genuinely tracking, "
            "matching ground_truth's own magnitude), while the SAME provider "
            "run back-to-back after learned_full in one process showed exactly "
            "0.0 and bit-identical downstream errors to learned_full -- not a "
            "coincidence, state leakage. Root cause not fully isolated (likely "
            "mutation of the shared reference/controller_pack by the nonlinear "
            "beam evaluation of an earlier run); the robust fix is process "
            "isolation, not a deeper patch of unknown scope inside the shared "
            "simulation internals. When --only is omitted, this still runs "
            "all three for convenience (e.g. --profile-only-style quick checks) "
            "but that combined-process result must NOT be trusted for "
            "learned_full/learned_cheap -- use run_offline_mpc_comparison_contact.sh "
            "(or equivalent: three separate subprocess invocations merged after) instead."
        ),
    )
    args = parser.parse_args()

    pivot_point, start_point, L0, _legacy_dt = make_initial_poses()
    exp_cfg, bundle, controller_pack, _out, _lc, _lr, _prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=True,
        initial_poses=(pivot_point, start_point, L0, 1.0 / CONTROL_HZ),
    )
    base_frame = BeamBaseFrame.from_model(controller_pack["plant_model_owned"])
    reference = load_configuration_reference(args.plan_dir, require_planned_beam_feasible=False)
    print(f"[offline_mpc_comparison_contact] loaded reference: {reference.sample_count} samples")
    if args.contact_window_start_index > 0:
        # end bound trims the tail this run's window never reaches, so
        # precompute_reference_beam_jacobians (always solves its FULL
        # reference, unconditionally on max_control_steps) doesn't pay
        # for nonlinear contact solves at samples that will never be used.
        end_index = args.contact_window_start_index + args.max_control_steps + 20
        reference = _slice_reference(reference, args.contact_window_start_index, end_index)
        print(f"[offline_mpc_comparison_contact] sliced reference to original "
              f"[{args.contact_window_start_index}:{end_index}]: {reference.sample_count} samples remain")

    mag_jacobians, mag_positions = build_magnet_exclusion_schedule(reference)
    tcp_jacobians, tcp_positions = build_tcp_workspace_schedule(reference)
    tcp_xyz_min = np.asarray(TCP_WORKSPACE_XYZ_MIN_POSTHOC_M) + TCP_WORKSPACE_ROBUST_MARGIN_M
    tcp_xyz_max = np.asarray(TCP_WORKSPACE_XYZ_MAX_POSTHOC_M) - TCP_WORKSPACE_ROBUST_MARGIN_M

    magnet_exclusion_kwargs = dict(
        position_jacobians=mag_jacobians, nominal_positions_m=mag_positions,
        lumen_C_m=MAGNET_EXCLUSION_POINT_R_M.reshape(1, 3), radius_m=MAGNET_EXCLUSION_RADIUS_QP_M,
    )
    magnet_workspace_kwargs = dict(
        position_jacobians=mag_jacobians, nominal_positions_m=mag_positions,
        z_min_m=MAGNET_Z_BOUNDS_QP_M[0], z_max_m=MAGNET_Z_BOUNDS_QP_M[1],
    )
    tcp_workspace_kwargs = dict(
        position_jacobians=tcp_jacobians, nominal_positions_m=tcp_positions,
        xyz_min=tcp_xyz_min, xyz_max=tcp_xyz_max,
    )
    print(f"[offline_mpc_comparison_contact] constraints ENABLED: magnet_exclusion(radius={MAGNET_EXCLUSION_RADIUS_QP_M*1e3:.1f}mm), "
          f"magnet_workspace(z=[{MAGNET_Z_BOUNDS_QP_M[0]*1e3:.1f},{MAGNET_Z_BOUNDS_QP_M[1]*1e3:.1f}]mm), "
          f"tcp_workspace(x=[{tcp_xyz_min[0]*1e3:.0f},{tcp_xyz_max[0]*1e3:.0f}]mm "
          f"y=[{tcp_xyz_min[1]*1e3:.0f},{tcp_xyz_max[1]*1e3:.0f}]mm z=[{tcp_xyz_min[2]*1e3:.0f},{tcp_xyz_max[2]*1e3:.0f}]mm) "
          f"-- matching vessel_contact_condition_A's own real-run argv/metadata")

    mpc_config = build_mpc_config(args.insertion_max_m)
    beam_config = build_beam_config()
    sim_config = ConfigurationSimulationConfig(
        require_planned_beam_feasible=False, evaluate_nonlinear_beam=True,
        maximum_control_steps=args.max_control_steps, stop_on_beam_violation=False, stop_on_qp_failure=False,
    )

    providers = {
        "ground_truth": ground_truth_provider(controller_pack),
        "learned_full": learned_provider(args.full_checkpoint, DEFAULT_INPUT_FEATURE_NAMES, controller_pack, base_frame),
        "learned_cheap": learned_provider(args.cheap_checkpoint, CHEAP_INPUT_FEATURE_NAMES, controller_pack, base_frame),
    }
    if args.only is not None:
        providers = {args.only: providers[args.only]}

    report = {
        "constraints_enabled": True,
        "magnet_exclusion_radius_qp_m": MAGNET_EXCLUSION_RADIUS_QP_M,
        "magnet_z_bounds_qp_m": list(MAGNET_Z_BOUNDS_QP_M),
        "tcp_workspace_xyz_min_qp_m": tcp_xyz_min.tolist(),
        "tcp_workspace_xyz_max_qp_m": tcp_xyz_max.tolist(),
        "contact_window_start_index": args.contact_window_start_index,
        "max_control_steps": args.max_control_steps,
    }
    for label, provider in providers.items():
        print(f"[offline_mpc_comparison_contact] precomputing {label} Jacobian schedule over {reference.sample_count} samples...")
        # This closed-loop test, like production, looks up a PRECOMPUTED
        # per-sample schedule during the control loop itself (passed as
        # reference_position_jacobians below) -- so the per-tick QP solve
        # time recorded inside run_delay_aware_closed_loop does NOT include
        # Jacobian inference cost. Timed here instead, per-sample, so the
        # "complete inference-plus-control runtime" reported below is
        # honest: ground_truth pays a real nonlinear solve per sample,
        # learned_full pays one beam solve (for its Tier-B features) plus
        # an MLP forward pass, learned_cheap pays only the MLP forward pass.
        _sched_t0 = time.perf_counter()
        J_schedule = precompute_reference_beam_jacobians(reference=reference, provider=provider, controller_pack=controller_pack)
        mean_jacobian_inference_s_per_sample = (time.perf_counter() - _sched_t0) / max(reference.sample_count, 1)

        controller = ExactQNZeroTaskNullspaceDelayAwareMPC(
            gamma=0.0, reference=reference, config=mpc_config, beam_config=beam_config,
            reference_position_jacobians=J_schedule, delay_samples=2, beta_d=1.0,
            magnet_exclusion=magnet_exclusion_kwargs, magnet_workspace=magnet_workspace_kwargs,
            magnet_exclusion_clearance=None, magnet_workspace_clearance=None,
            tcp_workspace=tcp_workspace_kwargs, magnetic_force_preference=None,
            dipole_alignment_preference=None, jacobian_adaptation=None,
        )
        print(f"[offline_mpc_comparison_contact] running {label} closed-loop simulation ({args.max_control_steps} steps, via solve_delay_aware)...")
        summary = run_delay_aware_closed_loop(
            controller=controller, controller_pack=controller_pack, reference=reference,
            dt=1.0 / CONTROL_HZ, max_control_steps=args.max_control_steps,
            joint_velocity_limit_rad_s=JOINT_VELOCITY_LIMIT_RAD_S, max_joint_step_rad=0.010,
            joint_acceleration_limit_rad_s2=JOINT_ACCELERATION_LIMIT_RAD_S2,
            insertion_rate_limit_m_s=0.002, track_contact=args.track_contact,
        )
        summary["mean_jacobian_inference_s_per_sample"] = mean_jacobian_inference_s_per_sample
        summary["mean_total_inference_plus_control_s_per_tick"] = (
            mean_jacobian_inference_s_per_sample + summary["mean_control_tick_wall_s"]
        )
        report[label] = summary
        print(f"[offline_mpc_comparison_contact] {label}: {json.dumps(summary, default=str)}")

    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"[offline_mpc_comparison_contact] wrote report to {args.output}")


if __name__ == "__main__":
    main()
