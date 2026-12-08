"""CLI: offline, simulation-only closed-loop comparison INSIDE the real MPC.

Drives the EXACT deployed controller class
(``ExactQNZeroTaskNullspaceDelayAwareMPC``, the class
``run_mpc_delay_aware_vessel.py`` actually constructs -- confirmed by
reading its inheritance chain: ``BeamOutputTrackingMPC`` ->
``DelayAwareBeamOutputTrackingMPC`` -> ``StagewiseTaskNullspaceDelayAwareMPC``
-> ``ExactQNZeroTaskNullspaceDelayAwareMPC``) against the genuine
nonlinear beam plant via this project's own offline harness
(``simulate_time_parameterized_beam_output_mpc``), with no hardware, no
process-isolated worker (unneeded for an offline simulation -- that
exists only for real-time safety on hardware), and no mocked/approximate
plant (unlike ``continuous_mocked_execution_test.py``, which explicitly
documents using a fake "perfect tracking" plant instead of real beam
physics).

**Preserved** from the real deployed no-contact run (read from its own
``controller_metadata.json``): horizon (N=15), delay_samples=2, beta_d=1.0,
gamma=0.0 (exact Q_N=0), state/input error scales, input tracking/
increment weights, sample period (dt=0.1s from CONTROL_HZ=10),
velocity/acceleration limits, the real reference trajectory
(``plans/vessel_NEW_2026-11-24_nocontact_checkpointed_trunc_matched103``).

**NOT preserved (explicit, not silent)**: the magnet-exclusion and
TCP-workspace QP constraints (``magnet_exclusion``/``tcp_workspace``
constructor args, left ``None``/disabled here). This is a real scope
narrowing, not an oversight -- these are optional safety terms the real
controller adds on top of the core delay-aware tracking QP; the
comparison below isolates exactly ONE variable (the Jacobian source) on
top of that core QP, which is what this task is actually asking to
evaluate. Re-adding them is a documented follow-up, not required for
this comparison's conclusion to be meaningful.

Compares three Jacobian sources, each precomputed along the reference
path exactly as the real deployed ``--jacobian-source schedule`` default
does (one array, built once, looked up per step -- see
``benchmark_runtime.py``'s module docstring for why this is NOT N times
more expensive at runtime):

  ground_truth  -- the nonlinear solver's own sensitivity (this task's label)
  learned_full  -- the full-feature (224-dim) learned surrogate
  learned_cheap -- the cheap-input (61-dim, zero-beam-solve) surrogate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.controllers.mpc_delay_aware.exact_qn_zero_mpc import (
    ExactQNZeroTaskNullspaceDelayAwareMPC,
)
from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    DEFAULT_INPUT_FEATURE_NAMES,
    BeamBaseFrame,
    assemble_input_vector,
    expand_scale_vector,
    extract_features,
)
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.planning.vessel_context import build_vessel_planning_context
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


def build_mpc_config(insertion_max_m: float) -> ConfigurationMPCConfig:
    dt = 1.0 / CONTROL_HZ
    insertion_rate_limit_m_s = 0.002  # from a real logged run's controller_metadata.json
    accel = [JOINT_ACCELERATION_LIMIT_RAD_S2] * 6 + [10.0 * insertion_rate_limit_m_s]
    return ConfigurationMPCConfig(
        sample_period_s=dt,
        prediction_horizon=15,
        state_min=tuple([-2.0 * np.pi] * 6 + [0.0]),
        state_max=tuple([2.0 * np.pi] * 6 + [insertion_max_m]),
        velocity_limit=tuple([JOINT_VELOCITY_LIMIT_RAD_S] * 6 + [insertion_rate_limit_m_s]),
        acceleration_limit=tuple(accel),
        input_tracking_weight=7.0,
        input_increment_weight=0.001,
        input_increment_scale=tuple(dt * a for a in accel),
    )


def build_beam_config() -> BeamOutputMPCConfig:
    return BeamOutputMPCConfig(
        position_error_scale_m=(0.5e-3, 0.5e-3, 0.5e-3),
        position_tracking_weight=1.0,
        use_dare_terminal_cost=False,
        directional_damping=0.0,
        wall_avoidance_gain=0.0,
    )


def ground_truth_provider(controller_pack):
    adapter = controller_pack["plant_joint_adapter"]

    def provider(state):
        return adapter.continuous_output_jacobian(state)

    return provider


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
        # Predicted Jacobian is in the BEAM-BASE frame (rows); rotate rows
        # back to the robot-base "R" frame the MPC/QP machinery expects
        # (R_r_to_base is orthogonal, so its transpose is its inverse).
        J_r = base_frame.R_r_to_base @ J_base
        return J_r

    return provider


def run_delay_aware_closed_loop(
    *, controller, controller_pack, reference, dt: float, max_control_steps: int,
    joint_velocity_limit_rad_s: float, max_joint_step_rad: float,
    joint_acceleration_limit_rad_s2: float, insertion_rate_limit_m_s: float,
) -> dict:
    """Drive `controller.solve_delay_aware(...)` directly through
    `DelayAwareOfflineControllerAdapter` -- the SAME accumulator-seam
    adapter class the real vessel hardware runner's offline/online path
    uses (`online_adapter.py` / `process_isolated_adapter.py`), rather
    than `simulate_time_parameterized_beam_output_mpc`'s generic
    `controller.solve(...)` dispatch.

    Root-cause note (2026-12-04, found while building the CONTACT-phase
    equivalent of this script): `ExactQNZeroTaskNullspaceDelayAwareMPC`
    and its parents only ever override `solve_delay_aware`, never the
    generic `solve()` that `simulate_time_parameterized_beam_output_mpc`
    calls -- so that harness silently fell back to the UNRELATED base
    `BeamOutputTrackingMPC.solve()` method (different constraint-bound
    builder, no delay compensation, no Q_N=0 task-nullspace term) for
    EVERY run of this script too, not just the contact-phase one. This
    script's own constraints are disabled (magnet_exclusion/tcp_workspace
    all None), so `self.A`'s row count never mismatched the generic
    bound-builder's output here -- it never crashed OSQP the way the
    contact-phase script did -- but the delay compensation and Q_N=0
    projector logic were STILL silently bypassed for every prior run of
    this script, including the one whose results were already reported.
    This function replaces that harness call entirely; no shared
    production file was changed."""
    from proper_research.controllers.mpc_delay_aware.online_adapter import DelayAwareOfflineControllerAdapter
    from proper_research.hardware.online.controller_adapters import OfflineControllerConfig
    from proper_research.hardware.online.messages import StateEstimate

    adapter = DelayAwareOfflineControllerAdapter(
        controller=controller, reference=reference,
        joint_velocity_limit_rad_s=joint_velocity_limit_rad_s, max_joint_step_rad=max_joint_step_rad,
        config=OfflineControllerConfig(progress_mode="counter", terminal_hold_steps=15),
    )
    plant_adapter = controller_pack["plant_joint_adapter"]

    q = np.asarray(reference.state[0, :6], dtype=float).copy()
    L = float(reference.state[0, 6])
    joint_err_deg, insertion_err_mm, beam_err_mm = [], [], []
    velocity_ratio, acceleration_ratio = [], []
    n_infeasible = 0
    prev_qd = np.zeros(6, dtype=float)
    for k in range(max_control_steps):
        state7 = np.concatenate([q, [L]])
        tip_pos = np.asarray(plant_adapter.forward_output(state7, commit=True), dtype=float).reshape(3)
        estimate = StateEstimate(
            t_monotonic=k * dt, x_meas=np.zeros(6), tip_position_m=tip_pos,
            tip_tangent=np.array([1.0, 0.0, 0.0]), insertion_length_m=L, robot_joints=q,
        )
        result = adapter(estimate, dt)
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", default="plans/vessel_NEW_2026-11-24_nocontact_checkpointed_trunc_matched103/time_parameterized_configuration_path")
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--full-checkpoint", type=Path, required=True)
    parser.add_argument("--cheap-checkpoint", type=Path, required=True)
    parser.add_argument("--max-control-steps", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # build_vessel_planning_context's own default initial_poses()[-1]=0.01s is
    # the LEGACY MPCControllerTipXY's internal stage dt (controller_pack
    # ["controller"]), NOT the beam physics solve used by our Jacobian
    # providers below (plant_joint_adapter.forward_output/
    # continuous_output_jacobian don't take dt at all) -- but the offline
    # harness (simulate_time_parameterized_beam_output_mpc) still validates
    # that legacy controller's .dt against reference.sample_period_s (0.1s,
    # from CONTROL_HZ=10) even though a different controller is passed in
    # explicitly below. Overriding dt only (pose/L0 unchanged) satisfies that
    # check without touching plant physics.
    pivot_point, start_point, L0, _legacy_dt = make_initial_poses()
    exp_cfg, bundle, controller_pack, _out, _lc, _lr, _prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=False,
        initial_poses=(pivot_point, start_point, L0, 1.0 / CONTROL_HZ),
    )
    base_frame = BeamBaseFrame.from_model(controller_pack["plant_model_owned"])
    reference = load_configuration_reference(args.plan_dir, require_planned_beam_feasible=False)
    print(f"[offline_mpc_comparison] loaded reference: {reference.sample_count} samples")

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

    report = {}
    for label, provider in providers.items():
        print(f"[offline_mpc_comparison] precomputing {label} Jacobian schedule over {reference.sample_count} samples...")
        J_schedule = precompute_reference_beam_jacobians(reference=reference, provider=provider, controller_pack=controller_pack)

        controller = ExactQNZeroTaskNullspaceDelayAwareMPC(
            gamma=0.0, reference=reference, config=mpc_config, beam_config=beam_config,
            reference_position_jacobians=J_schedule, delay_samples=2, beta_d=1.0,
            magnet_exclusion=None, magnet_workspace=None, magnet_exclusion_clearance=None,
            magnet_workspace_clearance=None, tcp_workspace=None, magnetic_force_preference=None,
            dipole_alignment_preference=None, jacobian_adaptation=None,
        )
        print(f"[offline_mpc_comparison] running {label} closed-loop simulation ({args.max_control_steps} steps, via solve_delay_aware)...")
        summary = run_delay_aware_closed_loop(
            controller=controller, controller_pack=controller_pack, reference=reference,
            dt=1.0 / CONTROL_HZ, max_control_steps=args.max_control_steps,
            joint_velocity_limit_rad_s=JOINT_VELOCITY_LIMIT_RAD_S, max_joint_step_rad=0.010,
            joint_acceleration_limit_rad_s2=JOINT_ACCELERATION_LIMIT_RAD_S2,
            insertion_rate_limit_m_s=0.002,
        )
        report[label] = summary
        print(f"[offline_mpc_comparison] {label}: {json.dumps(summary, default=str)}")

    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"[offline_mpc_comparison] wrote report to {args.output}")


if __name__ == "__main__":
    main()
