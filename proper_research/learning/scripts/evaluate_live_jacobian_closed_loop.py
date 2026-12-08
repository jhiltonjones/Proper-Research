"""CLI: LIVE (not precomputed-schedule) learned-Jacobian closed-loop test
through the real delay-aware MPC path -- the second half of the explicit
audit directive (2026-12-07): "First compare the resulting precomputed
schedules... Then separately test live learned-Jacobian evaluation
through the real delay-aware MPC path, preserving consistent nominal
prediction anchors and all constraints. Measure actual complete tick
latency, percentile/max latency and deadline misses. Log contact forces,
nonlinear constraint margins and fallback behavior independently for
each controller."

Reuses ``offline_mpc_comparison_contact.py``'s setup UNCHANGED (same
controller_pack/reference/constraint-schedule construction, same
``ExactQNZeroTaskNullspaceDelayAwareMPC``, same production constraint
values -- "preserving consistent nominal prediction anchors and all
constraints" means not re-deriving any of that here) but replaces its
SCHEDULE-based per-tick lookup with a genuinely LIVE one:
``ExactQNZeroTaskNullspaceDelayAwareMPC.solve_delay_aware`` reads its
Jacobian by indexing the plain array attribute
``self.reference_position_jacobians[idx_meas]`` (confirmed in
``delay_aware_mpc.py``); this script overwrites that array's CURRENT
and all FUTURE entries with a freshly-evaluated Jacobian at the plant's
ACTUAL state every tick, before the controller reads any of them --
i.e. whatever delay-compensated index the controller looks up this
tick, it gets the live-state evaluation, not the reference's nominal
schedule value. This is a deliberate simplification of the delay-
compensated multi-step LOOKAHEAD the production schedule otherwise
encodes a few steps into the future (this script does not reimplement
that lookahead for the live case) -- flagged explicitly here and in the
written-up results, not presented as an exact reproduction.

Per-tick latency now genuinely includes inference (unlike the schedule-
based test, where inference was amortized offline and only the QP-solve
time was on the critical path) -- this is the number "actual complete
tick latency" asks for.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.scripts.offline_mpc_comparison_contact import (
    MAGNET_EXCLUSION_RADIUS_QP_M,
    MAGNET_Z_BOUNDS_QP_M,
    TCP_WORKSPACE_ROBUST_MARGIN_M,
    TCP_WORKSPACE_XYZ_MAX_POSTHOC_M,
    TCP_WORKSPACE_XYZ_MIN_POSTHOC_M,
    build_beam_config,
    build_magnet_exclusion_schedule,
    build_mpc_config,
    build_tcp_workspace_schedule,
    ground_truth_provider,
    learned_provider,
    _slice_reference,
)
from proper_research.controllers.mpc_delay_aware.exact_qn_zero_mpc import (
    ExactQNZeroTaskNullspaceDelayAwareMPC,
)
from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    DEFAULT_INPUT_FEATURE_NAMES,
    BeamBaseFrame,
)
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.simulation.simulations.initial_conditions import make_initial_poses
from proper_research.simulation.simulations.simulate_time_parameterized_configuration_mpc import (
    load_configuration_reference,
)

CONTROL_HZ = 10.0
DT = 1.0 / CONTROL_HZ
JOINT_VELOCITY_LIMIT_RAD_S = 0.10
JOINT_ACCELERATION_LIMIT_RAD_S2 = 0.40


def run_live_jacobian_closed_loop(
    *, controller, controller_pack, reference, provider, max_control_steps: int, track_contact: bool,
) -> dict:
    from proper_research.controllers.mpc_delay_aware.online_adapter import DelayAwareOfflineControllerAdapter
    from proper_research.hardware.online.controller_adapters import OfflineControllerConfig
    from proper_research.hardware.online.messages import StateEstimate

    adapter = DelayAwareOfflineControllerAdapter(
        controller=controller, reference=reference,
        joint_velocity_limit_rad_s=JOINT_VELOCITY_LIMIT_RAD_S, max_joint_step_rad=0.010,
        config=OfflineControllerConfig(progress_mode="counter", terminal_hold_steps=15),
    )
    plant_adapter = controller_pack["plant_joint_adapter"]
    plant_model = controller_pack["plant_model_owned"]

    q = np.asarray(reference.state[0, :6], dtype=float).copy()
    L = float(reference.state[0, 6])
    joint_err_deg, insertion_err_mm, beam_err_mm = [], [], []
    velocity_ratio, acceleration_ratio = [], []
    gap_min_m_trace, contact_force_max_n_trace = [], []
    inference_wall_s, qp_wall_s, total_tick_wall_s = [], [], []
    magnet_exclusion_margin_m_trace, magnet_workspace_z_margin_m_trace = [], []
    fallback_triggered_trace = []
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

        # -- LIVE Jacobian evaluation at the plant's ACTUAL current state
        # (not the reference's nominal state at this time index) --
        inf_t0 = time.perf_counter()
        J_live_r = provider(state7)  # robot-("R")-frame rows, matching ground_truth_provider's own convention
        inference_wall_s.append(time.perf_counter() - inf_t0)
        # Overwrite the controller's schedule array from this tick forward
        # (see module docstring) so solve_delay_aware's internal index
        # lookup -- whatever it resolves to -- reads the live value.
        controller.reference_position_jacobians[k:] = J_live_r

        T_magnet_r = plant_adapter.magnet_transform(state7)
        magnet_pos_r = T_magnet_r[:3, 3]
        magnet_exclusion_margin_m_trace.append(
            float(MAGNET_EXCLUSION_RADIUS_QP_M - np.linalg.norm(magnet_pos_r[:2]))
        )
        magnet_workspace_z_margin_m_trace.append(
            float(min(magnet_pos_r[2] - MAGNET_Z_BOUNDS_QP_M[0], MAGNET_Z_BOUNDS_QP_M[1] - magnet_pos_r[2]))
        )

        estimate = StateEstimate(
            t_monotonic=k * DT, x_meas=np.zeros(6), tip_position_m=tip_pos,
            tip_tangent=np.array([1.0, 0.0, 0.0]), insertion_length_m=L, robot_joints=q,
        )
        qp_t0 = time.perf_counter()
        result = adapter(estimate, DT)
        qp_wall_s.append(time.perf_counter() - qp_t0)
        total_tick_wall_s.append(inference_wall_s[-1] + qp_wall_s[-1])

        n_infeasible += int(result.infeasible)
        fallback_triggered_trace.append(bool(result.infeasible))  # OfflineControllerConfig default zero_command_on_failure=True
        command = np.asarray(result.u0, dtype=float).reshape(7)

        ref_idx = min(k, int(reference.sample_count) - 1)
        q_ref = np.asarray(reference.state[ref_idx, :6], dtype=float)
        L_ref = float(reference.state[ref_idx, 6])
        p_ref = np.asarray(reference.desired_position_m[ref_idx], dtype=float)
        joint_err_deg.append(float(np.max(np.abs(q - q_ref))) * 180.0 / np.pi)
        insertion_err_mm.append(abs(L - L_ref) * 1.0e3)
        beam_err_mm.append(float(np.linalg.norm(tip_pos - p_ref)) * 1.0e3)

        qd = np.clip(command[:6], -JOINT_VELOCITY_LIMIT_RAD_S, JOINT_VELOCITY_LIMIT_RAD_S)
        velocity_ratio.append(float(np.max(np.abs(qd))) / JOINT_VELOCITY_LIMIT_RAD_S)
        acceleration_ratio.append(float(np.max(np.abs((qd - prev_qd) / DT))) / JOINT_ACCELERATION_LIMIT_RAD_S2)
        prev_qd = qd

        q = q + np.clip(qd * DT, -0.010, 0.010)
        L = float(np.clip(L + command[6] * DT, 0.005, 0.20))

    total_arr = np.asarray(total_tick_wall_s)
    return {
        "n_control_steps": max_control_steps,
        "n_infeasible_ticks": n_infeasible,
        "n_fallback_triggered_ticks": int(sum(fallback_triggered_trace)),
        "mean_beam_position_error_mm": float(np.mean(beam_err_mm)),
        "max_beam_position_error_mm": float(np.max(beam_err_mm)),
        "final_beam_position_error_mm": beam_err_mm[-1],
        "mean_absolute_joint_error_deg": float(np.mean(joint_err_deg)),
        "maximum_velocity_limit_ratio": float(np.max(velocity_ratio)),
        "maximum_acceleration_limit_ratio": float(np.max(acceleration_ratio)),
        "latency_s": {
            "mean_inference": float(np.mean(inference_wall_s)),
            "mean_qp_solve": float(np.mean(qp_wall_s)),
            "mean_total_tick": float(np.mean(total_arr)),
            "p50_total_tick": float(np.percentile(total_arr, 50)),
            "p90_total_tick": float(np.percentile(total_arr, 90)),
            "p99_total_tick": float(np.percentile(total_arr, 99)),
            "max_total_tick": float(np.max(total_arr)),
            "n_deadline_misses": int(np.sum(total_arr > DT)),
            "deadline_s": DT,
        },
        "constraint_margins_m": {
            "magnet_exclusion_radial_margin": {
                "mean": float(np.mean(magnet_exclusion_margin_m_trace)),
                "min": float(np.min(magnet_exclusion_margin_m_trace)),
            },
            "magnet_workspace_z_margin": {
                "mean": float(np.mean(magnet_workspace_z_margin_m_trace)),
                "min": float(np.min(magnet_workspace_z_margin_m_trace)),
            },
            "tcp_workspace_margin": "not computed -- requires separate TCP-frame kinematics (urik.corrected_dh_from_config + flange offset); magnet_exclusion and magnet_workspace margins reported instead, both hard QP constraints in this run",
        },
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
    parser.add_argument("--contact-window-start-index", type=int, default=0)
    parser.add_argument("--track-contact", action="store_true")
    parser.add_argument("--only", choices=["ground_truth", "learned_full", "learned_cheap"], default=None,
                         help="Run only this provider in THIS process (process isolation; see offline_mpc_comparison_contact.py's own note on state leakage).")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pivot_point, start_point, L0, _legacy_dt = make_initial_poses()
    exp_cfg, bundle, controller_pack, _out, _lc, _lr, _prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=True,
        initial_poses=(pivot_point, start_point, L0, DT),
    )
    base_frame = BeamBaseFrame.from_model(controller_pack["plant_model_owned"])
    reference = load_configuration_reference(args.plan_dir, require_planned_beam_feasible=False)
    if args.contact_window_start_index > 0:
        end_index = args.contact_window_start_index + args.max_control_steps + 20
        reference = _slice_reference(reference, args.contact_window_start_index, end_index)
    print(f"[evaluate_live_jacobian_closed_loop] reference window: {reference.sample_count} samples")

    mag_jacobians, mag_positions = build_magnet_exclusion_schedule(reference)
    tcp_jacobians, tcp_positions = build_tcp_workspace_schedule(reference)
    tcp_xyz_min = np.asarray(TCP_WORKSPACE_XYZ_MIN_POSTHOC_M) + TCP_WORKSPACE_ROBUST_MARGIN_M
    tcp_xyz_max = np.asarray(TCP_WORKSPACE_XYZ_MAX_POSTHOC_M) - TCP_WORKSPACE_ROBUST_MARGIN_M
    from proper_research.rig_calibration import BEAM_BASE_XYZ_M
    magnet_exclusion_kwargs = dict(
        position_jacobians=mag_jacobians, nominal_positions_m=mag_positions,
        lumen_C_m=np.asarray(BEAM_BASE_XYZ_M, dtype=float).reshape(1, 3), radius_m=MAGNET_EXCLUSION_RADIUS_QP_M,
    )
    magnet_workspace_kwargs = dict(
        position_jacobians=mag_jacobians, nominal_positions_m=mag_positions,
        z_min_m=MAGNET_Z_BOUNDS_QP_M[0], z_max_m=MAGNET_Z_BOUNDS_QP_M[1],
    )
    tcp_workspace_kwargs = dict(
        position_jacobians=tcp_jacobians, nominal_positions_m=tcp_positions,
        xyz_min=tcp_xyz_min, xyz_max=tcp_xyz_max,
    )
    mpc_config = build_mpc_config(args.insertion_max_m)
    beam_config = build_beam_config()

    providers = {
        "ground_truth": ground_truth_provider(controller_pack),
        "learned_full": learned_provider(args.full_checkpoint, DEFAULT_INPUT_FEATURE_NAMES, controller_pack, base_frame),
        "learned_cheap": learned_provider(args.cheap_checkpoint, CHEAP_INPUT_FEATURE_NAMES, controller_pack, base_frame),
    }
    if args.only is not None:
        providers = {args.only: providers[args.only]}

    report = {"contact_window_start_index": args.contact_window_start_index, "max_control_steps": args.max_control_steps}
    for label, provider in providers.items():
        # Seed reference_position_jacobians (array-shape requirement at
        # construction only) with ONE provider call at the initial state,
        # broadcast -- NOT a full per-sample schedule precompute (that
        # would reintroduce exactly the offline cost this test exists to
        # avoid measuring). Tick k=0's own live overwrite
        # (``reference_position_jacobians[0:] = J_live``) immediately
        # replaces the ENTIRE array before any QP solve reads it, so
        # this seed value is never actually used by the controller.
        seed_J = np.broadcast_to(provider(reference.state[0, :7]), (reference.sample_count, 3, 7)).copy()
        controller = ExactQNZeroTaskNullspaceDelayAwareMPC(
            gamma=0.0, reference=reference, config=mpc_config, beam_config=beam_config,
            reference_position_jacobians=seed_J, delay_samples=2, beta_d=1.0,
            magnet_exclusion=magnet_exclusion_kwargs, magnet_workspace=magnet_workspace_kwargs,
            magnet_exclusion_clearance=None, magnet_workspace_clearance=None,
            tcp_workspace=tcp_workspace_kwargs, magnetic_force_preference=None,
            dipole_alignment_preference=None, jacobian_adaptation=None,
        )
        print(f"[evaluate_live_jacobian_closed_loop] running {label} LIVE closed-loop ({args.max_control_steps} steps)...")
        summary = run_live_jacobian_closed_loop(
            controller=controller, controller_pack=controller_pack, reference=reference, provider=provider,
            max_control_steps=args.max_control_steps, track_contact=args.track_contact,
        )
        report[label] = summary
        print(f"[evaluate_live_jacobian_closed_loop] {label}: {json.dumps(summary, default=str)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"[evaluate_live_jacobian_closed_loop] wrote {args.output}")


if __name__ == "__main__":
    main()
