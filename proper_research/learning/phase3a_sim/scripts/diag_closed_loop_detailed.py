"""Phase 3B steps 5-6: detailed closed-loop diagnostic re-run of the
UNMODIFIED Phase 3A baseline (same env, same controller, nothing
changed) with full per-tick instrumentation: commanded vs physical
joint configs, magnet XYZ, linearized (controller-predicted) vs
nonlinear (plant) TCP positions, geometric margins, QP solver status,
and a task/nullspace cost decomposition, so the TCP-workspace-violation
(step 5) and posture-drift-onset (step 6) findings are backed by
per-tick evidence rather than aggregate numbers alone.

Run: python -m proper_research.learning.phase3a_sim.scripts.diag_closed_loop_detailed
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv

OUT_DIR = Path("proper_research/learning/runs/phase3b_diag")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env = FreeSpaceMPCEnv()
        obs = env.reset(seed=0)

    n_ticks = env.reference.sample_count - 1
    rows = []
    first_negative_tcp_tick = None
    for k in range(n_ticks):
        with contextlib.redirect_stdout(buf):
            ctrl_obs_pre = env._measure_and_observe()[1]
            pred = env.analytical_default_action(ctrl_obs_pre)
            step = env.step(pred.command)

        obs2 = step.observation
        q_cmd_accum = ctrl_obs_pre.q_cmd  # commanded accumulator value THIS tick, pre-step
        q_phys = ctrl_obs_pre.z_meas[:6]  # delayed physical read THIS tick
        q_ref = env.reference.state[ctrl_obs_pre.control_index, :6]
        tcp_margin = obs2.constraint_margins["tcp_workspace_m"]
        joint_margin = obs2.constraint_margins["joint_insertion_box_m_rad"]
        lin_tip = pred.predicted_beam_positions_m[0]
        nonlin_tip = obs2.measured_tip_r_m
        row = {
            "tick": k, "control_index": ctrl_obs_pre.control_index,
            "q_cmd_accum_deg": np.degrees(q_cmd_accum).tolist(),
            "q_phys_deg": np.degrees(q_phys).tolist(),
            "q_ref_deg": np.degrees(q_ref).tolist(),
            "max_abs_q_dev_deg": float(np.degrees(np.max(np.abs(q_phys - q_ref)))),
            "magnet_pos_r_m": env._last_solve.magnet_pos_r_m.tolist(),
            "tcp_margin_m": float(tcp_margin),
            "joint_insertion_margin": float(joint_margin),
            "linearized_tip_r_m_stage0": lin_tip.tolist(),
            "nonlinear_tip_r_m": nonlin_tip.tolist(),
            "lin_vs_nonlin_tip_err_mm": float(np.linalg.norm(lin_tip - nonlin_tip) * 1000),
            "mpc_success": bool(pred.success), "mpc_status": str(pred.raw_step.status),
            "mpc_solve_time_ms": float(pred.solve_time_s * 1000),
            "command_norm": float(np.linalg.norm(pred.command[:6])),
            "solver_success": bool(step.info["solver_success"]),
        }
        rows.append(row)
        if tcp_margin < 0 and first_negative_tcp_tick is None:
            first_negative_tcp_tick = k
        if step.terminated or step.truncated:
            break

    print(f"[closed_loop_detailed] first_negative_tcp_tick = {first_negative_tcp_tick}")
    first_drift_tick = next((r["tick"] for r in rows if r["max_abs_q_dev_deg"] > 1.0), None)
    print(f"[closed_loop_detailed] first tick with max|q_dev|>1deg = {first_drift_tick}")

    # Preceding-horizon context around the TCP-violation tick
    context_ticks = []
    if first_negative_tcp_tick is not None:
        lo = max(0, first_negative_tcp_tick - 15)
        context_ticks = [r for r in rows if lo <= r["tick"] <= first_negative_tcp_tick]

    summary = {
        "n_ticks_run": len(rows),
        "first_negative_tcp_tick": first_negative_tcp_tick,
        "first_drift_onset_tick (max|q_dev|>1deg)": first_drift_tick,
        "min_tcp_margin": min(r["tcp_margin_m"] for r in rows),
        "min_tcp_margin_tick": int(np.argmin([r["tcp_margin_m"] for r in rows])),
        "all_mpc_success": all(r["mpc_success"] for r in rows),
        "all_solver_success": all(r["solver_success"] for r in rows),
        "max_lin_vs_nonlin_tip_err_mm": max(r["lin_vs_nonlin_tip_err_mm"] for r in rows),
        "velocity_clipping_ever_active": "see note below",
        "note_velocity_vs_geometric": (
            "Velocity/acceleration clipping (ActuatorLimits.clip_velocity, state.py) bounds u_k's MAGNITUDE "
            "per tick and is ALWAYS active/enforced in env.step(). It does NOT bound where the TCP/magnet ends "
            "UP geometrically over many ticks -- that would require a geometric (position) constraint, which "
            "(per step 4) is NOT configured in either the real controller or this simulation's QP. These are "
            "two independent mechanisms; the former being active does not imply the latter is."
        ),
        "context_around_first_tcp_violation": context_ticks,
    }
    print("[closed_loop_detailed] SUMMARY:", json.dumps(
        {k: v for k, v in summary.items() if k != "context_around_first_tcp_violation"}, indent=1))
    (OUT_DIR / "closed_loop_detailed_report.json").write_text(json.dumps(summary, indent=1))
    (OUT_DIR / "closed_loop_detailed_all_ticks.json").write_text(json.dumps(rows, indent=1))
    print(f"[closed_loop_detailed] DONE -> {OUT_DIR / 'closed_loop_detailed_report.json'}")


if __name__ == "__main__":
    main()
