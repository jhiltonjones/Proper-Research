"""Phase 3C step 7: matched closed-loop analytical-MPC baseline against the
FRESH, validated reference built in step 6 (not the historical plan). Same
gamma=0 controller/config/delay model as Phase 3A/3B (zero production
changes) -- only the reference plan directory differs.

Run: python -m proper_research.learning.phase3a_sim.scripts.run_mpc_baseline_phase3c <plan_dir>
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim import analytical_predictor
from proper_research.learning.phase3a_sim.analytical_predictor import (
    build_controller, build_jacobian_schedule, load_reference,
)
from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS

OUT_DIR = Path("proper_research/learning/runs/phase3c_diag")


def main(plan_dir: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = str(OUT_DIR / "fresh_reference_schedule_nocontact.npy")
    buf = io.StringIO()
    # FreeSpaceMPCEnv.__init__ always builds its schedule with
    # analytical_predictor.DEFAULT_SCHEDULE_CACHE (a hardcoded, Phase 3A/3B
    # production path) regardless of which plan_dir is passed -- redirect it
    # here, for this process only, so a DIFFERENT reference's schedule is
    # never read from (or written to) that production cache file.
    original_cache = analytical_predictor.DEFAULT_SCHEDULE_CACHE
    analytical_predictor.DEFAULT_SCHEDULE_CACHE = cache_path
    try:
        with contextlib.redirect_stdout(buf):
            ref = load_reference(plan_dir)
            schedule = build_jacobian_schedule(plan_dir, cache_path)
            env = FreeSpaceMPCEnv(plan_dir=plan_dir)
            env.reset(seed=0)
    finally:
        analytical_predictor.DEFAULT_SCHEDULE_CACHE = original_cache

    n = ref.sample_count
    tip_err_mm = np.zeros(n)
    max_q_dev_deg = np.zeros(n)
    tcp_margin = np.zeros(n)
    joint_margin = np.zeros(n)
    solver_success = np.ones(n, dtype=bool)
    termination_reason = "none"
    k_final = n

    q0 = ref.state[0, :6].copy()
    for k in range(n):
        with contextlib.redirect_stdout(buf):
            pred = env.analytical_default_action()
            step = env.step(pred.command)
        obs = step.observation
        tip_err_mm[k] = float(np.linalg.norm(obs.measured_tip_r_m - ref.desired_position_m[min(k + 1, n - 1)]) * 1000)
        max_q_dev_deg[k] = float(np.max(np.abs(np.degrees(env.accumulator.q_phys() - q0))))
        tcp_margin[k] = float(obs.constraint_margins["tcp_workspace_m"])
        joint_margin[k] = float(obs.constraint_margins["joint_insertion_box_m_rad"])
        solver_success[k] = bool(step.info.get("mpc_success", True))
        if step.terminated or step.truncated:
            k_final = k + 1
            termination_reason = step.info.get("termination_reason", "none")
            break

    np.savez(
        OUT_DIR / "fresh_reference_mpc_baseline_arrays.npz",
        tip_err_mm=tip_err_mm, max_q_dev_deg=max_q_dev_deg,
        tcp_margin=tcp_margin, joint_margin=joint_margin, k_final=k_final,
    )
    valid = slice(0, k_final)
    report = {
        "plan_dir": plan_dir,
        "n_reference_samples": n,
        "completed_ticks": k_final,
        "completion_fraction": k_final / n,
        "termination_reason": termination_reason,
        "tracking_rmse_mm": float(np.sqrt(np.mean(tip_err_mm[valid] ** 2))),
        "tracking_mean_mm": float(np.mean(tip_err_mm[valid])),
        "tracking_max_mm": float(np.max(tip_err_mm[valid])),
        "tracking_final_mm": float(tip_err_mm[k_final - 1]),
        "max_joint_posture_dev_deg": float(np.max(max_q_dev_deg[valid])),
        "min_tcp_margin_m": float(np.min(tcp_margin[valid])),
        "min_joint_insertion_margin": float(np.min(joint_margin[valid])),
        "all_solver_success": bool(np.all(solver_success[valid])),
    }
    (OUT_DIR / "fresh_reference_mpc_baseline_report.json").write_text(json.dumps(report, indent=1))
    print("[fresh_reference_baseline]", json.dumps(report, indent=1))


if __name__ == "__main__":
    plan_dir = sys.argv[1] if len(sys.argv) > 1 else None
    if plan_dir is None:
        raise SystemExit("usage: run_mpc_baseline_phase3c.py <plan_dir>")
    main(plan_dir)
