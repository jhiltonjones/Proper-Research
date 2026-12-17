"""Phase 3D: compare the nonlinear free-space simulator against measured
real-hardware closed-loop rectangle-tracking runs. For each named run,
reads tip_trajectory.csv (measured q1-q6, insertion_m, and the camera-
measured tip X/Y/Z, robot frame R), feeds the measured [q,insertion]
through NonlinearFreeSpacePlant.solve(), and compares the simulated tip
against the camera-measured tip, per-axis, tick by tick.

Run: python -m proper_research.learning.phase3a_sim.scripts.diag_hardware_vs_simulator
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3d_diag")

RUNS = {
    "rect13x19p5_insmax70mm": (
        "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T141140Z"
    ),
    "rect10x15_nullq_r700_2026-09-12": (
        "close_loop_logs/myrun/mpc_delay_aware_nullq_r700_accumC_20260921T094845Z"
    ),
}


def load_run(run_dir: str):
    rows = list(csv.DictReader(open(f"{run_dir}/tip_trajectory.csv")))
    summary = json.loads(Path(f"{run_dir}/summary.json").read_text())
    q = np.array([[float(r[f"q{j}"]) for j in range(1, 7)] for r in rows])
    L = np.array([float(r["insertion_m"]) for r in rows])
    measured_tip = np.array([[float(r["tip_x_m"]), float(r["tip_y_m"]), float(r["tip_z_m"])] for r in rows])
    desired = np.array([[float(r["des_x_m"]), float(r["des_y_m"]), float(r["des_z_m"])] for r in rows])
    return q, L, measured_tip, desired, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    report = {}
    fig, axes = plt.subplots(len(RUNS), 2, figsize=(14, 5.5 * len(RUNS)))
    if len(RUNS) == 1:
        axes = axes[None, :]

    for row_i, (name, run_dir) in enumerate(RUNS.items()):
        q, L, measured_tip, desired, summary = load_run(run_dir)
        n = q.shape[0]
        sim_tip = np.zeros((n, 3))
        solve_success = np.ones(n, dtype=bool)
        solve_nit = np.zeros(n, dtype=int)
        for i in range(n):
            state7 = np.concatenate([q[i], [L[i]]])
            with contextlib.redirect_stdout(buf):
                res = plant.solve(state7, commit=False, reuse_cache=False)
            sim_tip[i] = res.tip_r_m
            solve_success[i] = res.success
            solve_nit[i] = res.nit

        err_mm = (sim_tip - measured_tip) * 1000.0
        err_norm = np.linalg.norm(err_mm, axis=1)
        hw_tracking_err_mm = np.linalg.norm((measured_tip - desired) * 1000.0, axis=1)

        report[name] = {
            "run_dir": run_dir,
            "n_ticks": n,
            "insertion_range_mm": [float(L.min() * 1000), float(L.max() * 1000)],
            "measured_lateral_Y_range_mm": float((measured_tip[:, 1].max() - measured_tip[:, 1].min()) * 1000),
            "measured_hardware_tracking_error_mm": {
                "final": float(hw_tracking_err_mm[-1]), "max": float(hw_tracking_err_mm.max()),
                "mean": float(hw_tracking_err_mm.mean()),
            },
            "sim_vs_measured_error_mm": {
                "max_norm": float(err_norm.max()), "mean_norm": float(err_norm.mean()),
                "first_tick": float(err_norm[0]), "last_tick": float(err_norm[-1]),
                "max_abs_per_axis_xyz": [float(np.abs(err_mm[:, a]).max()) for a in range(3)],
                "argmax_tick": int(err_norm.argmax()),
                "insertion_mm_at_argmax": float(L[int(err_norm.argmax())] * 1000),
            },
            "all_solver_success": bool(np.all(solve_success)),
            "solver_nit_range": [int(solve_nit.min()), int(solve_nit.max())],
            "stop_reason": summary.get("stop_reason"),
            "final_error_mm_reported": summary.get("final_error_mm"),
        }

        t = np.arange(n)
        ax = axes[row_i, 0]
        ax.plot(t, measured_tip[:, 0] * 1000, color="black", lw=1.5, label="measured X")
        ax.plot(t, sim_tip[:, 0] * 1000, color="tab:blue", lw=1, ls="--", label="sim X")
        ax.plot(t, measured_tip[:, 1] * 1000, color="dimgray", lw=1.5, label="measured Y")
        ax.plot(t, sim_tip[:, 1] * 1000, color="tab:red", lw=1, ls="--", label="sim Y")
        ax.set_xlabel("tick"); ax.set_ylabel("position (mm)")
        ax.set_title(f"{name}: measured vs simulated tip X/Y")
        ax.legend(fontsize=7, loc="best")

        ax = axes[row_i, 1]
        ax.plot(t, err_mm[:, 0], label="err X")
        ax.plot(t, err_mm[:, 1], label="err Y")
        ax.plot(t, err_mm[:, 2], label="err Z")
        ax.plot(t, L * 1000 - L[0] * 1000, color="gray", ls=":", label="insertion - insertion[0] (mm)")
        ax.set_xlabel("tick"); ax.set_ylabel("sim - measured (mm)")
        ax.set_title(f"{name}: sim-vs-measured error, per axis, vs insertion depth")
        ax.legend(fontsize=7, loc="best")

    fig.suptitle(
        "Phase 3D: feeding real hardware's measured joints/insertion through the nonlinear\n"
        "simulator and comparing against the camera-measured beam tip",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "hardware_vs_simulator.png", dpi=140)

    (OUT_DIR / "hardware_vs_simulator_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
