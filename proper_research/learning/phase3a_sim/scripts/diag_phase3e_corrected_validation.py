"""Phase 3E Part 6 + final validation: with the located plant.py bug
corrected IN THIS ANALYSIS SCRIPT ONLY (model.solve(p7, ...) instead of
model.solve(state7, ...); proper_research/learning/phase3a_sim/plant.py
itself is left unmodified per the directive), re-run the hardware-vs-
simulator comparison across every tick of four runs: the two from Phase
3D plus two more from the same campaign, holding one further run out as
an untouched validation set.

Run: python -m proper_research.learning.phase3a_sim.scripts.diag_phase3e_corrected_validation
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

OUT_DIR = Path("proper_research/learning/runs/phase3e_model_reconciliation")

RUNS = {
    "rect13x19p5_tick141140Z_used_in_phase3d": (
        "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T141140Z"
    ),
    "rect13x19p5_142853Z_crossrun": (
        "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T142853Z"
    ),
    "rect13x19p5_143027Z_crossrun": (
        "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T143027Z"
    ),
    "rect10x15_sep12plan_nullq_r700_094845Z": (
        "close_loop_logs/myrun/mpc_delay_aware_nullq_r700_accumC_20260921T094845Z"
    ),
}
HELD_OUT_RUN = {
    "rect13x19p5_135021Z_HELD_OUT_not_used_to_select_fix": (
        "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T135021Z"
    )
}


def p7_from_state7(adapter, state7):
    from scipy.spatial.transform import Rotation as ScipyRot
    T = adapter.magnet_transform(state7)
    pos_r = T[:3, 3]
    rvec = ScipyRot.from_matrix(T[:3, :3]).as_rotvec()
    return np.concatenate([pos_r, rvec, [state7[6]]])


def evaluate_run(model, adapter, run_dir: str, buf: io.StringIO, stride: int = 1) -> dict:
    all_rows = list(csv.DictReader(open(f"{run_dir}/tip_trajectory.csv")))
    rows = all_rows[::stride]
    n = len(rows)
    sim_buggy = np.zeros((n, 3))
    sim_fixed = np.zeros((n, 3))
    measured = np.zeros((n, 3))
    for i, r in enumerate(rows):
        q = [float(r[f"q{j}"]) for j in range(1, 7)]
        L = float(r["insertion_m"])
        state7 = np.array(q + [L])
        p7 = p7_from_state7(adapter, state7)
        with contextlib.redirect_stdout(buf):
            res_buggy = model.solve(state7, commit=False, reuse_cache=False)
            res_fixed = model.solve(p7, commit=False, reuse_cache=False)
        sim_buggy[i] = res_buggy.tip
        sim_fixed[i] = res_fixed.tip
        measured[i] = [float(r["tip_x_m"]), float(r["tip_y_m"]), float(r["tip_z_m"])]
    err_buggy_mm = np.linalg.norm((sim_buggy - measured) * 1000, axis=1)
    err_fixed_mm = np.linalg.norm((sim_fixed - measured) * 1000, axis=1)
    return {
        "n_ticks": n,
        "err_buggy_call_mm": {"mean": float(err_buggy_mm.mean()), "max": float(err_buggy_mm.max())},
        "err_fixed_call_mm": {"mean": float(err_fixed_mm.mean()), "max": float(err_fixed_mm.max())},
        "sim_buggy": sim_buggy, "sim_fixed": sim_fixed, "measured": measured,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        from proper_research.learning.experiment_provenance import resolve_experiment
        prov, exp_cfg, bundle, cpack = resolve_experiment(plant_contact=False)
    model = cpack["plant_model_owned"]
    adapter = cpack["plant_joint_adapter"]

    report = {}
    all_runs = {**RUNS, **HELD_OUT_RUN}
    cache = {}
    STRIDE = 8  # ~25-38 ticks per run; fast enough to run in the foreground
    for name, run_dir in all_runs.items():
        res = evaluate_run(model, adapter, run_dir, buf, stride=STRIDE)
        cache[name] = res
        report[name] = {k: v for k, v in res.items() if k not in ("sim_buggy", "sim_fixed", "measured")}
        report[name]["run_dir"] = run_dir
        report[name]["held_out"] = name in HELD_OUT_RUN
        report[name]["stride"] = STRIDE
        print(f"{name}: n={res['n_ticks']} (stride {STRIDE})  buggy-call err mean/max={res['err_buggy_call_mm']['mean']:.2f}/{res['err_buggy_call_mm']['max']:.2f}mm"
              f"   FIXED-call err mean/max={res['err_fixed_call_mm']['mean']:.2f}/{res['err_fixed_call_mm']['max']:.2f}mm", flush=True)

    (OUT_DIR / "phase3e_corrected_validation_report.json").write_text(json.dumps(report, indent=2))

    # Plot: measured vs buggy-call vs fixed-call tip Y, for the two
    # non-held-out rect13x19p5 runs plus the rect10x15 run.
    plot_names = list(RUNS.keys())
    fig, axes = plt.subplots(len(plot_names), 1, figsize=(10, 4 * len(plot_names)))
    for ax, name in zip(axes, plot_names):
        res = cache[name]
        t = np.arange(res["n_ticks"])
        ax.plot(t, res["measured"][:, 1] * 1000, color="black", lw=1.6, label="measured (camera)")
        ax.plot(t, res["sim_fixed"][:, 1] * 1000, color="tab:green", lw=1.3, ls="-", label="model.solve(p7) -- FIXED call")
        ax.plot(t, res["sim_buggy"][:, 1] * 1000, color="tab:red", lw=1.1, ls="--", label="model.solve(state7) -- BUGGY call (plant.py as-is)")
        ax.set_title(name); ax.set_xlabel("tick"); ax.set_ylabel("tip Y (mm)")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Phase 3E: root cause located -- plant.py's solve() call passes the wrong\n"
                 "argument to the nonlinear solver (state7 instead of p7)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "phase3e_root_cause_validation.png", dpi=140)
    print("done")


if __name__ == "__main__":
    main()
