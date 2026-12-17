"""Phase 3F Part 7: full-tick (every tick, no stride) hardware replay of
the corrected simulator against the four 2026-11-24 rect13x19p5 runs,
using the NOW-FIXED plant.py directly (no local-only fix needed anymore
-- the 2026-12-14 state7/p7 fix is live in plant.py itself). The
previously held-out run stays separate in this report's output and is
never used to pick or justify anything here -- it is reported, not
tuned against.

Reports absolute position error and relative deformation error
separately (deformation = displacement from the straight/undeformed
tip, isolating magnetic-bending error from any fixed-frame/base offset).
Investigates whether anchoring the corrected model's prediction to the
measured tip (subtracting each run's own mean measured-minus-predicted
offset, analogous to M3's measurement-anchoring) reduces the residual.
Surfaces the camera-vs-joint measurement staleness ("age") fields
already logged in path_follow.jsonl, as a candidate (not confirmed)
contributor to the residual -- does NOT fit any new physical parameter.

Run: python -m proper_research.learning.phase3a_sim.scripts.phase3f_full_tick_hardware_replay
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3f_corrected_baseline")

RUNS = {
    "rect13x19p5_tick141140Z_used_in_phase3d": "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T141140Z",
    "rect13x19p5_142853Z_crossrun": "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T142853Z",
    "rect13x19p5_143027Z_crossrun": "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T143027Z",
}
HELD_OUT_RUN = {
    "rect13x19p5_135021Z_HELD_OUT": "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T135021Z",
}
_buf = io.StringIO()


def straight_tip_r(model, p7: np.ndarray) -> np.ndarray:
    from proper_research.simulation.magnetic_beam.kinematics import effective_lengths, quat_to_R
    L_model, _, _ = effective_lengths(float(p7[6]), L_tip_full=model.beam.L_tip_full, L_tip_min=model.beam.L_tip_min)
    base_tangent = quat_to_R(model.base.q0_ur) @ np.array([-1.0, 0.0, 0.0])
    return model.base.p0_ur + L_model * base_tangent


def collect_age_stats(run_dir: str) -> dict:
    path = Path(run_dir) / "path_follow.jsonl"
    if not path.exists():
        return {}
    fields = ["camera_vision_age_s", "joint_sample_age_at_use_s", "joint_sample_age_at_log_s"]
    vals = {f: [] for f in fields}
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            for f in fields:
                v = d.get(f)
                if v is not None:
                    vals[f].append(v)
    out = {}
    for f, v in vals.items():
        if v:
            v = np.array(v)
            out[f] = {"mean_s": float(v.mean()), "max_s": float(v.max()), "min_s": float(v.min())}
    if "camera_vision_age_s" in out and "joint_sample_age_at_use_s" in out:
        out["mean_differential_staleness_s"] = out["joint_sample_age_at_use_s"]["mean_s"] - out["camera_vision_age_s"]["mean_s"]
    return out


def evaluate_run_every_tick(plant, run_dir: str) -> dict:
    all_rows = list(csv.DictReader(open(f"{run_dir}/tip_trajectory.csv")))
    n = len(all_rows)
    sim_tip = np.zeros((n, 3))
    straight_tip = np.zeros((n, 3))
    measured = np.zeros((n, 3))
    t0 = time.time()
    for i, r in enumerate(all_rows):
        q = [float(r[f"q{j}"]) for j in range(1, 7)]
        L = float(r["insertion_m"])
        state7 = np.array(q + [L])
        with contextlib.redirect_stdout(_buf):
            solve = plant.solve(state7, commit=False, reuse_cache=False)
            p7 = plant.p7_from_state7(state7)
            straight_tip[i] = straight_tip_r(plant.model, p7)
        sim_tip[i] = solve.tip_r_m
        measured[i] = [float(r["tip_x_m"]), float(r["tip_y_m"]), float(r["tip_z_m"])]
    wall_s = time.time() - t0

    abs_err_mm = np.linalg.norm((sim_tip - measured) * 1000, axis=1)
    sim_deform_mm = np.linalg.norm((sim_tip - straight_tip) * 1000, axis=1)
    measured_deform_mm = np.linalg.norm((measured - straight_tip) * 1000, axis=1)
    deform_err_mm = np.abs(sim_deform_mm - measured_deform_mm)

    # Measurement-anchoring check: subtract this run's own MEAN
    # (measured - predicted) offset vector, then see how much of the
    # residual that constant-offset removal explains (a bias check, not
    # a per-tick fit -- never uses per-tick measured data to correct
    # itself).
    offset_m = np.mean(measured - sim_tip, axis=0)
    anchored_tip = sim_tip + offset_m
    anchored_err_mm = np.linalg.norm((anchored_tip - measured) * 1000, axis=1)

    return {
        "n_ticks": n, "wall_time_s": wall_s,
        "abs_position_error_mm": {"mean": float(abs_err_mm.mean()), "rms": float(np.sqrt(np.mean(abs_err_mm ** 2))), "max": float(abs_err_mm.max())},
        "relative_deformation_error_mm": {"mean": float(deform_err_mm.mean()), "rms": float(np.sqrt(np.mean(deform_err_mm ** 2))), "max": float(deform_err_mm.max())},
        "mean_sim_lateral_deformation_mm": float(sim_deform_mm.mean()),
        "mean_measured_lateral_deformation_mm": float(measured_deform_mm.mean()),
        "constant_offset_anchored_error_mm": {"mean": float(anchored_err_mm.mean()), "rms": float(np.sqrt(np.mean(anchored_err_mm ** 2))), "max": float(anchored_err_mm.max())},
        "constant_offset_applied_mm": (offset_m * 1000).tolist(),
        "age_stats": collect_age_stats(run_dir),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    report = {}
    for name, run_dir in {**RUNS, **HELD_OUT_RUN}.items():
        res = evaluate_run_every_tick(plant, run_dir)
        res["run_dir"] = run_dir
        res["held_out"] = name in HELD_OUT_RUN
        report[name] = res
        print(f"[full_tick_replay] {name}: n={res['n_ticks']} wall={res['wall_time_s']:.1f}s "
              f"abs_err mean/max={res['abs_position_error_mm']['mean']:.2f}/{res['abs_position_error_mm']['max']:.2f}mm "
              f"deform_err mean/max={res['relative_deformation_error_mm']['mean']:.2f}/{res['relative_deformation_error_mm']['max']:.2f}mm "
              f"anchored mean={res['constant_offset_anchored_error_mm']['mean']:.2f}mm "
              f"(held_out={res['held_out']})", flush=True)

    non_held_out = [r for n, r in report.items() if not r["held_out"]]
    summary = {
        "n_runs_non_held_out": len(non_held_out),
        "mean_abs_error_mm_across_runs": float(np.mean([r["abs_position_error_mm"]["mean"] for r in non_held_out])),
        "mean_deform_error_mm_across_runs": float(np.mean([r["relative_deformation_error_mm"]["mean"] for r in non_held_out])),
        "mean_anchored_error_mm_across_runs": float(np.mean([r["constant_offset_anchored_error_mm"]["mean"] for r in non_held_out])),
        "held_out_abs_error_mm": report[list(HELD_OUT_RUN.keys())[0]]["abs_position_error_mm"]["mean"],
        "held_out_deform_error_mm": report[list(HELD_OUT_RUN.keys())[0]]["relative_deformation_error_mm"]["mean"],
    }
    report["_summary"] = summary
    out_path = OUT_DIR / "part7_full_tick_hardware_replay.json"
    out_path.write_text(json.dumps(report, indent=1))
    print("[full_tick_replay] SUMMARY:", json.dumps(summary, indent=1))
    print(f"[full_tick_replay] DONE -> {out_path}")


if __name__ == "__main__":
    main()
