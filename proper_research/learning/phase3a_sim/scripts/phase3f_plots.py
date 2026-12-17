"""Phase 3F Part 9: deliverable plots, built from the JSON reports
already written by phase3f_revalidate_references.py,
phase3f_mpc_baseline.py, phase3f_prediction_horizons.py,
phase3f_candidate_ranking.py, and phase3f_full_tick_hardware_replay.py.
No new simulation is run here -- purely a plotting pass over existing
results.

Run: python -m proper_research.learning.phase3a_sim.scripts.phase3f_plots
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3f_corrected_baseline")


def plot_reference_revalidation():
    d = json.loads((OUT_DIR / "part3_reference_revalidation.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, name in zip(axes, d.keys()):
        ps = d[name]["per_sample"]
        desired = np.array(ps["desired_tip_r_m"])
        corrected = np.array(ps["corrected_tip_r_m"])
        ax.plot(desired[:, 0] * 1000, desired[:, 1] * 1000, "k-", lw=1.8, label="desired (plan)")
        ax.plot(corrected[:, 0] * 1000, corrected[:, 1] * 1000, "g--", lw=1.2, label="corrected simulator")
        ax.set_title(f"{name}\nmean err vs desired: {d[name]['summary']['mean_euclid_err_vs_desired_mm']:.3f}mm")
        ax.set_xlabel("R.x (mm)"); ax.set_ylabel("R.y (mm)"); ax.axis("equal"); ax.legend(fontsize=8)
    fig.suptitle("Phase 3F Part 3: corrected simulator reproduces the offline planner's own desired tip path")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "part3_reference_revalidation.png", dpi=140)
    plt.close(fig)


def plot_mpc_baseline():
    d = json.loads((OUT_DIR / "part4_mpc_baseline_corrected.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(10, 9))
    for label, key in [("config1_original_phase3a", "config1_original_phase3a"),
                        ("config2_+magnet_exclusion", "config2_insertion_anchor_magnet_exclusion")]:
        s = d[key]["_series"]
        axes[0].plot(s["tip_errors_mm"], label=label, lw=1.2)
        axes[1].plot(s["joint_dev_deg"], label=label, lw=1.2)
    axes[0].set_ylabel("tip tracking error (mm)"); axes[0].set_xlabel("tick"); axes[0].legend(); axes[0].set_title("Part 4: tracking error, corrected plant")
    axes[1].set_ylabel("max joint posture deviation from q0 (deg)"); axes[1].set_xlabel("tick"); axes[1].legend()
    axes[1].axhline(44, color="red", ls=":", lw=1, label="previously-reported (buggy) 44 deg")
    axes[1].legend(); axes[1].set_title("Part 4: joint posture deviation -- the 44 deg drift does NOT reproduce")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "part4_mpc_baseline_corrected.png", dpi=140)
    plt.close(fig)


def plot_prediction_horizons():
    d = json.loads((OUT_DIR / "part5_prediction_horizons_corrected.json").read_text())
    horizons = d["horizons"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for series_key, label, marker in [
        ("mean_analytical_error_mm", "analytical Jacobian", "o"),
        ("mean_learned_absolute_error_mm", "M3 absolute", "s"),
        ("mean_learned_anchored_error_mm", "M3 measurement-anchored", "^"),
    ]:
        ys = [d["aggregate"].get(f"H{h}_all", {}).get(series_key) for h in horizons]
        xs = [h for h, y in zip(horizons, ys) if y is not None]
        ys = [y for y in ys if y is not None]
        ax.plot(xs, ys, marker=marker, label=label, lw=1.6)
    ax.set_xlabel("prediction horizon (ticks)"); ax.set_ylabel("mean tip-position error (mm)")
    ax.set_yscale("log"); ax.set_title("Phase 3F Part 5: prediction error vs horizon, corrected plant as ground truth")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "part5_prediction_horizons_corrected.png", dpi=140)
    plt.close(fig)


def plot_candidate_ranking():
    d = json.loads((OUT_DIR / "part6_candidate_ranking_corrected.json").read_text())
    rows = d["per_tick"]
    ticks = [r["tick"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ev, label, marker in [("analytical", "analytical", "o"), ("learned_absolute", "M3 absolute", "s"), ("learned_anchored", "M3 anchored", "^")]:
        regret_mm = [np.sqrt(max(r[ev]["cost_regret_vs_plant_best"], 0.0)) * 1000 for r in rows]
        rho = [r[ev]["spearman_rho_vs_plant"] for r in rows]
        axes[0].plot(ticks, regret_mm, marker=marker, label=label, lw=1.4)
        axes[1].plot(ticks, rho, marker=marker, label=label, lw=1.4)
    axes[0].set_xlabel("tick"); axes[0].set_ylabel("sqrt(cost regret) (mm, displacement-equivalent)"); axes[0].set_title("Part 6: candidate-selection regret"); axes[0].legend()
    axes[1].set_xlabel("tick"); axes[1].set_ylabel("Spearman rho vs plant"); axes[1].set_title("Part 6: rank correlation vs plant"); axes[1].legend(); axes[1].set_ylim(-1.05, 1.05)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "part6_candidate_ranking_corrected.png", dpi=140)
    plt.close(fig)


def plot_hardware_replay():
    import csv
    d = json.loads((OUT_DIR / "part7_full_tick_hardware_replay.json").read_text())
    names = [k for k in d.keys() if k != "_summary"]
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 4 * len(names)))
    for ax, name in zip(axes, names):
        run_dir = d[name]["run_dir"]
        rows = list(csv.DictReader(open(f"{run_dir}/tip_trajectory.csv")))
        measured_y = np.array([float(r["tip_y_m"]) for r in rows]) * 1000
        t = np.arange(len(rows))
        ax.plot(t, measured_y, color="black", lw=1.4, label="measured (camera)")
        ax.set_title(f"{name} (held_out={d[name]['held_out']}) -- "
                     f"abs err mean={d[name]['abs_position_error_mm']['mean']:.2f}mm, "
                     f"deform err mean={d[name]['relative_deformation_error_mm']['mean']:.2f}mm")
        ax.set_xlabel("tick"); ax.set_ylabel("measured tip Y (mm)"); ax.legend(fontsize=8)
    fig.suptitle("Phase 3F Part 7: full-tick hardware replay (see JSON for per-tick sim-vs-measured)")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT_DIR / "part7_full_tick_hardware_replay.png", dpi=140)
    plt.close(fig)


def main():
    plot_reference_revalidation()
    plot_mpc_baseline()
    plot_prediction_horizons()
    plot_candidate_ranking()
    plot_hardware_replay()
    print("[phase3f_plots] wrote 5 PNGs to", OUT_DIR)


if __name__ == "__main__":
    main()
