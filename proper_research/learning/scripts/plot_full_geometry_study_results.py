"""Phase 7 deliverable plots for the full-geometry-conditioned learning
study. Reads ``comparison_results.json``
(``train_and_compare_full_geometry_study.py``) and
``directional_derivative_investigation.json`` and renders a few static
PNGs. Categorical colors use this project's standard dataviz palette
(fixed hue order, never cycled); one hue per model variant throughout.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"

# Fixed categorical order -- one color per variant, never reassigned.
VARIANT_COLORS = {
    "geometry_blind": "#257de0",       # blue
    "geometry_2feat": "#f47230",       # orange
    "geometry_full": "#00b894",        # aqua
    "frozen_jacobian": "#f2a600",      # yellow
    "zero_jacobian": "#6a4ce2",        # violet
}
VARIANT_LABELS = {
    "geometry_blind": "Geometry-blind",
    "geometry_2feat": "2-feature conditioned",
    "geometry_full": "Full-geometry conditioned",
    "frozen_jacobian": "Frozen Jacobian (baseline)",
    "zero_jacobian": "Zero Jacobian (baseline)",
}


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def plot_accuracy_by_group(results: dict, out_path: Path) -> None:
    groups = ["val", "test", "extrapolation"]
    variants = list(VARIANT_COLORS.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in zip(
        axes, ["joint_rel_frobenius_median", "insertion_rel_frobenius_median"],
        ["Joint-column relative error (median)", "Insertion-column relative error (median)"],
    ):
        width = 0.15
        x = np.arange(len(groups))
        for vi, variant in enumerate(variants):
            seed_rows = results["variants"].get(variant, [])
            vals, errs = [], []
            for g in groups:
                per_seed = [r["metrics"][g][metric] for r in seed_rows if g in r["metrics"] and r["metrics"][g].get(metric) is not None]
                vals.append(np.mean(per_seed) if per_seed else np.nan)
                errs.append(np.std(per_seed) if len(per_seed) > 1 else 0.0)
            ax.bar(x + vi * width, vals, width=width, yerr=errs, color=VARIANT_COLORS[variant],
                   label=VARIANT_LABELS[variant], capsize=2)
        ax.set_xticks(x + width * (len(variants) - 1) / 2)
        ax.set_xticklabels(["Held-out\n(val)", "Held-out\n(test, frozen)", "Extrapolation"])
        ax.set_title(title, fontsize=10)
        _style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_per_geometry(per_geometry: dict, out_path: Path) -> None:
    tags = [t for t, v in per_geometry.items() if not v.get("skipped")]
    if not tags:
        return
    joint_err = [per_geometry[t]["metrics"]["joint_rel_frobenius_median"] for t in tags]
    n_train = [per_geometry[t]["n_train_disclosed"] for t in tags]
    fig, ax1 = plt.subplots(figsize=(max(6, len(tags) * 0.5), 4.5))
    x = np.arange(len(tags))
    ax1.bar(x, joint_err, color="#00b894", width=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tags, rotation=60, ha="right", fontsize=7)
    ax1.set_ylabel("Joint-column rel. error (median)")
    _style_axes(ax1)
    for xi, n in zip(x, n_train):
        ax1.annotate(f"n={n}", (xi, joint_err[x.tolist().index(xi)]), textcoords="offset points",
                     xytext=(0, 3), ha="center", fontsize=6, color=INK_SECONDARY)
    ax1.set_title("Per-geometry models: own-geometry test accuracy (n_train disclosed per bar)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_fd_investigation(fd_data: dict, out_path: Path) -> None:
    rows = []
    for r in fd_data["results"]:
        for p in r["probes"]:
            if not p["unresolved"] and p["relative_error"] is not None:
                rows.append((r["trajectory_id"], r["gap_min_m"] * 1000.0, p["direction_name"], p["relative_error"]))
    if not rows:
        return
    traj_ids = sorted(set(r[0] for r in rows), key=lambda t: [r[1] for r in rows if r[0] == t][0])
    dir_names = sorted(set(r[2] for r in rows))
    dir_colors = {"pure_joint1_step": "#257de0", "pure_insertion_step": "#f47230", "combined_realistic_step": "#00b894"}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.25
    x = np.arange(len(traj_ids))
    for di, d in enumerate(dir_names):
        vals = [next((r[3] for r in rows if r[0] == tid and r[2] == d), np.nan) for tid in traj_ids]
        ax.bar(x + di * width, vals, width=width, color=dir_colors.get(d, "#6a4ce2"), label=d)
    ax.set_xticks(x + width)
    ax.set_xticklabels([f"{tid}\n(gap={next(r[1] for r in rows if r[0]==tid):.3f}mm)" for tid in traj_ids],
                        rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Relative error, J@delta vs. actual re-solved displacement")
    ax.set_title("Directional-derivative check at realistic MPC step size, hard contact samples", fontsize=10, color=INK)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-results", type=Path, required=True)
    parser.add_argument("--fd-investigation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = json.loads(args.comparison_results.read_text())
    fd_data = json.loads(args.fd_investigation.read_text())

    plot_accuracy_by_group(results, args.output_dir / "accuracy_by_group.png")
    plot_per_geometry(results["per_geometry"], args.output_dir / "per_geometry_accuracy.png")
    plot_fd_investigation(fd_data, args.output_dir / "fd_investigation.png")
    print(f"[plot_full_geometry_study_results] wrote plots to {args.output_dir}")


if __name__ == "__main__":
    main()
