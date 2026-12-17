"""Predicted-vs-true beam-shape visualizations and physical-consistency
plots for the beam-shape study deliverables (2026-12-13 directive, item
9). Picks a few representative TEST-group samples (varying contact
severity) and plots true vs. each model's predicted centerline (XZ, the
robot's bend plane) plus a wall-clearance-vs-arclength profile."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.beam_shape_features import N_NODES
from proper_research.learning.beam_shape_model import BeamShapeModel
from proper_research.learning.scripts.beam_shape_study import REAL_LUMEN_FILE, build_all_features, wall_clearance_mm
from proper_research.learning.scripts.staged_config_coverage_study import load_and_merge_existing_geometry_data
from proper_research.learning.scripts.train_and_compare_full_geometry_study import GeometryResources


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-campaign-pooled", type=Path, required=True)
    parser.add_argument("--config-coverage-root", type=Path, required=True)
    parser.add_argument("--split-assignment", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(args.split_assignment.read_text())
    merged_existing = load_and_merge_existing_geometry_data(
        args.full_campaign_pooled, args.config_coverage_root / "pooled_existing_geoms_new_configs.npz",
    )
    fresh_d_raw = np.load(args.config_coverage_root / "pooled_fresh_geoms.npz", allow_pickle=True)
    fresh_d = {k: fresh_d_raw[k] for k in fresh_d_raw.files}
    resources = GeometryResources(args.config_coverage_root / "lumen_files", args.insertion_max_m)
    data = build_all_features(merged_existing, fresh_d, resources, REAL_LUMEN_FILE)

    tags_e = data["tags_e"]
    test_mask = np.isin(tags_e, split["test"])
    idx_test = np.where(test_mask)[0]

    layout_names = list(merged_existing["layout_names"])
    ls, le = merged_existing["layout_start"], merged_existing["layout_end"]
    i_force = layout_names.index("force_at_nodes_base_N")
    force = merged_existing["X"][idx_test, int(ls[i_force]):int(le[i_force])].reshape(-1, N_NODES, 3)
    force_mag = np.linalg.norm(force, axis=(1, 2))
    order = np.argsort(force_mag)
    picks = {
        "weak_contact": idx_test[order[len(order) // 10]],
        "moderate_contact": idx_test[order[len(order) // 2]],
        "strong_contact": idx_test[order[-2]],
    }

    models = {
        "F1_tip_only": BeamShapeModel.load(args.checkpoint_dir / f"F1_tip_only_seed{args.seed}.pt"),
        "F2_full_shape": BeamShapeModel.load(args.checkpoint_dir / f"F2_full_shape_seed{args.seed}.pt"),
        "F3_geom_cond": BeamShapeModel.load(args.checkpoint_dir / f"F3_geom_cond_seed{args.seed}.pt"),
        "F4_physics_residual": BeamShapeModel.load(args.checkpoint_dir / f"F4_physics_residual_seed{args.seed}.pt"),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(picks), figsize=(6 * len(picks), 5))
    for ax, (label, i) in zip(axes, picks.items()):
        P_true = data["P_e_mm"][i]
        P_straight = data["straight_e_mm"][i]
        ax.plot(P_true[:, 0], P_true[:, 1], "k-o", label="true", linewidth=2)
        ax.plot(P_straight[:, 0], P_straight[:, 1], "k--", alpha=0.4, label="straight (undeformed)")
        for name, model in models.items():
            if name == "F1_tip_only":
                pred = model.predict_correction_mm(data["feats_e"]["X_blind"][i:i + 1]).reshape(3)
                ax.plot([pred[0]], [pred[1]], "x", markersize=10, label=f"{name} (tip)")
            elif name == "F3_geom_cond":
                pred = model.predict_correction_mm(data["feats_e"]["X_full_geom"][i:i + 1]).reshape(N_NODES, 3)
                ax.plot(pred[:, 0], pred[:, 1], "-s", alpha=0.7, label=name, markersize=3)
            elif name == "F4_physics_residual":
                pred = model.predict_correction_mm(data["X_physics_e"][i:i + 1]).reshape(N_NODES, 3) + P_straight
                ax.plot(pred[:, 0], pred[:, 1], "-^", alpha=0.7, label=name, markersize=3)
            else:
                pred = model.predict_correction_mm(data["feats_e"]["X_blind"][i:i + 1]).reshape(N_NODES, 3)
                ax.plot(pred[:, 0], pred[:, 1], "-d", alpha=0.7, label=name, markersize=3)
        ax.set_title(f"{label} (test geometry, idx {i})")
        ax.set_xlabel("x (mm, beam-base frame)")
        ax.set_ylabel("y (mm, beam-base frame)")
        ax.axis("equal")
        ax.legend(fontsize=7)
    fig.subplots_adjust(top=0.85, wspace=0.3)
    fig.savefig(args.output_dir / "predicted_vs_true_shapes.png", dpi=120)
    print(f"[visualize] shapes -> {args.output_dir / 'predicted_vs_true_shapes.png'}")

    # physical consistency: wall clearance vs arc-length index, true vs F3/F4 predicted
    fig2, axes2 = plt.subplots(1, len(picks), figsize=(6 * len(picks), 4))
    for ax, (label, i) in zip(axes2, picks.items()):
        tag_i = np.array([tags_e[i]])
        P_true = data["P_e_mm"][i:i + 1]
        clr_true = wall_clearance_mm(P_true, resources, REAL_LUMEN_FILE, tag_i)[0]
        ax.plot(range(N_NODES), clr_true, "k-o", label="true")
        for name in ("F2_full_shape", "F3_geom_cond", "F4_physics_residual"):
            model = models[name]
            if name == "F4_physics_residual":
                pred = model.predict_correction_mm(data["X_physics_e"][i:i + 1]).reshape(1, N_NODES, 3) + data["straight_e_mm"][i:i + 1]
            elif name == "F3_geom_cond":
                pred = model.predict_correction_mm(data["feats_e"]["X_full_geom"][i:i + 1]).reshape(1, N_NODES, 3)
            else:
                pred = model.predict_correction_mm(data["feats_e"]["X_blind"][i:i + 1]).reshape(1, N_NODES, 3)
            clr_pred = wall_clearance_mm(pred, resources, REAL_LUMEN_FILE, tag_i)[0]
            ax.plot(range(N_NODES), clr_pred, "--", alpha=0.7, label=name)
        ax.axhline(0.0, color="red", linestyle=":", alpha=0.5, label="wall")
        ax.set_title(f"{label}: wall clearance")
        ax.set_xlabel("node index (0=base, 9=tip)")
        ax.set_ylabel("clearance (mm, negative=penetrating)")
        ax.legend(fontsize=7)
    fig2.tight_layout()
    fig2.savefig(args.output_dir / "wall_clearance_profiles.png", dpi=120)
    print(f"[visualize] clearance -> {args.output_dir / 'wall_clearance_profiles.png'}")


if __name__ == "__main__":
    main()
