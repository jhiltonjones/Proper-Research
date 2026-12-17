"""Captures per-epoch train/val curves for F1-F4 (one seed), for the
"training and validation curves" deliverable -- the main comparison run
(``beam_shape_study.py``) does not persist these, only final metrics.
Reuses the same feature construction and train/val masks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.beam_shape_features import N_NODES
from proper_research.learning.beam_shape_model import BeamShapeModel, train_beam_shape, zero_init_last_layer
from proper_research.learning.scripts.beam_shape_study import REAL_LUMEN_FILE, build_all_features
from proper_research.learning.scripts.staged_config_coverage_study import (
    load_and_merge_existing_geometry_data, recover_config_split,
)
from proper_research.learning.scripts.train_and_compare_full_geometry_study import GeometryResources


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-campaign-pooled", type=Path, required=True)
    parser.add_argument("--config-coverage-root", type=Path, required=True)
    parser.add_argument("--split-assignment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(args.split_assignment.read_text())
    cfg_split = recover_config_split(args.insertion_max_m)
    merged_existing = load_and_merge_existing_geometry_data(
        args.full_campaign_pooled, args.config_coverage_root / "pooled_existing_geoms_new_configs.npz",
    )
    fresh_d_raw = np.load(args.config_coverage_root / "pooled_fresh_geoms.npz", allow_pickle=True)
    fresh_d = {k: fresh_d_raw[k] for k in fresh_d_raw.files}
    resources = GeometryResources(args.config_coverage_root / "lumen_files", args.insertion_max_m)
    data = build_all_features(merged_existing, fresh_d, resources, REAL_LUMEN_FILE)

    tags_e = data["tags_e"]
    suf_e = np.array([str(t).split("__", 1)[1] for t in data["feats_e"]["trajectory_id"]])
    orig_suffixes = {s for s in suf_e if s.startswith("expanded_0_")}
    trainable_configs = orig_suffixes | set(cfg_split["stage1"]) | set(cfg_split["stage2"])
    train_mask = np.isin(tags_e, split["train"]) & np.isin(suf_e, list(trainable_configs))
    val_mask = np.isin(tags_e, split["val"]) & np.isin(suf_e, list(trainable_configs))

    SPECS = {
        "F1_tip_only": dict(X=data["feats_e"]["X_blind"], tip_only=True, residual=False),
        "F2_full_shape": dict(X=data["feats_e"]["X_blind"], tip_only=False, residual=False),
        "F3_geom_cond": dict(X=data["feats_e"]["X_full_geom"], tip_only=False, residual=False),
        "F4_physics_residual": dict(X=data["X_physics_e"], tip_only=False, residual=True),
    }
    curves = {}
    for name, spec in SPECS.items():
        X = spec["X"]
        y_train = data["P_e_mm"][train_mask][:, -1:, :] if spec["tip_only"] else data["P_e_mm"][train_mask]
        y_val = data["P_e_mm"][val_mask][:, -1:, :] if spec["tip_only"] else data["P_e_mm"][val_mask]
        if spec["residual"]:
            base_train = data["straight_e_mm"][train_mask]
            base_val = data["straight_e_mm"][val_mask]
            target_train = (y_train - base_train).reshape(len(y_train), -1)
            target_val = (y_val - base_val).reshape(len(y_val), -1)
            model = BeamShapeModel(input_dim=X.shape[1], output_dim=N_NODES * 3, seed=args.seed)
            model.fit_normalization(X[train_mask], target_train, fit_y_mean=False)
            zero_init_last_layer(model)
        else:
            output_dim = 3 if spec["tip_only"] else N_NODES * 3
            target_train = y_train.reshape(len(y_train), -1)
            target_val = y_val.reshape(len(y_val), -1)
            model = BeamShapeModel(input_dim=X.shape[1], output_dim=output_dim, seed=args.seed)
            model.fit_normalization(X[train_mask], target_train)
        curve = train_beam_shape(model, X[train_mask], target_train, n_epochs=args.n_epochs, seed=args.seed,
                                  X_val=X[val_mask], y_val_mm=target_val, early_stopping=True)
        curves[name] = curve
        print(f"[training_curves] {name}: final train={curve[-1]['train_mse_standardized']:.4f} "
              f"val={curve[-1].get('val_mse_standardized')}")

    (args.output_dir / "training_curves.json").write_text(json.dumps(curves))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        for ax, (name, curve) in zip(axes, curves.items()):
            epochs = [r["epoch"] for r in curve]
            train = [r["train_mse_standardized"] for r in curve]
            val = [r.get("val_mse_standardized") for r in curve]
            ax.plot(epochs, train, label="train")
            if val[0] is not None:
                ax.plot(epochs, val, label="val")
            ax.set_title(name)
            ax.set_xlabel("epoch")
            ax.set_ylabel("standardized MSE")
            ax.set_yscale("log")
            ax.legend()
        fig.tight_layout()
        fig.savefig(args.output_dir / "training_curves.png", dpi=120)
        print(f"[training_curves] DONE -> {args.output_dir / 'training_curves.png'}")
    except Exception as e:
        print(f"[training_curves] plotting skipped: {e}")


if __name__ == "__main__":
    main()
