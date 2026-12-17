"""Step-10 deliverables: training/validation curves and predicted-vs-true
3D beam-shape plots for the free-space equilibrium study (2026-12-13).

Retrains M2/M3/M4 on the "phys" variant (seed=0, identical split and
hyperparameters as free_space_study.main()) purely to capture per-epoch
loss curves for plotting -- the earlier main run discarded them. This
does not change any reported accuracy number (same data, same config);
it is a visualization-only rerun.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from proper_research.learning.scripts.free_space_study import (
    load_all_data, train_arch, predict_arch, N_EPOCHS,
)

OUT_DIR = Path("proper_research/learning/runs/free_space_v1")


def main() -> None:
    print("[visualize] loading data (same split as free_space_study.main)...")
    data = load_all_data()
    robot, direct, extrap = data["robot"], data["direct"], data["extrap"]
    u_seg_scale = data["u_seg_scale"]
    sm_r, sm_d = robot["split"], direct["split"]

    X_train = np.concatenate([robot["X_phys"][sm_r["train"]], direct["X_phys"][sm_d["train"]]], axis=0)
    y_train = np.concatenate([robot["P_true_mm"][sm_r["train"]], direct["P_true_mm"][sm_d["train"]]], axis=0)
    straight_train = np.concatenate([robot["P_straight_mm"][sm_r["train"]], direct["P_straight_mm"][sm_d["train"]]], axis=0)
    ins_train = np.concatenate([robot["insertion_mm"][sm_r["train"]], direct["insertion_mm"][sm_d["train"]]], axis=0)
    X_val = np.concatenate([robot["X_phys"][sm_r["val"]], direct["X_phys"][sm_d["val"]]], axis=0)
    y_val = np.concatenate([robot["P_true_mm"][sm_r["val"]], direct["P_true_mm"][sm_d["val"]]], axis=0)
    straight_val = np.concatenate([robot["P_straight_mm"][sm_r["val"]], direct["P_straight_mm"][sm_d["val"]]], axis=0)
    ins_val = np.concatenate([robot["insertion_mm"][sm_r["val"]], direct["insertion_mm"][sm_d["val"]]], axis=0)

    print(f"[visualize] train={len(X_train)} val={len(X_val)}")

    curves = {}
    models = {}
    for arch in ("M2", "M3", "M4"):
        print(f"[visualize] retraining {arch} (phys, seed=0) for curve capture...")
        model, curve = train_arch(arch, X_train, y_train, X_val, y_val, seed=0,
                                   straight_train_mm=straight_train, straight_val_mm=straight_val,
                                   ins_train_mm=ins_train, ins_val_mm=ins_val, u_seg_scale=u_seg_scale)
        curves[arch] = curve
        models[arch] = model

    # ---- training/validation curves ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, arch in zip(axes, ("M2", "M3", "M4")):
        c = curves[arch]  # list[dict], keys differ by arch (standardized vs mm^2 loss)
        train_key = "train_mse_standardized" if "train_mse_standardized" in c[0] else "train_mse_mm2"
        val_key = "val_mse_standardized" if "val_mse_standardized" in c[0] else "val_mse_mm2"
        train_loss = [r[train_key] for r in c]
        val_loss = [r[val_key] for r in c if val_key in r]
        ax.plot(train_loss, label="train", lw=1.5)
        if val_loss:
            ax.plot(val_loss, label="val", lw=1.5)
        ax.set_title(f"{arch} (phys, seed=0)")
        ax.set_xlabel("epoch")
        ax.set_ylabel(train_key)
        ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Free-space equilibrium study: training/validation curves")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png", dpi=140)
    plt.close(fig)
    print(f"[visualize] wrote {OUT_DIR / 'training_curves.png'}")

    # ---- predicted-vs-true 3D beam shape, representative samples ----
    groups_to_plot = [
        ("robot_reachable_test", robot["X_phys"][sm_r["test"]], robot["P_true_mm"][sm_r["test"]],
         robot["P_straight_mm"][sm_r["test"]], robot["insertion_mm"][sm_r["test"]], None),
        ("direct_main_test", direct["X_phys"][sm_d["test"]], direct["P_true_mm"][sm_d["test"]],
         direct["P_straight_mm"][sm_d["test"]], direct["insertion_mm"][sm_d["test"]], direct["regime"][sm_d["test"]]),
        ("extrap_close", extrap["extrap_close"]["X_phys"], extrap["extrap_close"]["P_true_mm"],
         extrap["extrap_close"]["P_straight_mm"], extrap["extrap_close"]["insertion_mm"], extrap["extrap_close"]["regime"]),
        ("extrap_far", extrap["extrap_far"]["X_phys"], extrap["extrap_far"]["P_true_mm"],
         extrap["extrap_far"]["P_straight_mm"], extrap["extrap_far"]["insertion_mm"], extrap["extrap_far"]["regime"]),
    ]

    fig = plt.figure(figsize=(16, 16))
    plot_idx = 1
    rng = np.random.default_rng(0)
    for gname, Xg, Pg, Sg, Ig, regime_g in groups_to_plot:
        idx = rng.choice(len(Xg), size=min(1, len(Xg)), replace=False)[0]
        true_shape = Pg[idx]
        straight_shape = Sg[idx]
        for arch in ("M2", "M3", "M4"):
            pred = predict_arch(arch, models[arch], Xg[idx:idx+1], straight_mm=Sg[idx:idx+1], insertion_mm=Ig[idx:idx+1])[0]
            ax = fig.add_subplot(4, 3, plot_idx, projection="3d")
            ax.plot(true_shape[:, 0], true_shape[:, 1], true_shape[:, 2], "o-", color="black", label="true", lw=2)
            ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], "s--", color="crimson", label="pred", lw=1.5)
            ax.plot(straight_shape[:, 0], straight_shape[:, 1], straight_shape[:, 2], ":", color="gray", label="straight", lw=1)
            regime_str = f" [{regime_g[idx]}]" if regime_g is not None else ""
            ax.set_title(f"{gname}{regime_str} / {arch}", fontsize=9)
            if plot_idx <= 3:
                ax.legend(fontsize=7)
            plot_idx += 1
    fig.suptitle("Predicted vs. true free-space beam shape (one representative sample per group)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "predicted_vs_true_shapes.png", dpi=140)
    plt.close(fig)
    print(f"[visualize] wrote {OUT_DIR / 'predicted_vs_true_shapes.png'}")

    (OUT_DIR / "training_curves_raw.json").write_text(json.dumps(curves, indent=1))
    print("[visualize] DONE")


if __name__ == "__main__":
    main()
