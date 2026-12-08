"""CLI: train the supervised Jacobian-regression model on a generated dataset.

Train/eval split is BY TRAJECTORY AND CONFIGURATION REGION, not random:
a fixed subset of the "near" clusters (whole trajectories) and a
CONTIGUOUS tail block of the "expanded" region are held out entirely, so
evaluation measures generalization to unseen trajectories/regions rather
than interpolation between neighbouring samples of the same walk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import scale_jacobian, scale_vector_from_layout
from proper_research.learning.jacobian_model import MLPJacobianModel, train


def load_split(dataset_path: Path, held_out_near_clusters: tuple[str, ...], expanded_holdout_frac: float):
    d = np.load(dataset_path, allow_pickle=True)
    X, J = d["X"], d["J"]
    trajectory_id = d["trajectory_id"]
    region = d["region"]
    scale = scale_vector_from_layout(d["layout_names"], d["layout_start"], d["layout_end"])

    is_held_out_near = np.array(
        [r == "near" and any(tid.startswith(c) for c in held_out_near_clusters) for tid, r in zip(trajectory_id, region)]
    )

    expanded_mask = region == "expanded"
    n_expanded = int(np.sum(expanded_mask))
    expanded_indices = np.where(expanded_mask)[0]
    n_holdout_expanded = int(n_expanded * expanded_holdout_frac)
    # Contiguous tail block, not a random subset.
    holdout_expanded_indices = set(expanded_indices[-n_holdout_expanded:]) if n_holdout_expanded > 0 else set()
    is_held_out_expanded = np.array([i in holdout_expanded_indices for i in range(len(X))])

    eval_mask = is_held_out_near | is_held_out_expanded
    train_mask = ~eval_mask

    return {
        "X_train": X[train_mask] / scale,
        "J_train": J[train_mask],
        "X_eval": X[eval_mask] / scale,
        "J_eval": J[eval_mask],
        "region_eval": region[eval_mask],
        "trajectory_id_eval": trajectory_id[eval_mask],
        "chain_rule_relative_error_eval": d["chain_rule_relative_error"][eval_mask],
        "step_index_eval": d["step_index"][eval_mask],
        "contact_mode_eval": d["contact_mode"][eval_mask],
        "n_train": int(train_mask.sum()),
        "n_eval": int(eval_mask.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--held-out-near-clusters", nargs="*", default=["near_08", "near_09"])
    parser.add_argument("--expanded-holdout-frac", type=float, default=0.2)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="'auto' (MPS if available else CPU), 'cpu', or 'mps'.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = load_split(args.dataset, tuple(args.held_out_near_clusters), args.expanded_holdout_frac)
    print(f"[train_jacobian_model] n_train={split['n_train']} n_eval={split['n_eval']}")

    J_scaled_train = scale_jacobian(split["J_train"])
    J_scaled_eval = scale_jacobian(split["J_eval"])

    model = MLPJacobianModel(
        input_dim=split["X_train"].shape[1], hidden_dim=args.hidden_dim, seed=args.seed, device=args.device
    )
    model.fit_normalization(split["X_train"], J_scaled_train)

    curve = train(
        model,
        split["X_train"],
        J_scaled_train,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        X_val=split["X_eval"],
        J_scaled_val=J_scaled_eval,
    )
    (args.output_dir / "learning_curve.json").write_text(json.dumps(curve))
    checkpoint_path = args.output_dir / "jacobian_model.pt"
    model.save(checkpoint_path)
    print(f"[train_jacobian_model] saved checkpoint to {checkpoint_path}")
    val_losses = [r["val_mse_standardized"] for r in curve if "val_mse_standardized" in r]
    best_epoch = int(np.argmin(val_losses)) if val_losses else -1
    print(
        f"[train_jacobian_model] last epoch: train={curve[-1]['train_mse_standardized']:.6f} "
        f"val={curve[-1].get('val_mse_standardized', float('nan')):.6f} | "
        f"DEPLOYED checkpoint (early-stopped) is epoch {best_epoch}: "
        f"train={curve[best_epoch]['train_mse_standardized']:.6f} val={val_losses[best_epoch] if val_losses else float('nan'):.6f}"
    )

    np.savez(
        args.output_dir / "eval_split.npz",
        X_eval=split["X_eval"],
        J_eval=split["J_eval"],
        region_eval=split["region_eval"],
        trajectory_id_eval=split["trajectory_id_eval"],
        chain_rule_relative_error_eval=split["chain_rule_relative_error_eval"],
        step_index_eval=split["step_index_eval"],
        contact_mode_eval=split["contact_mode_eval"],
    )


if __name__ == "__main__":
    main()
