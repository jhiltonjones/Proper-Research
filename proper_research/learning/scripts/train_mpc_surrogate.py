"""CLI: train the full-feature (comparator) and cheap-input (candidate)
Jacobian models on the MPC-envelope TRAIN set, with an internal
validation split used ONLY for early stopping -- never touches
``test.npz``, which this script does not even load.

Both models share the same train/validation split (held out by
trajectory, not randomly) and the same existing labels
(``feature_schema.scale_jacobian(J)``) -- the comparison this produces is
input-feature-set vs. input-feature-set, nothing else differs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    DEFAULT_INPUT_FEATURE_NAMES,
    scale_jacobian,
    scale_vector_from_layout,
)
from proper_research.learning.jacobian_model import MLPJacobianModel, train


def _column_indices(feature_names: tuple[str, ...], layout_names: list[str], layout_start: np.ndarray, layout_end: np.ndarray) -> np.ndarray:
    cols = []
    for name in feature_names:
        i = layout_names.index(name)
        cols.extend(range(int(layout_start[i]), int(layout_end[i])))
    return np.array(cols)


def load_split(dataset_path: Path, held_out_traj_frac: float, expanded_holdout_frac: float, seed: int):
    d = np.load(dataset_path, allow_pickle=True)
    X_full, J = d["X"], d["J"]
    trajectory_id, region = d["trajectory_id"], d["region"]
    layout_names = list(d["layout_names"])

    rng = np.random.default_rng(seed)
    real_traj_ids = sorted(set(tid for tid, r in zip(trajectory_id, region) if r == "real_trajectory"))
    n_holdout = max(1, int(len(real_traj_ids) * held_out_traj_frac))
    held_out_traj_ids = set(rng.choice(real_traj_ids, size=n_holdout, replace=False)) if real_traj_ids else set()

    is_held_out_traj = np.array([r == "real_trajectory" and tid in held_out_traj_ids for tid, r in zip(trajectory_id, region)])

    expanded_mask = region == "expanded"
    expanded_indices = np.where(expanded_mask)[0]
    n_holdout_expanded = int(len(expanded_indices) * expanded_holdout_frac)
    holdout_expanded = set(expanded_indices[-n_holdout_expanded:]) if n_holdout_expanded > 0 else set()
    is_held_out_expanded = np.array([i in holdout_expanded for i in range(len(X_full))])

    val_mask = is_held_out_traj | is_held_out_expanded
    train_mask = ~val_mask

    full_cols = _column_indices(DEFAULT_INPUT_FEATURE_NAMES, layout_names, d["layout_start"], d["layout_end"])
    cheap_cols = _column_indices(CHEAP_INPUT_FEATURE_NAMES, layout_names, d["layout_start"], d["layout_end"])
    scale_full = scale_vector_from_layout(d["layout_names"], d["layout_start"], d["layout_end"])

    return {
        "X_full_train": X_full[train_mask][:, full_cols] / scale_full[full_cols],
        "X_full_val": X_full[val_mask][:, full_cols] / scale_full[full_cols],
        "X_cheap_train": X_full[train_mask][:, cheap_cols] / scale_full[cheap_cols],
        "X_cheap_val": X_full[val_mask][:, cheap_cols] / scale_full[cheap_cols],
        "J_train": J[train_mask],
        "J_val": J[val_mask],
        "region_val": region[val_mask],
        "trajectory_id_val": trajectory_id[val_mask],
        "contact_mode_val": d["contact_mode"][val_mask],
        "chain_rule_relative_error_val": d["chain_rule_relative_error"][val_mask],
        "step_index_val": d["step_index"][val_mask],
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "held_out_traj_ids": sorted(held_out_traj_ids),
    }


def train_one(X_train, J_train, X_val, J_val, *, input_dim, hidden_dim, n_epochs, seed, label):
    J_scaled_train = scale_jacobian(J_train)
    J_scaled_val = scale_jacobian(J_val)
    model = MLPJacobianModel(input_dim=input_dim, hidden_dim=hidden_dim, seed=seed, device="cpu")
    model.fit_normalization(X_train, J_scaled_train)
    curve = train(
        model, X_train, J_scaled_train, n_epochs=n_epochs, batch_size=64, lr=1e-3, seed=seed,
        X_val=X_val, J_scaled_val=J_scaled_val,
    )
    val_losses = [r["val_mse_standardized"] for r in curve if "val_mse_standardized" in r]
    best_epoch = int(np.argmin(val_losses)) if val_losses else -1
    print(f"[train_mpc_surrogate] {label}: best epoch {best_epoch}/{n_epochs}, "
          f"train={curve[best_epoch]['train_mse_standardized']:.6f} val={val_losses[best_epoch] if val_losses else float('nan'):.6f}")
    return model, curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--held-out-trajectory-frac", type=float, default=0.25)
    parser.add_argument("--expanded-holdout-frac", type=float, default=0.2)
    parser.add_argument("--hidden-dim-full", type=int, default=64)
    parser.add_argument("--hidden-dim-cheap", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = load_split(args.train_dataset, args.held_out_trajectory_frac, args.expanded_holdout_frac, args.seed)
    print(f"[train_mpc_surrogate] n_train={split['n_train']} n_val={split['n_val']} "
          f"held_out_real_trajectories={split['held_out_traj_ids']}")

    full_model, full_curve = train_one(
        split["X_full_train"], split["J_train"], split["X_full_val"], split["J_val"],
        input_dim=split["X_full_train"].shape[1], hidden_dim=args.hidden_dim_full,
        n_epochs=args.n_epochs, seed=args.seed, label="full (comparator)",
    )
    full_model.feature_names = DEFAULT_INPUT_FEATURE_NAMES
    full_model.save(args.output_dir / "full_model.pt")
    (args.output_dir / "full_learning_curve.json").write_text(json.dumps(full_curve))

    cheap_model, cheap_curve = train_one(
        split["X_cheap_train"], split["J_train"], split["X_cheap_val"], split["J_val"],
        input_dim=split["X_cheap_train"].shape[1], hidden_dim=args.hidden_dim_cheap,
        n_epochs=args.n_epochs, seed=args.seed, label="cheap (candidate)",
    )
    cheap_model.feature_names = CHEAP_INPUT_FEATURE_NAMES
    cheap_model.save(args.output_dir / "cheap_model.pt")
    (args.output_dir / "cheap_learning_curve.json").write_text(json.dumps(cheap_curve))

    np.savez(
        args.output_dir / "val_split.npz",
        region_val=split["region_val"], trajectory_id_val=split["trajectory_id_val"],
        contact_mode_val=split["contact_mode_val"], chain_rule_relative_error_val=split["chain_rule_relative_error_val"],
        step_index_val=split["step_index_val"],
    )
    print(f"[train_mpc_surrogate] saved full_model.pt, cheap_model.pt to {args.output_dir}")


if __name__ == "__main__":
    main()
