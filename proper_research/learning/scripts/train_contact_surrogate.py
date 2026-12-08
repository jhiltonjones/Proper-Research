"""CLI: train the full-feature (comparator) and cheap-input (candidate)
contact-aware Jacobian models on the contact MPC-envelope TRAIN set, with
an internal validation split used ONLY for model selection -- never
touches ``test_contact.npz``/``test.npz``, which this script does not
even load.

Extends ``train_mpc_surrogate.py`` (same split method, same
``MLPJacobianModel``/``train`` infra, unmodified) with the task's
explicit requirement to compare training the cheap-input contact model
FROM SCRATCH against INITIALIZING from the existing no-contact
``cheap_model.pt`` checkpoint (``runs/mpc_surrogate_v1/cheap_model.pt``),
selecting between the two by validation loss only -- never by which one
"should" win a priori. Both variants share the same train/val split,
hidden_dim, epoch budget, and seed; only the initial weights differ.

Checkpoint binding: every saved contact checkpoint's companion
``*_manifest.json`` records the exact dataset path (which itself encodes
the lumen file / plan / insertion_max_m used to generate it -- see
``runs/contact_provenance_v1/PROVENANCE_MANIFEST.md``), so a checkpoint
is never loadable without knowing which vessel geometry/calibration it is
valid for.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    DEFAULT_INPUT_FEATURE_NAMES,
    GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES,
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
    n_holdout = max(1, int(len(real_traj_ids) * held_out_traj_frac)) if real_traj_ids else 0
    held_out_traj_ids = set(rng.choice(real_traj_ids, size=n_holdout, replace=False)) if n_holdout else set()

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

    out = {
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
    # Additive, backward-compatible: only present when this dataset was
    # produced by augment_dataset_with_geometry_features.py (2026-12-07).
    # Datasets without these 2 columns are completely unaffected.
    if "geom_nominal_clearance_m" in layout_names:
        geom_cols = _column_indices(
            GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES, layout_names, d["layout_start"], d["layout_end"]
        )
        out["X_geomcond_train"] = X_full[train_mask][:, geom_cols] / scale_full[geom_cols]
        out["X_geomcond_val"] = X_full[val_mask][:, geom_cols] / scale_full[geom_cols]
    return out


def _best_val_loss(curve: list[dict[str, float]]) -> float:
    val_losses = [r["val_mse_standardized"] for r in curve if "val_mse_standardized" in r]
    return min(val_losses) if val_losses else float("inf")


def train_one(model: MLPJacobianModel, X_train, J_train, X_val, J_val, *, n_epochs, seed, label):
    J_scaled_train = scale_jacobian(J_train)
    J_scaled_val = scale_jacobian(J_val)
    model.fit_normalization(X_train, J_scaled_train)
    curve = train(
        model, X_train, J_scaled_train, n_epochs=n_epochs, batch_size=64, lr=1e-3, seed=seed,
        X_val=X_val, J_scaled_val=J_scaled_val,
    )
    best_val = _best_val_loss(curve)
    val_losses = [r["val_mse_standardized"] for r in curve if "val_mse_standardized" in r]
    best_epoch = int(np.argmin(val_losses)) if val_losses else -1
    print(f"[train_contact_surrogate] {label}: best epoch {best_epoch}/{n_epochs}, "
          f"train={curve[best_epoch]['train_mse_standardized']:.6f} val={best_val:.6f}")
    return model, curve, best_val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-contact-cheap-checkpoint", type=Path, default=Path("proper_research/learning/runs/mpc_surrogate_v1/cheap_model.pt"))
    parser.add_argument("--held-out-trajectory-frac", type=float, default=0.25)
    parser.add_argument("--expanded-holdout-frac", type=float, default=0.2)
    parser.add_argument("--hidden-dim-full", type=int, default=64)
    parser.add_argument("--hidden-dim-cheap", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = load_split(args.train_dataset, args.held_out_trajectory_frac, args.expanded_holdout_frac, args.seed)
    print(f"[train_contact_surrogate] n_train={split['n_train']} n_val={split['n_val']} "
          f"held_out_real_trajectories={split['held_out_traj_ids']}")

    # --- Full-feature comparator (same role as the no-contact phase: an
    # upper bound using every Tier A+B feature, never deployed online). ---
    full_model, full_curve, full_best_val = train_one(
        MLPJacobianModel(input_dim=split["X_full_train"].shape[1], hidden_dim=args.hidden_dim_full, seed=args.seed, device="cpu"),
        split["X_full_train"], split["J_train"], split["X_full_val"], split["J_val"],
        n_epochs=args.n_epochs, seed=args.seed, label="full (comparator)",
    )
    full_model.feature_names = DEFAULT_INPUT_FEATURE_NAMES
    full_model.save(args.output_dir / "full_model.pt")
    (args.output_dir / "full_learning_curve.json").write_text(json.dumps(full_curve))

    # --- Cheap-input candidate, variant A: from scratch. ---
    cheap_scratch, scratch_curve, scratch_best_val = train_one(
        MLPJacobianModel(input_dim=split["X_cheap_train"].shape[1], hidden_dim=args.hidden_dim_cheap, seed=args.seed, device="cpu"),
        split["X_cheap_train"], split["J_train"], split["X_cheap_val"], split["J_val"],
        n_epochs=args.n_epochs, seed=args.seed, label="cheap (from scratch)",
    )
    cheap_scratch.feature_names = CHEAP_INPUT_FEATURE_NAMES
    cheap_scratch.save(args.output_dir / "cheap_model_scratch.pt")
    (args.output_dir / "cheap_scratch_learning_curve.json").write_text(json.dumps(scratch_curve))

    # --- Cheap-input candidate, variant B: initialized from the existing
    # no-contact checkpoint, then continued training on contact data.
    # Only valid if that checkpoint's input_dim/feature_names match this
    # phase's cheap feature set exactly (CHEAP_INPUT_FEATURE_NAMES is
    # unchanged between no-contact and contact phases -- see
    # feature_schema.py -- so this should always hold; asserted, not
    # assumed). ---
    init_best_val = float("inf")
    cheap_initialized = None
    init_curve = None
    if args.no_contact_cheap_checkpoint.exists():
        cheap_initialized = MLPJacobianModel.load(args.no_contact_cheap_checkpoint, device="cpu")
        assert cheap_initialized.feature_names == CHEAP_INPUT_FEATURE_NAMES, (
            f"no-contact checkpoint feature_names {cheap_initialized.feature_names} != "
            f"this phase's CHEAP_INPUT_FEATURE_NAMES {CHEAP_INPUT_FEATURE_NAMES}; refusing to initialize from a mismatched checkpoint."
        )
        assert cheap_initialized.input_dim == split["X_cheap_train"].shape[1]
        cheap_initialized, init_curve, init_best_val = train_one(
            cheap_initialized, split["X_cheap_train"], split["J_train"], split["X_cheap_val"], split["J_val"],
            n_epochs=args.n_epochs, seed=args.seed, label="cheap (initialized from no-contact checkpoint)",
        )
        cheap_initialized.feature_names = CHEAP_INPUT_FEATURE_NAMES
        cheap_initialized.save(args.output_dir / "cheap_model_initialized.pt")
        (args.output_dir / "cheap_initialized_learning_curve.json").write_text(json.dumps(init_curve))
    else:
        print(f"[train_contact_surrogate] no-contact checkpoint {args.no_contact_cheap_checkpoint} not found -- skipping initialized variant.")

    # --- Select by validation loss only. ---
    if init_best_val < scratch_best_val:
        selected_name, selected_path, selected_val = "initialized", "cheap_model_initialized.pt", init_best_val
    else:
        selected_name, selected_path, selected_val = "scratch", "cheap_model_scratch.pt", scratch_best_val
    import shutil
    shutil.copy(args.output_dir / selected_path, args.output_dir / "cheap_model.pt")

    selection_report = {
        "scratch_best_val_mse_standardized": scratch_best_val,
        "initialized_best_val_mse_standardized": init_best_val if cheap_initialized is not None else None,
        "selected": selected_name,
        "selected_checkpoint": "cheap_model.pt",
        "selection_rule": "lower val_mse_standardized wins; ties broken toward scratch",
        "no_contact_checkpoint_used": str(args.no_contact_cheap_checkpoint) if cheap_initialized is not None else None,
        "full_comparator_best_val_mse_standardized": full_best_val,
    }
    (args.output_dir / "cheap_model_selection.json").write_text(json.dumps(selection_report, indent=2))
    print(f"[train_contact_surrogate] SELECTED cheap variant: {selected_name} "
          f"(scratch val={scratch_best_val:.6f}, initialized val={init_best_val:.6f}) -> cheap_model.pt")

    np.savez(
        args.output_dir / "val_split.npz",
        region_val=split["region_val"], trajectory_id_val=split["trajectory_id_val"],
        contact_mode_val=split["contact_mode_val"], chain_rule_relative_error_val=split["chain_rule_relative_error_val"],
        step_index_val=split["step_index_val"],
    )
    (args.output_dir / "dataset_manifest.json").write_text(json.dumps({
        "train_dataset": str(args.train_dataset.resolve()),
        "note": "This checkpoint is bound to the geometry/calibration/plan documented in runs/contact_provenance_v1/PROVENANCE_MANIFEST.md -- see that dataset's own provenance.json for the exact lumen_file/insertion_max_m used.",
    }, indent=2))
    print(f"[train_contact_surrogate] saved full_model.pt, cheap_model_scratch.pt, cheap_model_initialized.pt, cheap_model.pt (selected) to {args.output_dir}")


if __name__ == "__main__":
    main()
