"""CLI: train and compare THREE cheap-input Jacobian-model variants on the
pooled synthetic-bend contact dataset, to measure whether the new,
solve-free geometry descriptor (``geom_nominal_clearance_m``,
``geom_local_radius_m`` -- see ``feature_schema.LumenGeometryCache``,
added 2026-12-07) actually resolves the cross-geometry ambiguity found in
``PROVENANCE_MANIFEST.md`` SS10.2 (the original cheap input set is
bit-identical across geometries at matched ``(q, L)``).

Reuses ``train_contact_surrogate.load_split`` UNCHANGED (same held-out-
trajectory/expanded-holdout logic, same seed) so all three variants below
see IDENTICAL train/val splits; same ``hidden_dim``/``n_epochs``/``seed``
defaults as ``train_contact_surrogate.py`` so the training BUDGET is also
identical -- only the input feature set differs between variants (a),
(b); variant (c) additionally differs in which SAMPLES it trains on (one
geometry's own data only), by definition of "separate per-geometry
model."

Variants:
  (a) geometry-BLIND pooled: CHEAP_INPUT_FEATURE_NAMES on the pooled
      (all-geometry) train set -- the existing, ambiguous baseline,
      retrained fresh here (not reusing the older checkpoint) so its
      split/budget are provably identical to (b), not just similar.
  (b) geometry-CONDITIONED pooled: GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES
      (CHEAP + the 2 new Tier-A2 columns) on the SAME pooled train set.
  (c) per-geometry: one independent model per geometry, each trained
      ONLY on that geometry's own (unaugmented, un-pooled) train npz --
      CHEAP_INPUT_FEATURE_NAMES is sufficient here since there is no
      cross-geometry ambiguity within a single geometry's own data.

All three are evaluated, after training, on each geometry's own held-out
TEST set (pooled test.npz filtered by trajectory_id prefix for (a)/(b);
each geometry's own un-pooled test npz for (c)), using actuator-scaled
displacement error (not Frobenius norm alone) -- see
``evaluate_geometry_conditioned_surrogate.py``, which this script does
not duplicate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES,
    scale_jacobian,
)
from proper_research.learning.jacobian_model import MLPJacobianModel, train
from proper_research.learning.scripts.train_contact_surrogate import load_split, _best_val_loss


def train_one(X_train, J_train, X_val, J_val, *, hidden_dim, n_epochs, seed, label):
    model = MLPJacobianModel(input_dim=X_train.shape[1], hidden_dim=hidden_dim, seed=seed, device="cpu")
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
    print(f"[train_geometry_conditioned_surrogate] {label}: best epoch {best_epoch}/{n_epochs} val={best_val:.6f}")
    return model, curve, best_val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-train-dataset", type=Path, required=True,
                         help="Augmented (has geom_* columns) pooled synthbend train.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-geometry-train", type=str, nargs="+", default=[],
                         help="tag=path pairs, e.g. synthbend15deg=.../train_synthbend15deg/dataset.npz "
                              "(unaugmented, un-pooled, single-geometry train sets)")
    parser.add_argument("--held-out-trajectory-frac", type=float, default=0.25)
    parser.add_argument("--expanded-holdout-frac", type=float, default=0.2)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = load_split(args.pooled_train_dataset, args.held_out_trajectory_frac, args.expanded_holdout_frac, args.seed)
    assert "X_geomcond_train" in split, (
        f"{args.pooled_train_dataset} has no geom_* columns -- run "
        "augment_dataset_with_geometry_features.py on it first."
    )
    print(f"[train_geometry_conditioned_surrogate] pooled: n_train={split['n_train']} n_val={split['n_val']}")

    blind_model, blind_curve, blind_val = train_one(
        split["X_cheap_train"], split["J_train"], split["X_cheap_val"], split["J_val"],
        hidden_dim=args.hidden_dim, n_epochs=args.n_epochs, seed=args.seed, label="(a) geometry-blind pooled",
    )
    blind_model.feature_names = CHEAP_INPUT_FEATURE_NAMES
    blind_model.save(args.output_dir / "pooled_geometry_blind.pt")
    (args.output_dir / "pooled_geometry_blind_curve.json").write_text(json.dumps(blind_curve))

    cond_model, cond_curve, cond_val = train_one(
        split["X_geomcond_train"], split["J_train"], split["X_geomcond_val"], split["J_val"],
        hidden_dim=args.hidden_dim, n_epochs=args.n_epochs, seed=args.seed, label="(b) geometry-conditioned pooled",
    )
    cond_model.feature_names = GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES
    cond_model.save(args.output_dir / "pooled_geometry_conditioned.pt")
    (args.output_dir / "pooled_geometry_conditioned_curve.json").write_text(json.dumps(cond_curve))

    per_geometry_report = {}
    for pair in args.per_geometry_train:
        tag, path_str = pair.split("=", 1)
        geo_split = load_split(Path(path_str), args.held_out_trajectory_frac, args.expanded_holdout_frac, args.seed)
        geo_model, geo_curve, geo_val = train_one(
            geo_split["X_cheap_train"], geo_split["J_train"], geo_split["X_cheap_val"], geo_split["J_val"],
            hidden_dim=args.hidden_dim, n_epochs=args.n_epochs, seed=args.seed, label=f"(c) per-geometry {tag}",
        )
        geo_model.feature_names = CHEAP_INPUT_FEATURE_NAMES
        geo_model.save(args.output_dir / f"per_geometry_{tag}.pt")
        (args.output_dir / f"per_geometry_{tag}_curve.json").write_text(json.dumps(geo_curve))
        per_geometry_report[tag] = {"n_train": geo_split["n_train"], "n_val": geo_split["n_val"], "best_val_mse_standardized": geo_val}

    report = {
        "pooled_n_train": split["n_train"], "pooled_n_val": split["n_val"],
        "pooled_geometry_blind_best_val_mse_standardized": blind_val,
        "pooled_geometry_conditioned_best_val_mse_standardized": cond_val,
        "per_geometry": per_geometry_report,
        "hidden_dim": args.hidden_dim, "n_epochs": args.n_epochs, "seed": args.seed,
    }
    (args.output_dir / "training_report.json").write_text(json.dumps(report, indent=2))
    print(f"[train_geometry_conditioned_surrogate] wrote report to {args.output_dir / 'training_report.json'}")


if __name__ == "__main__":
    main()
