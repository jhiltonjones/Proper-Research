"""Phase 6 deliverable: matched-configuration probe for the full-geometry
study. The campaign dataset's samples are matched BY CONSTRUCTION (one
shared (q, insertion) sample set solved against every geometry -- see
``generate_full_geometry_contact_dataset.py``'s docstring), so for the
SAME commanded configuration this reports whether (a) the TRUE Jacobian
genuinely varies across geometries (confirming geometry matters at all)
and (b) whether each candidate model's PREDICTED Jacobian tracks that
variation, or collapses toward a near-constant prediction regardless of
which geometry is queried.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.geometry_jacobian_model import GeometryJacobianModel, assemble_geometry_input_row
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.learning.scripts.train_and_compare_full_geometry_study import GeometryResources, build_feature_matrices


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-npz", type=Path, required=True)
    parser.add_argument("--lumen-dir", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-suffixes", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    real_lumen_file = "vessel_lumen_robot_frame_NEW_2026-11-24.json"

    d = np.load(args.pooled_npz, allow_pickle=True)
    resources = GeometryResources(args.lumen_dir, args.insertion_max_m)
    feats = build_feature_matrices(d, resources, real_lumen_file)

    traj_ids = d["trajectory_id"]
    suffixes = sorted(set(str(t).split("__", 1)[1] for t in traj_ids))[: args.n_suffixes]

    blind = MLPJacobianModel.load(args.training_dir / "geometry_blind_seed0.pt")
    full = GeometryJacobianModel.load(args.training_dir / "geometry_full_seed0.pt")

    report = {"suffixes": suffixes, "per_suffix": []}
    for suffix in suffixes:
        matches = [i for i, t in enumerate(traj_ids) if str(t).endswith(f"__{suffix}")]
        rows = []
        for i in matches:
            tag = feats["tags"][i]
            J_true = feats["J"][i]
            J_pred_blind = blind.predict_jacobian(feats["X_blind"][i][None, :])[0]
            J_pred_full = full.predict_jacobian(feats["X_full_geom"][i][None, :])[0]
            rows.append({
                "tag": str(tag),
                "J_true_joint_norm": float(np.linalg.norm(J_true[:, :6])),
                "J_pred_blind_joint_norm": float(np.linalg.norm(J_pred_blind[:, :6])),
                "J_pred_full_joint_norm": float(np.linalg.norm(J_pred_full[:, :6])),
            })
        true_norms = np.array([r["J_true_joint_norm"] for r in rows])
        blind_norms = np.array([r["J_pred_blind_joint_norm"] for r in rows])
        full_norms = np.array([r["J_pred_full_joint_norm"] for r in rows])
        report["per_suffix"].append({
            "suffix": suffix, "n_geometries": len(rows), "rows": rows,
            "true_norm_std_over_geometries": float(np.std(true_norms)),
            "blind_pred_norm_std_over_geometries": float(np.std(blind_norms)),
            "full_pred_norm_std_over_geometries": float(np.std(full_norms)),
            "true_vs_full_pred_correlation": (
                float(np.corrcoef(true_norms, full_norms)[0, 1]) if len(rows) > 2 else None
            ),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_suffix"}, indent=2))
    for entry in report["per_suffix"]:
        print(f"suffix={entry['suffix']} n_geom={entry['n_geometries']} "
              f"true_std={entry['true_norm_std_over_geometries']:.5f} "
              f"blind_pred_std={entry['blind_pred_norm_std_over_geometries']:.5f} "
              f"full_pred_std={entry['full_pred_norm_std_over_geometries']:.5f} "
              f"corr(true,full_pred)={entry['true_vs_full_pred_correlation']}")


if __name__ == "__main__":
    main()
