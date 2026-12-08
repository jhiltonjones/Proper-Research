"""Bounded residual-learning study (2026-12-07, third follow-up
directive). Runs entirely against the EXISTING `full_campaign/
pooled.npz` -- no new geometry generation, no new simulation.

Addresses, in order:

  1. A capacity/overfitting sanity check: can the existing full-geometry
     architecture even FIT a small, fixed set of matched configurations
     across a couple of geometries? This is an implementation check
     (features, normalization, targets, optimization), run BEFORE any
     claim about data volume being the limiting factor.
  2. A residual model: freeze an EXISTING geometry-blind checkpoint,
     train a geometry-conditioned head to predict ONLY
     `J_label - J_blind`, with its output layer zero-initialized so the
     model's prediction at epoch 0 is EXACTLY the frozen baseline
     (verified numerically, not assumed).
  3. Residual weight-decay selection using VALIDATION data only (never
     test), then a matched-training-budget, multi-seed comparison of
     frozen-baseline vs. direct full-geometry vs. residual.
  4. Displacement error, matched-configuration geometry differences, and
     a weak-contact-specific breakdown for all three.

Leakage discipline for THIS new model-selection decision (residual vs.
direct): every number reported from the TEST or EXTRAPOLATION groups
here is run on data this project has already inspected in aggregate
(Phase 5's own comparison_results.json), so it is reported as
EXPLORATORY for the residual design specifically, not a fresh
confirmation -- a genuinely fresh confirmatory run needs new geometries/
configurations, which this directive explicitly pauses. That gap is
reported honestly, not silently closed with recycled data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from proper_research.learning.baselines import frobenius_errors_by_column_group, wrong_direction_fraction
from proper_research.learning.displacement_metrics import evaluate_displacement_errors
from proper_research.learning.feature_schema import scale_jacobian
from proper_research.learning.geometry_jacobian_model import GeometryJacobianModel
from proper_research.learning.jacobian_model import MLPJacobianModel, train
from proper_research.learning.scripts.contact_location_diagnostic import (
    classify, compute_per_sample_contact_location,
)
from proper_research.learning.scripts.train_and_compare_full_geometry_study import (
    GeometryResources, _reconstruct_p7, build_feature_matrices,
)

REAL_LUMEN_FILE = "vessel_lumen_robot_frame_NEW_2026-11-24.json"


def zero_init_last_layer(model: GeometryJacobianModel) -> None:
    last_linear = model.net.head[-1]
    assert isinstance(last_linear, nn.Linear)
    with torch.no_grad():
        last_linear.weight.zero_()
        last_linear.bias.zero_()


def capacity_check(feats, mask, *, n_epochs: int = 3000) -> dict:
    """Drive TRAIN loss on a small fixed subset toward zero. No val, no
    early stopping -- a pure fit-capacity check, not a generalization
    claim."""
    X = feats["X_full_geom"][mask]
    J = feats["J"][mask]
    model = GeometryJacobianModel(cheap_dim=feats["X_blind"].shape[1], seed=0)
    J_scaled = scale_jacobian(J)
    model.fit_normalization(X, J_scaled)
    curve = train(model, X, J_scaled, n_epochs=n_epochs, seed=0, early_stopping=False)
    J_pred = model.predict_jacobian(X)
    joint_err, ins_err = frobenius_errors_by_column_group(J_pred, J)
    return {
        "n_samples": int(mask.sum()),
        "n_epochs": n_epochs,
        "final_train_mse_standardized": curve[-1]["train_mse_standardized"],
        "joint_rel_frobenius_median_ON_TRAIN": float(np.median(joint_err)),
        "insertion_rel_frobenius_median_ON_TRAIN": float(np.median(ins_err)),
        "learning_curve_every_200th_epoch": [
            {"epoch": r["epoch"], "train_mse_standardized": r["train_mse_standardized"]}
            for r in curve[::200]
        ],
    }


def train_residual(
    feats, blind_model: MLPJacobianModel, train_mask, val_mask, *,
    weight_decay: float, n_epochs: int, seed: int,
) -> tuple[GeometryJacobianModel, dict]:
    X_full_train, X_blind_train, J_train = feats["X_full_geom"][train_mask], feats["X_blind"][train_mask], feats["J"][train_mask]
    X_full_val, X_blind_val, J_val = feats["X_full_geom"][val_mask], feats["X_blind"][val_mask], feats["J"][val_mask]

    J_blind_pred_train = blind_model.predict_jacobian(X_blind_train)
    J_blind_pred_val = blind_model.predict_jacobian(X_blind_val)

    residual_scaled_train = scale_jacobian(J_train) - scale_jacobian(J_blind_pred_train)
    residual_scaled_val = scale_jacobian(J_val) - scale_jacobian(J_blind_pred_val)

    model = GeometryJacobianModel(cheap_dim=feats["X_blind"].shape[1], seed=seed, weight_decay=weight_decay)
    model.fit_normalization(X_full_train, residual_scaled_train)
    zero_init_last_layer(model)
    model.y_mean[:] = 0.0  # forces init prediction == frozen baseline EXACTLY (see module docstring point 2)

    # Verify BEFORE training, not assumed.
    probe_X = X_full_train[:3]
    residual_at_init = model.predict_jacobian(probe_X)
    assert np.allclose(residual_at_init, 0.0, atol=1e-10), (
        f"residual model's init prediction is not exactly zero: max={np.abs(residual_at_init).max()}"
    )

    curve = train(
        model, X_full_train, residual_scaled_train, n_epochs=n_epochs, seed=seed,
        X_val=X_full_val, J_scaled_val=residual_scaled_val,
    )
    best_val = min((r["val_mse_standardized"] for r in curve if "val_mse_standardized" in r), default=float("inf"))
    return model, {"best_val_residual_mse_standardized": best_val, "zero_init_verified": True,
                   "zero_init_max_abs_at_init": float(np.abs(residual_at_init).max())}


def predict_residual_combined(residual_model: GeometryJacobianModel, blind_model: MLPJacobianModel,
                               X_full_geom: np.ndarray, X_blind: np.ndarray) -> np.ndarray:
    return blind_model.predict_jacobian(X_blind) + residual_model.predict_jacobian(X_full_geom)


def eval_group(J_pred, J_true) -> dict:
    if len(J_true) == 0:
        return {"n": 0, "joint_rel_frobenius_median": None, "insertion_rel_frobenius_median": None,
                "wrong_direction_fraction": None}
    joint_err, ins_err = frobenius_errors_by_column_group(J_pred, J_true)
    return {
        "n": int(J_pred.shape[0]),
        "joint_rel_frobenius_median": float(np.median(joint_err)) if len(joint_err) else None,
        "insertion_rel_frobenius_median": float(np.median(ins_err)) if len(ins_err) else None,
        "wrong_direction_fraction": wrong_direction_fraction(J_pred, J_true),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-npz", type=Path, required=True)
    parser.add_argument("--lumen-dir", type=Path, required=True)
    parser.add_argument("--split-assignment", type=Path, required=True)
    parser.add_argument("--existing-training-dir", type=Path, required=True,
                         help="dir with geometry_blind_seed*.pt / geometry_full_seed*.pt from the prior Phase 5 run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--wd-candidates", type=float, nargs="+", default=[0.0, 1e-4, 1e-3, 1e-2])
    parser.add_argument("--capacity-check-tags", type=str, nargs=2, default=["mg_a65_L_mid_r6", "mg_a65_R_mid_r6"])
    parser.add_argument("--capacity-check-epochs", type=int, default=3000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(args.split_assignment.read_text())
    d = np.load(args.pooled_npz, allow_pickle=True)
    resources = GeometryResources(args.lumen_dir, args.insertion_max_m)
    feats = build_feature_matrices(d, resources, REAL_LUMEN_FILE)
    feats["layout"] = {"names": list(d["layout_names"]), "start": d["layout_start"], "end": d["layout_end"]}
    feats["X_full_raw"] = d["X"]

    tags = feats["tags"]
    train_mask = np.isin(tags, split["train"])
    val_mask = np.isin(tags, split["val"])
    test_mask = np.isin(tags, split["test"])
    extrap_mask = np.isin(tags, split["extrapolation"])

    report: dict = {}

    # ---- 1. Capacity/overfit check: 2 train geometries with heavy stem contact ----
    print("[residual_study] running capacity check...")
    capacity_tags = args.capacity_check_tags
    capacity_mask = np.isin(tags, capacity_tags)
    report["capacity_check"] = capacity_check(feats, capacity_mask, n_epochs=args.capacity_check_epochs)
    report["capacity_check"]["tags_used"] = capacity_tags
    print(f"[residual_study] capacity check: {report['capacity_check']['joint_rel_frobenius_median_ON_TRAIN']:.4f} "
          f"joint-rel-error on its OWN {int(capacity_mask.sum())} training samples after "
          f"{report['capacity_check']['n_epochs']} epochs")

    # ---- 2+3. Weight-decay selection on VAL only ----
    print("[residual_study] weight-decay sweep (train=train geometries, select on val geometries)...")
    blind_seed0 = MLPJacobianModel.load(args.existing_training_dir / "geometry_blind_seed0.pt")
    wd_results = []
    for wd in args.wd_candidates:
        model, info = train_residual(feats, blind_seed0, train_mask, val_mask,
                                      weight_decay=wd, n_epochs=args.n_epochs, seed=0)
        J_pred_val = predict_residual_combined(model, blind_seed0, feats["X_full_geom"][val_mask], feats["X_blind"][val_mask])
        val_metrics = eval_group(J_pred_val, feats["J"][val_mask])
        wd_results.append({"weight_decay": wd, "val_joint_rel_frobenius_median": val_metrics["joint_rel_frobenius_median"],
                            **info})
        print(f"[residual_study] wd={wd}: val_joint_rel_frobenius_median={val_metrics['joint_rel_frobenius_median']:.4f}")
    best_wd = min(wd_results, key=lambda r: r["val_joint_rel_frobenius_median"])["weight_decay"]
    report["weight_decay_sweep"] = {"candidates": wd_results, "selected_weight_decay": best_wd}
    print(f"[residual_study] selected weight_decay={best_wd} (lowest VAL joint error)")

    # ---- 4. Final multi-seed comparison: frozen blind / direct full / residual ----
    print("[residual_study] final multi-seed comparison...")
    contact_diag = compute_per_sample_contact_location(args.pooled_npz)
    weak_thr = max(float(np.percentile(contact_diag["total_force_abs_sum_N"], 50)), 1e-6)
    contact_labels = classify(contact_diag["total_force_abs_sum_N"], contact_diag["stem_force_abs_sum_N"], weak_thr, 0.10)

    groups = {"val": val_mask, "test": test_mask, "extrapolation": extrap_mask}
    per_seed_results = {"geometry_blind": [], "geometry_full_direct": [], "geometry_residual": []}
    residual_models = {}

    for seed in args.seeds:
        blind = MLPJacobianModel.load(args.existing_training_dir / f"geometry_blind_seed{seed}.pt")
        direct_full = GeometryJacobianModel.load(args.existing_training_dir / f"geometry_full_seed{seed}.pt")
        residual_model, resid_info = train_residual(feats, blind, train_mask, val_mask,
                                                      weight_decay=best_wd, n_epochs=args.n_epochs, seed=seed)
        residual_model.save(args.output_dir / f"geometry_residual_seed{seed}.pt")
        residual_models[seed] = residual_model

        preds = {
            "geometry_blind": blind.predict_jacobian(feats["X_blind"]),
            "geometry_full_direct": direct_full.predict_jacobian(feats["X_full_geom"]),
            "geometry_residual": predict_residual_combined(residual_model, blind, feats["X_full_geom"], feats["X_blind"]),
        }
        seed_report = {"seed": seed, "zero_init_check": resid_info, "groups": {}}
        for gname, gmask in groups.items():
            seed_report["groups"][gname] = {
                name: eval_group(pred[gmask], feats["J"][gmask]) for name, pred in preds.items()
            }
        # weak-contact-specific breakdown (test+val pooled, per directive item 5)
        contact_group_mask = val_mask | test_mask
        weak_mask = contact_group_mask & (contact_labels == "weak_contact")
        stem_mask_ = contact_group_mask & (contact_labels == "stem_contact")
        tip_mask_ = contact_group_mask & (contact_labels == "tip_dominated")
        seed_report["by_contact_location"] = {
            cname: {name: eval_group(pred[cmask], feats["J"][cmask]) for name, pred in preds.items()}
            for cname, cmask in (("weak_contact", weak_mask), ("tip_dominated", tip_mask_), ("stem_contact", stem_mask_))
        }
        for name in per_seed_results:
            per_seed_results[name].append(seed_report["groups"])
        report.setdefault("per_seed_detail", []).append(seed_report)
        print(f"[residual_study] seed={seed} done: "
              f"test joint medians blind={seed_report['groups']['test']['geometry_blind']['joint_rel_frobenius_median']:.4f} "
              f"direct_full={seed_report['groups']['test']['geometry_full_direct']['joint_rel_frobenius_median']:.4f} "
              f"residual={seed_report['groups']['test']['geometry_residual']['joint_rel_frobenius_median']:.4f}")

    # ---- 5. Displacement probe + matched-config check (seed 0 models only, bounded) ----
    print("[residual_study] displacement probe + matched-config check (seed 0)...")
    blind0 = MLPJacobianModel.load(args.existing_training_dir / "geometry_blind_seed0.pt")
    direct0 = GeometryJacobianModel.load(args.existing_training_dir / "geometry_full_seed0.pt")
    residual0 = residual_models[0]

    rng = np.random.default_rng(3)
    disp_report = {}
    for name, pred_fn in (
        ("geometry_blind", lambda idx: blind0.predict_jacobian(feats["X_blind"][idx])),
        ("geometry_full_direct", lambda idx: direct0.predict_jacobian(feats["X_full_geom"][idx])),
        ("geometry_residual", lambda idx: predict_residual_combined(residual0, blind0, feats["X_full_geom"][idx], feats["X_blind"][idx])),
    ):
        idx = np.where(test_mask)[0]
        tags_test = feats["tags"][idx]
        abs_mm, rel = [], []
        for tag in sorted(set(tags_test)):
            tag_idx = idx[tags_test == tag]
            chosen = rng.choice(tag_idx, size=min(5, len(tag_idx)), replace=False)
            res = resources.get(tag, REAL_LUMEN_FILE)
            states7 = _reconstruct_p7(feats["X_full_raw"][chosen], feats["layout"]["names"], feats["layout"]["start"], feats["layout"]["end"])
            result = evaluate_displacement_errors(
                states7=states7, J_predicted=pred_fn(chosen), model=res["controller_pack"]["plant_model_owned"],
                adapter=res["controller_pack"]["plant_joint_adapter"], n_trials_per_sample=1, horizon_steps=1, seed=0,
            )
            abs_mm.append(result.abs_error_mm.reshape(-1))
            rel.append(result.relative_error.reshape(-1))
        abs_mm, rel = np.concatenate(abs_mm), np.concatenate(rel)
        disp_report[name] = {"n": int(abs_mm.size), "abs_error_mm_median": float(np.nanmedian(abs_mm)),
                              "abs_error_mm_p90": float(np.nanpercentile(abs_mm, 90)),
                              "relative_error_median": float(np.nanmedian(rel))}
        print(f"[residual_study] displacement {name}: {disp_report[name]}")
    report["displacement_probe_test"] = disp_report

    # matched-config: same 4 shared suffixes as matched_config_probe_full_geometry.py
    traj_ids = d["trajectory_id"]
    suffixes_all = np.array([str(t).split("__", 1)[1] for t in traj_ids])
    probe_suffixes = sorted(set(suffixes_all))[:4]
    matched_report = []
    for suf in probe_suffixes:
        match_idx = np.where(suffixes_all == suf)[0]
        J_true_norms = np.linalg.norm(feats["J"][match_idx][:, :, :6], axis=(1, 2))
        pred_direct = direct0.predict_jacobian(feats["X_full_geom"][match_idx])
        pred_residual = predict_residual_combined(residual0, blind0, feats["X_full_geom"][match_idx], feats["X_blind"][match_idx])
        pred_blind = blind0.predict_jacobian(feats["X_blind"][match_idx])
        matched_report.append({
            "suffix": suf, "n_geometries": int(len(match_idx)),
            "true_norm_std": float(np.std(J_true_norms)),
            "blind_pred_norm_std": float(np.std(np.linalg.norm(pred_blind[:, :, :6], axis=(1, 2)))),
            "direct_pred_norm_std": float(np.std(np.linalg.norm(pred_direct[:, :, :6], axis=(1, 2)))),
            "residual_pred_norm_std": float(np.std(np.linalg.norm(pred_residual[:, :, :6], axis=(1, 2)))),
            "corr_true_vs_residual": float(np.corrcoef(J_true_norms, np.linalg.norm(pred_residual[:, :, :6], axis=(1, 2)))[0, 1]),
        })
        print(f"[residual_study] matched-config {suf}: {matched_report[-1]}")
    report["matched_config_check"] = matched_report

    out_path = args.output_dir / "residual_study_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"[residual_study] DONE -> {out_path}")


if __name__ == "__main__":
    main()
