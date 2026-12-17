"""Equilibrium beam-SHAPE learning study (2026-12-13 directive, Phase 1
of the TD-MPC-inspired physics-informed model-based RL line of work).

Learns ``(q1..q6, L[, G]) -> P_beam`` (the full discretized equilibrium
centerline, beam-base frame, reported in millimetres) from the EXISTING
``geom_full_v1`` campaign (``full_campaign`` + ``config_coverage_v1``) --
``beam_node_positions_base_m`` is already a stored Tier-B feature of
every sample there (see ``PROVENANCE_MANIFEST.md`` SS13.1-13.2's data
audit); this script performs ZERO new nonlinear beam solves.

Four architectures, fixed inputs built once and reused across the whole
comparison (see ``beam_shape_features.py`` for exactly what each uses):

  F1  X_blind  -> tip only (3)             "tip-only baseline"
  F2  X_blind  -> all 10 nodes (30)        "full beam-shape model"
  F3  X_full_geom (+ full centerline enc.) -> all 10 nodes
  F4  X_blind + nominal physics features, RESIDUAL on the undeformed
      straight-beam shape -> all 10 nodes  "physics-informed model"

Plus two zero-training baselines everywhere: the deterministic
undeformed STRAIGHT BEAM (also the F4 residual's own baseline), and the
implicit "zero geometry-change" prediction any geometry-BLIND model
(F1, F2, or the straight baseline -- none depend on vessel geometry)
makes for free in the cross-vessel matched-config check.

No RL, MPC, or hardware work. Stops after this phase's deliverables.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.beam_shape_features import (
    N_NODES,
    compute_f4_physics_features_mm,
    extract_beam_shape_target_mm,
    scale_f4_physics_features,
)
from proper_research.learning.beam_shape_model import BeamShapeModel, train_beam_shape, zero_init_last_layer
from proper_research.learning.scripts.staged_config_coverage_study import (
    load_and_merge_existing_geometry_data, recover_config_split,
)
from proper_research.learning.scripts.train_and_compare_full_geometry_study import (
    GeometryResources, build_feature_matrices,
)

REAL_LUMEN_FILE = "vessel_lumen_robot_frame_NEW_2026-11-24.json"
CAPACITY_CHECK_TAGS = ("mg_a65_L_mid_r6", "mg_a65_R_mid_r6")
N_CROSS_VESSEL_PAIR_SAMPLES = 10


# ---------------------------------------------------------------- metrics

def node_errors_mm(P_pred: np.ndarray, P_true: np.ndarray) -> np.ndarray:
    return np.linalg.norm(P_pred - P_true, axis=2)  # (N, N_NODES)


def tip_errors_mm(P_pred: np.ndarray, P_true: np.ndarray) -> np.ndarray:
    return np.linalg.norm(P_pred[:, -1, :] - P_true[:, -1, :], axis=1)


def segment_lengths_mm(P: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(P, axis=1), axis=2)  # (N, N_NODES-1)


def summarize(err: np.ndarray) -> dict:
    flat = np.asarray(err, dtype=float).reshape(-1)
    flat = flat[~np.isnan(flat)]
    if flat.size == 0:
        return {"n": 0}
    return {
        "n": int(flat.size), "mean": float(np.mean(flat)), "median": float(np.median(flat)),
        "rms": float(np.sqrt(np.mean(flat ** 2))), "p95": float(np.percentile(flat, 95)),
        "max": float(np.max(flat)),
    }


def shape_error_relative_to_deformation(P_pred: np.ndarray, P_true: np.ndarray, P_straight: np.ndarray) -> dict:
    """||P_pred - P_true|| / ||P_true - P_straight|| per sample (all
    nodes pooled) -- how big the shape error is RELATIVE to how much the
    beam actually deformed from straight. Samples with near-zero true
    deformation are excluded (denominator floor) rather than silently
    producing a huge/undefined ratio."""
    err = np.linalg.norm((P_pred - P_true).reshape(len(P_true), -1), axis=1)
    deform = np.linalg.norm((P_true - P_straight).reshape(len(P_true), -1), axis=1)
    valid = deform > 1.0  # >1mm true deformation
    ratio = np.full(len(P_true), np.nan)
    ratio[valid] = err[valid] / deform[valid]
    return {"ratio": ratio, "n_valid": int(valid.sum()), "n_total": int(len(P_true)),
             "summary": summarize(ratio[valid]) if valid.any() else {"n": 0}}


def wall_clearance_mm(P: np.ndarray, resources: GeometryResources, real_lumen_file: str, tags: np.ndarray) -> np.ndarray:
    """Per-sample, per-node clearance (mm) of PREDICTED/TRUE node
    positions against each sample's own vessel wall (negative = past the
    wall). Solve-free query against the already-cached lumen geometry."""
    out = np.zeros((P.shape[0], P.shape[1]))
    for i in range(P.shape[0]):
        res = resources.get(tags[i], real_lumen_file)
        for k in range(P.shape[1]):
            clr, _rad = res["lumen_geom_cache"].query(P[i, k] / 1000.0)
            out[i, k] = clr * 1000.0
    return out


def contact_location_accuracy(pred_clearance_mm: np.ndarray, true_indicator: np.ndarray) -> dict:
    """``true_indicator`` (N, N_NODES) is the dataset's own
    ``contact_indicator_nodes`` label (>0 where the solver's smoothed
    barrier is active for that node). Predicted "in contact" = predicted
    clearance below a small positive threshold (0.5mm margin from the
    barrier's own near-zero onset). Reports precision/recall/accuracy of
    PREDICTED-shape-implied contact location against the true label --
    a genuinely different failure mode from node-position error alone."""
    pred_contact = pred_clearance_mm < 0.5
    true_contact = true_indicator > 1e-6
    tp = int(np.sum(pred_contact & true_contact))
    fp = int(np.sum(pred_contact & ~true_contact))
    fn = int(np.sum(~pred_contact & true_contact))
    tn = int(np.sum(~pred_contact & ~true_contact))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "accuracy": accuracy}


# ----------------------------------------------------------- feature build

def build_all_features(merged_existing: dict, fresh_d: dict, resources: GeometryResources, real_lumen_file: str) -> dict:
    feats_e = build_feature_matrices(merged_existing, resources, real_lumen_file)
    feats_f = build_feature_matrices(fresh_d, resources, real_lumen_file)
    tags_e, tags_f = feats_e["tags"], feats_f["tags"]

    f4_e = compute_f4_physics_features_mm(merged_existing, resources, real_lumen_file, tags_e, {})
    f4_f = compute_f4_physics_features_mm(fresh_d, resources, real_lumen_file, tags_f, {})
    X_physics_e = np.concatenate([feats_e["X_blind"], scale_f4_physics_features(f4_e)], axis=1)
    X_physics_f = np.concatenate([feats_f["X_blind"], scale_f4_physics_features(f4_f)], axis=1)

    P_e_mm = extract_beam_shape_target_mm(merged_existing)
    P_f_mm = extract_beam_shape_target_mm(fresh_d)

    return {
        "feats_e": feats_e, "feats_f": feats_f, "tags_e": tags_e, "tags_f": tags_f,
        "X_physics_e": X_physics_e, "X_physics_f": X_physics_f,
        "P_e_mm": P_e_mm, "P_f_mm": P_f_mm,
        "straight_e_mm": f4_e["nominal_nodes_mm"], "straight_f_mm": f4_f["nominal_nodes_mm"],
    }


# --------------------------------------------------------------- training

def train_one(name: str, X_train, y_train, X_val, y_val, *, seed: int, n_epochs: int, residual_baseline_train=None):
    output_dim = y_train.shape[1] if y_train.ndim == 2 else int(np.prod(y_train.shape[1:]))
    model = BeamShapeModel(input_dim=X_train.shape[1], output_dim=output_dim, seed=seed)
    if residual_baseline_train is not None:
        target_train = (y_train - residual_baseline_train).reshape(len(y_train), -1)
        model.fit_normalization(X_train, target_train, fit_y_mean=False)
        zero_init_last_layer(model)
        pred0 = model.predict_correction_mm(X_train[:5])
        assert np.allclose(pred0, 0.0, atol=1e-8), f"{name}: residual zero-init check failed, max={np.abs(pred0).max()}"
    else:
        target_train = y_train.reshape(len(y_train), -1)
        model.fit_normalization(X_train, target_train)
    target_val = None
    if X_val is not None:
        if residual_baseline_train is not None:
            raise ValueError("val residual baseline must be passed by caller already subtracted")
        target_val = y_val.reshape(len(y_val), -1)
    curve = train_beam_shape(model, X_train, target_train, n_epochs=n_epochs, seed=seed,
                              X_val=X_val, y_val_mm=target_val)
    return model, curve


def predict_shape(name: str, model: BeamShapeModel, X, *, residual_baseline=None, tip_only: bool) -> np.ndarray:
    out = model.predict_correction_mm(X)
    if residual_baseline is not None:
        out = out.reshape(residual_baseline.shape) + residual_baseline
    elif tip_only:
        out = out.reshape(-1, 1, 3)
    else:
        out = out.reshape(-1, N_NODES, 3)
    return out


def capacity_check(data: dict, *, n_epochs: int = 3000) -> dict:
    tags_e = data["tags_e"]
    mask = np.isin(tags_e, CAPACITY_CHECK_TAGS)
    report = {}
    specs = [
        ("F1_tip_only", data["feats_e"]["X_blind"][mask], data["P_e_mm"][mask][:, -1:, :], None, True),
        ("F2_full_shape", data["feats_e"]["X_blind"][mask], data["P_e_mm"][mask], None, False),
        ("F3_geom_cond", data["feats_e"]["X_full_geom"][mask], data["P_e_mm"][mask], None, False),
        ("F4_physics_residual", data["X_physics_e"][mask], data["P_e_mm"][mask], data["straight_e_mm"][mask], False),
    ]
    for name, X, y, baseline, tip_only in specs:
        model, curve = train_one(name, X, y, None, None, seed=0, n_epochs=n_epochs, residual_baseline_train=baseline)
        pred = predict_shape(name, model, X, residual_baseline=baseline, tip_only=tip_only)
        err = node_errors_mm(pred, y)
        report[name] = {"n_samples": int(mask.sum()), "final_train_mse_standardized": curve[-1]["train_mse_standardized"],
                         "node_error_mm": summarize(err)}
        print(f"[beam_shape_study] capacity check {name}: node_error_mm={report[name]['node_error_mm']}")
    return report


def cross_vessel_shape_check(data: dict, split: dict, heldout_suffixes: set, models: dict, rng: np.random.Generator) -> dict:
    """Matched-config cross-vessel SHAPE-difference check, mirroring
    ``staged_config_coverage_study.cross_vessel_difference_check`` but in
    position space. All 26 existing + 2 fresh geometries share the
    HELDOUT configs by construction."""
    feats_e, feats_f = data["feats_e"], data["feats_f"]
    tags_e, tags_f = data["tags_e"], data["tags_f"]
    from proper_research.learning.scripts.staged_config_coverage_study import recover_config_split  # noqa: F401
    suf_e = np.array([str(t).split("__", 1)[1] for t in feats_e["trajectory_id"]])
    suf_f = np.array([str(t).split("__", 1)[1] for t in feats_f["trajectory_id"]])

    per_model_err, per_model_tip_cos = {m: [] for m in models}, {m: [] for m in models}
    n_pairs_used = 0
    for suf in sorted(heldout_suffixes):
        idx_e = np.where(suf_e == suf)[0]
        idx_f = np.where(suf_f == suf)[0]
        all_idx = [("e", i) for i in idx_e] + [("f", i) for i in idx_f]
        if len(all_idx) < 2:
            continue
        n_pairs = min(N_CROSS_VESSEL_PAIR_SAMPLES, len(all_idx) * (len(all_idx) - 1) // 2)
        chosen = set()
        attempts = 0
        while len(chosen) < n_pairs and attempts < n_pairs * 10:
            attempts += 1
            a, b = rng.choice(len(all_idx), size=2, replace=False)
            chosen.add(tuple(sorted((a, b))))
        for a, b in chosen:
            src_a, ia = all_idx[a]
            src_b, ib = all_idx[b]
            P_true_a = (data["P_e_mm"][ia] if src_a == "e" else data["P_f_mm"][ia])
            P_true_b = (data["P_e_mm"][ib] if src_b == "e" else data["P_f_mm"][ib])
            dP_true = P_true_b - P_true_a
            for mname, getter in models.items():
                P_pred_a = getter(src_a, ia)
                P_pred_b = getter(src_b, ib)
                dP_pred = P_pred_b - P_pred_a
                rel_err = np.linalg.norm(dP_pred - dP_true) / max(np.linalg.norm(dP_true), 1e-9)
                per_model_err[mname].append(float(rel_err))
                tip_true, tip_pred = dP_true[-1], dP_pred[-1]
                nt, npred = np.linalg.norm(tip_true), np.linalg.norm(tip_pred)
                if nt > 1e-9 and npred > 1e-9:
                    per_model_tip_cos[mname].append(float(np.dot(tip_true, tip_pred) / (nt * npred)))
            n_pairs_used += 1

    report = {"n_configs_used": len(heldout_suffixes), "n_pairs_used": n_pairs_used}
    for m in models:
        errs, coss = per_model_err[m], per_model_tip_cos[m]
        report[m] = {
            "n_pair_evals": len(errs), "shape_diff_rel_frobenius_median": float(np.median(errs)) if errs else None,
            "n_tip_directional_evals": len(coss),
            "tip_diff_direction_cosine_median": float(np.median(coss)) if coss else None,
        }
    return report


def latency_benchmark(data: dict, models: dict, n_samples: int = 100) -> dict:
    tags_e = data["tags_e"]
    idx = np.arange(min(n_samples, len(tags_e)))
    report = {}
    for name, (X, predict_fn) in models.items():
        t0 = time.time()
        predict_fn(X[idx])
        dt = time.time() - t0
        report[name] = {"n": len(idx), "total_s": dt, "per_sample_ms": dt / len(idx) * 1000.0}
    return report


# ------------------------------------------------------------------ main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-campaign-pooled", type=Path, required=True)
    parser.add_argument("--config-coverage-root", type=Path, required=True)
    parser.add_argument("--split-assignment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--capacity-epochs", type=int, default=3000)
    parser.add_argument("--skip-capacity-check", action="store_true")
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
    print("[beam_shape_study] building features (one-time geometry-resource build + F4 physics features)...")
    t0 = time.time()
    data = build_all_features(merged_existing, fresh_d, resources, REAL_LUMEN_FILE)
    print(f"[beam_shape_study] features built in {time.time() - t0:.1f}s; "
          f"existing={data['P_e_mm'].shape[0]} fresh={data['P_f_mm'].shape[0]}")

    report: dict = {}

    if not args.skip_capacity_check:
        print("[beam_shape_study] === capacity check ===")
        report["capacity_check"] = capacity_check(data, n_epochs=args.capacity_epochs)

    heldout_set = set(cfg_split["heldout"])
    suf_e = np.array([str(t).split("__", 1)[1] for t in data["feats_e"]["trajectory_id"]])
    suf_f = np.array([str(t).split("__", 1)[1] for t in data["feats_f"]["trajectory_id"]])
    orig_suffixes = {s for s in suf_e if s.startswith("expanded_0_")}
    trainable_configs = orig_suffixes | set(cfg_split["stage1"]) | set(cfg_split["stage2"])

    tags_e, tags_f = data["tags_e"], data["tags_f"]
    train_mask_base = np.isin(tags_e, split["train"])
    val_mask_base = np.isin(tags_e, split["val"])
    test_mask_base = np.isin(tags_e, split["test"])
    extrap_mask_base = np.isin(tags_e, split["extrapolation"])

    train_mask = train_mask_base & np.isin(suf_e, list(trainable_configs))
    val_mask = val_mask_base & np.isin(suf_e, list(trainable_configs))
    test_mask = test_mask_base & np.isin(suf_e, list(trainable_configs))
    extrap_mask = extrap_mask_base & np.isin(suf_e, list(trainable_configs))
    heldout_mask = train_mask_base & np.isin(suf_e, list(heldout_set))
    fresh_heldout_mask = np.isin(suf_f, list(heldout_set))
    fresh_orig_mask = np.isin(suf_f, list(orig_suffixes))

    print(f"[beam_shape_study] train={train_mask.sum()} val={val_mask.sum()} test(expl)={test_mask.sum()} "
          f"extrap(expl)={extrap_mask.sum()} config_gen_heldout={heldout_mask.sum()} "
          f"combination={fresh_heldout_mask.sum()} fresh_alone={fresh_orig_mask.sum()}")

    SPECS = {
        "F1_tip_only": dict(X_e=data["feats_e"]["X_blind"], X_f=data["feats_f"]["X_blind"], tip_only=True, residual=False),
        "F2_full_shape": dict(X_e=data["feats_e"]["X_blind"], X_f=data["feats_f"]["X_blind"], tip_only=False, residual=False),
        "F3_geom_cond": dict(X_e=data["feats_e"]["X_full_geom"], X_f=data["feats_f"]["X_full_geom"], tip_only=False, residual=False),
        "F4_physics_residual": dict(X_e=data["X_physics_e"], X_f=data["X_physics_f"], tip_only=False, residual=True),
    }

    seeds_report = {name: [] for name in SPECS}
    trained_models: dict[str, list] = {name: [] for name in SPECS}

    for seed in args.seeds:
        print(f"[beam_shape_study] === seed {seed} ===")
        for name, spec in SPECS.items():
            X_e, X_f = spec["X_e"], spec["X_f"]
            if spec["tip_only"]:
                y_train, y_val = data["P_e_mm"][train_mask][:, -1:, :], data["P_e_mm"][val_mask][:, -1:, :]
            else:
                y_train, y_val = data["P_e_mm"][train_mask], data["P_e_mm"][val_mask]
            baseline_train = data["straight_e_mm"][train_mask] if spec["residual"] else None
            baseline_val = data["straight_e_mm"][val_mask] if spec["residual"] else None

            if spec["residual"]:
                model = BeamShapeModel(input_dim=X_e.shape[1], output_dim=N_NODES * 3, seed=seed)
                target_train = (y_train - baseline_train).reshape(len(y_train), -1)
                target_val = (y_val - baseline_val).reshape(len(y_val), -1)
                model.fit_normalization(X_e[train_mask], target_train, fit_y_mean=False)
                zero_init_last_layer(model)
                pred0 = model.predict_correction_mm(X_e[train_mask][:5])
                assert np.allclose(pred0, 0.0, atol=1e-8), f"{name} seed{seed}: zero-init failed"
                curve = train_beam_shape(model, X_e[train_mask], target_train, n_epochs=args.n_epochs, seed=seed,
                                          X_val=X_e[val_mask], y_val_mm=target_val)
            else:
                output_dim = 3 if spec["tip_only"] else N_NODES * 3
                model = BeamShapeModel(input_dim=X_e.shape[1], output_dim=output_dim, seed=seed)
                target_train = y_train.reshape(len(y_train), -1)
                target_val = y_val.reshape(len(y_val), -1)
                model.fit_normalization(X_e[train_mask], target_train)
                curve = train_beam_shape(model, X_e[train_mask], target_train, n_epochs=args.n_epochs, seed=seed,
                                          X_val=X_e[val_mask], y_val_mm=target_val)
            trained_models[name].append(model)

            def predict_on(mask_e=None, Xsel=None, src="e", baseline_sel=None):
                X = Xsel if Xsel is not None else (X_e[mask_e] if src == "e" else X_f[mask_e])
                out = model.predict_correction_mm(X)
                if spec["residual"]:
                    base = baseline_sel if baseline_sel is not None else (
                        data["straight_e_mm"][mask_e] if src == "e" else data["straight_f_mm"][mask_e])
                    return out.reshape(base.shape) + base
                if spec["tip_only"]:
                    return out.reshape(-1, 1, 3)
                return out.reshape(-1, N_NODES, 3)

            groups = {
                "test_exploratory": (test_mask, "e"), "extrapolation_exploratory": (extrap_mask, "e"),
                "config_gen_heldout": (heldout_mask, "e"), "val_selection": (val_mask, "e"),
                "combination_fresh_x_heldout": (fresh_heldout_mask, "f"), "fresh_alone_orig_configs": (fresh_orig_mask, "f"),
            }
            seed_result = {"seed": seed, "groups": {}}
            for gname, (mask, src) in groups.items():
                P_true = (data["P_e_mm"][mask] if src == "e" else data["P_f_mm"][mask])
                if P_true.shape[0] == 0:
                    seed_result["groups"][gname] = {"n": 0}
                    continue
                P_pred = predict_on(mask_e=mask, src=src)
                P_true_cmp = P_true[:, -1:, :] if spec["tip_only"] else P_true
                tags_sel = (tags_e[mask] if src == "e" else tags_f[mask])
                straight_sel = (data["straight_e_mm"][mask] if src == "e" else data["straight_f_mm"][mask])
                straight_cmp = straight_sel[:, -1:, :] if spec["tip_only"] else straight_sel

                node_err = node_errors_mm(P_pred, P_true_cmp)
                tip_err = tip_errors_mm(P_pred, P_true_cmp)
                shape_rel = shape_error_relative_to_deformation(P_pred, P_true_cmp, straight_cmp)
                res = {
                    "n": int(P_true.shape[0]),
                    "tip_error_mm": summarize(tip_err),
                    "tip_error_xyz_mm": {ax: summarize(np.abs(P_pred[:, -1, i] - P_true_cmp[:, -1, i]))
                                          for i, ax in enumerate("xyz")},
                    "node_error_mm": summarize(node_err),
                    "shape_error_rel_to_deformation": shape_rel["summary"],
                }
                if not spec["tip_only"]:
                    seg_pred, seg_true = segment_lengths_mm(P_pred), segment_lengths_mm(P_true_cmp)
                    res["segment_length_error_mm"] = summarize(np.abs(seg_pred - seg_true))
                    res["base_node_error_mm"] = summarize(np.linalg.norm(P_pred[:, 0, :] - P_true_cmp[:, 0, :], axis=1))
                    clr_pred = wall_clearance_mm(P_pred, resources, REAL_LUMEN_FILE, tags_sel)
                    clr_true = wall_clearance_mm(P_true_cmp, resources, REAL_LUMEN_FILE, tags_sel)
                    res["wall_clearance_error_mm"] = summarize(np.abs(clr_pred - clr_true))
                    res["wall_clearance_pred_mm"] = summarize(clr_pred)
                    layout_names = list(merged_existing["layout_names"]) if src == "e" else list(fresh_d["layout_names"])
                    ls, le = (merged_existing["layout_start"], merged_existing["layout_end"]) if src == "e" else (
                        fresh_d["layout_start"], fresh_d["layout_end"])
                    i_ind = layout_names.index("contact_indicator_nodes")
                    X_raw_sel = (merged_existing["X"][mask] if src == "e" else fresh_d["X"][mask])
                    true_indicator = X_raw_sel[:, int(ls[i_ind]):int(le[i_ind])]
                    res["contact_location_accuracy"] = contact_location_accuracy(clr_pred, true_indicator)
                seed_result["groups"][gname] = res
            seeds_report[name].append(seed_result)
            print(f"[beam_shape_study] seed={seed} {name}: "
                  f"test_tip_mm={seed_result['groups']['test_exploratory'].get('tip_error_mm', {}).get('median')} "
                  f"heldout_tip_mm={seed_result['groups']['config_gen_heldout'].get('tip_error_mm', {}).get('median')} "
                  f"combination_tip_mm={seed_result['groups']['combination_fresh_x_heldout'].get('tip_error_mm', {}).get('median')}")

    report["per_model_seed_groups"] = seeds_report

    # straight-beam and zero-geometry-change reference rows (deterministic, no training)
    straight_rows = {}
    for gname, (mask, src) in {
        "test_exploratory": (test_mask, "e"), "extrapolation_exploratory": (extrap_mask, "e"),
        "config_gen_heldout": (heldout_mask, "e"), "combination_fresh_x_heldout": (fresh_heldout_mask, "f"),
        "fresh_alone_orig_configs": (fresh_orig_mask, "f"),
    }.items():
        P_true = data["P_e_mm"][mask] if src == "e" else data["P_f_mm"][mask]
        if P_true.shape[0] == 0:
            straight_rows[gname] = {"n": 0}
            continue
        P_straight = data["straight_e_mm"][mask] if src == "e" else data["straight_f_mm"][mask]
        straight_rows[gname] = {"n": int(P_true.shape[0]), "tip_error_mm": summarize(tip_errors_mm(P_straight, P_true)),
                                 "node_error_mm": summarize(node_errors_mm(P_straight, P_true))}
    report["straight_beam_baseline"] = straight_rows

    # cross-vessel matched-config shape-difference check (first seed's models only, like the Jacobian study)
    print("[beam_shape_study] === cross-vessel shape-difference check ===")
    first_models = {name: trained_models[name][0] for name in SPECS}

    def make_getter(name):
        spec = SPECS[name]
        model = first_models[name]

        def getter(src, idx):
            X = (spec["X_e"][idx:idx + 1] if src == "e" else spec["X_f"][idx:idx + 1])
            out = model.predict_correction_mm(X)
            if spec["residual"]:
                base = (data["straight_e_mm"][idx] if src == "e" else data["straight_f_mm"][idx])
                return out.reshape(base.shape) + base
            if spec["tip_only"]:
                full = (data["straight_e_mm"][idx] if src == "e" else data["straight_f_mm"][idx]).copy()
                full[-1] = out.reshape(3)
                return full
            return out.reshape(N_NODES, 3)
        return getter

    models_for_cross = {name: make_getter(name) for name in SPECS}
    models_for_cross["straight_beam_baseline"] = lambda src, idx: (
        data["straight_e_mm"][idx] if src == "e" else data["straight_f_mm"][idx])
    report["cross_vessel_shape_check"] = cross_vessel_shape_check(
        data, split, heldout_set, models_for_cross, rng=np.random.default_rng(999),
    )

    # latency benchmark
    print("[beam_shape_study] === latency benchmark ===")
    lat_models = {}
    for name, spec in SPECS.items():
        model = first_models[name]
        lat_models[name] = (spec["X_e"], model.predict_correction_mm)
    report["latency_benchmark_ms_per_sample"] = latency_benchmark(data, lat_models)

    out_path = args.output_dir / "beam_shape_study_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"[beam_shape_study] DONE -> {out_path}")

    for name, models in trained_models.items():
        for seed, model in zip(args.seeds, models):
            model.save(args.output_dir / f"{name}_seed{seed}.pt")


if __name__ == "__main__":
    main()
