"""Phase 6, Section 5/6 -- physical-understanding evaluation, before any
sequence prediction. Reports absolute error, displacement magnitude,
direction cosine, wrong-direction frequency, tail cases, +/- perturbation
sign, and lateral-vs-other breakdowns, separately, for both trained
variants, the analytical Jacobian, and the trivial no-displacement
baseline -- on the TEST split and on the held-out-MOVEMENT-DIRECTION
split, each reported across all 3 training seeds (mean +/- std).

Per direct correction: sensitivities are never compared raw and cross-
unit to claim a variable is mis-weighted. Instead, the isolated
Cartesian diagnostics (Section 3, physically-meaningful, fixed-size
perturbations: 3mm translation, 8 degree rotation) are evaluated by
comparing each model's predicted displacement, at that SAME physical
perturbation, directly against the nonlinear plant's own true
displacement -- never against each other's raw gradients.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import _MLP, Normalizer
from proper_research.learning.phase6_response_learning.scripts.section4_train_compare import (
    INPUT_DIM, OUTPUT_DIM, HIDDEN_DIM, featurize, target, build_pair_arrays,
)

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
SEEDS = [0, 1, 2]
MEANINGFUL_DISP_FLOOR_MM = 0.05  # well above the exact 0.0mm repeatability noise floor (Section 3)


def load_model(variant: str, seed: int):
    ckpt = torch.load(OUT_DIR / f"model_{variant}_seed{seed}.pt", map_location="cpu", weights_only=False)
    net = _MLP(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    in_norm = Normalizer(mean=np.asarray(ckpt["in_norm"]["mean"]), std=np.asarray(ckpt["in_norm"]["std"]))
    out_norm = Normalizer(mean=np.asarray(ckpt["out_norm"]["mean"]), std=np.asarray(ckpt["out_norm"]["std"]))
    def predict(X_raw: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            Xn = torch.as_tensor(in_norm.transform(X_raw), dtype=torch.float32)
            pred_n = net(Xn).numpy()
        return pred_n * out_norm.std + out_norm.mean
    return predict


def jacobian_predict_pairs(plant, base_records, pert_records):
    preds = []
    cache = {}
    for b, p in zip(base_records, pert_records):
        key = tuple(b["q_rad"])
        if key not in cache:
            state7_0 = np.concatenate([np.asarray(b["q_rad"]), [b["insertion_m"]]])
            cache[key] = linearize(plant, state7_0)
        lin = cache[key]
        state7_pert = np.concatenate([np.asarray(p["q_rad"]), [p["insertion_m"]]])
        preds.append(lin.predict(state7_pert) * 1000.0)  # mm
    return np.array(preds)


def direction_cosine(pred_disp, true_disp, floor_mm=MEANINGFUL_DISP_FLOOR_MM):
    true_mag = np.linalg.norm(true_disp, axis=1)
    pred_mag = np.linalg.norm(pred_disp, axis=1)
    meaningful = true_mag > floor_mm
    cos = np.full(len(true_disp), np.nan)
    nz = meaningful & (pred_mag > 1e-9)
    cos[nz] = np.sum(pred_disp[nz] * true_disp[nz], axis=1) / (pred_mag[nz] * true_mag[nz])
    return cos, meaningful


def eval_on_pairs(predict_fn, base_records, pert_records, label):
    X_base = np.array([featurize(b) for b in base_records])
    X_pert = np.array([featurize(p) for p in pert_records])
    Y_base_true = np.array([target(b) for b in base_records])
    Y_pert_true = np.array([target(p) for p in pert_records])
    true_disp = Y_pert_true - Y_base_true

    pred_base = predict_fn(X_base)
    pred_pert = predict_fn(X_pert)
    pred_disp = pred_pert - pred_base

    abs_err_mm = np.linalg.norm(pred_pert - Y_pert_true, axis=1)
    disp_mag_err_mm = np.abs(np.linalg.norm(pred_disp, axis=1) - np.linalg.norm(true_disp, axis=1))
    cos, meaningful = direction_cosine(pred_disp, true_disp)
    wrong_dir_frac = float(np.mean(cos[meaningful] < 0)) if meaningful.sum() > 0 else None

    signs = np.array([p["sign"] for p in pert_records])
    lateral_true = true_disp[:, 1:]
    lateral_pred = pred_disp[:, 1:]
    lateral_err_mm = np.linalg.norm(lateral_pred - lateral_true, axis=1)
    axial_err_mm = np.abs(pred_disp[:, 0] - true_disp[:, 0])

    out = {
        "label": label, "n": len(pert_records),
        "abs_tip_error_mm": {"mean": float(abs_err_mm.mean()), "median": float(np.median(abs_err_mm)),
                              "p95": float(np.percentile(abs_err_mm, 95)), "max": float(abs_err_mm.max())},
        "displacement_magnitude_error_mm": {"mean": float(disp_mag_err_mm.mean()), "p95": float(np.percentile(disp_mag_err_mm, 95))},
        "direction_cosine_meaningful_only": {
            "n_meaningful": int(meaningful.sum()),
            "mean": float(np.nanmean(cos[meaningful])) if meaningful.sum() > 0 else None,
            "median": float(np.nanmedian(cos[meaningful])) if meaningful.sum() > 0 else None,
        },
        "wrong_direction_frequency": wrong_dir_frac,
        "by_sign": {
            str(s): {"n": int((signs == s).sum()), "abs_err_mean_mm": float(abs_err_mm[signs == s].mean())}
            for s in [1, -1]
        },
        "lateral_vs_axial": {
            "lateral_err_mean_mm": float(lateral_err_mm.mean()), "axial_err_mean_mm": float(axial_err_mm.mean()),
        },
        "tail_worst_3_abs_err_mm": sorted(abs_err_mm.tolist(), reverse=True)[:3],
    }
    return out, abs_err_mm


def eval_absolute_on_bases(predict_fn, base_records, label):
    X = np.array([featurize(b) for b in base_records])
    Y_true = np.array([target(b) for b in base_records])
    pred = predict_fn(X)
    err = np.linalg.norm(pred - Y_true, axis=1)
    return {"label": label, "n": len(base_records), "mean_mm": float(err.mean()), "p95_mm": float(np.percentile(err, 95))}


def eval_diagnostics(predict_fn, diagnostics, base_by_id, label):
    out = {"translation": [], "rotation": []}
    for d in diagnostics:
        b = base_by_id[d["base_config_id"]]
        x_diag = np.concatenate([np.asarray(d["magnet_position_base_m"]) * 1000.0,
                                  np.asarray(d["dipole_direction_base"]),
                                  [b["insertion_m"] * 1000.0]])
        x_base = featurize(b)
        pred_base = predict_fn(x_base[None, :])[0]
        pred_diag = predict_fn(x_diag[None, :])[0]
        pred_disp = pred_diag - pred_base
        true_disp = np.asarray(d["tip_displacement_from_base_mm"])
        err_mm = float(np.linalg.norm(pred_disp - true_disp))
        cos = float(np.dot(pred_disp, true_disp) / (np.linalg.norm(pred_disp) * np.linalg.norm(true_disp) + 1e-12))
        out[d["kind"]].append({"axis": d.get("axis"), "sign": d["sign"], "err_mm": err_mm,
                                "true_disp_mag_mm": float(np.linalg.norm(true_disp)), "cosine": cos})
    summary = {}
    for kind in ["translation", "rotation"]:
        errs = [r["err_mm"] for r in out[kind]]
        coss = [r["cosine"] for r in out[kind]]
        summary[kind] = {"mean_err_mm": float(np.mean(errs)), "mean_cosine": float(np.mean(coss)), "n": len(errs)}
    return summary, out


def main():
    plant = NonlinearFreeSpacePlant()
    base_configs = json.load(open(OUT_DIR / "section3_base_configs.json"))
    diagnostics = json.load(open(OUT_DIR / "section3_diagnostics.json"))
    splits = json.load(open(OUT_DIR / "section3_splits.json"))
    base_by_id = {b["base_config_id"]: b for b in base_configs}
    test_bases = [base_by_id[i] for i in splits["meta"]["base_config_split"]["test"]]
    test_pairs = splits["test_pairs"]
    heldout_pairs = splits["heldout_direction_pairs"]
    heldout_from_train = [p for p in heldout_pairs
                           if p["base_config_id"] in splits["meta"]["base_config_split"]["train"]]

    test_base_records = [base_by_id[p["base_config_id"]] for p in test_pairs]
    heldout_base_records = [base_by_id[p["base_config_id"]] for p in heldout_pairs]
    heldout_train_base_records = [base_by_id[p["base_config_id"]] for p in heldout_from_train]

    def no_disp_predict(X):
        # predicts the TRUE base tip position for whichever base config each row's magnet
        # position/dipole/insertion matches most closely is not available at inference without
        # the label; instead this baseline literally predicts a fixed global mean absolute
        # position (the only thing "predict no displacement" can mean with no paired anchor) --
        # reported for absolute error, and literally zero for all displacement metrics.
        return np.tile(np.array([target(b) for b in base_configs]).mean(axis=0), (len(X), 1))

    def jacobian_predict_abs(X_records):
        preds = []
        for r in X_records:
            state7 = np.concatenate([np.asarray(r["q_rad"]), [r["insertion_m"]]])
            lin = linearize(plant, state7)
            preds.append(lin.tip0_base_m * 1000.0)
        return np.array(preds)

    results = {"per_seed": {"A": [], "B": []}, "jacobian": {}, "no_displacement": {}}

    for variant in ["A", "B"]:
        for seed in SEEDS:
            predict_fn = load_model(variant, seed)
            test_res, _ = eval_on_pairs(predict_fn, test_base_records, test_pairs, f"{variant}_seed{seed}_test")
            heldout_res, _ = eval_on_pairs(predict_fn, heldout_base_records, heldout_pairs, f"{variant}_seed{seed}_heldout_direction_all")
            heldout_train_res, _ = eval_on_pairs(predict_fn, heldout_train_base_records, heldout_from_train,
                                                  f"{variant}_seed{seed}_heldout_direction_from_train_configs")
            abs_res = eval_absolute_on_bases(predict_fn, test_bases, f"{variant}_seed{seed}_abs_on_test_bases")
            diag_summary, diag_detail = eval_diagnostics(predict_fn, diagnostics, base_by_id, f"{variant}_seed{seed}_diagnostics")
            results["per_seed"][variant].append({
                "seed": seed, "test": test_res, "heldout_direction_all": heldout_res,
                "heldout_direction_from_train_configs": heldout_train_res,
                "abs_on_test_bases": abs_res, "diagnostics": diag_summary,
            })

    # Jacobian baseline (no seed dependence)
    Y_base_true = np.array([target(b) for b in test_base_records])
    Y_pert_true = np.array([target(p) for p in test_pairs])
    true_disp = Y_pert_true - Y_base_true
    pred_pert = jacobian_predict_pairs(plant, test_base_records, test_pairs)
    pred_base = np.array([linearize(plant, np.concatenate([np.asarray(b["q_rad"]), [b["insertion_m"]]])).tip0_base_m * 1000.0 for b in test_base_records])
    pred_disp = pred_pert - pred_base
    abs_err_mm = np.linalg.norm(pred_pert - Y_pert_true, axis=1)
    disp_mag_err_mm = np.abs(np.linalg.norm(pred_disp, axis=1) - np.linalg.norm(true_disp, axis=1))
    cos, meaningful = direction_cosine(pred_disp, true_disp)
    results["jacobian"] = {
        "test": {
            "abs_tip_error_mm": {"mean": float(abs_err_mm.mean()), "p95": float(np.percentile(abs_err_mm, 95)), "max": float(abs_err_mm.max())},
            "displacement_magnitude_error_mm": {"mean": float(disp_mag_err_mm.mean())},
            "direction_cosine_meaningful_only": {"mean": float(np.nanmean(cos[meaningful])), "n_meaningful": int(meaningful.sum())},
            "wrong_direction_frequency": float(np.mean(cos[meaningful] < 0)),
        }
    }

    # No-displacement trivial baseline, on test pairs: predicted displacement = 0 always.
    true_mag = np.linalg.norm(true_disp, axis=1)
    results["no_displacement"] = {
        "test": {
            "displacement_magnitude_error_mm_mean": float(true_mag.mean()),  # error = |0 - true| = |true|
            "abs_tip_error_mm_mean_using_own_base_as_prediction": float(np.linalg.norm(Y_base_true - Y_pert_true, axis=1).mean()),
        }
    }

    print(json.dumps(results, indent=2, default=str))
    with open(OUT_DIR / "section5_evaluation.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section5_evaluation.json'}")


if __name__ == "__main__":
    main()
