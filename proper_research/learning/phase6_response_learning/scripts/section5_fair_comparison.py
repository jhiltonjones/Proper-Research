"""Supplementary Section 5 analysis: fair comparisons per user correction.

1. Absolute equilibrium position: learned absolute vs true absolute (Jacobian excluded --
   it is inherently anchored, not a valid comparator for this question).
2. Local movement: learned displacement vs Jacobian displacement vs zero-displacement,
   same population (test, 72 pairs; and heldout_direction_from_train_configs, 84 pairs).
   Reports VECTOR displacement error (||pred_disp - true_disp||), not just magnitude-only
   and direction-only, so "right size wrong direction" is visible as a single number.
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
    INPUT_DIM, OUTPUT_DIM, HIDDEN_DIM, featurize, target,
)

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
SEEDS = [0, 1, 2]


def load_model(variant, seed):
    ckpt = torch.load(OUT_DIR / f"model_{variant}_seed{seed}.pt", map_location="cpu", weights_only=False)
    net = _MLP(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    in_norm = Normalizer(mean=np.asarray(ckpt["in_norm"]["mean"]), std=np.asarray(ckpt["in_norm"]["std"]))
    out_norm = Normalizer(mean=np.asarray(ckpt["out_norm"]["mean"]), std=np.asarray(ckpt["out_norm"]["std"]))
    def predict(X_raw):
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
        preds.append(lin.predict(state7_pert) * 1000.0)
    return np.array(preds)


def main():
    splits = json.load(open(OUT_DIR / "section3_splits.json"))
    base_configs = json.load(open(OUT_DIR / "section3_base_configs.json"))
    base_by_id = {b["base_config_id"]: b for b in base_configs}

    def resolve(pert_records):
        bss = [base_by_id[p["base_config_id"]] for p in pert_records]
        return bss, pert_records

    train_base_ids = {p["base_config_id"] for p in splits["train_pairs"]}
    hdfc_pert_records = [p for p in splits["heldout_direction_pairs"] if p["base_config_id"] in train_base_ids]

    test_base, test_pert = resolve(splits["test_pairs"])
    hdfc_base, hdfc_pert = resolve(hdfc_pert_records)

    plant = NonlinearFreeSpacePlant()
    jac_test = jacobian_predict_pairs(plant, test_base, test_pert)
    jac_hdfc = jacobian_predict_pairs(plant, hdfc_base, hdfc_pert)

    def vector_err_stats(pred_disp, true_disp):
        err = np.linalg.norm(pred_disp - true_disp, axis=1)
        return {"mean": float(err.mean()), "median": float(np.median(err)), "p95": float(np.percentile(err, 95))}

    results = {"test": {}, "heldout_direction_from_train_configs": {}}

    for pop_name, (base_recs, pert_recs, jac_pred) in [
        ("test", (test_base, test_pert, jac_test)),
        ("heldout_direction_from_train_configs", (hdfc_base, hdfc_pert, jac_hdfc)),
    ]:
        X_base = np.array([featurize(b) for b in base_recs])
        X_pert = np.array([featurize(p) for p in pert_recs])
        Y_base_true = np.array([target(b) for b in base_recs])
        Y_pert_true = np.array([target(p) for p in pert_recs])
        true_disp = Y_pert_true - Y_base_true

        # Jacobian displacement = jac_pred - true_base (Jacobian is anchored at true base by construction)
        jac_disp = jac_pred - Y_base_true
        results[pop_name]["jacobian_vector_disp_err_mm"] = vector_err_stats(jac_disp, true_disp)
        results[pop_name]["jacobian_abs_err_mm"] = {
            "mean": float(np.linalg.norm(jac_pred - Y_pert_true, axis=1).mean()),
        }
        results[pop_name]["zero_displacement_vector_disp_err_mm"] = vector_err_stats(
            np.zeros_like(true_disp), true_disp
        )

        for variant in ["A", "B"]:
            per_seed = []
            for seed in SEEDS:
                predict = load_model(variant, seed)
                pred_base = predict(X_base)
                pred_pert = predict(X_pert)
                pred_disp = pred_pert - pred_base
                abs_err = np.linalg.norm(pred_pert - Y_pert_true, axis=1)
                vec = vector_err_stats(pred_disp, true_disp)
                vec["abs_tip_error_mm_mean"] = float(abs_err.mean())
                per_seed.append(vec)
            results[pop_name][f"model_{variant}_vector_disp_err_mm"] = per_seed

    print(json.dumps(results, indent=2))
    with open(OUT_DIR / "section5_fair_comparison.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
