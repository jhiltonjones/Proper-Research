"""Phase 6, Section 11 -- controlled base-configuration learning curve.

Directly tests whether configuration coverage is the limiting factor for
generalization to unseen configurations (Section 5/7's hypothesis), rather
than merely asserting that 60 (42 train) base configs is sparse. Varies
the NUMBER of training base configurations while holding the evaluation
set (the existing, fixed test split: 9 configs, 72 pairs) and the
architecture completely fixed, and reports held-out vector displacement
error as a function of training-config count.

Uses ONLY the existing Section 3 splits -- no new nonlinear solves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import _MLP, Normalizer
from proper_research.learning.phase6_response_learning.scripts.section4_train_compare import (
    INPUT_DIM, OUTPUT_DIM, HIDDEN_DIM, featurize, target,
)

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
SEEDS = [0, 1, 2]
CONFIG_COUNTS = [5, 10, 20, 30, 42]  # 42 = the full existing train split


def to_xy(recs):
    X = np.array([featurize(r) for r in recs])
    Y = np.array([target(r) for r in recs])
    return X, Y


def train_one(seed, X_train, Y_train, X_val, Y_val, patience=300, max_epochs=2000):
    torch.manual_seed(seed)
    in_norm = Normalizer.fit(X_train)
    out_norm = Normalizer.fit(Y_train)
    net = _MLP(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.as_tensor(in_norm.transform(X_train), dtype=torch.float32)
    Yt = torch.as_tensor(out_norm.transform(Y_train), dtype=torch.float32)
    Xv = torch.as_tensor(in_norm.transform(X_val), dtype=torch.float32)

    best_val, best_state, bad = float("inf"), None, 0
    for epoch in range(max_epochs):
        net.train()
        opt.zero_grad()
        loss = torch.mean((net(Xt) - Yt) ** 2)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            pred_v = net(Xv).numpy() * out_norm.std + out_norm.mean
        val_mae = float(np.linalg.norm(pred_v - Y_val, axis=1).mean())
        if val_mae < best_val - 1e-9:
            best_val, best_state, bad = val_mae, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad > patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X_raw):
        with torch.no_grad():
            Xn = torch.as_tensor(in_norm.transform(X_raw), dtype=torch.float32)
            pred_n = net(Xn).numpy()
        return pred_n * out_norm.std + out_norm.mean
    return predict, epoch


def eval_vector_disp(predict_fn, base_recs, pert_recs):
    X_base, Y_base_true = to_xy(base_recs)
    X_pert, Y_pert_true = to_xy(pert_recs)
    pred_base = predict_fn(X_base)
    pred_pert = predict_fn(X_pert)
    true_disp = Y_pert_true - Y_base_true
    pred_disp = pred_pert - pred_base
    vec_err = np.linalg.norm(pred_disp - true_disp, axis=1)
    abs_err = np.linalg.norm(pred_pert - Y_pert_true, axis=1)
    true_mag = np.linalg.norm(true_disp, axis=1)
    pred_mag = np.linalg.norm(pred_disp, axis=1)
    meaningful = true_mag > 0.05
    cos = np.full(len(pert_recs), np.nan)
    nz = meaningful & (pred_mag > 1e-9)
    cos[nz] = np.sum(pred_disp[nz] * true_disp[nz], axis=1) / (pred_mag[nz] * true_mag[nz])
    return {
        "vector_disp_err_mm_mean": float(vec_err.mean()),
        "abs_tip_error_mm_mean": float(abs_err.mean()),
        "direction_cosine_mean": float(np.nanmean(cos[meaningful])) if meaningful.sum() else None,
    }


def main():
    splits = json.load(open(OUT_DIR / "section3_splits.json"))
    base_configs = json.load(open(OUT_DIR / "section3_base_configs.json"))
    base_by_id = {b["base_config_id"]: b for b in base_configs}

    train_pairs_full = splits["train_pairs"]
    val_pairs = splits["val_pairs"]
    test_pairs = splits["test_pairs"]  # FIXED evaluation set throughout

    train_config_ids_full = sorted({p["base_config_id"] for p in train_pairs_full})
    assert len(train_config_ids_full) == 42

    def base_recs_for(pert_recs):
        return [base_by_id[p["base_config_id"]] for p in pert_recs]

    val_base = base_recs_for(val_pairs)
    test_base = base_recs_for(test_pairs)

    results = {"config_counts": CONFIG_COUNTS, "per_count": []}
    rng = np.random.default_rng(0)
    shuffled_config_ids = rng.permutation(train_config_ids_full).tolist()

    for n_configs in CONFIG_COUNTS:
        subset_ids = set(shuffled_config_ids[:n_configs])
        subset_pairs = [p for p in train_pairs_full if p["base_config_id"] in subset_ids]
        X_train, Y_train = to_xy(subset_pairs)
        X_val, Y_val = to_xy(val_pairs)

        seed_results = []
        for seed in SEEDS:
            predict_fn, epochs = train_one(seed, X_train, Y_train, X_val, Y_val)
            val_eval = eval_vector_disp(predict_fn, val_base, val_pairs)
            test_eval = eval_vector_disp(predict_fn, test_base, test_pairs)
            seed_results.append({"seed": seed, "epochs": epochs, "n_train_pairs": len(subset_pairs),
                                   "val": val_eval, "test": test_eval})
        results["per_count"].append({"n_configs": n_configs, "seeds": seed_results})
        test_errs = [s["test"]["vector_disp_err_mm_mean"] for s in seed_results]
        test_cos = [s["test"]["direction_cosine_mean"] for s in seed_results]
        print(f"n_configs={n_configs} n_pairs={len(subset_pairs)} "
              f"test_vec_err={np.mean(test_errs):.3f}+-{np.std(test_errs):.3f} "
              f"test_cos={np.mean(test_cos):.3f}")

    with open(OUT_DIR / "section11_learning_curve.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved section11_learning_curve.json")


if __name__ == "__main__":
    main()
