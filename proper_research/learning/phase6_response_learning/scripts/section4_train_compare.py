"""Phase 6, Section 4 -- controlled loss comparison, ONE compact architecture
(reused directly: `_MLP`/`Normalizer` from the Phase 5D structured
predictor, 7->64->64->3, tanh), two training variants only:

  A. absolute tip-position training only.
  B. the SAME architecture/data, absolute loss + a paired-displacement
     loss term comparing f(x_perturbed)-f(x_base) against the true
     displacement true_tip(x_perturbed)-true_tip(x_base).

Supervised physical-model learning of the equilibrium response -- NOT
policy learning, NOT adaptive control. Identical splits, architecture,
and training budget for A and B; only the loss differs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import _MLP, Normalizer

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
HIDDEN_DIM = 64
INPUT_DIM = 7  # magnet_pos_base_mm(3), dipole_dir_base(3, unit), insertion_mm(1, constant this phase)
OUTPUT_DIM = 3  # tip_position_base_mm
SEEDS = [0, 1, 2]
MAX_EPOCHS = 2000
EARLY_STOP_PATIENCE = 300  # full-batch Adam here is slow and non-monotone early (confirmed by a
# first pilot run: val error rose for ~50-100 epochs before improving past epoch 0's level on
# 2 of 3 seeds; a seed that ran long enough (uncapped by a too-short patience) kept improving to
# ~300-900 epochs). 300 is the training-budget fix this finding directly calls for, not a search.
LAMBDA_GRID = [0.5, 1.0, 2.0, 5.0]


def featurize(rec: dict) -> np.ndarray:
    pos_mm = np.asarray(rec["magnet_position_base_m"], dtype=np.float64) * 1000.0
    dipole = np.asarray(rec["magnet_dipole_direction_base"], dtype=np.float64)
    ins_mm = np.array([rec["insertion_m"] * 1000.0])
    return np.concatenate([pos_mm, dipole, ins_mm])


def target(rec: dict) -> np.ndarray:
    return np.asarray(rec["tip_position_base_m"], dtype=np.float64) * 1000.0


def load_data():
    base_configs = json.load(open(OUT_DIR / "section3_base_configs.json"))
    splits = json.load(open(OUT_DIR / "section3_splits.json"))
    base_by_id = {b["base_config_id"]: b for b in base_configs}

    def configs_for(split_name):
        ids = splits["meta"]["base_config_split"][split_name]
        return [base_by_id[i] for i in ids]

    train_bases = configs_for("train")
    val_bases = configs_for("val")
    test_bases = configs_for("test")
    train_pairs = splits["train_pairs"]
    val_pairs = splits["val_pairs"]
    test_pairs = splits["test_pairs"]
    heldout_dir_pairs = splits["heldout_direction_pairs"]
    return {
        "train_bases": train_bases, "val_bases": val_bases, "test_bases": test_bases,
        "train_pairs": train_pairs, "val_pairs": val_pairs, "test_pairs": test_pairs,
        "heldout_dir_pairs": heldout_dir_pairs, "base_by_id": base_by_id,
    }


def build_absolute_xy(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([featurize(r) for r in records])
    Y = np.array([target(r) for r in records])
    return X, Y


def build_pair_arrays(pairs: list[dict], base_by_id: dict):
    """Returns (X_base, X_pert, Y_base, Y_pert, Ydisp_true) aligned by pair."""
    X_base, X_pert, Y_base, Y_pert, Ydisp = [], [], [], [], []
    for p in pairs:
        b = base_by_id[p["base_config_id"]]
        X_base.append(featurize(b)); X_pert.append(featurize(p))
        Y_base.append(target(b)); Y_pert.append(target(p))
        Ydisp.append(np.asarray(p["tip_displacement_from_base_mm"], dtype=np.float64))
    return (np.array(X_base), np.array(X_pert), np.array(Y_base), np.array(Y_pert), np.array(Ydisp))


def small_subset_fit_check(X_train, Y_train, n_small=12):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X_train), size=min(n_small, len(X_train)), replace=False)
    Xs, Ys = X_train[idx], Y_train[idx]
    in_norm = Normalizer.fit(Xs)
    out_norm = Normalizer.fit(Ys)
    net = _MLP(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt = torch.as_tensor(in_norm.transform(Xs), dtype=torch.float32)
    Yt = torch.as_tensor(out_norm.transform(Ys), dtype=torch.float32)
    losses = []
    for _ in range(2000):
        opt.zero_grad()
        pred = net(Xt)
        loss = ((pred - Yt) ** 2).mean()
        loss.backward(); opt.step()
        losses.append(float(loss.item()))
    with torch.no_grad():
        pred_mm = out_norm.inverse_transform(net(Xt).numpy()) if hasattr(out_norm, "inverse_transform") else (net(Xt).numpy() * out_norm.std + out_norm.mean)
    final_mae_mm = float(np.abs(pred_mm - Ys).mean())
    return {"n_small": len(Xs), "initial_loss": losses[0], "final_loss": losses[-1],
            "final_train_mae_mm": final_mae_mm, "passed_can_overfit": final_mae_mm < 0.05}


def train_variant(variant: str, data: dict, seed: int, lam: float = 0.0):
    """variant: 'A' (absolute only) or 'B' (absolute + displacement, weight lam)."""
    all_train_records = data["train_bases"] + [p for p in data["train_pairs"]]
    X_train, Y_train = build_absolute_xy(all_train_records)
    all_val_records = data["val_bases"] + data["val_pairs"]
    X_val, Y_val = build_absolute_xy(all_val_records)

    in_norm = Normalizer.fit(X_train)
    out_norm = Normalizer.fit(Y_train)
    # constant insertion feature (last dim): std ~0 -> Normalizer already adds 1e-6, and since
    # every value equals the mean exactly, (x-mean)/std == 0 exactly -- no artificial variation.

    torch.manual_seed(seed)
    net = _MLP(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    Xt = torch.as_tensor(in_norm.transform(X_train), dtype=torch.float32)
    Yt = torch.as_tensor(out_norm.transform(Y_train), dtype=torch.float32)
    Xv = torch.as_tensor(in_norm.transform(X_val), dtype=torch.float32)
    Yv_mm = torch.as_tensor(Y_val, dtype=torch.float32)

    out_mean = torch.as_tensor(out_norm.mean, dtype=torch.float32)
    out_std = torch.as_tensor(out_norm.std, dtype=torch.float32)

    if variant == "B":
        Xb_base, Xb_pert, Yb_base, Yb_pert, Yb_disp_true = build_pair_arrays(data["train_pairs"], data["base_by_id"])
        Xb_base_t = torch.as_tensor(in_norm.transform(Xb_base), dtype=torch.float32)
        Xb_pert_t = torch.as_tensor(in_norm.transform(Xb_pert), dtype=torch.float32)
        Yb_disp_true_t = torch.as_tensor(Yb_disp_true, dtype=torch.float32)

        Xv_base, Xv_pert, _, _, Yv_disp_true = build_pair_arrays(data["val_pairs"], data["base_by_id"])
        Xv_base_t = torch.as_tensor(in_norm.transform(Xv_base), dtype=torch.float32)
        Xv_pert_t = torch.as_tensor(in_norm.transform(Xv_pert), dtype=torch.float32)
        Yv_disp_true_t = torch.as_tensor(Yv_disp_true, dtype=torch.float32)

    best_val_loss = float("inf")
    best_state = None
    epochs_since_improve = 0
    history = []
    for epoch in range(MAX_EPOCHS):
        net.train()
        opt.zero_grad()
        pred_n = net(Xt)
        abs_loss = ((pred_n - Yt) ** 2).mean()
        loss = abs_loss
        if variant == "B":
            pred_base_mm = net(Xb_base_t) * out_std + out_mean
            pred_pert_mm = net(Xb_pert_t) * out_std + out_mean
            disp_pred_mm = pred_pert_mm - pred_base_mm
            disp_loss = ((disp_pred_mm - Yb_disp_true_t) ** 2).mean()
            loss = abs_loss + lam * disp_loss / (out_std.mean() ** 2)  # keep terms on comparable normalized scale
        loss.backward(); opt.step()

        net.eval()
        with torch.no_grad():
            pred_val_mm = net(Xv) * out_std + out_mean
            val_abs_mae_mm = float((pred_val_mm - Yv_mm).abs().mean().item())
            if variant == "B":
                pv_base_mm = net(Xv_base_t) * out_std + out_mean
                pv_pert_mm = net(Xv_pert_t) * out_std + out_mean
                val_disp_mae_mm = float((pv_pert_mm - pv_base_mm - Yv_disp_true_t).abs().mean().item())
                val_combined = val_abs_mae_mm + val_disp_mae_mm
            else:
                val_disp_mae_mm = None
                val_combined = val_abs_mae_mm
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_abs_mae_mm": val_abs_mae_mm,
                        "val_disp_mae_mm": val_disp_mae_mm})
        if val_combined < best_val_loss - 1e-6:
            best_val_loss = val_combined
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= EARLY_STOP_PATIENCE:
                break
    net.load_state_dict(best_state)
    return net, in_norm, out_norm, history, best_val_loss


def main():
    data = load_data()
    all_train_records = data["train_bases"] + data["train_pairs"]
    X_train_full, Y_train_full = build_absolute_xy(all_train_records)

    print("Small-subset overfitting check...", flush=True)
    small_check = small_subset_fit_check(X_train_full, Y_train_full)
    print(json.dumps(small_check, indent=2), flush=True)

    print("Selecting displacement-loss weight (lambda) for variant B using VALIDATION data only...", flush=True)
    lambda_results = []
    for lam in LAMBDA_GRID:
        net, in_norm, out_norm, hist, best_val = train_variant("B", data, seed=0, lam=lam)
        lambda_results.append({"lambda": lam, "best_val_combined_mae_mm": best_val, "n_epochs": len(hist)})
        print(f"  lambda={lam}: best_val_combined={best_val:.4f}mm (n_epochs={len(hist)})", flush=True)
    best_lambda = min(lambda_results, key=lambda r: r["best_val_combined_mae_mm"])["lambda"]
    print(f"Selected lambda = {best_lambda}", flush=True)

    results = {"A": [], "B": []}
    for seed in SEEDS:
        net_a, in_norm_a, out_norm_a, hist_a, best_val_a = train_variant("A", data, seed=seed)
        torch.save({"state_dict": net_a.state_dict(), "in_norm": in_norm_a.__dict__, "out_norm": out_norm_a.__dict__},
                   OUT_DIR / f"model_A_seed{seed}.pt")
        results["A"].append({"seed": seed, "best_val_mae_mm": best_val_a, "n_epochs": len(hist_a), "history": hist_a})
        print(f"[A seed={seed}] best_val_mae_mm={best_val_a:.4f} n_epochs={len(hist_a)}", flush=True)

        net_b, in_norm_b, out_norm_b, hist_b, best_val_b = train_variant("B", data, seed=seed, lam=best_lambda)
        torch.save({"state_dict": net_b.state_dict(), "in_norm": in_norm_b.__dict__, "out_norm": out_norm_b.__dict__},
                   OUT_DIR / f"model_B_seed{seed}.pt")
        results["B"].append({"seed": seed, "best_val_combined_mae_mm": best_val_b, "n_epochs": len(hist_b), "history": hist_b})
        print(f"[B seed={seed}] best_val_combined_mae_mm={best_val_b:.4f} n_epochs={len(hist_b)}", flush=True)

    out = {"small_subset_fit_check": small_check, "lambda_selection": lambda_results, "selected_lambda": best_lambda,
           "results": results}
    with open(OUT_DIR / "section4_training_results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section4_training_results.json'}", flush=True)


if __name__ == "__main__":
    main()
