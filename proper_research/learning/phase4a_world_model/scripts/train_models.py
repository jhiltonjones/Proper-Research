"""Phase 4A Sections 10+13: train Models B, C, D (3 seeds each) on the
main transition dataset, one-step supervised tip-displacement
prediction, with the non-learned baselines (A, constant-displacement,
recursive gain/bias) evaluated zero-shot for comparison.

Section 13 compliance notes:
  - Loss is plain MSE over the 3D next-tip displacement (base frame).
  - Lateral (Y,Z) vs axial/insertion-dominant (X) component errors are
    reported SEPARATELY at evaluation (not a separate weighted loss
    term -- a reporting split, per the directive's own phrasing).
  - Normalization statistics are fit on the TRAIN split only.
  - Early stopping on validation loss; 3 random seeds per model.

Run: python -m proper_research.learning.phase4a_world_model.scripts.train_models
"""
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase4a_world_model.envs.observation_types import FLAT_VECTOR_DIM
from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase4a_world_model.models.transition_models import (
    ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual,
    RecursiveGainBiasCorrector, INPUT_DIM, OUTPUT_DIM,
)
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices

OUT_DIR = Path("proper_research/learning/runs/phase4a_world_model_v1")
HISTORY_LEN = 5
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def build_episode_linearizations(episodes: list, plant) -> list:
    """ONE frozen nominal-physics Jacobian per episode, at tick 0, on
    an UNRANDOMIZED plant (Model A/C/D's f_analytical must stay blind
    to the hidden per-episode dynamics-randomization parameters --
    Section 8: those are hidden, never given to any model as input)."""
    lins = []
    for ep in episodes:
        tr0 = ep[0]
        state7_0 = np.concatenate([tr0.observable.q_meas_rad, [tr0.privileged.true_insertion_m]])
        lins.append(_quiet(linearize, plant, state7_0))
    return lins


def nominal_delta_for_transition(lin, tr) -> np.ndarray:
    state7_k = np.concatenate([tr.observable.q_meas_rad, [tr.privileged.true_insertion_m]])
    state7_k1 = np.concatenate([tr.next_observable.q_meas_rad, [tr.next_privileged.true_insertion_m]])
    return lin.predict(state7_k1) - lin.predict(state7_k)


def build_tensors(episodes: list, lins: list):
    """Returns X (N,30), y (N,3), nominal_delta (N,3), history (N,HISTORY_LEN,33),
    episode_tick (N,2) int, true_delta_minus_nominal for history error signal."""
    X, y, nom, hist, meta_idx = [], [], [], [], []
    for ep_i, ep in enumerate(episodes):
        lin = lins[ep_i]
        hist_buf = []
        for tr in ep:
            obs_vec = tr.observable.as_flat_vector()
            action = tr.action
            true_delta = tr.next_observable.measured_tip_rel_base_m - tr.observable.measured_tip_rel_base_m
            nd = nominal_delta_for_transition(lin, tr)
            X.append(np.concatenate([obs_vec, action]))
            y.append(true_delta)
            nom.append(nd)
            err = true_delta - nd
            hist_step = np.concatenate([obs_vec, action, err])
            window = hist_buf[-HISTORY_LEN:]
            pad = [np.zeros_like(hist_step)] * max(0, HISTORY_LEN - len(window))
            hist.append(np.array(pad + window))
            hist_buf.append(hist_step)
            meta_idx.append((ep_i, tr.tick))
    return (np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(nom, dtype=np.float32),
            np.array(hist, dtype=np.float32), meta_idx)


def train_one(model, X, y, nom, hist, X_val, y_val, nom_val, hist_val, *, model_kind: str, seed: int,
              n_epochs: int = 150, patience: int = 15, lr: float = 1e-3, batch_size: int = 128):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X.shape[0]
    best_val = float("inf")
    best_state = None
    epochs_no_improve = 0
    curve = []
    Xt, yt, nomt, histt = map(torch.from_numpy, (X, y, nom, hist))
    Xv, yv, nomv, histv = map(torch.from_numpy, (X_val, y_val, nom_val, hist_val))
    for epoch in range(n_epochs):
        perm = torch.randperm(n)
        model.train()
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            pred = model(Xt[idx], nominal_delta=nomt[idx], history=histt[idx])
            loss = nn.functional.mse_loss(pred, yt[idx])
            loss.backward()
            opt.step()
            total_loss += float(loss) * len(idx)
        train_loss = total_loss / n
        model.eval()
        with torch.no_grad():
            val_pred = model(Xv, nominal_delta=nomv, history=histv)
            val_loss = float(nn.functional.mse_loss(val_pred, yv))
        curve.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
    model.load_state_dict(best_state)
    return model, curve, best_val


def evaluate(model, X, y, nom, hist, model_kind: str) -> dict:
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X), nominal_delta=torch.from_numpy(nom), history=torch.from_numpy(hist)).numpy()
    err = pred - y
    err_mm = err * 1000
    rmse_xyz_mm = np.sqrt(np.mean(err_mm ** 2, axis=0))
    tip_err_norm_mm = np.linalg.norm(err_mm, axis=1)
    return {
        "rmse_x_mm": float(rmse_xyz_mm[0]), "rmse_y_mm": float(rmse_xyz_mm[1]), "rmse_z_mm": float(rmse_xyz_mm[2]),
        "rmse_lateral_yz_mm": float(np.sqrt(np.mean(err_mm[:, 1:] ** 2))),
        "mean_3d_err_mm": float(tip_err_norm_mm.mean()), "median_3d_err_mm": float(np.median(tip_err_norm_mm)),
        "p95_3d_err_mm": float(np.percentile(tip_err_norm_mm, 95)), "max_3d_err_mm": float(tip_err_norm_mm.max()),
        "n_samples": int(X.shape[0]),
    }


def evaluate_nonlearned(nom, y, pred_override=None) -> dict:
    pred = nom if pred_override is None else pred_override
    err_mm = (pred - y) * 1000
    tip_err_norm_mm = np.linalg.norm(err_mm, axis=1)
    rmse_xyz_mm = np.sqrt(np.mean(err_mm ** 2, axis=0))
    return {
        "rmse_x_mm": float(rmse_xyz_mm[0]), "rmse_y_mm": float(rmse_xyz_mm[1]), "rmse_z_mm": float(rmse_xyz_mm[2]),
        "rmse_lateral_yz_mm": float(np.sqrt(np.mean(err_mm[:, 1:] ** 2))),
        "mean_3d_err_mm": float(tip_err_norm_mm.mean()), "median_3d_err_mm": float(np.median(tip_err_norm_mm)),
        "p95_3d_err_mm": float(np.percentile(tip_err_norm_mm, 95)), "max_3d_err_mm": float(tip_err_norm_mm.max()),
        "n_samples": int(y.shape[0]),
    }


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    episodes, metas = load_dataset("main_v1")
    print(f"[train] loaded {len(episodes)} episodes, {sum(len(e) for e in episodes)} transitions")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)
    print(f"[train] episode split: train={len(train_i)} val={len(val_i)} test={len(test_i)}")

    lins = build_episode_linearizations(episodes, plant)
    print(f"[train] computed {len(lins)} per-episode nominal-physics linearizations, wall={time.time()-t_start:.1f}s")

    def subset(idx_list):
        return [episodes[i] for i in idx_list]

    X_tr, y_tr, nom_tr, hist_tr, _ = build_tensors(subset(train_i), [lins[i] for i in train_i])
    X_va, y_va, nom_va, hist_va, _ = build_tensors(subset(val_i), [lins[i] for i in val_i])
    X_te, y_te, nom_te, hist_te, _ = build_tensors(subset(test_i), [lins[i] for i in test_i])
    print(f"[train] tensors: train={X_tr.shape} val={X_va.shape} test={X_te.shape}")

    x_mean = X_tr.mean(0).astype(np.float32)
    x_std = (X_tr.std(0) + 1e-6).astype(np.float32)
    X_tr_n = ((X_tr - x_mean) / x_std).astype(np.float32)
    X_va_n = ((X_va - x_mean) / x_std).astype(np.float32)
    X_te_n = ((X_te - x_mean) / x_std).astype(np.float32)
    hist_flat = hist_tr.reshape(-1, hist_tr.shape[-1])
    hist_mean = hist_flat.mean(0).astype(np.float32)
    hist_std = (hist_flat.std(0) + 1e-6).astype(np.float32)
    hist_tr_n = ((hist_tr - hist_mean) / hist_std).astype(np.float32)
    hist_va_n = ((hist_va - hist_mean) / hist_std).astype(np.float32)
    hist_te_n = ((hist_te - hist_mean) / hist_std).astype(np.float32)

    results = {}
    results["model_A_analytical_nominal"] = evaluate_nonlearned(nom_te, y_te)

    # Constant-displacement baseline: predicted delta at tick k = the TRUE delta observed at tick k-1
    # (zero at each episode's first tick, since there is no prior delta to persist).
    const_pred, const_true = [], []
    for ep_i in test_i:
        prev_delta = np.zeros(3, dtype=np.float32)
        for tr in episodes[ep_i]:
            true_delta = tr.next_observable.measured_tip_rel_base_m - tr.observable.measured_tip_rel_base_m
            const_pred.append(prev_delta.copy())
            const_true.append(true_delta)
            prev_delta = true_delta
    results["baseline_constant_displacement"] = evaluate_nonlearned(np.array(const_pred, dtype=np.float32), np.array(const_true, dtype=np.float32))

    gain_bias_errs = []
    for ep_i in test_i:
        corrector = RecursiveGainBiasCorrector()
        lin = lins[ep_i]
        for tr in episodes[ep_i]:
            nd = nominal_delta_for_transition(lin, tr)
            true_delta = tr.next_observable.measured_tip_rel_base_m - tr.observable.measured_tip_rel_base_m
            pred = corrector.predict(nd)
            gain_bias_errs.append(np.linalg.norm((pred - true_delta) * 1000))
            corrector.update(nd, true_delta)
    results["baseline_recursive_gain_bias"] = {"mean_3d_err_mm": float(np.mean(gain_bias_errs)), "n_samples": len(gain_bias_errs)}

    model_classes = {"model_B": ModelB_LearnedTransition, "model_C": ModelC_PhysicsResidual, "model_D": ModelD_AdaptivePhysicsResidual}
    all_curves = {}
    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for model_name, cls in model_classes.items():
        seed_results = []
        for seed in (0, 1, 2):
            model = cls()
            model, curve, best_val = train_one(
                model, X_tr_n, y_tr, nom_tr, hist_tr_n, X_va_n, y_va, nom_va, hist_va_n,
                model_kind=model_name, seed=seed,
            )
            test_metrics = evaluate(model, X_te_n, y_te, nom_te, hist_te_n, model_name)
            seed_results.append({"seed": seed, "best_val_mse": best_val, "test_metrics": test_metrics})
            all_curves[f"{model_name}_seed{seed}"] = curve
            torch.save(model.state_dict(), ckpt_dir / f"{model_name}_seed{seed}.pt")
            print(f"[train] {model_name} seed={seed}: best_val_mse={best_val:.3e} "
                  f"test_mean_3d_err_mm={test_metrics['mean_3d_err_mm']:.4f} (wall={time.time()-t_start:.1f}s)")
        results[model_name] = {
            "per_seed": seed_results,
            "mean_test_mean_3d_err_mm": float(np.mean([s["test_metrics"]["mean_3d_err_mm"] for s in seed_results])),
            "std_test_mean_3d_err_mm": float(np.std([s["test_metrics"]["mean_3d_err_mm"] for s in seed_results])),
        }

    norm_stats = {"x_mean": x_mean.tolist(), "x_std": x_std.tolist(), "hist_mean": hist_mean.tolist(), "hist_std": hist_std.tolist()}
    (OUT_DIR / "normalization_stats.json").write_text(json.dumps(norm_stats, indent=1))
    (OUT_DIR / "SECTION10_13_TRAINING_RESULTS.json").write_text(json.dumps(results, indent=1))
    (OUT_DIR / "SECTION13_TRAINING_CURVES.json").write_text(json.dumps(all_curves, indent=1))
    print(json.dumps(results, indent=1))
    print(f"[train] DONE wall={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
