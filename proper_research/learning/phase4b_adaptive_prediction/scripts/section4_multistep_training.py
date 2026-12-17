"""Phase 4B Section 4: multi-step recursive-rollout training curriculum
for Models B, C, D. Same architectures/capacity as Phase 4A (imported
unchanged). Fixes the insertion-leak bug (Section 2.2/3) throughout:
the nominal-physics term is built from `insertion_obs_m`, never
`privileged.true_insertion_m`.

Curriculum: K = 1, 3, 5, 10, 15 (recursive rollout length), each stage
warm-started from the previous stage's best (early-stopped) weights.
30-step prediction is evaluated afterward as a held-out longer-horizon
test, never trained on. Loss: L = (1/K) * sum_{k=1..K} ||p_pred(t+k) -
p_true(t+k)||^2, i.e. uniform per-step weight within a window -- the
minimum necessary multi-horizon objective the directive asks be tested
before any auxiliary loss term.

Run: python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training [--quick]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase4a_world_model.models.transition_models import (
    ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual, INPUT_DIM,
)
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import HISTORY_LEN, build_episode_arrays, rollout_batch
from proper_research.learning.phase4b_adaptive_prediction.models.eval_rollout import rollout_torch_model_corrected

OUT_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
CKPT_DIR = OUT_DIR / "checkpoints_multistep"
_buf = io.StringIO()
CURRICULUM = (1, 3, 5, 10, 15)
TEST_HORIZON = 30


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def build_all_episode_arrays(episodes, plant):
    arrs = []
    for ep in episodes:
        lin = linearize_corrected(plant, ep[0].observable)
        arrs.append(_quiet(build_episode_arrays, ep, lin))
    return arrs


def compute_norm_stats(arrs_list, idx_list):
    all_x, all_hist = [], []
    for i in idx_list:
        a = arrs_list[i]
        n = a["n_ticks"]
        obs_action = np.concatenate([a["obs_flat"][:n], a["action"]], axis=1)
        all_x.append(obs_action)
    X = np.concatenate(all_x, axis=0).astype(np.float32)
    x_mean = X.mean(0).astype(np.float32)
    x_std = (X.std(0) + 1e-6).astype(np.float32)
    # history stats: approximate with (obs_action, zero-residual) distribution pre-training;
    # residual scale ~ nominal_delta scale, use a small fixed epsilon-informed guess refined empirically below
    nominal_all = np.concatenate([arrs_list[i]["nominal_delta"] for i in idx_list], axis=0)
    resid_proxy = np.zeros_like(nominal_all)  # at init, residual (pred-nominal) ~ 0 for C/D (zero-init head); reasonable proxy
    hist_feat = np.concatenate([X, resid_proxy], axis=1)
    hist_mean = hist_feat.mean(0).astype(np.float32)
    hist_std = (hist_feat.std(0) + 1e-6).astype(np.float32)
    return x_mean, x_std, hist_mean, hist_std


def make_windows(arrs_list, idx_list, K):
    windows = []
    for i in idx_list:
        n = arrs_list[i]["n_ticks"]
        for t0 in range(0, max(0, n - K + 1)):
            windows.append((arrs_list[i], t0, K))
    return windows


def train_stage(model, windows_train, windows_val, x_mean, x_std, hist_mean, hist_std, K, *, seed, n_epochs, patience, batch_size, lr):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    best_val, best_state, no_improve = float("inf"), None, 0
    curve = []
    for epoch in range(n_epochs):
        model.train()
        order = rng.permutation(len(windows_train))
        total_loss, n_seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch_idx = order[start:start + batch_size]
            batch = [windows_train[j] for j in batch_idx]
            preds, true_np = rollout_batch(model, batch, x_mean, x_std, hist_mean, hist_std, K)
            true_t = torch.from_numpy(true_np)
            loss = nn.functional.mse_loss(preds[:, 1:, :], true_t[:, 1:, :])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # BPTT over up to 15 steps is prone to exploding gradients without this
            opt.step()
            total_loss += loss.item() * len(batch)
            n_seen += len(batch)
        train_loss = total_loss / max(1, n_seen)

        model.eval()
        with torch.no_grad():
            val_losses = []
            for start in range(0, len(windows_val), batch_size):
                batch = windows_val[start:start + batch_size]
                preds, true_np = rollout_batch(model, batch, x_mean, x_std, hist_mean, hist_std, K)
                true_t = torch.from_numpy(true_np)
                val_losses.append(nn.functional.mse_loss(preds[:, 1:, :], true_t[:, 1:, :]).item() * len(batch))
            val_loss = sum(val_losses) / max(1, len(windows_val))
        curve.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        if not np.isfinite(val_loss):
            print(f"[train_stage] WARNING: non-finite val_loss={val_loss} at epoch={epoch}, K={K} -- stopping stage early")
            break
        if val_loss < best_val - 1e-9:
            best_val, best_state, no_improve = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    if best_state is None:
        print(f"[train_stage] WARNING: no epoch ever improved at K={K} (divergence from the very first epoch) -- keeping initial weights unchanged")
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        best_val = float("nan")
    model.load_state_dict(best_state)
    return model, curve, best_val


def evaluate_test_horizon(model, test_arrs, t0, horizons, x_mean, x_std, hist_mean, hist_std):
    errs = {h: [] for h in horizons}
    for arrs in test_arrs:
        if arrs["n_ticks"] < t0 + max(horizons):
            continue
        trace = rollout_torch_model_corrected(model, arrs, t0, max(horizons), x_mean, x_std, hist_mean, hist_std)
        for h in horizons:
            e = float(np.linalg.norm(trace["pred"][h] - trace["true"][h]) * 1000)
            errs[h].append(e)
    return {str(h): {"mean_mm": float(np.mean(v)), "n": len(v)} for h, v in errs.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    ap.add_argument("--models", nargs="+", default=["model_B", "model_C", "model_D"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    t_start = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)
    print(f"[sec4] episodes: train={len(train_i)} val={len(val_i)} test={len(test_i)}")

    if args.quick:
        train_i, val_i, test_i = train_i[:20], val_i[:5], test_i[:5]

    print(f"[sec4] building per-episode linearizations + arrays ({len(episodes)} episodes)... wall={time.time()-t_start:.1f}s")
    all_idx = sorted(set(train_i) | set(val_i) | set(test_i))
    arrs_by_idx = {}
    for count, i in enumerate(all_idx):
        lin = _quiet(linearize_corrected, plant, episodes[i][0].observable)
        arrs_by_idx[i] = _quiet(build_episode_arrays, episodes[i], lin)
        if count % 50 == 0:
            print(f"[sec4]   {count+1}/{len(all_idx)} wall={time.time()-t_start:.1f}s")
    print(f"[sec4] arrays built. wall={time.time()-t_start:.1f}s")

    arrs_list = arrs_by_idx  # dict idx -> arrs
    x_mean, x_std, hist_mean, hist_std = compute_norm_stats(arrs_list, train_i)
    norm_path = OUT_DIR / "normalization_stats_multistep.json"
    norm_path.write_text(json.dumps({"x_mean": x_mean.tolist(), "x_std": x_std.tolist(), "hist_mean": hist_mean.tolist(), "hist_std": hist_std.tolist()}, indent=1))

    model_classes = {"model_B": ModelB_LearnedTransition, "model_C": ModelC_PhysicsResidual, "model_D": ModelD_AdaptivePhysicsResidual}
    n_epochs_per_stage = 8 if args.quick else 25
    patience = 3 if args.quick else 6
    batch_size = 32 if args.quick else 64

    results = {}
    all_curves = {}
    for model_name in args.models:
        cls = model_classes[model_name]
        seed_results = []
        for seed in args.seeds:
            model = cls()
            if model_name == "model_B":
                # Phase 4B stability fix (initialization only -- same architecture/capacity as Phase 4A,
                # never modified in transition_models.py itself): Model B has no physics-informed nominal
                # anchor, so its initial random output compounds explosively under recursive BPTT (observed:
                # val MSE -> 1e7 -> 5.8e17 -> NaN by K=5/K=10 with the default init, see SECTION4 notes).
                # Zero-initializing its final layer makes its initial prediction "no motion" -- the same
                # safe, bounded starting point Models C/D get for free from their nominal term.
                nn.init.zeros_(model.net[-1].weight)
                nn.init.zeros_(model.net[-1].bias)
            stage_curves = {}
            t_model_start = time.time()
            for K in CURRICULUM:
                windows_train = make_windows(arrs_list, train_i, K)
                windows_val = make_windows(arrs_list, val_i, K)
                stage_lr = 1e-3 / max(1, K)  # BPTT over longer K is prone to instability at a fixed LR; decay with horizon length
                model, curve, best_val = train_stage(
                    model, windows_train, windows_val, x_mean, x_std, hist_mean, hist_std, K,
                    seed=seed, n_epochs=n_epochs_per_stage, patience=patience, batch_size=batch_size, lr=stage_lr,
                )
                stage_curves[f"K{K}"] = curve
                print(f"[sec4] {model_name} seed={seed} K={K}: best_val_mse={best_val:.3e} "
                      f"n_windows_train={len(windows_train)} wall={time.time()-t_model_start:.1f}s", flush=True)
            all_curves[f"{model_name}_seed{seed}"] = stage_curves

            test_arrs = [arrs_list[i] for i in test_i]
            horizon_metrics = evaluate_test_horizon(model, test_arrs, t0=10, horizons=(1, 3, 5, 10, 15, 30),
                                                      x_mean=x_mean, x_std=x_std, hist_mean=hist_mean, hist_std=hist_std)
            seed_results.append({"seed": seed, "horizon_mm": horizon_metrics})
            ckpt_path = CKPT_DIR / f"{model_name}_seed{seed}_multistep.pt"
            torch.save(model.state_dict(), ckpt_path)
            print(f"[sec4] {model_name} seed={seed} DONE test_horizons={horizon_metrics} -> {ckpt_path}", flush=True)
        results[model_name] = seed_results

    (OUT_DIR / "SECTION4_MULTISTEP_RESULTS.json").write_text(json.dumps(results, indent=1))
    (OUT_DIR / "SECTION4_MULTISTEP_CURVES.json").write_text(json.dumps(all_curves, indent=1))
    print(f"[sec4] ALL DONE wall={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
