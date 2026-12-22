"""Phase 5D revision -- three diagnostics requested directly:
(1) a small-dataset overfitting sanity check (can this architecture and
training loop fit signal at all, ruling out a pipeline bug as the
explanation for Section 4's negative one-step result);
(2) a displacement-sensitivity check (is the trained model's output
actually sensitive to its inputs, or has it degenerated to a near-
constant function that happens to match the trivial baseline); and
(3) a genuine, trained (not assumed) comparison of one-step vs.
multi-step training on the SAME architecture and the SAME dataset,
using a curriculum (K=1,3,5,10,15) in the same spirit as Phase 4D's.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import (
    INPUT_DIM, OUTPUT_DIM, Normalizer, StructuredTipPredictor, build_structured_input,
)
from proper_research.learning.phase5d_structured_prediction.scripts.section4_generate_and_train import (
    episode_level_split, evaluate_multistep_open_loop, evaluate_one_step_mm, build_xy, generate_dataset,
    train_one_seed,
)

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")
HIDDEN_DIM = 64
CURRICULUM_K = [1, 3, 5, 10, 15]
EPOCHS_PER_STAGE = 150


def small_dataset_fit_check(X_train: np.ndarray, Y_train: np.ndarray, n_small: int = 16) -> dict:
    """Can the exact same architecture/optimizer overfit a TINY subset
    of its own training data? If not, a pipeline bug -- not a genuine
    absence of learnable signal -- would be the real explanation for
    Section 4's negative result. Many epochs, no early stopping, no
    held-out set (deliberately -- this checks CAPACITY, not generalization)."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X_train), size=min(n_small, len(X_train)), replace=False)
    Xs, Ys = X_train[idx], Y_train[idx]
    input_norm = Normalizer.fit(Xs)
    output_norm = Normalizer.fit(Ys)
    model = StructuredTipPredictor(hidden_dim=HIDDEN_DIM, seed=0, input_norm=input_norm, output_norm=output_norm)
    opt = torch.optim.Adam(model.net.parameters(), lr=3e-3)
    Xt = torch.as_tensor(input_norm.transform(Xs))
    Yt = torch.as_tensor(output_norm.transform(Ys))
    losses = []
    for epoch in range(3000):
        opt.zero_grad()
        pred = model.net(Xt)
        loss = ((pred - Yt) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    final_mae_mm = float(np.linalg.norm(model.predict_displacement_mm(Xs) - Ys, axis=1).mean())
    return {
        "n_small": len(Xs), "initial_loss_normalized": losses[0], "final_loss_normalized": losses[-1],
        "final_train_mae_mm": final_mae_mm, "n_epochs": len(losses),
        "passed_can_overfit": final_mae_mm < 0.05,  # near-zero displacement error on its OWN training points
    }


def displacement_sensitivity_check(model: StructuredTipPredictor, X: np.ndarray, eps: float = 1.0) -> dict:
    """Numerical finite-difference sensitivity of the model's predicted
    displacement to each of its 17 input dimensions, at a batch of real
    validation inputs -- confirms the model responds non-trivially to
    its inputs (distinguishes 'learned nothing, outputs ~constant' from
    'learned something, just not competitively')."""
    groups = {
        "present_tip_mm": slice(0, 3), "magnet_pos0_mm": slice(3, 6), "dipole0": slice(6, 9), "L0_mm": slice(9, 10),
        "magnet_pos1_mm": slice(10, 13), "dipole1": slice(13, 16), "L1_mm": slice(16, 17),
    }
    base_pred = model.predict_displacement_mm(X)
    sensitivities = {}
    for name, sl in groups.items():
        width = sl.stop - sl.start
        dnorm_doutput = []
        for j in range(sl.start, sl.stop):
            Xp = X.copy()
            Xp[:, j] += eps
            pred_p = model.predict_displacement_mm(Xp)
            d = np.linalg.norm(pred_p - base_pred, axis=1).mean()
            dnorm_doutput.append(float(d))
        sensitivities[name] = {"mean_abs_output_change_mm_per_unit_perturbation": float(np.mean(dnorm_doutput)), "per_dim": dnorm_doutput}
    output_variance_mm = float(np.linalg.norm(base_pred - base_pred.mean(axis=0), axis=1).std())
    return {
        "eps": eps, "sensitivity_by_input_group": sensitivities,
        "output_std_across_batch_mm": output_variance_mm,
        "passed_not_degenerate_constant": output_variance_mm > 1e-3,
    }


def _build_episode_windows(episodes: list[list[dict]], K: int) -> list[list[dict]]:
    windows = []
    for ep in episodes:
        for t in range(len(ep) - K + 1):
            windows.append(ep[t:t + K])
    return windows


def train_multistep_curriculum(train_eps, val_eps, plant, seed: int = 0, hidden_dim: int = HIDDEN_DIM,
                                 curriculum_K: list[int] = CURRICULUM_K, epochs_per_stage: int = EPOCHS_PER_STAGE) -> dict:
    """Trains the SAME architecture, on the SAME dataset, with a
    multi-step curriculum: at each stage K, roll the model forward K
    ticks OPEN-LOOP (feeding back its own predicted tip, exactly as at
    evaluation/deployment time), backprop the summed per-step squared
    error through the whole K-step chain. The FK-derived 14 non-anchor
    input dims are precomputed (plain numpy -- they depend only on the
    known state7 sequence, never on the model's own prediction) and
    concatenated with the running, gradient-carrying predicted tip."""
    X_flat, Y_flat = build_xy(train_eps, with_present_tip_anchor=True)
    input_norm = Normalizer.fit(X_flat)
    output_norm = Normalizer.fit(Y_flat)
    model = StructuredTipPredictor(hidden_dim=hidden_dim, seed=seed, input_norm=input_norm, output_norm=output_norm)
    opt = torch.optim.Adam(model.net.parameters(), lr=1e-3)

    in_mean = torch.as_tensor(input_norm.mean, dtype=torch.float32)
    in_std = torch.as_tensor(input_norm.std, dtype=torch.float32)
    out_mean = torch.as_tensor(output_norm.mean, dtype=torch.float32)
    out_std = torch.as_tensor(output_norm.std, dtype=torch.float32)

    history = []
    for K in curriculum_K:
        windows = _build_episode_windows(train_eps, K)
        val_windows = _build_episode_windows(val_eps, K)
        # Precompute the FK-derived 14-dim features (constants, independent of the model) for every stage of every window.
        precomputed = []
        for w in windows:
            tip0 = np.asarray(w[0]["present_tip_true_m"], dtype=np.float32) * 1000.0
            fk_stages, targets = [], []
            for stage in w:
                present_state7 = np.asarray(stage["present_state7"])
                next_state7 = np.asarray(stage["next_state7"])
                magnet_pos0 = np.asarray(stage["magnet_pos0_base_m"], dtype=np.float32) * 1000.0
                dipole0 = np.asarray(stage["dipole0_base"], dtype=np.float32)
                L0 = np.float32(stage["L0_m"] * 1000.0)
                magnet_pos1 = np.asarray(stage["magnet_pos1_base_m"], dtype=np.float32) * 1000.0
                dipole1 = np.asarray(stage["dipole1_base"], dtype=np.float32)
                L1 = np.float32(stage["L1_m"] * 1000.0)
                fk_14 = np.concatenate([magnet_pos0, dipole0, [L0], magnet_pos1, dipole1, [L1]]).astype(np.float32)
                fk_stages.append(fk_14)
                targets.append(np.asarray(stage["next_tip_true_m"], dtype=np.float32) * 1000.0)
            precomputed.append({"tip0": tip0, "fk_stages": fk_stages, "targets": targets})

        fk_tensor = torch.as_tensor(np.array([[s["fk_stages"][k] for s in precomputed] for k in range(K)]))  # (K, N, 14)
        tgt_tensor = torch.as_tensor(np.array([[s["targets"][k] for s in precomputed] for k in range(K)]))  # (K, N, 3)
        tip0_tensor = torch.as_tensor(np.array([s["tip0"] for s in precomputed]))  # (N, 3)

        for epoch in range(epochs_per_stage):
            opt.zero_grad()
            tip_pred = tip0_tensor
            loss = 0.0
            for k in range(K):
                X_raw = torch.cat([tip_pred, fk_tensor[k]], dim=1)
                Xn = (X_raw - in_mean) / in_std
                disp_n = model.net(Xn)
                disp_mm = disp_n * out_std + out_mean
                tip_pred = tip_pred + disp_mm
                loss = loss + ((tip_pred - tgt_tensor[k]) ** 2).sum(dim=1).mean()
            loss = loss / K
            loss.backward()
            opt.step()
        history.append({"K": K, "n_windows": len(windows), "final_train_loss_mm2": float(loss.item())})
        print(f"  curriculum K={K}: n_windows={len(windows)} final_loss={loss.item():.4f}", flush=True)

    model.net.eval()
    return model, history


def main():
    print("Regenerating the bounded dataset fresh (same documented recipe as Section 4)...", flush=True)
    episodes, _ = generate_dataset()
    train_eps, val_eps, test_eps, split_ids = episode_level_split(episodes, seed=0)
    X_train, Y_train = build_xy(train_eps)
    X_val, Y_val = build_xy(val_eps)
    X_test, Y_test = build_xy(test_eps)
    plant = NonlinearFreeSpacePlant()

    print("Small-dataset overfitting check...", flush=True)
    small_check = small_dataset_fit_check(X_train, Y_train)
    print(json.dumps(small_check, indent=2, default=str))

    print("Training one-step model (seed 0, same as Section 4) for the sensitivity check and comparison baseline...", flush=True)
    model_1step, history_1step, best_val_1step = train_one_seed(X_train, Y_train, X_val, Y_val, seed=0)

    print("Displacement-sensitivity check (on the one-step-trained model)...", flush=True)
    sens_check = displacement_sensitivity_check(model_1step, X_val[:100])
    print(json.dumps(sens_check, indent=2, default=str))

    print("Training multi-step curriculum model (K=1,3,5,10,15), same architecture, same data...", flush=True)
    model_multistep, multistep_history = train_multistep_curriculum(train_eps, val_eps, plant, seed=0)

    print("Evaluating one-step metric for BOTH models on the held-out test set...", flush=True)
    onestep_eval_1step_model = evaluate_one_step_mm(model_1step, X_test, Y_test)
    onestep_eval_multistep_model = evaluate_one_step_mm(model_multistep, X_test, Y_test)

    print("Evaluating multi-step open-loop metric for BOTH models on the held-out test set...", flush=True)
    multistep_eval_1step_model = evaluate_multistep_open_loop(model_1step, test_eps, plant, max_lead=15)
    multistep_eval_multistep_model = evaluate_multistep_open_loop(model_multistep, test_eps, plant, max_lead=15)

    out = {
        "small_dataset_fit_check": small_check,
        "displacement_sensitivity_check": sens_check,
        "multistep_training_history": multistep_history,
        "one_step_trained_model": {
            "best_val_loss_normalized": best_val_1step,
            "one_step_test_mm": onestep_eval_1step_model,
            "multistep_open_loop_mm": multistep_eval_1step_model["structured_model"],
        },
        "multistep_trained_model": {
            "one_step_test_mm": onestep_eval_multistep_model,
            "multistep_open_loop_mm": multistep_eval_multistep_model["structured_model"],
        },
        "analytical_jacobian_reference": multistep_eval_1step_model["analytical_jacobian"],
        "hold_baseline_reference": multistep_eval_1step_model["hold_baseline"],
        "split_ids": split_ids,
    }
    print(json.dumps(out, indent=2, default=str))
    with open(OUT_DIR / "section13_diagnostics_and_multistep.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    model_multistep.save(OUT_DIR / "structured_predictor_multistep_seed0.pt")
    print(f"Saved {OUT_DIR / 'section13_diagnostics_and_multistep.json'}")


if __name__ == "__main__":
    main()
