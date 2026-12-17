"""Phase 4B Section 7: does Model D's learned GRU context genuinely
help post-change prediction? Context-ablation comparison (causal vs
zeroed vs reset-every-tick vs shuffled-from-another-episode vs
frozen-at-the-change) under the SAME Protocol B loop
(protocol_ab.online_adaptation_rollout), all other inputs identical.
Also: a lightweight linear-probe diagnostic (trained on TRAIN episodes
only) estimating whether the learned context vector carries
information about the hidden mechanical parameters -- never supplied
to the model as an ordinary input, per the directive's explicit
constraint.

Run: python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section7_context_ablation
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.transition_models import ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import HISTORY_LEN, build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.models.protocol_ab import online_adaptation_rollout
from proper_research.learning.phase4b_adaptive_prediction.scripts.section6_adaptation_redo import run_episode_to_arrays

OUT_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
CKPT_DIR = OUT_DIR / "checkpoints_multistep"
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def horizon_mm(preds):
    return {str(h): float(np.mean([np.linalg.norm(p["pred_tip"] - p["true_tip"]) * 1000 for p in lst])) if lst else None
            for h, lst in preds.items()}


def run_ablations(model, x_mean, x_std, hist_mean, hist_std):
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
        env = Phase4AWorldModelEnv()

    main_arrs = run_episode_to_arrays(env, seed=500, change_tick=40, change_direction=1.0, stiffness_before=1.0, n_ticks=100)
    donor_arrs = run_episode_to_arrays(env, seed=501, change_tick=None, change_direction=None, stiffness_before=1.0, n_ticks=100)

    # Build the donor's own REAL causal history trace once (for the "shuffled" condition).
    donor_res = _quiet(online_adaptation_rollout, model, donor_arrs, x_mean, x_std, hist_mean, hist_std, horizons=(1,), context_mode="causal")
    # Re-derive donor history entries the same way online_adaptation_rollout does internally for "causal" mode.
    n = donor_arrs["n_ticks"]
    donor_hist = []
    for t in range(n):
        obs_raw = np.concatenate([donor_arrs["obs_flat"][t], donor_arrs["action"][t]]).astype(np.float32)
        real_residual = (donor_arrs["true_tip"][t + 1] - donor_arrs["true_tip"][t]) - donor_arrs["nominal_delta"][t]
        donor_hist.append(np.concatenate([obs_raw, real_residual]).astype(np.float32))

    results = {}
    for report_name, mode, kwargs in [
        ("causal", "causal", {}),
        ("zeroed", "zeroed", {}),
        ("reset", "reset", {}),
        ("frozen_at_change", "frozen", {"freeze_context_at_tick": 40}),
        ("shuffled_from_unrelated_episode", "shuffled", {"shuffled_hist_source": donor_hist}),
    ]:
        res = _quiet(online_adaptation_rollout, model, main_arrs, x_mean, x_std, hist_mean, hist_std,
                      horizons=(1, 5, 15), context_mode=mode, **kwargs)
        one_step = res["one_step_err_mm"]
        results[report_name] = {
            "pre_change_mean_one_step_mm": float(np.mean(one_step[:40])),
            "post_change_immediate_mean_one_step_mm": float(np.mean(one_step[40:43])),
            "post_change_5_10_20_30_obs_mm": {str(n_obs): (float(one_step[40 + n_obs]) if 40 + n_obs < len(one_step) else None) for n_obs in (5, 10, 20, 30)},
            "steady_state_last10_mm": float(np.mean(one_step[-10:])),
            "horizon_mm_post_change_only": horizon_mm({h: [p for p in lst if p["tick"] >= 40] for h, lst in res["horizon_preds"].items()}),
        }
    return results


def diagnostic_probe(model):
    """Linear probe: context vector (8-d, from model.context_encoder) ->
    each hidden dynamics parameter. Fit on TRAIN episodes' context
    trajectories only, report R^2 on held-out TEST episodes.
    model.context_encoder is called directly (bypassing the residual
    head) -- the context vector itself is never an ordinary model
    input/output, only an internal activation being probed here."""
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()
    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)

    param_names = ["stiffness_scale", "magnetic_coupling_scale", "insertion_transmission_gain", "observation_bias_m"]

    def collect(idx_list, max_eps=80):
        X, Y = [], {p: [] for p in param_names}
        for i in idx_list[:max_eps]:
            ep = episodes[i]
            lin = _quiet(linearize_corrected, plant, ep[0].observable)
            arrs = _quiet(build_episode_arrays, ep, lin)
            true_params = ep[0].privileged.true_dynamics_params
            n = arrs["n_ticks"]
            if n < HISTORY_LEN + 1:
                continue
            hist_window = []
            for t in range(n):
                obs_raw = np.concatenate([arrs["obs_flat"][t], arrs["action"][t]]).astype(np.float32)
                real_residual = (arrs["true_tip"][t + 1] - arrs["true_tip"][t]) - arrs["nominal_delta"][t]
                hist_window.append(np.concatenate([obs_raw, real_residual]).astype(np.float32))
            if len(hist_window) < HISTORY_LEN:
                continue
            last5 = np.stack(hist_window[-HISTORY_LEN:])
            with torch.no_grad():
                ctx = model.context_encoder(torch.from_numpy(last5).unsqueeze(0))[0].numpy()
            X.append(ctx)
            for p in param_names:
                Y[p].append(true_params.get(p, np.nan))
        return np.array(X), {p: np.array(v) for p, v in Y.items()}

    X_train, Y_train = collect(train_i)
    X_test, Y_test = collect(test_i, max_eps=len(test_i))

    out = {}
    for p in param_names:
        y_tr, y_te = Y_train[p], Y_test[p]
        if np.all(np.isnan(y_tr)) or np.std(y_tr) < 1e-9:
            out[p] = {"r2": None, "note": "parameter constant or absent in this dataset split"}
            continue
        # ridge-regularized closed-form linear probe
        Xb = np.concatenate([X_train, np.ones((len(X_train), 1))], axis=1)
        lam = 1e-2
        w = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ y_tr)
        Xb_te = np.concatenate([X_test, np.ones((len(X_test), 1))], axis=1)
        pred = Xb_te @ w
        ss_res = float(np.sum((y_te - pred) ** 2))
        ss_tot = float(np.sum((y_te - np.mean(y_tr)) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else None
        out[p] = {"r2": r2, "n_train": len(X_train), "n_test": len(X_test)}
    return out


def main() -> None:
    norm = json.loads((OUT_DIR / "normalization_stats_multistep.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    ckpt = CKPT_DIR / "model_D_seed0_multistep.pt"
    model = ModelD_AdaptivePhysicsResidual()
    model.load_state_dict(torch.load(ckpt))
    model.eval()

    print("[sec7] running context ablations...")
    ablation_results = run_ablations(model, x_mean, x_std, hist_mean, hist_std)
    print("[sec7] ablations done:", json.dumps({k: v["post_change_immediate_mean_one_step_mm"] for k, v in ablation_results.items()}))

    print("[sec7] running diagnostic probe...")
    probe_results = diagnostic_probe(model)
    print("[sec7] probe done:", probe_results)

    (OUT_DIR / "SECTION7_CONTEXT_ABLATION.json").write_text(json.dumps({"ablations": ablation_results, "diagnostic_probe_r2": probe_results}, indent=1))
    print("[sec7] DONE")


if __name__ == "__main__":
    main()
