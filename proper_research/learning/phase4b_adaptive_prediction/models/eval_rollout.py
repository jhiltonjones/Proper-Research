"""Phase 4B eval-time (no_grad, numpy-friendly) open-loop rollout for
Models B/C/D, mirroring phase4a_world_model's rollout_torch_model but
using the insertion-leak-corrected nominal term (Section 2.2/3) and
Phase 4B's own normalization stats. Used for Section 15-equivalent
re-evaluation of both the original one-step checkpoints (as controls)
and the new multi-step-trained checkpoints.
"""
from __future__ import annotations

import numpy as np
import torch

from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import HISTORY_LEN, TIP_SLICE


def rollout_torch_model_corrected(model, episode_arrays: dict, t0: int, K: int, x_mean, x_std, hist_mean, hist_std) -> dict:
    model.eval()
    obs_flat = episode_arrays["obs_flat"]
    action = episode_arrays["action"]
    nominal_delta = episode_arrays["nominal_delta"]
    true_tip = episode_arrays["true_tip"]

    tip_pred = true_tip[t0].copy()
    true_trace = [true_tip[t0].copy()]
    pred_trace = [tip_pred.copy()]
    hist_buf = []
    obs_dim = obs_flat.shape[1] + 7
    with torch.no_grad():
        for step in range(K):
            tick = t0 + step
            obs_raw = np.concatenate([obs_flat[tick], action[tick]]).astype(np.float32)
            obs_raw[TIP_SLICE] = tip_pred
            x_in = torch.from_numpy(((obs_raw - x_mean) / x_std).astype(np.float32)).unsqueeze(0)
            nd = nominal_delta[tick].astype(np.float32)

            window = hist_buf[-HISTORY_LEN:]
            pad = [np.zeros(obs_dim + 3, dtype=np.float32)] * max(0, HISTORY_LEN - len(window))
            hist_arr = np.array(pad + window)
            hist_n = torch.from_numpy(((hist_arr - hist_mean) / hist_std).astype(np.float32)).unsqueeze(0)

            pred_delta = model(x_in, nominal_delta=torch.from_numpy(nd).unsqueeze(0), history=hist_n)[0].numpy()
            resid = pred_delta - nd
            hist_buf.append(np.concatenate([obs_raw, resid]).astype(np.float32))

            tip_pred = tip_pred + pred_delta
            true_trace.append(true_tip[tick + 1].copy())
            pred_trace.append(tip_pred.copy())
    return {"true": np.array(true_trace), "pred": np.array(pred_trace), "t0": t0}


__all__ = ["rollout_torch_model_corrected"]
