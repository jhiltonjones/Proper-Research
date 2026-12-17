"""Phase 4B Section 4: differentiable (BPTT-through-time) multi-step
rollout, used ONLY for training. The eval-time rollout
(phase4a_world_model/models/recursive_rollout.py) stays numpy-based and
unchanged; this module exists because training requires gradients to
flow through the full K-step recursive chain back into the model's
weights, with the model consuming its OWN prior prediction at every
step it does not otherwise know (Section 4's explicit requirement).

Known/causal fields (joints, insertion estimate, magnet pose, dipole
direction, previous action) are taken directly from the dataset at
every step -- legitimate, since they evolve through already-audited
deterministic kinematics (Phase 4A Section 4) given the KNOWN action
sequence, not something being predicted. ONLY the tip-position slot of
the observation vector is overwritten with the running prediction.
Ground truth is NEVER substituted for the tip during the unroll -- only
used afterward, to compute the loss.
"""
from __future__ import annotations

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.envs.observation_types import FLAT_VECTOR_DIM
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import state7_from_observable

# ObservableState.as_flat_vector() layout: q(6) + insertion(1) + magnet_pos(3) + dipole_dir(3) + tip(3) + prev_action(7) = 23
TIP_SLICE = slice(6 + 1 + 3 + 3, 6 + 1 + 3 + 3 + 3)  # [13:16]
HISTORY_LEN = 5


def build_episode_arrays(episode: list, lin) -> dict:
    """Precompute, per tick of one episode, everything the differentiable
    rollout needs as plain arrays: obs_flat (uses the REAL/measured tip,
    only ever overwritten transiently inside the rollout loop, never
    mutated here), action, true_tip, and the FROZEN-linearization
    nominal_delta (insertion-leak-corrected, Section 2.2/3)."""
    n = len(episode)
    obs_flat = np.zeros((n + 1, FLAT_VECTOR_DIM), dtype=np.float32)
    true_tip = np.zeros((n + 1, 3), dtype=np.float32)
    action = np.zeros((n, 7), dtype=np.float32)
    nominal_delta = np.zeros((n, 3), dtype=np.float32)

    obs_flat[0] = episode[0].observable.as_flat_vector()
    true_tip[0] = episode[0].observable.measured_tip_rel_base_m
    for k, tr in enumerate(episode):
        obs_flat[k + 1] = tr.next_observable.as_flat_vector()
        true_tip[k + 1] = tr.next_observable.measured_tip_rel_base_m
        action[k] = tr.action
        state7_k = state7_from_observable(tr.observable)
        state7_k1 = state7_from_observable(tr.next_observable)
        nominal_delta[k] = (lin.predict(state7_k1) - lin.predict(state7_k)).astype(np.float32)
    return {"obs_flat": obs_flat, "true_tip": true_tip, "action": action, "nominal_delta": nominal_delta, "n_ticks": n}


def rollout_batch(model, batch_windows: list[tuple[dict, int, int]], x_mean, x_std, hist_mean, hist_std, K: int):
    """batch_windows: list of (episode_arrays, start_tick, K) -- K is
    fixed per call (same K for the whole batch, for simple vectorization).
    Returns (tip_preds (B,K+1,3) tensor incl. the known start, tip_true (B,K+1,3) np array)."""
    B = len(batch_windows)
    obs_dim = FLAT_VECTOR_DIM + 7

    obs_window = np.zeros((B, K, obs_dim), dtype=np.float32)
    nominal_window = np.zeros((B, K, 3), dtype=np.float32)
    true_tip_window = np.zeros((B, K + 1, 3), dtype=np.float32)
    for b, (arrs, t0, _) in enumerate(batch_windows):
        for step in range(K):
            tick = t0 + step
            obs_window[b, step, :FLAT_VECTOR_DIM] = arrs["obs_flat"][tick]
            obs_window[b, step, FLAT_VECTOR_DIM:] = arrs["action"][tick]
            nominal_window[b, step] = arrs["nominal_delta"][tick]
        true_tip_window[b] = arrs["true_tip"][t0:t0 + K + 1]

    tip_pred = torch.from_numpy(true_tip_window[:, 0, :].copy())  # known starting measurement, legitimate
    nominal_t = torch.from_numpy(nominal_window)
    hist_buf = [torch.zeros(B, obs_dim + 3) for _ in range(HISTORY_LEN)]  # zero-padded start, matches eval convention

    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    hist_mean_t, hist_std_t = torch.from_numpy(hist_mean), torch.from_numpy(hist_std)

    preds = [tip_pred]
    for step in range(K):
        obs_raw = torch.from_numpy(obs_window[:, step, :].copy())
        obs_raw = obs_raw.clone()
        obs_raw[:, TIP_SLICE] = tip_pred  # overwrite tip slot with the model's OWN running prediction (never ground truth)
        x_in = (obs_raw - x_mean_t) / x_std_t
        nd_step = nominal_t[:, step, :]

        hist_window = torch.stack(hist_buf[-HISTORY_LEN:], dim=1)  # (B, HISTORY_LEN, obs_dim+3)
        hist_n = (hist_window - hist_mean_t) / hist_std_t

        pred_delta = model(x_in, nominal_delta=nd_step, history=hist_n)
        resid = pred_delta - nd_step  # model's OWN residual signal, causal (no ground truth) -- matches eval
        hist_buf.append(torch.cat([obs_raw, resid], dim=-1))

        tip_pred = tip_pred + pred_delta
        preds.append(tip_pred)

    return torch.stack(preds, dim=1), true_tip_window  # (B, K+1, 3), (B, K+1, 3)


__all__ = ["build_episode_arrays", "rollout_batch", "TIP_SLICE", "HISTORY_LEN"]
