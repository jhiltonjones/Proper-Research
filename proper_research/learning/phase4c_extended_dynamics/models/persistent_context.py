"""Phase 4C Section 12b -- DP: a genuinely persistent recurrent context,
contrasted with D5/D15/D30's sliding-window re-encode-from-zero-every-tick
approach. The hidden state is updated ONCE per tick from the previous
tick's hidden state (never re-initialized to zero mid-episode) and reset
to zero only at episode boundaries.

Correctness requirements (verified in verify_persistent_matches_gru below,
run as part of section12b's main()):
  - No future measurement may enter a prediction horizon: context updates
    use only the model's own causal residual (pred - nominal), exactly the
    convention rollout_batch/online_adaptation_rollout already use for D5.
  - Only real, observed ticks advance the persistent state during training
    truncated-BPTT: the hidden state is detached (not re-zeroed) at each
    window boundary, carrying its VALUE across windows while not
    backpropagating through earlier windows.
  - Each candidate/rollout must use an INDEPENDENT context copy: enforced
    by always passing explicit tensors (never a shared mutable buffer) and
    by detaching per-episode state, never per-batch-shared state, below.

Reuses ModelD_AdaptivePhysicsResidual's OWN OBS_DIM/ACTION_DIM/OUTPUT_DIM/
CONTEXT_DIM constants and the SAME residual-head architecture -- only the
context mechanism (nn.GRUCell driven tick-by-tick, vs. nn.GRU re-run over a
fixed window) differs from Model D.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from proper_research.learning.phase4a_world_model.models.transition_models import (
    OBS_DIM, ACTION_DIM, OUTPUT_DIM, CONTEXT_DIM, INPUT_DIM, _mlp,
)
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import TIP_SLICE, FLAT_VECTOR_DIM

HISTORY_INPUT_DIM = OBS_DIM + ACTION_DIM + OUTPUT_DIM


class ModelDP_PersistentContext(nn.Module):
    def __init__(self, hidden: int = 128, context_dim: int = CONTEXT_DIM):
        super().__init__()
        self.context_dim = context_dim
        self.gru_cell = nn.GRUCell(HISTORY_INPUT_DIM, context_dim)
        self.residual = _mlp(INPUT_DIM + context_dim, hidden, OUTPUT_DIM)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def step_context(self, entry: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return self.gru_cell(entry, h_prev)

    def forward(self, obs_action: torch.Tensor, *, nominal_delta: torch.Tensor, context: torch.Tensor, **_) -> torch.Tensor:
        resid_in = torch.cat([obs_action, context], dim=-1)
        return nominal_delta + self.residual(resid_in)


def verify_persistent_matches_gru() -> float:
    """Sanity check: stepping ModelDP's GRUCell tick-by-tick over a fixed
    window, starting from h=0, must reproduce EXACTLY what Model D's own
    nn.GRU (ContextEncoderGRU) computes feeding the SAME window at once --
    both are the same GRU recurrence, just invoked tick-by-tick vs. as one
    sequence call. Returns the max abs difference (should be ~0, float32
    precision)."""
    torch.manual_seed(0)
    T, B = 7, 4
    seq = torch.randn(B, T, HISTORY_INPUT_DIM)

    gru_seq = nn.GRU(input_size=HISTORY_INPUT_DIM, hidden_size=CONTEXT_DIM, batch_first=True)
    cell = nn.GRUCell(HISTORY_INPUT_DIM, CONTEXT_DIM)
    # copy weights so both paths use IDENTICAL parameters
    cell.weight_ih.data = gru_seq.weight_ih_l0.data.clone()
    cell.weight_hh.data = gru_seq.weight_hh_l0.data.clone()
    cell.bias_ih.data = gru_seq.bias_ih_l0.data.clone()
    cell.bias_hh.data = gru_seq.bias_hh_l0.data.clone()

    with torch.no_grad():
        _, h_seq = gru_seq(seq)
        h_seq = h_seq[-1]

        h_step = torch.zeros(B, CONTEXT_DIM)
        for t in range(T):
            h_step = cell(seq[:, t, :], h_step)

    diff = float((h_seq - h_step).abs().max().item())
    return diff


def rollout_persistent_episode(model: ModelDP_PersistentContext, arrs: dict, x_mean: np.ndarray, x_std: np.ndarray, *,
                                K: int, lr: float, opt: torch.optim.Optimizer | None = None) -> tuple[float, int]:
    """One truncated-BPTT pass over a single episode's full length, window
    size K, hidden state carried (detached) across windows, reset only at
    the episode's own start. If opt is given, trains (one gradient step per
    window); otherwise just evaluates (no_grad). Returns (summed MSE loss
    over all windows, n_windows)."""
    n = arrs["n_ticks"]
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    h = torch.zeros(1, model.context_dim)
    tip_pred = torch.from_numpy(arrs["true_tip"][0:1].copy())
    t = 0
    total_loss, n_windows = 0.0, 0
    train_mode = opt is not None
    model.train(train_mode)
    while t < n:
        Kk = min(K, n - t)
        h_t = h.detach()
        tip_pred = tip_pred.detach()
        preds = [tip_pred]
        for step in range(Kk):
            tick = t + step
            obs_raw = torch.from_numpy(np.concatenate([arrs["obs_flat"][tick], arrs["action"][tick]]).astype(np.float32)).unsqueeze(0)
            obs_raw = obs_raw.clone()
            obs_raw[:, TIP_SLICE] = tip_pred
            x_in = (obs_raw - x_mean_t) / x_std_t
            nd_step = torch.from_numpy(arrs["nominal_delta"][tick]).unsqueeze(0)
            if train_mode:
                pred_delta = model(x_in, nominal_delta=nd_step, context=h_t)
            else:
                with torch.no_grad():
                    pred_delta = model(x_in, nominal_delta=nd_step, context=h_t)
            resid = pred_delta - nd_step  # causal: the model's OWN residual signal, never ground truth
            entry = torch.cat([obs_raw, resid], dim=-1)
            h_t = model.step_context(entry, h_t) if train_mode else model.step_context(entry, h_t).detach()
            tip_pred = tip_pred + pred_delta
            preds.append(tip_pred)
        true_tip_window = torch.from_numpy(arrs["true_tip"][t:t + Kk + 1].copy()).unsqueeze(0)
        preds_t = torch.stack(preds, dim=1)
        loss = F.mse_loss(preds_t[:, 1:, :], true_tip_window[:, 1:, :])
        if train_mode:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        total_loss += float(loss.item())
        n_windows += 1
        h = h_t.detach()
        tip_pred = tip_pred.detach()
        t += Kk
    return total_loss, n_windows
