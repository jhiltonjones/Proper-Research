"""Phase 4D Sections 3-5 -- Model BP (new) and Model DP (retrained here,
full L dataset, Section 6), sharing one persistent-context mechanism.

Model BP = Model B's fully-learned dynamics head (no analytical/nominal
term at all) + a persistent GRU-based mechanical context.
Model DP = Model D's physics-residual head (nominal_delta + residual) +
the SAME persistent context mechanism -- this supersedes Phase 4C's
`phase4c_extended_dynamics/models/persistent_context.py` prototype, which
grounded its context update in the model's OWN self-residual (predicted
delta minus nominal delta) during training, not a genuine measured
prediction error. That file is left untouched for provenance; this one
is the Phase 4D version, used for all of Phase 4D's own training/eval.

context_t = encoder(context_previous, observation_t, previous_action,
previous_prediction_error) -- exactly the directive's formula. The
"previous prediction error" is computed causally: it is the error of a
forecast issued at tick t-1 (using context as of t-1 and the TRUE state
at t-1), compared against the TRUE measurement at t, which has just
arrived. No future measurement is ever used to produce it.

Persistent (real, episode-long) context vs. imagined (hypothetical,
candidate-rollout) context are kept strictly separate: `rollout_episode`
below advances the REAL context h once per training window, grounded
only in true per-tick residuals; the K-step loss inside that window is
computed against an `imagined_h` that starts as a COPY of the real
context and, depending on `imagined_context_mode`, is either held frozen
or evolves using the model's OWN (hypothetical, not measured) residuals
for the remaining within-window steps. The imagined copy never writes
back into the real `h`, and the real `h` never incorporates anything
from a hypothetical rollout.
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

HISTORY_INPUT_DIM = OBS_DIM + ACTION_DIM + OUTPUT_DIM  # observation_t (23) + previous_action (7) + previous_prediction_error (3) = 33

# A one-step tip displacement is ~0.5mm typically (measured on dataset L); the
# residual a trained model leaves uncorrected is smaller still. 1mm is used to
# bring pred_error into roughly the same O(1) normalized range as obs/action
# below -- without this, pred_error entered the GRU at its raw ~1e-4..1e-3 m
# scale while obs/action entered near unit scale, which was found (Section 7)
# to saturate the GRU's hidden state to a near-constant fixed point regardless
# of input history, making the persistent context carry essentially no
# information. This constant is a normalization choice, not a physical one.
PRED_ERROR_SCALE_M = 1e-3


class PersistentDynamicsModel(nn.Module):
    """use_nominal=False -> Model BP (fully learned, no physics term).
    use_nominal=True  -> Model DP (physics-residual).
    Both get a zero-initialized final head layer: Phase 4B's own Section 4
    found that a fully-learned model with no physics anchor (its Model B)
    compounds explosively under recursive multi-step BPTT at default init
    (val MSE 1e7 -> 5.8e17 -> NaN by K=5/K=10), fixed there by zero-init
    (same documented fix physics-residual models get for free from their
    nominal term). BP inherits the identical risk (same "no physics
    anchor" property) and the identical fix."""

    def __init__(self, use_nominal: bool, hidden: int = 128, context_dim: int = CONTEXT_DIM):
        super().__init__()
        self.use_nominal = use_nominal
        self.context_dim = context_dim
        self.gru_cell = nn.GRUCell(HISTORY_INPUT_DIM, context_dim)
        self.head = _mlp(INPUT_DIM + context_dim, hidden, OUTPUT_DIM)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def step_context(self, entry: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return self.gru_cell(entry, h_prev)

    def forward(self, obs_action: torch.Tensor, *, context: torch.Tensor, nominal_delta: torch.Tensor | None = None, **_) -> torch.Tensor:
        out = self.head(torch.cat([obs_action, context], dim=-1))
        if self.use_nominal:
            return nominal_delta + out
        return out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _obs_action(arrs: dict, tick: int, tip_override: np.ndarray | None = None) -> np.ndarray:
    v = np.concatenate([arrs["obs_flat"][tick], arrs["action"][tick]]).astype(np.float32)
    if tip_override is not None:
        v = v.copy()
        v[TIP_SLICE] = tip_override
    return v


def _ground_step(model: PersistentDynamicsModel, arrs: dict, x_mean: np.ndarray, x_std: np.ndarray,
                  h: torch.Tensor, tick: int) -> torch.Tensor:
    """Advance the REAL persistent context from tick-1 to tick using a
    genuine one-step forecast (issued under h as of tick-1, from the TRUE
    state at tick-1) compared against the TRUE measurement at `tick`,
    which has just arrived. Never touches tick or later data before this
    call. Must run for every tick>0, independent of any loss-window
    size -- a real deployed system receives a measurement every control
    tick no matter how far ahead a candidate rollout looks."""
    x_prev = torch.from_numpy(((_obs_action(arrs, tick - 1) - x_mean) / x_std).astype(np.float32)).unsqueeze(0)
    nd_prev = torch.from_numpy(arrs["nominal_delta"][tick - 1]).unsqueeze(0)
    with torch.no_grad():
        grounding_pred_delta = model(x_prev, nominal_delta=nd_prev, context=h).squeeze(0).numpy()
    true_delta_prev = arrs["true_tip"][tick] - arrs["true_tip"][tick - 1]
    pred_error = (true_delta_prev - grounding_pred_delta).astype(np.float32)
    obs_norm = (arrs["obs_flat"][tick] - x_mean[:OBS_DIM]) / x_std[:OBS_DIM]
    action_norm = (arrs["action"][tick - 1] - x_mean[OBS_DIM:]) / x_std[OBS_DIM:]
    entry = np.concatenate([obs_norm, action_norm, pred_error / PRED_ERROR_SCALE_M]).astype(np.float32)
    return model.step_context(torch.from_numpy(entry).unsqueeze(0), h)


def rollout_episode(model: PersistentDynamicsModel, arrs: dict, x_mean: np.ndarray, x_std: np.ndarray, *,
                     K: int, opt: torch.optim.Optimizer | None = None, imagined_context_mode: str = "frozen",
                     backward_only: bool = False, loss_scale: float = 1.0) -> tuple[float, int]:
    """One truncated-BPTT pass over a whole episode. Windows of size K
    (shorter at the episode's tail) bound the loss computation and the
    BPTT/opt.step()/detach boundary, but the REAL persistent context h is
    grounded at EVERY tick (via `_ground_step`), not just once per
    window -- a deployed system is grounded every control tick regardless
    of how far ahead any one candidate rollout looks, and training must
    match that or the context update function is never exercised at its
    actual deployment cadence for K>1 (this was a real bug in an earlier
    draft: grounding was gated to once per K-tick window, starving larger
    K of dense adaptation signal during training while the architecture
    was always *evaluated* with dense per-tick grounding -- a train/eval
    mismatch that made K=1 training spuriously look best).
    The K-step loss is computed from an independent `imagined_h` copy
    that snapshots h right after it is grounded at the window's first
    tick, and either stays frozen (`imagined_context_mode="frozen"`,
    Protocol-A-style) or is updated hypothetically from the model's own
    residuals within the window (`"causal_hypothetical"`, approximating
    Protocol-B-style continued adaptation inside a lookahead). Returns
    (summed loss, n_windows).

    `backward_only`: when True and `opt` is not None, each window's loss
    is scaled by 1/`loss_scale` and backpropagated, but `opt.zero_grad()`/
    `clip_grad_norm_`/`opt.step()` are left to the caller -- this lets a
    caller accumulate gradients over a BATCH of episodes (as Phase
    4B/4C's own `train_stage` batches 32-64 windows) before taking one
    optimizer step, instead of one step per single transition. An
    earlier draft called `opt.step()` after every K=1 window (effectively
    batch size 1, ~73k noisy steps/epoch) and this reliably killed the
    second hidden layer's ReLU units dead (zero activation for every
    input, in every one of 6 trained models) within the first epoch,
    collapsing the network to a constant (bias-only) output regardless of
    obs/action/context -- not a property of the architecture or the
    training recipe choice, just unaveraged per-example gradient noise.
    Mini-batching is the fix; `backward_only=False` (default) keeps the
    original single-episode-is-the-batch behavior for standalone/eval use
    (e.g. the regression tests)."""
    n = arrs["n_ticks"]
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    h = torch.zeros(1, model.context_dim)
    train_mode = opt is not None
    model.train(train_mode)
    total_loss, n_windows = 0.0, 0
    t = 0
    while t < n:
        Kk = min(K, n - t)
        imagined_h = None
        tip_pred = torch.from_numpy(arrs["true_tip"][t:t + 1].copy())
        preds = [tip_pred]
        for step in range(Kk):
            tick = t + step
            if tick > 0:
                h = _ground_step(model, arrs, x_mean, x_std, h, tick)
            if step == 0:
                imagined_h = h
            obs_raw = torch.from_numpy(_obs_action(arrs, tick, tip_override=tip_pred[0].detach().numpy())).unsqueeze(0)
            x_in = (obs_raw - x_mean_t) / x_std_t
            nd_step = torch.from_numpy(arrs["nominal_delta"][tick]).unsqueeze(0)
            pred_delta = model(x_in, nominal_delta=nd_step, context=imagined_h)
            if imagined_context_mode == "causal_hypothetical":
                imagined_resid = pred_delta - nd_step  # hypothetical/own residual -- legitimate ONLY inside this imagined copy
                imagined_entry = torch.cat([x_in, imagined_resid / PRED_ERROR_SCALE_M], dim=-1)
                imagined_h = model.step_context(imagined_entry, imagined_h)
            tip_pred = tip_pred + pred_delta
            preds.append(tip_pred)

        true_tip_window = torch.from_numpy(arrs["true_tip"][t:t + Kk + 1].copy()).unsqueeze(0)
        preds_t = torch.stack(preds, dim=1)
        loss = F.mse_loss(preds_t[:, 1:, :], true_tip_window[:, 1:, :])
        if train_mode:
            if backward_only:
                (loss / loss_scale).backward()
            else:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
        total_loss += float(loss.item())
        n_windows += 1
        h = h.detach()
        t += Kk
    return total_loss, n_windows
