"""Phase 4B Section 5: Protocol A (open-loop) and Protocol B (online
adaptation) evaluation, clearly separated, with EQUIVALENT information
access across all models -- the gap identified in Section 2's audit
(Model D never got real post-change measurements in Phase 4A's Section
16) is fixed here: Protocol B gives every model a genuine real
measurement every control tick.

Protocol A (open-loop): initialize from one real measurement at t0,
roll forward H steps consuming only the model's own predictions and
the KNOWN future action sequence. No future measurement is ever used.
(Already implemented for Models B/C/D in
phase4b_adaptive_prediction/models/eval_rollout.py and for the
baselines in causal_baselines.py; re-exported here for a single
import surface.)

Protocol B (online adaptation): at every control tick t,
  1. the REAL simulated tip measurement at t is available,
  2. it is compared against the prediction made for t (from t-1),
  3. the model's history (Model D's GRU window) / gain-bias state is
     updated with the REAL residual (true_delta - nominal_delta),
     never the model's own hypothetical residual,
  4. a FRESH set of H-step-ahead open-loop rollouts is issued from t,
     using a COPY of the current real context -- so scoring a
     hypothetical future never contaminates the persistent, causal
     state carried forward to t+1,
  5. the environment (here: the pre-recorded episode) advances by one
     real tick, and the loop repeats.
A frozen-context variant (context fixed at its value from the LAST
tick before some reference point, e.g. just before a hidden change)
is also provided for the Section 6 "frozen vs causally propagated"
comparison the directive asks for.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import (
    rollout_analytical_corrected, rollout_causal_constant_velocity, rollout_zero_motion, state7_from_observable,
)
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import HISTORY_LEN, TIP_SLICE
from proper_research.learning.phase4b_adaptive_prediction.models.eval_rollout import rollout_torch_model_corrected

__all__ = [
    "rollout_torch_model_corrected", "rollout_zero_motion", "rollout_causal_constant_velocity", "rollout_analytical_corrected",
    "online_adaptation_rollout", "online_adaptation_rollout_gain_bias",
]


def _one_step_predict(model, obs_raw: np.ndarray, nominal_delta: np.ndarray, hist_buf: list, x_mean, x_std, hist_mean, hist_std):
    obs_dim = obs_raw.shape[0]
    x_in = torch.from_numpy(((obs_raw - x_mean) / x_std).astype(np.float32)).unsqueeze(0)
    window = hist_buf[-HISTORY_LEN:]
    pad = [np.zeros(obs_dim + 3, dtype=np.float32)] * max(0, HISTORY_LEN - len(window))
    hist_arr = np.array(pad + window)
    hist_n = torch.from_numpy(((hist_arr - hist_mean) / hist_std).astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        pred_delta = model(x_in, nominal_delta=torch.from_numpy(nominal_delta.astype(np.float32)).unsqueeze(0), history=hist_n)[0].numpy()
    return pred_delta


def online_adaptation_rollout(model, episode_arrays: dict, x_mean, x_std, hist_mean, hist_std,
                               horizons=(1, 3, 5, 10, 15), context_mode: str = "causal",
                               freeze_context_at_tick: int | None = None, shuffled_hist_source: list | None = None) -> dict:
    """context_mode: "causal" (real, continuously-updated history -- the
    correct Protocol B), "zeroed" (history always all-zero), "reset"
    (history cleared to empty every tick), "frozen" (history stops
    updating at `freeze_context_at_tick`, held at whatever it was then),
    "shuffled" (history entries drawn from `shuffled_hist_source`, an
    unrelated episode's real history trace, instead of this episode's
    own) -- Section 7's ablation set, implemented once here so Sections
    6/7/8 all share one audited code path."""
    model.eval()
    n = episode_arrays["n_ticks"]
    obs_flat, action, nominal_delta, true_tip = (episode_arrays[k] for k in ("obs_flat", "action", "nominal_delta", "true_tip"))
    obs_dim = obs_flat.shape[1] + 7

    persistent_hist: list[np.ndarray] = []
    one_step_err_mm = []
    horizon_preds = {h: [] for h in horizons}  # list of (tick_issued, pred_tip, true_tip) per horizon
    frozen_hist_snapshot = None

    for t in range(n):
        obs_raw_t = np.concatenate([obs_flat[t], action[t]]).astype(np.float32)
        # obs_raw_t's tip slot already holds the REAL measured tip at t (ground truth) -- correct for Protocol B

        if context_mode == "zeroed":
            effective_hist = [np.zeros(obs_dim + 3, dtype=np.float32)] * HISTORY_LEN
        elif context_mode == "reset":
            effective_hist = []
        elif context_mode == "frozen" and freeze_context_at_tick is not None and t >= freeze_context_at_tick:
            effective_hist = frozen_hist_snapshot if frozen_hist_snapshot is not None else list(persistent_hist)
        elif context_mode == "shuffled" and shuffled_hist_source is not None:
            src_t = min(t, len(shuffled_hist_source) - 1)
            effective_hist = shuffled_hist_source[max(0, src_t - HISTORY_LEN):src_t]
        else:
            effective_hist = list(persistent_hist)

        # Hypothetical H-step lookahead(s) from an INDEPENDENT COPY of the current real context -- never mutates persistent state.
        for h in horizons:
            if t + h >= n + 1 or t + h > n:
                continue
            hist_copy = list(effective_hist)
            tip_pred = true_tip[t].copy()
            for step in range(h):
                tick = t + step
                if tick >= n:
                    break
                obs_raw = np.concatenate([obs_flat[tick], action[tick]]).astype(np.float32)
                obs_raw[TIP_SLICE] = tip_pred
                pred_delta = _one_step_predict(model, obs_raw, nominal_delta[tick], hist_copy, x_mean, x_std, hist_mean, hist_std)
                resid = pred_delta - nominal_delta[tick]  # hypothetical/own residual -- legitimate ONLY inside this lookahead copy
                hist_copy.append(np.concatenate([obs_raw, resid]).astype(np.float32))
                tip_pred = tip_pred + pred_delta
            if t + h <= n:
                horizon_preds[h].append({"tick": t, "pred_tip": tip_pred.copy(), "true_tip": true_tip[t + h].copy()})

        # The ACTUAL one real step forward: predict t->t+1, then immediately correct using the REAL t+1 measurement.
        if t + 1 <= n - 0 and t < n:
            pred_delta_1 = _one_step_predict(model, obs_raw_t, nominal_delta[t], effective_hist, x_mean, x_std, hist_mean, hist_std)
            pred_tip_t1 = true_tip[t] + pred_delta_1
            real_tip_t1 = true_tip[t + 1]
            one_step_err_mm.append(float(np.linalg.norm(pred_tip_t1 - real_tip_t1) * 1000))

            if context_mode not in ("frozen",) or freeze_context_at_tick is None or t < freeze_context_at_tick:
                real_residual = (real_tip_t1 - true_tip[t]) - nominal_delta[t]  # the GENUINE measurement-driven update (fixes Bug #2)
                persistent_hist.append(np.concatenate([obs_raw_t, real_residual]).astype(np.float32))
                if freeze_context_at_tick is not None and t == freeze_context_at_tick - 1:
                    frozen_hist_snapshot = list(persistent_hist)

    return {"one_step_err_mm": one_step_err_mm, "horizon_preds": horizon_preds}


def online_adaptation_rollout_gain_bias(episode_arrays: dict) -> dict:
    from proper_research.learning.phase4a_world_model.models.transition_models import RecursiveGainBiasCorrector
    n = episode_arrays["n_ticks"]
    nominal_delta, true_tip = episode_arrays["nominal_delta"], episode_arrays["true_tip"]
    corrector = RecursiveGainBiasCorrector()
    one_step_err_mm = []
    horizon_preds = {h: [] for h in (1, 3, 5, 10, 15)}
    for t in range(n):
        for h in (1, 3, 5, 10, 15):
            if t + h > n:
                continue
            tip_pred = true_tip[t].copy()
            shadow = copy.deepcopy(corrector)
            for step in range(h):
                tick = t + step
                nd = nominal_delta[tick]
                pred_delta = shadow.predict(nd)
                tip_pred = tip_pred + pred_delta
                # hypothetical lookahead cannot see the real future; freeze shadow's gain/bias (no update) during lookahead
            horizon_preds[h].append({"tick": t, "pred_tip": tip_pred.copy(), "true_tip": true_tip[t + h].copy()})
        pred_delta_1 = corrector.predict(nominal_delta[t])
        pred_tip_t1 = true_tip[t] + pred_delta_1
        real_tip_t1 = true_tip[t + 1]
        one_step_err_mm.append(float(np.linalg.norm(pred_tip_t1 - real_tip_t1) * 1000))
        true_delta = real_tip_t1 - true_tip[t]
        corrector.update(nominal_delta[t], true_delta)
    return {"one_step_err_mm": one_step_err_mm, "horizon_preds": horizon_preds}


def online_adaptation_fixed_analytical(episode_arrays: dict, horizons=(1, 3, 5, 10, 15)) -> dict:
    """Section 8 baseline: the analytical nominal term ALONE, anchored
    ONCE at t=0 and NEVER re-anchored to any later real measurement --
    a single running open-loop trajectory for the whole episode, the
    absolute floor every adaptive/re-anchored mechanism should beat."""
    n = episode_arrays["n_ticks"]
    nominal_delta, true_tip = episode_arrays["nominal_delta"], episode_arrays["true_tip"]
    trace = [true_tip[0].copy()]
    tip_pred = true_tip[0].copy()
    for step in range(n):
        tip_pred = tip_pred + nominal_delta[step]
        trace.append(tip_pred.copy())
    trace = np.array(trace)  # (n+1, 3), the single never-corrected trajectory
    one_step_err_mm = [float(np.linalg.norm(trace[t + 1] - true_tip[t + 1]) * 1000) for t in range(n)]
    horizon_preds = {h: [{"tick": t, "pred_tip": trace[t + h].copy(), "true_tip": true_tip[t + h].copy()}
                          for t in range(n) if t + h <= n] for h in horizons}
    return {"one_step_err_mm": one_step_err_mm, "horizon_preds": horizon_preds}


def online_adaptation_measurement_anchored_analytical(episode_arrays: dict, horizons=(1, 3, 5, 10, 15)) -> dict:
    """Section 8 baseline: at every control tick, re-anchor the rollout
    to the REAL measured tip (genuine Protocol-B measurement access),
    then add the (still-fixed, un-corrected) analytical nominal delta
    for each future step -- real feedback without any gain/bias
    estimation, isolating what re-anchoring alone buys."""
    n = episode_arrays["n_ticks"]
    nominal_delta, true_tip = episode_arrays["nominal_delta"], episode_arrays["true_tip"]
    one_step_err_mm = []
    horizon_preds = {h: [] for h in horizons}
    for t in range(n):
        for h in horizons:
            if t + h > n:
                continue
            tip_pred = true_tip[t].copy()  # re-anchored to the REAL measurement at t, every tick
            for step in range(h):
                tip_pred = tip_pred + nominal_delta[t + step]
            horizon_preds[h].append({"tick": t, "pred_tip": tip_pred.copy(), "true_tip": true_tip[t + h].copy()})
        pred_tip_t1 = true_tip[t] + nominal_delta[t]
        one_step_err_mm.append(float(np.linalg.norm(pred_tip_t1 - true_tip[t + 1]) * 1000))
    return {"one_step_err_mm": one_step_err_mm, "horizon_preds": horizon_preds}
