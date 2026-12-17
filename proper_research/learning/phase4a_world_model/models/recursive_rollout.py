"""Phase 4A Section 15 (open-loop, def. A) / Section 16: shared
recursive-rollout machinery. At each future tick, every field of
ObservableState EXCEPT measured_tip_rel_base_m is taken directly from
the dataset's own recorded next_observable -- this is legitimate, not
an information leak, because those fields (joint/insertion/magnet
pose) evolve through DETERMINISTIC, already-audited kinematics
(Section 4) given the KNOWN action sequence; a real deployment would
know them exactly too. Only the beam's tip response is uncertain and
must be propagated from the model's OWN prior prediction, never from
ground truth -- that is what makes this "open-loop" rather than
receding-horizon (Section 15 definition B, not implemented this phase).
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Callable

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import LocalJacobianLinearization
from proper_research.learning.phase4a_world_model.models.transition_models import RecursiveGainBiasCorrector

HORIZONS = (1, 3, 5, 10, 15, 30)


def _obs_action_vec(observable, action, tip_override: np.ndarray) -> np.ndarray:
    obs = replace(observable, measured_tip_rel_base_m=tip_override)
    return np.concatenate([obs.as_flat_vector(), action]).astype(np.float32)


def rollout_torch_model(model, episode: list, lin: LocalJacobianLinearization, x_mean, x_std, hist_mean, hist_std,
                         history_len: int = 5) -> dict:
    model.eval()
    tip_pred = episode[0].observable.measured_tip_rel_base_m.copy()
    tip_true_trace = [episode[0].observable.measured_tip_rel_base_m.copy()]
    tip_pred_trace = [tip_pred.copy()]
    hist_buf = []
    with torch.no_grad():
        for tr in episode:
            obs_action = _obs_action_vec(tr.observable, tr.action, tip_pred)
            state7_k = np.concatenate([tr.observable.q_meas_rad, [tr.privileged.true_insertion_m]])
            state7_k1 = np.concatenate([tr.next_observable.q_meas_rad, [tr.next_privileged.true_insertion_m]])
            nominal_delta = (lin.predict(state7_k1) - lin.predict(state7_k)).astype(np.float32)

            x_in = torch.from_numpy(((obs_action - x_mean) / x_std).astype(np.float32)).unsqueeze(0)
            window = hist_buf[-history_len:]
            pad = [np.zeros(obs_action.shape[0] + 3, dtype=np.float32)] * max(0, history_len - len(window))
            hist_arr = np.array(pad + window)
            hist_n = torch.from_numpy(((hist_arr - hist_mean) / hist_std).astype(np.float32)).unsqueeze(0)
            pred_delta = model(x_in, nominal_delta=torch.from_numpy(nominal_delta).unsqueeze(0), history=hist_n)[0].numpy()

            resid_err_signal = pred_delta - nominal_delta  # OWN residual (not ground truth) -- what a deployment would actually have
            hist_buf.append(np.concatenate([obs_action, resid_err_signal]).astype(np.float32))

            tip_pred = tip_pred + pred_delta
            tip_true_trace.append(tr.next_observable.measured_tip_rel_base_m.copy())
            tip_pred_trace.append(tip_pred.copy())
    return {"true": np.array(tip_true_trace), "pred": np.array(tip_pred_trace)}


def rollout_nonlearned(kind: str, episode: list, lin: LocalJacobianLinearization) -> dict:
    tip_pred = episode[0].observable.measured_tip_rel_base_m.copy()
    tip_true_trace = [episode[0].observable.measured_tip_rel_base_m.copy()]
    tip_pred_trace = [tip_pred.copy()]
    corrector = RecursiveGainBiasCorrector() if kind == "recursive_gain_bias" else None
    prev_delta = np.zeros(3)
    for tr in episode:
        true_delta = tr.next_observable.measured_tip_rel_base_m - tr.observable.measured_tip_rel_base_m
        state7_k = np.concatenate([tr.observable.q_meas_rad, [tr.privileged.true_insertion_m]])
        state7_k1 = np.concatenate([tr.next_observable.q_meas_rad, [tr.next_privileged.true_insertion_m]])
        nominal_delta = lin.predict(state7_k1) - lin.predict(state7_k)
        if kind == "analytical_A":
            pred_delta = nominal_delta
        elif kind == "constant_displacement":
            pred_delta = prev_delta
        elif kind == "recursive_gain_bias":
            pred_delta = corrector.predict(nominal_delta)
            corrector.update(nominal_delta, true_delta)  # online update uses the just-observed true delta, legitimate (it IS a measurement-driven online estimator)
        else:
            raise ValueError(kind)
        tip_pred = tip_pred + pred_delta
        prev_delta = true_delta
        tip_true_trace.append(tr.next_observable.measured_tip_rel_base_m.copy())
        tip_pred_trace.append(tip_pred.copy())
    return {"true": np.array(tip_true_trace), "pred": np.array(tip_pred_trace)}


def horizon_errors_mm(trace: dict, horizons=HORIZONS) -> dict:
    true_, pred_ = trace["true"], trace["pred"]
    out = {}
    for h in horizons:
        if h >= len(true_):
            continue
        err_mm = np.linalg.norm(pred_[h] - true_[h]) * 1000
        out[h] = float(err_mm)
    return out


__all__ = ["rollout_torch_model", "rollout_nonlearned", "horizon_errors_mm", "HORIZONS"]
