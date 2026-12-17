"""Phase 4B Section 3: corrected, genuinely-causal open-loop baselines.

Phase 4A's `constant_displacement` baseline (phase4a_world_model/models/
recursive_rollout.py) is NOT reused here because it reads the dataset's
ground-truth tip position at every tick of its "open-loop" rollout
(confirmed, SECTION2_IMPLEMENTATION_AUDIT.md) -- an information-leakage
bug, not a legitimate comparator. Its historical JSON output is left
untouched; this module provides the honest replacements.

All baselines here start from a PREDICTION START TICK `t0` partway
through an episode (not necessarily episode-start), so that a
genuinely causal "last known velocity" exists strictly BEFORE the
open-loop window begins; nothing computed from tick t0 onward ever
reads the dataset's ground truth again until the final error is
scored. Also fixes the second confirmed bug (SECTION2 audit): all
state7 construction here uses `insertion_obs_m` (the observable
estimate), never `privileged.true_insertion_m`.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import LocalJacobianLinearization, linearize

_buf = io.StringIO()


def state7_from_observable(observable, true_insertion_fallback: float | None = None) -> np.ndarray:
    """The ONLY correct way to build state7 for a nominal-physics query
    representing what a real deployed system would know: observable
    joints + OBSERVABLE (not privileged) insertion estimate."""
    return np.concatenate([observable.q_meas_rad, [observable.insertion_obs_m]])


def linearize_corrected(plant, observable) -> LocalJacobianLinearization:
    state7_0 = state7_from_observable(observable)
    with contextlib.redirect_stdout(_buf):
        return linearize(plant, state7_0)


def rollout_zero_motion(episode: list, t0: int) -> dict:
    """Predicts zero further displacement from t0 onward -- the floor
    any model must clear."""
    window = episode[t0:]
    tip0 = window[0].observable.measured_tip_rel_base_m.copy()
    true_trace = [tip0.copy()]
    pred_trace = [tip0.copy()]
    for tr in window:
        true_trace.append(tr.next_observable.measured_tip_rel_base_m.copy())
        pred_trace.append(tip0.copy())  # frozen forever -- genuinely open-loop
    return {"true": np.array(true_trace), "pred": np.array(pred_trace), "t0": t0}


def rollout_causal_constant_velocity(episode: list, t0: int) -> dict:
    """Freezes the LAST delta observed strictly BEFORE t0 (from
    tick t0-1 -> t0, a transition already in the past relative to the
    prediction window) and repeats it for every future step, WITHOUT
    ever re-reading ground truth during the window. If t0==0 there is
    no prior delta available, so this degrades gracefully to zero-motion
    (reported separately, never silently)."""
    if t0 == 0:
        result = rollout_zero_motion(episode, t0)
        result["degraded_to_zero_motion_no_prior_history"] = True
        return result
    prior_tr = episode[t0 - 1]
    frozen_delta = (prior_tr.next_observable.measured_tip_rel_base_m - prior_tr.observable.measured_tip_rel_base_m).copy()
    window = episode[t0:]
    tip_pred = window[0].observable.measured_tip_rel_base_m.copy()
    true_trace = [tip_pred.copy()]
    pred_trace = [tip_pred.copy()]
    for tr in window:
        tip_pred = tip_pred + frozen_delta
        true_trace.append(tr.next_observable.measured_tip_rel_base_m.copy())
        pred_trace.append(tip_pred.copy())
    return {"true": np.array(true_trace), "pred": np.array(pred_trace), "t0": t0, "frozen_delta_mm": (frozen_delta * 1000).tolist()}


def rollout_analytical_corrected(episode: list, plant, t0: int) -> dict:
    """Model A, re-linearized at t0 (not necessarily episode start),
    using the INSERTION-LEAK-FIXED state7 (Section 2.2)."""
    window = episode[t0:]
    lin = linearize_corrected(plant, window[0].observable)
    tip_pred = window[0].observable.measured_tip_rel_base_m.copy()
    true_trace = [tip_pred.copy()]
    pred_trace = [tip_pred.copy()]
    state7_0 = state7_from_observable(window[0].observable)
    for tr in window:
        state7_k1 = state7_from_observable(tr.next_observable)
        tip_pred = lin.predict(state7_k1)
        true_trace.append(tr.next_observable.measured_tip_rel_base_m.copy())
        pred_trace.append(tip_pred.copy())
    return {"true": np.array(true_trace), "pred": np.array(pred_trace), "t0": t0}


def actual_displacement_magnitude_mm(episode: list, t0: int, horizons=(1, 3, 5, 10, 15, 30)) -> dict:
    """How much the tip actually moved, in truth, from t0 to t0+h --
    characterizes how 'hard' the prediction task is at each horizon,
    independent of any model (Section 3's explicit ask)."""
    window = episode[t0:]
    tip0 = window[0].observable.measured_tip_rel_base_m
    out = {}
    for h in horizons:
        if h >= len(window):
            continue
        true_h = window[h - 1].next_observable.measured_tip_rel_base_m
        out[h] = float(np.linalg.norm(true_h - tip0) * 1000)
    return out


__all__ = [
    "state7_from_observable", "linearize_corrected", "rollout_zero_motion",
    "rollout_causal_constant_velocity", "rollout_analytical_corrected", "actual_displacement_magnitude_mm",
]
