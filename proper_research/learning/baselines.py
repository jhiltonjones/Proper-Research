"""Frozen-Jacobian and reference-indexed scheduled-Jacobian baselines.

Step 6: "Compare the learned Jacobian against: the existing frozen
Jacobian; the reference-indexed scheduled Jacobian; the nonlinear
solver's local sensitivity." The solver's own local sensitivity IS the
label (``adapter.continuous_output_jacobian``, see
``feature_schema.py``'s module docstring) -- that comparison is simply
"how close is the learned prediction to the dataset's ``J`` column," and
is reported directly in ``evaluate.py``. This module implements the two
genuinely distinct ALTERNATIVE predictors:

``FrozenJacobianBaseline``
    One Jacobian, computed once at a reference configuration, reused
    unchanged everywhere. This is the online hardware runners' "frozen
    Jacobian" mode (see e.g. ``make_publication_figures.py``,
    ``run_mpc_delay_aware_vessel.py``), reproduced here against the
    OFFLINE dataset rather than against a live hardware run.

``ScheduledJacobianBaseline``
    A reference-indexed lookup: precompute the ground-truth Jacobian at
    every ``stride``-th step of a given trajectory, then for any other
    step on that SAME trajectory, predict by looking up the nearest
    precomputed index. This is a self-contained analogue of the online
    ``rectangle_stage_a/common.py:build_or_load_schedule`` mechanism
    (indexed lookup along one planned path), not a call into that
    hardware-only code -- it needs a ``plan_dir`` and
    ``plan_shape_summary.json`` this offline package does not produce.
    The analogue preserves the mechanism's defining property (schedule
    entries are tied to ONE trajectory's progress index, not usable as a
    general function of configuration) so the comparison is honest: a
    scheduled Jacobian is evaluated only along the trajectory it was
    built from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FrozenJacobianBaseline:
    J_frozen: np.ndarray  # (3, 7)

    def predict(self, n_queries: int) -> np.ndarray:
        return np.repeat(self.J_frozen[None, :, :], n_queries, axis=0)


@dataclass
class ZeroJacobianBaseline:
    """Predicts ``J = 0`` everywhere -- i.e. "an actuator step produces
    no tip motion." The weakest possible baseline (2026-12-07 directive,
    Phase 5 item 5): any learned model failing to beat this on
    displacement error has learned nothing useful about the mapping."""

    def predict(self, n_queries: int) -> np.ndarray:
        return np.zeros((n_queries, 3, 7))


@dataclass
class ScheduledJacobianBaseline:
    """Nearest-index lookup over one trajectory's precomputed Jacobians."""

    schedule_step_indices: np.ndarray  # (K,) step indices with a stored J
    schedule_J: np.ndarray  # (K, 3, 7)

    @classmethod
    def build(cls, step_indices: np.ndarray, J_true: np.ndarray, stride: int) -> "ScheduledJacobianBaseline":
        order = np.argsort(step_indices)
        step_indices = step_indices[order]
        J_true = J_true[order]
        picked = np.arange(0, len(step_indices), stride)
        return cls(schedule_step_indices=step_indices[picked], schedule_J=J_true[picked])

    def predict(self, query_step_indices: np.ndarray) -> np.ndarray:
        out = np.empty((len(query_step_indices), 3, 7))
        for i, step in enumerate(query_step_indices):
            nearest = int(np.argmin(np.abs(self.schedule_step_indices - step)))
            out[i] = self.schedule_J[nearest]
        return out


@dataclass
class PinvJacobianController:
    """A simple proportional inverse-Jacobian controller: ``u = kp * pinv(J) @ error``.

    A deliberately minimal analogue of this repository's existing
    inverse-Jacobian controllers (e.g.
    ``controllers/inverse_jacobian_7dof_delay_aware.py``), used as the
    "existing inverse-Jacobian baseline" step 7 asks the RL smoke test to
    compare against. It is NOT that production controller (which adds
    delay-awareness, null-space damping, and trust-region clipping this
    bounded smoke test does not need to reproduce) -- that distinction is
    documented here rather than silently presented as the real thing.

    ``jacobian_fn(state7) -> (3, 7)`` is supplied by the caller so the
    SAME controller shape can be driven by either the nonlinear solver's
    ground-truth Jacobian or a learned ``MLPJacobianModel``'s prediction
    -- the comparison ``evaluate.py``/``rl_train_smoke.py`` actually cares
    about.
    """

    jacobian_fn: Any
    kp: float = 2.0
    damping: float = 1e-3
    joint_rate_limit: float = 0.5
    insertion_rate_limit: float = 0.02

    def act(self, state7: np.ndarray, tip_to_target_base: np.ndarray) -> np.ndarray:
        J = np.asarray(self.jacobian_fn(state7), dtype=float).reshape(3, 7)
        JJt = J @ J.T + self.damping * np.eye(3)
        u = self.kp * (J.T @ np.linalg.solve(JJt, tip_to_target_base))
        u[:6] = np.clip(u[:6], -self.joint_rate_limit, self.joint_rate_limit)
        u[6] = float(np.clip(u[6], -self.insertion_rate_limit, self.insertion_rate_limit))
        return u


def frobenius_errors(J_pred: np.ndarray, J_true: np.ndarray) -> np.ndarray:
    """Per-sample relative Frobenius error, shape (N,)."""
    diff = np.linalg.norm((J_pred - J_true).reshape(len(J_true), -1), axis=1)
    denom = np.maximum(np.linalg.norm(J_true.reshape(len(J_true), -1), axis=1), 1e-12)
    return diff / denom


def frobenius_errors_by_column_group(J_pred: np.ndarray, J_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample relative Frobenius error, split into the 6 joint columns
    and the 1 insertion column -- reported separately because (see
    ``jacobian_model.py``'s ``fit_normalization`` docstring) the
    insertion column is ``O(1)`` while the joint columns are ``O(1e-3)``
    for this geometry even after physical scaling, so a single pooled
    Frobenius number can hide one column group being much worse than the
    other. Returns ``(joint_errors, insertion_errors)``, each shape (N,).
    """
    diff = J_pred - J_true
    joint_diff = np.linalg.norm(diff[:, :, :6].reshape(len(J_true), -1), axis=1)
    joint_denom = np.maximum(np.linalg.norm(J_true[:, :, :6].reshape(len(J_true), -1), axis=1), 1e-12)
    insertion_diff = np.linalg.norm(diff[:, :, 6], axis=1)
    insertion_denom = np.maximum(np.linalg.norm(J_true[:, :, 6], axis=1), 1e-12)
    return joint_diff / joint_denom, insertion_diff / insertion_denom


def wrong_direction_fraction(J_pred: np.ndarray, J_true: np.ndarray) -> float:
    """Fraction of (sample, actuator-column) pairs where the predicted
    tip-displacement direction for that column points substantially
    opposite the true one (cosine similarity < 0) -- a qualitatively
    different failure from a scaled-magnitude error: it means a
    controller using this prediction would push that actuator the WRONG
    WAY, not just by the wrong amount. Pools all 7 columns (6 joint + 1
    insertion) across all samples given.
    """
    pred_flat = J_pred.transpose(0, 2, 1).reshape(-1, 3)
    true_flat = J_true.transpose(0, 2, 1).reshape(-1, 3)
    pred_norm = np.linalg.norm(pred_flat, axis=1)
    true_norm = np.linalg.norm(true_flat, axis=1)
    valid = (pred_norm > 1e-9) & (true_norm > 1e-9)
    if not np.any(valid):
        return float("nan")
    cos = np.sum(pred_flat[valid] * true_flat[valid], axis=1) / (pred_norm[valid] * true_norm[valid])
    return float(np.mean(cos < 0.0))


__all__ = [
    "FrozenJacobianBaseline",
    "ZeroJacobianBaseline",
    "ScheduledJacobianBaseline",
    "PinvJacobianController",
    "frobenius_errors",
    "frobenius_errors_by_column_group",
    "wrong_direction_fraction",
]
