"""Phase 5A Section 8 -- physically interpretable reward function for
free-space magnetic guidewire tracking. Computed entirely from
ObservableState/PrivilegedState/TaskInfo fields already produced by the
reused `Phase4AWorldModelEnv` (no new physics). Reward is allowed to use
privileged state (true_tip_rel_base_m) even though a deployed policy's
OBSERVATION must not (Section 6) -- reward shaping during training is not
a deployment-time observation.

Reward terms (all bounded, reported individually in `info`), explicitly
decomposed per the directive's request to distinguish axial insertion
tracking from lateral magnetic steering:
  tracking_axial   : -tanh(|axial tip error| / scale) in [-1, 0] -- X
                      (insertion-axis) component only
  tracking_lateral : -tanh(|lateral tip error| / scale) in [-1, 0] -- Y,Z
                      (bending-plane) component only
  progress         : + NET forward fraction along the reference's own
                      monotonic parameterization this step, clamped >=0 so
                      it cannot be farmed by oscillating/crossing the same
                      point repeatedly (only genuine net advance counts)
  smoothness       : -||action - previous_action|| / action_scale, small,
                      discourages unnecessary high-frequency control
  completion       : one-off bonus at truncation without violation
  failure          : one-off penalty at termination (violation/solver
                      failure) -- never positive, never confusable with
                      genuine completion (distinct flags, never both true)

All coefficients are a first bounded pass (Section 8), not claimed final.
The primary SUCCESS metric for evaluation (Section 15) is physical
tracking accuracy/completion, independent of this scalar sum (directive's
explicit instruction) -- this reward exists only to shape training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    tracking_scale_mm: float = 5.0
    tracking_axial_coef: float = 1.0
    tracking_lateral_coef: float = 1.0
    progress_coef: float = 2.0
    smoothness_coef: float = 0.1
    action_scale: np.ndarray | None = None  # per-channel scale for smoothness; defaults to actuator limits
    completion_bonus: float = 10.0
    failure_penalty: float = -10.0


def _action_scale(cfg: RewardConfig) -> np.ndarray:
    if cfg.action_scale is not None:
        return cfg.action_scale
    return np.array([0.10] * 6 + [2.0e-3])


def compute_step_reward(
    *, task_info, prev_task_info, true_tip_m: np.ndarray,
    action: np.ndarray, previous_action: np.ndarray, terminated: bool, truncated: bool,
    cfg: RewardConfig = RewardConfig(),
) -> tuple[float, dict]:
    terms: dict[str, float] = {}

    if task_info.desired_tip_rel_base_m is not None:
        error_vec_mm = (np.asarray(true_tip_m) - np.asarray(task_info.desired_tip_rel_base_m)) * 1000.0
        axial_err_mm = abs(float(error_vec_mm[0]))
        lateral_err_mm = float(np.linalg.norm(error_vec_mm[1:]))
    else:
        axial_err_mm = lateral_err_mm = 0.0
    terms["tracking_axial"] = -float(np.tanh(axial_err_mm / cfg.tracking_scale_mm))
    terms["tracking_lateral"] = -float(np.tanh(lateral_err_mm / cfg.tracking_scale_mm))

    if task_info.path_fraction_complete is not None and prev_task_info is not None and prev_task_info.path_fraction_complete is not None:
        terms["progress"] = max(0.0, float(task_info.path_fraction_complete - prev_task_info.path_fraction_complete))
    else:
        terms["progress"] = 0.0

    scale = _action_scale(cfg)
    terms["smoothness"] = -float(np.linalg.norm((np.asarray(action) - np.asarray(previous_action)) / scale))

    terms["completion"] = cfg.completion_bonus if (truncated and not terminated) else 0.0
    terms["failure"] = cfg.failure_penalty if terminated else 0.0

    total = (cfg.tracking_axial_coef * terms["tracking_axial"] + cfg.tracking_lateral_coef * terms["tracking_lateral"]
             + cfg.progress_coef * terms["progress"] + cfg.smoothness_coef * terms["smoothness"]
             + terms["completion"] + terms["failure"])
    terms["axial_tip_error_mm"] = axial_err_mm
    terms["lateral_tip_error_mm"] = lateral_err_mm
    return float(total), terms
