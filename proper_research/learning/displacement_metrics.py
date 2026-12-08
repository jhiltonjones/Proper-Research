"""Realistic actuator-to-tip displacement error (not just Frobenius norm).

The task is explicit that Frobenius matrix error alone is not sufficient
evidence: "evaluate realistic actuator-to-tip displacement errors, not
only Frobenius matrix error." A Jacobian can have small Frobenius error
in directions that barely matter and large error in the one direction
the MPC actually commands, or vice versa -- Frobenius norm cannot tell
those apart. This module instead asks, for perturbations of the SIZE the
real MPC actually commands:

    delta_y_true = f(state + delta_u) - f(state)      (full nonlinear re-solve)
    delta_y_pred = J_predicted @ delta_u               (linear approximation)

and reports the error between them directly in millimetres of tip
displacement.

Perturbation scales, from the real MPC's own per-step actuator limits
(audited from ``hardware/online/stage_a_common.py`` and a logged run's
``controller_metadata.json``):

- ``MAX_JOINT_STEP_RAD = 0.010`` rad per control step (``CONTROL_HZ=10``,
  ``JOINT_VELOCITY_LIMIT_RAD_S=0.10``).
- insertion step = ``insertion_rate_limit_m_s (0.002) * dt (0.1s) = 0.0002`` m.
- "one step" and "one horizon" (``N=15`` steps, the MPC's own
  ``--horizon`` default) scales are both tested -- a Jacobian usable for
  one QP linearization is not automatically usable for predicting 15
  steps ahead without re-linearizing, which is exactly what this checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Real MPC per-step actuator limits (see module docstring).
MAX_JOINT_STEP_RAD = 0.010
INSERTION_STEP_M = 0.0002
MPC_HORIZON_STEPS = 15


@dataclass
class DisplacementErrorResult:
    scale_name: str
    delta_u_norm_summary: dict
    delta_y_true_mm: np.ndarray  # (n_samples, n_trials, 3)
    delta_y_pred_mm: np.ndarray
    abs_error_mm: np.ndarray  # (n_samples, n_trials)
    relative_error: np.ndarray  # abs_error / |delta_y_true|


def _random_actuator_directions(rng: np.random.Generator, n: int, scale: np.ndarray) -> np.ndarray:
    """``n`` random unit directions in 7D actuator space, scaled by ``scale``
    (per-coordinate step size) -- i.e. each row is a plausible single
    actuator command of the real system's own per-step magnitude, not an
    arbitrary small perturbation.
    """
    directions = rng.normal(size=(n, 7))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True) + 1e-12
    return directions * scale[None, :]


def evaluate_displacement_errors(
    *,
    states7: np.ndarray,
    J_predicted: np.ndarray,
    model,
    adapter,
    n_trials_per_sample: int = 3,
    horizon_steps: int = 1,
    seed: int = 0,
) -> DisplacementErrorResult:
    """For each of ``states7`` (N, 7) with a predicted Jacobian ``J_predicted``
    (N, 3, 7), draw ``n_trials_per_sample`` random realistic actuator
    perturbations (scaled by ``horizon_steps`` MPC control periods) and
    compare the Jacobian's linear prediction against a full re-solve.

    Every re-solve uses the SAME ``model``/``adapter`` the labels were
    generated with (reuses the authoritative forward solver, not a new
    implementation).
    """
    rng = np.random.default_rng(seed)
    step_scale = np.array([MAX_JOINT_STEP_RAD] * 6 + [INSERTION_STEP_M]) * horizon_steps
    scale_name = f"{horizon_steps}_step" + ("s" if horizon_steps != 1 else "")

    n = len(states7)
    delta_y_true = np.full((n, n_trials_per_sample, 3), np.nan)
    delta_y_pred = np.full((n, n_trials_per_sample, 3), np.nan)
    n_skipped = 0
    insertion_floor_m = 1.0e-4  # solver requires strictly positive insertion

    for i, state in enumerate(states7):
        directions = _random_actuator_directions(rng, n_trials_per_sample, step_scale)
        y0 = np.asarray(adapter.forward_output(state, commit=False), dtype=float)
        for t, delta_u in enumerate(directions):
            state_perturbed = state + delta_u
            if state_perturbed[6] < insertion_floor_m:
                # Clip to the solver's valid range, exactly as the real
                # MPC's own QP state bound (state_min=[...,0.0]) would --
                # and use the ACTUALLY-APPLIED delta for both sides of the
                # comparison, not the pre-clip random draw.
                state_perturbed[6] = insertion_floor_m
                delta_u = state_perturbed - state
            try:
                y1 = np.asarray(adapter.forward_output(state_perturbed, commit=False), dtype=float)
            except (ValueError, FloatingPointError):
                n_skipped += 1
                continue
            delta_y_true[i, t] = (y1 - y0) * 1000.0
            delta_y_pred[i, t] = (J_predicted[i] @ delta_u) * 1000.0

    if n_skipped:
        print(f"[displacement_metrics] skipped {n_skipped} trial(s) the solver rejected (logged, not silently dropped).")

    valid = ~np.isnan(delta_y_true).any(axis=-1)
    abs_error_mm = np.full(valid.shape, np.nan)
    abs_error_mm[valid] = np.linalg.norm((delta_y_pred - delta_y_true)[valid], axis=-1)
    true_norm_mm = np.linalg.norm(delta_y_true, axis=-1)
    relative_error = abs_error_mm / np.maximum(true_norm_mm, 1e-6)

    return DisplacementErrorResult(
        scale_name=scale_name,
        delta_u_norm_summary={"step_scale": step_scale.tolist(), "horizon_steps": horizon_steps},
        delta_y_true_mm=delta_y_true,
        delta_y_pred_mm=delta_y_pred,
        abs_error_mm=abs_error_mm,
        relative_error=relative_error,
    )


def summarize(result: DisplacementErrorResult) -> dict:
    """NaN-aware: skipped trials (see ``evaluate_displacement_errors``'s
    insertion-floor/solver-rejection handling) leave NaN entries, which
    must be excluded here rather than silently corrupting every statistic.
    """
    n_valid = int(np.sum(~np.isnan(result.abs_error_mm)))
    true_disp_norm = np.linalg.norm(result.delta_y_true_mm, axis=-1)
    return {
        "scale_name": result.scale_name,
        "n_valid_trials": n_valid,
        "n_total_trials": int(result.abs_error_mm.size),
        "abs_error_mm": {
            "mean": float(np.nanmean(result.abs_error_mm)),
            "median": float(np.nanmedian(result.abs_error_mm)),
            "p90": float(np.nanpercentile(result.abs_error_mm, 90)),
            "max": float(np.nanmax(result.abs_error_mm)),
        },
        "relative_error": {
            "mean": float(np.nanmean(result.relative_error)),
            "median": float(np.nanmedian(result.relative_error)),
            "p90": float(np.nanpercentile(result.relative_error, 90)),
        },
        "true_displacement_mm": {
            "mean": float(np.nanmean(true_disp_norm)),
            "median": float(np.nanmedian(true_disp_norm)),
        },
    }


__all__ = [
    "MAX_JOINT_STEP_RAD",
    "INSERTION_STEP_M",
    "MPC_HORIZON_STEPS",
    "DisplacementErrorResult",
    "evaluate_displacement_errors",
    "summarize",
]
