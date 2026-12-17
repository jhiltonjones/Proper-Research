"""Candidate control-sequence generation for the ranking study (2026-12-13
Phase 3A directive, step 10 -- "a central objective of Phase 3A").

Every candidate is a (horizon, 7) array of VELOCITY commands (same
convention as ``state.py``), clipped to the real actuator limits before
use. None of these are learned -- they are deliberately simple,
interpretable perturbations/alternatives around the analytical MPC's own
solution, so any later disagreement between predictors is attributable
to the PREDICTOR, not to an exotic candidate design.
"""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase3a_sim.state import ActuatorLimits, DEFAULT_LIMITS

Array = np.ndarray


def hold_sequence(horizon: int, last_action: Array) -> Array:
    """Repeat the previously-applied action for the whole horizon (the
    simplest possible non-MPC candidate)."""
    return np.tile(np.asarray(last_action, dtype=float).reshape(1, 7), (horizon, 1))


def zero_sequence(horizon: int) -> Array:
    return np.zeros((horizon, 7))


def perturb_sequence(
    base_sequence: Array, *, rng: np.random.Generator, scale: float = 0.3,
    limits: ActuatorLimits = DEFAULT_LIMITS,
) -> Array:
    """A small, bounded random perturbation around an existing (e.g. the
    MPC's own) sequence -- ``scale`` is a FRACTION of each channel's own
    velocity limit, not an unbounded absolute perturbation."""
    base = np.asarray(base_sequence, dtype=float).reshape(-1, 7).copy()
    H = base.shape[0]
    noise = np.zeros((H, 7))
    noise[:, :6] = rng.normal(scale=scale * limits.joint_velocity_limit_rad_s, size=(H, 6))
    noise[:, 6] = rng.normal(scale=scale * limits.insertion_rate_limit_m_s, size=H)
    return np.array([limits.clip_velocity(base[h] + noise[h]) for h in range(H)])


def alternative_magnet_orientation_sequence(
    base_sequence: Array, *, joint_index: int, sign: float = 1.0, magnitude_frac: float = 0.5,
    limits: ActuatorLimits = DEFAULT_LIMITS,
) -> Array:
    """A deliberate alternative that trades some tracking authority for a
    sustained rotation on ONE wrist joint (a crude proxy for "a feasible
    alternative magnet-orientation trajectory", step 10, until a
    verified dipole-reorientation-specific trajectory is wired in from
    the magnet-orientation-change plan named in step 7)."""
    out = np.asarray(base_sequence, dtype=float).reshape(-1, 7).copy()
    H = out.shape[0]
    out[:, joint_index] = sign * magnitude_frac * limits.joint_velocity_limit_rad_s
    return np.array([limits.clip_velocity(out[h]) for h in range(H)])


def build_candidate_set(
    *, mpc_sequence: Array, last_action: Array, horizon: int, seed: int = 0,
    limits: ActuatorLimits = DEFAULT_LIMITS,
) -> dict[str, Array]:
    rng = np.random.default_rng(seed)
    candidates = {
        "mpc": np.asarray(mpc_sequence, dtype=float).reshape(-1, 7)[:horizon],
        "hold": hold_sequence(horizon, last_action),
        "zero": zero_sequence(horizon),
    }
    for i in range(3):
        candidates[f"perturb_{i}"] = perturb_sequence(candidates["mpc"], rng=rng, limits=limits)
    candidates["alt_orientation_wrist3_pos"] = alternative_magnet_orientation_sequence(
        candidates["mpc"], joint_index=5, sign=1.0, limits=limits,
    )
    candidates["alt_orientation_wrist3_neg"] = alternative_magnet_orientation_sequence(
        candidates["mpc"], joint_index=5, sign=-1.0, limits=limits,
    )
    return candidates


__all__ = [
    "hold_sequence", "zero_sequence", "perturb_sequence",
    "alternative_magnet_orientation_sequence", "build_candidate_set",
]
