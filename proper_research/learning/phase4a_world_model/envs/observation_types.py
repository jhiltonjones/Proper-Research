"""Phase 4A Section 5: the three information categories, kept
structurally separate so a physical predictor never has access to task
information, and training code never accidentally leaks privileged
simulation-only ground truth into what a learned model consumes as
input.

Builds on (does not replace) proper_research/learning/phase3a_sim/state.py's
own ControllerObservation/RLObservation/GroundTruthState, which already
encode most of this split for the existing analytical-MPC env. These
dataclasses add exactly what Phase 4A's world-model work additionally
needs: action/measurement-age history, a frame-consistent dipole-
direction field, and the privileged fields (beam shape, derived
curvature, true hidden dynamics-randomization parameters) that
state.py's GroundTruthState does not carry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

Array = np.ndarray


@dataclass
class ObservableState:
    """Category A (Section 5): everything a real physical deployment
    could plausibly provide. No field here depends on simulator-only
    ground truth, the desired/reference trajectory, or any hidden
    domain-randomization parameter."""

    q_meas_rad: Array  # (6,) measured (delayed) robot joint angles
    insertion_obs_m: float  # commanded/integrated insertion ESTIMATE, possibly gain/bias/noise-corrupted (never the true physical L)
    magnet_pos_rel_base_m: Array  # (3,) magnet position relative to the beam base, in the base frame
    dipole_dir_rel_base: Array  # (3,) UNIT vector, dipole axis direction in the base frame (continuous, no sign/Euler discontinuity)
    measured_tip_rel_base_m: Array  # (3,) measured (possibly noisy) tip position relative to the beam base
    previous_action: Array  # (7,) last applied action (post actuator-limit clipping)
    action_history: Array  # (K, 7) last K applied actions, oldest first (K configurable, default covers the delay pipeline)
    camera_vision_age_s: float  # simulated measurement staleness (0.0 unless Section 8's noise/latency knobs are active)
    joint_sample_age_s: float
    tick: int

    def as_flat_vector(self) -> Array:
        """A fixed-order, fixed-length numeric encoding for a feedforward/
        GRU input layer. Does NOT include action_history (variable
        length by design; callers needing history pass it separately)."""
        return np.concatenate([
            self.q_meas_rad, [self.insertion_obs_m], self.magnet_pos_rel_base_m,
            self.dipole_dir_rel_base, self.measured_tip_rel_base_m, self.previous_action,
        ]).astype(float)


FLAT_VECTOR_DIM = 6 + 1 + 3 + 3 + 3 + 7  # = 23, matches ObservableState.as_flat_vector()


@dataclass
class PrivilegedState:
    """Category B (Section 5): simulation/training-only ground truth.
    NEVER fed to a model's forward() as an input feature; usable as a
    training TARGET (e.g. full-shape loss) or for independent
    evaluation/context-prediction supervision only."""

    node_positions_rel_base_m: Array  # (N_NODES, 3) full simulated beam shape
    true_insertion_m: float  # the TRUE physical insertion the beam solver used (vs. ObservableState.insertion_obs_m)
    true_tip_rel_base_m: Array  # (3,) noiseless tip position
    approx_curvature_per_m: Array | None  # (N_NODES-2,) finite-difference curvature along the centerline; DERIVED/approximate, not a literal solver-internal readout (see Section 4 audit: force/torque/strain are not retained post-convergence)
    true_dynamics_params: dict[str, float]  # this episode's actual sampled stiffness_scale/magnetic_coupling_scale/etc. (Section 8) -- the hidden ground truth an adaptive model must infer, never observe directly
    solver_success: bool
    solver_nit: int


@dataclass
class TaskInfo:
    """Category C (Section 5): everything that depends on a DESIRED
    trajectory or objective, kept separate from the physical predictor.
    A physical world-model's forward() must never take this as input;
    only the (future, not-yet-built) policy/reward/planner may."""

    desired_tip_rel_base_m: Array | None  # (3,) None if this episode has no meaningful reference (e.g. beam-base-offset episodes, Section 8's note)
    reference_preview_rel_base_m: Array | None  # (H, 3)
    path_fraction_complete: float | None
    tracking_error_mm: float | None


@dataclass
class Phase4ATransition:
    """One logged (s_t, a_t, s_{t+1}) transition, the atomic unit of the
    Section 9 dataset. Keeps all three categories separate per side."""

    episode_id: int
    tick: int
    observable: ObservableState
    privileged: PrivilegedState
    task: TaskInfo
    action: Array  # (7,) the action actually applied (post-clip) to reach the NEXT state
    next_observable: ObservableState
    next_privileged: PrivilegedState
    terminated: bool
    truncated: bool
    dynamics_family: str  # "A_nominal" / "B_episode_level" / "C_within_episode"


__all__ = [
    "ObservableState", "PrivilegedState", "TaskInfo", "Phase4ATransition", "FLAT_VECTOR_DIM",
]
