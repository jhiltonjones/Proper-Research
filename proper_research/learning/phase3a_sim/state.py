"""System state and action-space definitions (2026-12-13 Phase 3A
directive, steps 4-5). Every hard limit here is a REUSED existing
production value, confirmed from the real validated deployment
(``close_loop_logs/myrun/mpc_delay_aware_accumC_20260918T165039Z/
summary.json``) and/or ``CONTROLLER_JUSTIFICATION.md`` -- none invented.

Action convention (step 5, confirmed from the real controller's own
decision variable, not assumed): the 7-dim action is a VELOCITY,

    u_k = [qdot_1, ..., qdot_6, Ldot]^T    (rad/s for joints, m/s for insertion)

integrated at the control period ``CONTROL_PERIOD_S`` via
``c_{j+1} = c_j + dt * u_q`` (joints, through the execution-C
accumulator) and ``L_{j+1} = L_j + dt * u_L`` (insertion, undelayed) --
NOT a per-tick position increment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray

ACTION_DIM = 7
N_JOINTS = 6


@dataclass(frozen=True)
class ActuatorLimits:
    """All values below are the REAL deployed/frozen production limits,
    not placeholders invented for this phase."""

    joint_velocity_limit_rad_s: float = 0.10  # |qdot_i| <= this
    joint_acceleration_limit_rad_s2: float = 0.40  # |qdot_i,k - qdot_i,k-1|/dt <= this
    insertion_rate_limit_m_s: float = 2.0e-3  # |Ldot| <= this
    joint_state_min_rad: float = -2.0 * np.pi  # replay_common's own box; the
    joint_state_max_rad: float = 2.0 * np.pi  # real binding joint limits live in the UR IK/workspace layer, not here
    insertion_min_m: float = -0.05
    insertion_max_m: float = 0.20
    # TCP/magnet workspace box, ROBOT FRAME R -- verbatim from the real
    # validated rectangle run's own config (summary.json).
    workspace_xyz_min_m: tuple[float, float, float] = (0.2, -1.2, -0.3)
    workspace_xyz_max_m: tuple[float, float, float] = (1.1, -0.2, 0.7)

    def clip_velocity(self, u: Array) -> Array:
        u = np.asarray(u, dtype=float).reshape(7).copy()
        u[:6] = np.clip(u[:6], -self.joint_velocity_limit_rad_s, self.joint_velocity_limit_rad_s)
        u[6] = float(np.clip(u[6], -self.insertion_rate_limit_m_s, self.insertion_rate_limit_m_s))
        return u


DEFAULT_LIMITS = ActuatorLimits()


@dataclass
class GroundTruthState:
    """Simulator-only ground truth (step 4). NEVER exposed directly to
    the controller or the RL observation -- only derived/measured
    quantities (below) are."""

    tick: int
    q_phys_rad: Array  # (6,) TRUE physical joint configuration this tick (2-sample-delayed)
    insertion_phys_m: float
    tip_true_base_m: Array  # (3,) from a genuine nonlinear solve
    node_positions_true_base_m: Array  # (N_NODES, 3)
    c_hist_full: list  # the complete accumulator history (for exact replay/restore)
    previous_input: Array  # (7,) u_applied,k-1


@dataclass
class ControllerObservation:
    """What the REAL (eventually hardware-deployed) controller is allowed
    to see: a noiseless stand-in for a camera-measured tip position plus
    the robot's own proprioceptive joint/insertion reading -- exactly the
    ``z_meas``/``measured_beam_position`` the real ``solve_delay_aware``
    call uses. Does NOT include the full node positions (unmeasurable on
    real hardware -- only the tip is camera-tracked) or any ground-truth
    accumulator/delay-queue internals beyond what the execution-C layer
    itself already tracks (``q_cmd``/``q_cmd_prev``, which the controller
    owns, not the plant)."""

    z_meas: Array  # (7,) = [q_meas(6), L_meas(1)]
    measured_tip_r_m: Array  # (3,) ROBOT frame R -- matches solve_delay_aware's native convention
    q_cmd: Array  # (6,) accumulator's current commanded joints
    q_cmd_prev: Array  # (6,)
    control_index: int
    previous_input: Array  # (7,)


@dataclass
class LearnedPredictorInput:
    """What component C (the learned predictor) is allowed to see at
    each predicted horizon stage: FK-derived magnet pose + insertion
    ONLY (the 7-dim "phys" input) -- never a true/measured node position,
    never ground-truth accumulator internals, never a nonlinear solve."""

    state7_rad_m: Array  # (7,) = [q1..q6 (rad), insertion_m] -- a PREDICTED physical actuator config


@dataclass
class RLObservation:
    """What the eventual RL policy/value function sees (step 4's fourth
    category). Deliberately restricted to what ``ControllerObservation``
    already has PLUS the reference preview (never raw simulator-only
    ground truth, and never the learned predictor's own output --  this
    observation is a description of the WORLD, the predictor is a
    SEPARATE query-time tool the policy/planner may choose to call)."""

    z_meas: Array  # (7,)
    measured_tip_r_m: Array  # (3,) ROBOT frame R, matching reference_preview_positions_m's frame
    measured_tip_base_m: Array  # (3,) beam-base frame, matching the learned predictor's own convention
    last_accepted_action: Array  # (7,)
    reference_preview_positions_m: Array  # (H_preview, 3) desired tip positions ahead, ROBOT frame R
    reference_preview_states: Array  # (H_preview, 7) desired [q,L] ahead
    control_index: int
    path_fraction_complete: float
    constraint_margins: dict  # name -> scalar margin (see constraints.py)


__all__ = [
    "ACTION_DIM", "N_JOINTS", "ActuatorLimits", "DEFAULT_LIMITS",
    "GroundTruthState", "ControllerObservation", "LearnedPredictorInput", "RLObservation",
]
