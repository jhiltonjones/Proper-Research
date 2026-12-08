"""Minimal goal-conditioned, simulation-only RL environment (step 7).

Built directly on the SAME nonlinear model/adapter this package's dataset
generation uses (``MagneticBeamForwardModelOptimized`` +
``JointSpaceBeamMPCAdapter``), per the task's explicit instruction:
"Initially evaluate actions using the nonlinear model. A learned Jacobian
is a local approximation, not automatically a reliable global
simulator." The learned ``MLPJacobianModel`` from ``jacobian_model.py``
is NOT used for the transition here -- it is a separate, already
evaluated artifact (see ``evaluate.py``), kept out of the control loop
for exactly the reason just quoted.

Actuator/insertion dynamics
----------------------------
Joint motion is treated as directly commanded (velocity-controlled,
``q_{t+1} = q_t + qdot * dt``, then clipped) -- the SAME convention the
existing MPC/inverse-Jacobian controllers in this repository already use
for the robot joints (``ControllerDesignConfig.u_max`` are joint RATES
integrated over ``dt``; see ``controller_factory_joint_space.py``).
Insertion is explicitly NOT instantaneous: the commanded insertion rate
drives a first-order lag ("the advancer has physical dynamics"; this
mirrors the real hardware's ``AdvancerSink`` lag in spirit, not its
exact numeric time constant, since no calibrated offline value for that
constant is available in this task's audited entry points) rather than
being integrated directly like the joints. ``requested_action`` and
``accepted_action`` (after rate/limit saturation) are both logged on
every step, never merged.

Observation
-----------
``[q(6), L_actual(1), tip_to_target_base(3), manipulability(1),
contact_indicator_mean(1), last_accepted_action(7), insertion_command_age(1)]``
-- a deliberately small, documented observation (not the full 223-dim
Jacobian-model feature vector): an RL observation should be cheap to
compute at control rate, so it is restricted to Tier A (zero extra
solves) plus the single Tier B forward-solve-derived scalar
(``contact_indicator_mean``) already needed for the reward/termination
check anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from proper_research.learning.feature_schema import BeamBaseFrame


@dataclass
class RLEnvConfig:
    dt: float = 0.05
    max_steps: int = 60
    joint_rate_limit_rad_s: float = 0.5
    insertion_rate_limit_m_s: float = 0.02
    insertion_time_constant_s: float = 0.3  # first-order lag, documented placeholder
    success_tolerance_m: float = 0.002
    target_sample_radius_m: float = 0.015  # sampled around a reachable tip region


@dataclass
class StepLog:
    requested_action: np.ndarray
    accepted_action: np.ndarray
    reward: float
    terminated: bool
    termination_reason: str
    info: dict[str, Any]


class JointSpaceReachEnv:
    """Reach a sampled tip target, using the nonlinear model for dynamics."""

    def __init__(
        self,
        *,
        model: Any,
        adapter: Any,
        p0: np.ndarray,
        p_min: np.ndarray,
        p_max: np.ndarray,
        cfg: RLEnvConfig = RLEnvConfig(),
        seed: int = 0,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.p0 = np.asarray(p0, dtype=float).reshape(7)
        self.p_min = np.asarray(p_min, dtype=float).reshape(7)
        self.p_max = np.asarray(p_max, dtype=float).reshape(7)
        self.cfg = cfg
        self.base_frame = BeamBaseFrame.from_model(model)
        self.rng = np.random.default_rng(seed)

        self.state: np.ndarray | None = None
        self.insertion_commanded: float = 0.0  # the lag's "setpoint", separate from actual
        self.target_base_m: np.ndarray | None = None
        self.last_accepted_action = np.zeros(7)
        self.insertion_command_age_s = 0.0
        self.step_count = 0

    def _solve(self, state7: np.ndarray):
        self.adapter.forward_output(state7, commit=True)
        return self.model.solve(state7, commit=True, reuse_cache=True)

    def _tip_to_target_base(self, state7: np.ndarray, solve_result) -> np.ndarray:
        tip_r = np.asarray(solve_result.tip, dtype=float)
        tip_base = self.base_frame.point_to_base(tip_r)
        return self.target_base_m - tip_base

    def reset(self, *, target_base_m: np.ndarray | None = None) -> np.ndarray:
        self.state = self.p0.copy()
        self.insertion_commanded = float(self.p0[6])
        self.last_accepted_action = np.zeros(7)
        self.insertion_command_age_s = 0.0
        self.step_count = 0

        solve_result = self._solve(self.state)
        if target_base_m is None:
            tip_r = np.asarray(solve_result.tip, dtype=float)
            tip_base = self.base_frame.point_to_base(tip_r)
            offset = self.rng.uniform(-1.0, 1.0, size=3)
            offset = offset / (np.linalg.norm(offset) + 1e-9) * self.cfg.target_sample_radius_m
            self.target_base_m = tip_base + offset
        else:
            self.target_base_m = np.asarray(target_base_m, dtype=float).reshape(3)

        return self._observe(solve_result)

    def _observe(self, solve_result) -> np.ndarray:
        q = self.state[:6]
        L_actual = self.state[6]
        tip_to_target = self._tip_to_target_base(self.state, solve_result)
        J_M = self.adapter.magnet_geometric_jacobian(self.state)
        singular_values = np.linalg.svd(J_M, compute_uv=False)
        manipulability = float(np.prod(singular_values[:3])) if singular_values.size >= 3 else 0.0
        parts = solve_result.info.get("parts", {}) if isinstance(solve_result.info, dict) else {}
        contact_mean = float(np.mean(parts.get("C_nodes", np.zeros(1))))
        return np.concatenate(
            [
                q,
                [L_actual],
                tip_to_target,
                [manipulability],
                [contact_mean],
                self.last_accepted_action,
                [self.insertion_command_age_s],
            ]
        )

    def step(self, requested_action: np.ndarray) -> tuple[np.ndarray, float, bool, StepLog]:
        requested_action = np.asarray(requested_action, dtype=float).reshape(7)
        accepted_action = requested_action.copy()
        accepted_action[:6] = np.clip(
            accepted_action[:6], -self.cfg.joint_rate_limit_rad_s, self.cfg.joint_rate_limit_rad_s
        )
        accepted_action[6] = float(
            np.clip(accepted_action[6], -self.cfg.insertion_rate_limit_m_s, self.cfg.insertion_rate_limit_m_s)
        )

        q_next = np.clip(
            self.state[:6] + accepted_action[:6] * self.cfg.dt, self.p_min[:6], self.p_max[:6]
        )

        # Insertion: first-order lag toward a commanded setpoint, not an
        # instantaneous integration -- the commanded rate moves the
        # SETPOINT, and the actual insertion tracks it with the configured
        # time constant.
        self.insertion_commanded = float(
            np.clip(
                self.insertion_commanded + accepted_action[6] * self.cfg.dt,
                self.p_min[6],
                self.p_max[6],
            )
        )
        alpha = self.cfg.dt / max(self.cfg.insertion_time_constant_s, 1e-6)
        alpha = min(alpha, 1.0)
        L_next = float(self.state[6] + alpha * (self.insertion_commanded - self.state[6]))
        self.insertion_command_age_s = max(0.0, self.insertion_command_age_s + self.cfg.dt - alpha * self.cfg.dt)

        candidate_state = np.concatenate([q_next, [L_next]])

        terminated = False
        reason = "running"
        info: dict[str, Any] = {}
        try:
            solve_result = self._solve(candidate_state)
            solver_ok = bool(solve_result.info.get("success", False))
        except Exception as exc:  # noqa: BLE001
            solver_ok = False
            info["solver_exception"] = f"{type(exc).__name__}: {exc}"

        if not solver_ok:
            terminated = True
            reason = "solver_failure"
            reward = -5.0
            self.step_count += 1
            log = StepLog(requested_action, accepted_action, reward, terminated, reason, info)
            return self._observe_safe(), reward, terminated, log

        self.state = candidate_state
        self.last_accepted_action = accepted_action
        tip_to_target = self._tip_to_target_base(self.state, solve_result)
        dist = float(np.linalg.norm(tip_to_target))

        reward = -dist
        self.step_count += 1

        if dist <= self.cfg.success_tolerance_m:
            terminated = True
            reason = "success"
            reward += 10.0
        elif self.step_count >= self.cfg.max_steps:
            terminated = True
            reason = "timeout"
        elif np.any(np.isclose(self.state[:6], self.p_min[:6])) or np.any(
            np.isclose(self.state[:6], self.p_max[:6])
        ):
            info["constraint_hit"] = True

        info["tip_to_target_distance_m"] = dist
        log = StepLog(requested_action, accepted_action, reward, terminated, reason, info)
        return self._observe(solve_result), reward, terminated, log

    def _observe_safe(self) -> np.ndarray:
        """Observation to return on solver failure, without a fresh solve."""
        q = self.state[:6]
        L_actual = self.state[6]
        return np.concatenate(
            [q, [L_actual], np.zeros(3), [0.0], [0.0], self.last_accepted_action, [self.insertion_command_age_s]]
        )


OBSERVATION_DIM = 6 + 1 + 3 + 1 + 1 + 7 + 1  # 20
ACTION_DIM = 7

__all__ = ["RLEnvConfig", "StepLog", "JointSpaceReachEnv", "OBSERVATION_DIM", "ACTION_DIM"]
