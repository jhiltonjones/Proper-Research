"""Phase 4A Sections 5-8: the transition-learning environment.

Wraps the EXISTING, Phase-3F-corrected ``FreeSpaceMPCEnv`` (never
modifies it) and adds: the observable/privileged/task information
split (Section 5), documented action semantics (Section 6, unchanged
from the existing 7-dim velocity convention), beam-base-frame-relative
spatial representations (Section 7), and simulation-only domain
randomization across three environment families (Section 8).

No gymnasium dependency (none of this repo's existing sim code uses
one either); method names match the Gymnasium convention where
practical, per the directive's "where practical."
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import (
    DynamicsOverrideContext, DynamicsRandomizationConfig, ENVIRONMENT_A_NOMINAL, sample_episode_params,
)
from proper_research.learning.phase4a_world_model.envs.observation_types import (
    ObservableState, Phase4ATransition, PrivilegedState, TaskInfo,
)

Array = np.ndarray

# Action semantics (Section 6), confirmed from proper_research/learning/
# phase3a_sim/state.py's own docstring and delay_model.py: the real
# controller's decision variable IS a velocity, integrated via
# c_{k+1} = c_k + dt*u_q (joints, through the 2-sample delay pipeline)
# and L_{k+1} = L_k + dt*u_L (insertion, undelayed). Phase 4A reuses
# this convention UNCHANGED -- it is not re-derived or altered here.
ACTION_CONVENTION = (
    "7-dim velocity action u = [qdot_1..qdot_6 (rad/s), Ldot (m/s)], integrated at "
    "CONTROL_PERIOD_S=0.1s via the existing DelayAccumulator (2-sample joint delay, "
    "undelayed insertion). See proper_research/learning/phase3a_sim/state.py and "
    "delay_model.py -- unchanged from the existing production/RL-sim convention."
)


def _approx_curvature(node_positions_m: Array) -> Array:
    """Discrete curvature (1/radius) at each interior node via the
    standard three-point circumradius formula on the centerline.
    Explicitly DERIVED/approximate (Section 4's audit: the solver does
    not retain per-node strain/curvature post-convergence), never
    presented as a literal solver-internal readout."""
    p = np.asarray(node_positions_m, dtype=float)
    if p.shape[0] < 3:
        return np.zeros(0)
    out = np.zeros(p.shape[0] - 2)
    for i in range(1, p.shape[0] - 1):
        a, b, c = p[i - 1], p[i], p[i + 1]
        ab, bc, ca = np.linalg.norm(a - b), np.linalg.norm(b - c), np.linalg.norm(c - a)
        area2 = np.linalg.norm(np.cross(b - a, c - a))  # 2x triangle area
        denom = ab * bc * ca
        out[i - 1] = 0.0 if denom < 1e-12 else float(2.0 * area2 / denom)
    return out


@dataclass
class Phase4AStepResult:
    observable: ObservableState
    privileged: PrivilegedState
    task: TaskInfo
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class Phase4AWorldModelEnv:
    def __init__(
        self,
        *,
        plan_dir: str | None = None,
        action_history_len: int = 3,
        max_steps: int | None = None,
        reference_override: Any = None,
        start_index: int = 0,
    ) -> None:
        self._env = FreeSpaceMPCEnv(plan_dir=plan_dir, max_steps=max_steps,
                                     reference_override=reference_override, start_index=start_index)
        self.action_history_len = action_history_len
        self._action_history: list[Array] = []
        self._episode_id = 0
        self._dynamics_ctx: DynamicsOverrideContext | None = None
        self._episode_params: dict[str, Any] = {}
        self._dynamics_family = "A_nominal"
        self._has_valid_reference = True  # False after a beam-base-offset episode (not used in this env's routine sweep, kept for API completeness)
        self._rng = np.random.default_rng(0)

    # ------------------------------------------------------------ lifecycle
    def reset(
        self, *, seed: int | None = None,
        dynamics_config: DynamicsRandomizationConfig = ENVIRONMENT_A_NOMINAL,
        dynamics_family: str = "A_nominal",
    ) -> tuple[ObservableState, PrivilegedState, TaskInfo]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._episode_id += 1
        self._dynamics_family = dynamics_family
        self._action_history = [np.zeros(7) for _ in range(self.action_history_len)]

        if self._dynamics_ctx is not None:
            self._dynamics_ctx.revert()
            self._dynamics_ctx = None

        params = sample_episode_params(dynamics_config, self._rng)
        self._episode_params = params
        self._env.accumulator.delay_samples = int(params["delay_samples"])

        rl_obs = self._env.reset(seed=seed)
        if abs(params["initial_insertion_offset_m"]) > 1e-12:
            self._env.accumulator.L = float(self._env.accumulator.L + params["initial_insertion_offset_m"])

        self._dynamics_ctx = DynamicsOverrideContext(
            self._env.plant, stiffness_scale=params["stiffness_scale"],
            magnetic_coupling_scale=params["magnetic_coupling_scale"],
        )
        self._dynamics_ctx.__enter__()
        self._within_episode_change_applied = False

        obs, priv, task = self._build_observation()
        return obs, priv, task

    def _maybe_apply_within_episode_change(self) -> None:
        change_tick = self._episode_params.get("within_episode_change_tick")
        if change_tick is None or self._within_episode_change_applied:
            return
        if self._env.step_count >= change_tick:
            new_stiffness = self._episode_params.get("post_change_stiffness_scale", self._episode_params["stiffness_scale"])
            new_coupling = self._episode_params.get("post_change_magnetic_coupling_scale", self._episode_params["magnetic_coupling_scale"])
            self._dynamics_ctx.revert()
            self._dynamics_ctx = DynamicsOverrideContext(
                self._env.plant, stiffness_scale=new_stiffness, magnetic_coupling_scale=new_coupling,
            )
            self._dynamics_ctx.__enter__()
            self._within_episode_change_applied = True
            self._episode_params["actual_change_tick"] = self._env.step_count
            self._episode_params["post_change_stiffness_scale_applied"] = new_stiffness
            self._episode_params["post_change_magnetic_coupling_scale_applied"] = new_coupling

    def step(self, action: Array) -> Phase4AStepResult:
        action = self._env.limits.clip_velocity(np.asarray(action, dtype=float))
        step = self._env.step(action)
        self._action_history.append(self._env.previous_input.copy())
        self._action_history = self._action_history[-self.action_history_len:]
        self._maybe_apply_within_episode_change()
        obs, priv, task = self._build_observation(rl_obs=step.observation)
        return Phase4AStepResult(
            observable=obs, privileged=priv, task=task, reward=step.reward,
            terminated=step.terminated, truncated=step.truncated, info=step.info,
        )

    # ------------------------------------------------------------ observation construction
    def _build_observation(self, rl_obs=None) -> tuple[ObservableState, PrivilegedState, TaskInfo]:
        if rl_obs is None:
            rl_obs, _ = self._env._measure_and_observe()
        solve = self._env._last_solve
        params = self._episode_params

        true_L = float(rl_obs.z_meas[6])
        noise_L = self._rng.normal(scale=params["insertion_estimation_noise_std_m"]) if params["insertion_estimation_noise_std_m"] > 0 else 0.0
        insertion_obs_m = true_L * params["insertion_transmission_gain"] + params["insertion_estimation_bias_m"] + noise_L

        tip_noise = (self._rng.normal(scale=params["tip_measurement_noise_std_m"], size=3)
                     if params["tip_measurement_noise_std_m"] > 0 else np.zeros(3))
        joint_noise = (self._rng.normal(scale=params["joint_measurement_noise_std_rad"], size=6)
                       if params["joint_measurement_noise_std_rad"] > 0 else np.zeros(6))

        dipole_dir = solve.magnet_moment_base / max(float(np.linalg.norm(solve.magnet_moment_base)), 1e-12)

        obs = ObservableState(
            q_meas_rad=rl_obs.z_meas[:6] + joint_noise,
            insertion_obs_m=insertion_obs_m,
            magnet_pos_rel_base_m=solve.magnet_pos_base_m.copy(),
            dipole_dir_rel_base=dipole_dir,
            measured_tip_rel_base_m=solve.tip_base_m + tip_noise,
            previous_action=self._env.previous_input.copy(),
            action_history=np.array(self._action_history),
            camera_vision_age_s=0.0, joint_sample_age_s=0.0,  # Section 4: no measurement-delay model in this bounded phase
            tick=self._env.step_count,
        )
        priv = PrivilegedState(
            node_positions_rel_base_m=solve.node_positions_base_m.copy(),
            true_insertion_m=true_L,
            true_tip_rel_base_m=solve.tip_base_m.copy(),
            approx_curvature_per_m=_approx_curvature(solve.node_positions_base_m),
            true_dynamics_params=dict(params),
            solver_success=bool(solve.success),
            solver_nit=int(getattr(solve, "nit", -1)),
        )
        desired_rel_base = None
        preview_rel_base = None
        tracking_error_mm = None
        if self._has_valid_reference and rl_obs.reference_preview_positions_m.size:
            desired_r = rl_obs.reference_preview_positions_m[0]
            desired_rel_base = self._env.plant.base_frame.point_to_base(desired_r)
            preview_rel_base = np.array([self._env.plant.base_frame.point_to_base(p) for p in rl_obs.reference_preview_positions_m])
            tracking_error_mm = float(np.linalg.norm(solve.tip_base_m - desired_rel_base) * 1000)
        task = TaskInfo(
            desired_tip_rel_base_m=desired_rel_base, reference_preview_rel_base_m=preview_rel_base,
            path_fraction_complete=rl_obs.path_fraction_complete, tracking_error_mm=tracking_error_mm,
        )
        return obs, priv, task

    # ------------------------------------------------------------ save/restore
    def get_state(self) -> dict:
        return {
            "env_state": self._env.get_state(), "action_history": [a.copy() for a in self._action_history],
            "episode_params": dict(self._episode_params), "dynamics_family": self._dynamics_family,
            "within_episode_change_applied": self._within_episode_change_applied,
            "stiffness_scale_live": self._dynamics_ctx.stiffness_scale, "coupling_scale_live": self._dynamics_ctx.magnetic_coupling_scale,
        }

    def restore_state(self, state: dict) -> None:
        self._env.restore_state(state["env_state"])
        self._action_history = [a.copy() for a in state["action_history"]]
        self._episode_params = dict(state["episode_params"])
        self._dynamics_family = state["dynamics_family"]
        self._within_episode_change_applied = state["within_episode_change_applied"]
        if self._dynamics_ctx is not None:
            self._dynamics_ctx.revert()
        self._dynamics_ctx = DynamicsOverrideContext(
            self._env.plant, stiffness_scale=state["stiffness_scale_live"], magnetic_coupling_scale=state["coupling_scale_live"],
        )
        self._dynamics_ctx.__enter__()

    # ------------------------------------------------------------ rollout / candidate evaluation
    def rollout(self, action_sequence: Array) -> list[Phase4AStepResult]:
        """Applies actions IN SEQUENCE on a snapshot-restored copy of
        THIS env's own live state, mutating it (unlike predict_sequence,
        which is read-only) -- use get_state()/restore_state() around a
        call if the current trajectory must be preserved."""
        action_sequence = np.asarray(action_sequence, dtype=float).reshape(-1, 7)
        return [self.step(a) for a in action_sequence]

    def evaluate_candidate_sequences(self, action_sequences: list[Array]) -> list[dict]:
        """Read-only: evaluates each candidate from the CURRENT state,
        restoring state between candidates so they cannot contaminate
        each other (mirrors Phase 3F's test_plant_fix_regression.py
        non-contamination check)."""
        saved = self.get_state()
        results = []
        for seq in action_sequences:
            self.restore_state(saved)
            steps = self.rollout(seq)
            results.append({
                "final_tip_rel_base_m": steps[-1].observable.measured_tip_rel_base_m.tolist(),
                "n_steps": len(steps), "any_terminated": any(s.terminated for s in steps),
            })
        self.restore_state(saved)
        return results

    def render(self) -> dict:
        """No graphical backend here (headless-safe); returns the data
        a caller would plot. See scripts/*_plots.py for actual figures."""
        obs, priv, _ = self._build_observation()
        return {"tip_rel_base_m": obs.measured_tip_rel_base_m, "node_positions_rel_base_m": priv.node_positions_rel_base_m}


__all__ = ["Phase4AWorldModelEnv", "Phase4AStepResult", "ACTION_CONVENTION"]
