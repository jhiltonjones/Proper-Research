"""The Phase 3A free-space simulation environment (2026-12-13 directive,
steps 3-4). Ties together the three independently-selectable components
(plant, analytical predictor, learned predictor) behind a consistent,
Gymnasium-style interface. Contact is disabled throughout (the plant is
``NonlinearFreeSpacePlant``, which is built from
``resolve_experiment(plant_contact=False)``).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from proper_research.learning.phase3a_sim.analytical_predictor import (
    AnalyticalDelayAwareMPC, build_jacobian_schedule, load_reference,
)
from proper_research.learning.phase3a_sim.constraints import (
    joint_insertion_box_margin, tcp_workspace_margin_m, velocity_margin,
)
from proper_research.learning.phase3a_sim.delay_model import CONTROL_PERIOD_S, DelayAccumulator
from proper_research.learning.phase3a_sim.learned_predictor import LearnedFreeSpacePredictor
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import (
    ActuatorLimits, ControllerObservation, DEFAULT_LIMITS, GroundTruthState, RLObservation,
)

Array = np.ndarray

REFERENCE_PREVIEW_HORIZON = 15  # matches the MPC's own N -- not a new choice


@dataclass
class StepResult:
    observation: RLObservation
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class FreeSpaceMPCEnv:
    """Gymnasium-style env (no gymnasium dependency required -- a plain
    class with the same method names, since this package's own
    ``predict_sequence``/``evaluate_candidate_sequence`` extensions are
    not part of the standard Gym API anyway)."""

    def __init__(
        self,
        *,
        plant: NonlinearFreeSpacePlant | None = None,
        plan_dir: str | None = None,
        limits: ActuatorLimits = DEFAULT_LIMITS,
        max_steps: int | None = None,
        reward_fn: Any = None,
        reference_override: Any = None,
        start_index: int = 0,
    ) -> None:
        """`reference_override` (Phase 5B Section 8): an in-memory
        `ConfigurationReference`-compatible object (same fields:
        `state`, `desired_position_m`, `sample_count`, `state_window()`),
        bypassing on-disk `plan_dir` loading entirely -- used by the
        curriculum's synthetic point/sequential-target stages, which do
        not need the (expensive, file-backed) analytical schedule at
        all. When given, `self.schedule`/`self.analytical` are left
        `None` (confirmed unused by `GuidewireTrackingEnv`'s own
        step/reward/observation path -- only by other, unused-here
        diagnostic methods: `analytical_default_action`,
        `predict_for_candidate`); every call site of `self.analytical`
        is guarded accordingly. `start_index` (Phase 5B Section 8):
        start the episode at `self.reference`'s own row `start_index`
        instead of row 0 -- gives genuinely different, already-verified-
        reachable starting insertion depths/configurations from a
        SINGLE validated reference, with no new plan files needed."""
        from proper_research.learning.phase3a_sim.analytical_predictor import DEFAULT_PLAN_DIR, DEFAULT_SCHEDULE_CACHE

        self.plant = plant if plant is not None else NonlinearFreeSpacePlant()
        self.start_index = int(start_index)
        if reference_override is not None:
            self.plan_dir = None
            self.reference = reference_override
            self.schedule = None
            self.analytical = None
        else:
            self.plan_dir = plan_dir or DEFAULT_PLAN_DIR
            self.reference = load_reference(self.plan_dir)
            if self.plan_dir == DEFAULT_PLAN_DIR:
                self.schedule = build_jacobian_schedule(self.plan_dir, DEFAULT_SCHEDULE_CACHE)
            else:
                # Phase 4C Section 3: DEFAULT_SCHEDULE_CACHE is specific to DEFAULT_PLAN_DIR's
                # reference. Passing it unconditionally for any OTHER plan_dir silently reuses
                # a schedule built for a different reference (confirmed: this broke Phase 4B's
                # rectangle-B held-out evaluation with an opaque shape-mismatch error). A
                # non-default plan_dir gets its own hash-verified, plan-specific cache instead;
                # DEFAULT_PLAN_DIR's own path/behavior above is completely unchanged.
                from proper_research.learning.phase3a_sim.analytical_predictor import build_jacobian_schedule_verified
                self.schedule = build_jacobian_schedule_verified(self.plan_dir)
            self.analytical = AnalyticalDelayAwareMPC(self.reference, self.schedule)
        self.learned = LearnedFreeSpacePredictor(self.plant)
        self.limits = limits
        self.max_steps = max_steps if max_steps is not None else (self.reference.sample_count - 1 - self.start_index)
        self.reward_fn = reward_fn

        self.accumulator = DelayAccumulator(dt=CONTROL_PERIOD_S)
        self.previous_input = np.zeros(7)
        self.step_count = 0
        self._rng = np.random.default_rng(0)
        self._last_measured_tip_base = None
        self._episode_id = 0

    # ------------------------------------------------------------------ core API
    def reset(self, *, seed: int | None = None) -> RLObservation:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._episode_id += 1
        q0 = np.asarray(self.reference.state[self.start_index, :6], dtype=float)
        L0 = float(self.reference.state[self.start_index, 6])
        self.accumulator.reset(q0=q0, L0=L0)
        self.previous_input = np.zeros(7)
        self.step_count = 0
        if self.analytical is not None:
            self.analytical.reset()
        obs, _ = self._measure_and_observe()
        return obs

    def _measure_and_observe(self) -> tuple[RLObservation, ControllerObservation]:
        q_phys = self.accumulator.q_phys()
        L_phys = self.accumulator.L
        state7 = np.concatenate([q_phys, [L_phys]])
        solve = self.plant.solve(state7, commit=True, reuse_cache=True)
        z_meas = np.concatenate([q_phys, [L_phys]])
        q_cmd, q_cmd_prev = self.accumulator.q_cmd_pair()
        control_index = min(self.start_index + self.accumulator.tick, self.reference.sample_count - 1)
        ctrl_obs = ControllerObservation(
            z_meas=z_meas, measured_tip_r_m=solve.tip_r_m, q_cmd=q_cmd, q_cmd_prev=q_cmd_prev,
            control_index=control_index, previous_input=self.previous_input.copy(),
        )
        self._last_measured_tip_base = solve.tip_base_m
        self._last_solve = solve

        H = min(REFERENCE_PREVIEW_HORIZON, self.reference.sample_count - control_index - 1)
        preview_states = self.reference.state_window(control_index, max(H, 1))
        preview_positions = self.reference.desired_position_m[
            np.clip(control_index + 1 + np.arange(max(H, 1)), 0, self.reference.sample_count - 1)
        ]
        margins = {
            "joint_insertion_box_m_rad": joint_insertion_box_margin(state7, self.limits),
            "tcp_workspace_m": tcp_workspace_margin_m(solve.magnet_pos_r_m, self.limits),
        }
        path_fraction = float(control_index) / float(max(1, self.reference.sample_count - 1))
        rl_obs = RLObservation(
            z_meas=z_meas, measured_tip_r_m=solve.tip_r_m, measured_tip_base_m=solve.tip_base_m,
            last_accepted_action=self.previous_input.copy(),
            reference_preview_positions_m=preview_positions, reference_preview_states=preview_states,
            control_index=control_index, path_fraction_complete=path_fraction, constraint_margins=margins,
        )
        return rl_obs, ctrl_obs

    def get_state(self) -> dict:
        """Full save-able episode state (step 3). The analytical
        controller's internal OSQP warm-start/jacobian-adaptation state
        is intentionally NOT included (disclosed limitation, see
        ``env.py``'s module docstring) -- restoring re-solves from a
        fresh controller on first use after restore, which is
        numerically fine (the QP re-warm-starts cheaply) but not
        bit-identical to continuing the original run uninterrupted."""
        return {
            "c_hist": [c.copy() for c in self.accumulator.c_hist],
            "L": self.accumulator.L,
            "previous_input": self.previous_input.copy(),
            "step_count": self.step_count,
        }

    def restore_state(self, state: dict) -> None:
        self.accumulator.c_hist = [c.copy() for c in state["c_hist"]]
        self.accumulator.L = state["L"]
        self.previous_input = state["previous_input"].copy()
        self.step_count = state["step_count"]
        if self.analytical is not None:
            self.analytical.reset()  # see get_state()'s docstring

    def step(self, action: Array) -> StepResult:
        """2026-12-13 Phase 3B step 7 fix: termination now checks REAL
        geometric constraint compliance independently of solver status,
        not just the equilibrium solve's own success flag. The Phase 3A
        env continued through a -333mm TCP-workspace violation (solver
        stayed feasible throughout -- there is no TCP-workspace QP row
        to violate, see phase3b_diag/ROOT_CAUSE_FINDINGS.md step 5) and
        truncated normally at the final reference index, which would
        have silently taught a future value function that this was a
        successful episode. A geometric violation now terminates
        (failure) immediately and is distinguished from truncation
        (reaching the final reference index with no violation)."""
        action = self.limits.clip_velocity(np.asarray(action, dtype=float))
        self.accumulator.advance(action[:6], action[6])
        self.step_count += 1
        rl_obs, ctrl_obs = self._measure_and_observe()

        solver_success = bool(self._last_solve.success)
        tcp_violated = rl_obs.constraint_margins["tcp_workspace_m"] < 0.0
        joint_violated = rl_obs.constraint_margins["joint_insertion_box_m_rad"] < 0.0
        geometric_violation = tcp_violated or joint_violated
        if not solver_success:
            termination_reason = "solver_failure"
        elif tcp_violated:
            termination_reason = "geometric_violation_tcp_workspace"
        elif joint_violated:
            termination_reason = "geometric_violation_joint_insertion"
        else:
            termination_reason = "none"
        terminated = (not solver_success) or geometric_violation
        truncated = (not terminated) and (
            (self.step_count >= self.max_steps) or (ctrl_obs.control_index >= self.reference.sample_count - 1)
        )

        reward = 0.0
        info: dict[str, Any] = {}
        if self.reward_fn is not None:
            reward, info = self.reward_fn(rl_obs, action, self.previous_input)
            if terminated:
                reward = float(getattr(self.reward_fn.config, "failure_penalty", reward))
            elif truncated and ctrl_obs.control_index >= self.reference.sample_count - 1:
                reward = reward + float(getattr(self.reward_fn.config, "completion_bonus", 0.0))

        self.previous_input = action.copy()
        info["solver_success"] = solver_success
        info["geometric_violation"] = geometric_violation
        info["termination_reason"] = termination_reason
        info["tcp_margin_m"] = float(rl_obs.constraint_margins["tcp_workspace_m"])
        info["joint_insertion_margin"] = float(rl_obs.constraint_margins["joint_insertion_box_m_rad"])
        return StepResult(observation=rl_obs, reward=reward, terminated=terminated, truncated=truncated, info=info)

    def analytical_default_action(self, ctrl_obs: ControllerObservation | None = None) -> Any:
        """Query component B for the command it would apply THIS tick
        (used as the default/baseline policy, step 8). Mutates the
        analytical controller's own warm-start state (that IS its real
        behavior) but not the plant/accumulator."""
        if ctrl_obs is None:
            _, ctrl_obs = self._measure_and_observe()
        return self.analytical.predict(
            z_meas=ctrl_obs.z_meas, q_cmd=ctrl_obs.q_cmd, q_cmd_prev=ctrl_obs.q_cmd_prev,
            insertion_m=float(ctrl_obs.z_meas[6]), measured_beam_position=ctrl_obs.measured_tip_r_m,
            control_index=ctrl_obs.control_index, previous_input=ctrl_obs.previous_input,
        )

    # ------------------------------------------------------------- prediction (no mutation)
    def predict_sequence(
        self, control_sequence: Array, *, predictor: str = "learned", anchor: bool = True,
    ) -> dict:
        """Given the CURRENT state (read-only) and an (H, 7) sequence of
        admissible future velocity commands, predict the resulting
        actuator configs via the established delay model (NOT the live
        accumulator -- a throwaway copy), then query the requested
        predictor. Guaranteed not to mutate ``self.accumulator`` or the
        plant's solver warm-start/cache (a plant solve with
        ``commit=False`` is used for ground truth queries elsewhere;
        this method itself performs ZERO plant solves for "learned" and
        "analytical", and only read-only solves with commit=False for
        "plant")."""
        control_sequence = np.asarray(control_sequence, dtype=float).reshape(-1, 7)
        H = control_sequence.shape[0]
        shadow = copy.deepcopy(self.accumulator)
        state7_traj = np.zeros((H, 7))
        for h in range(H):
            u = self.limits.clip_velocity(control_sequence[h])
            shadow.advance(u[:6], u[6])
            state7_traj[h] = np.concatenate([shadow.q_phys(), [shadow.L]])

        t0 = time.time()
        if predictor == "learned":
            if anchor:
                current_state7 = np.concatenate([self.accumulator.q_phys(), [self.accumulator.L]])
                pred = self.learned.predict_measurement_anchored(
                    state7_traj, state7_current=current_state7, measured_tip_base_m=self._last_measured_tip_base,
                )
            else:
                pred = self.learned.predict_absolute(state7_traj)
            out = {
                "tip_base_m": pred.tip_base_m, "node_positions_base_m": pred.node_positions_base_m,
                "state7_traj": state7_traj, "inference_time_s": time.time() - t0,
            }
        elif predictor == "analytical":
            _, ctrl_obs = self._measure_and_observe()
            tip_r = self.analytical.predict_for_candidate(
                z_meas=ctrl_obs.z_meas, q_cmd=ctrl_obs.q_cmd, q_cmd_prev=ctrl_obs.q_cmd_prev,
                insertion_m=float(ctrl_obs.z_meas[6]), measured_beam_position=ctrl_obs.measured_tip_r_m,
                control_index=ctrl_obs.control_index, previous_input=ctrl_obs.previous_input,
                candidate_sequence=control_sequence,
            )
            tip_base = np.array([self.plant.base_frame.point_to_base(p) for p in tip_r])
            out = {
                "tip_r_m": tip_r, "tip_base_m": tip_base, "state7_traj": state7_traj,
                "inference_time_s": time.time() - t0,
            }
        elif predictor == "plant":
            tips = np.zeros((H, 3))
            nodes = np.zeros((H, 10, 3))
            successes = np.zeros(H, dtype=bool)
            for h in range(H):
                solve = self.plant.solve(state7_traj[h], commit=False, reuse_cache=False)
                tips[h] = solve.tip_base_m
                nodes[h] = solve.node_positions_base_m
                successes[h] = solve.success
            out = {
                "tip_base_m": tips, "node_positions_base_m": nodes, "state7_traj": state7_traj,
                "success": successes, "inference_time_s": time.time() - t0,
            }
        else:
            raise ValueError(f"unknown predictor {predictor!r}")
        return out

    def evaluate_candidate_sequence(
        self, control_sequence: Array, *, reference_positions_base_m: Array, w_u: float = 0.0,
    ) -> dict:
        """Required by directive step 3. Evaluates ONE candidate (H,7)
        sequence under all three predictors with an IDENTICAL cost
        definition (summed squared tracking error, all in beam-base
        frame, against the SAME ``reference_positions_base_m`` window --
        step 10's "use an identical tracking/control cost definition
        across all evaluators"). Returns per-predictor predicted tip
        trajectories and costs; does not rank across candidates itself
        (that is the caller's job in the step-10 study, since ranking
        needs a SET of candidates, not one)."""
        control_sequence = np.asarray(control_sequence, dtype=float).reshape(-1, 7)
        ref = np.asarray(reference_positions_base_m, dtype=float).reshape(-1, 3)
        H = min(control_sequence.shape[0], ref.shape[0])

        def cost(tip_base_m: Array) -> float:
            n = min(tip_base_m.shape[0], H)
            track = float(np.sum((tip_base_m[:n] - ref[:n]) ** 2))
            effort = float(w_u * np.sum(control_sequence[:n] ** 2))
            return track + effort

        out: dict[str, Any] = {}
        calls = {
            "analytical": dict(predictor="analytical"),
            "learned_absolute": dict(predictor="learned", anchor=False),
            "learned_anchored": dict(predictor="learned", anchor=True),
            "plant": dict(predictor="plant"),
        }
        for name, kwargs in calls.items():
            pred = self.predict_sequence(control_sequence, **kwargs)
            tip_base_m = pred["tip_base_m"]
            out[name] = {"tip_base_m": tip_base_m, "cost": cost(tip_base_m), "inference_time_s": pred["inference_time_s"]}
        return out


__all__ = ["FreeSpaceMPCEnv", "StepResult", "REFERENCE_PREVIEW_HORIZON"]
