"""Phase 5B -- episode-level controller wrapper around
`ConstrainedMPPIPlanner`, matching Phase 5A's `FullTDMPC2Baseline`
`.act(env)`/`.reset()` interface (reused by Sections 10, 11, 13) but
threading through the REAL `DelayAccumulator` state the constrained
planner's single-step and full-horizon feasibility checks need, which
`ConstrainedMPPIPlanner.plan()` requires as extra arguments beyond
Phase 5A's plain `MPPIPlanner.plan(obs_flat, action_window_history)`."""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import ConstrainedMPPIPlanner


class ConstrainedTDMPC2Controller:
    name = "constrained_tdmpc2"

    def __init__(self, model: WorldModel, planner: ConstrainedMPPIPlanner):
        self.model = model
        self.planner = planner
        self._history = np.zeros((self.model.delay_window - 1, 7), dtype=np.float32)
        self.last_diag: dict = {}

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        raw_env = env._env._env  # GuidewireTrackingEnv -> Phase4AWorldModelEnv -> FreeSpaceMPCEnv
        action, diag = self.planner.plan(
            obs_flat, self._history,
            raw_env.accumulator.c_hist, raw_env.accumulator.L, raw_env.previous_input,
        )
        self._history = np.concatenate([self._history[1:], action[None]], axis=0)
        self.last_diag = diag
        return action

    def reset(self) -> None:
        self._history = np.zeros((self.model.delay_window - 1, 7), dtype=np.float32)
        self.planner.reset()
        self.last_diag = {}


class ScheduledAnalyticalMPCController:
    """Section 11 controller #7, "the actual scheduled analytical MPC":
    wraps `FreeSpaceMPCEnv.analytical_default_action` -- the REAL
    `AnalyticalDelayAwareMPC`, driven by an OFFLINE Jacobian schedule
    precomputed from the real nonlinear plant and the real reference
    being tracked. Disclosed, large information advantage (Section
    11.2): this controller has access to a schedule built with
    knowledge of the very reference it is then evaluated against, which
    none of the other 6 controllers have. Included anyway, exactly as
    the directive asks, as the real, currently-deployed baseline this
    whole system is ultimately compared against -- but its number must
    never be read as "what a fair learned controller could achieve."
    Requires a FILE-BACKED reference (`env`'s underlying
    `FreeSpaceMPCEnv.analytical`/`.schedule` populated -- i.e. NOT
    constructed with `reference_override`); raises rather than silently
    falling back to something else."""

    name = "scheduled_analytical_mpc"

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        raw_env = env._env._env
        if raw_env.analytical is None:
            raise RuntimeError("ScheduledAnalyticalMPCController requires a file-backed reference "
                                "(env.analytical is None -- was this env built with reference_override?)")
        prediction = raw_env.analytical_default_action()
        return np.asarray(prediction.command, dtype=np.float32)

    def reset(self) -> None:
        pass  # FreeSpaceMPCEnv.reset() already resets self.analytical's own warm-start state


__all__ = ["ConstrainedTDMPC2Controller", "ScheduledAnalyticalMPCController"]
