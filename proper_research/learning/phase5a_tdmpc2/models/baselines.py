"""Phase 5A Section 14 -- five baseline controllers, common interface
`act(env) -> action[7]`, each operating on the SAME `GuidewireTrackingEnv`
instance (reading its current real state through `get_observation()`/
`get_privileged_state()`, and for baselines 2-3, through the env's own
underlying simulator objects -- legitimate for a baseline/evaluation
controller, which is explicitly allowed privileged access the RL agent
itself never gets; this is how the real `delay_aware_mpc.py` controller
works too). No new candidate-generation or tracking-cost code: baselines
2-3 reuse `candidates.build_candidate_set`, `constraints.py`'s margins,
and Section 4's own `tracking_cost`/`model_a_predict`/`model_bc_predict`
pattern, adapted from an offline ranking script into a live controller.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from proper_research.learning.phase3a_sim.candidates import build_candidate_set
from proper_research.learning.phase3a_sim.constraints import joint_insertion_box_margin, tcp_workspace_margin_m
from proper_research.learning.phase3a_sim.delay_model import DelayAccumulator
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.planner import MPPIPlanner
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs

CANDIDATE_HORIZON = 8


class ZeroBaseline:
    name = "zero"

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        return np.zeros(7, dtype=np.float32)

    def reset(self) -> None:
        pass


class RandomBaseline:
    name = "random"

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        return env.action_space.sample().astype(np.float32)

    def reset(self) -> None:
        pass


def _candidate_tip_rollout(plant, acc0: DelayAccumulator, action_seq: np.ndarray, last_action: np.ndarray, limits=DEFAULT_LIMITS) -> dict:
    """Reused, unmodified rollout logic from Phase 5A Section 4's
    `rollout_candidate` -- re-solves the real nonlinear plant at each
    candidate's resulting physical state (genuine 2-step delay via a
    COPY of the live accumulator, never mutating the real one). Captures
    magnet_pos/dipole_dir too (not just tip) -- Model B's own trained
    feature schema needs them; a tip-only stand-in would silently feed
    it systematically wrong inputs."""
    acc = copy.deepcopy(acc0)
    tips, magnet_pos, dipole_dir, state7s, feas_margins = [], [], [], [], []
    state7_0 = np.concatenate([acc.q_phys(), [acc.L]])
    sol0 = plant.solve(state7_0, commit=False, reuse_cache=True)
    tips.append(sol0.tip_base_m.copy())
    magnet_pos.append(sol0.magnet_pos_base_m.copy())
    dipole_dir.append(sol0.magnet_moment_base / (np.linalg.norm(sol0.magnet_moment_base) + 1e-12))
    state7s.append(state7_0.copy())
    feas_margins.append(min(joint_insertion_box_margin(state7_0, limits), tcp_workspace_margin_m(sol0.magnet_pos_r_m, limits)))
    for a in action_seq:
        acc.advance(a[:6], a[6])
        state7 = np.concatenate([acc.q_phys(), [acc.L]])
        sol = plant.solve(state7, commit=False, reuse_cache=True)
        tips.append(sol.tip_base_m.copy())
        magnet_pos.append(sol.magnet_pos_base_m.copy())
        dipole_dir.append(sol.magnet_moment_base / (np.linalg.norm(sol.magnet_moment_base) + 1e-12))
        state7s.append(state7.copy())
        feas_margins.append(min(joint_insertion_box_margin(state7, limits), tcp_workspace_margin_m(sol.magnet_pos_r_m, limits)))
    return {
        "tip": np.array(tips), "magnet_pos": np.array(magnet_pos), "dipole_dir": np.array(dipole_dir),
        "state7": np.array(state7s), "feasible": bool(min(feas_margins) >= 0.0),
        "action_seq": np.asarray(action_seq), "last_action": np.asarray(last_action),
    }


def _reference_tips_from_preview(task, horizon: int) -> np.ndarray:
    preview = task.reference_preview_rel_base_m
    desired = task.desired_tip_rel_base_m
    if preview is None or len(preview) == 0:
        return np.tile(desired, (horizon + 1, 1))
    preview = np.asarray(preview)
    k = min(horizon, preview.shape[0])
    out = np.zeros((horizon + 1, 3))
    out[0] = desired
    out[1 : k + 1] = preview[:k]
    if k < horizon:
        out[k + 1 :] = preview[-1] if k > 0 else desired
    return out


def _tracking_cost(tips: np.ndarray, reference_tips: np.ndarray) -> float:
    n = min(len(tips), len(reference_tips))
    return float(np.sum((tips[:n] - reference_tips[:n]) ** 2))


class _CandidateBasedController:
    """Shared machinery for the analytical-linearized and Model-B
    baselines (14.2/14.3): reach into the env's own underlying simulator
    objects (legitimate for an evaluation/baseline controller, not the
    RL agent), build a small candidate set around 'hold last action',
    predict each candidate's tip trajectory with the baseline's own
    one-step model, score against the real reference preview, execute
    the best candidate's first action."""

    def __init__(self, horizon: int = CANDIDATE_HORIZON, seed: int = 0):
        self.horizon = horizon
        self.seed = seed
        self._prev_action = np.zeros(7, dtype=np.float32)

    def reset(self) -> None:
        self._prev_action = np.zeros(7, dtype=np.float32)

    def _plant_and_accumulator(self, env: GuidewireTrackingEnv):
        free_space_env = env._env._env  # Phase4AWorldModelEnv._env (FreeSpaceMPCEnv)
        return free_space_env.plant, free_space_env.accumulator

    def _prepare(self, plant, state7_0: np.ndarray) -> None:
        """Called ONCE per decision, before the candidate loop -- not
        once per candidate. All candidates share the same starting
        state7 (today's real accumulator state), so anything that only
        depends on state7_0 (e.g. the analytical baseline's
        linearization) must be computed here, not inside
        `_predict_tip_sequence`, or it is needlessly recomputed 7x per
        decision for an identical result."""
        pass

    def _predict_tip_sequence(self, kin: dict) -> np.ndarray:
        raise NotImplementedError

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        plant, acc = self._plant_and_accumulator(env)
        hold_seq = np.tile(self._prev_action, (self.horizon, 1))
        candidates = build_candidate_set(mpc_sequence=hold_seq, last_action=self._prev_action, horizon=self.horizon, seed=self.seed)
        reference_tips = _reference_tips_from_preview(env.get_task_info(), self.horizon)
        state7_0 = np.concatenate([acc.q_phys(), [acc.L]])
        self._prepare(plant, state7_0)

        best_name, best_cost, best_seq = None, float("inf"), None
        for name, seq in candidates.items():
            kin = _candidate_tip_rollout(plant, acc, seq, self._prev_action)
            if not kin["feasible"]:
                continue
            predicted_tips = self._predict_tip_sequence(kin)
            cost = _tracking_cost(predicted_tips, reference_tips)
            if cost < best_cost:
                best_name, best_cost, best_seq = name, cost, seq
        if best_seq is None:  # every candidate infeasible -- fall back to zero, never execute a flagged-unsafe candidate
            chosen = np.zeros(7, dtype=np.float32)
        else:
            chosen = best_seq[0].astype(np.float32)
        self._prev_action = chosen.copy()
        return chosen


class AnalyticalLinearizedMPCBaseline(_CandidateBasedController):
    """Baseline #2: schedule-free, linearized-dynamics MPC -- the same
    local-Jacobian linearization Phase 4's Model A used
    (`linearize_corrected`), re-linearized about the CURRENT state every
    decision (not a precomputed offline schedule -- legitimate privileged
    model access for a baseline, distinct from what the RL agent sees)."""

    name = "analytical_linearized_mpc"

    def _prepare(self, plant, state7_0: np.ndarray) -> None:
        import contextlib
        import io
        from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
        with contextlib.redirect_stdout(io.StringIO()):
            self._lin = linearize(plant, state7_0)  # re-linearize about the CURRENT state every decision, not an offline schedule; reuses the LIVE plant, never constructs a new one

    def _predict_tip_sequence(self, kin: dict) -> np.ndarray:
        return np.array([self._lin.predict(s7) for s7 in kin["state7"]])


class ModelBPredictiveBaseline(_CandidateBasedController):
    """Baseline #3: Phase 4's strongest absolute predictor (Section
    2B/9's corrected finding), used here exactly as trained -- no
    fine-tuning, no architecture change -- as a memoryless one-step
    predictive controller over the same candidate set."""

    name = "model_b_predictive"
    NORM_STATS_PATH = "proper_research/learning/runs/phase4d_persistent_dynamics_v1/section6_norm_stats.npz"

    def __init__(self, checkpoint_path: str, horizon: int = CANDIDATE_HORIZON, seed: int = 0):
        super().__init__(horizon, seed)
        self.model = ModelB_LearnedTransition()
        self.model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        self.model.eval()
        stats = np.load(self.NORM_STATS_PATH)
        self.x_mean, self.x_std = stats["x_mean"].astype(np.float32), stats["x_std"].astype(np.float32)

    def _predict_tip_sequence(self, kin: dict) -> np.ndarray:
        """Exactly Section 4's `_build_obs`/`model_bc_predict` feature
        schema: state7[:6] + insertion + magnet_pos + dipole_dir + (the
        model's OWN running tip estimate, not the plant's ground truth --
        the whole point of testing this as a one-step PREDICTOR) +
        prev_action + action_at_k, normalized by the SAME (x_mean, x_std)
        the checkpoint was trained with. Caught by direct inspection
        before this baseline was ever reported on: an earlier version of
        this method skipped normalization entirely, which fed the model
        raw, far-smaller-than-training-scale action values -- the model
        did not just predict badly, it produced the EXACT SAME output
        for wildly different candidate actions (confirmed by printing
        per-candidate costs), silently collapsing this baseline into
        always choosing the first near-zero candidate it tried. Fixed
        before any reported result used it."""
        tip = kin["tip"][0].copy()
        tips = [tip.copy()]
        action_seq = kin["action_seq"]
        with torch.no_grad():
            for k, a in enumerate(action_seq):
                prev_action = action_seq[k - 1] if k > 0 else kin["last_action"]
                obs23 = np.concatenate([kin["state7"][k][:6], [kin["state7"][k][6]], kin["magnet_pos"][k], kin["dipole_dir"][k], tip, prev_action])
                x_raw = np.concatenate([obs23, a]).astype(np.float32)
                x = (x_raw - self.x_mean) / self.x_std
                delta = self.model(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
                tip = tip + delta
                tips.append(tip.copy())
        return np.array(tips)


class PolicyPriorBaseline:
    """Baseline #4: the trained policy prior acting alone, no planning
    at all -- isolates how much value the planner (baseline #5) adds
    over the raw learned policy."""

    name = "policy_prior_alone"

    def __init__(self, model: WorldModel):
        self.model = model

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import _flatten_observation
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            action_unit, _z, _logp, _ent = self.model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=True)
        high = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s], dtype=np.float32)
        return (action_unit.squeeze(0).numpy() * high).astype(np.float32)

    def reset(self) -> None:
        pass


class FullTDMPC2Baseline:
    """Baseline #5: the complete system -- learned world model +
    MPPI-style planner + independent feasibility check (Section 13)."""

    name = "full_tdmpc2"

    def __init__(self, model: WorldModel, planner: MPPIPlanner | None = None):
        self.model = model
        self.planner = planner or MPPIPlanner(model)
        self._history = np.zeros((self.model.delay_window - 1, 7), dtype=np.float32)

    def act(self, env: GuidewireTrackingEnv) -> np.ndarray:
        from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import _flatten_observation
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        action, _diag = self.planner.plan(obs_flat, self._history)
        self._history = np.concatenate([self._history[1:], action[None]], axis=0)
        return action

    def reset(self) -> None:
        self._history = np.zeros((self.model.delay_window - 1, 7), dtype=np.float32)
        self.planner.reset()


__all__ = [
    "ZeroBaseline", "RandomBaseline", "AnalyticalLinearizedMPCBaseline", "ModelBPredictiveBaseline",
    "PolicyPriorBaseline", "FullTDMPC2Baseline",
]
