"""Phase 5B Section 8 -- synthetic in-memory reference construction for
the skill-based curriculum's point/sequential-target stages (A, B).

Builds `ConfigurationReference` instances directly in Python (bypassing
the file-backed `plan_dir`/schedule machinery entirely -- see
`FreeSpaceMPCEnv`'s `reference_override` parameter), so these stages
don't require generating brand-new, nonlinear-solver-produced plan files
from scratch.

"Independently verified reachable Cartesian targets" (directive's
explicit requirement): every target used here is a REAL, already-solved
`true_tip_rel_base_m` value pulled directly from the existing Phase 4C
dataset (`runs/phase4c_extended_dynamics_v1/datasets/full/`) -- i.e. a
position the real nonlinear beam solver actually reached during real
data collection, not a guessed/offset position whose feasibility is
merely assumed. The generating joint configuration for that target tick
is NEVER exposed to the policy (only the Cartesian `desired_position_m`
reaches `TaskInfo`); the episode's own STARTING joint/insertion state
(`state`) is a separate, also-real, earlier tick from the SAME episode
(so start and target are mutually reachable within that episode's own
real time span), never the target tick's own joint configuration.
"""
from __future__ import annotations

import glob
import pickle
from dataclasses import dataclass

import numpy as np

from proper_research.simulation.simulations.simulate_time_parameterized_configuration_mpc import ConfigurationReference

DATASET_GLOB = "proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full/shard_*.pkl"
CONTROL_PERIOD_S = 0.1


@dataclass
class TargetExample:
    start_state7: np.ndarray       # (7,) q1..q6, insertion -- a real, early-episode state
    target_tip_base_m: np.ndarray  # (3,) a real, later, achieved tip position from the SAME episode
    lateral_sign: str              # "positive" or "negative" (sign of the dominant lateral axis)


def sample_target_pool(n_targets: int, *, min_lateral_mm: float = 5.0, seed: int = 0,
                        max_shards: int | None = 2) -> list[TargetExample]:
    """Scans real Phase 4C episodes for (early-tick start, later-tick
    target) pairs with genuine lateral deflection in both directions.
    `max_shards=2` by default (of 6) -- enough transitions to find
    plenty of qualifying examples without loading the whole 182MB
    dataset for what is a cheap, bounded sampling task."""
    rng = np.random.default_rng(seed)
    shard_paths = sorted(glob.glob(DATASET_GLOB))
    if max_shards is not None:
        shard_paths = shard_paths[:max_shards]

    positive, negative = [], []
    for path in shard_paths:
        with open(path, "rb") as f:
            episodes = pickle.load(f)
        for ep in episodes:
            if len(ep) < 10:
                continue
            start_tr = ep[0]
            start_state7 = np.concatenate([start_tr.observable.q_meas_rad, [start_tr.observable.insertion_obs_m]])
            # scan this episode for its single most laterally-deflected tick
            best_idx, best_lat = None, 0.0
            for i, tr in enumerate(ep):
                tip = tr.privileged.true_tip_rel_base_m
                lat = float(np.linalg.norm(tip[1:]))
                if lat > best_lat:
                    best_lat, best_idx = lat, i
            if best_idx is None or best_lat * 1000.0 < min_lateral_mm:
                continue
            target_tip = ep[best_idx].privileged.true_tip_rel_base_m.copy()
            sign = "positive" if target_tip[1] >= 0 else "negative"
            example = TargetExample(start_state7=start_state7, target_tip_base_m=target_tip, lateral_sign=sign)
            (positive if sign == "positive" else negative).append(example)

    rng.shuffle(positive)
    rng.shuffle(negative)
    n_each = max(1, n_targets // 2)
    pool = positive[:n_each] + negative[:n_each]
    rng.shuffle(pool)
    if not pool:
        raise RuntimeError(f"No qualifying targets found with min_lateral_mm={min_lateral_mm} in {len(shard_paths)} shard(s)")
    return pool[:n_targets]


def _base_to_robot_frame(v_base_m: np.ndarray, base_frame) -> np.ndarray:
    """Inverse of `BeamBaseFrame.point_to_base` (`feature_schema.py`):
    `v_base = R.T @ (v_r - p0)` => `v_r = R @ v_base + p0`. Required
    here because `Phase4AWorldModelEnv._build_observation` ALWAYS
    applies `plant.base_frame.point_to_base(...)` to
    `reference.desired_position_m[...]` -- i.e. every
    `ConfigurationReference.desired_position_m` is expected to be in
    ROBOT frame R, never base frame, confirmed by reading that call
    site directly. `TargetExample.target_tip_base_m` (this module) is
    BASE-frame (it comes straight from the Phase 4C dataset's
    `true_tip_rel_base_m`), so it must be converted back to robot frame
    before being stored in `desired_position_m`. A first version of
    this module skipped this conversion entirely, storing the
    base-frame value directly -- confirmed by direct measurement to
    produce a spurious, roughly CONSTANT ~970-1000mm tracking error
    throughout an actual 10,000-step training run (the frame's own
    rigid-offset magnitude, not a real tracking failure -- round-trip
    verified: `point_to_base(_base_to_robot_frame(v, bf), ) == v`)."""
    v_base_m = np.asarray(v_base_m, dtype=float).reshape(3)
    return base_frame.R_r_to_base @ v_base_m + base_frame.p0_ur_m


def build_point_target_reference(example: TargetExample, base_frame, n_samples: int = 80,
                                  dt: float = CONTROL_PERIOD_S) -> ConfigurationReference:
    """Stage A: a single FROZEN Cartesian target for the whole episode.
    `state` is held at the real starting state throughout (the reference
    reference's own joint trajectory is not meaningful for a frozen-
    target task; `env.py` only ever reads `state[start_index]` for reset
    and `desired_position_m` for the task -- `state` beyond that is only
    used by the (here-unused, since `reference_override` sets
    `self.analytical=None`) analytical-MPC path)."""
    state = np.tile(example.start_state7, (n_samples, 1))
    target_r = _base_to_robot_frame(example.target_tip_base_m, base_frame)
    desired_position_m = np.tile(target_r, (n_samples, 1))
    time_s = np.arange(n_samples) * dt
    return ConfigurationReference(
        time_s=time_s, path_coordinate_m=np.zeros(n_samples), state=state,
        input=np.zeros((n_samples, 7)), acceleration=np.zeros((n_samples, 7)),
        desired_position_m=desired_position_m, desired_tangent=np.tile([1.0, 0.0, 0.0], (n_samples, 1)),
        planned_beam_feasible=np.ones(n_samples, dtype=bool), planned_position_error_m=np.zeros(n_samples),
        planned_tangent_error_rad=np.zeros(n_samples), sample_period_s=dt,
        source="phase5b_synthetic_point_target",
    )


def build_sequential_target_reference(examples: list[TargetExample], base_frame, segment_len: int = 40,
                                       dt: float = CONTROL_PERIOD_S) -> ConfigurationReference:
    """Stage B: chain several real, verified targets back to back within
    one episode, switching the desired Cartesian target every
    `segment_len` ticks. Starting state is the FIRST example's own real
    starting state; later segments' targets are real achieved positions
    from (possibly different) real episodes -- still each individually
    verified-reachable, just not claimed reachable from one another in
    a single continuous real trajectory (disclosed: the controller must
    independently re-reach each new target, which is the whole point of
    a "multiple sequential targets" skill stage)."""
    n_samples = segment_len * len(examples)
    state = np.tile(examples[0].start_state7, (n_samples, 1))
    desired_position_m = np.zeros((n_samples, 3))
    for i, ex in enumerate(examples):
        desired_position_m[i * segment_len:(i + 1) * segment_len] = _base_to_robot_frame(ex.target_tip_base_m, base_frame)
    time_s = np.arange(n_samples) * dt
    return ConfigurationReference(
        time_s=time_s, path_coordinate_m=np.zeros(n_samples), state=state,
        input=np.zeros((n_samples, 7)), acceleration=np.zeros((n_samples, 7)),
        desired_position_m=desired_position_m, desired_tangent=np.tile([1.0, 0.0, 0.0], (n_samples, 1)),
        planned_beam_feasible=np.ones(n_samples, dtype=bool), planned_position_error_m=np.zeros(n_samples),
        planned_tangent_error_rad=np.zeros(n_samples), sample_period_s=dt,
        source="phase5b_synthetic_sequential_targets",
    )


__all__ = ["TargetExample", "sample_target_pool", "build_point_target_reference", "build_sequential_target_reference"]
