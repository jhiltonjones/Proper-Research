"""Feasible-configuration sampling: near validated trajectories, then expanded.

Step 4 of the task: "Sample feasible configurations, initially around
existing validated trajectories, then expand within explicitly configured
limits." ``controller_pack["p_min"]``/``["p_max"]`` from
``build_planning_context`` are joint-wrap bounds (+/- 2*pi) and the full
insertion range -- not a "feasible" region in any useful sense (most of
that box is unreachable, self-colliding, or puts the magnet outside the
source-magnet clearance the solver enforces). The one point in that box
known to be feasible and validated is ``controller_pack["p0"]`` (the seed
state ``build_planning_context`` itself resolves to, from the saved
inverse-planning run -- see ``planning_context.make_robot_config``'s
docstring). This module's "explicitly configured limits" are therefore
defined as bounded deltas AROUND that seed, not the raw joint-wrap box,
and are a plain dataclass so every dataset's provenance records exactly
what was used.

Two regions, each tagged with a ``trajectory_id`` so
``dataset_generation``/``jacobian_model`` can split train/eval by region
rather than randomly:

- ``near`` -- ``n_clusters`` independent random walks starting at ``p0``,
  each of ``cluster_radius_steps`` steps of size
  ``near_joint_step_rad``/``near_insertion_step_m``, clipped to the near
  bounds. Each walk is one ``trajectory_id``, standing in for "an existing
  validated trajectory" family (this task's offline entry point does not
  hand us a saved joint-angle trajectory log directly, so the stand-in
  explicitly documented here is: short, bounded excursions from the one
  validated seed configuration, not a wide unconstrained sweep).
- ``expanded`` -- uniform samples within the wider ``far_*`` bounds
  around ``p0``, each given its own ``trajectory_id`` (no temporal
  structure), representing the "configuration region" split.

Every sample is clipped to ``p_min``/``p_max`` (the real joint-wrap/
insertion bounds) in addition to the near/far deltas, so nothing escapes
the box ``build_planning_context`` itself considers physically valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SamplingConfig:
    seed: int = 0

    near_joint_step_rad: float = 0.02
    near_insertion_step_m: float = 0.0005
    n_near_clusters: int = 8
    cluster_walk_steps: int = 40

    far_joint_delta_rad: float = 0.35
    far_insertion_delta_m: float = 0.01
    n_far_samples: int = 400

    def total_samples(self) -> int:
        return self.n_near_clusters * self.cluster_walk_steps + self.n_far_samples


@dataclass(frozen=True)
class SampledConfig:
    trajectory_id: str
    region: str  # "near" or "expanded"
    step_index: int
    p7: np.ndarray


def generate_sample_configs(
    p0: np.ndarray,
    p_min: np.ndarray,
    p_max: np.ndarray,
    cfg: SamplingConfig,
) -> list[SampledConfig]:
    p0 = np.asarray(p0, dtype=float).reshape(7)
    p_min = np.asarray(p_min, dtype=float).reshape(7)
    p_max = np.asarray(p_max, dtype=float).reshape(7)
    rng = np.random.default_rng(cfg.seed)

    step_scale = np.full(7, cfg.near_joint_step_rad)
    step_scale[6] = cfg.near_insertion_step_m

    far_delta = np.full(7, cfg.far_joint_delta_rad)
    far_delta[6] = cfg.far_insertion_delta_m
    far_lo = np.maximum(p_min, p0 - far_delta)
    far_hi = np.minimum(p_max, p0 + far_delta)

    out: list[SampledConfig] = []

    for cluster in range(cfg.n_near_clusters):
        traj_id = f"near_{cluster:02d}"
        p = p0.copy()
        for step in range(cfg.cluster_walk_steps):
            delta = rng.normal(scale=step_scale)
            p = np.clip(p + delta, far_lo, far_hi)
            out.append(SampledConfig(trajectory_id=traj_id, region="near", step_index=step, p7=p.copy()))

    for i in range(cfg.n_far_samples):
        p = rng.uniform(far_lo, far_hi)
        out.append(
            SampledConfig(
                trajectory_id=f"expanded_{i:04d}", region="expanded", step_index=0, p7=p
            )
        )

    return out


__all__ = ["SamplingConfig", "SampledConfig", "generate_sample_configs"]
