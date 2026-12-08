"""Sampling anchored to the REAL deployed vessel MPC's operating envelope.

Supersedes ``sampling_xy.py`` for this phase of the task. Built from an
audit of ``hardware/online/vessel_stage_a/run_mpc_delay_aware_vessel.py``
and six of its own logged closed-loop runs (three contact, three
no-contact; see ``extract_real_mpc_trajectories.py``), not from a fresh
guess at a "reasonable" workspace:

- **Insertion**: real logged runs span 25-115mm; the MPC's own QP state
  bound is ``[0, insertion_max_mm]`` (``insertion_max_mm=200`` in the
  inspected run, though that specific run never got past 115mm). This
  module samples ``[0mm, 130mm]`` -- covers observed usage with margin,
  short of the full (apparently never-exercised) 200mm bound.
- **Magnet height (Z)**: NOT fixed, unlike the earlier XY-only task --
  the real controller's own QP wires in
  ``magnet_z_bounds_m = [z_start-0.0797, z_start+0.0003]`` (an ~80mm
  window; see ``_configure_magnet_workspace`` in ``delay_aware_mpc.py``
  and this run's own ``controller_metadata.json``). Height is sampled
  within that window, not held constant.
- **Magnet exclusion radius**: 205mm from the fixed beam-base point in
  the real run (210mm nominal floor minus the controller's own 5mm
  tolerance) -- enforced here too, by rejection (a cheap FK check, no
  solve) before a sample is even solved.
- **Orientation**: not independently swept (no synthetic "spin" layer
  here) -- the real controller's own redundant-joint drift under
  ``Q_N=0`` already varies orientation organically; the broader
  "expanded" random-joint layer below widens that further.
- **Contact**: both modes sampled, each under its OWN correctly-built
  context (``build_vessel_planning_context(plant_contact=True/False, ...)``,
  the REAL digitized vessel lumen when contact-aware) -- a single model
  instance cannot mix contact states, so generation runs once per mode
  and the resulting datasets are concatenated, tagged.

Two sample families, matching the task's "training coverage around the
actual MPC trajectories" instruction:

1. **Real-trajectory anchors**: the logged ``q_meas_rad``/
   ``insertion_length_m`` ticks themselves (sub-sampled), one
   "trajectory" per source run -- genuine closed-loop MPC behavior, not
   a synthetic walk. Optionally jittered (small Gaussian noise) for
   local density.
2. **Expanded envelope**: broader random joint-space perturbations
   around the same seed, within the bounds above, rejection-filtered on
   the magnet-exclusion radius.

Real HARDWARE measurements (``q_meas_rad``) are used only to choose
WHERE in configuration space to sample -- never as a label. Every label
in the resulting dataset is still the nonlinear solver's own simulated
sensitivity, consistent with "learn the physics Jacobian first, before
training on lab-collected data."
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from proper_research.learning.feature_schema import BeamBaseFrame
from proper_research.learning.sampling import SampledConfig

REAL_MPC_TRAJECTORIES_PATH = Path(__file__).parent / "real_mpc_trajectories.npz"


@dataclass(frozen=True)
class MPCEnvelopeSamplingConfig:
    seed: int = 0
    insertion_min_m: float = 0.0
    insertion_max_m: float = 0.13
    magnet_exclusion_radius_m: float = 0.205

    # Profiled on this machine (2026-12-03): contact-mode solves against
    # the REAL (6-10mm radius) digitized vessel lumen cost ~0.73s/sample,
    # ~2.4x this task's earlier synthetic-wide-bore-placeholder contact
    # dataset (~0.3s/sample) -- tighter contact geometry needs more
    # continuation/Newton iterations. no_contact stays ~0.3s/sample
    # (no lumen at all). Stride/jitter below are sized for a bounded
    # ~20-minute total run across all four batches at these costs.
    real_traj_stride: int = 8  # keep every Nth logged tick
    real_traj_jitter_rad: float = 0.01
    real_traj_jitter_insertion_m: float = 0.001
    n_jitter_per_anchor: int = 1

    n_expanded_samples: int = 400
    expanded_joint_delta_rad: float = 0.45  # > observed ~0.27 rad real excursion, with margin


def load_real_trajectories(path: Path = REAL_MPC_TRAJECTORIES_PATH) -> list[dict]:
    d = np.load(path, allow_pickle=True)
    n_runs = int(d["n_runs"])
    runs = []
    for i in range(n_runs):
        runs.append(
            {
                "name": str(d[f"{i}_name"]),
                "q": d[f"{i}_q"],
                "L": d[f"{i}_L"],
                "contact": bool(d[f"{i}_contact"]),
            }
        )
    return runs


def _magnet_exclusion_ok(
    p7: np.ndarray, *, adapter: Any, exclusion_point_r: np.ndarray, radius_m: float
) -> bool:
    """Cheap (FK-only, no beam solve) rejection check."""
    T = adapter.magnet_transform(p7)
    dist = float(np.linalg.norm(T[:3, 3] - exclusion_point_r))
    return dist >= radius_m


def sample_real_trajectory_anchors(
    *,
    controller_pack: dict,
    cfg: MPCEnvelopeSamplingConfig,
    run_indices: list[int],
    contact_label: bool,
    exclusion_point_r: np.ndarray,
    real_trajectories_path: Path | None = None,
) -> tuple[list[SampledConfig], list[dict]]:
    """Sub-sample + jitter the real logged ticks for ``run_indices`` whose
    own ``contact`` flag matches ``contact_label`` (the context this is
    called with must have been built with the SAME ``plant_contact``).

    ``real_trajectories_path``: None (default) preserves the original,
    single-geometry behavior exactly (loads ``REAL_MPC_TRAJECTORIES_PATH``).
    Pass an explicit path to source anchors from a DIFFERENT geometry's
    own logged real runs (e.g. a second vessel lumen) -- added for that
    use case, no existing caller's behavior changes.
    """
    adapter = controller_pack["plant_joint_adapter"]
    p_min, p_max = controller_pack["p_min"], controller_pack["p_max"]
    rng = np.random.default_rng(cfg.seed)
    runs = load_real_trajectories(real_trajectories_path) if real_trajectories_path is not None else load_real_trajectories()

    samples: list[SampledConfig] = []
    rejected: list[dict] = []

    for i in run_indices:
        run = runs[i]
        if run["contact"] != contact_label:
            continue
        traj_id = f"real_{i}_{Path(run['name']).name}"
        q_arr, L_arr = run["q"], run["L"]
        for step, (q, L) in enumerate(zip(q_arr[:: cfg.real_traj_stride], L_arr[:: cfg.real_traj_stride])):
            L = float(np.clip(L, cfg.insertion_min_m, cfg.insertion_max_m))
            base_p7 = np.concatenate([q, [L]])
            variants = [base_p7] + [
                np.concatenate(
                    [
                        np.clip(q + rng.normal(scale=cfg.real_traj_jitter_rad, size=6), p_min[:6], p_max[:6]),
                        [float(np.clip(L + rng.normal(scale=cfg.real_traj_jitter_insertion_m), cfg.insertion_min_m, cfg.insertion_max_m))],
                    ]
                )
                for _ in range(cfg.n_jitter_per_anchor)
            ]
            for j, p7 in enumerate(variants):
                if _magnet_exclusion_ok(
                    p7, adapter=adapter, exclusion_point_r=exclusion_point_r, radius_m=cfg.magnet_exclusion_radius_m
                ):
                    samples.append(SampledConfig(trajectory_id=traj_id, region="real_trajectory", step_index=step * 10 + j, p7=p7))
                else:
                    rejected.append({"trajectory_id": traj_id, "step_index": step, "reason": "magnet_exclusion"})

    return samples, rejected


def sample_expanded_envelope(
    *,
    controller_pack: dict,
    cfg: MPCEnvelopeSamplingConfig,
    exclusion_point_r: np.ndarray,
    seed_offset: int = 0,
) -> tuple[list[SampledConfig], list[dict]]:
    adapter = controller_pack["plant_joint_adapter"]
    p0, p_min, p_max = controller_pack["p0"], controller_pack["p_min"], controller_pack["p_max"]
    rng = np.random.default_rng(cfg.seed + seed_offset)

    delta = np.full(7, cfg.expanded_joint_delta_rad)
    delta[6] = cfg.insertion_max_m - cfg.insertion_min_m
    lo = np.maximum(p_min, p0 - delta)
    hi = np.minimum(p_max, p0 + delta)
    lo[6], hi[6] = cfg.insertion_min_m, cfg.insertion_max_m

    samples: list[SampledConfig] = []
    rejected: list[dict] = []
    for i in range(cfg.n_expanded_samples):
        p7 = rng.uniform(lo, hi)
        if _magnet_exclusion_ok(
            p7, adapter=adapter, exclusion_point_r=exclusion_point_r, radius_m=cfg.magnet_exclusion_radius_m
        ):
            samples.append(SampledConfig(trajectory_id=f"expanded_{seed_offset}_{i:04d}", region="expanded", step_index=0, p7=p7))
        else:
            rejected.append({"trajectory_id": f"expanded_{seed_offset}_{i:04d}", "reason": "magnet_exclusion"})
    return samples, rejected


__all__ = [
    "MPCEnvelopeSamplingConfig",
    "load_real_trajectories",
    "sample_real_trajectory_anchors",
    "sample_expanded_envelope",
]
