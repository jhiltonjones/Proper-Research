"""XY-plane-constrained feasible-configuration sampling, via IK.

Supersedes ``sampling.py``'s raw joint-delta sampler for the first RL
task, per explicit user requirements:

- no contact (the context this is used with must be built with
  ``plant_contact=False`` -- see ``experiment_variants.build_xy_planar_context``),
- insertion in ``[insertion_min_m, insertion_max_m]`` (25mm-80mm by
  default, not the raw joint-delta sampler's narrow range around the
  seed),
- the magnet kept within an explicit radius BAND from the beam base
  (``[radius_min_m, radius_max_m]``, default 210mm-350mm) -- not
  "wherever six redundant joint angles happen to swing it," which the
  raw joint-delta sampler was found to put anywhere from 19mm to 910mm
  out,
- the magnet always on the SAME SIDE of the beam base the beam/tip
  extends toward ("in front of," never "behind") -- a HALF-annulus
  (``theta`` in ``[90deg, 270deg]`` in the beam-base XY plane, i.e.
  local ``x < 0``, the sign the tip and magnet both already sit at for
  the validated seed configuration -- see
  ``experiment_provenance``'s recorded seed geometry) rather than a
  full annulus, which would include physically nonsensical
  magnet-behind-the-mount configurations,
- the magnet height (local ``z``, beam-base frame) held FIXED at
  ``z_base_m`` -- the "XY-only" simplification. The magnet's
  ORIENTATION is also held fixed at the seed's orientation (not
  explicitly requested, but the natural reading of "simplify to the XY
  axis": varying 3 further orientation DOF would undercut the
  simplification). Flagged here, not silently assumed, so it is easy to
  relax later.

Sampling a target (x, y) in the beam-base frame does not directly give a
joint configuration -- this module calls the SAME IK solver
(``ur_magnet_ik_jacobian_validation.inverse_kinematics_dls``) the live
``build_controller``/``build_xy_planar_context`` already use for the
seed pose, chained with the previous sample as the warm-start seed within
one trajectory, and records IK convergence per sample (a real failure
mode distinct from the nonlinear beam solver's own failures).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

import proper_research.hardware.ur_magnet_ik_jacobian_validation as urik
from proper_research.learning.feature_schema import BeamBaseFrame
from proper_research.learning.sampling import SampledConfig


@dataclass(frozen=True)
class XYPlaneSamplingConfig:
    seed: int = 0

    radius_min_m: float = 0.21
    radius_max_m: float = 0.35
    z_base_m: float = 0.0

    insertion_min_m: float = 0.025
    insertion_max_m: float = 0.08

    n_near_clusters: int = 10
    cluster_walk_steps: int = 50
    near_xy_step_m: float = 0.01
    near_insertion_step_m: float = 0.002
    near_spin_step_rad: float = 0.15

    n_far_samples: int = 2000

    # Rotation about the magnet's OWN mounting ("Z") axis, applied on top
    # of the fixed position/base orientation above. The source dipole
    # moment (``model.m_body``) sits almost entirely in the magnet's
    # body XY plane (not along this axis), so this rotation sweeps the
    # dipole's heading through a full turn without moving the magnet at
    # all -- the mechanism behind "rotate the magnet to align its dipole
    # with the beam for strongest attraction." Sampled over the full
    # range by default so the dataset actually covers both the
    # strong-attraction (aligned) and weak (misaligned) regimes.
    spin_angle_min_rad: float = -np.pi
    spin_angle_max_rad: float = np.pi

    max_ik_position_error_m: float = 1.0e-3
    max_ik_orientation_error_rad: float = 1.0e-2


def _half_annulus_point(rng: np.random.Generator, cfg: XYPlaneSamplingConfig) -> np.ndarray:
    """Uniform-by-area point in the half-annulus (local x < 0)."""
    r = np.sqrt(rng.uniform(cfg.radius_min_m**2, cfg.radius_max_m**2))
    theta = rng.uniform(0.5 * np.pi, 1.5 * np.pi)
    return np.array([r * np.cos(theta), r * np.sin(theta)])


def _clip_to_half_annulus(xy: np.ndarray, cfg: XYPlaneSamplingConfig) -> np.ndarray:
    x, y = xy
    x = min(x, -1e-6)  # enforce the "in front of" half-plane
    r = float(np.hypot(x, y))
    r_clipped = float(np.clip(r, cfg.radius_min_m, cfg.radius_max_m))
    scale = r_clipped / max(r, 1e-9)
    return np.array([x * scale, y * scale])


@dataclass
class _IKContext:
    base_frame: BeamBaseFrame
    dh: Any
    T_F_M: np.ndarray
    ik_cfg: Any
    seed_rotation_r: np.ndarray  # magnet orientation (R-frame), held fixed


def build_ik_context(controller_pack: dict, model: Any) -> _IKContext:
    base_frame = BeamBaseFrame.from_model(model)
    p0 = controller_pack["p0"]
    adapter = controller_pack["plant_joint_adapter"]
    T0 = adapter.magnet_transform(p0)

    ik_cfg = replace(urik.CONFIG)
    ik_cfg.debug_enabled = False
    ik_cfg.joint_lower_bounds_rad = tuple(controller_pack["p_min"][:6])
    ik_cfg.joint_upper_bounds_rad = tuple(controller_pack["p_max"][:6])

    return _IKContext(
        base_frame=base_frame,
        dh=controller_pack["robot_dh"],
        T_F_M=controller_pack["T_F_M"],
        ik_cfg=ik_cfg,
        seed_rotation_r=T0[:3, :3].copy(),
    )


def _rotation_about_local_z(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _solve_ik(
    xy_base: np.ndarray, z_base: float, spin_rad: float, q_seed: np.ndarray, ikctx: _IKContext
) -> tuple[np.ndarray | None, str]:
    target_pos_base = np.array([xy_base[0], xy_base[1], z_base])
    target_pos_r = ikctx.base_frame.p0_ur_m + ikctx.base_frame.R_r_to_base @ target_pos_base
    T_target = np.eye(4)
    # Right-multiplying by a Z-rotation spins the magnet about ITS OWN
    # mounting axis (object-frame rotation), independent of position.
    T_target[:3, :3] = ikctx.seed_rotation_r @ _rotation_about_local_z(spin_rad)
    T_target[:3, 3] = target_pos_r

    result = urik.inverse_kinematics_dls(
        T_R_target=T_target, q_seed_rad=q_seed, dh=ikctx.dh, T_F_target=ikctx.T_F_M, cfg=ikctx.ik_cfg
    )
    if not result.converged:
        return None, f"ik_not_converged:{result.reason}"
    return np.asarray(result.q_rad, dtype=float).reshape(6), "ok"


def generate_xy_sample_configs(
    *,
    controller_pack: dict,
    model: Any,
    cfg: XYPlaneSamplingConfig,
) -> tuple[list[SampledConfig], list[dict], list[dict]]:
    """Returns ``(samples, task_space_meta, ik_failures)``.

    ``task_space_meta`` is a list parallel to ``samples`` recording the
    human-readable ``(x, y, z, spin_rad, insertion_m)`` that generated
    each sample -- ``SampledConfig.p7`` only carries the resulting joint
    angles, not these task-space coordinates, and both the dataset
    provenance and the visualization requested need them directly.
    ``ik_failures`` records every attempted point whose IK did not
    converge, so they are visible rather than silently skipped.
    """
    ikctx = build_ik_context(controller_pack, model)
    p0 = controller_pack["p0"]
    q_seed0 = p0[:6].copy()
    xy0 = ikctx.base_frame.point_to_base(
        controller_pack["plant_joint_adapter"].magnet_transform(p0)[:3, 3]
    )[:2]

    rng = np.random.default_rng(cfg.seed)
    samples: list[SampledConfig] = []
    task_space_meta: list[dict] = []
    failures: list[dict] = []

    def _record(traj_id: str, region: str, step: int, xy: np.ndarray, spin: float, L: float, q6: np.ndarray) -> None:
        samples.append(SampledConfig(trajectory_id=traj_id, region=region, step_index=step, p7=np.concatenate([q6, [L]])))
        task_space_meta.append(
            {
                "trajectory_id": traj_id, "region": region, "step_index": step,
                "x_base_m": float(xy[0]), "y_base_m": float(xy[1]), "z_base_m": cfg.z_base_m,
                "spin_rad": float(spin), "insertion_m": L,
            }
        )

    for cluster in range(cfg.n_near_clusters):
        traj_id = f"near_{cluster:02d}"
        xy = xy0.copy()
        L = float(np.clip(p0[6], cfg.insertion_min_m, cfg.insertion_max_m))
        spin = float(rng.uniform(cfg.spin_angle_min_rad, cfg.spin_angle_max_rad))
        q_seed = q_seed0.copy()
        for step in range(cfg.cluster_walk_steps):
            xy = _clip_to_half_annulus(xy + rng.normal(scale=cfg.near_xy_step_m, size=2), cfg)
            L = float(np.clip(L + rng.normal(scale=cfg.near_insertion_step_m), cfg.insertion_min_m, cfg.insertion_max_m))
            spin = float(
                np.clip(
                    spin + rng.normal(scale=cfg.near_spin_step_rad),
                    cfg.spin_angle_min_rad, cfg.spin_angle_max_rad,
                )
            )
            q6, status = _solve_ik(xy, cfg.z_base_m, spin, q_seed, ikctx)
            if q6 is None:
                failures.append({"trajectory_id": traj_id, "step_index": step, "xy": xy.tolist(), "spin_rad": spin, "status": status})
                continue
            q_seed = q6
            _record(traj_id, "near", step, xy, spin, L, q6)

    for i in range(cfg.n_far_samples):
        xy = _half_annulus_point(rng, cfg)
        L = float(rng.uniform(cfg.insertion_min_m, cfg.insertion_max_m))
        spin = float(rng.uniform(cfg.spin_angle_min_rad, cfg.spin_angle_max_rad))
        q6, status = _solve_ik(xy, cfg.z_base_m, spin, q_seed0, ikctx)
        if q6 is None:
            failures.append({"trajectory_id": f"expanded_{i:04d}", "step_index": 0, "xy": xy.tolist(), "spin_rad": spin, "status": status})
            continue
        _record(f"expanded_{i:04d}", "expanded", 0, xy, spin, L, q6)

    return samples, task_space_meta, failures


__all__ = ["XYPlaneSamplingConfig", "build_ik_context", "generate_xy_sample_configs"]
