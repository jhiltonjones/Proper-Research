"""Component A: the nonlinear reference plant (2026-12-13 Phase 3A
directive, step 2.A). Thin wrapper around the SAME production nonlinear
Cosserat magnetic-beam model/adapter Phase 1/2 used
(``resolve_experiment(plant_contact=False)``), contact genuinely
disabled throughout this whole phase.

This is the ONLY source of ground truth in this package: every reward,
episode-termination check, and the entire candidate-ranking evaluation
(step 10) is scored against what THIS class returns, never against a
learned predictor's own output (directive SS2: "The learned predictor
must never generate its own reference evaluation labels.").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from proper_research.learning.experiment_provenance import resolve_experiment
from proper_research.learning.feature_schema import BeamBaseFrame

Array = np.ndarray


@dataclass
class PlantSolveResult:
    success: bool
    tip_r_m: Array  # (3,) ROBOT frame R -- the solver's own native tip output, NEVER convert this away silently
    tip_base_m: Array  # (3,) beam-base frame (Phase 1/2 convention, for the learned predictor only)
    node_positions_base_m: Array  # (10, 3) beam-base frame
    magnet_pos_base_m: Array  # (3,)
    magnet_pos_r_m: Array  # (3,) ROBOT frame R (for workspace/TCP-box constraints, which are specified in R)
    magnet_moment_base: Array  # (3,) A m^2, world/base direction
    solve_time_s: float
    nit: int
    raw_info: dict[str, Any]


def point_base_to_r(base_frame: BeamBaseFrame, v_base_m: Array) -> Array:
    """Inverse of ``BeamBaseFrame.point_to_base`` (not provided by
    ``feature_schema.BeamBaseFrame`` itself -- added here, reading only
    its own public ``R_r_to_base``/``p0_ur_m`` fields, not reimplementing
    anything hidden). Needed because the real delay-aware MPC's
    ``measured_beam_position``/``reference.desired_position_m`` are
    NATIVELY robot-frame R (confirmed:
    ``frame_transform_equivalence_test.py``'s module docstring), while
    the learned Phase 1/2 models are natively beam-base-frame -- any
    comparison between the two needs an explicit, correct frame
    conversion, not an assumption that the frames match."""
    v_base_m = np.asarray(v_base_m, dtype=float).reshape(3)
    return base_frame.R_r_to_base @ v_base_m + base_frame.p0_ur_m


class NonlinearFreeSpacePlant:
    """Component A. Owns ONE live ``MagneticBeamForwardModelOptimized``
    instance (contact disabled) plus its robot-joint-space adapter and
    beam-base frame -- identical model/calibration to every Phase 1/2
    dataset and to this repository's own live contact-disabled
    controllers."""

    def __init__(self) -> None:
        provenance, exp_cfg, bundle, controller_pack = resolve_experiment(plant_contact=False)
        self.provenance = provenance
        self.model = controller_pack["plant_model_owned"]
        self.adapter = controller_pack["plant_joint_adapter"]
        self.base_frame = BeamBaseFrame.from_model(self.model)
        self.m_body = self.model.m_body.copy()

    def p7_from_state7(self, state7: Array) -> Array:
        """state7 = [q1..q6 (rad), insertion_m] -> p7 = [magnet_pos_r(3),
        magnet_rotvec_r(3), insertion_m] via the SAME forward kinematics
        the production adapter uses (no reimplementation)."""
        from scipy.spatial.transform import Rotation as ScipyRot

        T = self.adapter.magnet_transform(np.asarray(state7, dtype=float).reshape(7))
        pos_r = T[:3, 3]
        rvec = ScipyRot.from_matrix(T[:3, :3]).as_rotvec()
        return np.concatenate([pos_r, rvec, [state7[6]]])

    def solve(self, state7: Array, *, commit: bool = True, reuse_cache: bool = True) -> PlantSolveResult:
        """ONE genuine nonlinear equilibrium solve at the given PHYSICAL
        robot-joint-space state (contact disabled, same solver/material
        constants as every Phase 1/2 dataset)."""
        state7 = np.asarray(state7, dtype=float).reshape(7)
        p7 = self.p7_from_state7(state7)
        # 2026-12-14 Phase 3E/3F fix: the solver takes a magnet POSE
        # (position+rotvec) plus insertion, not raw joint angles -- this
        # was passing state7 (q1..q6, insertion) directly, which the
        # solver silently accepted (same length-7 shape) and solved for a
        # nonsensical magnet "position" of a few radians. See
        # runs/phase3e_model_reconciliation/PHASE3E_MANIFEST.md.
        result = self.model.solve(p7, commit=commit, reuse_cache=reuse_cache)
        success = bool(result.info.get("success", False))
        tip_r = np.asarray(result.tip, dtype=float)
        nodes_r = np.asarray(result.p, dtype=float).T  # result.p is (3, N) -- transpose to (N, 3)
        tip_base = self.base_frame.point_to_base(tip_r)
        nodes_base = np.array([self.base_frame.point_to_base(n) for n in nodes_r.reshape(-1, 3)])
        from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur, quat_to_R
        rvec = p7[3:6]
        q_src = quat_from_rotvec_ur(rvec)
        R_src = quat_to_R(q_src)
        m_src_world = R_src @ self.m_body
        magnet_pos_base = self.base_frame.point_to_base(p7[0:3])
        magnet_moment_base = self.base_frame.vector_to_base(m_src_world)
        return PlantSolveResult(
            success=success, tip_r_m=tip_r.copy(), tip_base_m=tip_base, node_positions_base_m=nodes_base,
            magnet_pos_base_m=magnet_pos_base, magnet_pos_r_m=p7[0:3].copy(), magnet_moment_base=magnet_moment_base,
            solve_time_s=float(result.info.get("solve_time_s", np.nan)) if isinstance(result.info, dict) else float("nan"),
            nit=int(result.info.get("nit", -1)) if isinstance(result.info, dict) else -1,
            raw_info=result.info if isinstance(result.info, dict) else {},
        )


__all__ = ["NonlinearFreeSpacePlant", "PlantSolveResult"]
