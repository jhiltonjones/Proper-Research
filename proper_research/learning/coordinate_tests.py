"""Coordinate-independence tests (step 5).

Two DIFFERENT things are tested here, and the task is explicit that they
must not be conflated:

1. ``test_rigid_world_relabeling`` -- "the model should not depend on the
   arbitrary world-coordinate origin." This re-labels the SAME physical
   scene (same beam base, same magnet pose, same tip, same gravity) in a
   different, arbitrarily chosen ambient ("robot-base"/"R") frame, and
   checks that every beam-base-frame feature and the Jacobian label
   (``feature_schema.jacobian_rows_to_base_frame``) are UNCHANGED. This is
   a pure relabeling: the rigid transform is applied identically to every
   relevant quantity (the beam-base pose itself, the magnet pose, the
   solved beam-node/tip positions, and gravity when enabled), so nothing
   about the physical configuration changes -- only the coordinates it
   happens to be reported in.

2. ``test_distinct_beam_base_placement_requires_new_data`` -- a genuinely
   different beam-base placement (a different pivot point / orientation
   relative to the ROBOT, not a relabeling of the same one) is NOT
   covered by test 1, even though it also changes ``model.base.p0_ur``/
   ``q0_ur``. Physically, moving the beam base relative to the robot
   changes which robot joint configurations are reachable, how gravity
   (if enabled) projects onto the beam, and the magnet-to-beam relative
   geometry the model was trained on. This test demonstrates that a
   model trained on data from ONE beam-base placement does NOT
   automatically transfer to a different placement -- it explicitly
   checks whether the learned Jacobian's error is still within its
   training-distribution range when queried at genuinely different
   magnet/tip relative geometry, and reports the result rather than
   assuming invariance. Per the task: "do not claim generalization to
   new placements solely because relative coordinates were used."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from proper_research.learning.feature_schema import (
    BeamBaseFrame,
    LumenGeometryCache,
    extract_features,
    jacobian_rows_to_base_frame,
)
from proper_research.learning.feature_schema import _BEAM_AXIAL_AXIS_R as _GEOMETRY_TEST_AXIAL_AXIS_R
from proper_research.learning.vessel_geometry import build_vessel_geometry_cache


@dataclass
class CoordinateTestResult:
    name: str
    passed: bool
    max_abs_feature_diff: float
    max_abs_jacobian_diff: float
    details: dict[str, Any]


def _random_rigid_transform(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    R_test = Rot.random(random_state=rng).as_matrix()
    t_test = rng.uniform(-1.0, 1.0, size=3)
    return R_test, t_test


def test_rigid_world_relabeling(
    *,
    state7: np.ndarray,
    model: Any,
    adapter: Any,
    solve_result: Any,
    seed: int = 0,
    n_transforms: int = 5,
    atol: float = 1e-8,
) -> list[CoordinateTestResult]:
    """Re-express the same solved sample under several random rigid
    relabelings of the ambient R frame and check beam-base features and
    the Jacobian label are unchanged.

    This works directly on the already-solved quantities (does not
    re-run the robot/beam solvers under a transformed world, which would
    require re-deriving the UR DH chain in a new frame): the transform is
    applied to every R-frame quantity feature extraction consumes
    (``model.base.p0_ur/q0_ur``, the magnet transform, the solved beam
    node/tip positions, and gravity), and a FRESH ``BeamBaseFrame`` /
    feature dict is rebuilt from the transformed quantities, mirroring
    exactly what a different (but physically equivalent) choice of R
    frame would hand the feature extractor.
    """
    base_frame = BeamBaseFrame.from_model(model)
    m_body = model.m_body.copy()

    baseline_features = extract_features(
        state7=state7, model=model, adapter=adapter, solve_result=solve_result,
        base_frame=base_frame, source_moment_body_A_m2=m_body,
    )
    J_r = adapter.continuous_output_jacobian(state7)
    baseline_J_base = jacobian_rows_to_base_frame(J_r, base_frame)

    rng = np.random.default_rng(seed)
    results = []
    for trial in range(n_transforms):
        R_test, t_test = _random_rigid_transform(rng)

        class _TransformedModel:
            pass

        tm = _TransformedModel()
        tm.base = _TransformedBase(R_test @ model.base.p0_ur + t_test, R_test @ base_frame.R_r_to_base)
        tm.m_body = model.m_body
        tm.gravity_force_density = (
            R_test @ model.gravity_force_density
            if isinstance(model.gravity_force_density, np.ndarray)
            else None
        )

        transformed_base_frame = BeamBaseFrame(
            p0_ur_m=tm.base.p0_ur, R_r_to_base=tm.base.R_r_to_base
        )

        transformed_adapter = _TransformedAdapter(adapter, R_test, t_test)
        transformed_solve_result = _TransformedSolveResult(solve_result, R_test, t_test)

        features_t = extract_features(
            state7=state7, model=tm, adapter=transformed_adapter,
            solve_result=transformed_solve_result, base_frame=transformed_base_frame,
            source_moment_body_A_m2=m_body,
        )
        J_r_t = R_test @ J_r
        J_base_t = jacobian_rows_to_base_frame(J_r_t, transformed_base_frame)

        max_feat_diff = 0.0
        for key in baseline_features:
            if key.startswith("diag_"):
                continue
            a = np.atleast_1d(np.asarray(baseline_features[key], dtype=float))
            b = np.atleast_1d(np.asarray(features_t[key], dtype=float))
            max_feat_diff = max(max_feat_diff, float(np.max(np.abs(a - b))))

        max_jac_diff = float(np.max(np.abs(baseline_J_base - J_base_t)))

        results.append(
            CoordinateTestResult(
                name=f"rigid_world_relabeling_trial_{trial}",
                passed=bool(max_feat_diff < atol and max_jac_diff < atol),
                max_abs_feature_diff=max_feat_diff,
                max_abs_jacobian_diff=max_jac_diff,
                details={"R_test": R_test.tolist(), "t_test": t_test.tolist()},
            )
        )
    return results


@dataclass
class _TransformedBase:
    p0_ur: np.ndarray
    R_r_to_base: np.ndarray


class _TransformedAdapter:
    """Applies a fixed rigid transform to an existing adapter's outputs.

    Used only by the coordinate test: represents "the same magnet pose,
    reported in a rigidly relabeled R frame."
    """

    def __init__(self, inner: Any, R_test: np.ndarray, t_test: np.ndarray) -> None:
        self._inner = inner
        self._R = R_test
        self._t = t_test

    def magnet_transform(self, state: Any) -> np.ndarray:
        T = self._inner.magnet_transform(state)
        T_t = np.eye(4)
        T_t[:3, :3] = self._R @ T[:3, :3]
        T_t[:3, 3] = self._R @ T[:3, 3] + self._t
        return T_t

    def magnet_geometric_jacobian(self, state: Any) -> np.ndarray:
        J = self._inner.magnet_geometric_jacobian(state)
        J_t = np.zeros_like(J)
        J_t[:3, :] = self._R @ J[:3, :]
        J_t[3:, :] = self._R @ J[3:, :]
        return J_t


class _TransformedSolveResult:
    def __init__(self, inner: Any, R_test: np.ndarray, t_test: np.ndarray) -> None:
        p = np.asarray(inner.p, dtype=float)  # (3, N)
        self.p = R_test @ p + t_test[:, None]
        self.tip = R_test @ np.asarray(inner.tip, dtype=float) + t_test
        self.u_seg = inner.u_seg  # strain is frame-invariant (material-frame quantity)
        # ``info["parts"]["F_nodes"]`` is a per-node force VECTOR in the R
        # frame and must rotate with everything else; every other entry in
        # ``parts`` (gap/contact/energy) is a frame-invariant scalar per
        # node and is left untouched.
        self.info = dict(inner.info)
        if isinstance(self.info.get("parts"), dict) and "F_nodes" in self.info["parts"]:
            parts = dict(self.info["parts"])
            parts["F_nodes"] = R_test @ np.asarray(parts["F_nodes"], dtype=float)
            self.info["parts"] = parts


def test_distinct_beam_base_placement_requires_new_data(
    *,
    model_predict_fn: Any,
    dataset_X: np.ndarray,
    dataset_J: np.ndarray,
    far_placement_X: np.ndarray,
    far_placement_J: np.ndarray,
    in_distribution_rmse_frac_threshold: float = 3.0,
) -> CoordinateTestResult:
    """Check whether a model trained on one beam-base placement's data
    silently "generalizes" to a genuinely different placement, or whether
    its error inflates -- and report the finding either way rather than
    assuming the relative-coordinate feature schema makes it unnecessary
    to check.

    ``far_placement_X``/``far_placement_J`` must come from a SEPARATELY
    generated dataset at a different ``pivot_point``/beam-base pose (not
    a transform of ``dataset_X``) -- see ``evaluate.py`` for how this is
    produced. If no such dataset was generated, this function should not
    be called with placeholder data; its result would be meaningless.
    """
    in_dist_pred = model_predict_fn(dataset_X)
    in_dist_rmse = float(np.sqrt(np.mean((in_dist_pred - dataset_J) ** 2)))

    far_pred = model_predict_fn(far_placement_X)
    far_rmse = float(np.sqrt(np.mean((far_pred - far_placement_J) ** 2)))

    ratio = far_rmse / max(in_dist_rmse, 1e-12)
    passed = ratio <= in_distribution_rmse_frac_threshold
    return CoordinateTestResult(
        name="distinct_beam_base_placement",
        passed=passed,
        max_abs_feature_diff=float("nan"),
        max_abs_jacobian_diff=far_rmse,
        details={
            "in_distribution_rmse": in_dist_rmse,
            "far_placement_rmse": far_rmse,
            "rmse_ratio": ratio,
            "interpretation": (
                "PASSED means the ratio stayed within threshold -- this is NOT "
                "evidence the model generalizes to arbitrary new placements, "
                "only that it did not degrade badly on this one held-out "
                "placement. A high ratio is the expected, honest outcome for "
                "most placements and should be treated as a deployment gap, "
                "not a bug."
            ),
        },
    )


def test_rigid_world_relabeling_with_geometry(
    *,
    lumen_C_r_m: np.ndarray,
    lumen_R_m: np.ndarray,
    base_frame: "BeamBaseFrame",
    insertion_m: float = 0.08,
    seed: int = 0,
    n_transforms: int = 5,
    atol: float = 1e-8,
) -> list[CoordinateTestResult]:
    """Extends ``test_rigid_world_relabeling`` to the vessel-GEOMETRY
    inputs added by the 2026-12-07 full-geometry-conditioning directive
    (``LumenGeometryCache``'s 2-feature clearance/radius query, and
    ``vessel_geometry.VesselGeometryCache``'s full centreline/radius/
    arclength/mask sequence): under the SAME rigid relabeling applied to
    everything else (beam base, magnet, gravity -- see the module
    docstring), the lumen centreline/radius must ALSO be transformed
    consistently, and every resulting beam-base-frame geometry feature
    must come out unchanged, exactly like the existing scalar/vector
    features already checked.

    Does not require a live solve (geometry featurization has no
    dependence on ``state7``/the beam solution), so this runs directly
    on a lumen file's own ``(C, R)`` arrays and a fixed ``base_frame``.
    """
    rigid_rod_point_base = insertion_m * base_frame.vector_to_base(_GEOMETRY_TEST_AXIAL_AXIS_R)
    baseline_lumen_cache = LumenGeometryCache.from_robot_frame_arrays(lumen_C_r_m, lumen_R_m, base_frame)
    baseline_clearance, baseline_radius = baseline_lumen_cache.query(rigid_rod_point_base)
    baseline_vessel_cache = build_vessel_geometry_cache(lumen_C_r_m, lumen_R_m, base_frame)

    rng = np.random.default_rng(seed)
    results = []
    for trial in range(n_transforms):
        R_test, t_test = _random_rigid_transform(rng)

        transformed_base_frame = BeamBaseFrame(
            p0_ur_m=R_test @ base_frame.p0_ur_m + t_test,
            R_r_to_base=R_test @ base_frame.R_r_to_base,
        )
        lumen_C_t = (R_test @ np.asarray(lumen_C_r_m, dtype=float).T).T + t_test[None, :]

        # _GEOMETRY_TEST_AXIAL_AXIS_R is a FIXED direction in the ORIGINAL
        # "R" frame (the beam's physical growth direction); under this
        # relabeling the SAME physical direction is R_test @ axis in the
        # new frame, not the untransformed constant -- using the
        # untransformed constant here was a real bug caught empirically
        # (this test failed with a ~0.05 max diff before the fix: the
        # rigid-rod query point silently pointed in a different physical
        # direction in the transformed frame).
        rigid_rod_point_base_t = insertion_m * transformed_base_frame.vector_to_base(R_test @ _GEOMETRY_TEST_AXIAL_AXIS_R)
        lumen_cache_t = LumenGeometryCache.from_robot_frame_arrays(lumen_C_t, lumen_R_m, transformed_base_frame)
        clearance_t, radius_t = lumen_cache_t.query(rigid_rod_point_base_t)
        vessel_cache_t = build_vessel_geometry_cache(lumen_C_t, lumen_R_m, transformed_base_frame)

        max_2feat_diff = max(abs(baseline_clearance - clearance_t), abs(baseline_radius - radius_t))
        max_points_diff = float(np.max(np.abs(baseline_vessel_cache.points_padded - vessel_cache_t.points_padded)))
        mask_matches = bool(np.array_equal(baseline_vessel_cache.mask_padded, vessel_cache_t.mask_padded))
        max_diff = max(max_2feat_diff, max_points_diff)

        results.append(
            CoordinateTestResult(
                name=f"rigid_world_relabeling_geometry_trial_{trial}",
                passed=bool(max_diff < atol and mask_matches),
                max_abs_feature_diff=max_diff,
                max_abs_jacobian_diff=float("nan"),
                details={
                    "R_test": R_test.tolist(), "t_test": t_test.tolist(),
                    "max_2feat_diff": max_2feat_diff, "max_full_geometry_points_diff": max_points_diff,
                    "mask_matches": mask_matches,
                },
            )
        )
    return results


__all__ = [
    "CoordinateTestResult",
    "test_rigid_world_relabeling",
    "test_rigid_world_relabeling_with_geometry",
    "test_distinct_beam_base_placement_requires_new_data",
]
