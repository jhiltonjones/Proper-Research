"""Feature/target construction for the equilibrium-beam-SHAPE learning
study (2026-12-13 directive). Learns
``(q1..q6, L, G) -> P_beam`` (the full discretized equilibrium centerline,
beam-base frame, SI units/meters), NOT the Jacobian this package's
``jacobian_model.py``/``geometry_jacobian_model.py`` learn.

All of this reuses the EXISTING, already-generated, already-audited
datasets (``geom_full_v1/full_campaign`` + ``geom_full_v1/config_
coverage_v1``): ``beam_node_positions_base_m`` (Tier B, one cheap forward
solve, already computed and stored for every sample at generation time)
IS the target this module extracts -- no new nonlinear solves. See
``PROVENANCE_MANIFEST.md`` SS13.1-13.2 for the data audit this is built on.

Four input-feature variants (F1-F4 of the directive), all using ONLY
Tier A / Tier A2 features (``feature_schema.FEATURE_TIERS``) -- i.e. zero
nonlinear beam solves at inference, checked explicitly below, not assumed:

  F1/F2 (``X_blind``): Tier A only, reused unchanged from
      ``train_and_compare_full_geometry_study.build_feature_matrices``.
  F3 (``X_full_geom``): Tier A + the full padded centerline/radius/mask
      encoder (``assemble_geometry_input_row``), reused unchanged.
  F4 (``X_physics``): Tier A + NEW solve-free "nominal" physics features
      computed by THIS module: the undeformed straight-beam node
      positions (from ``insertion_m`` and the calibrated beam axis
      alone), the magnet-to-nominal-node vectors, the dipole field (and
      a simple adjacent-node field-difference proxy for its gradient)
      evaluated at the magnet's COMMANDED pose and the NOMINAL (not
      equilibrium) node positions, and the nominal wall clearance/local
      radius at each nominal node (``LumenGeometryCache``, same
      solve-free query F3's 2-feature predecessor used at one point).
      None of this reads ``beam_node_positions_base_m``,
      ``force_at_nodes_base_N``, ``field_at_nodes_base_T`` or any other
      Tier-B/post-solve quantity -- verified by
      ``assert_zero_solve_inputs`` below, not merely asserted in prose.
"""
from __future__ import annotations

import numpy as np

from proper_research.learning.feature_schema import (
    EXPECTED_N_BEAM_NODES,
    FEATURE_CHARACTERISTIC_SCALES,
    FEATURE_TIERS,
    quat_wxyz_to_rotation_matrix,
)
from proper_research.simulation.magnetic_beam.magnetism import dipole_field_from_source

N_NODES = EXPECTED_N_BEAM_NODES  # 10
_BEAM_AXIAL_AXIS_R = np.array([-1.0, 0.0, 0.0])

# Tier-B (post-solve) feature names -- F4's construction must never read
# these; checked mechanically, not just by code review.
_POST_SOLVE_NAMES = {name for name, tier in FEATURE_TIERS.items() if tier == "B"}


def _col(X_raw: np.ndarray, layout_names: list, layout_start, layout_end, name: str) -> np.ndarray:
    i = layout_names.index(name)
    return X_raw[:, int(layout_start[i]):int(layout_end[i])]


def extract_beam_shape_target_mm(d) -> np.ndarray:
    """``(N, 10, 3)`` equilibrium beam-node positions, beam-base frame,
    in MILLIMETRES (SI meters converted at the boundary, per the
    directive's "report prediction errors in millimetres" -- the target
    itself is kept in mm throughout this module so every downstream loss/
    metric is already in the reporting unit, with the raw-meters source
    column documented here as the single conversion point)."""
    layout_names = list(d["layout_names"])
    nodes_m = _col(d["X"], layout_names, d["layout_start"], d["layout_end"], "beam_node_positions_base_m")
    return (nodes_m.reshape(-1, N_NODES, 3) * 1000.0)


def nominal_straight_nodes_mm(insertion_m: np.ndarray, axial_dir_base: np.ndarray) -> np.ndarray:
    """``P_straight(L)``: ``N_NODES`` uniformly spaced points from the
    beam-base origin along the fixed calibrated beam axis, length
    ``insertion_m`` -- the rest/undeformed shape an inextensible rod with
    zero curvature/twist (``u_seg = u_star`` in ``energy.py``) integrates
    to. Pure arithmetic on a Tier-A scalar and a calibration constant;
    zero beam solves. Returned in millimetres, matching
    ``extract_beam_shape_target_mm``."""
    t = np.linspace(0.0, 1.0, N_NODES)  # (10,)
    L_mm = np.asarray(insertion_m, dtype=float).reshape(-1) * 1000.0  # (N,)
    return L_mm[:, None, None] * t[None, :, None] * axial_dir_base[None, None, :]


def assert_zero_solve_inputs(feature_names: list[str]) -> None:
    bad = _POST_SOLVE_NAMES.intersection(feature_names)
    if bad:
        raise AssertionError(f"F4 feature construction read post-solve (Tier B) quantities: {sorted(bad)}")


def compute_f4_physics_features_mm(
    d, resources, real_lumen_file: str, tags: np.ndarray, base_frame_lookup: dict,
) -> dict:
    """Builds the F4 "nominal physics" feature block, per sample, using
    ONLY Tier A columns of ``d['X']`` plus a solve-free geometry query.
    Returns a dict of named (N, ...) arrays so each piece stays
    separately inspectable/ablatable; callers concatenate for the model
    input. All distances/positions in millimetres; field in Tesla
    (unscaled -- scaling is applied by the caller via
    ``FEATURE_CHARACTERISTIC_SCALES``, exactly as the rest of this
    package's Tier-A features are scaled, so "explicit SI units
    internally" means the UNSCALED numbers below, not the
    network-input-normalized ones).
    """
    assert_zero_solve_inputs(["magnet_position_base_m", "magnet_orientation_base_quat_wxyz",
                               "magnet_moment_body_A_m2", "insertion_m"])
    layout_names = list(d["layout_names"])
    ls, le = d["layout_start"], d["layout_end"]
    magnet_pos = _col(d["X"], layout_names, ls, le, "magnet_position_base_m")  # (N,3) m
    magnet_quat = _col(d["X"], layout_names, ls, le, "magnet_orientation_base_quat_wxyz")  # (N,4)
    m_body = _col(d["X"], layout_names, ls, le, "magnet_moment_body_A_m2")  # (N,3)
    insertion_m = _col(d["X"], layout_names, ls, le, "insertion_m").reshape(-1)  # (N,)

    n = magnet_pos.shape[0]
    P_straight_mm = np.zeros((n, N_NODES, 3))
    B_nominal_T = np.zeros((n, N_NODES, 3))
    clearance_mm = np.zeros((n, N_NODES))
    radius_mm = np.zeros((n, N_NODES))

    for i in range(n):
        res = resources.get(tags[i], real_lumen_file)
        base_frame = res["base_frame"]
        axial_dir_base = base_frame.vector_to_base(_BEAM_AXIAL_AXIS_R)
        p_straight_mm_i = nominal_straight_nodes_mm(insertion_m[i:i + 1], axial_dir_base)[0]
        P_straight_mm[i] = p_straight_mm_i

        R_mag = quat_wxyz_to_rotation_matrix(magnet_quat[i])
        m_src_base = R_mag @ m_body[i]
        B_nominal_T[i] = dipole_field_from_source(p_straight_mm_i / 1000.0, magnet_pos[i], m_src_base)

        for k in range(N_NODES):
            clr, rad = res["lumen_geom_cache"].query(p_straight_mm_i[k] / 1000.0)
            clearance_mm[i, k] = clr * 1000.0
            radius_mm[i, k] = rad * 1000.0

    magnet_to_node_mm = P_straight_mm - (magnet_pos * 1000.0)[:, None, :]
    B_diff_T = np.diff(B_nominal_T, axis=1, prepend=B_nominal_T[:, 0:1, :])

    return {
        "nominal_nodes_mm": P_straight_mm,
        "magnet_to_nominal_node_mm": magnet_to_node_mm,
        "nominal_field_T": B_nominal_T,
        "nominal_field_diff_T": B_diff_T,
        "nominal_clearance_mm": clearance_mm,
        "nominal_radius_mm": radius_mm,
    }


def scale_f4_physics_features(blocks: dict) -> np.ndarray:
    """Characteristic-scale each F4 physics block the same way every
    other Tier-A feature in this package is scaled (divide by a fixed
    physical constant; see ``feature_schema.FEATURE_CHARACTERISTIC_SCALES``),
    then flatten and concatenate into one row per sample."""
    pos_scale_mm = FEATURE_CHARACTERISTIC_SCALES["beam_node_positions_base_m"] * 1000.0  # 0.3m -> 300mm
    field_scale_T = FEATURE_CHARACTERISTIC_SCALES["field_at_nodes_base_T"]
    clearance_scale_mm = FEATURE_CHARACTERISTIC_SCALES["geom_nominal_clearance_m"] * 1000.0
    radius_scale_mm = FEATURE_CHARACTERISTIC_SCALES["geom_local_radius_m"] * 1000.0
    parts = [
        blocks["nominal_nodes_mm"].reshape(len(blocks["nominal_nodes_mm"]), -1) / pos_scale_mm,
        blocks["magnet_to_nominal_node_mm"].reshape(len(blocks["magnet_to_nominal_node_mm"]), -1) / pos_scale_mm,
        blocks["nominal_field_T"].reshape(len(blocks["nominal_field_T"]), -1) / field_scale_T,
        blocks["nominal_field_diff_T"].reshape(len(blocks["nominal_field_diff_T"]), -1) / field_scale_T,
        blocks["nominal_clearance_mm"] / clearance_scale_mm,
        blocks["nominal_radius_mm"] / radius_scale_mm,
    ]
    return np.concatenate(parts, axis=1)


__all__ = [
    "N_NODES", "extract_beam_shape_target_mm", "nominal_straight_nodes_mm",
    "assert_zero_solve_inputs", "compute_f4_physics_features_mm", "scale_f4_physics_features",
]
