"""Feature/target construction for the FREE-SPACE equilibrium forward-model
study (2026-12-13 Phase-2 directive): learns
``(r_src_base, m_src_base, insertion_m) -> P_beam`` with contact genuinely
disabled throughout -- reuses the existing, audited no-contact datasets
(``mpc_envelope_v1``, ``mpc_envelope_NEW4_v1``, ``dataset_xy_v1``) plus the
NEW direct-magnet-pose pilot/campaign (``free_space_direct_v1``) this
phase adds for deliberate coverage the robot-IK-derived sampling lacks
(see ``generate_free_space_direct_dataset.py``'s own docstring).

Minimal physical input (``build_minimal_input_mm``), established in step 2:
7-dim ``[r_src_base_mm(3), m_src_base_Am2(3), insertion_mm(1)]``. Confirmed
from the solver's own code (``problem.q_src`` is read only to recompute
``m_src`` on a changed pose, never used directly in the energy) and
empirically (a 75-degree rotation of the magnet about its own dipole axis
changed the solved shape by 4.5e-5 mm) that orientation matters ONLY
through the resulting world/base-frame dipole-moment VECTOR, not the full
3-DOF rotation -- a quaternion input would carry one redundant DOF.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    FEATURE_CHARACTERISTIC_SCALES,
    quat_wxyz_to_rotation_matrix,
)
from proper_research.learning.beam_shape_features import N_NODES, nominal_straight_nodes_mm
from proper_research.simulation.magnetic_beam.magnetism import dipole_field_from_source

_BEAM_AXIAL_AXIS_BASE_HINT = np.array([1.0, 0.0, 0.0])  # overwritten per-call by the real axial dir


def _col(X: np.ndarray, layout_names: list, ls, le, name: str) -> np.ndarray:
    i = layout_names.index(name)
    return X[:, int(ls[i]):int(le[i])]


def load_robot_reachable_pool(paths: list[Path]) -> dict:
    """Load and concatenate several ``dataset_generation.finalize_dataset``
    npz files (the existing 224-dim DEFAULT_INPUT_FEATURE_NAMES schema),
    refusing silently-mismatched layouts (same discipline as
    ``dataset_generation.merge_datasets``). Adds a ``source_file`` tag per
    row so provenance survives the merge."""
    datasets = [np.load(p, allow_pickle=True) for p in paths]
    ref = datasets[0]
    for d, p in zip(datasets[1:], paths[1:]):
        if not (
            np.array_equal(ref["layout_names"], d["layout_names"])
            and np.array_equal(ref["layout_start"], d["layout_start"])
            and np.array_equal(ref["layout_end"], d["layout_end"])
        ):
            raise ValueError(f"{p} has a different feature layout than {paths[0]}; refusing to merge.")
        if "disabled" not in set(np.unique(d["contact_mode"]).tolist()) or len(set(np.unique(d["contact_mode"]).tolist())) != 1:
            raise ValueError(f"{p} is not purely contact-disabled (contact_mode={np.unique(d['contact_mode'])}); refusing.")

    merged = {
        "X": np.concatenate([d["X"] for d in datasets], axis=0),
        "J": np.concatenate([d["J"] for d in datasets], axis=0),
        "trajectory_id": np.concatenate([d["trajectory_id"] for d in datasets], axis=0),
        "region": np.concatenate([d["region"] for d in datasets], axis=0),
        "chain_rule_relative_error": np.concatenate([d["chain_rule_relative_error"] for d in datasets], axis=0),
        "source_file": np.concatenate(
            [np.full(d["X"].shape[0], str(p)) for d, p in zip(datasets, paths)], axis=0
        ),
        "layout_names": ref["layout_names"],
        "layout_start": ref["layout_start"],
        "layout_end": ref["layout_end"],
    }
    return merged


def build_minimal_input_mm(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """From a merged robot-reachable pool (``load_robot_reachable_pool``'s
    output), returns ``(X_minimal, insertion_mm)``:
    ``X_minimal`` = ``[r_src_base_mm(3), m_src_base_Am2(3), insertion_mm(1)]``,
    shape (N, 7)."""
    layout_names = list(d["layout_names"])
    ls, le = d["layout_start"], d["layout_end"]
    magnet_pos_m = _col(d["X"], layout_names, ls, le, "magnet_position_base_m")
    magnet_quat = _col(d["X"], layout_names, ls, le, "magnet_orientation_base_quat_wxyz")
    m_body = _col(d["X"], layout_names, ls, le, "magnet_moment_body_A_m2")
    insertion_m = _col(d["X"], layout_names, ls, le, "insertion_m").reshape(-1)

    n = magnet_pos_m.shape[0]
    m_src_base = np.zeros((n, 3))
    for i in range(n):
        R_mag = quat_wxyz_to_rotation_matrix(magnet_quat[i])
        m_src_base[i] = R_mag @ m_body[i]

    insertion_mm = insertion_m * 1000.0
    X_minimal = np.concatenate(
        [magnet_pos_m * 1000.0, m_src_base, insertion_mm[:, None]], axis=1
    )
    return X_minimal, insertion_mm


def build_robot_cheap_input(d: dict) -> np.ndarray:
    """The existing Tier-A ``CHEAP_INPUT_FEATURE_NAMES`` (61-dim,
    geometry-blind robot-config representation), characteristic-scaled --
    Phase 2's "previous robot-configuration feature representation"
    comparison baseline, reused unchanged."""
    layout_names = list(d["layout_names"])
    ls, le = d["layout_start"], d["layout_end"]
    parts = []
    for name in CHEAP_INPUT_FEATURE_NAMES:
        col = _col(d["X"], layout_names, ls, le, name)
        scale = FEATURE_CHARACTERISTIC_SCALES.get(name, 1.0)
        parts.append(col / scale)
    return np.concatenate(parts, axis=1)


def build_target_mm(d: dict) -> np.ndarray:
    layout_names = list(d["layout_names"])
    ls, le = d["layout_start"], d["layout_end"]
    nodes_m = _col(d["X"], layout_names, ls, le, "beam_node_positions_base_m")
    return nodes_m.reshape(-1, N_NODES, 3) * 1000.0


def build_true_u_seg(d: dict) -> np.ndarray:
    """True segment strain (N, N_NODES-1, 3) -- used ONLY to calibrate
    M4's output scale constant (``M4StrainModel.u_scale``), never as a
    training loss target or model input (M4 is trained on position error
    alone, through the differentiable reconstruction)."""
    layout_names = list(d["layout_names"])
    ls, le = d["layout_start"], d["layout_end"]
    u = _col(d["X"], layout_names, ls, le, "segment_strain_u_seg")
    return u.reshape(-1, N_NODES - 1, 3)


def load_direct_records(paths: list[Path]) -> list[dict]:
    """Load the direct-magnet-pose JSON records
    (``generate_free_space_direct_dataset.py``'s own output), tagging each
    with its source batch name (main/extrap_close/extrap_far/
    extrap_insertion)."""
    all_records = []
    for p in paths:
        records = json.loads(Path(p).read_text())
        batch_name = Path(p).parent.name
        for r in records:
            r = dict(r)
            r["batch"] = batch_name
            all_records.append(r)
    return all_records


def build_minimal_input_from_direct_records(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns ``(X_minimal, insertion_mm, P_target_mm)`` for the direct
    (non-robot-reachable) pool. No robot-config features exist for these
    samples (no single robot joint config is "responsible" for an
    arbitrary magnet pose)."""
    n = len(records)
    X_minimal = np.zeros((n, 7))
    insertion_mm = np.zeros(n)
    P_target_mm = np.zeros((n, N_NODES, 3))
    for i, r in enumerate(records):
        magnet_pos_m = np.array(r["magnet_position_base_m"])
        magnet_quat = np.array(r["magnet_orientation_base_quat_wxyz"])
        m_body = np.array(r["magnet_moment_body_A_m2"])
        L_m = float(r["insertion_m"])
        R_mag = quat_wxyz_to_rotation_matrix(magnet_quat)
        m_src_base = R_mag @ m_body
        X_minimal[i] = np.concatenate([magnet_pos_m * 1000.0, m_src_base, [L_m * 1000.0]])
        insertion_mm[i] = L_m * 1000.0
        P_target_mm[i] = np.array(r["beam_node_positions_base_m"]).reshape(N_NODES, 3) * 1000.0
    return X_minimal, insertion_mm, P_target_mm


def build_true_u_seg_from_direct_records(records: list[dict]) -> np.ndarray:
    """Direct-record counterpart of ``build_true_u_seg`` (same calibration-
    only use)."""
    n = len(records)
    u = np.zeros((n, N_NODES - 1, 3))
    for i, r in enumerate(records):
        u[i] = np.array(r["segment_strain_u_seg"]).reshape(N_NODES - 1, 3)
    return u


def straight_baseline_mm(insertion_mm: np.ndarray, axial_dir_base: np.ndarray) -> np.ndarray:
    """Thin wrapper around ``beam_shape_features.nominal_straight_nodes_mm``
    taking insertion already in millimetres (this module's convention)."""
    return nominal_straight_nodes_mm(insertion_mm / 1000.0, axial_dir_base)


def build_physics_ablation_features_mm(
    X_minimal_mm: np.ndarray, axial_dir_base: np.ndarray,
) -> np.ndarray:
    """Step 6's "physics-derived input features" ablation block, computed
    ONLY from (r_src_base, m_src_base, insertion) -- i.e. derivable from
    ``X_minimal_mm`` alone plus the fixed calibration axis, zero nonlinear
    equilibrium solves (no vessel exists in free space, so this is simpler
    than Phase 1's F4 geometry-aware block -- no lumen query):

      relative_magnet_distance_mm (1): ||r_src - nominal_tip||
      magnet_moment_direction (3): unit vector of m_src_base
      nominal_field_at_nodes_T (30): dipole field at the NOMINAL
          (undeformed straight-beam) node positions
      nominal_field_gradient_proxy_T (30): adjacent-node field difference
      nominal_torque_magnitude_proxy (10): |axial_dir x B_nominal| per
          node -- a DIRECTION-ONLY torque-density proxy (the beam's
          material moment-per-length constant is not needed for this
          proxy to carry the geometrically-relevant signal)
      wire_len_mm, tip_len_mm (2): ``effective_lengths(insertion_m)`` --
          "insertion-dependent mechanical scaling" (the bimaterial
          wire/tip stiffness split is a function of insertion alone)

    Returns an (N, 76) array, concatenated in the order above. Never reads
    an equilibrium-derived (post-solve) quantity -- verified structurally:
    every input here is one of ``X_minimal_mm``'s own 7 columns or the
    fixed calibration axis.
    """
    from proper_research.simulation.magnetic_beam.kinematics import effective_lengths

    r_src_mm = X_minimal_mm[:, 0:3]
    m_src = X_minimal_mm[:, 3:6]
    insertion_mm = X_minimal_mm[:, 6]
    n = X_minimal_mm.shape[0]

    nominal_nodes_mm = nominal_straight_nodes_mm(insertion_mm / 1000.0, axial_dir_base)  # (N, 10, 3)
    nominal_tip_mm = nominal_nodes_mm[:, -1, :]
    relative_dist_mm = np.linalg.norm(r_src_mm - nominal_tip_mm, axis=1, keepdims=True)

    m_norm = np.linalg.norm(m_src, axis=1, keepdims=True) + 1e-12
    moment_dir = m_src / m_norm

    B_nominal_T = np.zeros((n, N_NODES, 3))
    for i in range(n):
        B_nominal_T[i] = dipole_field_from_source(
            nominal_nodes_mm[i] / 1000.0, r_src_mm[i] / 1000.0, m_src[i],
        )
    B_diff_T = np.diff(B_nominal_T, axis=1, prepend=B_nominal_T[:, 0:1, :])
    torque_proxy = np.linalg.norm(np.cross(axial_dir_base[None, None, :], B_nominal_T), axis=2)  # (N, 10)

    wire_len_mm = np.zeros(n)
    tip_len_mm = np.zeros(n)
    for i in range(n):
        L_model, wire_len, tip_len = effective_lengths(insertion_mm[i] / 1000.0)
        wire_len_mm[i] = wire_len * 1000.0
        tip_len_mm[i] = tip_len * 1000.0

    return np.concatenate(
        [
            relative_dist_mm, moment_dir,
            B_nominal_T.reshape(n, -1), B_diff_T.reshape(n, -1), torque_proxy,
            wire_len_mm[:, None], tip_len_mm[:, None],
        ],
        axis=1,
    )


__all__ = [
    "load_robot_reachable_pool", "build_minimal_input_mm", "build_robot_cheap_input",
    "build_target_mm", "build_true_u_seg", "load_direct_records", "build_minimal_input_from_direct_records",
    "build_true_u_seg_from_direct_records", "straight_baseline_mm", "build_physics_ablation_features_mm",
]
