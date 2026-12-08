"""Documented, versioned feature schema for the Jacobian-learning target.

Learning target
----------------
``J_tip = model.predict(features)``, shape ``(3, 7)``, columns
``[q1, q2, q3, q4, q5, q6, insertion_length]``. The derivative is the
change in the EQUILIBRIUM tip position caused by changing these seven
actuator coordinates -- i.e. exactly
``JointSpaceBeamMPCAdapter.continuous_output_jacobian(state)`` from
``proper_research/simulation/simulations/joint_space_beam_mpc_adapter.py``,
which composes the beam's implicit-function-theorem sensitivity
(``MagneticBeamForwardModelOptimized.jacobian_tip_actuation_tangent``,
itself built on ``sensitivity_optimized.implicit_tip_jacobian``) with the
UR robot's geometric Jacobian
(``ur_magnet_ik_jacobian_validation.geometric_jacobian``) via
``J_tip = J_beam[:3, :] @ blockdiag(J_robot, 1)``. This module does not
reimplement that chain; it only extracts documented, physically meaningful
*input features* around a state already solved with it, and tags each
feature by where it would come from on the real system.

Frame convention
-----------------
All vector features are expressed in the BEAM-BASE frame, defined by
``model.base.p0_ur`` (origin, in the UR/robot-base "R" frame) and
``model.base.q0_ur`` (orientation quaternion, wxyz, R-frame -> beam-base
frame). ``MagneticBeamForwardModelOptimized`` itself works and reports
positions (``SolveResult.p``, ``SolveResult.tip``) directly in the R
frame, so every position feature here is explicitly re-expressed as
``R(q0_ur)^T @ (v_R - p0_ur)`` and every free vector (not translated,
e.g. a field or gravity direction) as ``R(q0_ur)^T @ v_R``. This is what
makes the coordinate-independence tests in ``coordinate_tests.py``
testable: apply the SAME rigid transform to every world/R-frame quantity
(including gravity, when enabled) before this re-expression step, and the
beam-base-frame features -- and therefore the learned model's
predictions -- must be identical.

Gravity: the experiment config this package resolves via
``experiment_provenance.resolve_experiment`` has
``plant_model.gravity_force_density is None`` (gravity disabled, the
unmodified existing default). ``gravity_in_beam_frame`` is therefore the
zero vector for every sample in the datasets this package generates. The
field is kept in the schema (rather than omitted) so a future dataset
built with ``use_gravity=True`` only needs to change how this one value
is populated, not the schema.

Feature tiers (hardware-deployability provenance)
--------------------------------------------------
Tier A -- HARDWARE_DIRECT
    Computable from the commanded actuator state alone via exact robot
    kinematics (DH forward kinematics / geometric Jacobian). No beam
    solve required. This is what a real controller always has, even with
    no beam model running at all.
Tier B -- MODEL_ESTIMATED_CHEAP
    Requires one *forward* equilibrium solve of the beam model
    (``model.solve(p7)``, ~0.05-0.1s on this machine, see
    ``dataset_generation.PROFILED_TIMINGS``) but NOT the expensive
    implicit-Jacobian solve (~0.23s, roughly 3-4x the forward solve) that
    this learned model is meant to approximate. Using these as model
    inputs is a deliberate design choice: a controller that is already
    running the cheap forward solve (as the existing MPC/inverse
    controllers do, every step, for the plant output itself) gets these
    features for free, and the learned Jacobian model's value proposition
    is replacing only the expensive sensitivity solve, not the forward
    solve.
Tier C -- SIMULATOR_ONLY_DIAGNOSTIC
    Optimizer/solver internals (iteration counts, timing, cache-hit
    bookkeeping, raw energy-term breakdown). Kept in the per-sample
    dataset record for provenance/QA/filtering (e.g. dropping
    non-converged samples, stratifying evaluation by contact mode) but
    NEVER passed as a model input feature.

A model input feature vector is Tier A + Tier B only (see
``DEFAULT_INPUT_FEATURE_NAMES`` and ``assemble_input_vector``). Tier C
names are prefixed ``diag_`` throughout and are mechanically excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from proper_research.simulation.magnetic_beam.contact import LumenQuery
from proper_research.simulation.magnetic_beam.magnetism import (
    dipole_field_from_source,
)

FEATURE_SCHEMA_VERSION = "v1"

# Number of beam nodes the current experiment config uses
# (``BeamModelConfig.N_nodes`` in model_factory.py). Distributed
# per-node features (strain, contact gap, force) are fixed-size arrays of
# this length (or length-1 for segment quantities). This is recorded, not
# hardcoded blindly: dataset_generation.py asserts it against the live
# model at generation time and refuses to proceed silently if it ever
# changes between the schema and the resolved experiment.
EXPECTED_N_BEAM_NODES = 10
EXPECTED_N_BEAM_SEGMENTS = EXPECTED_N_BEAM_NODES - 1

# The beam's own axial/growth direction in the robot-base ("R") frame --
# i.e. the direction insertion_m grows along from the beam-base origin,
# independent of the robot joints (which move the external magnet, not
# the insertion mechanism). Same constant as
# ``plan_shape_path._bend_axes_R``'s ``u`` and
# ``build_synthetic_bend_lumen.BEAM_AXIAL_AXIS_R`` -- inlined here (not
# imported from either, both of which are planning/script modules, to
# avoid a backwards dependency from this core feature-schema module).
_BEAM_AXIAL_AXIS_R = np.array([-1.0, 0.0, 0.0])


def quat_wxyz_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """wxyz quaternion -> 3x3 rotation matrix (R-frame -> beam-base frame)."""
    q = np.asarray(q, dtype=float).reshape(4)
    q = q / (np.linalg.norm(q) + 1e-15)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


@dataclass
class BeamBaseFrame:
    """Rigid transform from the robot-base ("R") frame to the beam-base frame."""

    p0_ur_m: np.ndarray
    R_r_to_base: np.ndarray

    @classmethod
    def from_model(cls, model: Any) -> "BeamBaseFrame":
        return cls(
            p0_ur_m=np.asarray(model.base.p0_ur, dtype=float).copy(),
            R_r_to_base=quat_wxyz_to_rotation_matrix(model.base.q0_ur),
        )

    def point_to_base(self, v_r_m: np.ndarray) -> np.ndarray:
        v_r_m = np.asarray(v_r_m, dtype=float).reshape(3)
        return self.R_r_to_base.T @ (v_r_m - self.p0_ur_m)

    def points_to_base(self, v_r_m: np.ndarray) -> np.ndarray:
        """Same as ``point_to_base`` but for an (M, 3) array of points."""
        v_r_m = np.asarray(v_r_m, dtype=float).reshape(-1, 3)
        return (v_r_m - self.p0_ur_m[None, :]) @ self.R_r_to_base

    def vector_to_base(self, v_r: np.ndarray) -> np.ndarray:
        v_r = np.asarray(v_r, dtype=float).reshape(3)
        return self.R_r_to_base.T @ v_r

    def vectors_to_base(self, v_r: np.ndarray) -> np.ndarray:
        v_r = np.asarray(v_r, dtype=float).reshape(-1, 3)
        return v_r @ self.R_r_to_base

    def rotation_to_base(self, R_r: np.ndarray) -> np.ndarray:
        """Re-express a FRAME ORIENTATION (basis change, e.g. the magnet's
        orientation) given in R-frame coordinates, in beam-base-frame
        coordinates: ``v_r = R_r @ v_frame`` becomes
        ``v_base = rotation_to_base(R_r) @ v_frame`` via
        ``v_base = R_r_to_base.T @ v_r = R_r_to_base.T @ R_r @ v_frame``.

        This is LEFT-multiplication only -- NOT the conjugation
        ``R_r_to_base.T @ R_r @ R_r_to_base`` that would be appropriate for
        re-expressing a tensor/endomorphism (something that maps
        R-frame vectors to R-frame vectors). ``R_r`` here is a basis
        change (magnet-frame -> R-frame), not an endomorphism; using
        conjugation here was a real bug, caught by
        ``coordinate_tests.test_rigid_world_relabeling`` (a spurious
        O(1) feature jump under a pure relabeling that left the physical
        orientation unchanged).
        """
        return self.R_r_to_base.T @ np.asarray(R_r, dtype=float)


class LumenGeometryCache:
    """A per-geometry, solve-free lumen descriptor, cached ONCE in the
    BEAM-BASE frame and queried cheaply per sample.

    Added 2026-12-07 (explicit user directive) to fix the ambiguity
    documented in ``PROVENANCE_MANIFEST.md`` SS10.2: the original cheap
    (Tier A) input set is a pure function of robot kinematics and cannot
    distinguish which vessel geometry a sample came from, even though
    the TRUE Jacobian differs by 100%+ across geometries at matched
    ``(q, L)``. This wraps ``LumenQuery`` (``contact.py``'s own
    nearest-centreline-point/radius query -- pure geometry, no beam
    solve, same primitive ``contact_barrier_energy_and_force_fast``
    itself uses) over the vessel's centreline/radius arrays, ROTATED
    INTO THE BEAM-BASE FRAME ONCE at construction (not per sample), so
    per-sample queries are a single cheap nearest-point lookup.

    This is deliberately a RIGID, straight-line-from-the-magnet proxy,
    not the beam's actual (solved) shape: it answers "how close is the
    wall to the magnet's own commanded FK position," which requires
    only the magnet's FK pose (``magnet_position_base_m``, already a
    Tier-A feature) -- NEVER the beam's equilibrium shape. Zero beam
    solves in construction (one one-time frame rotation of already-known
    centreline points) or in per-sample querying (a KD-tree nearest-point
    lookup).
    """

    def __init__(self, query: LumenQuery):
        self._query = query

    @classmethod
    def from_robot_frame_arrays(
        cls, lumen_C_r_m: np.ndarray, lumen_R_m: np.ndarray, base_frame: "BeamBaseFrame"
    ) -> "LumenGeometryCache":
        C_base = base_frame.points_to_base(np.asarray(lumen_C_r_m, dtype=float))
        return cls(LumenQuery(C_base, np.asarray(lumen_R_m, dtype=float)))

    def query(self, point_base_m: np.ndarray) -> tuple[float, float]:
        """Returns ``(nominal_clearance_m, local_radius_m)`` at the
        nearest centreline point to ``point_base_m`` (beam-base frame).
        ``nominal_clearance_m = local_radius_m - distance_to_centreline``;
        negative means the rigid straight-line proxy point already sits
        past the wall at this magnet pose (a meaningful near-wall signal
        on its own, not an error)."""
        delta, Rloc, _q = self._query.closest(np.asarray(point_base_m, dtype=float).reshape(3))
        return float(Rloc - delta), float(Rloc)


# Tier tag for every feature name this module can produce. Used by
# ``assemble_input_vector`` to mechanically enforce the A/B/C split rather
# than relying on a human to remember which names are safe.
FEATURE_TIERS: dict[str, str] = {
    # Tier A -- exact robot kinematics, zero beam solves.
    "q_joint_rad": "A",
    "insertion_m": "A",
    "magnet_position_base_m": "A",
    "magnet_orientation_base_quat_wxyz": "A",
    "robot_jacobian_flat": "A",
    "robot_jacobian_manipulability": "A",
    "robot_jacobian_cond": "A",
    "gravity_in_beam_frame": "A",
    # Tier B -- one cheap forward equilibrium solve.
    "tip_position_base_m": "B",
    "tip_to_magnet_vector_base_m": "B",
    "magnet_to_base_origin_vector_base_m": "A",  # = -magnet_pos_base, pure FK, no solve
    "beam_node_positions_base_m": "B",
    "segment_strain_u_seg": "B",
    "field_at_tip_base_T": "B",
    "field_at_nodes_base_T": "B",
    "force_at_nodes_base_N": "B",
    "contact_gap_nodes_m": "B",
    "contact_weight_nodes": "B",
    "contact_indicator_nodes": "B",
    "contact_gap_min_m": "B",
    "energy_terms": "B",
    "magnet_moment_body_A_m2": "A",  # model.m_body: a fixed material constant, no solve
    # Tier A2 -- zero beam solves (pure geometry query against a cached,
    # beam-base-frame lumen centreline/radius array; see
    # ``LumenGeometryCache``), but requires a per-geometry cache that
    # Tier A's original features do not need. Kept a SEPARATE tier (not
    # folded into "A") so ``CHEAP_INPUT_FEATURE_NAMES`` -- and every
    # checkpoint already trained against its original 61-dim layout --
    # is unaffected; see ``GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES``
    # below for the tuple that includes these.
    "geom_nominal_clearance_m": "A2",
    "geom_local_radius_m": "A2",
    # Tier C -- simulator/optimizer-only diagnostics (never a model input).
    "diag_contact_mode": "C",
    "diag_success": "C",
    "diag_optimizer_success": "C",
    "diag_solve_path": "C",
    "diag_nit": "C",
    "diag_total_wall_s": "C",
    "diag_cache_hit": "C",
    "diag_chain_rule_relative_error": "C",
}

# Tier A + Tier B, in a fixed order, forms the default model input vector.
# Tier C (``diag_*``) is for dataset QA/stratification only.
DEFAULT_INPUT_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name, tier in FEATURE_TIERS.items() if tier in ("A", "B")
)

# Tier A only: computable from the commanded actuator state via exact
# robot kinematics alone -- NO nonlinear beam equilibrium solve. This is
# the "cheap-input" feature set: what a deployed surrogate Jacobian model
# could evaluate on every MPC horizon step without ever calling
# ``model.solve()``. (Audited 2026-12-03: two features --
# ``magnet_to_base_origin_vector_base_m`` and ``magnet_moment_body_A_m2``
# -- were originally mistagged "B" despite needing no solve; both are
# pure functions of robot kinematics / a fixed material constant and are
# now correctly "A".)
CHEAP_INPUT_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name, tier in FEATURE_TIERS.items() if tier == "A"
)

# Tier B: requires exactly one forward equilibrium solve (``model.solve``,
# ~0.07s on this machine) -- NOT the full implicit-Jacobian solve
# (~0.23s) a learned model replaces, but not free either. Audit list for
# "every feature requiring a nonlinear beam solve."
BEAM_SOLVE_INPUT_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name, tier in FEATURE_TIERS.items() if tier == "B"
)

# Tier A2 only: the new, solve-free geometry descriptor features (see
# ``LumenGeometryCache``), added 2026-12-07 to resolve the geometry-input
# ambiguity in SS10.2 of ``PROVENANCE_MANIFEST.md``.
GEOMETRY_INPUT_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name, tier in FEATURE_TIERS.items() if tier == "A2"
)

# Tier A + Tier A2: the geometry-CONDITIONED cheap-input feature set.
# Still zero beam solves end to end, but additionally requires a
# ``LumenGeometryCache`` built for the sample's own geometry. Deliberately
# NOT substituted into ``CHEAP_INPUT_FEATURE_NAMES`` itself -- every
# checkpoint trained against the original (geometry-blind) 61-dim layout
# must stay loadable unchanged; use this new tuple only for newly
# trained geometry-conditioned models.
GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES: tuple[str, ...] = (
    CHEAP_INPUT_FEATURE_NAMES + GEOMETRY_INPUT_FEATURE_NAMES
)


def extract_features(
    *,
    state7: np.ndarray,
    model: Any,
    adapter: Any,
    solve_result: Any,
    base_frame: BeamBaseFrame,
    source_moment_body_A_m2: np.ndarray,
    lumen_geometry_cache: "LumenGeometryCache | None" = None,
) -> dict[str, Any]:
    """Extract one documented feature dict for a single solved configuration.

    Parameters
    ----------
    state7
        ``[q1..q6, insertion_m]``, the actuator state the sample was
        solved at.
    model
        The ``MagneticBeamForwardModelOptimized`` instance already solved
        at ``state7`` (``solve_result`` must come from the SAME solve, so
        the forward quantities and the Jacobian are evaluated at the same
        equilibrium -- see ``continuous_output_jacobian``'s own docstring
        on why the cache is preserved around the Jacobian call).
    adapter
        The ``JointSpaceBeamMPCAdapter`` wrapping ``model`` for this
        plant/jacobian variant.
    solve_result
        ``SolveResult`` from ``model.solve(state7, ...)``.
    base_frame
        Precomputed ``BeamBaseFrame`` for ``model`` (constant across
        samples for a fixed experiment config; pass it in rather than
        rebuilding it per-sample).
    source_moment_body_A_m2
        ``model.m_body`` -- the source magnet's dipole moment in its own
        body frame (A m^2). Constant for a fixed experiment config;
        passed explicitly so a future config sweep over magnet strength
        is a one-line change here, not a hidden global.
    lumen_geometry_cache
        Optional ``LumenGeometryCache`` for this sample's own geometry
        (built ONCE per geometry, not per sample -- see that class's
        docstring). When ``None`` (the default, preserving every
        existing caller's behavior unchanged), ``geom_nominal_clearance_m``
        and ``geom_local_radius_m`` are sentineled to ``0.0``, matching
        the existing contact-disabled sentinel convention below.
    """
    state7 = np.asarray(state7, dtype=float).reshape(7)
    q6 = state7[:6]
    insertion_m = float(state7[6])

    T_R_M = adapter.magnet_transform(state7)
    magnet_pos_r = T_R_M[:3, 3]
    magnet_rot_r = T_R_M[:3, :3]
    J_M = adapter.magnet_geometric_jacobian(state7)
    # J_M's rows are [world-R linear velocity (3); world-R angular velocity
    # (3)] per joint column -- free vectors, not points. Re-express both
    # 3-row blocks in the beam-base frame (rotation only) so this feature
    # is consistent with every other vector feature below, and so the
    # coordinate-independence test in coordinate_tests.py is meaningful
    # for it too.
    J_M_base = np.vstack(
        [base_frame.R_r_to_base.T @ J_M[:3, :], base_frame.R_r_to_base.T @ J_M[3:, :]]
    )

    magnet_pos_base = base_frame.point_to_base(magnet_pos_r)
    magnet_rot_base = base_frame.rotation_to_base(magnet_rot_r)
    magnet_orientation_base_quat = _rotation_matrix_to_canonical_quat(magnet_rot_base)

    tip_r = np.asarray(solve_result.tip, dtype=float).reshape(3)
    tip_base = base_frame.point_to_base(tip_r)

    nodes_r = np.asarray(solve_result.p, dtype=float)  # (3, N)
    nodes_base = base_frame.points_to_base(nodes_r.T)  # (N, 3)

    u_seg = (
        np.asarray(solve_result.u_seg, dtype=float)
        if solve_result.u_seg is not None
        else np.zeros((EXPECTED_N_BEAM_SEGMENTS, 3))
    )

    # Magnetic field at the tip and at every beam node, from the point-dipole
    # source. This reuses the same analytic primitive
    # (magnetism.dipole_field_from_source) the solver's own energy term is
    # built on, rather than re-deriving field physics ad hoc.
    m_src_world = magnet_rot_r @ np.asarray(source_moment_body_A_m2, dtype=float)
    field_pts_r = np.vstack([tip_r.reshape(1, 3), nodes_r.T])
    B_r = dipole_field_from_source(field_pts_r, magnet_pos_r, m_src_world)
    B_base = base_frame.vectors_to_base(B_r)
    field_at_tip_base = B_base[0]
    field_at_nodes_base = B_base[1:]

    # ``model.contact_cfg.enabled`` is the real, model-level contact switch
    # ("no_contact" experiment configs disable it entirely). When disabled,
    # ``parts`` has NO gap/contact/force-node entries at all, and
    # ``gap_min`` comes back as a bare NaN (confirmed on a live solve) --
    # NOT a small/zero gap. Propagating that NaN into a feature would
    # silently poison every downstream computation (loss, gradients). Every
    # contact-derived feature is therefore explicitly zeroed/sentineled
    # here when contact is disabled, rather than relying on ``dict.get``'s
    # fallback (which only covers a MISSING key, not a present-but-NaN
    # one).
    contact_enabled = bool(getattr(model, "contact_cfg", None) and model.contact_cfg.enabled)
    parts = solve_result.info.get("parts", {}) if isinstance(solve_result.info, dict) else {}
    if contact_enabled:
        gap_nodes = np.asarray(parts.get("gap_nodes", np.zeros(EXPECTED_N_BEAM_NODES)), dtype=float)
        contact_weights = np.asarray(
            parts.get("contact_weights", np.zeros(EXPECTED_N_BEAM_NODES)), dtype=float
        )
        c_nodes = np.asarray(parts.get("C_nodes", np.zeros(EXPECTED_N_BEAM_NODES)), dtype=float)
        gap_min_raw = parts.get("gap_min", np.min(gap_nodes) if gap_nodes.size else 0.0)
        gap_min = float(gap_min_raw) if np.isfinite(gap_min_raw) else 0.0
        F_nodes_r = np.asarray(
            parts.get("F_nodes", np.zeros((3, EXPECTED_N_BEAM_NODES))), dtype=float
        )  # (3, N)
    else:
        gap_nodes = np.zeros(EXPECTED_N_BEAM_NODES)
        contact_weights = np.zeros(EXPECTED_N_BEAM_NODES)
        c_nodes = np.zeros(EXPECTED_N_BEAM_NODES)
        gap_min = 0.0
        F_nodes_r = np.zeros((3, EXPECTED_N_BEAM_NODES))
    F_nodes_base = base_frame.vectors_to_base(F_nodes_r.T)  # (N, 3)

    energy_terms = np.array(
        [
            float(parts.get("W_el", 0.0)),
            float(parts.get("W_b", 0.0)),
            float(parts.get("W_t", 0.0)),
            float(parts.get("W_m", 0.0)),
            float(parts.get("W_g", 0.0)),
            float(parts.get("W_cf", 0.0)),
        ],
        dtype=float,
    )

    gravity_r = (
        np.asarray(model.gravity_force_density, dtype=float).reshape(3)
        if isinstance(model.gravity_force_density, np.ndarray)
        else np.zeros(3)
    )
    gravity_base = base_frame.vector_to_base(gravity_r)

    singular_values = np.linalg.svd(J_M, compute_uv=False)
    manipulability = float(np.prod(singular_values[:3])) if singular_values.size >= 3 else 0.0
    cond = float(singular_values[0] / max(singular_values[-1], 1e-12))

    # Solve-free geometry descriptor (Tier A2, see LumenGeometryCache).
    # NOT queried at the magnet's FK position: the magnet is an EXTERNAL
    # actuator that steers the beam magnetically and sits well outside the
    # vessel (confirmed empirically -- querying at magnet_pos_base gives
    # clearances of -14cm to -72cm, i.e. meters from any lumen wall, not a
    # near-contact signal at all). The physically meaningful solve-free
    # proxy is the RIGID-ROD insertion point: the beam grows straight
    # along its own fixed axial direction from the beam-base origin as
    # ``insertion_m`` increases (confirmed against
    # ``plan_shape_path._bend_axes_R``'s own ``u = [-1, 0, 0]`` "beam
    # axial / growth direction" in the robot frame, and
    # ``build_synthetic_bend_lumen.BEAM_AXIAL_AXIS_R``, the same
    # constant). In the beam-base frame this reduces to
    # ``insertion_m * base_frame.vector_to_base(BEAM_AXIAL_AXIS_R)``
    # (the beam-base ORIGIN is ``model.base.p0_ur``, the same point
    # ``BeamBaseFrame`` is built from, so the translation cancels) --
    # a pure function of the commanded insertion length and two FIXED
    # constants, no beam solve, no dependence on joint angles (the robot
    # joints move the external magnet, not the insertion mechanism).
    if lumen_geometry_cache is not None:
        rigid_rod_point_base = insertion_m * base_frame.vector_to_base(_BEAM_AXIAL_AXIS_R)
        geom_nominal_clearance_m, geom_local_radius_m = lumen_geometry_cache.query(rigid_rod_point_base)
    else:
        geom_nominal_clearance_m, geom_local_radius_m = 0.0, 0.0

    info = solve_result.info if isinstance(solve_result.info, dict) else {}

    return {
        "q_joint_rad": q6.copy(),
        "insertion_m": insertion_m,
        "magnet_position_base_m": magnet_pos_base,
        "magnet_orientation_base_quat_wxyz": magnet_orientation_base_quat,
        "robot_jacobian_flat": J_M_base.reshape(-1).copy(),
        "robot_jacobian_manipulability": manipulability,
        "robot_jacobian_cond": cond,
        "gravity_in_beam_frame": gravity_base,
        "tip_position_base_m": tip_base,
        "tip_to_magnet_vector_base_m": magnet_pos_base - tip_base,
        "magnet_to_base_origin_vector_base_m": -magnet_pos_base,
        "beam_node_positions_base_m": nodes_base.reshape(-1),
        "segment_strain_u_seg": u_seg.reshape(-1),
        "field_at_tip_base_T": field_at_tip_base,
        "field_at_nodes_base_T": field_at_nodes_base.reshape(-1),
        "force_at_nodes_base_N": F_nodes_base.reshape(-1),
        "contact_gap_nodes_m": gap_nodes,
        "contact_weight_nodes": contact_weights,
        "contact_indicator_nodes": c_nodes,
        "contact_gap_min_m": gap_min,
        "energy_terms": energy_terms,
        "magnet_moment_body_A_m2": np.asarray(source_moment_body_A_m2, dtype=float).copy(),
        "geom_nominal_clearance_m": geom_nominal_clearance_m,
        "geom_local_radius_m": geom_local_radius_m,
        # NOTE: ``info["result_detail"]`` is NOT a contact-state flag --
        # it is the solver's own diagnostic-verbosity knob ("none"/
        # "contact"/"full"; see solver_optimized.py), always "contact" by
        # default regardless of whether the beam is actually touching
        # anything. The genuine contact-state diagnostic is derived here
        # from ``model.contact_cfg.enabled`` (static per experiment
        # config) and, when enabled, ``gap_min`` (<=0 means penetrating /
        # touching).
        "diag_contact_mode": (
            "disabled" if not contact_enabled else ("touching" if gap_min <= 0.0 else "free")
        ),
        "diag_success": bool(info.get("success", False)),
        "diag_optimizer_success": bool(info.get("optimizer_success", False)),
        "diag_solve_path": str(info.get("solve_path", "")),
        "diag_nit": int(info.get("nit", -1)),
        "diag_total_wall_s": float(info.get("total_wall_s", info.get("forward_wall_s", 0.0))),
        "diag_cache_hit": bool(info.get("cache_hit", False)),
        "diag_chain_rule_relative_error": float("nan"),  # filled in by dataset_generation
    }


def _rotation_matrix_to_canonical_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z), sign-canonicalized.

    Uses ``scipy.spatial.transform.Rotation`` (Shepperd's method
    internally), which is numerically stable everywhere -- unlike a
    rotation-VECTOR (axis-angle) extraction, which is ill-conditioned
    near a rotation angle of pi (the axis becomes extracted from a
    near-zero antisymmetric part). This experiment's magnet orientation
    sits close to that singularity (the beam-base frame itself is a
    ~180 deg rotation about X relative to the robot base -- see
    ``experiment_provenance``'s recorded ``q0_ur``), which is exactly
    what the coordinate-independence test in ``coordinate_tests.py``
    caught: a rotation-vector feature intermittently jumped by O(1) rad
    under a relabeling that left the physical orientation unchanged.
    Quaternions have no such singularity; their only ambiguity is the
    global sign (q and -q represent the same rotation), fixed here by
    requiring w >= 0.
    """
    from scipy.spatial.transform import Rotation as _Rot

    x, y, z, w = _Rot.from_matrix(R).as_quat()
    q = np.array([w, x, y, z], dtype=float)
    # Canonicalize by the LARGEST-magnitude component, not just w: this
    # experiment's beam-base frame is itself a near-180deg rotation (w
    # near 0), where a "require w >= 0" rule would be its own small
    # sign-flip instability. The largest-magnitude component is always
    # bounded away from 0 (>= 0.5 for a unit quaternion), so this rule is
    # stable everywhere.
    dominant = int(np.argmax(np.abs(q)))
    if q[dominant] < 0.0:
        q = -q
    return q


def assemble_input_vector(
    features: dict[str, Any], names: tuple[str, ...] = DEFAULT_INPUT_FEATURE_NAMES
) -> np.ndarray:
    """Flatten the Tier A/B subset of ``features`` into one input vector.

    Raises if asked for a Tier C (``diag_*``) name, so a future caller
    cannot accidentally leak a simulator-only diagnostic into a model
    input by editing the name list without reading this module.
    """
    chunks = []
    for name in names:
        if FEATURE_TIERS.get(name) == "C":
            raise ValueError(
                f"'{name}' is a Tier C simulator-only diagnostic and must "
                "not be used as a model input feature."
            )
        value = features[name]
        arr = np.atleast_1d(np.asarray(value, dtype=float))
        chunks.append(arr)
    return np.concatenate(chunks)


def feature_vector_layout_from_example(
    features: dict[str, Any], names: tuple[str, ...] = DEFAULT_INPUT_FEATURE_NAMES
) -> list[tuple[str, int, int]]:
    layout = []
    offset = 0
    for name in names:
        size = int(np.atleast_1d(np.asarray(features[name], dtype=float)).size)
        layout.append((name, offset, offset + size))
        offset += size
    return layout


# ---------------------------------------------------------------------------
# Normalization / Jacobian scaling (step 4: "Normalize joint angles,
# insertion, positions, and derivative targets consistently. Document the
# corresponding Jacobian scaling.")
# ---------------------------------------------------------------------------
#
# Deliberately NOT data-driven (no mean/std fit to the training set): every
# scale below is a documented, physically motivated characteristic constant
# for this experiment config, fixed before any data is generated. This
# avoids silently baking a particular dataset's sample distribution into
# the model's units, and keeps the scaling reusable for an expanded/future
# dataset with a different empirical distribution over the same physical
# ranges.
#
# Per-feature characteristic scale (one scalar per feature name, applied to
# every component of that feature's block): x_normalized = x_raw / scale.
FEATURE_CHARACTERISTIC_SCALES: dict[str, float] = {
    "q_joint_rad": 1.0,  # rad; joint range is the full +/-2*pi wrap
    "insertion_m": 0.05,  # m; robot_cfg.insertion_max_m
    "magnet_position_base_m": 0.3,  # m; magnet sits ~0.28 m from the beam base
    "magnet_orientation_base_quat_wxyz": 1.0,  # unit quaternion, already O(1)
    "robot_jacobian_flat": 1.0,  # already O(1) mix of m/rad and unit axes
    "robot_jacobian_manipulability": 10.0,
    "robot_jacobian_cond": 10.0,
    "gravity_in_beam_frame": 9.81,  # m/s^2 (zero in this experiment config)
    "tip_position_base_m": 0.3,
    "tip_to_magnet_vector_base_m": 0.3,
    "magnet_to_base_origin_vector_base_m": 0.3,
    "beam_node_positions_base_m": 0.3,
    "segment_strain_u_seg": 0.05,  # curvature-like units, O(1e-2) observed
    "field_at_tip_base_T": 0.01,
    "field_at_nodes_base_T": 0.01,
    "force_at_nodes_base_N": 1.0,  # approximate: contact-force magnitude
    # varies by orders of magnitude depending on penetration depth (see
    # ContactParams.k = 1e8 N/m); 1.0 N is a round, documented placeholder,
    # not a precision claim -- see the evaluation report for this
    # feature's actual observed range and treat it as an unsupported-
    # region flag, not a bug, until it is refined against real data.
    "contact_gap_nodes_m": 0.05,
    "contact_weight_nodes": 1.0,
    "contact_indicator_nodes": 1.0,
    "contact_gap_min_m": 0.05,
    "energy_terms": 1e-8,
    "magnet_moment_body_A_m2": 500.0,
    "geom_nominal_clearance_m": 0.01,  # m; "genuine contact" proxy is ~400um (SS10.1)
    "geom_local_radius_m": 0.008,  # m; real-vessel radius range 6.44-10.20mm
}

# The Jacobian TARGET's column scale -- one scale per actuator coordinate,
# matching the task's documented column order [q1..q6, insertion_length].
JACOBIAN_INPUT_COLUMN_SCALES: np.ndarray = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.05], dtype=float
)
# The Jacobian TARGET's output (row) scale -- tip position is a 3-vector in
# meters; same characteristic length as the position features above, so a
# learned model trained on one is dimensionally consistent with the other.
JACOBIAN_OUTPUT_ROW_SCALE_M: float = 0.3


def expand_scale_vector(
    features: dict[str, Any], names: tuple[str, ...] = DEFAULT_INPUT_FEATURE_NAMES
) -> np.ndarray:
    """Per-dimension input scale vector matching ``assemble_input_vector``."""
    chunks = []
    for name in names:
        size = int(np.atleast_1d(np.asarray(features[name], dtype=float)).size)
        chunks.append(np.full(size, FEATURE_CHARACTERISTIC_SCALES[name]))
    return np.concatenate(chunks)


def jacobian_rows_to_base_frame(J_r: np.ndarray, base_frame: BeamBaseFrame) -> np.ndarray:
    """Re-express a ``(3, 7)`` tip-position Jacobian's OUTPUT rows (a free
    vector per actuator column) in the beam-base frame. Columns are
    actuator coordinates (joint angles, insertion length) -- frame-
    invariant scalars -- and are left untouched; only the 3 output rows
    rotate. This is applied to the Jacobian LABEL (not just the input
    features) so the learned mapping features -> J is genuinely a
    function of frame-invariant physical quantities, not of the
    (fixed but arbitrary) orientation of the robot-base "R" frame
    relative to the beam base -- see coordinate_tests.py.
    """
    return base_frame.R_r_to_base.T @ np.asarray(J_r, dtype=float)


def scale_vector_from_layout(
    layout_names: list[str] | np.ndarray, layout_start: np.ndarray, layout_end: np.ndarray
) -> np.ndarray:
    """Rebuild the per-dimension input scale vector from a saved dataset's
    layout arrays (``dataset_generation.finalize_dataset``'s
    ``layout_names``/``layout_start``/``layout_end``), without needing a
    live feature dict. Used by ``train_jacobian_model.py`` to scale a
    dataset loaded purely from its ``.npz``.
    """
    total = int(layout_end[-1])
    scale = np.ones(total, dtype=float)
    for name, start, end in zip(layout_names, layout_start, layout_end):
        scale[int(start) : int(end)] = FEATURE_CHARACTERISTIC_SCALES[str(name)]
    return scale


def scale_jacobian(J: np.ndarray) -> np.ndarray:
    """Non-dimensionalize a raw ``(3, 7)`` Jacobian for training.

    ``J_scaled[:, i] = J[:, i] * actuator_scale[i] / output_scale`` so that
    ``d(y / output_scale) / d(x_i / actuator_scale[i]) == J_scaled[:, i]``.
    """
    return (J * JACOBIAN_INPUT_COLUMN_SCALES[None, :]) / JACOBIAN_OUTPUT_ROW_SCALE_M


def unscale_jacobian(J_scaled: np.ndarray) -> np.ndarray:
    return (J_scaled * JACOBIAN_OUTPUT_ROW_SCALE_M) / JACOBIAN_INPUT_COLUMN_SCALES[None, :]


__all__ = [
    "FEATURE_SCHEMA_VERSION",
    "EXPECTED_N_BEAM_NODES",
    "EXPECTED_N_BEAM_SEGMENTS",
    "FEATURE_TIERS",
    "DEFAULT_INPUT_FEATURE_NAMES",
    "CHEAP_INPUT_FEATURE_NAMES",
    "BEAM_SOLVE_INPUT_FEATURE_NAMES",
    "GEOMETRY_INPUT_FEATURE_NAMES",
    "GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES",
    "LumenGeometryCache",
    "BeamBaseFrame",
    "quat_wxyz_to_rotation_matrix",
    "extract_features",
    "assemble_input_vector",
    "feature_vector_layout_from_example",
    "FEATURE_CHARACTERISTIC_SCALES",
    "JACOBIAN_INPUT_COLUMN_SCALES",
    "JACOBIAN_OUTPUT_ROW_SCALE_M",
    "expand_scale_vector",
    "scale_vector_from_layout",
    "jacobian_rows_to_base_frame",
    "scale_jacobian",
    "unscale_jacobian",
]
