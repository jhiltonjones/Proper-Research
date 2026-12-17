"""Direct magnet-pose free-space sampler (2026-12-13 Phase-2 directive, step 4).

Unlike ``sampling_mpc.py`` (which samples ROBOT JOINT configs and derives
the magnet pose via forward kinematics), this samples the magnet pose
``(r_src, orientation, L)`` DIRECTLY -- independent of whether any real
robot joint configuration reaches that pose -- to give deliberate,
uniform coverage of the physically-modeled magnetic configuration space
(lateral +/-, 3D positioning, full-range dipole orientation, both
attractive and repulsive loading) rather than whatever the robot's own
inverse kinematics happens to project onto.

Contact is genuinely disabled (``plant_contact=False`` -> the structurally
contact-blind model/Jacobian variant; see ``build_planning_context``'s own
docstring). No robot-kinematics features exist for these samples (there
is no single robot joint config "responsible" for an arbitrary magnet
pose) -- only the magnet-pose + beam-shape fields below.

Run with ``--pilot`` first (default): a small, bounded sample count to
profile actual per-sample wall-clock cost on THIS machine before
committing to any larger campaign, per the directive's explicit
instruction.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

from proper_research.learning.experiment_provenance import resolve_experiment
from proper_research.learning.feature_schema import (
    BeamBaseFrame,
    EXPECTED_N_BEAM_NODES,
    _rotation_matrix_to_canonical_quat,
)
from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur
from proper_research.simulation.magnetic_beam.magnetism import dipole_field_from_source

# Real source magnet: N52 cylinder, 100mm diameter x 100mm length (see
# default_magnet_params() / parameters.py). The live planning-context
# model builders (build_model_bundle/build_model_bundle2) do not set
# model.source_magnet_parameters, so the forward model's own
# ``_validate_source_magnet_clearance`` physical-validity guard is
# otherwise a silent no-op for every existing dataset. Arming it here
# (additive -- only on this script's own locally-held model instance)
# rejects any direct-sampled pose where the undeformed beam would
# intersect the actual finite magnet body, which direct position
# sampling (unlike robot-IK-derived sampling) can otherwise produce.
SOURCE_MAGNET_PARAMETERS = {
    "diameter": 0.10,
    "length": 0.10,
    "remanence": 0.80,
}


def build_direct_model():
    provenance, exp_cfg, bundle, controller_pack = resolve_experiment(plant_contact=False)
    model = controller_pack["plant_model_owned"]
    model.source_magnet_parameters = dict(SOURCE_MAGNET_PARAMETERS)
    model.source_magnet_parameters["dipole_moment"] = float(np.linalg.norm(model.m_body))
    base_frame = BeamBaseFrame.from_model(model)
    return model, base_frame, provenance


def sample_p7_direct(
    rng: np.random.Generator,
    *,
    base_frame: BeamBaseFrame,
    dist_range_m: tuple[float, float],
    insertion_range_m: tuple[float, float],
    octant: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Draw one magnet pose directly in BEAM-BASE-relative terms, return p7
    (R-frame position + UR rotvec + insertion) for ``model.solve``.

    ``octant``: optional sign pattern (e.g. (1,-1,1)) to bias the sampled
    direction into one beam-base-frame octant, for deliberate lateral
    +/- stratification; ``None`` samples a uniform direction on the
    full sphere.
    """
    if octant is None:
        direction_base = rng.normal(size=3)
        direction_base /= np.linalg.norm(direction_base)
    else:
        direction_base = np.abs(rng.normal(size=3)) * np.asarray(octant, dtype=float)
        direction_base /= np.linalg.norm(direction_base)

    dist = rng.uniform(*dist_range_m)
    r_src_base = direction_base * dist
    r_src_r = base_frame.p0_ur_m + base_frame.R_r_to_base @ r_src_base

    rot = ScipyRot.random(random_state=rng)
    rvec = rot.as_rotvec()

    L = rng.uniform(*insertion_range_m)

    return np.concatenate([r_src_r, rvec, [L]])


def extract_direct_features(model, base_frame: BeamBaseFrame, p7: np.ndarray, solve_result) -> dict:
    r_src_r = p7[0:3]
    rvec = p7[3:6]
    L_ins = float(p7[6])

    q_src = quat_from_rotvec_ur(rvec)
    from proper_research.simulation.magnetic_beam.kinematics import quat_to_R

    magnet_rot_r = quat_to_R(q_src)
    magnet_pos_base = base_frame.point_to_base(r_src_r)
    magnet_rot_base = base_frame.rotation_to_base(magnet_rot_r)
    magnet_orientation_base_quat = _rotation_matrix_to_canonical_quat(magnet_rot_base)

    tip_r = np.asarray(solve_result.tip, dtype=float).reshape(3)
    tip_base = base_frame.point_to_base(tip_r)
    nodes_r = np.asarray(solve_result.p, dtype=float)
    nodes_base = base_frame.points_to_base(nodes_r.T)

    u_seg = (
        np.asarray(solve_result.u_seg, dtype=float)
        if solve_result.u_seg is not None
        else np.zeros((EXPECTED_N_BEAM_NODES - 1, 3))
    )

    m_src_world = magnet_rot_r @ np.asarray(model.m_body, dtype=float)
    field_pts_r = np.vstack([tip_r.reshape(1, 3), nodes_r.T])
    B_r = dipole_field_from_source(field_pts_r, r_src_r, m_src_world)
    B_base = base_frame.vectors_to_base(B_r)
    field_at_tip_base = B_base[0]
    field_at_nodes_base = B_base[1:]

    info = solve_result.info if isinstance(solve_result.info, dict) else {}
    parts = info.get("parts", {}) if isinstance(info, dict) else {}
    # NOTE: parts["F_nodes"] is CONTACT force (contact_energy_from_centerline's
    # own key, by design -- it is meaningful for Phase 1's contact-mode
    # samples, always zero here since contact is disabled). The MAGNETIC
    # force/torque density ("f_mid"/"tau_mid"/"B", from
    # magnetic_energy_from_centerline's mag_parts) is NOT retained in the
    # solver's final committed ``info["parts"]`` (return_parts=False is used
    # internally once the optimizer has converged, for performance --
    # confirmed empirically: only the W_el/W_b/W_t/W_m/W_g/W_cf/gap_min
    # scalars survive). Classifying attractive/repulsive therefore uses
    # ``W_m`` (= -integral(m.B) ds, already a scalar energy term, always
    # present) rather than a force vector: W_m<0 means the beam's own
    # (fixed-direction) magnetisation ends up net ALIGNED with the external
    # field at equilibrium (lower magnetic energy); W_m>0 means net
    # ANTI-aligned (a higher-magnetic-energy, "repulsive-tending"
    # configuration that the elastic/contact terms must be compensating to
    # still reach a stationary point).
    F_nodes_r = np.asarray(parts.get("F_nodes", np.zeros((3, EXPECTED_N_BEAM_NODES))), dtype=float)
    F_nodes_base = base_frame.vectors_to_base(F_nodes_r.T)
    W_m = float(parts.get("W_m", np.nan))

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

    return {
        "magnet_position_base_m": magnet_pos_base.tolist(),
        "magnet_orientation_base_quat_wxyz": magnet_orientation_base_quat.tolist(),
        "insertion_m": L_ins,
        "magnet_moment_body_A_m2": np.asarray(model.m_body, dtype=float).tolist(),
        "tip_position_base_m": tip_base.tolist(),
        "beam_node_positions_base_m": nodes_base.reshape(-1).tolist(),
        "segment_strain_u_seg": u_seg.reshape(-1).tolist(),
        "field_at_tip_base_T": field_at_tip_base.tolist(),
        "field_at_nodes_base_T": field_at_nodes_base.reshape(-1).tolist(),
        "force_at_nodes_base_N": F_nodes_base.reshape(-1).tolist(),
        "energy_terms": energy_terms.tolist(),
        "W_m": W_m,
        "magnetic_regime": "attractive" if W_m < 0 else "repulsive",
        "diag_contact_mode": "disabled",
        "diag_success": bool(info.get("success", False)),
        "diag_optimizer_success": bool(info.get("optimizer_success", False)),
        "diag_nit": int(info.get("nit", -1)),
        "diag_total_wall_s": float(info.get("total_wall_s", info.get("forward_wall_s", 0.0))),
    }


def run_batch(
    *,
    model,
    base_frame: BeamBaseFrame,
    n_samples: int,
    seed: int,
    dist_range_m: tuple[float, float],
    insertion_range_m: tuple[float, float],
    octants: list[tuple[float, float, float]] | None,
) -> tuple[list[dict], list[dict], dict]:
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    rejected: list[dict] = []
    t_solve = []

    for i in range(n_samples):
        octant = None if octants is None else octants[i % len(octants)]
        p7 = sample_p7_direct(
            rng,
            base_frame=base_frame,
            dist_range_m=dist_range_m,
            insertion_range_m=insertion_range_m,
            octant=octant,
        )
        t0 = time.time()
        try:
            solve_result = model.solve(p7, commit=True, reuse_cache=False)
            dt = time.time() - t0
            t_solve.append(dt)
            if not bool(solve_result.info.get("success", False)):
                rejected.append({"index": i, "reason": "solver_failure", "p7": p7.tolist()})
                continue
            feats = extract_direct_features(model, base_frame, p7, solve_result)
            feats["sample_index"] = i
            feats["p7"] = p7.tolist()
            feats["solve_wall_s"] = dt
            records.append(feats)
        except ValueError as exc:
            rejected.append({"index": i, "reason": f"{type(exc).__name__}: {exc}", "p7": p7.tolist()})

    timing = {
        "n_attempted": n_samples,
        "n_solved": len(records),
        "n_rejected": len(rejected),
        "mean_solve_s": float(np.mean(t_solve)) if t_solve else None,
        "p95_solve_s": float(np.percentile(t_solve, 95)) if t_solve else None,
        "max_solve_s": float(np.max(t_solve)) if t_solve else None,
    }
    return records, rejected, timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-samples", type=int, default=30, help="Pilot size by default.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dist-min-m", type=float, default=0.12)
    parser.add_argument("--dist-max-m", type=float, default=0.55)
    parser.add_argument("--insertion-min-m", type=float, default=0.0)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument(
        "--stratify-octants", action="store_true",
        help="Cycle through the 8 beam-base-frame octants for deliberate lateral/axial +/- coverage "
        "instead of a uniform sphere direction.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, base_frame, provenance = build_direct_model()

    octants = None
    if args.stratify_octants:
        octants = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]

    t_start = time.time()
    records, rejected, timing = run_batch(
        model=model,
        base_frame=base_frame,
        n_samples=args.n_samples,
        seed=args.seed,
        dist_range_m=(args.dist_min_m, args.dist_max_m),
        insertion_range_m=(args.insertion_min_m, args.insertion_max_m),
        octants=octants,
    )
    wall_total = time.time() - t_start

    print(f"[free_space_direct] attempted={timing['n_attempted']} solved={timing['n_solved']} "
          f"rejected={timing['n_rejected']} mean_solve_s={timing['mean_solve_s']} "
          f"p95_solve_s={timing['p95_solve_s']} max_solve_s={timing['max_solve_s']} "
          f"wall_total_s={wall_total:.2f}")

    (args.output_dir / "pilot_records.json").write_text(json.dumps(records, indent=2))
    (args.output_dir / "pilot_rejected.json").write_text(json.dumps(rejected, indent=2))
    (args.output_dir / "pilot_timing.json").write_text(
        json.dumps({**timing, "wall_total_s": wall_total, "stratify_octants": args.stratify_octants}, indent=2)
    )
    print(f"[free_space_direct] wrote {len(records)} records -> {args.output_dir}")


if __name__ == "__main__":
    main()
