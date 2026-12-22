"""Phase 6, Section 3 -- paired base+perturbation response dataset.

Supervised physical-model learning of the beam's quasi-static EQUILIBRIUM
response (not friction/hysteresis/buckling -- none of that exists in this
quasi-static simulator). NOT policy learning, NOT adaptive control.

Regime (justified in SECTION2_DATA_AUDIT_AND_REGIME_SELECTION.md):
  - insertion fixed at L=47.5mm (the Phase 5D verified case's own value)
  - magnet-to-beam-base standoff constrained to [180, 280]mm (user instruction)
  - base configs reached by joint perturbation from the Phase 5D verified q0

Budget: capped at 600 new nonlinear solves and 90 minutes wall time for
THIS generation step. The 150-solve regime-characterization pilot in
Section 2 is separate and not counted here. A cheap, purely-analytical FK
pre-filter (no nonlinear solve) is used to find in-band candidates
efficiently, so nearly all of the solve budget goes to configs that are
actually usable.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant, point_base_to_r
from proper_research.learning.phase5d_structured_prediction.scripts.section_repeatable_snapshot import make_env

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
L_FIXED_M = 0.0475
STANDOFF_MIN_MM, STANDOFF_MAX_MM = 180.0, 280.0
SOLVE_BUDGET = 600
WALL_BUDGET_S = 90 * 60
N_BASE_TARGET = 60
PAIR_DIRECTIONS = 4  # canonical joint-space perturbation directions, shared across all base configs
PAIR_JOINT_STEP_RAD = 0.008  # within the single-control-tick feasible bound (0.10 rad/s * 0.1s = 0.01 rad/joint)
N_DIAGNOSTIC_BASES = 3
CARTESIAN_TRANSLATION_MM = 3.0
ROTATION_DEG = 8.0


def magnet_pose_base(plant: NonlinearFreeSpacePlant, state7: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FK ONLY (analytical, no nonlinear solve): magnet position (base,
    m), dipole unit direction (base), and the raw p7 for reuse."""
    p7 = plant.p7_from_state7(state7)
    magnet_pos_base = plant.base_frame.point_to_base(p7[0:3])
    from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur, quat_to_R
    R_src = quat_to_R(quat_from_rotvec_ur(p7[3:6]))
    m_world = R_src @ plant.m_body
    moment_base = plant.base_frame.vector_to_base(m_world)
    dipole_dir_base = moment_base / np.linalg.norm(moment_base)
    return magnet_pos_base, dipole_dir_base, p7


def record_from_solve(plant, res, q, L) -> dict:
    magnet_pos_base, dipole_dir_base, _ = magnet_pose_base(plant, np.concatenate([q, [L]]))
    return {
        "q_rad": q.tolist(), "insertion_m": float(L),
        "magnet_position_base_m": res.magnet_pos_base_m.tolist(),
        "magnet_dipole_direction_base": dipole_dir_base.tolist(),
        "tip_position_base_m": res.tip_base_m.tolist(),
        "standoff_mm": float(np.linalg.norm(res.magnet_pos_base_m) * 1000.0),
        "node_positions_base_m": res.node_positions_base_m.tolist(),  # for visualization only
        "solver_success": bool(res.success),
    }


def solve_custom_magnet_pose_base(plant: NonlinearFreeSpacePlant, magnet_pos_base_m, rotvec_r, insertion_m):
    """Isolated DIAGNOSTIC solve: an arbitrary magnet pose in base frame,
    NOT derived from any robot joint configuration via FK -- clearly not
    necessarily an executable robot motion, used only to separate the
    physical effects of translation vs. rotation. Mirrors plant.solve()'s
    own post-processing exactly (same frame handling), applied to a
    directly-specified p7 instead of an FK-derived one."""
    pos_r = point_base_to_r(plant.base_frame, magnet_pos_base_m)
    p7 = np.concatenate([pos_r, rotvec_r, [insertion_m]])
    result = plant.model.solve(p7, commit=False, reuse_cache=False)
    success = bool(result.info.get("success", False))
    tip_r = np.asarray(result.tip, dtype=float)
    nodes_r = np.asarray(result.p, dtype=float).T
    tip_base = plant.base_frame.point_to_base(tip_r)
    nodes_base = np.array([plant.base_frame.point_to_base(n) for n in nodes_r.reshape(-1, 3)])
    from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur, quat_to_R
    R_src = quat_to_R(quat_from_rotvec_ur(rotvec_r))
    moment_base = plant.base_frame.vector_to_base(R_src @ plant.m_body)
    return {
        "success": success, "tip_base_m": tip_base, "node_positions_base_m": nodes_base,
        "magnet_pos_base_m": np.asarray(magnet_pos_base_m, dtype=float),
        "dipole_dir_base": moment_base / np.linalg.norm(moment_base),
    }


def main():
    t_start = time.time()
    plant = NonlinearFreeSpacePlant()
    env = make_env()
    env.reset(seed=0)
    raw_env = env._env._env
    q0 = raw_env.accumulator.c_hist[-1].copy()
    L = L_FIXED_M

    n_solves = 0
    rejected = {"fk_out_of_band": 0, "solver_failed": 0}

    def budget_ok():
        return n_solves < SOLVE_BUDGET and (time.time() - t_start) < WALL_BUDGET_S

    # --- Stage 1: cheap FK-only pre-filter for in-band base-config candidates ---
    rng = np.random.default_rng(7)
    candidates = []
    n_fk_screened = 0
    while len(candidates) < N_BASE_TARGET * 3 and n_fk_screened < 200_000:
        dq = rng.uniform(-0.6, 0.6, size=6)
        q = q0 + dq
        magnet_pos_base, _, _ = magnet_pose_base(plant, np.concatenate([q, [L]]))
        n_fk_screened += 1
        standoff_mm = np.linalg.norm(magnet_pos_base) * 1000.0
        if STANDOFF_MIN_MM <= standoff_mm <= STANDOFF_MAX_MM:
            candidates.append(q)
        else:
            rejected["fk_out_of_band"] += 1
    print(f"FK pre-filter: screened {n_fk_screened}, found {len(candidates)} in-band candidates "
          f"(no nonlinear solves spent)", flush=True)

    # --- Stage 2: solve candidates until N_BASE_TARGET accepted or budget binds ---
    base_configs = []
    for q in candidates:
        if len(base_configs) >= N_BASE_TARGET or not budget_ok():
            break
        state7 = np.concatenate([q, [L]])
        res = plant.solve(state7, commit=False)
        n_solves += 1
        if not res.success:
            rejected["solver_failed"] += 1
            continue
        rec = record_from_solve(plant, res, q, L)
        rec["base_config_id"] = len(base_configs)
        base_configs.append(rec)
    print(f"Base configs accepted: {len(base_configs)} / target {N_BASE_TARGET}, "
          f"solves used so far: {n_solves}", flush=True)

    # --- Stage 3: repeatability check on a representative subset (re-solve, don't re-use cache) ---
    repeatability = []
    n_repeat_check = min(15, len(base_configs))
    for rec in base_configs[:n_repeat_check]:
        if not budget_ok():
            break
        q = np.array(rec["q_rad"])
        state7 = np.concatenate([q, [L]])
        res2 = plant.solve(state7, commit=False, reuse_cache=False)
        n_solves += 1
        diff_mm = float(np.linalg.norm(res2.tip_base_m - np.array(rec["tip_position_base_m"])) * 1000.0)
        repeatability.append({"base_config_id": rec["base_config_id"], "tip_diff_mm": diff_mm})
    repeat_diffs = [r["tip_diff_mm"] for r in repeatability]
    repeatability_noise_floor_mm = float(np.max(repeat_diffs)) if repeat_diffs else None
    print(f"Repeatability check: n={len(repeatability)}, max diff = {repeatability_noise_floor_mm}mm", flush=True)

    # --- Stage 4: paired small feasible joint perturbations (deployment-relevant) ---
    pair_dirs = [rng.normal(size=6) for _ in range(PAIR_DIRECTIONS)]
    pair_dirs = [d / np.linalg.norm(d) for d in pair_dirs]
    pairs = []
    for rec in base_configs:
        if not budget_ok():
            break
        q_base = np.array(rec["q_rad"])
        for dir_id, direction in enumerate(pair_dirs):
            if not budget_ok():
                break
            for sign in (+1, -1):
                if not budget_ok():
                    break
                dq = sign * PAIR_JOINT_STEP_RAD * direction
                q_pert = q_base + dq
                state7 = np.concatenate([q_pert, [L]])
                res = plant.solve(state7, commit=False)
                n_solves += 1
                if not res.success:
                    rejected["solver_failed"] += 1
                    continue
                rec_pert = record_from_solve(plant, res, q_pert, L)
                rec_pert["base_config_id"] = rec["base_config_id"]
                rec_pert["direction_id"] = dir_id
                rec_pert["sign"] = sign
                disp_mm = (np.array(rec_pert["tip_position_base_m"]) - np.array(rec["tip_position_base_m"])) * 1000.0
                rec_pert["tip_displacement_from_base_mm"] = disp_mm.tolist()
                pairs.append(rec_pert)
    print(f"Paired perturbations generated: {len(pairs)}, solves used so far: {n_solves}", flush=True)

    # --- Stage 5: isolated Cartesian diagnostics (clearly NOT necessarily executable robot motions) ---
    diagnostics = []
    diag_base_ids = list(range(min(N_DIAGNOSTIC_BASES, len(base_configs))))
    for bidx in diag_base_ids:
        if not budget_ok():
            break
        rec = base_configs[bidx]
        q = np.array(rec["q_rad"])
        p7_base = plant.p7_from_state7(np.concatenate([q, [L]]))
        base_magnet_pos = np.array(rec["magnet_position_base_m"])
        base_rotvec_r = p7_base[3:6]
        # translation diagnostics: +/- along each base-frame axis
        for axis in range(3):
            for sign in (+1, -1):
                if not budget_ok():
                    break
                delta = np.zeros(3); delta[axis] = sign * CARTESIAN_TRANSLATION_MM / 1000.0
                new_pos = base_magnet_pos + delta
                out = solve_custom_magnet_pose_base(plant, new_pos, base_rotvec_r, L)
                n_solves += 1
                if not out["success"]:
                    rejected["solver_failed"] += 1
                    continue
                disp_mm = (out["tip_base_m"] - np.array(rec["tip_position_base_m"])) * 1000.0
                diagnostics.append({
                    "base_config_id": bidx, "kind": "translation", "axis": axis, "sign": sign,
                    "magnet_position_base_m": new_pos.tolist(), "dipole_direction_base": out["dipole_dir_base"].tolist(),
                    "tip_position_base_m": out["tip_base_m"].tolist(),
                    "tip_displacement_from_base_mm": disp_mm.tolist(), "is_executable_robot_motion": False,
                })
        # rotation diagnostics: small VALID rotation of the current rotvec, about each base axis,
        # composed via proper rotation-group composition (not unit-vector-component jitter) --
        # magnitude is preserved automatically.
        R_base = ScipyRot.from_rotvec(base_rotvec_r)
        for axis_name, axis_vec in zip(["x", "y", "z"], np.eye(3)):
            for sign in (+1, -1):
                if not budget_ok():
                    break
                small_rot = ScipyRot.from_rotvec(sign * np.deg2rad(ROTATION_DEG) * axis_vec)
                new_rotvec_r = (small_rot * R_base).as_rotvec()
                out = solve_custom_magnet_pose_base(plant, base_magnet_pos, new_rotvec_r, L)
                n_solves += 1
                if not out["success"]:
                    rejected["solver_failed"] += 1
                    continue
                disp_mm = (out["tip_base_m"] - np.array(rec["tip_position_base_m"])) * 1000.0
                diagnostics.append({
                    "base_config_id": bidx, "kind": "rotation", "axis": axis_name, "sign": sign,
                    "magnet_position_base_m": base_magnet_pos.tolist(), "dipole_direction_base": out["dipole_dir_base"].tolist(),
                    "tip_position_base_m": out["tip_base_m"].tolist(),
                    "tip_displacement_from_base_mm": disp_mm.tolist(), "is_executable_robot_motion": False,
                })
    print(f"Isolated diagnostics generated: {len(diagnostics)}, total solves used: {n_solves}", flush=True)

    wall_time_s = time.time() - t_start
    manifest = {
        "regime": {"insertion_m": L_FIXED_M, "standoff_mm": [STANDOFF_MIN_MM, STANDOFF_MAX_MM],
                   "pair_joint_step_rad": PAIR_JOINT_STEP_RAD, "n_pair_directions": PAIR_DIRECTIONS,
                   "cartesian_translation_mm": CARTESIAN_TRANSLATION_MM, "rotation_deg": ROTATION_DEG},
        "budget": {"solve_cap": SOLVE_BUDGET, "wall_cap_s": WALL_BUDGET_S,
                   "n_solves_used": n_solves, "wall_time_s": wall_time_s,
                   "budget_exhausted": not budget_ok()},
        "coverage": {"n_base_configs": len(base_configs), "n_pairs": len(pairs), "n_diagnostics": len(diagnostics),
                     "rejected": rejected, "n_fk_screened": n_fk_screened},
        "repeatability": {"per_config": repeatability, "noise_floor_mm": repeatability_noise_floor_mm},
    }
    print(json.dumps(manifest, indent=2, default=str), flush=True)

    with open(OUT_DIR / "section3_base_configs.json", "w") as f:
        json.dump(base_configs, f)
    with open(OUT_DIR / "section3_pairs.json", "w") as f:
        json.dump(pairs, f)
    with open(OUT_DIR / "section3_diagnostics.json", "w") as f:
        json.dump(diagnostics, f)
    with open(OUT_DIR / "section3_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"Saved base_configs({len(base_configs)}), pairs({len(pairs)}), diagnostics({len(diagnostics)}) "
          f"to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
