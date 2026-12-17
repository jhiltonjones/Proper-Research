"""Local-displacement (Jacobian-like) evaluation for the free-space
equilibrium model (2026-12-13 Phase-2 directive, step 9).

For a representative sample of ROBOT-REACHABLE test configurations
(joint perturbations only make sense where a robot joint config exists),
compares:

  dp_true     = f_physics(x + dx) - f_physics(x)      -- two live re-solves
  dp_pred_nn  = f_theta(x + dx) - f_theta(x)           -- M2 ("phys" input),
                evaluated at the FK-derived magnet pose for each of x, x+dx
  dp_pred_jac = J_analytic(x) @ dx                     -- the EXISTING,
                already-computed analytic tip Jacobian (3x7, stored in
                every robot-reachable sample already -- zero extra compute)

for individual joint perturbations (each of 6 joints), an insertion
perturbation, and one combined perturbation, at the TIP (the only output
the analytic Jacobian has). Reports directional cosine similarity and
absolute displacement error for both predictors against the true
re-solved displacement -- this is the "is it accurate/fast enough for
predictive control" question the directive's step 9 specifically asks
for.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.beam_shape_model import BeamShapeModel
from proper_research.learning.experiment_provenance import resolve_experiment
from proper_research.learning.feature_schema import BeamBaseFrame, quat_wxyz_to_rotation_matrix
from proper_research.learning.free_space_features import load_robot_reachable_pool, build_minimal_input_mm
from proper_research.learning.beam_shape_features import N_NODES
from proper_research.learning.scripts.free_space_study import ROBOT_REACHABLE_PATHS, split_by_trajectory

JOINT_DELTA_RAD = 0.02
INSERTION_DELTA_M = 0.002
N_CONFIGS = 30


def p7_from_state7(state7: np.ndarray, adapter) -> np.ndarray:
    T = adapter.magnet_transform(state7)
    pos_r = T[:3, 3]
    from scipy.spatial.transform import Rotation as ScipyRot
    rvec = ScipyRot.from_matrix(T[:3, :3]).as_rotvec()
    return np.concatenate([pos_r, rvec, [state7[6]]])


def phys_input_from_p7(p7: np.ndarray, m_body: np.ndarray, base_frame: BeamBaseFrame) -> np.ndarray:
    from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur, quat_to_R
    r_src_r, rvec, L = p7[0:3], p7[3:6], p7[6]
    q_src = quat_from_rotvec_ur(rvec)
    R_src = quat_to_R(q_src)
    m_src_world = R_src @ m_body
    pos_base_mm = base_frame.point_to_base(r_src_r) * 1000.0
    m_src_base = base_frame.vector_to_base(m_src_world)
    return np.concatenate([pos_base_mm, m_src_base, [L * 1000.0]])


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def main() -> None:
    out_dir = Path("proper_research/learning/runs/free_space_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[local_disp] loading model/adapter and trained M2 checkpoint...")
    provenance, exp_cfg, bundle, controller_pack = resolve_experiment(plant_contact=False)
    model = controller_pack["plant_model_owned"]
    adapter = controller_pack["plant_joint_adapter"]
    base_frame = BeamBaseFrame.from_model(model)
    m_body = model.m_body.copy()

    nn_model = BeamShapeModel.load(out_dir / "M2_phys_seed0.pt")

    pool = load_robot_reachable_pool([Path(p) for p in ROBOT_REACHABLE_PATHS])
    split = split_by_trajectory(pool["trajectory_id"], seed=0)
    test_idx = np.where(split["test"])[0]
    layout_names = list(pool["layout_names"])
    ls, le = pool["layout_start"], pool["layout_end"]

    def col(name):
        i = layout_names.index(name)
        return pool["X"][:, int(ls[i]):int(le[i])]

    q_all = col("q_joint_rad")
    ins_all = col("insertion_m").reshape(-1)
    J_all = pool["J"]  # (N, 3, 7), beam-base frame, already rotated

    rng = np.random.default_rng(0)
    chosen = rng.choice(test_idx, size=min(N_CONFIGS, len(test_idx)), replace=False)

    perturbations = []
    for j in range(6):
        dx = np.zeros(7)
        dx[j] = JOINT_DELTA_RAD
        perturbations.append((f"joint_{j}", dx))
    dx_ins = np.zeros(7)
    dx_ins[6] = INSERTION_DELTA_M
    perturbations.append(("insertion", dx_ins))
    rng_combo = np.random.default_rng(1)
    dx_combo = rng_combo.normal(scale=0.01, size=7)
    dx_combo[6] = rng_combo.normal(scale=0.001)
    perturbations.append(("combined", dx_combo))

    results = {name: {"cos_nn": [], "cos_jac": [], "abs_err_nn_mm": [], "abs_err_jac_mm": [], "true_mag_mm": []}
               for name, _ in perturbations}

    t0 = time.time()
    n_resolve_fail = 0
    for idx in chosen:
        state7_base = np.concatenate([q_all[idx], [ins_all[idx]]])
        p7_base = p7_from_state7(state7_base, adapter)
        try:
            res_base = model.solve(p7_base, commit=True, reuse_cache=False)
        except Exception:
            n_resolve_fail += 1
            continue
        if not bool(res_base.info.get("success", False)):
            n_resolve_fail += 1
            continue
        tip_base_true = base_frame.point_to_base(np.asarray(res_base.tip, dtype=float)) * 1000.0
        x_phys_base = phys_input_from_p7(p7_base, m_body, base_frame)
        pred_base = nn_model.predict_correction_mm(x_phys_base[None, :]).reshape(N_NODES, 3)
        tip_pred_base = pred_base[-1]

        J_tip = J_all[idx]  # (3,7)

        for name, dx in perturbations:
            state7_p = state7_base + dx
            if state7_p[6] <= 0:
                continue
            p7_p = p7_from_state7(state7_p, adapter)
            try:
                res_p = model.solve(p7_p, commit=True, reuse_cache=False)
            except Exception:
                continue
            if not bool(res_p.info.get("success", False)):
                continue
            tip_true_p = base_frame.point_to_base(np.asarray(res_p.tip, dtype=float)) * 1000.0
            dp_true = tip_true_p - tip_base_true

            x_phys_p = phys_input_from_p7(p7_p, m_body, base_frame)
            pred_p = nn_model.predict_correction_mm(x_phys_p[None, :]).reshape(N_NODES, 3)
            dp_pred_nn = pred_p[-1] - tip_pred_base

            dp_pred_jac = J_tip @ dx * 1000.0  # J is in m/rad (or m/m); positions here are mm

            results[name]["cos_nn"].append(cosine_sim(dp_pred_nn, dp_true))
            results[name]["cos_jac"].append(cosine_sim(dp_pred_jac, dp_true))
            results[name]["abs_err_nn_mm"].append(float(np.linalg.norm(dp_pred_nn - dp_true)))
            results[name]["abs_err_jac_mm"].append(float(np.linalg.norm(dp_pred_jac - dp_true)))
            results[name]["true_mag_mm"].append(float(np.linalg.norm(dp_true)))

    print(f"[local_disp] {len(chosen)} base configs, {n_resolve_fail} resolve failures, "
          f"wall={time.time() - t0:.1f}s")

    summary = {}
    for name, d in results.items():
        def stat(key):
            arr = np.array(d[key], dtype=float)
            arr = arr[np.isfinite(arr)]
            return {"mean": float(np.mean(arr)), "median": float(np.median(arr)), "n": int(arr.size)} if arr.size else {"n": 0}
        summary[name] = {
            "cos_nn": stat("cos_nn"), "cos_jac": stat("cos_jac"),
            "abs_err_nn_mm": stat("abs_err_nn_mm"), "abs_err_jac_mm": stat("abs_err_jac_mm"),
            "true_mag_mm": stat("true_mag_mm"),
        }
        print(f"  {name}: cos_nn={summary[name]['cos_nn'].get('median')} cos_jac={summary[name]['cos_jac'].get('median')} "
              f"abs_err_nn={summary[name]['abs_err_nn_mm'].get('median')} abs_err_jac={summary[name]['abs_err_jac_mm'].get('median')} "
              f"true_mag={summary[name]['true_mag_mm'].get('median')}")

    (out_dir / "local_displacement_report.json").write_text(json.dumps(summary, indent=2))
    print(f"[local_disp] DONE -> {out_dir / 'local_displacement_report.json'}")


if __name__ == "__main__":
    main()
