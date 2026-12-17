"""Phase 4C Section 5 -- controlled mechanical sensitivity study across the
25-90mm insertion envelope, BEFORE any larger dataset is generated.
Simulation-only, reads the production plant model, writes no production
files. Produces SECTION5_MECHANICAL_SENSITIVITY.json and 5 required figures
under runs/phase4c_extended_dynamics_v1/figures/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.simulation.magnetic_beam.config import BeamModelConfig
from proper_research.simulation.magnetic_beam.forward_model_optimized import (
    MagneticBeamForwardModelOptimized,
)

RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
FIG_DIR = RUN_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BANDS_MM = list(range(25, 91, 5))  # 14 values
STANDOFF_M = 0.030  # matched magnet-to-nominal-tip separation target
AZIMUTHS_DEG = [0, 60, 120, 180, 240, 300]


def transverse_basis(axial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axial = axial / np.linalg.norm(axial)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axial[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axial, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axial, e1)
    return e1, e2


def dipole_rotvec_pointing(m_body: np.ndarray, world_dir: np.ndarray) -> np.ndarray:
    """rotvec r such that R(r) @ normalize(m_body) == normalize(world_dir)."""
    m_hat = m_body / np.linalg.norm(m_body)
    d_hat = world_dir / np.linalg.norm(world_dir)
    rot, _ = ScipyRot.align_vectors([d_hat], [m_hat])
    return rot.as_rotvec()


def discrete_curvature(nodes: np.ndarray) -> float:
    """Max discrete curvature (1/radius, 1/m) along a (N,3) polyline."""
    if nodes.shape[0] < 3:
        return 0.0
    v1 = nodes[1:-1] - nodes[:-2]
    v2 = nodes[2:] - nodes[1:-1]
    l1 = np.linalg.norm(v1, axis=1)
    l2 = np.linalg.norm(v2, axis=1)
    cos_t = np.clip(np.sum(v1 * v2, axis=1) / (l1 * l2 + 1e-12), -1.0, 1.0)
    theta = np.arccos(cos_t)
    seg = 0.5 * (l1 + l2)
    kappa = np.where(seg > 1e-9, theta / (seg + 1e-12), 0.0)
    return float(np.max(kappa)) if kappa.size else 0.0


def main() -> None:
    print("[section5] building plant + nominal (m_body=0) reference model...")
    plant = NonlinearFreeSpacePlant()
    model = plant.model
    m_body = np.asarray(model.m_body, dtype=float).copy()
    base_origin = np.asarray(model.base.p0_ur, dtype=float).copy()

    nominal_model = MagneticBeamForwardModelOptimized(
        base=model.base, beam=model.beam, contact=model.contact_cfg,
        Kinv_fun=model.Kinv_fun, m_body=np.zeros(3), lumen_query=model.lumen_query,
        m_local_factory=model.m_local_factory, gravity_force_density=model.gravity_force_density,
    )

    # soft-wire variant: halve the wire section's Young's modulus only.
    from proper_research.simulation.simulations.model_factory_optimized import (
        rod_section_stiffness, make_Kbt_inv_profile,
    )
    wire_soft = rod_section_stiffness(r=200e-6, E=25e6, nu=0.4)
    tip_ref = rod_section_stiffness(r=0.001, E=1e6, nu=0.49)
    Kinv_soft = make_Kbt_inv_profile(
        EI_wire=wire_soft["EI"], EI_tip=tip_ref["EI"], GJ_wire=wire_soft["GJ"], GJ_tip=tip_ref["GJ"],
    )
    soft_model = MagneticBeamForwardModelOptimized(
        base=model.base, beam=model.beam, contact=model.contact_cfg,
        Kinv_fun=Kinv_soft, m_body=m_body, lumen_query=model.lumen_query,
        m_local_factory=model.m_local_factory, gravity_force_density=model.gravity_force_density,
    )

    nominal_tips: dict[float, np.ndarray] = {}
    nominal_axials: dict[float, np.ndarray] = {}
    sweep_rows = []
    beam_shapes = []  # for the overlay figure: a handful of (insertion, azimuth) centerlines
    nonlinearity_rows = []
    jacobian_rows = []

    for L_mm in BANDS_MM:
        L = L_mm / 1000.0
        # arbitrary magnet placement -- irrelevant since m_body=0.
        p7_probe = np.array([base_origin[0], base_origin[1], base_origin[2] - 0.05, 0.0, 0.0, 0.0, L])
        r_nom = nominal_model.solve(p7_probe, commit=False, reuse_cache=False)
        tip_nom = np.asarray(r_nom.tip, dtype=float)
        axial = tip_nom - base_origin
        axial_hat = axial / np.linalg.norm(axial)
        nominal_tips[L_mm] = tip_nom
        nominal_axials[L_mm] = axial_hat
        e1, e2 = transverse_basis(axial_hat)

        for az_deg in AZIMUTHS_DEG:
            az = np.deg2rad(az_deg)
            direction = np.cos(az) * e1 + np.sin(az) * e2
            magnet_pos = tip_nom + STANDOFF_M * direction
            dipole_world_dir = tip_nom - magnet_pos  # attractive: points from magnet to tip
            rotvec = dipole_rotvec_pointing(m_body, dipole_world_dir)
            p7 = np.concatenate([magnet_pos, rotvec, [L]])

            t0 = time.time()
            r = model.solve(p7, commit=False, reuse_cache=False)
            elapsed = time.time() - t0
            tip = np.asarray(r.tip, dtype=float)
            nodes = np.asarray(r.p, dtype=float).T  # (N,3)

            disp = tip - tip_nom
            lateral = disp - np.dot(disp, axial_hat) * axial_hat
            actual_standoff = float(np.linalg.norm(magnet_pos - tip))

            row = {
                "L_ins_mm": float(L_mm), "azimuth_deg": az_deg,
                "success": bool(r.info.get("success", False)),
                "tip_xyz_r_m": tip.tolist(), "tip_disp_from_nominal_mm": (disp * 1000.0).tolist(),
                "tip_disp_mag_mm": float(np.linalg.norm(disp) * 1000.0),
                "lateral_deflection_mm": float(np.linalg.norm(lateral) * 1000.0),
                "axial_displacement_mm": float(np.dot(disp, axial_hat) * 1000.0),
                "max_curvature_1_per_m": discrete_curvature(nodes),
                "actual_magnet_tip_separation_mm": actual_standoff * 1000.0,
                "target_standoff_mm": STANDOFF_M * 1000.0,
                "solve_time_s": elapsed,
            }
            sweep_rows.append(row)

            if az_deg in (0, 180):
                beam_shapes.append({
                    "L_ins_mm": float(L_mm), "azimuth_deg": az_deg,
                    "nodes_r_mm": (nodes * 1000.0).tolist(),
                })

        # ---- soft-wire variant at azimuth=0 ----
        az = 0.0
        direction = e1
        magnet_pos = tip_nom + STANDOFF_M * direction
        rotvec = dipole_rotvec_pointing(m_body, tip_nom - magnet_pos)
        p7 = np.concatenate([magnet_pos, rotvec, [L]])
        r_soft = soft_model.solve(p7, commit=False, reuse_cache=False)
        tip_soft = np.asarray(r_soft.tip, dtype=float)
        lateral_soft = (tip_soft - tip_nom) - np.dot(tip_soft - tip_nom, axial_hat) * axial_hat
        sweep_rows[-1]["soft_wire_variant"] = {
            "EI_wire_ratio_to_nominal": 0.5,
            "tip_disp_mag_mm": float(np.linalg.norm(tip_soft - tip_nom) * 1000.0),
            "lateral_deflection_mm": float(np.linalg.norm(lateral_soft) * 1000.0),
            "wire_len_active": L_mm > 40.0,
        }

        # ---- Jacobian / tip-sensitivity-to-actuator-motion + nonlinearity ----
        magnet_pos0 = tip_nom + STANDOFF_M * e1
        rotvec0 = dipole_rotvec_pointing(m_body, tip_nom - magnet_pos0)
        p7_0 = np.concatenate([magnet_pos0, rotvec0, [L]])
        r0 = model.solve(p7_0, commit=True, reuse_cache=False)
        tip0 = np.asarray(r0.tip, dtype=float)
        J = model.jacobian_tip_pose7(p7_0, solve_if_needed=True)  # (3,7)
        svals = np.linalg.svd(J, compute_uv=False)
        dt_tick = 0.10 * 0.1  # joint_velocity_limit_rad_s * CONTROL_PERIOD_S, one tick's worth of rotation
        J_norm = J.copy()
        J_norm[:, 3:6] *= dt_tick  # m per (rad/tick) -> m per tick, matching columns 0-2/6 (m per m)
        svals_norm = np.linalg.svd(J_norm, compute_uv=False)
        jacobian_rows.append({
            "L_ins_mm": float(L_mm),
            "singular_values_raw": svals.tolist(),
            "condition_number_raw": float(svals[0] / svals[-1]) if svals[-1] > 1e-12 else None,
            "singular_values_tick_normalized": svals_norm.tolist(),
            "condition_number_tick_normalized": float(svals_norm[0] / svals_norm[-1]) if svals_norm[-1] > 1e-12 else None,
        })

        # finite perturbation vs. linear (Jacobian) prediction -- nonlinearity proxy
        delta_p7 = np.array([0.010, 0.0, 0.0, 0.0, 0.0, 0.0, 0.005])  # 10mm magnet shift + 5mm insertion
        p7_1 = p7_0 + delta_p7
        r1 = model.solve(p7_1, commit=False, reuse_cache=False)
        tip1_actual = np.asarray(r1.tip, dtype=float)
        tip1_linear = tip0 + J @ delta_p7
        residual_mm = float(np.linalg.norm(tip1_actual - tip1_linear) * 1000.0)
        disp_mag_mm = float(np.linalg.norm(tip1_actual - tip0) * 1000.0)
        nonlinearity_rows.append({
            "L_ins_mm": float(L_mm),
            "perturbation": delta_p7.tolist(),
            "actual_tip_disp_mm": disp_mag_mm,
            "linear_predicted_disp_mm": float(np.linalg.norm(tip1_linear - tip0) * 1000.0),
            "residual_mm": residual_mm,
            "relative_nonlinearity": residual_mm / disp_mag_mm if disp_mag_mm > 1e-9 else None,
        })
        print(f"  L={L_mm}mm: 6 azimuths + soft-wire + Jacobian/nonlinearity done")

    out = {
        "standoff_target_m": STANDOFF_M,
        "azimuths_deg": AZIMUTHS_DEG,
        "sweep": sweep_rows,
        "jacobian_conditioning": jacobian_rows,
        "nonlinearity_vs_insertion": nonlinearity_rows,
    }
    (RUN_DIR / "SECTION5_MECHANICAL_SENSITIVITY.json").write_text(json.dumps(out, indent=1))
    print("[section5] wrote SECTION5_MECHANICAL_SENSITIVITY.json")

    make_figures(sweep_rows, beam_shapes, jacobian_rows, nonlinearity_rows)


def make_figures(sweep_rows, beam_shapes, jacobian_rows, nonlinearity_rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ls = sorted(set(r["L_ins_mm"] for r in sweep_rows))

    # Figure 1: beam-shape overlays (azimuth 0 and 180, a few insertions)
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("viridis")
    for i, L in enumerate([25, 40, 55, 70, 90]):
        for shape in beam_shapes:
            if shape["L_ins_mm"] == L and shape["azimuth_deg"] == 0:
                nodes = np.asarray(shape["nodes_r_mm"])
                ax.plot(nodes[:, 0], nodes[:, 1], "-o", ms=3, color=cmap(i / 4), label=f"{L}mm")
    ax.set_xlabel("x (mm, robot frame)"); ax.set_ylabel("y (mm, robot frame)")
    ax.set_title("Beam-shape overlays, azimuth=0 bending, 25-90mm insertion")
    ax.legend(fontsize=8); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "section5_fig1_beam_shapes.png", dpi=140); plt.close(fig)

    # Figure 2: lateral bending vs insertion (mean +- range across azimuths)
    fig, ax = plt.subplots(figsize=(7, 5))
    means = [np.mean([r["lateral_deflection_mm"] for r in sweep_rows if r["L_ins_mm"] == L]) for L in Ls]
    mins = [np.min([r["lateral_deflection_mm"] for r in sweep_rows if r["L_ins_mm"] == L]) for L in Ls]
    maxs = [np.max([r["lateral_deflection_mm"] for r in sweep_rows if r["L_ins_mm"] == L]) for L in Ls]
    ax.plot(Ls, means, "-o", color="#2a6f97")
    ax.fill_between(Ls, mins, maxs, alpha=0.25, color="#2a6f97")
    ax.axvline(40, ls="--", color="gray", label="wire segment onset (40mm)")
    ax.set_xlabel("insertion (mm)"); ax.set_ylabel("lateral tip deflection (mm)")
    ax.set_title("Lateral bending vs insertion (matched 30mm standoff, 6 directions)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "section5_fig2_lateral_bending_vs_insertion.png", dpi=140); plt.close(fig)

    # Figure 3: tip sensitivity (Jacobian singular values) vs insertion
    fig, ax = plt.subplots(figsize=(7, 5))
    sv = np.array([r["singular_values_tick_normalized"] for r in jacobian_rows])
    JLs = [r["L_ins_mm"] for r in jacobian_rows]
    for k in range(3):
        ax.plot(JLs, sv[:, k] * 1000.0, "-o", label=f"$\\sigma_{k+1}$")
    ax.axvline(40, ls="--", color="gray")
    ax.set_xlabel("insertion (mm)"); ax.set_ylabel("tip-position singular value (mm per control tick)")
    ax.set_title("Analytical Jacobian tip-sensitivity vs insertion (tick-normalized)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "section5_fig3_tip_sensitivity_vs_insertion.png", dpi=140); plt.close(fig)

    # Figure 4: magnet-tip separation vs insertion (target vs actual, post-solve)
    fig, ax = plt.subplots(figsize=(7, 5))
    actual_mean = [np.mean([r["actual_magnet_tip_separation_mm"] for r in sweep_rows if r["L_ins_mm"] == L]) for L in Ls]
    ax.plot(Ls, actual_mean, "-o", color="#bb3e03", label="actual post-solve separation")
    ax.axhline(30.0, ls="--", color="gray", label="target standoff (30mm)")
    ax.set_xlabel("insertion (mm)"); ax.set_ylabel("magnet-to-tip separation (mm)")
    ax.set_title("Magnet-tip separation vs insertion (matched-standoff design)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "section5_fig4_magnet_tip_separation_vs_insertion.png", dpi=140); plt.close(fig)

    # Figure 5: prediction nonlinearity vs insertion
    fig, ax = plt.subplots(figsize=(7, 5))
    NLs = [r["L_ins_mm"] for r in nonlinearity_rows]
    rel = [100.0 * (r["relative_nonlinearity"] or 0.0) for r in nonlinearity_rows]
    ax.plot(NLs, rel, "-o", color="#9b2226")
    ax.axvline(40, ls="--", color="gray")
    ax.set_xlabel("insertion (mm)"); ax.set_ylabel("relative nonlinearity (%, |actual-linear|/|actual disp|)")
    ax.set_title("Local-Jacobian prediction nonlinearity vs insertion (15mm/5mm step test)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "section5_fig5_nonlinearity_vs_insertion.png", dpi=140); plt.close(fig)

    print("[section5] wrote 5 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
