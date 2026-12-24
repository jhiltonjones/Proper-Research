"""Stage 2C investigation tool: SVD / eigenvalues / singular values / energy
equilibrium analysis for the finite-tip-magnet catheter physics model, at
arbitrary actuation configurations a = [p_forward, p_lateral, alpha, L].

WHY THIS FILE LIVES WHERE IT DOES, AND WHY IT POINTS AT ANOTHER CHECKOUT:
see STAGE2C_SVD_EIGEN_ENERGY_GUIDE.md in this same directory for the full
explanation. Short version: the physics model this script analyzes
(reference_model.py, instrument_spec.py, common.py) is live, uncommitted
work-in-progress in a *different* checkout of this same repository
(another concurrent session is actively editing it there). This script
was written in an isolated git worktree so it can never collide with
that session's edits, but it still needs to run against the REAL,
current model code, not a frozen copy -- so it adds that other
checkout's root to sys.path below, rather than duplicating those files.
If you move this script into the main checkout once the other session's
work is committed, delete the sys.path block; the package-qualified
imports will then resolve normally on their own.

What this script computes, per configuration:
  1. The equilibrium itself: solves for the Cosserat strain field u* that
     minimises total energy (elastic + tip-magnet), reconstructs the full
     beam centreline (the "path") and the three distinguished tip points
     (shaft_endpoint / magnet_centre / measured_tip).
  2. The actuation Jacobian J = d(measured_tip)/da (3x4), via the
     implicit function theorem through the equilibrium condition.
  3. SVD of J (U, S, Vt): S = singular values = the magnitudes of tip
     sensitivity along each principal combined-input direction; U, Vt =
     the output-space / input-space principal directions (the
     manipulability ellipsoid's axes and orientation).
  4. Eigenvalues of the two natural "eigenvalue" objects in this
     problem, kept separate because they answer different questions:
       a. eigvals(H_uu): the equilibrium's own stability/stiffness
          spectrum (H_uu = d^2E/du^2 at u*). ALL eigenvalues must be
          positive for u* to be a genuine local energy minimum (not a
          saddle); the smallest eigenvalue is a stability margin,
          directly analogous to the lambda_min branch-ambiguity check
          used elsewhere in this project for the composite instrument.
       b. eigvals(J J^T) (3x3) and eigvals(J^T J) (4x4): the
          manipulability matrices. These equal the squared singular
          values of J (padded with zeros where J is rank-deficient) --
          the same information as S above, in eigenvalue form, because
          that is the standard relationship between SVD and eigen-
          decomposition of a matrix's Gram products.
  5. The energy value at equilibrium, plus a 1-D energy scan along the
     softest and stiffest eigendirections of H_uu, to visualise the
     equilibrium as a genuine minimum rather than just asserting it from
     the eigenvalue signs.

Run directly for a default sweep over named + grid configurations:
    python3 equilibrium_svd_eigen_analysis.py
Outputs (JSON + PNGs) land in runs/phase8c_tipmagnet_catheter/svd_eigen_analysis/.
"""
from __future__ import annotations

import sys
from pathlib import Path

# See module docstring: the physics model lives in a different, live
# checkout of this repository. Point sys.path at it explicitly instead
# of duplicating reference_model.py / instrument_spec.py / common.py here.
_ORIGINAL_REPO_ROOT = Path("/Users/jackhilton-jones/Proper-Research")
if str(_ORIGINAL_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_REPO_ROOT))

import json
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation as ScipyRot

from proper_research.learning.phase8_freespace_surrogate.scripts.common import (
    build_plant, planar_frame, a_to_p7, R_MIN_M, R_MAX_M, L_MIN_M, L_MAX_M,
)
from proper_research.learning.phase8c_tipmagnet_catheter.scripts.reference_model import (
    solve_equilibrium, implicit_tip_jacobian_a, energy_from_u_a, a_to_rsrc_msrc_torch,
)
from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur
from proper_research.simulation.magnetic_beam.magnetism import dipole_from_pose

OUT_DIR = _ORIGINAL_REPO_ROOT / "proper_research/learning/runs/phase8c_tipmagnet_catheter/svd_eigen_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Default analysis resolution: N=20 (not the N=40 used for production
# dataset labelling). This is an interactive investigation tool, not a
# labelling pipeline -- N=20 keeps a ~12-config sweep + dense Hessians
# to a few tens of seconds. Pass n_nodes= explicitly to any function
# below for a different resolution (e.g. N=40 to cross-check a specific
# config against the production discretisation).
N_NODES_DEFAULT = 20

# Domain bounds, reused from common.py (NOT redefined independently --
# see the guide for why these specific numbers are the Stage 2B/2C
# actuation domain, not arbitrary).
PHI_MIN_DEG, PHI_MAX_DEG = -5.0, 5.0
ALPHA_MIN_DEG, ALPHA_MAX_DEG = -110.0, 110.0

# Same named boundary/interior configurations used in the Stage 2C
# pilot (pilot.py), reproduced here (not imported) so this file has no
# runtime dependency on that script's module-level state.
NAMED_CONFIGS = {
    "short_L":        [0.215, 0.0, np.deg2rad(45.0), 0.025],
    "long_L":         [0.215, 0.0, np.deg2rad(45.0), 0.085],
    "near_r":         [0.180, 0.0, np.deg2rad(45.0), 0.055],
    "far_r":          [0.250, 0.0, np.deg2rad(45.0), 0.055],
    "phi_pos_edge":   [0.215, 0.215 * np.sin(np.deg2rad(5.0)), 0.0, 0.055],
    "phi_neg_edge":   [0.215, 0.215 * np.sin(np.deg2rad(-5.0)), 0.0, 0.055],
    "alpha_pos_edge": [0.215, 0.0, np.deg2rad(110.0), 0.055],
    "alpha_neg_edge": [0.215, 0.0, np.deg2rad(-110.0), 0.055],
    "worst_combo":    [0.180, 0.0, np.deg2rad(90.0), 0.085],
    "interior_1":     [0.198, 0.198 * np.sin(np.deg2rad(2.3)), np.deg2rad(-67.0), 0.041],
    "interior_2":     [0.233, 0.233 * np.sin(np.deg2rad(-3.1)), np.deg2rad(23.0), 0.071],
    "interior_3":     [0.221, 0.221 * np.sin(np.deg2rad(4.2)), np.deg2rad(95.0), 0.062],
}


def compute_m0_fixed(frame, m_body):
    """R0 such that R0 @ m_body points along -e_forward (alpha=0 pose),
    reused exactly as in pilot.py / validate_jacobian.py."""
    m_dir = m_body / np.linalg.norm(m_body)
    aim_dir = -frame.e_forward
    R0, _ = ScipyRot.align_vectors([aim_dir], [m_dir])
    return R0.apply(m_body)


def get_r_m_src(a, frame, m_body):
    p7 = a_to_p7(np.asarray(a, float), frame, m_body)
    q_src = quat_from_rotvec_ur(p7[3:6])
    m_src = dipole_from_pose(q_src, m_body)
    return p7[0:3], m_src


def dense_hessian_uu(u_star: np.ndarray, a0: np.ndarray, *, p0, q0, base_r, e_forward,
                      e_lateral, e_normal, m0_fixed, n_nodes: int) -> np.ndarray:
    """Full dense H_uu = d^2E/du^2 at (u_star, a0), via one backward pass
    per DOF (double-backward through the create_graph=True gradient).
    O(n_dof^2) -- fine for interactive investigation at N=10..40
    (n_dof=27..117), NOT reused by the production Jacobian pipeline
    (implicit_tip_jacobian_a), which replaced an identical loop with a
    CG/Hessian-vector-product solve for exactly this cost reason."""
    n_dof = u_star.shape[0]
    u = torch.tensor(u_star, dtype=torch.float64, requires_grad=True)
    a = torch.tensor(a0, dtype=torch.float64, requires_grad=True)
    E = energy_from_u_a(u, a, p0=p0, q0=q0, base_r=base_r, e_forward=e_forward,
                         e_lateral=e_lateral, e_normal=e_normal, m0_fixed=m0_fixed, n_nodes=n_nodes)
    grad_u = torch.autograd.grad(E, u, create_graph=True)[0]
    H = torch.zeros((n_dof, n_dof), dtype=torch.float64)
    for i in range(n_dof):
        H[i] = torch.autograd.grad(grad_u[i], u, retain_graph=True)[0]
    H = H.detach().numpy()
    return 0.5 * (H + H.T)  # symmetrize away float round-off asymmetry


@dataclass
class ConfigAnalysis:
    name: str
    a: list
    n_nodes: int
    converged: bool
    grad_norm: float
    energy: float
    u_flat: list           # equilibrium strain DOFs -- needed for warm-starting / further analysis
    shaft_endpoint: list
    magnet_centre: list
    measured_tip: list
    p_nodes: list                 # (n_nodes,3) -- the reconstructed beam "path"
    jacobian: list                # (3,4)
    singular_values: list         # len 3 (or min(3,4))
    U: list                       # (3,3) output-space directions
    Vt: list                      # (3,4) (well, (min(3,4),4)) input-space directions
    eig_H_uu: list                # sorted ascending, len n_dof
    min_eig_H_uu: float
    max_eig_H_uu: float
    condition_number_H_uu: float
    is_stable_minimum: bool       # min_eig_H_uu > stability_tol
    eig_JJt: list                 # (3,) eigenvalues of J J^T
    eig_JtJ: list                 # (4,) eigenvalues of J^T J
    wall_solve_s: float
    wall_jacobian_s: float
    wall_hessian_s: float


STABILITY_TOL = 1e-8  # H_uu eigenvalues below this are treated as non-positive/ambiguous


def analyze_configuration(name: str, a, *, frame, p0, q0, m_body, m0_fixed,
                           n_nodes: int = N_NODES_DEFAULT, u0: np.ndarray | None = None) -> ConfigAnalysis:
    a = np.asarray(a, dtype=float)
    r_src, m_src = get_r_m_src(a, frame, m_body)

    t0 = time.time()
    res = solve_equilibrium(L=a[3], p0=p0, q0=q0, r_src=r_src, m_src=m_src, u0=u0, n_nodes=n_nodes)
    wall_solve = time.time() - t0

    t0 = time.time()
    J = implicit_tip_jacobian_a(
        res.u_flat, a, p0=p0, q0=q0, base_r=frame.base_r, e_forward=frame.e_forward,
        e_lateral=frame.e_lateral, e_normal=frame.e_normal, m0_fixed=m0_fixed, n_nodes=n_nodes,
    )
    wall_jac = time.time() - t0

    U, S, Vt = np.linalg.svd(J, full_matrices=False)

    t0 = time.time()
    H_uu = dense_hessian_uu(res.u_flat, a, p0=p0, q0=q0, base_r=frame.base_r, e_forward=frame.e_forward,
                             e_lateral=frame.e_lateral, e_normal=frame.e_normal, m0_fixed=m0_fixed, n_nodes=n_nodes)
    wall_hess = time.time() - t0
    eig_H = np.linalg.eigvalsh(H_uu)  # ascending, H_uu is symmetric by construction

    eig_JJt = np.linalg.eigvalsh(J @ J.T)
    eig_JtJ = np.linalg.eigvalsh(J.T @ J)

    return ConfigAnalysis(
        name=name, a=a.tolist(), n_nodes=n_nodes, converged=res.converged, grad_norm=res.grad_norm,
        energy=res.energy, u_flat=res.u_flat.tolist(),
        shaft_endpoint=res.shaft_endpoint.tolist(), magnet_centre=res.magnet_centre.tolist(),
        measured_tip=res.measured_tip.tolist(), p_nodes=res.p_nodes.tolist(), jacobian=J.tolist(),
        singular_values=S.tolist(), U=U.tolist(), Vt=Vt.tolist(), eig_H_uu=eig_H.tolist(),
        min_eig_H_uu=float(eig_H.min()), max_eig_H_uu=float(eig_H.max()),
        condition_number_H_uu=float(eig_H.max() / max(eig_H.min(), 1e-300)),
        is_stable_minimum=bool(eig_H.min() > STABILITY_TOL),
        eig_JJt=eig_JJt.tolist(), eig_JtJ=eig_JtJ.tolist(),
        wall_solve_s=wall_solve, wall_jacobian_s=wall_jac, wall_hessian_s=wall_hess,
    )


def energy_scan_along_eigvec(u_star, a0, eigvec, *, frame, p0, q0, m0_fixed, n_nodes,
                              amplitudes=None) -> dict:
    """1-D energy landscape E(u* + t*eigvec) vs t, to visualise the
    equilibrium as a genuine local minimum along one eigendirection of
    H_uu (rather than only asserting it from the eigenvalue's sign)."""
    if amplitudes is None:
        amplitudes = np.linspace(-0.5, 0.5, 41)
    eigvec = eigvec / (np.linalg.norm(eigvec) + 1e-300)
    energies = []
    for t in amplitudes:
        u_t = torch.tensor(u_star + t * eigvec, dtype=torch.float64)
        a_t = torch.tensor(a0, dtype=torch.float64)
        with torch.no_grad():
            E = energy_from_u_a(u_t, a_t, p0=p0, q0=q0, base_r=frame.base_r, e_forward=frame.e_forward,
                                 e_lateral=frame.e_lateral, e_normal=frame.e_normal, m0_fixed=m0_fixed,
                                 n_nodes=n_nodes)
        energies.append(float(E))
    return {"amplitudes": amplitudes.tolist(), "energies": energies}


def sweep_named_configs(n_nodes: int = N_NODES_DEFAULT) -> list[ConfigAnalysis]:
    plant = build_plant()
    frame = planar_frame(plant)
    p0 = frame.base_r
    q0 = np.asarray(plant.model.base.q0_ur, dtype=float)
    m0_fixed = compute_m0_fixed(frame, plant.m_body)

    results = []
    for name, a in NAMED_CONFIGS.items():
        res = analyze_configuration(name, a, frame=frame, p0=p0, q0=q0, m_body=plant.m_body,
                                      m0_fixed=m0_fixed, n_nodes=n_nodes)
        print(f"[{name}] converged={res.converged} energy={res.energy:.6e} "
              f"singular_values={np.round(res.singular_values, 5)} "
              f"min_eig_H_uu={res.min_eig_H_uu:.3e} stable={res.is_stable_minimum}")
        results.append(res)
    return results, frame, p0, q0, plant.m_body, m0_fixed


def sweep_L_at_fixed(r_m: float, alpha_deg: float, phi_deg: float = 0.0,
                      n_points: int = 25, n_nodes: int = N_NODES_DEFAULT) -> list[ConfigAnalysis]:
    """Continuation sweep across L at a fixed (r, alpha, phi) -- warm-
    started from the previous L so the solver stays on the same
    equilibrium branch throughout, exactly the methodology used
    elsewhere in this project's branch-consistency checks."""
    plant = build_plant()
    frame = planar_frame(plant)
    p0 = frame.base_r
    q0 = np.asarray(plant.model.base.q0_ur, dtype=float)
    m0_fixed = compute_m0_fixed(frame, plant.m_body)
    phi = np.deg2rad(phi_deg)
    p_forward, p_lateral = r_m * np.cos(phi), r_m * np.sin(phi)
    alpha = np.deg2rad(alpha_deg)

    L_vals = np.linspace(L_MIN_M, L_MAX_M, n_points)
    results = []
    u0 = None
    for L in L_vals:
        a = [p_forward, p_lateral, alpha, L]
        name = f"L={L*1000:.1f}mm"
        res = analyze_configuration(name, a, frame=frame, p0=p0, q0=q0, m_body=plant.m_body,
                                      m0_fixed=m0_fixed, n_nodes=n_nodes, u0=u0)
        u0 = np.array(res.u_flat)  # warm-start the next L from this one -- branch-consistent continuation
        results.append(res)
    return results


def plot_singular_values(results: list[ConfigAnalysis], out_path: Path) -> None:
    names = [r.name for r in results]
    S = np.array([r.singular_values + [0.0] * (3 - len(r.singular_values)) for r in results])
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(names)), 5))
    for k in range(S.shape[1]):
        ax.bar(x + (k - 1) * width, S[:, k], width, label=f"$\\sigma_{k+1}$")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("singular value of J = d(tip)/da")
    ax.set_title("Actuation Jacobian singular values per configuration", fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_hessian_spectrum(results: list[ConfigAnalysis], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(results)), 5))
    for i, r in enumerate(results):
        eigs = np.array(r.eig_H_uu)
        colors = np.where(eigs > STABILITY_TOL, "tab:blue", "tab:red")
        ax.scatter([i] * len(eigs), np.abs(eigs), c=colors, s=10, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([r.name for r in results], rotation=45, ha="right")
    ax.set_ylabel("|eigenvalue of H_uu| (log scale)")
    ax.set_title("Equilibrium Hessian spectrum per configuration\n(red = non-positive -> not a stable minimum)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_energy(results: list[ConfigAnalysis], out_path: Path) -> None:
    names = [r.name for r in results]
    energies = [r.energy for r in results]
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(names)), 5))
    ax.bar(names, energies, color="tab:green")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("total energy at equilibrium (scaled units, see energy_from_u_a)")
    ax.set_title("Equilibrium energy per configuration")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_paths(results: list[ConfigAnalysis], out_path: Path) -> None:
    """The literal beam-centreline 'paths' plus the three tip points,
    overlaid for every configuration in the sweep (projected to the
    base XY plane, which is where all bending happens by construction --
    see common.py's PlanarFrame)."""
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = matplotlib.colormaps["viridis"]
    for i, r in enumerate(results):
        p = np.array(r.p_nodes)
        color = cmap(i / max(1, len(results) - 1))
        ax.plot(p[:, 0] * 1000, p[:, 1] * 1000, "-o", color=color, markersize=2, label=r.name)
        mc = np.array(r.magnet_centre) * 1000
        mt = np.array(r.measured_tip) * 1000
        ax.plot([p[-1, 0] * 1000, mt[0]], [p[-1, 1] * 1000, mt[1]], "--", color=color, linewidth=2)
        ax.scatter([mt[0]], [mt[1]], color=color, marker="D", s=30)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Beam paths + rigid tip-magnet extension\n"
                 "(solid=shaft centreline, dashed=magnet extension, diamond=measured_tip)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_energy_scan(scan: dict, out_path: Path, label: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(scan["amplitudes"], scan["energies"], "-o", markersize=3)
    ax.set_xlabel("perturbation amplitude t (u = u* + t*eigvec)")
    ax.set_ylabel("total energy (scaled units)")
    ax.set_title(f"1D energy scan along {label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print(f"Domain: r in [{R_MIN_M*1000:.0f},{R_MAX_M*1000:.0f}]mm, "
          f"phi in [{PHI_MIN_DEG},{PHI_MAX_DEG}]deg, alpha in [{ALPHA_MIN_DEG},{ALPHA_MAX_DEG}]deg, "
          f"L in [{L_MIN_M*1000:.0f},{L_MAX_M*1000:.0f}]mm")

    results, frame, p0, q0, m_body, m0_fixed = sweep_named_configs(n_nodes=N_NODES_DEFAULT)

    with open(OUT_DIR / "named_configs_analysis.json", "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    plot_singular_values(results, OUT_DIR / "singular_values.png")
    plot_hessian_spectrum(results, OUT_DIR / "hessian_spectrum.png")
    plot_energy(results, OUT_DIR / "energy_per_config.png")
    plot_paths(results, OUT_DIR / "beam_paths.png")

    # Energy scan at the softest and a mid-range configuration, along
    # their own softest (min) and stiffest (max) H_uu eigendirections.
    for target_name in ["worst_combo", "short_L"]:
        target = next(r for r in results if r.name == target_name)
        a = np.array(target.a)
        u_star = np.array(target.u_flat)
        H_uu = dense_hessian_uu(u_star, a, p0=p0, q0=q0, base_r=frame.base_r, e_forward=frame.e_forward,
                                 e_lateral=frame.e_lateral, e_normal=frame.e_normal, m0_fixed=m0_fixed,
                                 n_nodes=N_NODES_DEFAULT)
        eigvals, eigvecs = np.linalg.eigh(H_uu)
        soft_vec, stiff_vec = eigvecs[:, 0], eigvecs[:, -1]

        scan_soft = energy_scan_along_eigvec(u_star, a, soft_vec, frame=frame, p0=p0, q0=q0,
                                              m0_fixed=m0_fixed, n_nodes=N_NODES_DEFAULT)
        scan_stiff = energy_scan_along_eigvec(u_star, a, stiff_vec, frame=frame, p0=p0, q0=q0,
                                               m0_fixed=m0_fixed, n_nodes=N_NODES_DEFAULT)
        plot_energy_scan(scan_soft, OUT_DIR / f"energy_scan_{target_name}_soft.png",
                          f"{target_name} softest eigvec (lambda={eigvals[0]:.3e})")
        plot_energy_scan(scan_stiff, OUT_DIR / f"energy_scan_{target_name}_stiff.png",
                          f"{target_name} stiffest eigvec (lambda={eigvals[-1]:.3e})")

    print(f"\nWrote analysis + plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
