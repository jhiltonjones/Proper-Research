"""Phase 8D: a homocentric (coaxial) pair of finite-tip-magnet catheters,
modelled as a MECHANICALLY COUPLED PAIR -- Tube #1 (inner, smaller) and
Tube #2 (outer, larger) are treated as rigidly bonded, no-slip, wherever
they overlap (per the task's explicit "mechanically coupled pair, no need
to model friction" instruction), not as two independently-solved beams.
See STAGE2D_DUAL_CATHETER_GUIDE.md for the full physics/data-flow
explanation, parameter provenance (now the actual uploaded HVS-MRC paper,
not an adjacent-paper stand-in), and why this replaces the earlier
independent-beams version of this file.

PHYSICAL PICTURE
-----------------
Tube #1 is longer (it is advanced further out, per the task's original
"inner catheter advanced through the outer one" framing) than Tube #2.
Over [0, L_outer] BOTH tubes are present and bonded (one combined
cross-section, bending stiffness = EI_1+EI_2, GJ_1+GJ_2 -- the standard,
textbook no-slip composite-beam superposition for two concentric bonded
tubes sharing a neutral axis). Over (L_outer, L_inner] only Tube #1
remains (stiffness = EI_1, GJ_1 alone) -- Tube #1's own free extension
beyond Tube #2's physical end. This is ONE continuous Cosserat chain
with a position-dependent (two-zone) stiffness, not two separate chains:
exactly analogous to Stage 2B's bimaterial wire/composite-tip beam in
this same project (precedent reused conceptually, not by import, since
that code is hard-wired to its own specific two-material instrument).

Each tube's own internal tip magnet (ITM) sits at THAT tube's own
terminal node along the ONE shared chain -- Tube #2's ITM at the
INTERIOR node reached after L_outer, Tube #1's ITM at the final tip after
L_inner -- each rigidly extended from its own node by the SAME
tip_magnet_pose-style offset used in the single-catheter Stage 2C model
(the magnet's own span is treated as a rigid, non-bending offset, not an
extra flexible segment -- the same convention Stage 2C already uses, now
applied at an interior node as well as the final one).

NOT modelled, by explicit instruction: friction between the two tubes
(assumed perfectly bonded, not slipping) and any force needed to
constrain Tube #1's exposed section to stay inside Tube #2's lumen where
they overlap (the bonding IS the constraint, here, not contact).
"""
from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch

_ORIGINAL_REPO_ROOT = Path("/Users/jackhilton-jones/Proper-Research")
if str(_ORIGINAL_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_REPO_ROOT))
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from proper_research.learning.phase8_freespace_surrogate.scripts.reconstruct import (
    _quat_to_R_t, _quat_mul_t, _quat_exp_body_t,
)
from proper_research.learning.phase8c_tipmagnet_catheter.scripts.reference_model import (
    a_to_rsrc_msrc_torch, _as_t, MU0_OVER_4PI,
)
from proper_research.simulation.simulations.ik_convertor import find_initial_joint_state
from instrument_spec_dual import INNER_SHAFT, OUTER_SHAFT, INNER_MAGNET, OUTER_MAGNET, EPM

# Discretisation: segments in the (bonded, overlap) zone and in the
# inner-only free-extension zone. Kept modest (interactive-investigation
# scale, same reasoning as the Stage 2C SVD/eigenvalue tool) -- not a
# dataset-labelling pipeline.
N_SEG_OVERLAP = 14
N_SEG_INNER_ONLY = 10
E1 = torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64)
# Energies here are ~1e-8 J, so gradients are tiny in absolute terms: an
# UNSOLVED straight beam already has |grad| ~ 1.6e-7. Solved states reach ~1e-13.
GRAD_NORM_TOL = 1e-11


def _combined_K(spec_a, spec_b) -> torch.Tensor:
    GJ = _as_t(spec_a.GJ + spec_b.GJ)
    EI = _as_t(spec_a.EI + spec_b.EI)
    return torch.stack([GJ, EI, EI])


def _single_K(spec) -> torch.Tensor:
    return torch.stack([_as_t(spec.GJ), _as_t(spec.EI), _as_t(spec.EI)])


def segment_plan(L_outer: float, L_inner: float):
    """Per-segment ds and stiffness-diag for the combined chain: first
    N_SEG_OVERLAP segments span [0, L_outer] with the COMBINED (bonded)
    stiffness, the remaining N_SEG_INNER_ONLY span (L_outer, L_inner]
    with Tube #1's stiffness alone."""
    if not (0.0 < L_outer < L_inner):
        raise ValueError(f"require 0 < L_outer < L_inner; got L_outer={L_outer}, L_inner={L_inner}")
    ds_overlap = L_outer / N_SEG_OVERLAP
    ds_inner_only = (L_inner - L_outer) / N_SEG_INNER_ONLY
    K_overlap = _combined_K(INNER_SHAFT, OUTER_SHAFT)
    K_inner_only = _single_K(INNER_SHAFT)
    ds_list = [ds_overlap] * N_SEG_OVERLAP + [ds_inner_only] * N_SEG_INNER_ONLY
    K_list = [K_overlap] * N_SEG_OVERLAP + [K_inner_only] * N_SEG_INNER_ONLY
    return ds_list, K_list


def tip_magnet_pose(p_node: torch.Tensor, R_node: torch.Tensor, magnet_spec):
    """Same rigid-extension convention as Stage 2C's tip_magnet_pose:
    the magnet's own span is a rigid, non-bending offset from whichever
    node is its tube's own terminal point along the shared chain (zero-
    length attachment, same idealisation as Stage 2C)."""
    axial_world = R_node @ E1
    half_mag = _as_t(0.5 * magnet_spec.length_m)
    full_mag = _as_t(magnet_spec.length_m)
    magnet_centre = p_node + half_mag * axial_world
    measured_tip = p_node + full_mag * axial_world
    return magnet_centre, measured_tip, axial_world


def tip_magnet_energy(p_node: torch.Tensor, R_node: torch.Tensor, magnet_spec, *, r_src, m_src) -> torch.Tensor:
    magnet_centre, _tip, _axial = tip_magnet_pose(p_node, R_node, magnet_spec)
    r_src_t = _as_t(r_src)
    m_src_t = _as_t(m_src)
    R_vec = magnet_centre - r_src_t
    Rnorm = torch.sqrt(torch.sum(R_vec * R_vec) + 1e-24)
    Rhat = R_vec / Rnorm
    mdot = torch.dot(Rhat, m_src_t)
    B = MU0_OVER_4PI / (Rnorm ** 3) * (3.0 * mdot * Rhat - m_src_t)
    m_axis_body = _as_t(magnet_spec.magnetization_axis_body)
    moment_mag = _as_t(magnet_spec.moment_a_m2)
    m_tip_world = moment_mag * (R_node @ m_axis_body)
    return -torch.dot(m_tip_world, B)


def integrate_combined(u_flat: torch.Tensor, ds_list, *, p0, q0):
    """ONE Cosserat chain, per-segment ds (NOT uniform, unlike
    reference_model.py's integrate_pq_single) -- reuses the exact same
    quaternion recurrence (_quat_to_R_t/_quat_mul_t/_quat_exp_body_t,
    imported unchanged from reconstruct.py) but written fresh here since
    reference_model.py's version hard-codes uniform ds = L/(n_nodes-1)
    for one instrument, not a two-zone combined chain. Returns the full
    node list (for plotting the path) plus the pose at the overlap/inner-
    only boundary node (Tube #2's own terminal pose) and at the final tip
    (Tube #1's own terminal pose)."""
    n_seg = len(ds_list)
    u_seg = u_flat.reshape(n_seg, 3)
    p0_t = _as_t(p0)
    q0_t = _as_t(q0).unsqueeze(0)

    p_list = [p0_t]
    q_cur = q0_t
    R_boundary, p_boundary = None, None
    for i in range(n_seg):
        ds_i = _as_t(ds_list[i])
        R_i = _quat_to_R_t(q_cur)[0]
        p_next = p_list[-1] + ds_i * (R_i @ E1)
        p_list.append(p_next)
        dq = _quat_exp_body_t(u_seg[i].unsqueeze(0), ds_i.unsqueeze(0))
        q_cur = _quat_mul_t(q_cur, dq)
        if i == N_SEG_OVERLAP - 1:
            p_boundary = p_list[-1]
            R_boundary = _quat_to_R_t(q_cur)[0]
    p = torch.stack(p_list, dim=0)
    R_tip = _quat_to_R_t(q_cur)[0]
    return p, p[-1], R_tip, p_boundary, R_boundary


def shaft_elastic_energy(u_flat: torch.Tensor, ds_list, K_list) -> torch.Tensor:
    n_seg = len(ds_list)
    u_seg = u_flat.reshape(n_seg, 3)
    W = torch.zeros((), dtype=torch.float64)
    for i in range(n_seg):
        W = W + 0.5 * torch.sum((u_seg[i] ** 2) * K_list[i]) * _as_t(ds_list[i])
    return W


def total_energy(u_flat: torch.Tensor, *, L_outer: float, L_inner: float, p0, q0, r_src, m_src) -> torch.Tensor:
    ds_list, K_list = segment_plan(L_outer, L_inner)
    p_nodes, p_tip, R_tip, p_boundary, R_boundary = integrate_combined(u_flat, ds_list, p0=p0, q0=q0)
    W_el = shaft_elastic_energy(u_flat, ds_list, K_list)
    W_outer = tip_magnet_energy(p_boundary, R_boundary, OUTER_MAGNET, r_src=r_src, m_src=m_src)
    W_inner = tip_magnet_energy(p_tip, R_tip, INNER_MAGNET, r_src=r_src, m_src=m_src)
    return W_el + W_outer + W_inner


@dataclass
class CoupledSolveResult:
    u_flat: np.ndarray
    p_nodes: np.ndarray            # full combined-chain centreline (the one "path")
    n_seg_overlap: int              # how many of p_nodes' segments are in the bonded/overlap zone
    outer_node: np.ndarray          # Tube #2's own terminal node (interior point of the chain)
    outer_magnet_centre: np.ndarray
    outer_measured_tip: np.ndarray
    inner_node: np.ndarray           # == p_nodes[-1], Tube #1's own terminal node
    inner_magnet_centre: np.ndarray
    inner_measured_tip: np.ndarray
    energy: float
    grad_norm: float
    converged: bool


def solve_coupled_equilibrium(
    *, L_outer: float, L_inner: float, p0, q0, r_src, m_src,
    u0: np.ndarray | None = None, max_iter: int = 300,
    tol_grad: float = 1e-18, u_scale: float = 30.0, energy_scale: float = 1e-8,
) -> CoupledSolveResult:
    """Same torch-LBFGS equilibrium solve and the SAME nondimensionalisation
    (u_scale/energy_scale) as reference_model.py's solve_equilibrium, for
    the reason documented there (the raw problem is badly conditioned for
    a generic optimiser) -- applied here to the combined two-zone chain's
    total_energy instead of the single-instrument one."""
    n_seg = N_SEG_OVERLAP + N_SEG_INNER_ONLY
    n_dof = 3 * n_seg
    if u0 is None:
        u0 = np.zeros(n_dof)
    z = torch.tensor(np.asarray(u0, dtype=float) / u_scale, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=max_iter, tolerance_grad=tol_grad,
                             tolerance_change=1e-16, line_search_fn="strong_wolfe")

    def energy_scaled(z_):
        u_ = z_ * u_scale
        E = total_energy(u_, L_outer=L_outer, L_inner=L_inner, p0=p0, q0=q0, r_src=r_src, m_src=m_src)
        return E / energy_scale

    def closure():
        opt.zero_grad()
        E = energy_scaled(z)
        E.backward()
        return E

    opt.step(closure)

    u = z.detach() * u_scale
    with torch.no_grad():
        E_final = total_energy(u, L_outer=L_outer, L_inner=L_inner, p0=p0, q0=q0, r_src=r_src, m_src=m_src)
    u_check = u.clone().requires_grad_(True)
    E_check = total_energy(u_check, L_outer=L_outer, L_inner=L_inner, p0=p0, q0=q0, r_src=r_src, m_src=m_src)
    grad = torch.autograd.grad(E_check, u_check)[0]
    grad_norm = float(torch.linalg.norm(grad))

    ds_list, _K_list = segment_plan(L_outer, L_inner)
    with torch.no_grad():
        p_nodes, p_tip, R_tip, p_boundary, R_boundary = integrate_combined(u, ds_list, p0=p0, q0=q0)
        outer_centre, outer_tip, _ = tip_magnet_pose(p_boundary, R_boundary, OUTER_MAGNET)
        inner_centre, inner_tip, _ = tip_magnet_pose(p_tip, R_tip, INNER_MAGNET)

    return CoupledSolveResult(
        u_flat=u.numpy().copy(), p_nodes=p_nodes.numpy().copy(), n_seg_overlap=N_SEG_OVERLAP,
        outer_node=p_boundary.numpy().copy(), outer_magnet_centre=outer_centre.numpy().copy(),
        outer_measured_tip=outer_tip.numpy().copy(),
        inner_node=p_tip.numpy().copy(), inner_magnet_centre=inner_centre.numpy().copy(),
        inner_measured_tip=inner_tip.numpy().copy(),
        energy=float(E_final), grad_norm=grad_norm, converged=grad_norm < GRAD_NORM_TOL,
    )


@dataclass
class DualConfig:
    """The shared external-field actuation input (one EPM, one robot, so
    both tubes see the same field) plus the two tube lengths. L_outer
    must stay < L_inner (Tube #1 extends past Tube #2, per the task's
    physical picture)."""
    p_forward: float
    p_lateral: float
    alpha_rad: float
    L_inner: float
    L_outer: float


@dataclass
class DualSolveResult:
    coupled: CoupledSolveResult
    r_src: np.ndarray
    m_src: np.ndarray
    q_joints_rad: np.ndarray
    ik_converged: bool
    ik_position_error_m: float
    ik_orientation_error_rad: float


def epm_m0_fixed(frame, unit_m_dir_body=(-1.0, 0.0, 0.0)):
    """R0 such that R0 @ (unit_m_dir_body * EPM.moment) points along
    -e_forward (alpha=0 pose) -- the SAME construction as the single-
    catheter model's compute_m0_fixed, but scaled to THIS module's own
    EPM (Table II: 30mm/30mm/1.45T), not the unrelated existing project's
    external-magnet convention (plant.m_body)."""
    from scipy.spatial.transform import Rotation as ScipyRot
    m_body = np.asarray(unit_m_dir_body, dtype=float) * EPM.moment_a_m2
    m_dir = m_body / np.linalg.norm(m_body)
    aim_dir = -frame.e_forward
    R0, _ = ScipyRot.align_vectors([aim_dir], [m_dir])
    return R0.apply(m_body)


def solve_dual(cfg: DualConfig, *, frame, p0, q0, m0_fixed,
               u0: np.ndarray | None = None, q_seed: np.ndarray | None = None) -> DualSolveResult:
    a_t = torch.tensor([cfg.p_forward, cfg.p_lateral, cfg.alpha_rad, 0.0], dtype=torch.float64)
    r_src_t, m_src_t = a_to_rsrc_msrc_torch(a_t, base_r=frame.base_r, e_forward=frame.e_forward,
                                             e_lateral=frame.e_lateral, e_normal=frame.e_normal,
                                             m0_fixed=m0_fixed)
    r_src = r_src_t.numpy()
    m_src = m_src_t.numpy()

    res = solve_coupled_equilibrium(L_outer=cfg.L_outer, L_inner=cfg.L_inner, p0=p0, q0=q0,
                                     r_src=r_src, m_src=m_src, u0=u0)

    from proper_research.learning.phase8_freespace_surrogate.scripts.common import a_to_p7
    m_body_dummy = np.array([-1.0, 0.0, 0.0]) * EPM.moment_a_m2  # same unit direction convention as epm_m0_fixed
    a_np = np.array([cfg.p_forward, cfg.p_lateral, cfg.alpha_rad, cfg.L_inner])
    p7 = a_to_p7(a_np, frame, m_body_dummy)
    default_seed = np.array([0.0, -1.2, 1.4, -1.7, -1.57, 0.0])
    seed_candidates = [s for s in [q_seed, default_seed] if s is not None]
    seed_candidates += [
        np.array([0.5, -1.4, 1.6, -1.8, -1.57, -0.5]),
        np.array([-0.5, -1.0, 1.2, -1.6, -1.57, 0.5]),
    ]
    q_joints, ik_converged, ik_pos_err, ik_ori_err = np.full(6, np.nan), False, float("nan"), float("nan")
    for seed_try in seed_candidates:
        try:
            state0, ik_result = find_initial_joint_state(p7[0:6], cfg.L_inner, seed_try)
            q_joints = state0[:6]
            ik_converged = bool(ik_result.converged)
            ik_pos_err = float(ik_result.final_position_error_m)
            ik_ori_err = float(ik_result.final_orientation_error_rad)
            break
        except RuntimeError:
            continue
    if not ik_converged:
        print("[solve_dual] IK did not converge for this configuration with any fallback seed.")

    return DualSolveResult(
        coupled=res, r_src=r_src, m_src=m_src, q_joints_rad=q_joints, ik_converged=ik_converged,
        ik_position_error_m=ik_pos_err, ik_orientation_error_rad=ik_ori_err,
    )


__all__ = [
    "N_SEG_OVERLAP", "N_SEG_INNER_ONLY", "segment_plan", "integrate_combined",
    "total_energy", "solve_coupled_equilibrium", "CoupledSolveResult",
    "DualConfig", "DualSolveResult", "solve_dual", "epm_m0_fixed",
]
