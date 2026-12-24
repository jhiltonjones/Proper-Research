"""Phase 8D: a joint-space MPC over the mechanically coupled dual-catheter
pair -- an 8-dimensional configuration z = [q1..q6 (rad, UR robot joints
carrying the external magnet), L_inner (m), L_outer (m)] -- that drives
BOTH catheter tips (inner + outer) along a prescribed path.

WHY THIS IS A NEW, SEPARATE MODULE AND NOT A SUBCLASS OF THE EXISTING
proper_research/controllers/mpc_delay_aware/delay_aware_mpc.py FRAMEWORK
--------------------------------------------------------------------------
The user asked to "extend" that framework "but do not overwrite" it. A
careful read of that framework (delay_aware_mpc.py, stagewise_task_
nullspace.py, insertion_anchor_mpc.py, beam_jacobian_providers.py) found
its 7-dimensional state [q1..q6, L] and 3-row tip-only output are NOT a
parameter -- they are hard-coded as literals in the BASE class itself,
not just in subclasses:

  - delay_aware_mpc.py: `stage_rows = slice(j * self.n, j * self.n + 6)`
    appears at (at least) 6 separate call sites in the base class body
    (lines ~502, 587, 725, 849, 910, 1107) -- the "+6" assumes exactly 6
    joint rows followed by exactly 1 insertion row, for every stage.
  - stagewise_task_nullspace.py builds its task/nullspace projectors as
    fixed (N,7,7) arrays and its Jacobian schedule as (-1,3,7).
  - The beam-model adapter composing robot FK with the beam model
    (beam_jacobian_providers.py) declares a fixed `output_indices=(0,1,
    2,3,4,5)` -- 6 rows (one tip's position+tangent), not expandable to
    two tips without changing that declaration and everything reading it.
  - stagewise_task_nullspace.py's own code comment (around line 152-167)
    documents a REAL, previously-shipped bug where a subclass overriding
    `_dynamic_qp_terms_exec` without calling `super()` silently dropped
    several cost terms for an unknown period live on hardware -- this
    framework has a demonstrated history of subtle breakage from exactly
    this kind of "extend by subclassing" approach.

Going from 7->9 states and 3->6 output rows ("6 robot joints and 2
insertion lengths... control 2 catheters") would therefore require
editing literals inside the BASE class itself -- which every existing
single-catheter controller depends on -- directly conflicting with "do
not overwrite this." Instead, this file is new, additive code, at the
new problem size, that mirrors the REAL framework's architecture and
conventions where that carries real value:
  - same QP solver (OSQP), same style of condensed linear-MPC QP
    (track a locally-linearized affine output prediction over a short
    horizon, regularise input magnitude and input RATE);
  - same UR forward-kinematics/geometric-Jacobian utility
    (proper_research.hardware.ur_magnet_ik_jacobian_validation, the
    exact module the real framework's beam_jacobian_providers.py uses);
  - same one-time IK bootstrap pattern as dual_catheter_model.py's
    solve_dual (reusing proper_research.simulation.simulations.
    ik_convertor.find_initial_joint_state) to seed the initial joint
    state only -- not used inside the control loop itself.

It reuses, UNCHANGED: this project's phase8d coupled-pair beam physics
(dual_catheter_model.py's solve_coupled_equilibrium), the real UR
forward-kinematics/Jacobian utility, and the real IK bootstrap helper.
It does not import, subclass, or modify anything under
proper_research/controllers/mpc_delay_aware/.

WHAT IS SIMPLIFIED, AND WHY, RELATIVE TO THE REAL FRAMEWORK
--------------------------------------------------------------------------
This is an OFFLINE TEST of the dual-catheter MPC *idea*, not a
replacement for the real framework's hardware-facing machinery:
  - No process isolation, worker subprocess, or 70ms real-time deadline
    -- there is no real robot here to miss a deadline against.
  - No delay-sample compensation (the real framework's `delay_samples`
    mechanism) -- irrelevant without real communication/compute latency.
  - The output Jacobian is obtained by FINITE DIFFERENCE on the genuine
    nonlinear beam-equilibrium solve (see `linearize()`), chained with
    the EXACT analytic UR geometric Jacobian for the q-dependence (no
    finite-differencing of the robot kinematics itself) -- not the real
    framework's precomputed, implicit-equilibrium-derivative "schedule."
    This is adequate for a short offline demonstration run (a handful of
    extra beam-equilibrium solves per step, not a 70ms budget) but would
    be far too slow for the real controller's live loop.
  - The horizon uses ONE frozen Jacobian (re-linearized once per actual
    timestep, held constant across the horizon stages) -- a standard,
    well-justified simplification for a short horizon against a slowly-
    moving reference, but simpler than the real framework's per-stage
    schedule of distinct Jacobians.
  - The "plant" being driven in the simulation loop IS this same forward
    model (there is no independent, higher-fidelity physics engine to
    simulate against) -- this tests the CONTROLLER's logic (does the QP
    correctly drive the state to track a path within its own model), not
    robustness to model mismatch between controller and plant.

Run: python3 dual_catheter_mpc_sim.py
Outputs land in runs/phase8d_dual_catheter_overlap/mpc_sim/.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ORIGINAL_REPO_ROOT = Path("/Users/jackhilton-jones/Proper-Research")
if str(_ORIGINAL_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_REPO_ROOT))
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import json
from dataclasses import dataclass, replace

import numpy as np
import torch
import scipy.sparse as sp
import osqp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from proper_research.hardware import ur_magnet_ik_jacobian_validation as urik
from proper_research.simulation.simulations.ik_convertor import find_initial_joint_state
from proper_research.learning.phase8_freespace_surrogate.scripts.common import (
    build_plant, planar_frame, a_to_p7,
)
from dual_catheter_model import (
    DualConfig, solve_coupled_equilibrium, a_to_rsrc_msrc_torch, epm_m0_fixed,
)
from instrument_spec_dual import EPM

OUT_DIR = _ORIGINAL_REPO_ROOT / "proper_research/learning/runs/phase8d_dual_catheter_overlap/mpc_sim"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NZ = 8   # [q1..q6 (rad), L_inner (m), L_outer (m)]
NY = 6   # [inner_tip_xyz (m), outer_tip_xyz (m)]

# Fixed flange-to-magnet transform: SAME default as ik_convertor.
# find_initial_joint_state (tcp_to_magnet_pose6 = [0,0,-0.044,0,0,0], zero
# rotation) -- reused here, not reinvented, so q0 and q_to_output() agree
# on exactly the same magnet-mounting convention.
_ACTIVE_TCP_POSE6 = np.zeros(6)
_TCP_TO_MAGNET_POSE6 = np.array([0.0, 0.0, -0.044, 0.0, 0.0, 0.0])
_CFG = replace(urik.CONFIG, debug_enabled=False)
_DH = urik.corrected_dh_from_config(_CFG)
_T_F_M = urik.pose6_to_T(_ACTIVE_TCP_POSE6) @ urik.pose6_to_T(_TCP_TO_MAGNET_POSE6)

# ASSUMED (not read from real hardware calibration, flagged explicitly,
# see module docstring point 6): the EPM's magnetisation axis is aligned
# with the magnet frame's own local +Z axis.
_M_BODY_AXIS_LOCAL = np.array([0.0, 0.0, 1.0])


def q_to_r_src_m_src(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics q -> (external magnet position, dipole moment
    vector), both in the robot base frame {R} -- the SAME frame as
    dual_catheter_model.py's p0/frame.base_r (confirmed: find_initial_
    joint_state's IK target is built in exactly this frame)."""
    fk = urik.forward_kinematics(q, _DH, _T_F_M)
    r_src = fk.T_R_target[:3, 3].copy()
    R_fk = fk.T_R_target[:3, :3]
    m_src = (R_fk @ _M_BODY_AXIS_LOCAL) * EPM.moment_a_m2
    return r_src, m_src


def q_to_geometric_jacobian(q: np.ndarray) -> np.ndarray:
    return urik.geometric_jacobian(q, _DH, _T_F_M)


def q_to_output(q: np.ndarray, L_inner: float, L_outer: float, *, p0, q0_body, u0=None):
    """The one 'plant' call: q (6,) + two insertion lengths -> both
    catheters' measured tip positions, by composing FK (above) with the
    genuine coupled-pair beam equilibrium (dual_catheter_model.py,
    unchanged)."""
    r_src, m_src = q_to_r_src_m_src(q)
    res = solve_coupled_equilibrium(L_outer=L_outer, L_inner=L_inner, p0=p0, q0=q0_body,
                                     r_src=r_src, m_src=m_src, u0=u0)
    p_inner = np.asarray(res.inner_measured_tip)
    p_outer = np.asarray(res.outer_measured_tip)
    return p_inner, p_outer, res


# ---------------------------------------------------------------------------
# Reference path: generated by smoothly sweeping the REDUCED actuation
# parameterisation (p_forward, p_lateral, alpha, L_inner, L_outer) --
# exactly dual_catheter_model.py's own DualConfig space -- and recording
# the resulting feasible tip positions. This guarantees the path is
# physically reachable (it comes directly from valid equilibria), without
# needing to pre-compute a joint-space reference at every point -- the
# MPC only ever tracks tip OUTPUT positions, never a q reference.
# ---------------------------------------------------------------------------
N_PATH = 16
P_FORWARD_M = 0.060
P_LATERAL_M = 0.0
ALPHA_START_DEG, ALPHA_END_DEG = 20.0, 70.0
L_INNER_START_M, L_INNER_END_M = 0.022, 0.040
L_OUTER_START_M, L_OUTER_END_M = 0.014, 0.026


def generate_reference_path(frame, p0, q0_body, m0_fixed):
    alphas = np.deg2rad(np.linspace(ALPHA_START_DEG, ALPHA_END_DEG, N_PATH))
    l_inners = np.linspace(L_INNER_START_M, L_INNER_END_M, N_PATH)
    l_outers = np.linspace(L_OUTER_START_M, L_OUTER_END_M, N_PATH)

    inner_path, outer_path = [], []
    u0 = None
    for i in range(N_PATH):
        a_t = torch.tensor([P_FORWARD_M, P_LATERAL_M, alphas[i], 0.0], dtype=torch.float64)
        r_src_t, m_src_t = a_to_rsrc_msrc_torch(a_t, base_r=frame.base_r, e_forward=frame.e_forward,
                                                 e_lateral=frame.e_lateral, e_normal=frame.e_normal,
                                                 m0_fixed=m0_fixed)
        res = solve_coupled_equilibrium(L_outer=l_outers[i], L_inner=l_inners[i], p0=p0, q0=q0_body,
                                         r_src=r_src_t.numpy(), m_src=m_src_t.numpy(), u0=u0)
        if not res.converged:
            raise RuntimeError(f"reference path point {i} failed to converge")
        u0 = res.u_flat
        inner_path.append(np.asarray(res.inner_measured_tip))
        outer_path.append(np.asarray(res.outer_measured_tip))
    return (np.asarray(inner_path), np.asarray(outer_path), alphas[0], l_inners[0], l_outers[0])


def linearize(z: np.ndarray, *, p0, q0_body, u0=None,
              step_r_m: float = 1.0e-4, step_m: float | None = None, step_L_m: float = 1.0e-4):
    """Return (p_nom (6,), J (6,8), u0_nominal) at state z = [q(6), L_inner, L_outer].

    d(output)/d(r_src), d(output)/d(m_src), d(output)/dL_* are finite
    differenced on the real nonlinear beam-equilibrium solve. d(output)/dq
    is then obtained by CHAINING those with the exact analytic UR
    geometric Jacobian (q_to_geometric_jacobian) -- not by finite-
    differencing q directly, which would be numerically noisy here (a
    small dq induces only a tiny FK pose change, easily smaller than the
    equilibrium solver's own convergence tolerance)."""
    q, L_inner, L_outer = z[:6], float(z[6]), float(z[7])
    r_src0, m_src0 = q_to_r_src_m_src(q)
    if step_m is None:
        step_m = 1.0e-4 * EPM.moment_a_m2

    p_inner0, p_outer0, res0 = q_to_output(q, L_inner, L_outer, p0=p0, q0_body=q0_body, u0=u0)
    p_nom = np.concatenate([p_inner0, p_outer0])
    u_nom = res0.u_flat

    # d(output)/d(r_src), d(output)/d(m_src): perturb the FIELD directly
    # (bypassing q_to_r_src_m_src), reusing solve_coupled_equilibrium only.
    def out_given_field(r_src, m_src):
        res = solve_coupled_equilibrium(L_outer=L_outer, L_inner=L_inner, p0=p0, q0=q0_body,
                                         r_src=r_src, m_src=m_src, u0=u_nom)
        return np.concatenate([np.asarray(res.inner_measured_tip), np.asarray(res.outer_measured_tip)])

    J_r = np.zeros((6, 3))
    for k in range(3):
        dr = np.zeros(3); dr[k] = step_r_m
        J_r[:, k] = (out_given_field(r_src0 + dr, m_src0) - p_nom) / step_r_m

    J_m = np.zeros((6, 3))
    for k in range(3):
        dm = np.zeros(3); dm[k] = step_m
        J_m[:, k] = (out_given_field(r_src0, m_src0 + dm) - p_nom) / step_m

    J_L = np.zeros((6, 2))
    pi_Lp, po_Lp, _ = q_to_output(q, L_inner + step_L_m, L_outer, p0=p0, q0_body=q0_body, u0=u_nom)
    J_L[:, 0] = (np.concatenate([pi_Lp, po_Lp]) - p_nom) / step_L_m
    pi_Lp2, po_Lp2, _ = q_to_output(q, L_inner, L_outer + step_L_m, p0=p0, q0_body=q0_body, u0=u_nom)
    J_L[:, 1] = (np.concatenate([pi_Lp2, po_Lp2]) - p_nom) / step_L_m

    # Chain with the EXACT analytic UR Jacobian for the q-dependence.
    Jg = q_to_geometric_jacobian(q)          # (6,6): [linear(3,6); angular(3,6)]
    dr_dq = Jg[:3, :]                          # (3,6)
    dm_dq = np.zeros((3, 6))
    for i in range(6):
        omega_i = Jg[3:, i]
        dm_dq[:, i] = np.cross(omega_i, m_src0)

    J_q = J_r @ dr_dq + J_m @ dm_dq           # (6,6)
    J = np.concatenate([J_q, J_L], axis=1)     # (6,8)
    return p_nom, J, u_nom


# ---------------------------------------------------------------------------
# Linear MPC (OSQP), frozen Jacobian across the horizon.
# ---------------------------------------------------------------------------
HORIZON = 4
W_TRACK = 4.0e6        # on (m) position error -> errors of a few mm dominate
W_INPUT = 1.0
W_RATE = 4.0
V_JOINT_MAX = 0.05      # rad per MPC step
V_LENGTH_MAX = 0.003    # m per MPC step
Q_LIMIT = 2.5           # rad, symmetric box around 0 for simplicity (generous)
L_INNER_BOUNDS = (0.010, 0.050)
L_OUTER_BOUNDS = (0.008, 0.035)
L_GAP_MIN = 0.003        # L_inner - L_outer must stay >= this


def build_and_solve_qp(z_nom: np.ndarray, J: np.ndarray, p_nom: np.ndarray,
                        p_ref_horizon: np.ndarray, v_prev: np.ndarray) -> np.ndarray:
    """p_ref_horizon: (HORIZON, 6). Returns v0 (8,), the step to apply now."""
    N, nz, ny = HORIZON, NZ, NY

    L = np.zeros((N * nz, N * nz))
    for j in range(N):
        for i in range(j + 1):
            L[j * nz:(j + 1) * nz, i * nz:(i + 1) * nz] = np.eye(nz)

    Jblock = np.zeros((N * ny, N * nz))
    for j in range(N):
        Jblock[j * ny:(j + 1) * ny, j * nz:(j + 1) * nz] = J
    G = Jblock @ L                              # (N*ny, N*nz)

    C = np.concatenate([p_nom - p_ref_horizon[j] for j in range(N)])   # (N*ny,)

    Qbar = np.eye(N * ny) * W_TRACK
    P_track = 2.0 * G.T @ Qbar @ G
    q_track = 2.0 * G.T @ Qbar @ C

    P_u = 2.0 * W_INPUT * np.eye(N * nz)

    D = np.zeros((N * nz, N * nz))
    for j in range(N):
        D[j * nz:(j + 1) * nz, j * nz:(j + 1) * nz] = np.eye(nz)
        if j > 0:
            D[j * nz:(j + 1) * nz, (j - 1) * nz:j * nz] = -np.eye(nz)
    b = np.zeros(N * nz)
    b[:nz] = v_prev
    P_rate = 2.0 * W_RATE * D.T @ D
    q_rate = -2.0 * W_RATE * D.T @ b

    P = P_track + P_u + P_rate + np.eye(N * nz) * 1e-9
    q = q_track + q_rate

    # Constraints
    A_rows, l_rows, u_rows = [], [], []

    # (a) per-step rate box, directly on V
    A_rows.append(np.eye(N * nz))
    v_min = np.array([-V_JOINT_MAX] * 6 + [-V_LENGTH_MAX, -V_LENGTH_MAX])
    v_max = np.array([V_JOINT_MAX] * 6 + [V_LENGTH_MAX, V_LENGTH_MAX])
    l_rows.append(np.tile(v_min, N))
    u_rows.append(np.tile(v_max, N))

    # (b) absolute state box on cumulative state, via L
    z_min = np.array([-Q_LIMIT] * 6 + [L_INNER_BOUNDS[0], L_OUTER_BOUNDS[0]])
    z_max = np.array([Q_LIMIT] * 6 + [L_INNER_BOUNDS[1], L_OUTER_BOUNDS[1]])
    A_rows.append(L)
    l_rows.append(np.tile(z_min - z_nom, N))
    u_rows.append(np.tile(z_max - z_nom, N))

    # (c) L_inner - L_outer >= L_GAP_MIN, on cumulative state
    gap_sel = np.zeros(nz); gap_sel[6] = 1.0; gap_sel[7] = -1.0
    A_gap = np.zeros((N, N * nz))
    for j in range(N):
        A_gap[j, j * nz:(j + 1) * nz] = gap_sel
    gap_nom = z_nom[6] - z_nom[7]
    A_rows.append(A_gap)
    l_rows.append(np.full(N, L_GAP_MIN - gap_nom))
    u_rows.append(np.full(N, np.inf))

    A = np.concatenate(A_rows, axis=0)
    l = np.concatenate(l_rows)
    u = np.concatenate(u_rows)

    prob = osqp.OSQP()
    prob.setup(P=sp.csc_matrix(P), q=q, A=sp.csc_matrix(A), l=l, u=u,
               verbose=False, polish=True, eps_abs=1e-9, eps_rel=1e-9, max_iter=20000)
    result = prob.solve()
    if result.info.status not in ("solved", "solved inaccurate"):
        raise RuntimeError(f"OSQP failed: {result.info.status}")
    V = result.x
    return V[:nz]


def run_simulation():
    plant = build_plant()
    frame = planar_frame(plant)
    p0 = frame.base_r
    q0_body = np.asarray(plant.model.base.q0_ur, dtype=float)
    m0_fixed = epm_m0_fixed(frame)

    print("Generating reference path (reduced-parameterisation sweep)...")
    inner_ref, outer_ref, alpha0, L_inner0, L_outer0 = generate_reference_path(frame, p0, q0_body, m0_fixed)
    p_ref_full = np.concatenate([inner_ref, outer_ref], axis=1)   # (N_PATH, 6)

    print("Solving initial IK to seed q0...")
    m_body_dummy = np.array([-1.0, 0.0, 0.0]) * EPM.moment_a_m2
    p7_0 = a_to_p7(np.array([P_FORWARD_M, P_LATERAL_M, alpha0, L_inner0]), frame, m_body_dummy)
    seed = np.array([0.0, -1.2, 1.4, -1.7, -1.57, 0.0])
    state0, ik_result = find_initial_joint_state(p7_0[0:6], L_inner0, seed)
    if not ik_result.converged:
        raise RuntimeError("initial IK did not converge")
    q = state0[:6].copy()
    z = np.concatenate([q, [L_inner0, L_outer0]])
    print(f"q0 (deg) = {np.rad2deg(q)}")

    v_prev = np.zeros(NZ)
    u0 = None
    history = {"z": [z.copy()], "p_inner": [], "p_outer": [], "track_err_inner_mm": [], "track_err_outer_mm": []}

    for k in range(N_PATH):
        p_nom, J, u0 = linearize(z, p0=p0, q0_body=q0_body, u0=u0)
        p_inner_now, p_outer_now = p_nom[:3], p_nom[3:]
        history["p_inner"].append(p_inner_now.copy())
        history["p_outer"].append(p_outer_now.copy())
        err_in = np.linalg.norm(p_inner_now - inner_ref[k]) * 1000.0
        err_out = np.linalg.norm(p_outer_now - outer_ref[k]) * 1000.0
        history["track_err_inner_mm"].append(err_in)
        history["track_err_outer_mm"].append(err_out)
        print(f"[step {k:2d}] inner_err={err_in:6.3f}mm outer_err={err_out:6.3f}mm "
              f"L_in={z[6]*1000:.2f}mm L_out={z[7]*1000:.2f}mm")

        horizon_idx = [min(k + j, N_PATH - 1) for j in range(HORIZON)]
        p_ref_horizon = p_ref_full[horizon_idx]

        v0 = build_and_solve_qp(z, J, p_nom, p_ref_horizon, v_prev)
        z = z + v0
        v_prev = v0
        history["z"].append(z.copy())

    # Final point
    p_nom, _J, _u0 = linearize(z, p0=p0, q0_body=q0_body, u0=u0)
    history["p_inner"].append(p_nom[:3].copy())
    history["p_outer"].append(p_nom[3:].copy())
    err_in = np.linalg.norm(p_nom[:3] - inner_ref[-1]) * 1000.0
    err_out = np.linalg.norm(p_nom[3:] - outer_ref[-1]) * 1000.0
    history["track_err_inner_mm"].append(err_in)
    history["track_err_outer_mm"].append(err_out)
    print(f"[final  ] inner_err={err_in:6.3f}mm outer_err={err_out:6.3f}mm")

    return history, inner_ref, outer_ref


def plot_results(history, inner_ref, outer_ref, out_dir: Path) -> None:
    z_arr = np.asarray(history["z"]) * 1.0
    p_inner = np.asarray(history["p_inner"]) * 1000.0
    p_outer = np.asarray(history["p_outer"]) * 1000.0
    inner_ref_mm = inner_ref * 1000.0
    outer_ref_mm = outer_ref * 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    ax = axes[0, 0]
    ax.plot(inner_ref_mm[:, 0], inner_ref_mm[:, 1], "o--", color="tab:blue", alpha=0.5, label="inner reference")
    ax.plot(p_inner[:, 0], p_inner[:, 1], "-", color="tab:blue", linewidth=2, label="inner tip (MPC)")
    ax.plot(outer_ref_mm[:, 0], outer_ref_mm[:, 1], "o--", color="tab:orange", alpha=0.5, label="outer reference")
    ax.plot(p_outer[:, 0], p_outer[:, 1], "-", color="tab:orange", linewidth=2, label="outer tip (MPC)")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title("Path tracking (x-y)")
    ax.set_aspect("equal"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    steps = np.arange(len(history["track_err_inner_mm"]))
    ax.plot(steps, history["track_err_inner_mm"], "-o", color="tab:blue", label="inner tip error")
    ax.plot(steps, history["track_err_outer_mm"], "-o", color="tab:orange", label="outer tip error")
    ax.set_xlabel("MPC step"); ax.set_ylabel("tracking error (mm)"); ax.set_title("Tracking error vs step")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for i in range(6):
        ax.plot(np.rad2deg(z_arr[:, i]), label=f"q{i+1}")
    ax.set_xlabel("MPC step"); ax.set_ylabel("joint angle (deg)"); ax.set_title("Robot joint trajectories")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 1]
    ax.plot(z_arr[:, 6] * 1000.0, "-o", color="tab:blue", label="L_inner")
    ax.plot(z_arr[:, 7] * 1000.0, "-o", color="tab:orange", label="L_outer")
    ax.set_xlabel("MPC step"); ax.set_ylabel("insertion length (mm)"); ax.set_title("Insertion lengths")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "mpc_path_tracking.png", dpi=150)
    plt.close(fig)


def main() -> None:
    history, inner_ref, outer_ref = run_simulation()
    plot_results(history, inner_ref, outer_ref, OUT_DIR)

    serializable = {
        "z_trajectory": np.asarray(history["z"]).tolist(),
        "p_inner_mm": (np.asarray(history["p_inner"]) * 1000).tolist(),
        "p_outer_mm": (np.asarray(history["p_outer"]) * 1000).tolist(),
        "inner_ref_mm": (inner_ref * 1000).tolist(),
        "outer_ref_mm": (outer_ref * 1000).tolist(),
        "track_err_inner_mm": history["track_err_inner_mm"],
        "track_err_outer_mm": history["track_err_outer_mm"],
    }
    with open(OUT_DIR / "mpc_sim_results.json", "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nWrote results + plot to {OUT_DIR}")


if __name__ == "__main__":
    main()
