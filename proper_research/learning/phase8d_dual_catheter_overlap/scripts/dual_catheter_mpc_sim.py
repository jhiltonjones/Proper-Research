"""Phase 8D: a joint-space MPC over the mechanically coupled dual-catheter
pair -- an 8-dimensional configuration z = [q1..q6 (rad, UR robot joints
carrying the external magnet), L_inner (m), L_outer (m)] -- that drives
the inner (delivered) catheter tip along a prescribed path.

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
from dual_catheter_model import solve_coupled_equilibrium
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

# The EPM's magnetisation axis, in the magnet's own local frame. Fixed by
# construction with the robot/catheter mounting (the dipole doesn't rotate
# relative to its own holder as q changes), so this is DERIVED once, not
# assumed: it's the local axis that reproduces the existing, validated
# reduced-parameterisation's m_src (dual_catheter_model.a_to_rsrc_msrc_torch)
# at the bootstrap configuration -- R_fk(q0).T @ m_src_reduced(alpha0), which
# comes out to (-1, 0, 0) to numerical precision. (An earlier (0,0,1) guess
# was wrong: it happened to be this particular q0's own rotation axis, so it
# barely responded to q changes and produced spurious out-of-plane bending.)
_M_BODY_AXIS_LOCAL = np.array([-1.0, 0.0, 0.0])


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
# Reference path: ONE square in the tip x-y plane. The delivered (inner) tip
# tracks it, and all 8 variables -- six joints and BOTH insertion lengths --
# are solved for to do so. The outer tip has no target of its own: it sits
# L_inner - L_outer behind the inner tip on the same beam, so costing both
# tips against the same point is infeasible (see W_TRACK_OUTER).
#
# Time-parameterised with a TRAPEZOIDAL velocity profile (ramp up, cruise,
# ramp down, zero velocity at both ends) along the square's own arc
# length -- not uniform-time waypoints -- so corners are approached and
# left smoothly rather than at a constant, corner-ignorant pace.
# ---------------------------------------------------------------------------
N_PATH = 24
# p_forward raised to 200mm so the magnet starts comfortably beyond the
# 150mm keep-out radius below (R_KEEPOUT_M), with a margin similar in
# proportion to the first version's 80mm-start/50mm-floor pairing.
# Verified to converge (IK + coupled-pair equilibrium) at 70mm/60mm beam.
P_FORWARD_M = 0.200
P_LATERAL_M = 0.0
ALPHA_INIT_DEG = 20.0
L_INNER_INIT_M = 0.100          # raised again for the 200mm/150mm-keepout geometry: a probe of
L_OUTER_INIT_M = 0.075
                                 # d(tip_y)/dq found 70mm beam deflection authority nearly vanished
                                 # at 200mm standoff (the dipole field falls off as 1/r^3), while
                                 # 100mm restored it strongly -- see DUAL_CATHETER_MPC_GUIDE.md.
# The square's side is NOT picked by hand: it's set to a fraction of the
# achievable +y tip displacement found by maximize_output_component() in
# run_simulation(), below -- a safety margin since the square's diagonal
# corner-to-corner motion is harder than a pure +y probe.
SQUARE_SIDE_SAFETY_FRACTION = 0.35  # ~9.5mm here; larger squares track progressively worse
TRAPEZOID_ACCEL_FRACTION = 0.25  # fraction of total time spent accelerating (= decelerating)


def square_perimeter_corners(start_xy: np.ndarray, side_m: float) -> np.ndarray:
    """5 points (closed loop) of a square whose first corner is `start_xy`
    (so the reference path begins exactly at the catheters' nominal
    starting tip position -- no initial jump)."""
    return np.array([
        start_xy,
        start_xy + np.array([side_m, 0.0]),
        start_xy + np.array([side_m, side_m]),
        start_xy + np.array([0.0, side_m]),
        start_xy,
    ])


def trapezoid_arclength_fraction(tau: np.ndarray, f_a: float) -> np.ndarray:
    """Normalised trapezoidal velocity profile: tau, s both in [0,1].
    Ramps linearly 0->v_c over the first f_a of the time, cruises at v_c
    for (1-2*f_a), ramps back down to 0 over the last f_a. v_c is fixed by
    requiring s(1)=1 exactly: v_c = 1/(1-f_a)."""
    tau = np.clip(tau, 0.0, 1.0)
    v_c = 1.0 / (1.0 - f_a)
    s = np.empty_like(tau)
    acc = tau < f_a
    cruise = (tau >= f_a) & (tau < 1.0 - f_a)
    dec = tau >= 1.0 - f_a
    s[acc] = 0.5 * (v_c / f_a) * tau[acc] ** 2
    s[cruise] = 0.5 * v_c * f_a + v_c * (tau[cruise] - f_a)
    tau_rem = 1.0 - tau[dec]
    s[dec] = 1.0 - 0.5 * (v_c / f_a) * tau_rem ** 2
    return s


def sample_square_path_trapezoidal(start_xy: np.ndarray, side_m: float, n_points: int,
                                    f_a: float = TRAPEZOID_ACCEL_FRACTION) -> np.ndarray:
    """Return (n_points, 2) xy samples, uniformly spaced in TIME, of the
    square's perimeter traversed once under a trapezoidal speed profile."""
    corners = square_perimeter_corners(start_xy, side_m)          # (5,2)
    seg_vecs = np.diff(corners, axis=0)                            # (4,2)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    cum_lens = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_lens[-1]

    taus = np.linspace(0.0, 1.0, n_points)
    s_vals = trapezoid_arclength_fraction(taus, f_a) * total_len

    pts = np.zeros((n_points, 2))
    for i, s in enumerate(s_vals):
        seg_idx = min(int(np.searchsorted(cum_lens, s, side="right")) - 1, 3)
        seg_idx = max(seg_idx, 0)
        s_local = s - cum_lens[seg_idx]
        frac = 0.0 if seg_lens[seg_idx] < 1e-12 else s_local / seg_lens[seg_idx]
        pts[i] = corners[seg_idx] + frac * seg_vecs[seg_idx]
    return pts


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


def maximize_output_component(z0: np.ndarray, *, p0, q0_body, output_idx: int, sign: float,
                               z_bounds: list[tuple[float, float]], maxiter: int = 12,
                               keepout_radius_m: float | None = None, keepout_penalty_weight: float = 1.0e8):
    """Find, by actual constrained optimisation (not a guess), the largest
    achievable value of `sign * (output[output_idx] - output0[output_idx])`
    reachable from z0 within z_bounds -- used to size the square reference
    to something the MPC can genuinely track, rather than picking a size by
    hand and discovering by trial and error whether it's reachable.

    If `keepout_radius_m` is given, a quadratic penalty for violating the
    SAME magnet-to-insertion-point keep-out radius the MPC itself enforces
    (`keepout_constraint_terms`/`R_KEEPOUT_M`) is added to the objective.
    Without it the result could rely on magnet poses the MPC may not use.

    Uses scipy.optimize.minimize (L-BFGS-B, since it supports box bounds)
    with the EXACT gradient from linearize()'s own analytic/finite-difference
    Jacobian (reused, not recomputed by finite-differencing the objective
    itself) -- so each iteration costs exactly one linearize() call (~9
    beam-equilibrium solves), the same as one MPC step.
    """
    from scipy.optimize import minimize, Bounds

    p0_nom, _J0, u0_last = linearize(z0, p0=p0, q0_body=q0_body)
    target0 = p0_nom[output_idx]
    state = {"u0": u0_last}

    def objective_and_grad(z):
        # L-BFGS-B's bounds are independent per-component boxes, so the
        # line search can wander into L_inner <= L_outer + L_GAP_MIN (which
        # solve_coupled_equilibrium rejects outright) even though both
        # components are individually within z_bounds. Guard with a steep
        # penalty + a gradient that pushes the gap back open, instead of
        # calling linearize() (and crashing) on an invalid state.
        gap = z[6] - z[7]
        if gap < L_GAP_MIN:
            grad = np.zeros_like(z)
            grad[6] = -1.0e6 * (L_GAP_MIN - gap)
            grad[7] = 1.0e6 * (L_GAP_MIN - gap)
            return 1.0e6 * (L_GAP_MIN - gap) ** 2, grad
        p_nom, J, u_nom = linearize(z, p0=p0, q0_body=q0_body, u0=state["u0"])
        state["u0"] = u_nom
        val = -sign * (p_nom[output_idx] - target0)
        grad = -sign * J[output_idx, :]
        if keepout_radius_m is not None:
            c_row, d_nom = keepout_constraint_terms(z[:6], p0)
            violation = keepout_radius_m - d_nom
            if violation > 0.0:
                val += keepout_penalty_weight * violation ** 2
                grad[:6] += -2.0 * keepout_penalty_weight * violation * c_row
        return val, grad

    lb = np.array([b[0] for b in z_bounds])
    ub = np.array([b[1] for b in z_bounds])
    result = minimize(objective_and_grad, z0, jac=True, method="L-BFGS-B",
                       bounds=Bounds(lb, ub), options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-8})
    achievable = -result.fun
    return achievable, result.x


# ---------------------------------------------------------------------------
# Linear MPC (OSQP), frozen Jacobian across the horizon.
# ---------------------------------------------------------------------------
HORIZON = 6
W_TRACK_INNER = 4.0e6   # on (m) position error -> errors of a few mm dominate
W_TRACK_OUTER = 0.0     # non-zero asks both tips to occupy the same point. That error can
                        # never reach zero, so the QP keeps extending L_outer and
                        # saturating the joints to chase it: the cause of the overshoot.
W_INPUT = 1.0
W_RATE = 4.0
V_JOINT_MAX = 0.02      # rad per MPC step (six joints together can move the magnet ~30mm)
V_LENGTH_MAX = 0.003    # m per MPC step
# Trust region: the tip response is only locally linear, so a QP step is
# accepted only if the nonlinear model agrees with the linear prediction to
# within TRUST_REL_ERR of the predicted motion (or TRUST_ABS_ERR_M);
# otherwise the rate box is shrunk and the QP re-solved.
USE_TRUST_REGION = True
TRUST_REL_ERR = 0.25
TRUST_ABS_ERR_M = 1.0e-4
TRUST_SHRINK, TRUST_GROW, TRUST_MIN = 0.5, 1.5, 0.02
Q_LIMIT = 2.5           # rad, symmetric box around 0 for simplicity (generous)
L_INNER_BOUNDS = (0.040, 0.150)
L_OUTER_BOUNDS = (0.030, 0.135)
L_GAP_MIN = 0.0005       # only enforces the model's strict L_outer < L_inner; not a tuning limit

# Magnet-exclusion / keep-out-radius constraint, carried over from the real
# framework (delay_aware_mpc.py's _configure_magnet_exclusion): the EXTERNAL
# MAGNET must stay >= R_KEEPOUT_M from the catheter's insertion/base point
# (p0) -- there, `lumen_C_m` is "repurposed... to a single fixed beam-base
# point" (K=1), which is exactly p0 here. Same linearized-inequality
# formulation (magnet position Jacobian w.r.t. q only -- "NOT a function of
# insertion L, the magnet is rigidly on the end effector" -- re-anchored to
# the CURRENT state every solve, one frozen normal/Jacobian per horizon
# the same way the rest of this file's QP is frozen-Jacobian). The real
# system's own default (--beam-base-exclusion-floor-mm) is ~210mm, calibrated
# to its own full-scale geometry (EPM nominally ~210-235mm from the patient).
# Set to 150mm here, matching that same real-system order of magnitude,
# with P_FORWARD_M (200mm) raised to start comfortably beyond it.
R_KEEPOUT_M = 0.150


def keepout_constraint_terms(q: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (c_row (6,), d_nom) at joint state q: d_nom = |r_src(q) - p0|,
    c_row = normal @ d(r_src)/dq, where normal = (r_src - p0)/d_nom -- the
    same (normal, Jacobian) linearization delay_aware_mpc.py's
    _magnet_exclusion_bounds builds, here computed directly from the exact
    analytic UR geometric Jacobian (no beam-equilibrium solve needed: the
    magnet's own position depends on q only)."""
    r_src, _m_src = q_to_r_src_m_src(q)
    diff = r_src - p0
    d_nom = float(np.linalg.norm(diff))
    normal = diff / max(d_nom, 1.0e-9)
    Jg = q_to_geometric_jacobian(q)
    dr_dq = Jg[:3, :]                 # (3,6)
    c_row = normal @ dr_dq             # (6,)
    return c_row, d_nom


def build_and_solve_qp(z_nom: np.ndarray, J: np.ndarray, p_nom: np.ndarray,
                        p_ref_horizon: np.ndarray, v_prev: np.ndarray,
                        keepout_c_row: np.ndarray, keepout_d_nom: float,
                        rate_scale: float = 1.0) -> np.ndarray:
    """p_ref_horizon: (HORIZON, 6). Returns v0 (8,), the step to apply now.
    rate_scale in (0, 1] shrinks the per-step rate box (the trust region)."""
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

    Qbar = np.diag(np.tile([W_TRACK_INNER] * 3 + [W_TRACK_OUTER] * 3, N))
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
    l_rows.append(np.tile(rate_scale * v_min, N))
    u_rows.append(np.tile(rate_scale * v_max, N))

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
    A_rows.append(A_gap @ L)
    l_rows.append(np.full(N, L_GAP_MIN - gap_nom))
    u_rows.append(np.full(N, np.inf))

    # (d) magnet-to-insertion-point keep-out radius, linearized about the
    # current q (same pattern as (c), frozen across the horizon): normal @
    # d(r_src)/dq @ delta_q_cum_j >= R_KEEPOUT_M - d_nom. Independent of
    # L_inner/L_outer (the magnet is rigidly on the end effector).
    keepout_sel = np.zeros(nz); keepout_sel[:6] = keepout_c_row
    A_keepout = np.zeros((N, N * nz))
    for j in range(N):
        A_keepout[j, j * nz:(j + 1) * nz] = keepout_sel
    A_rows.append(A_keepout @ L)
    l_rows.append(np.full(N, R_KEEPOUT_M - keepout_d_nom))
    u_rows.append(np.full(N, np.inf))

    A = np.concatenate(A_rows, axis=0)
    l = np.concatenate(l_rows)
    u = np.concatenate(u_rows)

    prob = osqp.OSQP()
    prob.setup(P=sp.csc_matrix(P), q=q, A=sp.csc_matrix(A), l=l, u=u,
               verbose=False, polish=True, eps_abs=1e-6, eps_rel=1e-6, max_iter=20000)
    result = prob.solve()
    if result.info.status not in ("solved", "solved inaccurate"):
        # Retry once with looser tolerances / no polish: the keep-out and
        # tracking terms differ by many orders of magnitude in scale (tens
        # of mm vs. the tracking term's 4e6 weight), which can make the
        # original (far tighter) tolerance unreachable within max_iter even
        # when the problem is well-posed.
        prob2 = osqp.OSQP()
        prob2.setup(P=sp.csc_matrix(P), q=q, A=sp.csc_matrix(A), l=l, u=u,
                    verbose=False, polish=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=40000)
        result = prob2.solve()
        if result.info.status not in ("solved", "solved inaccurate"):
            raise RuntimeError(f"OSQP failed: {result.info.status}")
    V = result.x
    return V[:nz]


def run_simulation():
    plant = build_plant()
    frame = planar_frame(plant)
    p0 = frame.base_r
    q0_body = np.asarray(plant.model.base.q0_ur, dtype=float)

    print("Solving initial IK to seed q0...")
    m_body_dummy = np.array([-1.0, 0.0, 0.0]) * EPM.moment_a_m2
    alpha0 = np.deg2rad(ALPHA_INIT_DEG)
    p7_0 = a_to_p7(np.array([P_FORWARD_M, P_LATERAL_M, alpha0, L_INNER_INIT_M]), frame, m_body_dummy)
    seed = np.array([0.0, -1.2, 1.4, -1.7, -1.57, 0.0])
    state0, ik_result = find_initial_joint_state(p7_0[0:6], L_INNER_INIT_M, seed)
    if not ik_result.converged:
        raise RuntimeError("initial IK did not converge")
    q = state0[:6].copy()
    z = np.concatenate([q, [L_INNER_INIT_M, L_OUTER_INIT_M]])
    print(f"q0 (deg) = {np.rad2deg(q)}")

    p_inner0, _p_outer0, res0 = q_to_output(q, L_INNER_INIT_M, L_OUTER_INIT_M, p0=p0, q0_body=q0_body)
    if not res0.converged:
        raise RuntimeError("initial equilibrium at the IK-seeded state did not converge")

    print("Computing the achievable +y tip displacement by constrained optimisation "
          "(scipy.optimize.minimize, L-BFGS-B) -- not assumed -- to size the square "
          "to something the MPC can actually track, subject to the SAME keep-out "
          "radius constraint the MPC itself enforces...")
    z_bounds = [(-Q_LIMIT, Q_LIMIT)] * 6 + [L_INNER_BOUNDS, L_OUTER_BOUNDS]
    max_dy_m, z_at_max_dy = maximize_output_component(
        z, p0=p0, q0_body=q0_body, output_idx=1, sign=+1.0, z_bounds=z_bounds,
        keepout_radius_m=R_KEEPOUT_M)
    print(f"  achievable +y displacement of the inner tip: {max_dy_m*1000:.2f}mm "
          f"(at z = {np.rad2deg(z_at_max_dy[:6])} deg, L_in={z_at_max_dy[6]*1000:.2f}mm, "
          f"L_out={z_at_max_dy[7]*1000:.2f}mm)")
    square_side_m = SQUARE_SIDE_SAFETY_FRACTION * max_dy_m
    print(f"  using {SQUARE_SIDE_SAFETY_FRACTION*100:.0f}% of that as the square's side: "
          f"{square_side_m*1000:.2f}mm")

    print(f"Building a single {square_side_m*1000:.1f}mm-square reference path "
          f"(trapezoidal time profile, both tips track THIS one path)...")
    # Square built in the (x, y) plane -- the beam's actual bending plane,
    # since the EPM's position AND its dipole moment both stay in the z=const
    # plane the beam base sits in (_M_BODY_AXIS_LOCAL fixed above); z is held
    # at its nominal value.
    path_xy = sample_square_path_trapezoidal(p_inner0[:2], square_side_m, N_PATH)
    z_fixed = p_inner0[2]
    p_ref_square = np.concatenate([path_xy, np.full((N_PATH, 1), z_fixed)], axis=1)   # (N_PATH, 3)

    v_prev = np.zeros(NZ)
    u0 = res0.u_flat
    trust = 1.0
    history = {"z": [z.copy()], "p_inner": [], "p_outer": [], "track_err_inner_mm": [], "track_err_outer_mm": [],
               "magnet_dist_mm": [], "trust": [], "linear_model_err_mm": []}

    for k in range(N_PATH):
        p_nom, J, u0 = linearize(z, p0=p0, q0_body=q0_body, u0=u0)
        p_inner_now, p_outer_now = p_nom[:3], p_nom[3:]
        history["p_inner"].append(p_inner_now.copy())
        history["p_outer"].append(p_outer_now.copy())
        err_in = np.linalg.norm(p_inner_now - p_ref_square[k]) * 1000.0
        err_out = np.linalg.norm(p_outer_now - p_ref_square[k]) * 1000.0
        history["track_err_inner_mm"].append(err_in)
        history["track_err_outer_mm"].append(err_out)

        keepout_c_row, keepout_d_nom = keepout_constraint_terms(z[:6], p0)
        history["magnet_dist_mm"].append(keepout_d_nom * 1000.0)
        print(f"[step {k:2d}] inner_err={err_in:6.3f}mm outer_err={err_out:6.3f}mm "
              f"L_in={z[6]*1000:.2f}mm L_out={z[7]*1000:.2f}mm magnet_dist={keepout_d_nom*1000:.1f}mm "
              f"(keepout={R_KEEPOUT_M*1000:.0f}mm)")

        # Stage j is the state AFTER j+1 increments, i.e. the one scored against ref[k+1+j].
        horizon_idx = [min(k + 1 + j, N_PATH - 1) for j in range(HORIZON)]
        p_ref_horizon = np.concatenate([p_ref_square[horizon_idx], p_ref_square[horizon_idx]], axis=1)

        while True:
            v0 = build_and_solve_qp(z, J, p_nom, p_ref_horizon, v_prev, keepout_c_row, keepout_d_nom,
                                    rate_scale=trust)
            z_try = z + v0
            p_in_try, p_out_try, res_try = q_to_output(z_try[:6], z_try[6], z_try[7], p0=p0, q0_body=q0_body, u0=u0)
            dp_lin = J @ v0
            model_err = np.linalg.norm(np.concatenate([p_in_try, p_out_try]) - p_nom - dp_lin)
            trusted = res_try.converged and model_err <= max(TRUST_REL_ERR * np.linalg.norm(dp_lin), TRUST_ABS_ERR_M)
            if trusted or not USE_TRUST_REGION or trust <= TRUST_MIN:
                break
            trust = max(TRUST_SHRINK * trust, TRUST_MIN)
        history["trust"].append(trust)
        history["linear_model_err_mm"].append(model_err * 1000.0)
        if USE_TRUST_REGION and trusted:
            trust = min(1.0, TRUST_GROW * trust)
        z = z_try
        v_prev = v0
        history["z"].append(z.copy())

    # Final point
    p_nom, _J, _u0 = linearize(z, p0=p0, q0_body=q0_body, u0=u0)
    history["p_inner"].append(p_nom[:3].copy())
    history["p_outer"].append(p_nom[3:].copy())
    err_in = np.linalg.norm(p_nom[:3] - p_ref_square[-1]) * 1000.0
    err_out = np.linalg.norm(p_nom[3:] - p_ref_square[-1]) * 1000.0
    history["track_err_inner_mm"].append(err_in)
    history["track_err_outer_mm"].append(err_out)
    _c_final, d_final = keepout_constraint_terms(z[:6], p0)
    history["magnet_dist_mm"].append(d_final * 1000.0)
    print(f"[final  ] inner_err={err_in:6.3f}mm outer_err={err_out:6.3f}mm magnet_dist={d_final*1000:.1f}mm")
    min_dist = min(history["magnet_dist_mm"])
    print(f"Minimum magnet-to-insertion-point distance over the run: {min_dist:.1f}mm "
          f"(keep-out floor: {R_KEEPOUT_M*1000:.0f}mm, margin={min_dist - R_KEEPOUT_M*1000:.1f}mm)")

    return history, p_ref_square


def plot_results(history, p_ref_square, out_dir: Path) -> None:
    z_arr = np.asarray(history["z"]) * 1.0
    p_inner = np.asarray(history["p_inner"]) * 1000.0
    p_outer = np.asarray(history["p_outer"]) * 1000.0
    ref_mm = p_ref_square * 1000.0

    fig, axes = plt.subplots(2, 3, figsize=(19, 11))

    ax = axes[0, 0]
    ax.plot(ref_mm[:, 0], ref_mm[:, 1], "o--", color="black", alpha=0.5, label="square reference (inner tip)")
    ax.plot(p_inner[:, 0], p_inner[:, 1], "-", color="tab:blue", linewidth=2, label="inner tip (MPC)")
    ax.plot(p_outer[:, 0], p_outer[:, 1], "-", color="tab:orange", linewidth=2, label="outer tip (not tracked)")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title("Path tracking (x-y)")
    ax.set_aspect("equal"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    steps = np.arange(len(history["track_err_inner_mm"]))
    ax.plot(steps, history["track_err_inner_mm"], "-o", color="tab:blue", label="inner tip error")
    if W_TRACK_OUTER > 0.0:
        ax.plot(steps, history["track_err_outer_mm"], "-o", color="tab:orange", label="outer tip error")
    ax.set_xlabel("MPC step"); ax.set_ylabel("tracking error (mm)"); ax.set_title("Tracking error")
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

    ax = axes[0, 2]
    dist_steps = np.arange(len(history["magnet_dist_mm"]))
    ax.plot(dist_steps, history["magnet_dist_mm"], "-o", color="tab:purple", label="magnet-to-insertion-point distance")
    ax.axhline(R_KEEPOUT_M * 1000.0, color="red", linestyle="--", label=f"keep-out floor ({R_KEEPOUT_M*1000:.0f}mm)")
    ax.set_xlabel("MPC step"); ax.set_ylabel("distance (mm)"); ax.set_title("Magnet keep-out")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    ax.plot(history["linear_model_err_mm"], "-o", color="tab:green")
    ax.set_xlabel("MPC step"); ax.set_ylabel("|actual - predicted| (mm)"); ax.set_title("Prediction error per step")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "mpc_path_tracking.png", dpi=150)
    plt.close(fig)


def main() -> None:
    history, p_ref_square = run_simulation()
    plot_results(history, p_ref_square, OUT_DIR)

    serializable = {
        "z_trajectory": np.asarray(history["z"]).tolist(),
        "p_inner_mm": (np.asarray(history["p_inner"]) * 1000).tolist(),
        "p_outer_mm": (np.asarray(history["p_outer"]) * 1000).tolist(),
        "reference_square_mm": (p_ref_square * 1000).tolist(),
        "track_err_inner_mm": history["track_err_inner_mm"],
        "track_err_outer_mm": history["track_err_outer_mm"],
        "magnet_dist_mm": history["magnet_dist_mm"],
        "keepout_radius_mm": R_KEEPOUT_M * 1000.0,
        "linear_model_err_mm": history["linear_model_err_mm"],
        "trust": history["trust"],
    }
    with open(OUT_DIR / "mpc_sim_results.json", "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nWrote results + plot to {OUT_DIR}")


if __name__ == "__main__":
    main()
