"""Dual-catheter MPC that can prefer to attract, to repel, or to keep the beam stable, in 2D or 3D.

Same states, limits, weights, keep-out and trust region as dual_catheter_mpc_sim.py, which is not
changed. One term is added to the objective, summed over the horizon: weight * (x - target)^2.

    attract   x = a, target +1       a = M.B / (|M||B|) at the inner tip magnet: field along the magnet
    repel     x = a, target -1       field against the magnet
    stable    x = ln(k / 1 N/m)      target 0: a tip stiffness k out of reach, so "as stiff as possible"

"attract" and "repel" have the "value minus sign" form of controllers/dipole_alignment.py. There the
dipole only has to point at a fixed target; here the beam model says what the tip magnet feels.

k is the tip stiffness in the tip's weakest direction (N/m, zero at a snap). The stiffness
ratio is not suitable: the MPC can raise it by pulling the outer catheter back, which leaves the beam
softer and the tip no steadier. The logarithm makes the term strongest close to a snap.

Run dual_catheter_configurations.py first: some simulations start from the best poses found there.
Run: python3 dual_catheter_mpc_modes.py
Outputs: runs/phase8d_dual_catheter_overlap/mpc_modes/
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import io
import json
from multiprocessing import Pool

import numpy as np
import osqp
import scipy.sparse as sp

import dual_catheter_analytic as an
import dual_catheter_configurations as conf
import dual_catheter_mpc_sim as mpc

SCENE = conf.load_scene()
P0, Q0_BODY = SCENE.p0, SCENE.q0
OUT_DIR = conf.OUT_DIR.with_name("mpc_modes")
# name: (x, target, weight). Tracking has 4e6 /m^2, so a miss of 1 costs as much as 0.11 mm of error at
# weight 0.05. "stable" has a larger miss (4.8 at the current start); from about 0.005 up its pull makes
# the magnet zigzag, because each step knows only the local slope.
PREFERENCES = {"none": None, "attract": ("alignment", 1.0, 0.05), "repel": ("alignment", -1.0, 0.05),
               "stable": ("log_tip_stiffness", 0.0, 0.002)}
N_PATH = 48
N_HOLD = 12              # steps held at the end of the square: a pose close to snapping does not survive them
SQUARE_SIDE_M = 0.012
CUBE_SIDE_M = 0.008


# ---------------------------------------------------------------------------
# Model: tips, alignment and tip stiffness, with their derivatives in [q1..q6, L_inner, L_outer]
# ---------------------------------------------------------------------------
def alignment_gradient(cfg: an.Configuration, du: np.ndarray, d_tip: np.ndarray) -> np.ndarray:
    """da/dtheta (8,) for the inner tip magnet, along the equilibrium.

    da = (M^ x B^).phi + (M^ - a B^).dB / |B|,   dB = G (dc - dr_src) + (dB/dm) dm,
    where phi is the rotation and dc the displacement of the magnet, each the part at fixed strain
    plus the part from du = -H^-1 G_theta. `d_tip` is the tip's derivative at fixed strain."""
    load, node = cfg.loads[0], an.INNER.node
    phi = np.zeros((3, 8))
    phi[:, 6:] = np.einsum("jab,jb->ja", cfg.R[:-1], cfg.u).T @ an.DH_DL
    dc = d_tip + 0.5 * an.INNER.length_m * an.skew(cfg.t[node]) @ phi       # centre = tip - half a magnet
    phi = phi + cfg.W.transpose(1, 0, 2).reshape(3, -1) @ du
    dc = dc + cfg.lever(load.c, 0, node) @ du

    dB_dm = np.column_stack([an.dipole_field(load.rho, e)[0] for e in np.eye(3)])
    dB = load.G @ (dc - np.eye(3, 8)) + dB_dm @ np.eye(3, 8, k=3)
    M, B, size = load.M / np.linalg.norm(load.M), load.B / np.linalg.norm(load.B), np.linalg.norm(load.B)
    return np.cross(M, B) @ phi + (M - (M @ B) * B) @ dB / size


def log_tip_stiffness_gradient(cfg: an.Configuration, du: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """d(ln tip stiffness)/dtheta (8,) along the equilibrium.

    In the weakest direction e the stiffness is 1 / (e.S H^-1 S'.e), with S = d(tip)/d(strain). It is
    differenced centrally with e fixed, which is exact to first order, and with the strains moved along
    their known derivative du, so no shape is solved again."""
    S = cfg.tip_strain_jacobian()[:3]
    e = np.linalg.eigh(S @ np.linalg.solve(cfg.hessian(), S.T))[1][:, -1]
    steps = np.r_[np.full(3, 1e-5), np.full(3, 1e-4 * np.linalg.norm(theta[3:6])), 1e-6, 1e-6]
    gradient = np.zeros(8)
    for i, h in enumerate(steps):
        for sign in (1.0, -1.0):
            t = theta.copy()
            t[i] += sign * h
            moved = an.Configuration(cfg.u.reshape(-1) + sign * h * du[:, i], t[6], t[7], t[:3], t[3:6], cfg.p[0], cfg.R[0])
            s = moved.tip_strain_jacobian()[:3].T @ e
            gradient[i] -= sign * np.log(s @ np.linalg.solve(moved.hessian(), s)) / (2.0 * h)
    return gradient


def linearize(z, u0, p0, q0_body, quantity="alignment"):
    """Solution at z, exact derivative of the two tips (6, 8), and value and derivative of `quantity`."""
    r_src, m_src = mpc.q_to_r_src_m_src(z[:6])
    solution = an.solve(z[6], z[7], r_src, m_src, p0, q0_body, u0)
    if not solution.converged:
        raise RuntimeError(f"no stable equilibrium found (stiffness ratio {solution.stiffness_ratio:.3g})")
    cfg = solution.configuration
    G_theta, d_tips = cfg.parameter_derivatives()
    du = -np.linalg.solve(cfg.hessian(), G_theta)
    if quantity == "alignment":
        value, gradient = conf.alignment(cfg.loads[0]), alignment_gradient(cfg, du, d_tips[:3])
    else:
        value = np.log(conf.tip_stiffness(cfg))
        gradient = log_tip_stiffness_gradient(cfg, du, np.r_[r_src, m_src, z[6:]])
    J = an.to_joint_space(np.vstack([d_tips + cfg.tip_strain_jacobian() @ du, gradient]),
                          mpc.q_to_geometric_jacobian(z[:6]), m_src)
    return solution, J[:6], value, J[6]


# ---------------------------------------------------------------------------
# QP
# ---------------------------------------------------------------------------
def solve_qp(z, tip, J_tip, reference, v_prev, rate_scale, preference=None):
    """One linear MPC step: minimise tracking + preference + effort + rate over the horizon.
    `preference` is (x - target, dx/dz, weight), or None."""
    N, n = len(reference), mpc.NZ
    L = np.kron(np.tril(np.ones((N, N))), np.eye(n))                  # stage state = sum of steps so far
    D = np.eye(N * n) - np.eye(N * n, k=-n)                           # change between steps
    stage_hessian = mpc.W_TRACK_INNER * J_tip.T @ J_tip
    stage_gradient = mpc.W_TRACK_INNER * (tip - reference) @ J_tip    # (N, n)
    if preference is not None:
        miss, J_x, weight = preference
        stage_hessian = stage_hessian + weight * np.outer(J_x, J_x)
        stage_gradient = stage_gradient + weight * miss * J_x
    P = 2.0 * (L.T @ np.kron(np.eye(N), stage_hessian) @ L + mpc.W_INPUT * np.eye(N * n) + mpc.W_RATE * D.T @ D)
    q = 2.0 * (L.T @ stage_gradient.reshape(-1) - mpc.W_RATE * D.T @ np.r_[v_prev, np.zeros((N - 1) * n)])

    keepout_row, distance = mpc.keepout_constraint_terms(z[:6], P0)
    v_max = rate_scale * np.array([mpc.V_JOINT_MAX] * 6 + [mpc.V_LENGTH_MAX] * 2)
    lower = np.array([-mpc.Q_LIMIT] * 6 + [mpc.L_INNER_BOUNDS[0], mpc.L_OUTER_BOUNDS[0]]) - z
    upper = np.array([mpc.Q_LIMIT] * 6 + [mpc.L_INNER_BOUNDS[1], mpc.L_OUTER_BOUNDS[1]]) - z
    single = np.vstack([np.eye(n), np.eye(n)[6] - np.eye(n)[7], np.r_[keepout_row, 0.0, 0.0]])
    lower = np.r_[lower, mpc.L_GAP_MIN - (z[6] - z[7]), mpc.R_KEEPOUT_M - distance]
    upper = np.r_[upper, np.inf, np.inf]
    A = np.vstack([np.eye(N * n), np.kron(np.eye(N), single) @ L])
    for tolerance, polish in ((1e-6, True), (1e-4, False)):
        problem = osqp.OSQP()
        problem.setup(P=sp.csc_matrix(P), q=q, A=sp.csc_matrix(A), l=np.r_[np.tile(-v_max, N), np.tile(lower, N)],
                      u=np.r_[np.tile(v_max, N), np.tile(upper, N)], verbose=False, polish=polish,
                      eps_abs=tolerance, eps_rel=tolerance, max_iter=20000)
        result = problem.solve()
        if result.info.status in ("solved", "solved inaccurate"):
            return result.x[:n]
    raise RuntimeError(f"OSQP failed: {result.info.status}")


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def record(log, z, solution, error):
    """Everything the plots need: magnet pose, beam shape, energies per catheter, stability."""
    cfg = solution.configuration
    r_src, m_src = mpc.q_to_r_src_m_src(z[:6])
    inner, outer = cfg.loads[:2]
    strain2 = cfg.h[:, None] * cfg.u**2
    values = {
        "z": z, "magnet": r_src, "dipole": m_src / np.linalg.norm(m_src), "nodes": cfg.p, "tips": cfg.tips,
        "error_mm": 1e3 * error, "stiffness_ratio": solution.stiffness_ratio,
        "tip_stiffness": conf.tip_stiffness(cfg),
        "alignment": [conf.alignment(inner), conf.alignment(outer)],
        "magnetic_uJ": [-1e6 * inner.M @ inner.B, -1e6 * outer.M @ outer.B],
        "elastic_uJ": [0.5e6 * np.sum(strain2 * an._K_INNER),
                       0.5e6 * np.sum(strain2[:an.N_OVERLAP] * an._K_OUTER)],
        "keepout_mm": 1e3 * np.linalg.norm(r_src - P0),
    }
    for key, value in values.items():
        log.setdefault(key, []).append(np.asarray(value).tolist())


def simulate(z0, reference, preference="none", u0=None):
    """Closed loop over `reference` (N, 3), with one of PREFERENCES in the objective."""
    z, u, v_prev, trust, log = np.array(z0, float), u0, np.zeros(mpc.NZ), 1.0, {}
    quantity, target, weight = PREFERENCES[preference] or ("alignment", None, None)
    for k in range(len(reference)):
        solution, J, x, J_x = linearize(z, u, P0, Q0_BODY, quantity)
        u, tips = solution.u_flat, solution.configuration.tips.reshape(-1)
        term = None if target is None else (x - target, J_x, weight)
        record(log, z, solution, np.linalg.norm(tips[:3] - reference[k]))
        horizon = reference[np.minimum(k + 1 + np.arange(mpc.HORIZON), len(reference) - 1)]
        while True:
            v = solve_qp(z, tips[:3], J[:3], horizon, v_prev, trust, term)
            r_src, m_src = mpc.q_to_r_src_m_src(z[:6] + v[:6])
            trial = an.solve(z[6] + v[6], z[7] + v[7], r_src, m_src, P0, Q0_BODY, u)
            predicted = J @ v
            miss = np.linalg.norm(trial.configuration.tips.reshape(-1) - tips - predicted)
            trusted = trial.converged and miss <= max(mpc.TRUST_REL_ERR * np.linalg.norm(predicted), mpc.TRUST_ABS_ERR_M)
            if trusted or trust <= mpc.TRUST_MIN:
                break
            trust = max(mpc.TRUST_SHRINK * trust, mpc.TRUST_MIN)
        log.setdefault("trust", []).append(trust)
        if trusted:
            trust = min(1.0, mpc.TRUST_GROW * trust)
        z, v_prev = z + v, v
    solution, *_ = linearize(z, u, P0, Q0_BODY)
    record(log, z, solution, np.linalg.norm(solution.configuration.tips[0] - reference[-1]))
    return log


def loop_reference(start, corners, n_points):
    """Closed path through `start + corners`, with the trapezoidal timing of dual_catheter_mpc_sim.py."""
    points = start + np.vstack([np.zeros(3), corners, np.zeros(3)])
    travelled = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    s = mpc.trapezoid_arclength_fraction(np.linspace(0, 1, n_points), mpc.TRAPEZOID_ACCEL_FRACTION) * travelled[-1]
    return np.column_stack([np.interp(s, travelled, points[:, i]) for i in range(3)])


def square(side):
    return side * np.array([[1.0, 0, 0], [1, 1, 0], [0, 1, 0]])


def cube_loop(side):
    """Six edges of a cube: moves along x, y and z in turn, so the path does not lie in any plane."""
    return side * np.array([[1.0, 0, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1], [0, 0, 1]])


# ---------------------------------------------------------------------------
# Robot joints for a magnet pose
# ---------------------------------------------------------------------------
def joints_for_pose(position, direction, near, n_seeds=40, seed=0):
    """Joint angles that put the external magnet at `position` with its dipole along `direction`, inside
    the joint box and as close as possible to `near`. Roll about the dipole axis is free."""
    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_seeds):
        q = near.copy() if k == 0 else np.clip(near + rng.normal(size=6) * [0.4, 0.4, 0.5, 0.8, 0.8, 1.6], -2.4, 2.4)
        for _ in range(300):
            r, m = mpc.q_to_r_src_m_src(q)
            d = m / np.linalg.norm(m)
            turn = np.cross(d, direction)
            if d @ direction < -0.999:                                # facing exactly backwards: pick any axis
                turn = np.cross(d, [0.1, 0.2, 1.0])
            error = np.r_[position - r, 0.1 * turn]
            if np.abs(error).max() < 1e-10 and d @ direction > 0:
                break
            Jg = mpc.q_to_geometric_jacobian(q)
            step = np.linalg.pinv(np.vstack([Jg[:3], 0.1 * Jg[3:]]) if d @ direction > 0.999999 else
                                  np.vstack([Jg[:3], 0.1 * (np.eye(3) - np.outer(d, d)) @ Jg[3:]]), rcond=1e-3) @ error
            q = np.clip(q + step * min(1.0, 0.1 / max(np.abs(step).max(), 1e-12)), -mpc.Q_LIMIT, mpc.Q_LIMIT)
        reached = np.linalg.norm(r - position) < 1e-7 and d @ direction > 1 - 1e-12
        if reached and (best is None or np.abs(q - near).max() < np.abs(best - near).max()):
            best = q
    if best is None:
        raise RuntimeError("the robot cannot reach this magnet pose inside the joint limits")
    return best


def initial_states() -> dict:
    """Start states (z, solution): the pose dual_catheter_mpc_sim.py starts from, and the best attracting
    and repelling poses from dual_catheter_configurations.py."""
    found = {d["name"]: d for d in json.loads((conf.OUT_DIR / "configurations.json").read_text())["chosen"]}
    seed = np.array([0.0, -1.2, 1.4, -1.7, -1.57, 0.0])
    p7 = mpc.a_to_p7(np.array([mpc.P_FORWARD_M, mpc.P_LATERAL_M, np.deg2rad(mpc.ALPHA_INIT_DEG), mpc.L_INNER_INIT_M]),
                     mpc.planar_frame(mpc.build_plant()), np.array([-1.0, 0.0, 0.0]))
    q_start = mpc.find_initial_joint_state(p7[:6], mpc.L_INNER_INIT_M, seed)[0][:6]
    states = {}
    for name in ("current start", "attract", "repel"):
        d = found[name]
        q = q_start if name == "current start" else joints_for_pose(
            SCENE.point(np.array([d["magnet_forward_mm"], d["magnet_lateral_mm"]]) * 1e-3),
            SCENE.direction(np.radians(d["dipole_deg"])), q_start)
        z = np.r_[q, d["L_inner_mm"] * 1e-3, d["L_outer_mm"] * 1e-3]
        states[name] = (z, linearize(z, np.array(d["u"]), P0, Q0_BODY)[0])
    return states


RUNS = {   # name: (start state, preference, path)
    "No preference": ("current start", "none", "square"),
    "Prefer attraction": ("current start", "attract", "square"),
    "Prefer repulsion": ("current start", "repel", "square"),
    "Prefer stability": ("current start", "stable", "square"),
    "Start attracting, prefer attraction": ("attract", "attract", "square"),
    "Start repelling, prefer repulsion": ("repel", "repel", "square"),
    "Start attracting, prefer stability": ("attract", "stable", "square"),
    "3D loop": ("attract", "stable", "cube"),
}


def _run(job):
    name, (start, preference, path), (z0, solution) = job
    tip = solution.configuration.tips[0]
    if path == "square":
        reference = np.vstack([loop_reference(tip, square(SQUARE_SIDE_M), N_PATH), np.tile(tip, (N_HOLD, 1))])
    else:
        reference = loop_reference(tip, cube_loop(CUBE_SIDE_M), 72)
    log = simulate(z0, reference, preference, solution.u_flat)
    return name, {**log, "start": start, "preference": preference, "reference": reference.tolist()}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    states = initial_states()
    with Pool(len(RUNS)) as pool, contextlib.redirect_stdout(io.StringIO()):
        results = dict(pool.map(_run, [(name, spec, states[spec[0]]) for name, spec in RUNS.items()], chunksize=1))
    print()
    for name, log in results.items():
        e, k = np.array(log["error_mm"]), np.array(log["tip_stiffness"])
        lost = np.flatnonzero(e > 5.0)
        a, m, d = np.array(log["alignment"])[:, 0], 1e3 * (np.array(log["magnet"]) - P0), np.array(log["dipole"])
        angle = np.degrees(np.unwrap(np.arctan2(d @ SCENE.lateral, d @ SCENE.forward)))
        z, nodes = 1e3 * np.array(log["z"]), 1e3 * (np.array(log["nodes"]) - P0)
        snap = f", loses the path at step {lost[0]}" if len(lost) else ""
        print(f"{name:35s} error {e.mean():.3f} / {e.max():.3f} mm{snap} | tip stiffness {k[0]:.3f} -> {k[-1]:.3f} N/m, "
              f"lowest {k.min():.4f} | ratio lowest {min(log['stiffness_ratio']):.2f} | alignment {a[0]:+.2f} -> {a[-1]:+.2f} | magnet "
              f"moved {np.linalg.norm(m - m[0], axis=1).max():.0f} mm, out of plane {np.abs(m[:, 2]).max():.0f} (beam "
              f"{np.abs(nodes[:, :, 2]).max():.1f}) mm | dipole {angle[0]:.0f} -> {angle[-1]:.0f} deg | outer length "
              f"{z[0, 7]:.0f} -> {z[-1, 7]:.0f} mm | closest {min(log['keepout_mm']):.1f} mm")
    (OUT_DIR / "mpc_modes.json").write_text(json.dumps({
        "p0": P0.tolist(), "forward": SCENE.forward.tolist(), "lateral": SCENE.lateral.tolist(),
        "keepout_mm": 1e3 * mpc.R_KEEPOUT_M, "runs": results}))
    print(f"Wrote {OUT_DIR / 'mpc_modes.json'}")


if __name__ == "__main__":
    main()
