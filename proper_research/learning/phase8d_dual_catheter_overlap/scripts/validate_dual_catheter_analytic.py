"""Check every hand-derived term in dual_catheter_analytic.py against an independent calculation.

1. Energy, gradient, Hessian, G_theta and tip derivatives against autograd of the energy, written once more
   in torch with the rotations of dual_catheter_model.py, at random 3D shapes away from equilibrium.
2. The implicit Jacobian against finite differences of re-solved equilibria.
3. With DUAL_CATHETER_SETUP=first_round, energy and equilibria against dual_catheter_model.py itself and its LBFGS
   solver, both started from a straight beam. That model has no weight, and its segments bend at their end.

Run: python3 validate_dual_catheter_analytic.py      (exits non-zero on failure)
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from torch.autograd.functional import hessian, jacobian

import dual_catheter_analytic as an
import dual_catheter_model as dm
from instrument_spec_dual import CLOSEST_TIPS_M, SETUP, SETUPS
from proper_research.learning.phase8_freespace_surrogate.scripts.common import build_plant, planar_frame

torch.set_num_threads(1)
FAILURES = []
AS_BEFORE = SETUP is SETUPS["first_round"]                # the model that dual_catheter_model.py has, too


def check(name: str, error: float, limit: float) -> None:
    ok = error <= limit
    print(f"  {'ok  ' if ok else 'FAIL'} {name:58s} {error:.1e}  (limit {limit:.0e})")
    if not ok:
        FAILURES.append(name)


def relative(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def torch_ends(u, th, p0, q0):
    """The end and the frame of the inner tube, and those of the outer one."""
    p, q, ends = torch.tensor(p0), torch.tensor(q0)[None], []
    for j, h in enumerate(dm.segment_plan(th[7], th[6])[0]):
        p = p + an.BEND_AT * h * dm._quat_to_R_t(q)[0] @ dm.E1
        q = dm._quat_mul_t(q, dm._quat_exp_body_t(u.reshape(-1, 3)[j][None], h[None]))
        p = p + (1.0 - an.BEND_AT) * h * dm._quat_to_R_t(q)[0] @ dm.E1
        if j + 1 in (an.INNER.node, an.OUTER.node):
            ends.append((p, dm._quat_to_R_t(q)[0]))
    return ends[1], ends[0]


def torch_tips(u, th, p0, q0):
    (p_tip, R_tip), (p_mid, R_mid) = torch_ends(u, th, p0, q0)
    return dm.tip_magnet_pose(p_tip, R_tip, dm.INNER_MAGNET), dm.tip_magnet_pose(p_mid, R_mid, dm.OUTER_MAGNET), R_tip, R_mid


def torch_energy(u, th, p0, q0, mutual):
    E, ends = dm.shaft_elastic_energy(u, *dm.segment_plan(th[7], th[6])), torch_ends(u, th, p0, q0)
    for (p, R), magnet in zip(ends, (dm.INNER_MAGNET, dm.OUTER_MAGNET)):
        E = E + dm.tip_magnet_energy(p, R, magnet, r_src=th[:3], m_src=th[3:6])
        E = E + magnet.weight_n * dm.tip_magnet_pose(p, R, magnet)[0][2]                      # the third axis of the robot frame points up
    if mutual:
        inner, outer, R_tip, R_mid = torch_tips(u, th, p0, q0)
        close = bool(th[6] - th[7] < an.CLOSE_M)                            # charges on the end faces of both magnets
        (x, q), (y, p) = ((torch.tensor(a) for a in magnet.faces[close]) for magnet in (an.INNER, an.OUTER))
        x, y = inner[0] + x @ R_tip.T, outer[0] + y @ R_mid.T
        E = E + an.MU0_OVER_4PI * torch.sum(q[:, None] * p / torch.linalg.norm(x[:, None] - y, dim=2))
    return E


def check_against_autograd(p0, q0, R0, rng) -> None:
    for mutual in (False, True):
        worst = dict.fromkeys(["energy", "gradient", "Hessian", "Hessian symmetry", "G_theta = dg/dtheta",
                               "dtips/du", "dtips/dtheta at fixed strain"], 0.0)
        for n in range(4):
            L_outer = rng.uniform(0.04, 0.09)
            L_inner = L_outer + (rng.uniform(CLOSEST_TIPS_M + 0.0005, an.CLOSE_M) if n % 2 else rng.uniform(0.008, 0.04))
            u = rng.normal(0.0, 12.0, 3 * an.N_SEG)
            r_src = p0 + np.array([-0.17, 0.0, 0.0]) + rng.normal(0.0, 0.03, 3)
            m_src = 24.0 * rng.normal(0.0, 1.0, 3)
            cfg = an.Configuration(u, L_inner, L_outer, r_src, m_src, p0, R0, mutual)
            ut = torch.tensor(u, requires_grad=True)
            th = torch.tensor(np.concatenate([r_src, m_src, [L_inner, L_outer]]), requires_grad=True)
            energy = lambda a, b: torch_energy(a, b, p0, q0, mutual)
            grad_u = lambda b: torch.autograd.grad(energy(ut, b), ut, create_graph=True)[0]
            tips = lambda a, b: torch.cat([m[1] for m in torch_tips(a, b, p0, q0)[:2]])
            G, d_tips = cfg.parameter_derivatives()
            H = cfg.hessian()
            P_u, P_theta = (x.numpy() for x in jacobian(tips, (ut, th), vectorize=True))
            errors = [abs(cfg.energy() / energy(ut, th).item() - 1.0),
                      relative(cfg.gradient(), grad_u(th).detach().numpy()),
                      relative(H, hessian(lambda a: energy(a, th), ut, vectorize=True).numpy()),
                      relative(H, H.T),
                      # Columns differ in units, so each one is compared on its own.
                      max(relative(a, b) for a, b in zip(G.T, jacobian(grad_u, th, vectorize=True).numpy().T)),
                      relative(cfg.tip_strain_jacobian(), P_u), relative(d_tips, P_theta)]
            for key, e in zip(worst, errors):
                worst[key] = max(worst[key], e)
            if AS_BEFORE and not mutual:
                old = dm.total_energy(ut, L_outer=th[7], L_inner=th[6], p0=p0, q0=q0, r_src=th[:3], m_src=th[3:6])
                worst["energy, dual_catheter_model.py"] = max(worst.get("energy, dual_catheter_model.py", 0.0), abs(cfg.energy() / old.item() - 1.0))
        print(f"Hand derivation vs autograd, worst of 4 random shapes, mutual={mutual}")
        for key, e in worst.items():
            check(key, e, 1e-9)


def operating_points(frame):
    """(label, L_inner, L_outer, r_src, m_src) spanning bend direction and gap size."""
    m0 = dm.epm_m0_fixed(frame)
    for forward, lateral, alpha, L_in, L_out in [(0.200, 0.0, 20.0, 0.100, 0.075), (0.200, 0.0, -20.0, 0.100, 0.075),
                                                 (0.180, 0.03, 35.0, 0.090, 0.080), (0.210, -0.02, 60.0, 0.095, 0.060)]:
        a = torch.tensor([forward, lateral, np.deg2rad(alpha), L_in], dtype=torch.float64)
        r, m = dm.a_to_rsrc_msrc_torch(a, base_r=frame.base_r, e_forward=frame.e_forward, e_lateral=frame.e_lateral,
                                       e_normal=frame.e_normal, m0_fixed=m0)
        # A small out-of-plane tilt so that all three directions are exercised.
        m = m.numpy() + 0.1 * np.linalg.norm(m) * frame.e_normal
        yield f"alpha={alpha:+.0f} gap={1e3 * (L_in - L_out):.0f}mm", L_in, L_out, r.numpy(), m


def check_jacobian_and_solver(frame, p0, q0) -> None:
    for label, L_in, L_out, r_src, m_src in operating_points(frame):
        print(f"Equilibrium, {label}")
        for mutual in (False, True):
            solution = an.solve(L_in, L_out, r_src, m_src, p0, q0, mutual=mutual)
            check(f"stable equilibrium found, mutual={mutual}", 0.0 if solution.converged else 1.0, 0.5)
            theta = np.concatenate([r_src, m_src, [L_in, L_out]])
            steps = np.array([2e-5] * 3 + [2e-4 * np.linalg.norm(m_src)] * 3 + [1e-5] * 2)
            u = solution.configuration.u
            numeric = np.empty((6, 8))
            for k, step in enumerate(steps):
                plus, minus = theta.copy(), theta.copy()
                plus[k] += step
                minus[k] -= step
                tips = [an.solve(t[6], t[7], t[:3], t[3:6], p0, q0, u, mutual=mutual).configuration.tips.reshape(-1)
                        for t in (plus, minus)]
                numeric[:, k] = (tips[0] - tips[1]) / (2.0 * step)
            J = solution.configuration.jacobian()
            check(f"implicit Jacobian vs re-solved differences, mutual={mutual}",
                  max(relative(a, b) for a, b in zip(J.T, numeric.T)), 1e-4)
            if AS_BEFORE and not mutual:                                   # both solvers start from a straight beam
                old = dm.solve_coupled_equilibrium(L_outer=L_out, L_inner=L_in, p0=p0, q0=q0, r_src=r_src, m_src=m_src)
                gap = np.concatenate([old.inner_measured_tip, old.outer_measured_tip]) - solution.configuration.tips.reshape(-1)
                check("tips vs existing LBFGS solver (mm)", 1e3 * np.max(np.abs(gap)), 1e-3)


def main() -> None:
    plant = build_plant()
    frame = planar_frame(plant)
    p0, q0 = np.asarray(frame.base_r, float), np.asarray(plant.model.base.q0_ur, float)
    assert (an.N_OVERLAP, an.N_EXPOSED) == (dm.N_SEG_OVERLAP, dm.N_SEG_INNER_ONLY)
    R0 = dm._quat_to_R_t(torch.tensor(q0)[None])[0].numpy()
    check_against_autograd(p0, q0, R0, np.random.default_rng(0))
    check_jacobian_and_solver(frame, p0, q0)
    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}")
    sys.exit(bool(FAILURES))


if __name__ == "__main__":
    main()
