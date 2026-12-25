"""Check every hand-derived term in dual_catheter_analytic.py against an independent calculation.

1. Energy, gradient, Hessian, G_theta and tip derivatives against autograd of
   dual_catheter_model.total_energy, at random 3D shapes away from equilibrium.
2. The implicit Jacobian against finite differences of re-solved equilibria.
3. Equilibria against the existing LBFGS solver, both started from a straight beam.

Run: python3 validate_dual_catheter_analytic.py      (exits non-zero on failure)
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from torch.autograd.functional import hessian, jacobian

import dual_catheter_analytic as an
import dual_catheter_model as dm
from proper_research.learning.phase8_freespace_surrogate.scripts.common import build_plant, planar_frame

torch.set_num_threads(1)
FAILURES = []


def check(name: str, error: float, limit: float) -> None:
    ok = error <= limit
    print(f"  {'ok  ' if ok else 'FAIL'} {name:58s} {error:.1e}  (limit {limit:.0e})")
    if not ok:
        FAILURES.append(name)


def relative(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def torch_tips(u, th, p0, q0):
    ds, _ = dm.segment_plan(th[7], th[6])
    _, p_tip, R_tip, p_mid, R_mid = dm.integrate_combined(u, ds, p0=p0, q0=q0)
    inner = dm.tip_magnet_pose(p_tip, R_tip, dm.INNER_MAGNET)
    outer = dm.tip_magnet_pose(p_mid, R_mid, dm.OUTER_MAGNET)
    return inner, outer, R_tip, R_mid


def torch_energy(u, th, p0, q0, mutual):
    E = dm.total_energy(u, L_outer=th[7], L_inner=th[6], p0=p0, q0=q0, r_src=th[:3], m_src=th[3:6])
    if mutual:
        inner, outer, R_tip, R_mid = torch_tips(u, th, p0, q0)
        outer_axis = torch.tensor(dm.OUTER_MAGNET.magnetization_axis_body, dtype=torch.float64)
        inner_node = inner[0] - 0.5 * dm.INNER_MAGNET.length_m * inner[2]
        spots = torch.tensor(an.OUTER.spots)
        for spot in spots:                                                  # the dipoles that stand for the outer ring
            E = E + dm.tip_magnet_energy(inner_node, R_tip, dm.INNER_MAGNET, r_src=outer[0] + R_mid @ spot,
                                         m_src=dm.OUTER_MAGNET.moment_a_m2 / len(spots) * (R_mid @ outer_axis))
    return E


def check_against_autograd(p0, q0, R0, rng) -> None:
    for mutual in (False, True):
        worst = dict.fromkeys(["energy", "gradient", "Hessian", "Hessian symmetry", "G_theta = dg/dtheta",
                               "dtips/du", "dtips/dtheta at fixed strain"], 0.0)
        for _ in range(4):
            L_outer = rng.uniform(0.04, 0.09)
            L_inner = L_outer + rng.uniform(0.008, 0.04)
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
            if not mutual:   # both solvers start from a straight beam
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
