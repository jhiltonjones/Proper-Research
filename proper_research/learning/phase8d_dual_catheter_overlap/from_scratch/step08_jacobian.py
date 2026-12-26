"""Step 8. How shape and tips change with the inputs: the Jacobian, without solving the beam again."""
import os

import numpy as np

from step01_instrument import BEND_AT, DH_DL, INNER, KAPPA, N, OUTER
from step02_rotations import skew
from step04_dipole import dipole
from step06_beam import example_theta
from step07_solve import solve


def slopes_of_gradient(beam):
    """dg/dtheta at fixed strains (72, 8), Eq. 9-10, and what theta does to the two tips directly (6, 8)."""
    dh = np.hstack([np.zeros((N, 6)), DH_DL])  # only the two lengths change the segments
    # How the nodes turn (phi) and move (dp) when a length changes and the strains stay as they are
    phi, dp = np.zeros((N + 1, 3, 8)), np.zeros((N + 1, 3, 8))
    phi[1:] = np.cumsum((beam.R[:-1] @ beam.u[:, :, None]) * dh[:, None, :], axis=0)
    dt = -skew(beam.t) @ phi
    stretch = lambda part, t, dt: part * (t[:, :, None] * dh[:, None, :] + beam.h[:, None, None] * dt)
    before = stretch(BEND_AT, beam.t[:-1], dt[:-1])
    dp[1:] = np.cumsum(before + stretch(1.0 - BEND_AT, beam.t[1:], dt[1:]), axis=0)
    d_pivot = dp[:-1] + before
    at = lambda node, ahead: dp[node] + ahead * dt[node]  # the same for a point ahead of a node
    d_tips = np.vstack([at(m.node, m.length) for m in (INNER, OUTER)])

    v, dv, turn_of_source = beam.moments(), np.zeros((N, 3, 8)), np.eye(3, 8, k=3)
    for load in beam.loads:
        a, dc = load.node, at(load.node, load.ahead)
        if load.part:  # a point between two nodes also moves when its segment grows
            dc = dc + load.part * np.outer(beam.t[a], dh[a if load.part > 0.0 else a - 1])
        if load.kind == "field":
            move, turn = dc - np.eye(3, 8), phi[a]  # what counts is its place, seen from the external magnet
            n, r = load.rho / np.linalg.norm(load.rho), np.linalg.norm(load.rho)
            # the field for another moment
            dB = KAPPA / r**3 * (3.0 * np.outer(n, n) - np.eye(3)) @ turn_of_source
            dF, dtau = dipole(load.rho, load.M)[1] @ turn_of_source, skew(load.M) @ dB
        elif load.kind == "pair":  # what counts is the motion in the frame of the outer magnet
            b = OUTER.node
            c_outer = beam.p[b] + 0.5 * OUTER.length * beam.t[b]
            move, turn = dc - at(b, 0.5 * OUTER.length) + skew(load.c - c_outer) @ phi[b], phi[a] - phi[b]
            dF, dtau = -skew(load.F) @ phi[b], -skew(load.tau) @ phi[b]
        else:  # a weight, or a wall (step 19): the magnet and the lengths do not change it
            move, turn, dF, dtau = dc, phi[a], 0.0, 0.0
        dF, dtau = dF + load.T @ move - load.Q @ turn, dtau - load.Q.T @ move + load.V.T @ turn
        s = slice(load.first, a)
        dv[s] += dtau - skew(load.F) @ (dc - d_pivot[s]) + skew(load.c - beam.pivot[s]) @ dF

    dg = (beam.K * beam.u - np.einsum("jba,jb->ja", beam.R[1:], v))[:, :, None] * dh[:, None, :]
    dg = dg - beam.W.transpose(0, 2, 1) @ (dv + skew(v) @ phi[:-1])
    return dg.reshape(3 * N, 8), d_tips


def add_slopes(beam):
    """Fills in `du`, how the strains follow the inputs (72, 8), and `J`, how the two tips do (6, 8): Eq.
    11-12."""
    G, d_tips = slopes_of_gradient(beam)
    beam.H = beam.hessian()
    beam.du = -np.linalg.solve(beam.H, G)
    # d(tips)/du
    beam.S = np.vstack([beam.lever(beam.tips[0], INNER.node), beam.lever(beam.tips[1], OUTER.node)])
    beam.J = d_tips + beam.S @ beam.du
    return beam


if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import add_slopes


if __name__ == "__main__":
    from step01_instrument import off
    np.set_printoptions(precision=3, suppress=True, linewidth=110)
    theta = example_theta()
    beam = add_slopes(solve(theta))
    measured = np.empty((6, 8))
    for i, step in enumerate(np.r_[np.full(3, 1e-5), np.full(3, 1e-3), 1e-5, 1e-5]):
        plus, minus = (solve(theta + sign * step * np.eye(8)[i], beam.u) for sign in (1, -1))
        measured[:, i] = (plus.tips - minus.tips).reshape(-1) / (2 * step)
    print("d(inner tip)/d[place of the magnet, its moment, L_inner, L_outer]\n", beam.J[:3])
    print("each column off by", [f"{off(beam.J[:, i], measured[:, i]):.0e}" for i in range(8)])
