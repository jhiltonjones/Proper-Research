"""Closed-form model of two bonded coaxial catheters with opposite-facing tip magnets.

Derived in DUAL_CATHETER_JACOBIAN_DERIVATION.md; "Eq. n" refers to that document.
Segments and parameters match dual_catheter_model.py, which is not modified. That model leaves out the push
between the tip magnets and their weight, and its segments bend at their end. With mutual=False and the setup
"first_round" of instrument_spec_dual.py the two models are the same.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from math import factorial
from pathlib import Path

import numpy as np

_ORIGINAL_REPO_ROOT = Path("/Users/jackhilton-jones/Proper-Research")
_THIS_DIR = Path(__file__).resolve().parent
for _path in (str(_ORIGINAL_REPO_ROOT), str(_THIS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from instrument_spec_dual import INNER_MAGNET, INNER_SHAFT, OUTER_MAGNET, OUTER_SHAFT, SETUP

MU0_OVER_4PI = 1e-7
AXIAL = np.array([-1.0, 0.0, 0.0])   # body-frame axis pointing towards the tip
DOWN = np.array([0.0, 0.0, -1.0])    # in the robot frame
BEND_AT = SETUP.bend_at              # a segment runs straight, turns at this part of its length, and runs straight again (Eq. 2)
N_OVERLAP, N_EXPOSED = 14, 10
N_SEG = N_OVERLAP + N_EXPOSED

_K_INNER = np.array([INNER_SHAFT.GJ, INNER_SHAFT.EI, INNER_SHAFT.EI])
_K_OUTER = np.array([OUTER_SHAFT.GJ, OUTER_SHAFT.EI, OUTER_SHAFT.EI])
K_SEG = np.vstack([np.tile(_K_INNER + _K_OUTER, (N_OVERLAP, 1)), np.tile(_K_INNER, (N_EXPOSED, 1))])

# d(segment length)/d[L_inner, L_outer]; lengths are linear in L, so h = DH_DL @ L (Eq. 1).
DH_DL = np.vstack([np.tile([0.0, 1.0 / N_OVERLAP], (N_OVERLAP, 1)),
                   np.tile([1.0 / N_EXPOSED, -1.0 / N_EXPOSED], (N_EXPOSED, 1))])

_LOWER = np.kron(np.tril(np.ones((N_SEG, N_SEG))), np.ones((3, 3)))
_STRICT_LOWER = np.kron(np.tril(np.ones((N_SEG, N_SEG)), -1), np.ones((3, 3)))


@dataclass(frozen=True)
class TipMagnet:
    node: int                  # chain node the magnet is bonded to
    length_m: float
    moment_body: np.ndarray    # A m^2; the two tubes have opposite signs
    faces: tuple               # charges that stand for it close up: (places from its centre (n, 3), charges in A m) for far and for close magnets
    weight_n: float = 0.0      # in blood


CLOSE_M = 4e-3                 # with L_inner - L_outer below this, the magnets get more charges
ROUNDING_J = 1e-16             # error of the energy: that of the charges close up is what is left of a sum of about 3 mJ of either sign


def end_faces(spec, circles: int, points: int) -> tuple[np.ndarray, np.ndarray]:
    """A uniformly magnetised ring acts like its two end faces with magnetic charge, positive where the magnetisation leaves it. Here the charge of
    each face sits on `circles` circles of `points` points. The circles are Gauss points in r^2, so that a few are enough."""
    x, w = np.polynomial.legendre.leggauss(circles)
    out, bore = (0.5 * spec.outer_diameter_m) ** 2, (0.5 * spec.inner_diameter_m) ** 2
    r = np.repeat(np.sqrt(0.5 * (out + bore) + 0.5 * (out - bore) * x), points)
    charge = np.repeat(0.5 * w, points) * spec.moment_a_m2 / spec.length_m / points
    angle = np.tile(2.0 * np.pi * np.arange(points) / points, circles)
    face, end = np.column_stack([0.0 * r, r * np.cos(angle), r * np.sin(angle)]), 0.5 * spec.length_m * np.asarray(spec.magnetization_axis_body)
    return np.concatenate([face + end, face - end]), np.concatenate([charge, -charge])


def _tip_magnet(node: int, spec, *counts) -> TipMagnet:
    return TipMagnet(node, spec.length_m, spec.moment_a_m2 * np.asarray(spec.magnetization_axis_body), tuple(end_faces(spec, *n) for n in counts),
                     spec.weight_n)


INNER = _tip_magnet(N_SEG, INNER_MAGNET, (1, 6), (2, 6))
OUTER = _tip_magnet(N_OVERLAP, OUTER_MAGNET, (2, 8), (2, 10))


def skew(a: np.ndarray) -> np.ndarray:
    S = np.zeros(a.shape + (3,))
    S[..., 0, 1], S[..., 0, 2] = -a[..., 2], a[..., 1]
    S[..., 1, 0], S[..., 1, 2] = a[..., 2], -a[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -a[..., 1], a[..., 0]
    return S


def _series(offset: int, terms: int = 16) -> np.ndarray:
    return np.array([(-1.0) ** n / factorial(2 * n + offset) for n in range(terms)])


# Power series in |w|^2, free of small-angle cancellation:
# sin(t)/t, b = (1-cos t)/t^2, c = (t-sin t)/t^3, b'(t)/t, c'(t)/t.
_ORDER = 2.0 * np.arange(1, 16)
_ROTATION_SERIES = np.column_stack([_series(1)[:15], _series(2)[:15], _series(3)[:15],
                                    _ORDER * _series(2)[1:], _ORDER * _series(3)[1:]])


def _rotation(w: np.ndarray):
    """exp([w]x), its left Jacobian, and (b, c, b'/t, c'/t) for a stack of rotation vectors."""
    powers = np.sum(w * w, axis=1)[:, None] ** np.arange(15)
    a, b, c, db, dc = (powers @ _ROTATION_SERIES).T[:, :, None, None]
    S = skew(w)
    S2 = S @ S
    return np.eye(3) + a * S + b * S2, np.eye(3) + b * S + c * S2, (b, c, db, dc)


def dipole_field(rho: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Field B at offset rho from a dipole m, and its gradient G = dB/drho (Eq. 5)."""
    r = np.linalg.norm(rho)
    n = rho / r
    mn = m @ n
    B = MU0_OVER_4PI / r**3 * (3.0 * mn * n - m)
    G = 3.0 * MU0_OVER_4PI / r**4 * (mn * np.eye(3) + np.outer(m, n) + np.outer(n, m)
                                     - 5.0 * mn * np.outer(n, n))
    return B, G


def field_curvature(rho: np.ndarray, m: np.ndarray, M: np.ndarray) -> np.ndarray:
    """T = dF/drho for the force F = G M on a dipole M (Eq. 5)."""
    r = np.linalg.norm(rho)
    n = rho / r
    a, b, c = m @ n, M @ n, m @ M
    q = a * M + b * m
    return 3.0 * MU0_OVER_4PI / r**5 * (
        np.outer(M, m) + np.outer(m, M) + c * np.eye(3)
        - 5.0 * (np.outer(q, n) + np.outer(n, q) + c * np.outer(n, n) + a * b * np.eye(3))
        + 35.0 * a * b * np.outer(n, n))


@dataclass
class Load:
    """A tip magnet, M at the place c, in the field of the external magnet m, which is at c - rho. It loads the segments [first, node).

    Every load is described by the same quantities. When its body moves by dc and turns by dphi, the force and the moment on it change by
    dF = T dc - Q dphi and dtau = -Q' dc + V' dphi."""
    node: int
    c: np.ndarray
    M: np.ndarray
    rho: np.ndarray
    m: np.ndarray
    first: int = 0

    def __post_init__(self):
        self.B, self.G = dipole_field(self.rho, self.m)
        self.F, self.tau, self.energy = self.G @ self.M, np.cross(self.M, self.B), -float(self.M @ self.B)
        self.T, self.Q, self.V = field_curvature(self.rho, self.m, self.M), self.G @ skew(self.M), skew(self.M) @ skew(self.B)


class Pair:
    """The inner tip magnet in the field of the outer one. Each charge q of the one at c + rho and each p of the other repel each other like electric
    charges, with the energy q p / distance. So the load is a sum of forces, each of which changes by T with the place of its charge (Eq. 8)."""
    node, first = INNER.node, OUTER.node

    def __init__(self, c, R, c_outer, R_outer, close: int, magnets=(INNER, OUTER)):
        (rho, q), (sigma, p) = (magnet.faces[close] for magnet in magnets)
        rho, sigma = rho @ R.T, sigma @ R_outer.T
        d = (c + rho)[:, None] - (c_outer + sigma)
        r2 = np.sum(d * d, axis=2)
        energy = MU0_OVER_4PI * q[:, None] * p / np.sqrt(r2)
        push = energy / r2
        F, S = np.einsum("ab,abi->ai", push, d), skew(rho)
        T = np.sum(push, axis=1)[:, None, None] * np.eye(3) - 3.0 * np.einsum("ab,abi,abj->aij", push / r2, d, d)
        self.c, self.energy = c, float(np.sum(energy))
        self.F, self.tau, self.T = F.sum(axis=0), np.cross(rho, F).sum(axis=0), T.sum(axis=0)
        self.Q, self.V = (T @ S).sum(axis=0), (S @ skew(F) - S @ T @ S).sum(axis=0)


class Force:
    """A force on the point c, which is fixed to a node, and how it changes with the place of that point."""
    first, energy, tau, Q, V = 0, 0.0, np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3))

    def __init__(self, node, c, F, T=np.zeros((3, 3))):
        self.node, self.c, self.F, self.T = node, c, F, T


class Weight(Force):
    """Of a tip magnet: the same force wherever it is."""

    def __init__(self, magnet: TipMagnet, c):
        super().__init__(magnet.node, c, magnet.weight_n * DOWN)
        self.energy = -float(self.F @ c)


class Configuration:
    """The pair at strains u and parameters theta = [r_src, m_src, L_inner, L_outer]."""
    magnets = INNER, OUTER

    def __init__(self, u, L_inner, L_outer, r_src, m_src, p0, R0, mutual=True):
        if not 0.0 < L_outer < L_inner:
            raise ValueError(f"require 0 < L_outer < L_inner; got {L_outer=}, {L_inner=}")
        self.u = np.asarray(u, float).reshape(N_SEG, 3)
        self.h = DH_DL @ np.array([L_inner, L_outer])
        self.rotvec = self.h[:, None] * self.u
        step, left_jacobian, self.rotation_coefficients = _rotation(self.rotvec)

        self.R = np.empty((N_SEG + 1, 3, 3))
        self.R[0] = R0
        for j in range(N_SEG):
            self.R[j + 1] = self.R[j] @ step[j]
        self.t = self.R @ AXIAL
        before, after = BEND_AT * self.h[:, None] * self.t[:-1], (1.0 - BEND_AT) * self.h[:, None] * self.t[1:]
        self.p = np.vstack([p0, p0 + np.cumsum(before + after, axis=0)])                  # Eq. 2
        self.pivot = self.p[:-1] + before                                                 # where each segment turns
        self.W = self.h[:, None, None] * (self.R[:-1] @ left_jacobian)                    # Eq. 3

        self.centre = {m.node: self.p[m.node] + 0.5 * m.length_m * self.t[m.node] for m in (INNER, OUTER)}
        self.moment = {m.node: self.R[m.node] @ m.moment_body for m in (INNER, OUTER)}
        self.tips = np.stack([self.p[m.node] + m.length_m * self.t[m.node] for m in (INNER, OUTER)])

        c, M = self.centre, self.moment
        self.loads = [Load(m.node, c[m.node], M[m.node], c[m.node] - r_src, np.asarray(m_src, float)) for m in (INNER, OUTER)]
        if mutual:
            # An internal force pair: it cancels on every segment upstream of both magnets (section 6).
            self.loads.append(Pair(c[INNER.node], self.R[INNER.node], c[OUTER.node], self.R[OUTER.node], int(L_inner - L_outer < CLOSE_M),
                                   self.magnets))
        if SETUP.weight:
            self.loads += [Weight(m, c[m.node]) for m in (INNER, OUTER)]

    def energy(self) -> float:
        elastic = 0.5 * np.sum(self.h[:, None] * K_SEG * self.u**2)
        return float(elastic + sum(ld.energy for ld in self.loads))                       # Eq. 4

    def lever(self, x: np.ndarray, first: int, node: int) -> np.ndarray:
        """dx/du over segments [first, node), for a point x fixed to `node` (Eq. 3): (3, 3n)."""
        blocks = -skew(x - self.pivot[first:node]) @ self.W[first:node]
        return blocks.transpose(1, 0, 2).reshape(3, -1)

    def carried_moment(self) -> np.ndarray:
        """Moment v_j that the loads send through each segment (Eq. 6)."""
        v = np.zeros((N_SEG, 3))
        for ld in self.loads:
            s = slice(ld.first, ld.node)
            v[s] += ld.tau + np.cross(ld.c - self.pivot[s], ld.F)
        return v

    def gradient(self) -> np.ndarray:
        g = self.h[:, None] * K_SEG * self.u
        g -= np.einsum("jba,jb->ja", self.W, self.carried_moment())                      # Eq. 6
        return g.reshape(-1)

    def hessian(self) -> np.ndarray:
        """d2(energy)/du2 (Eq. 7)."""
        H = np.zeros((3 * N_SEG, 3 * N_SEG))
        W_all = self.W.transpose(1, 0, 2).reshape(3, -1)
        for ld in self.loads:
            s = slice(3 * ld.first, 3 * ld.node)
            W, C = W_all[:, s], self.lever(ld.c, ld.first, ld.node)
            Y = C.T @ ld.Q @ W
            H[s, s] += Y + Y.T - C.T @ ld.T @ C - W.T @ ld.V @ W - C.T @ skew(ld.F) @ W
        full = _LOWER * H + (_STRICT_LOWER * H).T

        v = self.carried_moment()
        diagonal = self.W.transpose(0, 2, 1) @ skew(v) @ self.W - self._rotation_curvature(v)
        diagonal[:, range(3), range(3)] += self.h[:, None] * K_SEG
        for j in range(N_SEG):
            full[3 * j:3 * j + 3, 3 * j:3 * j + 3] += diagonal[j]
        return full

    def _rotation_curvature(self, v: np.ndarray) -> np.ndarray:
        """d(W_j^T v_j)/du_j at fixed R_j and v_j (Eq. 7)."""
        b, c, db, dc = self.rotation_coefficients
        w = self.rotvec
        y = np.einsum("jba,jb->ja", self.R[:-1], v)
        wy = np.sum(w * y, axis=1, keepdims=True)
        w2 = np.sum(w * w, axis=1, keepdims=True)
        outer = lambda p, q: p[:, :, None] * q[:, None, :]
        D = (b * skew(y) - db * outer(np.cross(w, y), w) + dc * outer(w * wy - y * w2, w)
             + c * (wy[:, :, None] * np.eye(3) + outer(w, y) - 2.0 * outer(y, w)))
        return self.h[:, None, None] ** 2 * D

    def parameter_derivatives(self) -> tuple[np.ndarray, np.ndarray]:
        """G_theta = dg/dtheta (Eq. 9-10) and dtips/dtheta at fixed strain, 8 columns each."""
        dh = np.hstack([np.zeros((N_SEG, 6)), DH_DL])
        curvature = np.einsum("jab,jb->ja", self.R[:-1], self.u)
        phi, dp = np.zeros((N_SEG + 1, 3, 8)), np.zeros((N_SEG + 1, 3, 8))
        phi[1:] = np.cumsum(curvature[:, :, None] * dh[:, None, :], axis=0)
        dt = -skew(self.t) @ phi
        stretch = lambda part, t, dt: part * (t[:, :, None] * dh[:, None, :] + self.h[:, None, None] * dt)
        before = stretch(BEND_AT, self.t[:-1], dt[:-1])
        dp[1:] = np.cumsum(before + stretch(1.0 - BEND_AT, self.t[1:], dt[1:]), axis=0)
        d_pivot = dp[:-1] + before

        dc = {m.node: dp[m.node] + 0.5 * m.length_m * dt[m.node] for m in (INNER, OUTER)}
        dM = {m.node: -skew(self.moment[m.node]) @ phi[m.node] for m in (INNER, OUTER)}
        d_tips = np.vstack([dp[m.node] + m.length_m * dt[m.node] for m in (INNER, OUTER)])

        v = self.carried_moment()
        dv = np.zeros((N_SEG, 3, 8))
        for ld in self.loads:
            a, b, move, turn = ld.node, OUTER.node, dc[ld.node], phi[ld.node]
            dF, d_tau = np.zeros((2, 3, 8))                                # and this is all for a weight
            if isinstance(ld, Pair):                                       # it only feels how the inner magnet moves in the frame of the outer one
                move, turn = dc[a] - dc[b] + skew(ld.c - self.centre[b]) @ phi[b], phi[a] - phi[b]
                dF, d_tau = -skew(ld.F) @ phi[b], -skew(ld.tau) @ phi[b]
            elif isinstance(ld, Load):
                move, dm = dc[a] - np.eye(3, 8), np.eye(3, 8, k=3)
                dF = dipole_field(ld.rho, ld.M)[1] @ dm
                d_tau = skew(ld.M) @ np.column_stack([dipole_field(ld.rho, e)[0] for e in np.eye(3)]) @ dm
            dF, d_tau = dF + ld.T @ move - ld.Q @ turn, d_tau - ld.Q.T @ move + ld.V.T @ turn
            s = slice(ld.first, a)
            dv[s] += d_tau - skew(ld.F) @ (dc[a] - d_pivot[s]) + skew(ld.c - self.pivot[s]) @ dF

        W_T = self.W.transpose(0, 2, 1)
        dg = (K_SEG * self.u)[:, :, None] * dh[:, None, :]
        dg -= np.einsum("jba,jb->ja", self.R[1:], v)[:, :, None] * dh[:, None, :]
        dg -= W_T @ (dv + skew(v) @ phi[:-1])
        return dg.reshape(-1, 8), d_tips

    def tip_strain_jacobian(self) -> np.ndarray:
        """d[inner tip, outer tip]/du; the outer tip ignores strain beyond it (Eq. 11): (6, 3N)."""
        P_u = np.zeros((6, 3 * N_SEG))
        for row, m in enumerate((INNER, OUTER)):
            P_u[3 * row:3 * row + 3, :3 * m.node] = self.lever(self.tips[row], 0, m.node)
        return P_u

    def jacobian(self) -> np.ndarray:
        """d[inner tip, outer tip]/dtheta along the equilibrium (Eq. 12): (6, 8)."""
        G_theta, d_tips = self.parameter_derivatives()
        return d_tips - self.tip_strain_jacobian() @ np.linalg.solve(self.hessian(), G_theta)


@dataclass
class Solution:
    configuration: Configuration
    converged: bool
    iterations: int
    # Smallest eigenvalue of H relative to the elastic stiffness: 1 with no magnets, 0 at a snap.
    stiffness_ratio: float

    @property
    def u_flat(self) -> np.ndarray:
        return self.configuration.u.reshape(-1)


def solve(L_inner, L_outer, r_src, m_src, p0, q0, u0=None, *, mutual=True,
          tol=1e-7, max_step=10.0, max_iter=200) -> Solution:
    """Stable equilibrium by damped Newton. `tol` bounds the last strain correction (rad/m),
    so convergence is judged in the units of the unknown rather than by a gradient size."""
    w, x, y, z = np.asarray(q0, float) / np.linalg.norm(q0)
    S = skew(np.array([x, y, z]))
    R0 = np.eye(3) + 2.0 * w * S + 2.0 * S @ S
    build = lambda strain: Configuration(strain, L_inner, L_outer, r_src, m_src, p0, R0, mutual)

    cfg = build(np.zeros(3 * N_SEG) if u0 is None else u0)
    scale = 1.0 / np.sqrt((cfg.h[:, None] * K_SEG).reshape(-1))
    for iteration in range(1, max_iter + 1):
        energy, g = cfg.energy(), cfg.gradient()
        lam, V = np.linalg.eigh(scale[:, None] * cfg.hessian() * scale)
        step = -scale * (V @ ((V.T @ (scale * g)) / np.maximum(np.abs(lam), 1e-6)))
        size = np.max(np.abs(step))
        u = cfg.u.reshape(-1)
        if size < tol:
            return Solution(build(u + step), bool(lam[0] > 0.0), iteration, float(lam[0]))
        step *= min(1.0, max_step / size)
        fraction = 1.0
        while True:
            trial = build(u + fraction * step)
            # Near the solution the energy change drops below rounding error; the allowance lets Newton finish.
            if trial.energy() <= energy + 1e-4 * fraction * (g @ step) + ROUNDING_J or fraction < 1e-8:
                break
            fraction *= 0.5
        cfg = trial
    return Solution(cfg, False, max_iter, float(lam[0]))


def to_joint_space(J_theta: np.ndarray, arm_jacobian: np.ndarray, m_src: np.ndarray) -> np.ndarray:
    """Columns [r_src, m_src, L_inner, L_outer] -> [q1..q6, L_inner, L_outer] (Eq. 13)."""
    dm_dq = np.cross(arm_jacobian[3:].T, m_src).T
    J_q = J_theta[:, :3] @ arm_jacobian[:3] + J_theta[:, 3:6] @ dm_dq
    return np.hstack([J_q, J_theta[:, 6:]])


def q_to_output(q, L_inner, L_outer, *, p0, q0_body, u0=None, mutual=True):
    """Drop-in for dual_catheter_mpc_sim.q_to_output: (inner tip, outer tip, solution)."""
    # Imported here so that the MPC script can import this module.
    from dual_catheter_mpc_sim import q_to_r_src_m_src
    r_src, m_src = q_to_r_src_m_src(q)
    solution = solve(L_inner, L_outer, r_src, m_src, p0, q0_body, u0, mutual=mutual)
    return (*solution.configuration.tips, solution)


def linearize(z, *, p0, q0_body, u0=None, mutual=True):
    """Drop-in for dual_catheter_mpc_sim.linearize: (tips (6,), J (6, 8), strains)."""
    from dual_catheter_mpc_sim import q_to_geometric_jacobian, q_to_r_src_m_src
    *_, solution = q_to_output(z[:6], z[6], z[7], p0=p0, q0_body=q0_body, u0=u0, mutual=mutual)
    if not solution.converged:
        raise RuntimeError(f"no stable equilibrium found (stiffness ratio {solution.stiffness_ratio:.3g})")
    cfg = solution.configuration
    J = to_joint_space(cfg.jacobian(), q_to_geometric_jacobian(z[:6]), q_to_r_src_m_src(z[:6])[1])
    return cfg.tips.reshape(-1), J, solution.u_flat
