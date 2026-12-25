"""Closed-form model of two bonded coaxial catheters with opposite-facing tip magnets.

Derived in DUAL_CATHETER_JACOBIAN_DERIVATION.md; "Eq. n" refers to that document.
Discretisation and parameters match dual_catheter_model.py, which is not modified:
with mutual=False the two models are the same.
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

from instrument_spec_dual import INNER_MAGNET, INNER_SHAFT, OUTER_MAGNET, OUTER_SHAFT

MU0_OVER_4PI = 1e-7
AXIAL = np.array([-1.0, 0.0, 0.0])   # body-frame axis pointing towards the tip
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
    spots: np.ndarray          # (n, 3): the dipoles that stand for it close up, from its centre


def _spots(spec) -> np.ndarray:
    """From afar a magnet is a dipole. Close up, the second moment <z^2> - <r^2>/2 of its material counts too. It nearly vanishes for a ring of
    2.0/1.2 mm that is 2 mm long. Six dipoles on a circle give a wide, short ring the right one: with the ring of 3.5/2.5 x 1 mm, the push
    on the inner magnet is right to 2 % from 3 mm between the centres on; that of a single dipole is 19 % too large at 8 mm and twice as large
    at 4 mm."""
    squared = (spec.outer_diameter_m**2 + spec.inner_diameter_m**2) / 8.0 - spec.length_m**2 / 6.0
    if squared < (2e-4) ** 2:
        return np.zeros((1, 3))
    angle = 2.0 * np.pi * np.arange(6) / 6
    return np.sqrt(squared) * np.column_stack([np.zeros(6), np.cos(angle), np.sin(angle)])


def _tip_magnet(node: int, spec) -> TipMagnet:
    return TipMagnet(node, spec.length_m, spec.moment_a_m2 * np.asarray(spec.magnetization_axis_body), _spots(spec))


INNER = _tip_magnet(N_SEG, INNER_MAGNET)
OUTER = _tip_magnet(N_OVERLAP, OUTER_MAGNET)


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


def _fields(rho: np.ndarray, m: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """B, G and T for a stack of offsets rho (n, 3)."""
    r = np.linalg.norm(rho, axis=1)
    n = rho / r[:, None]
    a, b, c = n @ m, n @ M, m @ M
    outer = lambda x, y: x[..., :, None] * y[..., None, :]
    nn, I = outer(n, n), np.eye(3)
    mn, qn = outer(m, n), outer(a[:, None] * M + b[:, None] * m, n)
    size = lambda x: x[:, None, None]
    B = MU0_OVER_4PI * (3.0 * a[:, None] * n - m) / r[:, None] ** 3
    G = 3.0 * MU0_OVER_4PI / size(r) ** 4 * (size(a) * I + mn + mn.transpose(0, 2, 1) - 5.0 * size(a) * nn)
    T = 3.0 * MU0_OVER_4PI / size(r) ** 5 * (outer(M, m) + outer(m, M) + c * I - 5.0 * (qn + qn.transpose(0, 2, 1) + c * nn + size(a * b) * I)
                                             + 35.0 * size(a * b) * nn)
    return B, G, T


@dataclass
class Load:
    """A tip magnet in the field of a source, loading segments [first, magnet.node). The source is a dipole m, or several of them, each m."""
    magnet: TipMagnet
    first: int
    source: TipMagnet | None   # None: the external magnet
    c: np.ndarray
    M: np.ndarray
    rho: np.ndarray            # from the source: (3,), or (n, 3)
    m: np.ndarray

    def __post_init__(self):
        if self.rho.ndim == 1:
            self.B, self.G = dipole_field(self.rho, self.m)
            self.T = field_curvature(self.rho, self.m, self.M)
        else:                                                                             # their fields add up
            self.B, self.G, self.T = (x.sum(axis=0) for x in _fields(self.rho, self.m, self.M))
        self.F = self.G @ self.M
        self.tau = np.cross(self.M, self.B)


class Configuration:
    """The pair at strains u and parameters theta = [r_src, m_src, L_inner, L_outer]."""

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
        self.p = np.vstack([p0, p0 + np.cumsum(self.h[:, None] * self.t[:-1], axis=0)])   # Eq. 2
        self.W = self.h[:, None, None] * (self.R[:-1] @ left_jacobian)                    # Eq. 3

        self.centre = {m.node: self.p[m.node] + 0.5 * m.length_m * self.t[m.node] for m in (INNER, OUTER)}
        self.moment = {m.node: self.R[m.node] @ m.moment_body for m in (INNER, OUTER)}
        self.tips = np.stack([self.p[m.node] + m.length_m * self.t[m.node] for m in (INNER, OUTER)])

        c, M = self.centre, self.moment
        self.loads = [Load(m, 0, None, c[m.node], M[m.node], c[m.node] - r_src, np.asarray(m_src, float))
                      for m in (INNER, OUTER)]
        if mutual:
            # An internal force pair: it cancels on every segment upstream of both magnets (Eq. 8).
            self.spots = OUTER.spots @ self.R[OUTER.node].T
            self.loads.append(Load(INNER, N_OVERLAP, OUTER, c[INNER.node], M[INNER.node],
                                   c[INNER.node] - c[OUTER.node] - self.spots, M[OUTER.node] / len(self.spots)))

    def energy(self) -> float:
        elastic = 0.5 * np.sum(self.h[:, None] * K_SEG * self.u**2)
        return float(elastic - sum(ld.M @ ld.B for ld in self.loads))                     # Eq. 4

    def lever(self, x: np.ndarray, first: int, node: int) -> np.ndarray:
        """dx/du over segments [first, node), for a point x fixed to `node` (Eq. 3): (3, 3n)."""
        blocks = -skew(x - self.p[first + 1:node + 1]) @ self.W[first:node]
        return blocks.transpose(1, 0, 2).reshape(3, -1)

    def magnetic_moment(self) -> np.ndarray:
        """Moment v_j that the magnets transmit through each segment (Eq. 6)."""
        v = np.zeros((N_SEG, 3))
        for ld in self.loads:
            s = slice(ld.first, ld.magnet.node)
            v[s] += ld.tau + np.cross(ld.c - self.p[1:][s], ld.F)
        return v

    def gradient(self) -> np.ndarray:
        g = self.h[:, None] * K_SEG * self.u
        g -= np.einsum("jba,jb->ja", self.W, self.magnetic_moment())                      # Eq. 6
        return g.reshape(-1)

    def hessian(self) -> np.ndarray:
        """d2(energy)/du2 (Eq. 7)."""
        H = np.zeros((3 * N_SEG, 3 * N_SEG))
        W_all = self.W.transpose(1, 0, 2).reshape(3, -1)
        for ld in self.loads:
            s = slice(3 * ld.first, 3 * ld.magnet.node)
            W, C = W_all[:, s], self.lever(ld.c, ld.first, ld.magnet.node)
            S_M = skew(ld.M)
            Y = C.T @ ld.G @ S_M @ W
            H[s, s] += (Y + Y.T - C.T @ ld.T @ C
                        - W.T @ S_M @ skew(ld.B) @ W - C.T @ skew(ld.F) @ W)
        full = _LOWER * H + (_STRICT_LOWER * H).T

        v = self.magnetic_moment()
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
        dp[1:] = np.cumsum(self.t[:-1, :, None] * dh[:, None, :] + self.h[:, None, None] * dt[:-1], axis=0)

        dc = {m.node: dp[m.node] + 0.5 * m.length_m * dt[m.node] for m in (INNER, OUTER)}
        dM = {m.node: -skew(self.moment[m.node]) @ phi[m.node] for m in (INNER, OUTER)}
        d_tips = np.vstack([dp[m.node] + m.length_m * dt[m.node] for m in (INNER, OUTER)])

        v = self.magnetic_moment()
        dv = np.zeros((N_SEG, 3, 8))
        for ld in self.loads:
            a = ld.magnet.node
            if ld.source is None:
                sources = [(ld.rho, np.eye(3, 8), np.eye(3, 8, k=3))]
            else:
                b = ld.source.node
                sources = [(rho, dc[b] - skew(at) @ phi[b], dM[b] / len(ld.rho)) for rho, at in zip(ld.rho, self.spots)]
            dF, d_tau = ld.G @ dM[a], -skew(ld.B) @ dM[a]
            for rho, d_source, d_m in sources:
                G, G_swapped, d_rho = dipole_field(rho, ld.m)[1], dipole_field(rho, ld.M)[1], dc[a] - d_source
                dB_dm = np.column_stack([dipole_field(rho, e)[0] for e in np.eye(3)])
                dF = dF + field_curvature(rho, ld.m, ld.M) @ d_rho + G_swapped @ d_m
                d_tau = d_tau + skew(ld.M) @ (G @ d_rho + dB_dm @ d_m)
            s = slice(ld.first, a)
            dv[s] += d_tau - skew(ld.F) @ (dc[a] - dp[1:][s]) + skew(ld.c - self.p[1:][s]) @ dF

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
            if trial.energy() <= energy + 1e-4 * fraction * (g @ step) + 1e-12 * abs(energy) or fraction < 1e-8:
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
