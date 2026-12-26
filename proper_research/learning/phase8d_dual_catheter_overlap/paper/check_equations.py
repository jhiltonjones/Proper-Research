"""Checks the equations of the paper. The model of Section III is written down here a second time, exactly as the equations are printed, and compared with
finite differences of the energy (4) and with the project's own code, in three poses: an attracting magnet, a repelling one, and contact with a vessel.
Then the closed form of Section IV for the two ways to hold the tip is compared with the project's code, and with the exact poses. At the end, the dipole
of (5) is compared with the real cylinder magnet, where the tip was in the stored runs.

    python3 check_equations.py          (less than a minute; DUAL_CATHETER_SETUP chooses the magnet and the weight, as for the scripts)

It is slow and simple on purpose, and also a compact example of the whole model. The names are those of the paper."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eigh, expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dual_catheter_analytic as an
import dual_catheter_fast as fast
from dual_catheter_head_map import SCENE
from instrument_spec_dual import EPM

N, OVERLAP = 24, 14
MU = 1e-7                                                                  # mu_0 / 4 pi
e = np.array([-1.0, 0.0, 0.0])                                             # tangent in the body frame
K = np.array([np.diag(k) for k in an.K_SEG])
ELL = an.INNER.length_m, an.OUTER.length_m
MOMENT = an.INNER.moment_body, an.OUTER.moment_body                        # mu_i e and -mu_o e
WEIGHT = [magnet.weight_n * an.DOWN for magnet in (an.INNER, an.OUTER)]    # w_i and w_o
FACES = [magnet.faces[0] for magnet in (an.INNER, an.OUTER)]               # charges: places from the centre of the ring, and their size
K_WALL = fast.WALL_STIFFNESS
FIELD, RINGS, WEIGHTS, WALL = "external field", "push between the rings", "weight", "wall"


def sk(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def left_jacobian(w):
    out, term = np.eye(3), np.eye(3)
    for n in range(1, 25):
        term = term @ sk(w) / (n + 1)
        out = out + term
    return out


def differences(f, x, sizes):
    """Slopes of f, one column for each entry of x."""
    return np.stack([(f(x + s) - f(x - s)) / (2 * np.max(s)) for s in np.diag(np.broadcast_to(sizes, len(x)))], axis=-1)


class Vessel:
    """A piece of a ring-shaped tube. Its centre line is a circle, so that the nearest point and the curvature are exact."""

    def __init__(self, centre, axis, bend, R):
        self.centre, self.axis, self.bend, self.R = centre, axis, bend, R

    def nearest(self, x):
        """c(s), the tangent t, and c''(s)."""
        flat = (x - self.centre) - ((x - self.centre) @ self.axis) * self.axis
        out = flat / np.linalg.norm(flat)
        return self.centre + self.bend * out, np.cross(self.axis, out), -out / self.bend


class Beam:
    def __init__(self, u, theta, p0, R0, vessel=None):
        self.u, self.r_s, self.m_s, (L_i, L_o) = np.reshape(u, (N, 3)), theta[:3], theta[3:6], theta[6:]
        self.h = np.r_[np.full(OVERLAP, L_o / 14), np.full(N - OVERLAP, (L_i - L_o) / 10)]                             # (2)
        self.p, self.bend, self.R = [p0], [], [R0]                         # `bend`: p with a bar, where a segment bends
        for h, uj in zip(self.h, self.u):
            self.bend.append(self.p[-1] + 0.5 * h * self.R[-1] @ e)
            self.R.append(self.R[-1] @ expm(sk(h * uj)))
            self.p.append(self.bend[-1] + 0.5 * h * self.R[-1] @ e)
        self.W = [h * R @ left_jacobian(h * uj) for h, R, uj in zip(self.h, self.R, self.u)]                           # (3)
        self.M = self.R[24] @ MOMENT[0], self.R[14] @ MOMENT[1]
        self.c = self.p[24] + 0.5 * ELL[0] * self.R[24] @ e, self.p[14] + 0.5 * ELL[1] * self.R[14] @ e
        self.y = self.p[24] + ELL[0] * self.R[24] @ e
        self.vessel, self.points = vessel, []                              # (place, node, part of the way from there to a bend, which bend, radius)
        if vessel is not None:
            inner, outer = fast.TUBE_RADII_M
            for n in range(1, 6 * N):
                j, sixths = divmod(n, 6)
                node, part = (j, sixths / 3) if sixths <= 3 else (j + 1, (6 - sixths) / 3)                             # it moves with the nearer node
                place = self.p[node] + part * (self.bend[j] - self.p[node]) if part else self.p[node]
                self.points.append((place, node, part, j, outer if n <= 6 * OVERLAP else inner))
            self.points += [(self.p[14] + ELL[1] * self.R[14] @ e, 14, None, None, outer), (self.y, 24, None, None, inner)]        # the ends of the rings

    # ---- energy
    def B(self, c, m):
        r = c - self.r_s
        size, r = np.linalg.norm(r), r / np.linalg.norm(r)
        return MU / size**3 * (3 * (m @ r) * r - m)                                                                    # (5)

    def G(self, c, m, size=1e-6):
        return differences(lambda x: self.B(x, m), c, size)

    def depth(self, x, r):
        return np.linalg.norm(x - self.vessel.nearest(x)[0]) - (self.vessel.R - r)

    def energy(self):                                                                                                  # (4)
        (s_b, q_b), (s_c, q_c) = FACES
        x_b, x_c = self.c[0] + s_b @ self.R[24].T, self.c[1] + s_c @ self.R[14].T
        return (0.5 * sum(h * uj @ k @ uj for h, uj, k in zip(self.h, self.u, K)) - sum(M @ self.B(c, self.m_s) for M, c in zip(self.M, self.c))
                + MU * np.sum(q_b[:, None] * q_c / np.linalg.norm(x_b[:, None] - x_c, axis=2)) - sum(w @ c for w, c in zip(WEIGHT, self.c))
                + sum(0.5 * K_WALL * max(self.depth(x, r), 0.0) ** 2 for x, *_, r in self.points))

    # ---- loads
    def loads(self):
        """Table II. Each load acts on the segments from `first` to its node n."""
        out, zero = [], np.zeros((3, 3))
        for n, M, c in zip((24, 14), self.M, self.c):
            G = self.G(c, self.m_s)
            T = differences(lambda x: self.G(x, self.m_s, 1e-5) @ M, c, 1e-5)
            out.append(dict(kind=FIELD, n=n, first=0, c=c, M=M, G=G, F=G @ M, tau=np.cross(M, self.B(c, self.m_s)), T=T, Q=G @ sk(M), V=sk(M) @ sk(self.B(c, self.m_s))))
        rings = dict(kind=RINGS, n=24, first=14, c=self.c[0], F=np.zeros(3), tau=np.zeros(3), T=zero, Q=zero, V=zero)
        for s0, q_b in zip(*FACES[0]):
            s, F, T = self.R[24] @ s0, np.zeros(3), np.zeros((3, 3))
            for t0, q_c in zip(*FACES[1]):
                d = self.c[0] + s - self.c[1] - self.R[14] @ t0
                size = np.linalg.norm(d)
                F, T = F + MU * q_b * q_c * d / size**3, T + MU * q_b * q_c * (np.eye(3) / size**3 - 3 * np.outer(d, d) / size**5)
            for name, value in dict(F=F, tau=np.cross(s, F), T=T, Q=T @ sk(s), V=sk(s) @ (sk(F) - T @ sk(s))).items():
                rings[name] = rings[name] + value
        out.append(rings)
        out += [dict(kind=WEIGHTS, n=n, first=0, c=c, F=w, tau=np.zeros(3), T=zero, Q=zero, V=zero) for n, c, w in zip((24, 14), self.c, WEIGHT)]
        for x, node, part, segment, r in self.points:
            if self.depth(x, r) > 0:
                c, t, bend = self.vessel.nearest(x)
                d = np.linalg.norm(x - c)
                n, slope = (x - c) / d, K_WALL * self.depth(x, r)
                nn, tt, kappa = np.outer(n, n), np.outer(t, t), bend @ n
                T = -K_WALL * nn - slope * ((np.eye(3) - nn - tt) / d - kappa / (1 - d * kappa) * tt)                  # (10)
                out.append(dict(kind=WALL, n=node, first=0, c=x, F=-slope * n, tau=np.zeros(3), T=T, Q=zero, V=zero, part=part, segment=segment))      # (9)
        return out

    # ---- equilibrium
    def C(self, x, j):
        return -sk(x - self.bend[j]) @ self.W[j]                                                                       # (3)

    def b(self, loads, j):
        return sum((a["tau"] + np.cross(a["c"] - self.bend[j], a["F"]) for a in loads if a["n"] > j >= a["first"]), np.zeros(3))

    def gradient(self, loads=None):
        loads = loads or self.loads()
        return np.concatenate([self.h[j] * K[j] @ self.u[j] - self.W[j].T @ self.b(loads, j) for j in range(N)])       # (7)

    def diagonal(self, loads, j):
        """What (8) has for k = j only."""
        b = self.b(loads, j)
        D = differences(lambda uj: (self.h[j] * self.R[j] @ left_jacobian(self.h[j] * uj)).T @ b, self.u[j], 1e-4)
        return self.h[j] * K[j] + self.W[j].T @ sk(b) @ self.W[j] - D

    def hessian(self, loads, firm=True):
        """(8). Without `firm`, the wall pushes but adds no stiffness, as for (11) and (12)."""
        H = np.zeros((3 * N, 3 * N))
        for k in range(N):
            for j in range(k + 1):
                block = self.diagonal(loads, j) if j == k else np.zeros((3, 3))
                for a in loads:
                    if a["n"] > k and j >= a["first"]:
                        C_k, C_j, W_k, W_j, T = self.C(a["c"], k), self.C(a["c"], j), self.W[k], self.W[j], a["T"] * (firm or a["kind"] != WALL)
                        block = block + (C_k.T @ a["Q"] @ W_j + W_k.T @ a["Q"].T @ C_j - C_k.T @ T @ C_j - W_k.T @ a["V"] @ W_j - C_k.T @ sk(a["F"]) @ W_j)
                H[3 * k:3 * k + 3, 3 * j:3 * j + 3], H[3 * j:3 * j + 3, 3 * k:3 * k + 3] = block, block.T
        return H

    def hessian_by_sums(self, loads):
        """The same with (19) and (20): from the tip to the base, with sums over all loads beyond a segment."""
        H = np.zeros((3 * N, 3 * N))
        for group in ([a for a in loads if a["kind"] != RINGS], [a for a in loads if a["kind"] == RINGS]):             # the rings have sums of their own
            f, Sigma, Y, X = np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
            for k in range(N - 1, group[0]["first"] - 1, -1):
                if k < N - 1:
                    e_k = sk(self.bend[k + 1] - self.bend[k])
                    Y_new = Y + e_k @ Sigma                                                                            # (20)
                    X, Y = X - Y_new @ e_k + e_k @ (Y.T + sk(f)), Y_new
                for a in group:
                    if a["n"] == k + 1:
                        r = sk(a["c"] - self.bend[k])
                        Y_a = r @ a["T"] - a["Q"].T                                                                    # (19)
                        f, Sigma, Y, X = f + a["F"], Sigma + a["T"], Y + Y_a, X + a["V"] - Y_a @ r + r @ (sk(a["F"]) - a["Q"])
                for j in range(group[0]["first"], k + 1):
                    block = -self.W[k].T @ (X - Y @ sk(self.bend[k] - self.bend[j])) @ self.W[j]
                    H[3 * k:3 * k + 3, 3 * j:3 * j + 3] += block
                    if j < k:
                        H[3 * j:3 * j + 3, 3 * k:3 * k + 3] += block.T
        for j in range(N):
            H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += self.diagonal(loads, j)
        return H

    # ---- slopes in theta = (r_s, m_s, L_i, L_o)
    def slopes(self, loads):
        """dg/dtheta and dy/dtheta at fixed strain."""
        g, y = np.zeros((N, 3, 8)), np.zeros((3, 8))
        for a in loads:
            if a["kind"] == FIELD:
                dB = np.column_stack([self.B(a["c"], v) for v in np.eye(3)])
                for j in range(a["n"]):
                    W, C = self.W[j], self.C(a["c"], j)
                    g[j, :, :3] += W.T @ sk(a["M"]) @ a["G"] + C.T @ a["T"]                                            # (15)
                    g[j, :, 3:6] -= W.T @ sk(a["M"]) @ dB + C.T @ self.G(a["c"], a["M"])
        for column, h_ in ((6, np.repeat([0, 1 / 10], [14, 10])), (7, np.repeat([1 / 14, -1 / 10], [14, 10]))):
            phi, p_, bend_ = [np.zeros(3)], [np.zeros(3)], []                                                          # (16)
            for j in range(N):
                phi.append(phi[j] + h_[j] * self.R[j] @ self.u[j])
                bend_.append(p_[j] + 0.5 * (h_[j] * self.R[j] @ e + self.h[j] * np.cross(phi[j], self.R[j] @ e)))
                p_.append(bend_[j] + 0.5 * (h_[j] * self.R[j + 1] @ e + self.h[j] * np.cross(phi[j + 1], self.R[j + 1] @ e)))
            fixed_to = lambda n, x: p_[n] + np.cross(phi[n], x - self.p[n])
            y[:, column], b_ = fixed_to(24, self.y), np.zeros((N, 3))
            for a in loads:
                n, F = a["n"], a["F"]
                move, turn, dF, dtau = fixed_to(n, a["c"]), phi[n], np.zeros(3), np.zeros(3)
                if a.get("part") is not None:
                    move = p_[n] + a["part"] * (bend_[a["segment"]] - p_[n])
                seen, spun = move, turn
                if a["kind"] == RINGS:                                     # only the motion relative to the outer ring counts
                    seen, spun, dF, dtau = move - fixed_to(14, a["c"]), turn - phi[14], np.cross(phi[14], F), np.cross(phi[14], a["tau"])
                dF, dtau = dF + a["T"] @ seen - a["Q"] @ spun, dtau - a["Q"].T @ seen + a["V"].T @ spun                # (6)
                for j in range(a["first"], n):
                    b_[j] += dtau + np.cross(move - bend_[j], F) + np.cross(a["c"] - self.bend[j], dF)                 # slope of (7)
            for j in range(N):
                b = self.b(loads, j)
                g[j, :, column] = h_[j] * (K[j] @ self.u[j] - self.R[j + 1].T @ b) - self.W[j].T @ (b_[j] - np.cross(phi[j], b))
        return g.reshape(3 * N, 8), y

    def S(self):
        return np.hstack([self.C(self.y, j) for j in range(N)])

    def H_e(self):
        return np.kron(np.diag(self.h), np.ones((3, 3))) * np.block([[K[j] if j == k else np.zeros((3, 3)) for k in range(N)] for j in range(N)])


def off(a, b):
    """Largest difference relative to the largest entry."""
    return f"{np.max(np.abs(a - b)) / np.max(np.abs(b)):.0e}"


def check(name, place, dipole, vessel) -> None:
    p0, R0 = np.zeros(3), np.diag([-1.0, -1.0, 1.0])                       # the beam starts along x
    theta = np.r_[place, SCENE.moment * np.array(dipole) / np.linalg.norm(dipole), 0.095, 0.060]
    model = fast.Model.nominal(p0, [0.0, 0.0, 0.0, 1.0])
    if vessel is not None:
        a = np.linspace(-0.4, 1.6, 400)
        model.set_walls(vessel.bend * np.column_stack([np.sin(a), 1 - np.cos(a), 0 * a]), vessel.R)
    code = fast.solve(model, theta)
    code.add_slopes()

    u, some = code.u + np.random.default_rng(1).normal(0, 0.4, 3 * N), np.arange(1, 3 * N, 6)                          # away from equilibrium
    narrow = None if vessel is None else Vessel(vessel.centre, vessel.axis, vessel.bend, vessel.R - 4e-4)
    at = lambda v: Beam(v, theta, p0, R0, narrow)
    beam, step = at(u), 1e-3 * np.eye(3 * N)[some]
    loads = beam.loads()
    H = beam.hessian(loads)
    print(f"{name}\n  away from equilibrium, {sum(a['kind'] == WALL for a in loads)} points at the wall")
    print(f"    (7)        {off(beam.gradient(loads)[some], np.array([(at(u + s).energy() - at(u - s).energy()) / 2e-3 for s in step]))}   against differences of (4)")
    print(f"    (8)        {off(H[:, some], np.array([(at(u + s).gradient() - at(u - s).gradient()) / 2e-3 for s in step]).T)}   against differences of (7)")
    print(f"    (19), (20) {off(beam.hessian_by_sums(loads), H)}   against (8)")

    u = code.u
    for _ in range(20):                                                    # Newton's method
        beam = Beam(u, theta, p0, R0, vessel)
        loads = beam.loads()
        change = np.linalg.solve(beam.hessian_by_sums(loads), beam.gradient(loads))
        u = u - change
        if np.max(np.abs(change)) < 1e-9:
            break
    beam = Beam(u, theta, p0, R0, vessel)
    loads, sizes = beam.loads(), np.repeat([1e-5, 1e-3, 1e-6], [3, 3, 2])
    dg, dy = beam.slopes(loads)
    by_differences = differences(lambda t: Beam(u, t, p0, R0, vessel).gradient(), theta, sizes)
    print(f"  in equilibrium, {sum(a['kind'] == WALL for a in loads)} points at the wall")
    print(f"    (15)       {off(dg[:, :6], by_differences[:, :6])}   against differences of (7)")
    print(f"    (16)       {off(dg[:, 6:], by_differences[:, 6:])}   against differences of (7)")
    du = -np.linalg.solve(beam.hessian(loads), dg)
    J, groups = dy + beam.S() @ du, (slice(0, 3), slice(3, 6), slice(6, 8))
    print(f"    tip        {1e3 * np.max(np.abs(beam.y - code.tips[0])):.0e} mm from the project's code")
    print(f"    (14)       {', '.join(off(J[:, g], code.d_tips[0][:, g]) for g in groups)}   for place, moment, lengths, against the project's code")

    soft, H_e = beam.hessian(loads, firm=False), beam.H_e()
    values, vectors = np.linalg.eigh(beam.S() @ np.linalg.solve(soft, beam.S().T))
    ratios, modes = eigh(soft, H_e)
    k, f_k, rho, x = 1 / values[-1], vectors[:, -1], ratios[0], modes[:, 0]
    print(f"    (11), (12) k {1e3 * k:.4f} mN/m and rho {rho:.5f}, project's code {1e3 * code.tip_stiffness:.4f} and {code.ratios[0]:.5f}")
    slope_k, slope_rho = np.zeros(8), np.zeros(8)
    for i, size in enumerate(np.repeat([1e-4, 0.1, 2e-5], [3, 3, 2])):                                                 # (18): a small step along du/dtheta
        moved = [Beam(u + s * du[:, i], theta + s * np.eye(8)[i], p0, R0, vessel) for s in (size, -size)]
        Hs = [m.hessian(m.loads(), firm=False) for m in moved]
        give = [m.S() @ np.linalg.solve(h, m.S().T) for m, h in zip(moved, Hs)]
        slope_k[i] = -k * f_k @ (give[0] - give[1]) @ f_k / (2 * size)
        slope_rho[i] = x @ ((Hs[0] - Hs[1]) - rho * (moved[0].H_e() - moved[1].H_e())) @ x / (x @ H_e @ x) / (2 * size)
    m = theta[3:6] / np.linalg.norm(theta[3:6])
    for slope in (slope_k, slope_rho):
        slope[3:6] -= (slope[3:6] @ m) * m                                 # the arm can only turn the magnet, so the code leaves out changes of its strength
    print(f"    (18)       ln k {', '.join(off(slope_k[g], code.d_log_k[g]) for g in groups)}; rho {', '.join(off(slope_rho[g], code.d_ratios[0][g]) for g in groups)}"
          "   against the project's code")
    touching = [a for a in loads if a["kind"] == WALL]
    if touching:
        def pushes(t, v):                                                  # psi' at the same points, wherever they are now
            beam = Beam(v, t, p0, R0, vessel)
            now = {q[1:4]: beam.depth(q[0], q[4]) for q in beam.points}
            return K_WALL * sum(now[a["n"], a["part"], a["segment"]] for a in touching)
        slope_N = np.array([(pushes(theta + s, u + du @ s) - pushes(theta - s, u - du @ s)) / (2 * np.max(s)) for s in np.diag(sizes)])
        print(f"    push N     {1e3 * pushes(theta, u):.4f} mN, project's code {1e3 * code.wall_force:.4f}; its slope {off(slope_N, code.d_wall_force)}")


# ---------------------------------------------------------------------------
# Two ways to hold the tip from one place of the magnet
# ---------------------------------------------------------------------------
def two_ways(target, L_o, places) -> None:
    """The closed form of Section IV, with the loads as they are written above."""
    import dual_catheter_paths as paths
    from dual_catheter_head_map import AXES, to_world
    natural = paths.NaturalShape(np.array(target), L_o)                    # the shape comes from the project's code ...
    p0, R0, nowhere = np.array(paths.MODEL.p0), np.array(paths.MODEL.R0), paths.NOWHERE
    alone = Beam(natural.u, np.r_[nowhere, np.zeros(3), natural.L_inner, L_o], p0, R0)
    feed, (g0, S, H) = alone.slopes(alone.loads())[1][:, 6], (alone.gradient(), alone.S(), alone.hessian(alone.loads()))
    across = np.linalg.svd(feed[None])[2][1:]
    held = np.linalg.lstsq(S.T @ across.T, g0, rcond=None)                 # ... but is in balance here, too, with a force across the feed
    print(f"The two ways to hold the tip at {np.round(1e3 * np.array(target))} mm, with an outer catheter of {1e3 * L_o:.0f} mm\n"
          f"    natural shape: tip {1e3 * np.max(np.abs(alone.y - to_world(np.array(target)))):.0e} mm from the target; a force of {1e3 * np.linalg.norm(held[0]):.2f} mN "
          f"across the feed leaves {np.sqrt(held[1][0]) / np.linalg.norm(g0):.0e} of the gradient")
    X = across @ np.linalg.solve(H, S.T).T
    for place in places:
        r_s = to_world(np.array(place))
        there = Beam(natural.u, np.r_[r_s, np.zeros(3), natural.L_inner, L_o], p0, R0)
        fields = [a for a in there.loads() if a["kind"] == FIELD]
        G = np.zeros((N, 3, 3))                                            # minus the slope (15) in the dipole, for a dipole of the length 1
        for a in fields:
            dB = np.column_stack([there.B(a["c"], v) for v in np.eye(3)])
            for j in range(a["n"]):
                G[j] += SCENE.moment * (there.W[j].T @ sk(a["M"]) @ dB + there.C(a["c"], j).T @ there.G(a["c"], a["M"]))
        A, b = X @ G.reshape(3 * N, 3), X @ g0
        m0, n = A.T @ np.linalg.solve(A @ A.T, b), np.cross(A[0], A[1]) / np.linalg.norm(np.cross(A[0], A[1]))
        share = np.linalg.norm(m0)
        ways = [m0 + s * np.sqrt(1 - share**2) * n for s in (1, -1)]                                                   # (22)
        theirs, their_share, *_ = natural.two_ways(np.array(place))
        ours = np.array([AXES @ d for d in ways])
        same = max(np.min(np.linalg.norm(ours - d, axis=1)) for d in theirs[0])
        exact = [pose and pose[0] for pose in natural.poses(np.array(place), np.array(target))]
        off_by = [f"{np.degrees(np.arccos(np.clip(d @ q, -1, 1))):.0f} deg" if q is not None else "no exact pose" for d, q in zip(theirs[0], exact)]
        print(f"    (21), (22) magnet at {np.round(1e3 * np.array(place))} mm: |m0| = {share:.3f}, {same + abs(share - their_share[0]):.0e} from the project's code; "
              f"from the exact pose: {off_by[0]} for the way that pulls, {off_by[1]} for the way that pushes")


# ---------------------------------------------------------------------------
# The external magnet is a cylinder, not a dipole
# ---------------------------------------------------------------------------
def cylinder(x, z, a, half):
    """Field (across, along) of a cylinder of unit magnetisation at the distance x from its axis and z along it, from the charges on its two end faces."""
    nodes, weights = np.polynomial.legendre.leggauss(12)
    r, turn = 0.5 * a * (nodes + 1), np.arange(24) * np.pi / 12
    disc = np.stack([np.outer(r, np.cos(turn)), np.outer(r, np.sin(turn))], -1).reshape(-1, 2)
    area, field = np.repeat(0.5 * a * weights * r, 24) * np.pi / 12, np.zeros((len(x), 3))
    for side in (1, -1):
        d = np.stack(np.broadcast_arrays(x[:, None] - disc[:, 0], -disc[:, 1], (z - side * half)[:, None]), -1)
        field += side * np.einsum("p,npk->nk", area, d / np.linalg.norm(d, axis=2, keepdims=True) ** 3)
    return field[:, [0, 2]] / (4 * np.pi)


def external_magnet() -> None:
    """How far B and G of (5) are from the field of the real cylinder and its slope, where the tip was in the stored runs. The error depends only on the
    distance and on the angle to the axis of the magnet, so it is computed on a grid of these two and read off for every pose."""
    from dual_catheter_multisolution_study import FOLDER

    a, half, step = 0.5e3 * EPM.outer_diameter_m, 0.5e3 * EPM.length_m, 0.05
    def dipole(x, z):
        r = np.hypot(x, z)
        return (a * a * half / (2 * r**3))[:, None] * np.stack([3 * x * z / r**2, 3 * z * z / r**2 - 1], 1)
    def slope(field, x, z):                                                # its five entries that are not zero; the trace is, so the last one follows
        across, along = field(x + step, z) - field(x - step, z), field(x, z + step) - field(x, z - step)
        return np.column_stack([across, along, -across[:, 0] - along[:, 1]]) / (2 * step)
    far, turn = np.linspace(45, 260, 216), np.radians(np.arange(0, 91, 2))
    x, z = (np.outer(far, f(turn)).ravel() for f in (np.sin, np.cos))
    real = lambda x, z: cylinder(x, z, a, half)
    pairs = (real(x, z), dipole(x, z)), (slope(real, x, z), slope(dipole, x, z))
    tables = [RegularGridInterpolator((far, turn), (np.linalg.norm(p - q, axis=1) / np.linalg.norm(p, axis=1)).reshape(len(far), -1)) for p, q in pairs]
    at = []
    for file in sorted((FOLDER / "compare").glob("*.json")):
        for run in json.loads(file.read_text())["runs"].values():
            r, m = np.array(run["tip_mm"], float) - np.array(run["magnet_mm"], float), np.array(run["dipole"], float)
            at.append(np.column_stack([np.linalg.norm(r, axis=1), np.arccos(np.clip(np.abs(np.sum(r * m, 1)) / np.linalg.norm(r, axis=1) / np.linalg.norm(m, axis=1), 0, 1))]))
    if not at:
        return print("The external magnet: no stored runs, so nothing to compare")
    at = np.concatenate(at)
    print(f"The external magnet as a dipole, at the tip in all {len(at)} poses of the stored runs, {at[:, 0].min():.0f} to {at[:, 0].max():.0f} mm away")
    for name, table in zip(("B", "G"), tables):
        error = 100 * table(at)
        print(f"    (5)        {name} is {np.median(error):.2f} % off (median), 95 % of the poses below {np.percentile(error, 95):.1f} %, all below {error.max():.1f} %")


if __name__ == "__main__":
    vessel = Vessel(np.array([0.0, 0.10, 0.0]), np.array([0.0, 0.0, 1.0]), 0.10, 0.0052)
    near = 1.0 if SCENE.moment < 50 else 1.3                               # the stronger magnet stays farther away
    check("The magnet attracts the tip", near * np.array([0.17, -0.03, 0.05]), (1.0, -0.2, 0.3), None)
    check("The magnet repels the tip", near * np.array([0.17, 0.02, 0.06]), (-1.0, 0.3, 0.1), None)
    check("The beam leans on the wall of a vessel", 1.1 * near * np.array([0.17, -0.04, 0.04]), (1.0, -0.4, 0.2), vessel)
    two_ways((0.078, 0.0, 0.0), 0.06, ((0.146, 0.051, 0.111), (0.169, 0.069, 0.084), (0.145, -0.039, 0.118)))
    external_magnet()
