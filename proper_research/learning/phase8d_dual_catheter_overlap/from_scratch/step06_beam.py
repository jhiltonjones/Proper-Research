"""Step 6. The energy of the beam, its slope (the forces that are not balanced), and its curvature (the
stiffness)."""
from dataclasses import dataclass, field

import numpy as np

from step01_instrument import (AXES, INNER, K_INNER, K_OUTER, N, N_EXPOSED, N_OVERLAP, OUTER, P0, R0, SOURCE,
                               off, to_world)
from step02_rotations import cross, skew
from step03_rod import Rod
from step05_loads import CLOSE, CLOSE_CHARGES, FAR_CHARGES, magnet_in_field, push_between_magnets, weight_of

LOWER = np.kron(np.tril(np.ones((N, N))), np.ones((3, 3)))               # segments k >= j,
STRICTLY_LOWER = np.kron(np.tril(np.ones((N, N)), -1), np.ones((3, 3)))  # and k > j


@dataclass(frozen=True)
class Model:
    """What one may be wrong about. Step 20 changes it to fit a real beam."""
    stiffness: tuple = (1.0, 1.0)  # of the inner and the outer tube, as a factor
    p0: np.ndarray = field(default_factory=lambda: P0)
    R0: np.ndarray = field(default_factory=lambda: R0)
    push: bool = True     # whether the two tip magnets push each other,
    weight: bool = True   # and whether they have a weight
    walls: object = None  # a vessel (step 19)

    @property
    def K(self):
        """Stiffness of each segment (24, 3)."""
        inner, outer = self.stiffness[0] * K_INNER, self.stiffness[1] * K_OUTER
        return np.vstack([np.tile(inner + outer, (N_OVERLAP, 1)), np.tile(inner, (N_EXPOSED, 1))])


NOMINAL = Model()


class Beam(Rod):
    """The beam at strains u, for theta = [place of the external magnet (3), its moment (3), L_inner,
    L_outer]."""

    def __init__(self, u, theta, model=NOMINAL):
        super().__init__(u, theta[6:], model.p0, model.R0)
        self.theta, self.model, self.K = np.asarray(theta, float), model, model.K
        self.loads = [magnet_in_field(magnet, self, theta[:3], theta[3:6]) for magnet in (INNER, OUTER)]
        if model.push:
            charges = CLOSE_CHARGES if theta[6] - theta[7] < CLOSE else FAR_CHARGES
            self.loads.append(push_between_magnets(self, charges))
        if model.weight:
            self.loads += [weight_of(magnet, self) for magnet in (INNER, OUTER)]
        if model.walls is not None:
            self.loads += model.walls.push(self)

    def energy(self) -> float:  # Eq. 4
        bending = 0.5 * np.sum(self.h[:, None] * self.K * self.u**2)
        return float(bending + sum(load.energy for load in self.loads))

    def moments(self):
        """v_j: the moment that all loads together send through each segment (24, 3)."""
        v = np.zeros((N, 3))
        for load in self.loads:
            s = slice(load.first, load.node)
            v[s] += load.tau + cross(load.c - self.pivot[s], load.F)
        return v

    def gradient(self):
        """dE/du (72,): zero where the beam is in balance (Eq. 6)."""
        elastic = self.h[:, None] * self.K * self.u
        return (elastic - np.einsum("jba,jb->ja", self.W, self.moments())).reshape(-1)

    def hessian(self, firm=True):
        """d2E/du2 (72, 72), Eq. 7. With `firm` False, walls push with their present force but add no
        stiffness (step 19)."""
        H, W_all = np.zeros((3 * N, 3 * N)), self.W.transpose(1, 0, 2).reshape(3, 3 * N)
        for load in self.loads:
            s = slice(3 * load.first, 3 * load.node)
            C, W = self.lever(load.c, load.node)[:, s], W_all[:, s]
            CQW = C.T @ load.Q @ W
            H[s, s] += CQW + CQW.T - W.T @ load.V @ W - C.T @ skew(load.F) @ W
            if firm or load.kind != "wall":
                H[s, s] -= C.T @ load.T @ C
        H = LOWER * H + (STRICTLY_LOWER * H).T  # the formula holds for k >= j; H is symmetric
        v = self.moments()
        blocks = self.W.transpose(0, 2, 1) @ skew(v) @ self.W - self._turning_of_W(v)
        blocks[:, range(3), range(3)] += self.h[:, None] * self.K
        for j in range(N):
            H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += blocks[j]
        return H

    def _turning_of_W(self, v):
        """D_j = d(W_j' v_j)/du_j with the frame R_j and v_j held (Eq. 7)."""
        b, c, db, dc = self.functions
        w, y = self.w, np.einsum("jba,jb->ja", self.R[:-1], v)
        wy, w2 = np.sum(w * y, axis=1, keepdims=True), np.sum(w * w, axis=1, keepdims=True)
        outer = lambda p, q: p[:, :, None] * q[:, None, :]
        D = (b * skew(y) - db * outer(cross(w, y), w) + dc * outer(w * wy - y * w2, w)
             + c * (wy[:, :, None] * np.eye(3) + outer(w, y) - 2.0 * outer(y, w)))
        return self.h[:, None, None] ** 2 * D


def example_theta(degrees=180.0):
    """The external magnet 140 mm beside the tip, at the same height, with its dipole this far turned from
    the forward direction."""
    turn = np.radians(degrees)
    dipole = np.array([np.cos(turn), np.sin(turn), 0.0]) @ AXES
    return np.r_[to_world([0.100, 0.140, 0.0]), SOURCE * dipole, 0.100, 0.075]


if __name__ == "__main__":
    rng, theta = np.random.default_rng(0), example_theta()
    for gap in (0.025, 0.002):
        theta[7] = theta[6] - gap
        u, du, step = rng.normal(0, 5, 3 * N), rng.normal(size=3 * N), 1e-5
        beam, plus, minus = Beam(u, theta), Beam(u + step * du, theta), Beam(u - step * du, theta)
        H = beam.hessian()
        print(f"tips {1e3 * gap:.0f} mm apart:")
        print("   gradient off by", off(beam.gradient() @ du, (plus.energy() - minus.energy()) / (2 * step)))
        print("   Hessian off by", off(H @ du, (plus.gradient() - minus.gradient()) / (2 * step)))
        print("   Hessian not symmetric by", off(H, H.T))
