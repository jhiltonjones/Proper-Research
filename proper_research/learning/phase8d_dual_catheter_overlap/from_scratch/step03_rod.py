"""Step 3. The shape of the beam for given strains, and how every point of it moves when a strain changes."""
import numpy as np

from step01_instrument import BEND_AT, DH_DL, E, INNER, N, OUTER, P0, R0, off
from step02_rotations import rotation, skew


class Rod:
    """The centre line for strains u (24, 3), in rad/m, and lengths [L_inner, L_outer]."""

    def __init__(self, u, lengths, p0=P0, R_start=R0):
        self.u = np.asarray(u, float).reshape(N, 3)
        self.h = DH_DL @ lengths           # Eq. 1: length of each segment
        self.w = self.h[:, None] * self.u  # by how much each segment turns
        turn, left_jacobian, self.functions = rotation(self.w)
        self.R = np.empty((N + 1, 3, 3))  # frames of the 25 nodes
        self.R[0] = R_start
        for j in range(N):
            self.R[j + 1] = self.R[j] @ turn[j]  # Eq. 2
        self.t = self.R @ E  # direction of the beam at each node
        before = BEND_AT * self.h[:, None] * self.t[:-1]  # the straight part of each segment before its turn,
        after = (1.0 - BEND_AT) * self.h[:, None] * self.t[1:]  # and the one after it
        # Eq. 2: places of the nodes, and of the points where the segments turn
        self.p = np.vstack([p0, p0 + np.cumsum(before + after, axis=0)])
        self.pivot = self.p[:-1] + before
        # Eq. 3: how strain j turns all that comes after it
        self.W = self.h[:, None, None] * (self.R[:-1] @ left_jacobian)
        self.tips = np.array([self.p[m.node] + m.length * self.t[m.node] for m in (INNER, OUTER)])

    def lever(self, x, node):
        """dx/du (3, 72) for a point x that is fixed to `node` (Eq. 3). Segments behind the node do not
        move it."""
        C = np.zeros((3, N, 3))
        C[:, :node] = (-skew(x - self.pivot[:node]) @ self.W[:node]).transpose(1, 0, 2)
        return C.reshape(3, 3 * N)


if __name__ == "__main__":
    lengths = np.array([0.100, 0.075])
    u = np.zeros((N, 3))
    u[:, 2] = np.pi / 2 / lengths[0]  # the same bending everywhere: a quarter of a circle
    end = Rod(u, lengths).p[-1] - P0
    print("quarter circle: end at", 1e3 * end, "mm; a true circle ends at", 1e3 * lengths[0] / (np.pi / 2))
    rng = np.random.default_rng(0)
    u, du = rng.normal(0, 10, (N, 3)), rng.normal(size=(N, 3))
    rod, plus, minus = Rod(u, lengths), Rod(u + 1e-6 * du, lengths), Rod(u - 1e-6 * du, lengths)
    for name, i, node in (("inner", 0, INNER.node), ("outer", 1, OUTER.node)):
        measured = (plus.tips[i] - minus.tips[i]) / 2e-6
        print(f"{name} tip: d(tip)/du off by", off(rod.lever(rod.tips[i], node) @ du.reshape(-1), measured))
