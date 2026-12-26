"""Step 19. Vessel walls: one more load on the beam, so the Jacobian knows what a wall does to the tip."""
import numpy as np
from scipy.interpolate import CubicSpline

from step01_instrument import BEND_AT, INNER, N, N_OVERLAP, OUTER, to_local, to_world
from step05_loads import Load

STIFFNESS = 60.0  # N/m at each point of the beam: 100 to 1000 times stiffer than the tip
PARTS = 6  # points per segment that can touch the wall
# The points: 144 along the beam, and the front ends of the two magnets. Each is fixed to a node: it lies some part
# of a segment ahead of the node before it, or behind the one after it if the segment turns in between (then the
# part is negative), or some length ahead of it
COUNT = np.arange(1, PARTS * N + 1)
SEGMENT, WHERE = (COUNT - 1) // PARTS, 1.0 - (-COUNT % PARTS) / PARTS  # the segment, and how far along it (0 to 1)
AFTER = WHERE > BEND_AT
NODE = np.r_[SEGMENT + AFTER, INNER.node, OUTER.node]
PART = np.r_[WHERE - AFTER, 0.0, 0.0]
LENGTH_OF = np.r_[SEGMENT, 0, 0]  # the segment whose length counts
AHEAD = np.r_[np.zeros(PARTS * N), INNER.length, OUTER.length]
RADIUS = np.r_[np.where(COUNT <= PARTS * N_OVERLAP, 1.75e-3, 0.9e-3), 0.9e-3, 1.75e-3]  # of the tube there


class Vessel:
    """A tube of one radius (m) around a smooth curve through the points `line` (forward, sideways, up)."""

    def __init__(self, line, radius):
        self.points = to_world(line)
        self.along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.radius, self.curve, self.room = radius, CubicSpline(self.along, self.points), radius - RADIUS

    def push(self, beam):
        """A Load for every point of the beam that is pressed into the wall (Eq. 14-16)."""
        ahead = PART * beam.h[LENGTH_OF] + AHEAD
        x = beam.p[NODE] + ahead[:, None] * beam.t[NODE]
        apart = np.linalg.norm(x[:, None] - self.points, axis=2)
        loads = []
        for i in np.flatnonzero(apart.min(axis=1) > self.room):
            s = self.along[np.argmin(apart[i])]
            for _ in range(50):  # Newton, to the closest point of the curve
                off, t, bent = x[i] - self.curve(s), self.curve(s, 1), self.curve(s, 2)
                move = (off @ t) / max(t @ t - off @ bent, 0.2)
                s = np.clip(s + move, 0.0, self.along[-1])
                if abs(move) < 1e-12:
                    break
            d = np.linalg.norm(off)
            n, phi = off / d, d - self.room[i]  # towards the wall, and how far the point is in it
            if phi > 0.0:
                nn, tt, curved = np.outer(n, n), np.outer(t, t), bent @ n
                turning = (np.eye(3) - nn - tt) / d - curved / max(1.0 - d * curved, 0.01) * tt  # dn/dx
                loads.append(Load("wall", NODE[i], ahead[i], x[i], F=-STIFFNESS * phi * n,
                                  T=-STIFFNESS * (nn + phi * turning), energy=0.5 * STIFFNESS * phi**2,
                                  part=PART[i]))
        return loads


def vessel_along(path, radius):
    """A vessel from the insertion point to the path of the tip, along it, and 20 mm straight on, with the
    corner at the start of the path rounded off."""
    start, end = path.at(np.array([0.0]))[0], path.at(path.s[-1] - np.array([1e-3, 0.0]))
    before = np.linspace(np.zeros(3), start, int(start[0] / 5e-4))[:-1]
    beyond = end[1] + np.arange(0.0, 0.02, 5e-4)[:, None] * (end[1] - end[0]) / 1e-3
    line = np.vstack([before, path.at(np.arange(0.0, path.s[-1], 5e-4)), beyond])
    padded = np.vstack([2 * line[0] - line[8:0:-1], line, 2 * line[-1] - line[-2:-10:-1]])
    smooth = np.column_stack([np.convolve(column, np.ones(17) / 17, "valid") for column in padded.T])
    return Vessel(smooth, radius)


if __name__ == "__main__":
    from step01_instrument import off
    from step06_beam import Model
    from step07_solve import solve
    from step08_jacobian import add_slopes
    from step09_stability import tip_stiffness
    from step10_arm import theta_of
    from step15_linear import example
    np.set_printoptions(precision=2, suppress=True, linewidth=110)
    path, z, u = example()
    model, free, held = Model(walls=vessel_along(path, 3.5e-3)), None, None
    for fed in np.arange(0.0, 0.021, 0.002):  # feed the inner catheter: the vessel leads it round the bend
        theta = theta_of(z) + np.r_[np.zeros(6), fed, 0.0]
        free, held = solve(theta, free.u if free else u), solve(theta, held.u if held else u, model)
    free, held = add_slopes(free), add_slopes(held)
    pushes = [1e3 * np.linalg.norm(load.F) for load in held.loads if load.kind == "wall"]
    print("inner tip without the vessel:", 1e3 * to_local(free.tips[0]), "mm")
    print("inner tip in the vessel     :", 1e3 * to_local(held.tips[0]), "mm")
    print(f"{len(pushes)} points touch the wall, with {sum(pushes):.1f} mN in all; the deepest is "
          f"{max(pushes) / STIFFNESS:.3f} mm in the wall")
    print(f"tip stiffness without the vessel {1e3 * tip_stiffness(free)[0]:.1f} mN/m, "
          f"in it (not counting the wall) {1e3 * tip_stiffness(held)[0]:.1f} mN/m")
    measured = np.empty((3, 8))
    for i, step in enumerate(np.r_[np.full(3, 1e-6), np.full(3, 1e-4), 1e-6, 1e-6]):
        a, b = (solve(theta + sign * step * np.eye(8)[i], held.u, model) for sign in (1, -1))
        measured[:, i] = (a.tips[0] - b.tips[0]) / (2 * step)
    print(f"in the vessel, the Jacobian with the walls is off by {off(held.J[:3], measured):.0e}, "
          f"and the one without them by {off(free.J[:3], measured):.0%}")
