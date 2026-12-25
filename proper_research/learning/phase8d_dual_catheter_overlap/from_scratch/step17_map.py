"""Step 17. The map: all ways to hold the tip at points along its path, the moves between them, and the
cheapest way through by dynamic programming."""
import numpy as np

from step01_instrument import to_local, to_world
from step09_stability import alignment, tip_stiffness
from step10_arm import DIPOLE, POSTURE, arm, joints_for
from step11_limits import HEAD, KEEP_OUT, LEAST_RATIO, MAGNET_STEP, STEP, Z_MAX, Z_MIN, robot_margins
from step13_hold import hold_tip
from step15_linear import W_STABLE
from step16_plan import END_WEIGHT, within_speed

SPACING = 0.006              # m along the path between two points of the map
OUTER = 0.040, 0.050, 0.060  # m, lengths of the outer catheter that are tried
TURN = np.radians(15)        # round the head between two places of the magnet
# between neighbours: magnet place, its dipole, L_outer, and the field on the tip magnet
FURTHEST = 0.045, np.radians(50), 0.0151, np.radians(30)
MOVE_COST = 2e-4  # of each step of a move, so that the robot does not move for nothing
KINDS = ("+ side, attract", "above, attract", "- side, attract",
         "+ side, repel", "above, repel", "- side, repel")


def magnet_places():
    """Places (forward, sideways, up) where the magnet touches the head, from one side over the top to the
    other. Below the widest line of the head it goes straight down, because its tool comes from above."""
    places = []
    for along in TURN * np.arange(-5, 6):
        for around in TURN * np.arange(-6, 7):
            outward = [np.sin(along), np.cos(along) * np.sin(around), np.cos(along) * np.cos(around)]
            depths = (0.0, 0.02, 0.04, 0.06) if abs(around) > 1.5 else (0.0,)
            places += [HEAD.touching(outward) - [0.0, 0.0, depth] for depth in depths]
    return np.array([place for place in places if np.linalg.norm(place) > KEEP_OUT + 1e-4])


def kind_of(place, a):
    """Which of KINDS: the side of the head, and whether the tip magnet is attracted."""
    angle = np.degrees(np.arctan2(place[..., 2] - HEAD.centre[2], place[..., 1] - HEAD.centre[1]))
    side = np.where((angle > 60) & (angle < 120), 1, np.where((angle >= 120) | (angle < -90), 2, 0))
    return side + 3 * (np.asarray(a) < 0)


def poses_for(point, target, L_outer):
    """The ways to hold the tip at `target` with this outer length: a few from random places and dipoles, and
    then each one is carried on to the places next to its own, until nothing new is found."""
    if np.linalg.norm(target) < L_outer + 0.004:  # too close to the insertion point for this outer length
        return []
    places, rng, queue, poses = magnet_places(), np.random.default_rng(0), [], []
    found, near = [[] for _ in places], np.linalg.norm(places[:, None] - places, axis=2) < 0.036

    def add(n, dipole, L_inner, u):
        pose = hold_tip(to_world(places[n]), dipole, L_inner, L_outer, to_world(target), u, iterations=10)
        if pose is not None and not any(pose[0] @ other[0] > np.cos(np.radians(4)) for other in found[n]):
            found[n].append(pose)
            queue.append((n, pose))

    for n in rng.integers(len(places), size=60):
        add(n, rng.normal(size=3), 1.02 * np.linalg.norm(target), None)
    while queue:
        n, (dipole, L_inner, beam) = queue.pop()
        for other in np.flatnonzero(near[n]):
            if not any(dipole @ pose[0] > np.cos(np.radians(45)) for pose in found[other]):
                add(other, dipole, L_inner, beam.u)
    for place, ways in zip(places, found):
        for dipole, L_inner, beam in ways:
            q = joints_for(POSTURE, to_world(place), dipole) if beam.ratios[0] >= LEAST_RATIO else None
            if q is None or np.any(np.abs(q[:5]) >= Z_MAX[:5]):
                continue
            if robot_margins(np.r_[q, L_inner, L_outer])[0].min() > -0.6:  # 3 mm are forgiven
                poses.append((place, dipole, L_inner, L_outer, point, np.log(tip_stiffness(beam)[0]),
                              alignment(beam), q, beam.u))
    return poses


class Map:
    """Places are (forward, sideways, up), dipoles in the robot's frame."""

    def __init__(self, path, run):
        """`run` is itertools.starmap, or that of a pool."""
        self.path = path
        self.points = np.linspace(0.0, path.s[-1], int(round(path.s[-1] / SPACING)) + 1)
        targets = path.at(self.points)
        jobs = [(point, targets[point], L_outer) for L_outer in OUTER for point in range(len(targets))]
        poses = [pose for some in run(poses_for, jobs) for pose in some]
        (self.place, self.dipole, self.L_inner, self.L_outer, self.point, self.log_k, self.a, self.q,
         self.u) = (np.array(column) for column in zip(*poses))
        self.cost = W_STABLE * self.log_k**2  # of holding a pose for one step
        self.kind = kind_of(self.place, self.a)
        # (steps, poses): the tip is near there
        self.open = np.abs(self.points[self.point] - path.travelled[:, None]) <= 0.7 * self.points[1]
        links = []
        for i in range(len(poses)):  # from each pose to its neighbours at the same or at the next point
            n = self.steps_to(self.q[i], self.place[i], self.dipole[i], self.L_outer[i], self.a[i])
            n[i] = 0
            j = np.flatnonzero((n > 0) & ((self.point == self.point[i]) | (self.point == self.point[i] + 1)))
            links.append(np.array([np.full(len(j), i), j, n[j]]))
        self.links = np.hstack(links)

    def steps_to(self, q, place, dipole, L_outer, a):
        """How many steps the robot needs to every pose of the map; 0 if it is no neighbour."""
        move, feed, joints = np.abs(self.place - place), np.abs(self.L_outer - L_outer), np.abs(self.q - q)
        # the last joint may turn either way
        joints[:, 5] = np.abs((joints[:, 5] + np.pi) % (2 * np.pi) - np.pi)
        turn = np.arccos(np.clip(self.dipole @ dipole, -1, 1))
        field = np.abs(np.arccos(np.clip(self.a, -1, 1)) - np.arccos(np.clip(a, -1, 1)))
        near = np.linalg.norm(move, axis=1) <= FURTHEST[0]
        near &= (turn <= FURTHEST[1]) & (feed <= FURTHEST[2]) & (field <= FURTHEST[3])
        steps = np.max([joints.max(axis=1) / STEP[0], move.max(axis=1) / MAGNET_STEP[0],
                        turn / MAGNET_STEP[3], feed / STEP[7]], axis=0)
        return np.where(near, np.maximum(1, np.ceil(steps)), 0).astype(int)

    def value(self, kind):
        """V[t, i]: the least cost from pose i at step t to the end of the hold, if the last pose is of this
        kind. From the end backwards: the best of waiting for one step, and of moving to a neighbour."""
        T, (i, j, n) = len(self.path.travelled) - 1, self.links
        V = np.full((T + 1, len(self.cost)), np.inf)
        V[T] = np.where(self.open[T] & (self.kind == kind), END_WEIGHT * self.cost, np.inf)
        for t in range(T - 1, -1, -1):
            V[t] = V[t + 1] + self.cost
            go = self.open[t, i] & (t + n <= T)
            np.minimum.at(V[t], i[go], V[t + n[go], j[go]] + n[go] * (self.cost[j[go]] + MOVE_COST))
            V[t, ~self.open[t]] = np.inf
        return V

    def route(self, V, now, z, a):
        """The cheapest way from where the robot is now: its cost, and the steps and poses along it. None if
        there is none."""
        (r, R, _), T, (i, j, n) = arm(z[:6]), len(V) - 1, self.links
        steps = self.steps_to(z[:6], to_local(r), R @ DIPOLE, z[7], a)
        then = V[np.minimum(now + steps, T), np.arange(len(steps))]
        cost = np.where((steps > 0) & (now + steps <= T), then + steps * (self.cost + MOVE_COST), np.inf)
        here = int(np.argmin(cost))
        if not np.isfinite(cost[here]):
            return None
        t, way = now + steps[here], [(now + steps[here], here)]
        while t < T:  # at each pose, do what gave V its value
            on = (i == here) & (t + n <= T)
            wait = V[t + 1, here] + self.cost[here]
            best = int(np.argmin(np.r_[wait, V[t + n[on], j[on]] + n[on] * (self.cost[j[on]] + MOVE_COST)]))
            t, here = (t + 1, here) if best == 0 else (t + n[on][best - 1], int(j[on][best - 1]))
            way.append((t, here))
        return cost.min(), way

    def motion(self, way, now, z, u):
        """z at every step from `now` on along a way, with its corners rounded off and within the speed
        limits, and strains to start the solver from."""
        t, i = (np.array(c) for c in zip(*way))
        q = np.unwrap(np.vstack([z[:6], self.q[i]]), axis=0)  # the last joint goes the short way
        known, steps = np.r_[now, t], np.arange(now, len(self.path.travelled))
        corners = np.column_stack([q, np.r_[z[6], self.L_inner[i]], np.r_[z[7], self.L_outer[i]]])
        x = np.column_stack([np.interp(steps, known, column) for column in corners.T])
        padded = np.vstack([2 * x[0] - x[4:0:-1], x, np.tile(x[-1], (4, 1))])
        x = np.column_stack([np.convolve(column, np.ones(9) / 9, "valid") for column in padded.T])
        x = np.vstack([z, within_speed(np.clip(x[1:], Z_MIN, Z_MAX), z, np.ones(len(x) - 1))])
        return x, np.concatenate([u[None], self.u[i]])[np.argmin(np.abs(steps[:, None] - known), axis=1)]


if __name__ == "__main__":
    from multiprocessing import Pool
    from time import perf_counter

    from step14_state import look
    from step15_linear import example
    path, z, u = example()
    clock = perf_counter()
    with Pool() as pool:
        the_map = Map(path, lambda job, jobs: pool.starmap(job, jobs, chunksize=1))
        print(f"{len(magnet_places())} magnet places, {len(the_map.points)} points of the path, "
              f"{len(the_map.cost)} poses, {the_map.links.shape[1]} moves ({perf_counter() - clock:.0f} s)")
        values = pool.map(the_map.value, range(6))
    a = look(z, u).alignment
    for kind, V in enumerate(values):
        found = the_map.route(V, 0, z, a)
        if found is None:
            print(f"   {KINDS[kind]:15s}: no way there")
        else:
            cost, way = found
            end = way[-1][1]
            place, k = np.round(1e3 * the_map.place[end]), 1e3 * np.exp(the_map.log_k[end])
            print(f"   {KINDS[kind]:15s}: cost {cost:5.2f}; in the end magnet at {place} mm, k {k:.1f} mN/m")
    print(f"({perf_counter() - clock:.0f} s in all)")
