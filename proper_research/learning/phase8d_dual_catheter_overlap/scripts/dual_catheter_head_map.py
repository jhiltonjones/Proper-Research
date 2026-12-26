"""A 3D patient head around the catheters, and a map of the magnet poses outside it that hold the tip.

The head is an ellipsoid that the external magnet may not enter. The best poses lie as close as the magnet may
come: where it just touches the skin or, without a head, on the 150 mm keep-out sphere around the insertion
point. That surface is covered with a grid, and every dipole direction that holds the inner tip at a chosen
point is found at each grid position, for several outer lengths.

`Routes` then finds the best way through the map in time: the tip follows its path while the magnet
moves, and the cost is the one the MPC uses. This is the global step of the multi-branch MPC. It is the only step
that can see that going round the head pays off, because a local step only follows the slope.

Positions are (forward, lateral, up) from the insertion point, in m.

Run: python3 dual_catheter_head_map.py          (about 1.5 min on 12 cores)
Outputs: runs/phase8d_dual_catheter_overlap/multibranch/map_head.npz and map_no_head.npz
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import io
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

import dual_catheter_analytic as an
import dual_catheter_configurations as conf
from instrument_spec_dual import EPM_CLEARANCE_M

with contextlib.redirect_stdout(io.StringIO()):
    SCENE = conf.load_scene()
AXES = np.stack([SCENE.forward, SCENE.lateral, SCENE.normal])
OUT_DIR = conf.OUT_DIR.with_name("multibranch")

TIP_FORWARD_M = 0.0988                                   # where the earlier studies held the tip
TIP_LATERALS_M = 1e-3 * np.arange(0.0, -15.1, -3.0)      # the other side follows by symmetry
OUTER_LENGTHS_M = 1e-3 * np.arange(30.0, 91.0, 10.0)
MAX_DIPOLE_UP = 0.75                                     # the dipole lies across the tool, so this limits its tilt to 49 deg
GRID_STEP = np.radians(8)
N_ROUND, N_ALONG = 23, 10


def to_world(p):
    return SCENE.p0 + np.asarray(p) @ AXES


def to_local(p):
    return (np.asarray(p) - SCENE.p0) @ AXES.T


# ---------------------------------------------------------------------------
# Head
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Head:
    centre: tuple = (0.100, 0.0, 0.0)
    semi_axes: tuple = (0.110, 0.076, 0.097)             # an adult head: 220 x 152 x 194 mm
    clearance: float = EPM_CLEARANCE_M                   # skin to magnet centre: just over half the magnet's diagonal

    def distance(self, p) -> tuple[float, np.ndarray]:
        """Distance from the skin (negative inside) and the outward normal at the closest skin point y.
        y = a^2 x / (a^2 + t), with t the largest root of sum (a x / (a^2 + t))^2 = 1."""
        x, a = np.asarray(p, float) - self.centre, np.array(self.semi_axes)
        small = int(np.argmin(a))
        t = a[small] * abs(x[small]) - a[small] ** 2     # left of the root, from where Newton only moves right
        if np.sum((x / a) ** 2) > 1.0:
            t = max(t, 0.0)
        for _ in range(50):
            q = a * x / (a * a + t)
            step = (q @ q - 1.0) / (2.0 * np.sum(q * q / (a * a + t)))
            t += step
            if abs(step) < 1e-16:
                break
        y = a * a * x / (a * a + t)
        normal = y / a**2
        normal /= np.linalg.norm(normal)
        return float((x - y) @ normal), normal

    def surface(self, normal, extra=0.0) -> np.ndarray:
        """Magnet position touching the skin where the outward normal is `normal`."""
        n, a = np.asarray(normal, float) / np.linalg.norm(normal), np.array(self.semi_axes)
        return self.centre + a**2 * n / np.linalg.norm(a * n) + (self.clearance + extra) * n


HEAD = Head()


def grid_normal(i, j):
    """i goes round the head from its +lateral side over the top to the other side, j from neck to crown."""
    round_, along = np.pi * i / (N_ROUND - 1), j * GRID_STEP
    return np.array([np.sin(along), np.cos(along) * np.cos(round_), np.cos(along) * np.sin(round_)])


def closest_allowed(normal, head: Head | None):
    """The magnet position in this direction that is as close as it may come."""
    return (conf.R_KEEPOUT_M + 1e-4) * normal if head is None else head.surface(normal)


GRIDS = {name: {(i, j): closest_allowed(grid_normal(i, j), head) for i in range(N_ROUND) for j in range(-N_ALONG, N_ALONG + 1)
                if np.linalg.norm(closest_allowed(grid_normal(i, j), head)) >= conf.R_KEEPOUT_M and grid_normal(i, j)[0] > least}
         for name, head, least in (("head", HEAD, -1.0), ("no_head", None, 0.3))}      # no use for a magnet behind the catheters


# ---------------------------------------------------------------------------
# Poses that hold the tip
# ---------------------------------------------------------------------------
def solve_pose(position, dipole, L_inner, L_outer, u=None) -> an.Solution:
    return an.solve(L_inner, L_outer, to_world(position), SCENE.moment * (dipole @ AXES), SCENE.p0, SCENE.q0, u)


def hold_tip(position, dipole, L_inner, L_outer, u, target, max_iter=10):
    """Newton on (dipole direction, inner length) until the inner tip is on the 3D target."""
    d = dipole / np.linalg.norm(dipole)
    for _ in range(max_iter):
        solution = solve_pose(position, d, L_inner, L_outer, u)
        if not solution.converged:
            return None
        u, cfg = solution.u_flat, solution.configuration
        error = target - to_local(cfg.tips[0])
        if np.abs(error).max() < 1e-8:
            return d, L_inner, solution
        J = AXES @ cfg.jacobian()[:3]
        across = np.linalg.svd(d[None])[2][1:].T                          # the two ways a unit vector can turn
        step = np.linalg.lstsq(np.column_stack([J[:, 3:6] @ AXES.T @ (SCENE.moment * across), J[:, 6]]), error,
                               rcond=None)[0]
        step *= min(1.0, 0.25 / max(np.linalg.norm(step[:2]), 1e-12), 0.01 / max(abs(step[2]), 1e-12))
        d = d + across @ step[:2]
        d /= np.linalg.norm(d)
        L_inner += step[2]
        if not L_outer + 0.002 < L_inner < 0.150:
            return None
    return None


def poses_for(job) -> list[tuple]:
    """For one surface and one outer length: rows (position, dipole, L_inner, L_outer, tip lateral, tip stiffness, alignment, u). Each pose found
    is carried to the neighbouring grid positions and to the next tip position, plus some random starts."""
    surface, L_outer = job
    grid = GRIDS[surface]
    rng, rows, carried, keys = np.random.default_rng(0), [], [], list(grid)
    for lateral in TIP_LATERALS_M:
        target, found, queue = np.array([TIP_FORWARD_M, lateral, 0.0]), {}, []

        def add(key, pose):
            if pose is None or abs(pose[0][2]) > MAX_DIPOLE_UP:
                return
            if any(pose[0] @ other[0] > np.cos(np.radians(4)) for other in found.get(key, [])):
                return
            found.setdefault(key, []).append((pose[0], pose[1], pose[2].u_flat))
            queue.append((key, found[key][-1]))
            cfg = pose[2].configuration
            rows.append((grid[key], pose[0], pose[1], L_outer, lateral, conf.tip_stiffness(cfg),
                         conf.alignment(cfg.loads[0]), pose[2].u_flat))

        for key, (d, L_inner, u) in carried:
            add(key, hold_tip(grid[key], d, L_inner, L_outer, u, target))
        for _ in range(12 if carried else 40):
            key = keys[rng.integers(len(keys))]
            add(key, hold_tip(grid[key], rng.normal(size=3), 0.097, L_outer, None, target, 15))
        while queue:
            (i, j), (d, L_inner, u) = queue.pop()
            for key in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                near = any(d @ other[0] > np.cos(np.radians(25)) for other in found.get(key, []))
                if key in grid and not near:
                    add(key, hold_tip(grid[key], d, L_inner, L_outer, u, target))
        carried = [(key, pose) for key, poses in found.items() for pose in poses]
    return rows


def mirrored(position, dipole, u):
    """The same pose on the other side of the head: a mirror image has the same energy and stiffness."""
    flip = np.array([1.0, -1.0, 1.0])
    axis = an.solve(0.1, 0.05, to_world([10.0, 0, 0]), np.zeros(3), SCENE.p0, SCENE.q0).configuration.R[0].T @ SCENE.lateral
    bends = u.reshape(len(u), -1, 3)
    return position * flip, dipole * flip, (2.0 * (bends @ axis)[..., None] * axis - bends).reshape(u.shape)


# ---------------------------------------------------------------------------
# Best route through the map in time
# ---------------------------------------------------------------------------
STABILITY_WEIGHT = 0.002                                 # per step, on (ln k)^2, as in dual_catheter_mpc_modes.py
# Limits per MPC step (0.1 s): magnet travel and turn along each axis, from hardware/online/robot_sink.py (50 mm/s
# and 0.3 rad/s), and the outer length, from dual_catheter_mpc_sim.py.
SPEED_M, TURN_RAD, FEED_M = 0.005, 0.030, 0.003
MOVE_COST = 2e-4                                         # per step spent moving; breaks ties between equal poses
LINK_M, LINK_RAD = 0.034, np.radians(50)                 # poses closer than this are neighbours,
LINK_FIELD_RAD = np.radians(30)                          # if the field on the tip magnet also turns less than this

SAME_SIDE, OTHER_SIDE = lambda y: y > 0.03, lambda y: y < -0.03
CLASSES = {   # the kinds of final pose, by the side of the head and by the mode
    "same side, repel": (SAME_SIDE, "repel"), "same side, torque": (SAME_SIDE, "torque"),
    "same side, attract": (SAME_SIDE, "attract"),
    "top, repel": (lambda y: abs(y) <= 0.03, "repel"), "top, torque": (lambda y: abs(y) <= 0.03, "torque"),
    "top, attract": (lambda y: abs(y) <= 0.03, "attract"),
    "other side, repel": (OTHER_SIDE, "repel"), "other side, torque": (OTHER_SIDE, "torque"),
    "other side, attract": (OTHER_SIDE, "attract"),
}


class Routes:
    """Time-expanded dynamic programming over the map, for tip paths that run along the lateral axis from + to -."""

    def __init__(self, surface="head"):
        m = np.load(OUT_DIR / f"map_{surface}.npz")
        off_centre = m["tip"] < -1e-6
        flipped = mirrored(m["position"][off_centre], m["dipole"][off_centre], m["u"][off_centre])
        both = lambda name: np.concatenate([m[name], m[name][off_centre]])
        self.position, self.dipole, self.u = (np.concatenate([m[name], new]) for name, new in
                                              zip(("position", "dipole", "u"), flipped))
        self.L_inner, self.L_outer, self.k, self.a = both("L_inner"), both("L_outer"), both("k"), both("a")
        self.tip = np.concatenate([m["tip"], -m["tip"][off_centre]])
        self.tips = np.unique(self.tip)[::-1]
        self.slice = np.searchsorted(-self.tips, -self.tip)
        self.field_angle = np.arccos(np.clip(self.a, -1, 1))              # between the field and the inner tip magnet
        self.stage_cost = STABILITY_WEIGHT * np.log(self.k) ** 2
        self.usable = np.ones(len(self.k), bool)                          # can be set to what the robot can reach
        self._link()

    def _link(self):
        """Links from each pose to its neighbours for the same or the next tip position, with their duration."""
        self.links = []
        for s in range(len(self.tips)):
            a = np.flatnonzero(self.slice == s)
            for s2 in (s, s + 1):
                b = np.flatnonzero(self.slice == s2)
                if not len(b):
                    continue
                offset = self.position[a][:, None] - self.position[b][None]
                move = np.linalg.norm(offset, axis=2)
                turn = np.arccos(np.clip(self.dipole[a] @ self.dipole[b].T, -1, 1))
                feed = np.abs(self.L_outer[a][:, None] - self.L_outer[b][None])
                swing = np.abs(self.field_angle[a][:, None] - self.field_angle[b][None])
                i, j = np.nonzero((move <= LINK_M) & (turn <= LINK_RAD) & (feed <= 0.0101) & (swing <= LINK_FIELD_RAD)
                                  & (a[:, None] != b[None]))
                steps = np.maximum.reduce([np.abs(offset[i, j]).max(axis=1) / SPEED_M, turn[i, j] / TURN_RAD, feed[i, j] / FEED_M])
                steps = np.maximum(1, np.ceil(steps - 1e-9)).astype(int)
                for n in np.unique(steps):
                    w = steps == n
                    order = np.argsort(b[j[w]], kind="stable")
                    source, goal = a[i[w]][order], b[j[w]][order]
                    first = np.flatnonzero(np.r_[True, goal[1:] != goal[:-1]])
                    self.links.append((s, s2, int(n), source, goal, first, n * (self.stage_cost[goal] + MOVE_COST)))

    def costs(self, start: int, tip_lateral: np.ndarray, blocked=None) -> np.ndarray:
        """Least cost to be at each pose after each step. `tip_lateral` is the path, one value per step from
        step 0; `blocked` marks poses that may not be used."""
        T = len(tip_lateral) - 1
        half_gap = 0.7 * np.abs(np.diff(self.tips)).max()
        allowed = np.abs(self.tips[:, None] - tip_lateral[None]) <= half_gap
        cost = np.full((T + 1, len(self.k)), np.inf)
        cost[0, start] = 0.0
        for t in range(1, T + 1):
            best = cost[t - 1] + self.stage_cost                          # wait here for one step
            for s, s2, n, source, goal, first, link_cost in self.links:
                if n <= t and allowed[s2, t] and allowed[s, t - n]:
                    g = goal[first]
                    best[g] = np.minimum(best[g], np.minimum.reduceat(cost[t - n][source] + link_cost, first))
            best[~allowed[self.slice, t]] = np.inf
            best[~self.usable if blocked is None else blocked | ~self.usable] = np.inf
            cost[t] = best
        return cost

    def trace(self, cost: np.ndarray, end: int) -> list[tuple[int, int]]:
        """The (step, pose) pairs of the best route to `end` at the last step."""
        t, i, route = len(cost) - 1, end, [(len(cost) - 1, end)]
        while t > 0:
            choices = [(cost[t - 1, i] + self.stage_cost[i], t - 1, i)]
            for s, s2, n, source, goal, _, link_cost in self.links:
                if s2 == self.slice[i] and n <= t:
                    w = slice(*np.searchsorted(goal, [i, i + 1]))
                    if w.start < w.stop:
                        c = cost[t - n][source[w]] + link_cost[w]
                        choices.append((c.min(), t - n, int(source[w][np.argmin(c)])))
            _, t, i = min(choices)
            route.append((t, i))
        return route[::-1]

    def members(self, name: str) -> np.ndarray:
        side, mode = CLASSES[name]
        return np.array([side(y) and conf.MODES[mode](a) for y, a in zip(self.position[:, 1], self.a)])

    def nearest(self, position, dipole, L_outer, tip_lateral) -> int:
        """The map pose closest to a given one, for the same tip position."""
        near = np.flatnonzero(np.abs(self.tip - tip_lateral) < 0.0016)
        gap = np.linalg.norm(self.position[near] - position, axis=1) / 0.01 + np.arccos(
            np.clip(self.dipole[near] @ dipole, -1, 1)) / 0.2 + np.abs(self.L_outer[near] - L_outer) / 0.01
        return int(near[np.argmin(gap)])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(surface, length) for surface in GRIDS for length in OUTER_LENGTHS_M]
    with Pool(12) as pool:
        found = pool.map(poses_for, jobs, chunksize=1)
    for surface, grid in GRIDS.items():
        rows = [row for job, part in zip(jobs, found) if job[0] == surface for row in part]
        names = ("position", "dipole", "L_inner", "L_outer", "tip", "k", "a", "u")
        np.savez_compressed(OUT_DIR / f"map_{surface}.npz", **{n: np.array([r[c] for r in rows]) for c, n in enumerate(names)})
        m = Routes(surface)
        print(f"\n{surface}: {len(rows)} poses on {len(grid)} magnet positions; {len(m.k)} with their mirror images; "
              f"{sum(len(link[3]) for link in m.links)} links")
        print("Best tip stiffness (N/m), by tip position (magnet's own side is +) and kind of pose:")
        for name in CLASSES:
            member = m.members(name)
            best = [m.k[member & (m.tip == t)].max(initial=0.0) for t in m.tips]
            print(f"  {name:20s}" + "".join(f" {1e3 * t:+4.0f}: {f'{k:.3f}' if k else '  -  '}" for t, k in zip(m.tips, best)))


if __name__ == "__main__":
    main()
