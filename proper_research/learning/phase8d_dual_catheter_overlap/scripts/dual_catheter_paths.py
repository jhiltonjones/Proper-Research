"""3D tip paths inside a head, all the magnet poses that hold the tip along them, and what each pose is worth.

This is the global part of the multi-solution MPC, for any path:
    1. The magnet may go wherever it touches the head: over it, and down beside it to 60 mm below the catheter.
       On that surface, every pose that holds the inner tip at a point of the path is found (`build_map`).
    2. Going backwards in time, each pose gets the least cost from there to the end of the path (`RouteMap`), once for every
       kind of final pose. Online, looking up the best route of each kind from the current pose then takes milliseconds.

The paths are made up. They branch and wind like brain arteries, but with gentler bends (radius 5.5 mm and more). `DESIGNED`
shows one difficulty each; `random_path` draws them by a fixed rule, so that no result depends on a choice of path.

Positions are (forward, lateral, up) from the insertion point, in m.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

import dual_catheter_fast as fast
import dual_catheter_head_map as hm
from dual_catheter_head_map import AXES, HEAD, SCENE, to_world

MODEL = fast.Model.nominal(SCENE.p0, SCENE.q0)
LOWEST_M = -0.060                                        # how far below the catheter the magnet may go, beside the head; the table is at -97 mm
MIN_RATIO = 0.3                                          # as in dual_catheter_multibranch_mpc.py
TOOL_POINTS_M = np.array([0.04, 0.08, 0.14, 0.22])       # points up the tool shaft that must clear the head as well
OUTER_LENGTHS_M = 1e-3 * np.array([30.0, 40.0, 50.0, 60.0, 75.0])
SLICE_M = 0.004
HOLD = 48                                                # steps held at the end of a path
_CENTRE, _SEMI_AXES = np.array(HEAD.centre), np.array(HEAD.semi_axes)


# ---------------------------------------------------------------------------
# Tip paths
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TipPath:
    """A smooth curve through `corners` (mm), travelled in `steps` MPC steps with trapezoidal speed and then held."""
    name: str
    corners: tuple
    steps: int = 192

    @cached_property
    def _curve(self):
        corners = 1e-3 * np.array(self.corners, float)
        chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
        points = CubicSpline(chord, corners, bc_type="natural")(np.linspace(0, chord[-1], 4001))
        return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))], points

    @property
    def length(self) -> float:
        return float(self._curve[0][-1])

    def point(self, travelled) -> np.ndarray:
        s, points = self._curve
        return np.column_stack([np.interp(travelled, s, points[:, i]) for i in range(3)])

    @property
    def travelled(self) -> np.ndarray:
        """Distance along the path at every step, with the hold."""
        from dual_catheter_mpc_modes import mpc
        s = mpc.trapezoid_arclength_fraction(np.linspace(0, 1, self.steps + 1), mpc.TRAPEZOID_ACCEL_FRACTION)
        return self.length * np.r_[s, np.ones(HOLD)]

    @property
    def slices(self) -> np.ndarray:
        return np.linspace(0.0, self.length, int(np.ceil(self.length / SLICE_M)) + 1)

    @property
    def sharpest_radius(self) -> float:
        s, points = self._curve
        first = np.gradient(points, s, axis=0)
        bend = np.linalg.norm(np.cross(first, np.gradient(first, s, axis=0)), axis=1)[20:-20]
        return float(1.0 / bend.max())


DESIGNED = (
    TipPath("down", ((105, 0, 0), (106, 0, -5), (107, 0, -10), (108, 0, -15))),
    TipPath("side branch", ((80, 0, 0), (90, 0, 2), (100, -6, 5), (105, -16, 7), (107, -28, 7))),
    TipPath("S-bend", ((78, 0, 0), (86, 7, 4), (94, 12, 10), (102, 4, 15), (108, -9, 15), (113, -20, 10))),
    TipPath("loop", ((82, 0, 0), (92, 8, 2), (98, 16, 10), (96, 14, 20), (100, 2, 25), (108, -10, 20), (113, -14, 10)), steps=256),
)


def random_path(seed: int) -> TipPath:
    """Four random points after a straight start, each 10-16 mm on from the last. The curve must stay where the tip can be held
    at all (up to 25 mm sideways, 25 mm up, 12 mm down) and may not bend more sharply than a radius of 8 mm."""
    rng = np.random.default_rng(1000 + seed)
    while True:
        corners = [np.array([rng.uniform(75, 90), 0.0, 0.0])]
        heading = np.array([1.0, 0.0, 0.0])
        for _ in range(4):
            heading = heading + rng.normal(size=3) * 0.8
            heading /= np.linalg.norm(heading)
            corners.append(corners[-1] + rng.uniform(10, 16) * heading)
        path = TipPath(f"random {seed}", tuple(map(tuple, corners)))
        points = 1e3 * path._curve[1]
        inside = (np.abs(points[:, 1]).max() <= 25 and points[:, 2].max() <= 25 and points[:, 2].min() >= -12
                  and points[:, 0].min() >= 70 and points[:, 0].max() <= 118)
        if inside and path.sharpest_radius >= 0.008:
            return path


# ---------------------------------------------------------------------------
# Where the magnet can be, and the poses there that hold the tip
# ---------------------------------------------------------------------------
def magnet_grid() -> dict:
    """(i, j) -> position. i goes round the head from low on the + side, over the top, to low on the other; j from neck to crown.
    Below the widest line of the head the magnet moves straight down, because its tool comes from above."""
    grid = dict(hm.GRIDS["head"])
    for j in range(-hm.N_ALONG, hm.N_ALONG + 1):
        for edge, way in ((0, -1), (hm.N_ROUND - 1, 1)):
            if (edge, j) in hm.GRIDS["head"]:
                for n in range(1, int(round(-LOWEST_M / 0.015)) + 1):
                    p = grid[edge, j] - [0.0, 0.0, 0.015 * n]
                    if np.linalg.norm(p) >= hm.conf.R_KEEPOUT_M + 1e-4:
                        grid[edge + way * n, j] = p
    return grid


GRID = magnet_grid()


def tool_direction(dipole) -> np.ndarray:
    """From the flange to the magnet, with the tool as vertical as the dipole across it allows."""
    down = dipole[2] * dipole - np.array([0.0, 0.0, 1.0])
    return down / np.linalg.norm(down)


def tool_clear(position, dipole) -> bool:
    """Whether the tool passes the head. 3 mm are forgiven: the plan can still lean the tool about the dipole."""
    tool = tool_direction(dipole)
    return all(fast.head_distance(_CENTRE, _SEMI_AXES, position - a * tool)[0] >= HEAD.clearance - 0.003 for a in TOOL_POINTS_M)


def theta_of(position, dipole, L_inner, L_outer) -> np.ndarray:
    return np.r_[to_world(position), SCENE.moment * (dipole @ AXES), L_inner, L_outer]


def hold_tip(position, dipole, L_inner, L_outer, u, target, max_iter=10):
    """Newton on (dipole direction, inner length) until the inner tip is on the target. Returns (dipole, L_inner, shape)."""
    d, last = dipole / np.linalg.norm(dipole), np.inf
    for n in range(max_iter):
        shape = fast.solve(MODEL, theta_of(position, d, L_inner, L_outer), u, ratios=False)
        if shape is None:
            return None
        u, error = shape.u, target - hm.to_local(shape.tips[0])
        size = np.abs(error).max()
        if size < 1e-6:
            return d, L_inner, shape
        if n >= 4 and size > 0.5 * last or not shape.add_slopes(tips_only=True):         # it is not getting there
            return None
        last = size
        J = AXES @ shape.d_tips[0]
        across = np.linalg.svd(d[None])[2][1:].T                          # the two ways a unit vector can turn
        A = np.column_stack([J[:, 3:6] @ AXES.T @ (SCENE.moment * across), J[:, 6]])
        try:
            step = np.linalg.solve(A, error)
        except np.linalg.LinAlgError:
            return None
        step *= min(1.0, 0.25 / max(np.linalg.norm(step[:2]), 1e-12), 0.01 / max(abs(step[2]), 1e-12))
        d = d + across @ step[:2]
        d /= np.linalg.norm(d)
        L_inner += step[2]
        if not L_outer + 0.002 < L_inner < 0.150:
            return None
    return None


NAMES = ("position", "dipole", "L_inner", "L_outer", "slice", "k", "a", "ratio", "u")


def _poses_for(job) -> list[tuple]:
    """All poses for one outer length, in the order of NAMES. Each pose found is carried to the neighbouring magnet positions and
    to the next point of the path, and random starts are added, so that no family of solutions is missed."""
    targets, L_outer = job
    rng, rows, carried, keys = np.random.default_rng(0), [], [], list(GRID)
    for s, target in enumerate(targets):
        if np.linalg.norm(target) < L_outer + 0.004:
            continue
        found, queue = {}, []

        def add(key, pose):
            if pose is None or abs(pose[0][2]) > hm.MAX_DIPOLE_UP:
                return
            if any(pose[0] @ other[0] > np.cos(np.radians(4)) for other in found.get(key, [])) or not tool_clear(GRID[key], pose[0]):
                return
            shape = fast.solve(MODEL, pose[2].theta, pose[2].u)
            found.setdefault(key, []).append((pose[0], pose[1], shape.u))
            queue.append((key, found[key][-1]))
            if shape.ratios[0] >= MIN_RATIO:
                rows.append((GRID[key], pose[0], pose[1], L_outer, s, shape.tip_stiffness, shape.alignment, shape.ratios[0], shape.u))

        for key, (d, L_inner, u) in carried:
            add(key, hold_tip(GRID[key], d, L_inner, L_outer, u, target))
        for _ in range(60 if carried else 200):
            key = keys[rng.integers(len(keys))]
            add(key, hold_tip(GRID[key], rng.normal(size=3), 1.02 * np.linalg.norm(target), L_outer, None, target, 15))
        while queue:
            (i, j), (d, L_inner, u) = queue.pop()
            for key in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if key in GRID and not any(d @ other[0] > np.cos(np.radians(25)) for other in found.get(key, [])):
                    add(key, hold_tip(GRID[key], d, L_inner, L_outer, u, target))
        carried = [(key, pose) for key, poses in found.items() for pose in poses]
    return rows


def build_map(path: TipPath, run=map) -> dict:
    """The poses that hold the tip at every slice of the path. `run` is map, or a pool's map."""
    jobs = [(path.point(path.slices), length) for length in OUTER_LENGTHS_M]
    rows = [row for part in run(_poses_for, jobs) for row in part]
    return {name: np.array([row[c] for row in rows]) for c, name in enumerate(NAMES)}


# ---------------------------------------------------------------------------
# What each pose is worth
# ---------------------------------------------------------------------------
def kind_of(position, a) -> np.ndarray:
    """The kind of a pose: 0-2 attracting and 3-5 repelling, with the magnet on the + side, above, or on the other side."""
    angle = np.degrees(np.arctan2(position[..., 2] - HEAD.centre[2], position[..., 1] - HEAD.centre[1]))
    side = np.where((angle > 60) & (angle < 120), 1, np.where((angle >= 120) | (angle < -90), 2, 0))
    return side + 3 * (np.asarray(a) < 0)


KINDS = ("+ side, attract", "above, attract", "- side, attract", "+ side, repel", "above, repel", "- side, repel")


JOINT_STEP = 0.02                                        # rad per MPC step, as in dual_catheter_mpc_sim.py


class RouteMap:
    """Links between poses that the robot can move along while the tip travels, and the least cost to the end. `q` holds the joint
    angles for each pose (rows of nan where the arm cannot reach); a link takes as long as its slowest joint."""

    def __init__(self, path: TipPath, poses: dict, q: np.ndarray):
        self.path = path
        keep = np.isfinite(q[:, 0])
        self.q = q[keep]
        for name in NAMES:
            setattr(self, name, poses[name][keep])
        self.stage_cost = hm.STABILITY_WEIGHT * np.log(self.k) ** 2
        self.field_angle = np.arccos(np.clip(self.a, -1, 1))              # between the field and the inner tip magnet
        self.kind = kind_of(self.position, self.a)
        self.travelled, self.slices = path.travelled, path.slices
        self.allowed = np.abs(self.slices[:, None] - self.travelled[None]) <= 0.7 * self.slices[1]
        self._link()

    def steps_to(self, j, q, position, dipole, L_outer, field_angle) -> np.ndarray:
        """MPC steps the robot needs from a pose, or one pose for each j, to poses j; 0 where they are not neighbours: further than
        34 mm or 50 deg apart, or with the field on the tip magnet turning by more than 30 deg."""
        offset = np.abs(position - self.position[j])
        turn = np.arccos(np.clip(np.sum(dipole * self.dipole[j], axis=-1), -1, 1))
        feed = np.abs(L_outer - self.L_outer[j])
        joints = np.abs(q - self.q[j])
        joints[..., 5] = np.abs((q[..., 5] - self.q[j, 5] + np.pi) % (2 * np.pi) - np.pi)          # the last joint may turn either way
        near = ((np.linalg.norm(offset, axis=-1) <= hm.LINK_M) & (turn <= hm.LINK_RAD) & (feed <= 0.0151)
                & (np.abs(field_angle - self.field_angle[j]) <= hm.LINK_FIELD_RAD))
        steps = np.maximum.reduce([joints.max(axis=-1) / JOINT_STEP, offset.max(axis=-1) / hm.SPEED_M, turn / hm.TURN_RAD, feed / hm.FEED_M])
        return np.where(near & (steps <= 64), np.maximum(1, np.ceil(steps - 1e-9)), 0).astype(int)

    def _link(self):
        members = [np.flatnonzero(self.slice == s) for s in range(len(self.slices))]
        trees = [cKDTree(self.position[m]) if len(m) else None for m in members]
        self.links = []
        for s, a in enumerate(members):
            for s2 in (s, s + 1):
                if s2 >= len(members) or not len(a) or not len(members[s2]):
                    continue
                pairs = trees[s].sparse_distance_matrix(trees[s2], hm.LINK_M, output_type="ndarray")
                i, j = a[pairs["i"]], members[s2][pairs["j"]]
                steps = self.steps_to(j, self.q[i], self.position[i], self.dipole[i], self.L_outer[i], self.field_angle[i])
                steps[i == j] = 0
                for n in np.unique(steps[steps > 0]):
                    w = np.flatnonzero(steps == n)
                    w = w[np.argsort(i[w], kind="stable")]
                    first = np.flatnonzero(np.r_[True, np.diff(i[w]) > 0])
                    self.links.append((s, s2, int(n), i[w], j[w], first, int(n) * (self.stage_cost[j[w]] + hm.MOVE_COST)))

    def value(self, kind: int, end_weight: float) -> np.ndarray:
        """Least cost from every pose at every step to the end of the hold, finishing in a pose of this kind."""
        T = len(self.travelled) - 1
        ends = (self.kind == kind) & (self.slice == len(self.slices) - 1)
        V = np.full((T + 1, len(self.k)), np.inf, np.float32)
        V[T, ends] = end_weight * self.stage_cost[ends]
        for t in range(T - 1, -1, -1):
            best = V[t + 1] + self.stage_cost                             # wait here for one step
            for s, s2, n, source, goal, first, cost in self.links:
                if t + n <= T and self.allowed[s, t] and self.allowed[s2, t + n]:
                    i = source[first]
                    best[i] = np.minimum(best[i], np.minimum.reduceat(V[t + n][goal] + cost, first))
            best[~self.allowed[self.slice, t]] = np.inf
            V[t] = best
        return V

    def route(self, V, now, q, position, dipole, L_outer, a) -> tuple[float, list] | None:
        """The best route from where the robot is, as its cost and (step, map pose) pairs; None if there is none."""
        near = np.flatnonzero(np.abs(self.position - position).max(axis=1) <= hm.LINK_M)
        steps = self.steps_to(near, q, position, dipole, L_outer, np.arccos(np.clip(a, -1, 1)))
        T = len(self.travelled) - 1
        near, steps = near[steps > 0], steps[steps > 0]
        inside = now + steps <= T
        near, steps = near[inside], steps[inside]
        if not len(near):
            return None
        total = V[now + steps, near] + steps * (self.stage_cost[near] + hm.MOVE_COST)
        best = int(np.argmin(total))
        if not np.isfinite(total[best]):
            return None
        t, i = now + int(steps[best]), int(near[best])
        route = [(t, i)]
        while t < T:
            choices = [(V[t + 1, i] + self.stage_cost[i], t + 1, i)]
            for s, s2, n, source, goal, _, cost in self.links:
                if s == self.slice[i] and t + n <= T and self.allowed[s2, t + n]:
                    w = slice(*np.searchsorted(source, [i, i + 1]))
                    if w.start < w.stop:
                        c = V[t + n][goal[w]] + cost[w]
                        choices.append((c.min(), t + n, int(goal[w][np.argmin(c)])))
            _, t, i = min(choices)
            route.append((t, i))
        return float(total[best]), route
