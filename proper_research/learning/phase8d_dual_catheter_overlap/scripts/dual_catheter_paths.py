"""3D tip paths inside a head, all the magnet poses that hold the tip along them, and what each pose is worth.

This is the global part of the multi-solution MPC, for any path:
    1. The magnet may go wherever it touches the head: over it, and down beside it to 60 mm below the catheter.
       On that surface, every pose that holds the inner tip at a point of the path is found (`build_map`). At one place of the magnet
       there are two at most, and both follow from the model (`NaturalShape`), so nothing has to be guessed.
    2. Going backwards in time, each pose gets the least cost from there to the end of the path (`RouteMap`), once for every
       kind of final pose. Online, looking up the best route of each kind from the current pose then takes milliseconds.

The paths are made up. They branch and wind like brain arteries, but with gentler bends (radius 5.5 mm and more). `DESIGNED`
shows one difficulty each; `random_path` draws them by a fixed rule, so that no result depends on a choice of path.

Positions are (forward, lateral, up) from the insertion point, in m.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

import dual_catheter_analytic as an
import dual_catheter_fast as fast
import dual_catheter_head_map as hm
from dual_catheter_head_map import AXES, HEAD, SCENE, to_world

MODEL = fast.Model.nominal(SCENE.p0, SCENE.q0)
LOWEST_M = -0.060                                        # how far below the catheter the magnet may go, beside the head; the table is at -97 mm
MIN_RATIO, STORED_RATIO = 0.5, 0.3                       # least stiffness ratio on a route: from here on, no snap was closer than 7 mm or 7 deg of
                                                         # the 50 mm magnet (dual_catheter_snap_margin.py); and of the poses that are stored for that study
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
    """A smooth curve through `corners` (mm). The tip waits at its start for `wait` MPC steps, travels it in `steps` steps with trapezoidal speed,
    and is then held at its end."""
    name: str
    corners: tuple
    steps: int = 192
    wait: int = 0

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
        """Distance along the path at every step, with the wait and the hold."""
        from dual_catheter_mpc_modes import mpc
        s = mpc.trapezoid_arclength_fraction(np.linspace(0, 1, self.steps + 1), mpc.TRAPEZOID_ACCEL_FRACTION)
        return self.length * np.r_[np.zeros(self.wait), s, np.ones(HOLD)]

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


# ---------------------------------------------------------------------------
# The two ways to hold the tip from one place of the magnet
# ---------------------------------------------------------------------------
NOWHERE = SCENE.p0 + np.array([0.0, 0.0, 50.0])          # a place for a magnet that does nothing


class NaturalShape:
    """The beam with its tip on `target` (3, local) under a sideways force at the tip alone, and what the closed form needs of it."""

    def __init__(self, target, L_outer, start: NaturalShape | None = None, iterations=12):
        goal = to_world(target)
        self.L_outer = L_outer
        self.u = np.zeros(3 * an.N_SEG) if start is None else start.u
        self.L_inner = 1.02 * np.linalg.norm(target) if start is None else start.L_inner
        for _ in range(iterations):
            self._look()
            X = np.linalg.solve(self.H, np.column_stack([self.S.T, self.g]))
            C, free, miss = X[:, :3], X[:, 3], goal - self.beam.tips[0]
            M = np.zeros((4, 4))                                           # unknown: the force, which is across the tip, and the feed
            M[:3, :3], M[:3, 3], M[3, :3] = self.S @ C, self.along, self.along
            force_and_feed = np.linalg.solve(M, np.r_[miss + self.S @ free, 0.0])
            du = C @ force_and_feed[:3] - free
            part = min(1.0, 8.0 / max(np.abs(du).max(), 1e-12))
            self.u, self.L_inner = self.u + part * du, self.L_inner + part * force_and_feed[3]
            if np.abs(du).max() < 1e-6 and np.abs(miss).max() < 1e-8:
                break
        self._look()
        self.error = float(np.abs(goal - self.beam.tips[0]).max())

    def _look(self):
        """Without the external magnet (its moment is 0), but with the push between the two rings."""
        self.beam = an.Configuration(self.u, self.L_inner, self.L_outer, NOWHERE, np.zeros(3), SCENE.p0, np.array(MODEL.R0))
        self.S = self.beam.tip_strain_jacobian()[:3]                       # tip over strains (3, 72)
        self.along = self.beam.parameter_derivatives()[1][:3, 6]           # tip over the feed of the inner catheter: along the end of the beam
        self.g, self.H = self.beam.gradient(), self.beam.hessian()

    def load_of_dipole(self, places) -> np.ndarray:
        """What the external magnet at each place (P, 3, world) does to the strains, per unit of its dipole direction: (P, 72, 3)."""
        out, I = np.zeros((len(places), an.N_SEG, 3, 3)), np.eye(3)
        for ring in (an.INNER, an.OUTER):
            c, M = self.beam.centre[ring.node], self.beam.moment[ring.node]
            r = np.linalg.norm(c - places, axis=1)[:, None, None]
            n = (c - places)[:, :, None] / r
            nT, Mn = n.transpose(0, 2, 1), (n[:, :, 0] @ M)[:, None, None]
            field = an.MU0_OVER_4PI * SCENE.moment / r**3 * (3.0 * n @ nT - I)
            force = 3.0 * an.MU0_OVER_4PI * SCENE.moment / r**4 * (Mn * I + M[None, :, None] @ nT + n @ M[None, None, :] - 5.0 * Mn * (n @ nT))
            torque = an.skew(M) @ field
            for j in range(ring.node):
                out[:, j] += self.beam.W[j].T @ (torque + an.skew(c - self.beam.pivot[j]) @ force)
        return out.reshape(len(places), -1, 3)

    def two_ways(self, places):
        """For places (P, 3, local): the dipole directions (P, 2, 3, local), first the one that pulls and then the one that pushes; |m0| (P,); and
        strains (P, 2, 72) and inner lengths (P, 2) to start Newton's method from."""
        world = to_world(np.atleast_2d(places))
        across = np.linalg.svd(self.along[None])[2][1:]
        X, G = across @ np.linalg.solve(self.H, self.S.T).T, self.load_of_dipole(world)
        A, b = X @ G, X @ self.g
        n = np.cross(A[:, 0], A[:, 1])
        n /= np.linalg.norm(n, axis=1)[:, None]
        m0 = np.linalg.pinv(A) @ b
        share = np.linalg.norm(m0, axis=1)
        base, side = m0 / np.maximum(share, 1.0)[:, None], np.sqrt(np.maximum(1.0 - share**2, 0.0))[:, None] * n
        d = np.stack([base + side, base - side], axis=1)
        M, line = self.beam.moment[an.INNER.node], self.beam.centre[an.INNER.node] - world
        line = (line / np.linalg.norm(line, axis=1)[:, None])[:, None]
        pull = (3.0 * np.sum(d * line, axis=2, keepdims=True) * line - d) @ M                      # along the field there: attracted
        d = np.where((pull[:, 0] < pull[:, 1])[:, None, None], d[:, ::-1], d)
        du = np.linalg.solve(self.H, (np.einsum("pik,psk->psi", G, d) - self.g).reshape(-1, len(self.g)).T).T.reshape(len(world), 2, -1)
        feed = -np.einsum("i,ij,psj->ps", self.along, self.S, du) / (self.along @ self.along)
        return d @ AXES.T, share, self.u + du, self.L_inner + feed

    def poses(self, place, target):
        """Both ways to hold the tip from one place, made exact: [(dipole, inner length, shape) or None] for pull and push."""
        d, _, u, feed = self.two_ways(place)
        return [hold_tip(np.asarray(place), d[0, i], feed[0, i], self.L_outer, u[0, i], target, 15) for i in range(2)]


NAMES = ("position", "dipole", "L_inner", "L_outer", "slice", "k", "a", "ratio", "u")
SEEDS = 3                                                # the closed form is tried at one place in so many, at others for each point of the path


def _poses_for(job) -> list[tuple]:
    """All poses for one outer length, in the order of NAMES. Each pose found is carried to the next point of the path and to the neighbouring
    magnet positions. Then both directions of the closed form are tried wherever they are not known yet, so that no family of solutions is missed."""
    targets, L_outer = job
    rows, carried, keys, places, natural = [], [], list(GRID), np.array(list(GRID.values())), None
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
            if shape.ratios[0] >= STORED_RATIO:
                rows.append((GRID[key], pose[0], pose[1], L_outer, s, shape.tip_stiffness, shape.alignment, shape.ratios[0], shape.u))

        def known(key, d):
            return any(d @ other[0] > np.cos(np.radians(25)) for other in found.get(key, []))

        def spread():
            while queue:
                (i, j), (d, L_inner, u) = queue.pop()
                for key in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if key in GRID and not known(key, d):
                        add(key, hold_tip(GRID[key], d, L_inner, L_outer, u, target))

        for key, (d, L_inner, u) in carried:
            add(key, hold_tip(GRID[key], d, L_inner, L_outer, u, target))
        spread()
        natural = NaturalShape(target, L_outer, natural)
        d, share, u, feed = natural.two_ways(places)
        for p in range(s % SEEDS, len(keys), SEEDS):
            for way in range(2):
                if share[p] < 1.1 and abs(d[p, way, 2]) < hm.MAX_DIPOLE_UP + 0.1 and not known(keys[p], d[p, way]):       # the closed form is not exact
                    add(keys[p], hold_tip(places[p], d[p, way], feed[p, way], L_outer, u[p, way], target, 15))
                    spread()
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
        keep = np.isfinite(q[:, 0]) & (poses["ratio"] >= MIN_RATIO)
        self.q = q[keep]
        for name in NAMES:
            setattr(self, name, poses[name][keep])
        self.stage_cost = hm.STABILITY_WEIGHT * np.log(self.k) ** 2
        self.field_angle = np.arccos(np.clip(self.a, -1, 1))              # between the field and the inner tip magnet
        self.kind = kind_of(self.position, self.a)
        self.slices = path.slices
        self._set_times(path)
        self._link()

    def _set_times(self, path):
        self.path, self.travelled = path, path.travelled
        self.allowed = np.abs(self.slices[:, None] - self.travelled[None]) <= 0.7 * self.slices[1]

    def waiting(self, steps) -> RouteMap:
        """The same map for a tip that waits so long at its start. The links do not depend on time."""
        later = copy.copy(self)
        later._set_times(replace(self.path, wait=steps))
        return later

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
