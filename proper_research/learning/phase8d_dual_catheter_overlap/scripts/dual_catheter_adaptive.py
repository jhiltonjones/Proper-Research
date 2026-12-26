"""An MPC that adapts to a beam that is not the one in its model.

Only the last 10 cm or so of the catheters are modelled. `RealBeam` differs from that model the way the real thing would:
    parameters      both tubes are stiffer or softer, the external magnet is weaker or stronger, and the modelled part starts at another
                    place and in another direction than assumed, because nothing clamps it there;
    feed            the catheters are pushed at the groin, a metre away. Slack in between has to be taken up whenever the direction of
                    the feed changes, and part of every push is lost;
    walls           the vessel pushes back wherever the catheter touches it, with friction.

The controller only sees the inner tip. It corrects its model on two levels:
    parameters      eight physical quantities, fitted to the tip positions of the last 10 s (moving horizon estimation): stiffness of
                    both tubes, start (2), direction (2) and the two inserted lengths. They change the prediction everywhere, also
                    for solutions that the robot has never been near, and they change the predicted stability. The less certain they
                    are, the further the MPC has to stay from a snap;
    residual        what is left of the tip error, as an offset d, and a correction dJ of the Jacobian learnt from the last moves. They
                    hold only near the present pose, which is where walls and friction matter.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

import dual_catheter_analytic as an
import dual_catheter_fast as fast
import dual_catheter_multisolution_mpc as ms
import dual_catheter_paths as paths
from dual_catheter_head_map import AXES, SCENE, to_world
from dual_catheter_multisolution_mpc import STEP_LIMIT, magnet

R0 = np.ctypeslib.as_array(paths.MODEL.R0).copy()
FORWARD, LATERAL, UP = AXES


# ---------------------------------------------------------------------------
# The real beam
# ---------------------------------------------------------------------------
@dataclass
class Truth:
    """How the real beam differs from the model. All zeros and ones: it does not."""
    stiffness: tuple = (1.0, 1.0)                        # inner and outer tube, as a factor
    magnet: float = 1.0                                  # strength of the external magnet, as a factor
    turn_deg: tuple = (0.0, 0.0)                         # direction at the start: sideways, up
    shift_mm: tuple = (0.0, 0.0)                         # start: sideways, up
    slack_mm: float = 0.0                                # feed lost whenever a catheter changes direction
    feed_gain: float = 1.0                               # part of every push that arrives
    wall_mm: float | None = None                         # radius of the vessel; None: no walls
    wall_shift_mm: tuple = (0.0, 0.0)                    # how far it is from where the image shows it: sideways, up
    friction: float = 0.0                                # Coulomb coefficient at the walls


def turned_start(turn, shift) -> tuple[np.ndarray, np.ndarray]:
    """Start point and frame after turning the beam by `turn` (rad) and moving it by `shift` (m), each sideways and up."""
    R = Rotation.from_rotvec(turn[0] * np.cross(FORWARD, LATERAL) + turn[1] * np.cross(FORWARD, UP)).as_matrix()
    return SCENE.p0 + shift[0] * LATERAL + shift[1] * UP, R @ R0


SLIDE_M = 2e-5                                           # friction grows to its full value over this motion
ENDS = (an.OUTER.node, an.INNER.node)                    # nodes that carry a magnet
PARTS = 6                                                # points that can touch a wall, as in dual_catheter_fast.c: this many per segment, the
_NTH = np.arange(1, an.N_SEG * PARTS + 1)                # nodes among them, and both magnet ends. A point is PART of the way along its
POINT_SEGMENT = np.r_[_NTH // PARTS, ENDS]               # segment. It is fixed to the node before it or, beyond the bend, to the one after it
PART = np.r_[_NTH % PARTS / PARTS, 0.0, 0.0]
POINT_NODE = POINT_SEGMENT + (PART > an.BEND_AT)
TO_BEND = np.where(PART > an.BEND_AT, (1.0 - PART) / max(1.0 - an.BEND_AT, 1e-9), PART / an.BEND_AT)      # how far it is on the way from there to the bend
POINT_TUBE = np.r_[_NTH <= an.N_OVERLAP * PARTS, True, False].astype(int)  # 1: it is the outer catheter that touches
IS_END = np.arange(len(POINT_NODE)) >= len(_NTH)


def points_of(beam: an.Configuration) -> tuple[np.ndarray, np.ndarray]:
    """The places of these points (146, 3), and how far along the beam they are (m); the magnet ends count as their nodes there."""
    along, node = np.r_[0.0, np.cumsum(beam.h)], beam.p[POINT_NODE]
    points = node + TO_BEND[:, None] * (np.vstack([beam.pivot, beam.p[-1:]])[POINT_SEGMENT] - node)
    points[-2:] = beam.tips[1], beam.tips[0]
    return points, along[POINT_SEGMENT] + PART * np.r_[beam.h, 0.0][POINT_SEGMENT]


class ContactShape(an.Configuration):
    """The Python model of the beam with other stiffnesses and with walls. A wall pushes on each point outside the free radius, and
    friction drags on it against its motion since the last step. Both come from a potential, so the energy decides as before."""

    def __init__(self, u, truth, theta, start, walls=None, before=None):
        super().__init__(u, theta[6], theta[7], theta[:3], theta[3:6], start[0], start[1])
        self.K = np.vstack([np.tile(truth.stiffness[0] * an._K_INNER + truth.stiffness[1] * an._K_OUTER, (an.N_OVERLAP, 1)),
                            np.tile(truth.stiffness[0] * an._K_INNER, (an.N_EXPOSED, 1))])
        self.extra, self.magnets = 0.0, list(self.loads)
        self.points, along = points_of(self)
        self.pushed_by = np.zeros(len(POINT_NODE))                         # force of the wall on each point, N
        if walls is None:
            return
        gap, self.out, bend = walls.outside(self.points)
        for i in np.flatnonzero(gap > 0.0):
            self.pushed_by[i] = fast.WALL_STIFFNESS * gap[i]
            self.extra += 0.5 * fast.WALL_STIFFNESS * gap[i] ** 2
            self._push(i, -fast.WALL_STIFFNESS * gap[i] * self.out[i],
                       -fast.WALL_STIFFNESS * (np.outer(self.out[i], self.out[i]) + gap[i] * bend[i]))
        self.from_end = np.where(IS_END, 0.0, np.where(POINT_TUBE, along[-2], along[-1]) - along)
        if before is not None and truth.friction:
            for i in np.flatnonzero(before.pushed_by > 0.0):               # with the last force, on the same piece of tube
                P = np.eye(3) - np.outer(before.out[i], before.out[i])
                slide = P @ (self.points[i] - before.points[i] + before.t[POINT_NODE[i]] * (self.from_end[i] - before.from_end[i]))
                size, drag = np.sqrt(slide @ slide + SLIDE_M**2), truth.friction * before.pushed_by[i]
                self.extra += drag * (size - SLIDE_M)
                self._push(i, -drag * slide / size, -drag * (P / size - np.outer(slide, slide) / size**3))

    def _push(self, i, F, T):
        self.loads = self.loads + [an.Force(POINT_NODE[i], self.points[i], F, T)]

    def energy(self):
        return float(0.5 * np.sum(self.h[:, None] * self.K * self.u**2) + sum(ld.energy for ld in self.magnets)) + self.extra

    def gradient(self):
        return super().gradient() + (self.h[:, None] * (self.K - an.K_SEG) * self.u).reshape(-1)

    def hessian(self, firm=True):
        """With `firm` False, walls and friction push with their present force but add no stiffness, as for the stability in dual_catheter_fast.c."""
        loads = self.loads
        if not firm:
            self.loads = self.magnets + [an.Force(ld.node, ld.c, ld.F) for ld in loads[len(self.magnets):]]
        H = super().hessian() + np.diag((self.h[:, None] * (self.K - an.K_SEG)).reshape(-1))
        self.loads = loads
        return H


class Walls:
    """A vessel around the smooth curve through `line` (local, m)."""

    def __init__(self, line, radius_m):
        self.points = to_world(line)
        self.along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.curve = CubicSpline(self.along, self.points)
        self.free = np.maximum(radius_m - np.array(fast.TUBE_RADII_M)[POINT_TUBE], 2e-4)           # for the centre line of each tube

    def outside(self, nodes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How far each point is outside its free radius, the outward direction, and how that direction turns with the point. The last two only
        for the points outside."""
        apart = np.sum((nodes[:, None] - self.points[None]) ** 2, axis=2)
        gap, out, bend = np.sqrt(apart.min(axis=1)) - self.free, np.zeros_like(nodes), np.zeros((len(nodes), 3, 3))
        close = gap > 0.0                                                  # the others are inside for certain
        nodes, s = nodes[close], self.along[np.argmin(apart[close], axis=1)]
        for _ in range(200):                                               # to the closest point of the curve itself; slow in a tight bend
            off, t, c, last = nodes - self.curve(s), self.curve(s, 1), self.curve(s, 2), s
            s = np.clip(s + np.sum(off * t, axis=1) / np.maximum(np.sum(t * t, axis=1) - np.sum(off * c, axis=1), 0.2), 0.0, self.along[-1])
            if np.abs(s - last).max(initial=0.0) < 1e-12:
                break
        off, t, c = nodes - self.curve(s), self.curve(s, 1), self.curve(s, 2)
        size = np.linalg.norm(off, axis=1)
        away, tt = off / size[:, None], t[:, :, None] * t[:, None, :]
        curved = np.sum(c * away, axis=1)
        gap[close], out[close] = size - self.free[close], away
        bend[close] = (np.eye(3) - away[:, :, None] * away[:, None, :] - tt) / size[:, None, None] - (curved / np.maximum(1.0 - size * curved, 0.01))[:, None, None] * tt
        return gap, out, bend


def vessel(path) -> np.ndarray:
    """Centre line of a vessel for a tip path: from the insertion point to the path, along it, and 20 mm straight on. The corner where the
    path starts is rounded off."""
    first, last = path.point([0.0, 1e-3]), path.point([path.length - 1e-3, path.length])
    line = np.vstack([np.linspace([0, 0, 0], first[0], int(first[0, 0] / 5e-4)), path.point(np.arange(5e-4, path.length, 5e-4)),
                      last[1] + np.arange(0.0, 0.02, 5e-4)[:, None] * (last[1] - last[0]) / 1e-3])
    ends = np.vstack([2 * line[0] - line[8:0:-1], line, 2 * line[-1] - line[-2:-10:-1]])
    return np.column_stack([np.convolve(c, np.ones(17) / 17, "valid") for c in ends.T])


def relax(build, u, tol=1e-6, max_step=10.0, max_iter=200):
    """The stable shape that `build(u)` slides into, as dual_catheter_analytic.solve; None if there is none."""
    cfg = build(u)
    scale = 1.0 / np.sqrt((cfg.h[:, None] * cfg.K).reshape(-1))
    for _ in range(max_iter):
        energy, g = cfg.energy(), cfg.gradient()
        lam, V = np.linalg.eigh(scale[:, None] * cfg.hessian() * scale)
        step = -scale * (V @ ((V.T @ (scale * g)) / np.maximum(np.abs(lam), 1e-6)))
        size, here = np.max(np.abs(step)), cfg.u.reshape(-1)
        if size < tol:
            return build(here + step) if lam[0] > 0 else None
        step *= min(1.0, max_step / size)
        fraction = 1.0
        while True:
            trial = build(here + fraction * step)
            if trial.energy() <= energy + 1e-4 * fraction * (g @ step) + an.ROUNDING_J or fraction < 1e-6:
                break
            fraction *= 0.5
        cfg = trial
    return None


class Groin:
    """What arrives at the modelled part when the catheters are pushed at the groin."""

    def __init__(self, truth: Truth, length):
        self.truth, self.pushed, self.arrived, self.loose = truth, length.copy(), length.copy(), np.zeros(2)

    def push(self, length) -> np.ndarray:
        """A push arrives only once the slack is taken up, and then only in part. Returns the two lengths in the modelled part."""
        half, free = 0.5e-3 * self.truth.slack_mm, self.loose + length - self.pushed
        self.pushed, self.loose = length.copy(), np.clip(free, -half, half)
        self.arrived = self.arrived + self.truth.feed_gain * (free - self.loose)
        self.arrived[1] = min(self.arrived[1], self.arrived[0] - 3e-4)     # the outer catheter stops at the magnet of the inner one
        return self.arrived


class RealBeam:
    """Stands in for dual_catheter_multisolution_mpc.Beam. Without walls it uses the compiled model, with walls the Python one."""

    def __init__(self, z, u, truth: Truth, line=None, sub_steps=4, groin: Groin | None = None):
        self.truth, self.z, self.u, self.snaps, self.sub_steps = truth, np.array(z), u, [], sub_steps
        self.start = turned_start(np.radians(truth.turn_deg), 1e-3 * np.array(truth.shift_mm))
        self.walls = None if truth.wall_mm is None else Walls(line + 1e-3 * np.r_[0.0, truth.wall_shift_mm], 1e-3 * truth.wall_mm)
        self.model = fast.Model.nominal(SCENE.p0, SCENE.q0, truth.stiffness)
        self.model.set(p0=self.start[0], R0=self.start[1])
        self.groin, self.before = groin or Groin(truth, self.z[6:]), None  # `before`: the last shape, for friction
        self.shape = self._solve(self.z, u)

    def _theta(self, z):
        T, m, _, _ = magnet(z[:6])
        return np.r_[T[:3, 3], self.truth.magnet * m, self.groin.arrived]

    def _solve(self, z, u):
        theta, rng = self._theta(z), np.random.default_rng(0)
        if self.walls is None:
            shape = ms.slide(self.model, theta, u)
            if shape is None:
                raise RuntimeError("the beam has no stable shape")
            return shape
        for size in (0.0, 1e-3, 1e-2, 0.1, 1.0, 3.0, 10.0):
            start = u + size * rng.normal(size=np.shape(u))
            cfg = relax(lambda s: ContactShape(s, self.truth, theta, self.start, self.walls, self.before), start)
            if cfg is not None:
                S, H, scale = cfg.tip_strain_jacobian()[:3], cfg.hessian(firm=False), 1.0 / np.sqrt((cfg.h[:, None] * cfg.K).reshape(-1))
                ratio = float(np.linalg.eigvalsh(scale[:, None] * H * scale)[0])
                k = 1.0 / np.linalg.eigvalsh(S @ np.linalg.solve(H, S.T))[-1] if ratio > 0.0 else fast.HELD_BY_WALL
                self.before = cfg
                return SimpleNamespace(u=cfg.u.reshape(-1).copy(), tips=cfg.tips, nodes=cfg.p, energy=cfg.energy(), tip_stiffness=float(k),
                                       alignment=float(ms.mb.conf.alignment(cfg.magnets[0])), ratios=np.array([ratio, ratio]),
                                       wall_force=float(cfg.pushed_by.sum()))
        raise RuntimeError("the beam has no stable shape")

    def move(self, z_new, now) -> None:
        z_old, jump = self.z, 0.0
        for part in range(self.sub_steps):
            z = z_old + (part + 1) / self.sub_steps * (z_new - z_old)
            self.groin.push(z[6:])
            shape = self._solve(z, self.u)
            moved = np.linalg.norm(shape.tips[0] - self.shape.tips[0])
            jump = max(jump, moved if moved > 2 * ms.SNAP_M else 0.0)
            self.shape, self.u = shape, shape.u
        self.z = np.array(z_new)
        if jump:
            self.snaps.append({"step": now, "jump_mm": 1e3 * float(jump)})

    @property
    def tip(self):
        return self.shape.tips[0]


# ---------------------------------------------------------------------------
# The estimator
# ---------------------------------------------------------------------------
PARAMETERS = ("ln stiffness, inner", "ln stiffness, outer", "turn sideways", "turn up", "shift sideways", "shift up", "length, inner", "length, outer")
PRIOR = np.array([0.25, 0.25, 0.06, 0.06, 1.5e-3, 1.5e-3, 2e-3, 2e-3])          # what is not known beforehand: 1 sigma (-, -, rad, rad, m, ...)
FEED_LOSS, FEED_MEMORY_M = 0.15, 0.010                   # the lengths are also uncertain by this part of the net feed, and change within this feed
WINDOW, SPACING = 13, 8                                  # samples that the fit uses, and steps between them
LOST = np.full(3, 0.01)                                  # m, what counts as the tip error where a set of parameters has no stable shape


@dataclass
class Sample:
    z: np.ndarray
    tip: np.ndarray
    u: np.ndarray                                        # strains, to start the solver from
    fed: np.ndarray                                      # distance fed up to here, back and forth
    pushed: np.ndarray                                   # net feed since the start
    feed: np.ndarray                                     # estimate: how much longer the two catheters are than commanded


@dataclass
class Estimator:
    """What the controller learns from the measured tip. `base`: the model it starts with. `physical`: the eight parameters; `offset`: d;
    `slope`: dJ."""
    base: fast.Model
    physical: bool = True
    offset: bool = True
    slope: bool = True
    noise_m: float = 1e-4                                # least tip error that the fit puts down to anything but the parameters
    x: np.ndarray = field(default_factory=lambda: np.zeros(8))
    C: np.ndarray = field(default_factory=lambda: np.diag(PRIOR**2))        # covariance of x
    samples: list = field(default_factory=list)
    first: np.ndarray | None = None                      # lengths at the start
    steps: int = 0
    dJ: np.ndarray = field(default_factory=lambda: np.zeros((3, 8)))           # per STEP_LIMIT
    PJ: np.ndarray = field(default_factory=lambda: (3e-4) ** 2 * np.eye(8))
    last: tuple | None = None
    log: list = field(default_factory=list)

    def belief(self, x) -> ms.Belief:
        model = fast.Model.nominal(SCENE.p0, SCENE.q0, np.exp(x[:2]))
        model.share_walls(self.base)
        p0, R = turned_start(x[2:4], x[4:6])
        model.set(p0=p0, R0=R)
        return ms.Belief(model, feed=x[6:8].copy())

    def predict(self, x, z, u):
        belief = self.belief(x)
        T, m, _, _ = magnet(z[:6])
        return fast.solve(belief.model, ms.theta_of(z, T[:3, 3], m, belief), u, ratios=False, max_iter=ms.MOST_ITERATIONS)

    @staticmethod
    def slopes_of(shape, x) -> np.ndarray:
        """How the tip of a shape that `predict` found for x changes with the eight parameters (3, 8)."""
        axes, D = np.array([np.cross(FORWARD, LATERAL), np.cross(FORWARD, UP)]), shape.d_beam
        S = an.skew(x[2:4] @ axes)                                         # turning on from an angle: the left Jacobian, to second order
        turns = (np.eye(3) + S / 2.0 + S @ S / 6.0) @ axes.T
        return np.column_stack([D[:, :2], D[:, 2:5] @ turns, D[:, 5:] @ np.array([LATERAL, UP]).T, shape.d_tips[0, :, 6:]])

    def _remember(self, z, tip, u) -> None:
        """The present sample takes the place of the last one until that is SPACING steps old."""
        self.first = z[6:].copy() if self.first is None else self.first
        fed = np.zeros(2) if self.last is None else self.samples[-1].fed + np.abs(z[6:] - self.last[0][6:])
        feed = self.x[6:].copy()
        if self.steps % SPACING != 1 % SPACING and len(self.samples) > 1:
            self.samples.pop()
        self.samples = [*self.samples, Sample(z.copy(), tip.copy(), u, fed, z[6:] - self.first, feed)][-WINDOW:]

    def _compare(self, v) -> list:
        """The shape at every sample for parameters v = [6 constant ones, 2 lengths per sample], or None, and what is left of the tip."""
        out = []
        for i, s in enumerate(self.samples):
            shape = self.predict(np.r_[v[:6], v[6 + 2 * i:8 + 2 * i]], s.z, s.u)
            out.append((shape, LOST if shape is None else s.tip - shape.tips[0]))
        return out

    def _fit(self) -> None:
        """One Gauss-Newton step towards the parameters, and the two lengths at each sample, that fit the measured tips best, each parameter
        weighed against what was assumed beforehand. The worse the fit, the less the tips count: a wall or friction that the model does
        not know must not pass for a stiffer or longer catheter."""
        n = len(self.samples)
        v = np.r_[self.x[:6], np.ravel([s.feed for s in self.samples])]
        prior = np.diag(np.r_[PRIOR[:6] ** -2.0, np.zeros(2 * n)])         # the prior is v' prior v
        for i, s in enumerate(self.samples):                               # slack changes the lengths with every reversal, but stays bounded
            here, last = np.arange(6 + 2 * i, 8 + 2 * i), np.arange(4 + 2 * i, 6 + 2 * i)
            keep = np.exp(-(s.fed - self.samples[i - 1].fed) / FEED_MEMORY_M) if i else np.zeros(2)
            weight = 1.0 / ((PRIOR[6:] ** 2 + (FEED_LOSS * s.pushed) ** 2) * (1.0 - keep**2) + 1e-10)
            prior[here, here] += weight
            if i:
                prior[last, last] += keep**2 * weight
                prior[here, last] -= keep * weight
                prior[last, here] -= keep * weight
        now = self._compare(v)
        noise2 = max(self.noise_m**2, np.mean([miss @ miss for _, miss in now]) / 3.0)
        worth = lambda v, found: v @ prior @ v + sum(miss @ miss for _, miss in found) / noise2
        A, b = prior.copy(), -prior @ v
        for i, (s, (shape, miss)) in enumerate(zip(self.samples, now)):
            if shape is None:
                continue
            where = np.r_[0:6, 6 + 2 * i, 7 + 2 * i]
            s.u, H = shape.u, self.slopes_of(shape, v[where])
            A[np.ix_(where, where)] += H.T @ H / noise2
            b[where] += H.T @ miss / noise2
        C = np.linalg.inv(A)
        step = C @ b
        step *= min(1.0, 1.0 / max(np.abs(step / np.r_[PRIOR[:6], np.tile(PRIOR[6:], n)]).max(), 1e-12))        # at most one sigma at a time
        for fraction in (1.0, 0.5, 0.2):                                   # never across a snap, only to a better fit
            found = self._compare(v + fraction * step)
            if worth(v + fraction * step, found) < worth(v, now):
                v = v + fraction * step
                for i, (s, (shape, _)) in enumerate(zip(self.samples, found)):
                    s.feed, s.u = v[6 + 2 * i:8 + 2 * i], s.u if shape is None else shape.u
                break
        now = np.r_[0:6, len(v) - 2, len(v) - 1]
        self.x, self.C = v[now], C[np.ix_(now, now)]

    def _slopes(self, z, tip, shape) -> None:
        """Kalman filter for dJ, from how the tip error changed over the last move."""
        step, then = (z - self.last[0]) / STEP_LIMIT, self.predict(self.x, self.last[0], shape)
        if then is None or np.linalg.norm(step) < 1e-3:
            return
        surprise = (tip - self.last[1]) - (shape.tips[0] - then.tips[0]) - self.dJ @ step
        gain = self.PJ @ step / (step @ self.PJ @ step + (5e-5) ** 2)
        self.dJ = self.dJ + np.outer(surprise, gain)
        self.PJ = self.PJ - np.outer(gain, step @ self.PJ) + (1.5e-5) ** 2 * np.eye(8)

    def update(self, z, tip, u) -> np.ndarray:
        """Takes in a measured tip and sets `ms.BELIEF`. Returns the strains of the model at the present state."""
        if self.physical:
            self._remember(z, tip, u)
            for _ in range(3 if self.steps < SPACING else 1):
                self._fit()
            u = self.samples[-1].u
        belief = self.belief(self.x)
        shape = self.predict(self.x, z, u) or self.recover(belief, z, u)
        belief.at = z.copy()
        if shape is None:                                                  # keep what is left of the last step
            belief.offset, belief.slope = ms.BELIEF.offset, ms.BELIEF.slope
        else:
            u = shape.u
            if self.slope and self.last is not None:
                self._slopes(z, tip, shape)
                belief.slope = self.dJ / STEP_LIMIT
            if self.offset:
                belief.offset = tip - shape.tips[0]
        belief.softer = float(np.exp(ms.CAUTION * np.sqrt(self.C[0, 0])))
        belief.closer = float(ms.CAUTION * np.sqrt(self.C[6, 6] + self.C[7, 7] - 2.0 * self.C[6, 7]))
        ms.BELIEF = belief
        self.last, self.steps = (z.copy(), tip.copy()), self.steps + 1
        self.log.append({"x": self.x.tolist(), "sigma": np.sqrt(np.diag(self.C)).tolist(), "offset_mm": (1e3 * belief.offset).tolist(),
                         "softer": belief.softer, "closer_mm": 1e3 * belief.closer})
        return u

    @staticmethod
    def recover(belief, z, u) -> fast.Shape | None:
        """The present shape when the quick solve has failed: with more iterations, and then from a straight beam."""
        T, m, _, _ = magnet(z[:6])
        tries = (fast.solve(belief.model, ms.theta_of(z, T[:3, 3], m, belief), start, max_iter=400) for start in (u, np.zeros_like(u)))
        return next((s for s in tries if s is not None), None)


NOISE_MM = 0.05                                          # of the measured tip along each axis, 1 sigma
ADAPTATIONS = {                                          # what each controller learns
    "none": None,
    "offset": dict(physical=False, offset=True, slope=False),
    "offset + dJ": dict(physical=False, offset=True, slope=True),
    "parameters + offset": dict(physical=True, offset=True, slope=False),
    "all": dict(physical=True, offset=True, slope=True),
}


def assumed(path, wall_mm=None) -> fast.Model:
    """The model that the controller starts with. `wall_mm`: radius of the vessel on the image; None: it does not know the vessel."""
    model = fast.Model.nominal(SCENE.p0, SCENE.q0)
    if wall_mm is not None:
        model.set_walls(to_world(vessel(path)), 1e-3 * wall_mm)
    return model


def in_vessel(plans, path, wall_mm, z0, u0, task) -> list[ms.Branch]:
    """Plans moved into a vessel that is a little narrower than the one they were made in: the plans that stay within the limits and on the
    path. A vessel that closes at once throws a plan off; one that closes in steps does not."""
    ms.BELIEF, moved = ms.Belief(assumed(path, wall_mm)), []
    start = believed(z0, u0)
    for plan in plans if start is not None else []:
        inside = ms.followed(plan, z0, start.u)
        if inside.stages:
            inside = ms.settle(inside, 0, z0, start.u, np.zeros(8), task, 160)
            inside.name = plan.name
            if ms.usable(inside) and inside.parts["tracking"] < 0.5:
                moved.append(inside)
    ms.BELIEF = ms.Belief(paths.MODEL)
    return ms.distinct(moved)


def believed(z, u) -> fast.Shape | None:
    """The shape that the controller takes the beam to have."""
    T, m, _, _ = magnet(z[:6])
    return fast.solve(ms.BELIEF.model, ms.theta_of(z, T[:3, 3], m), u)


def simulate(name, truth: Truth, path, task, z0, u0, plans, base: fast.Model, routes=None, values=None, seed=0, noise_mm=NOISE_MM) -> dict:
    """The multi-solution MPC on a beam that differs from its model `base`, with one of ADAPTATIONS. `plans` are those made with `base`, as a rule
    only one; `routes` and `values` as for ms.NonlinearController."""
    ms.BELIEF = ms.Belief(base)
    ms.fold()                                                              # takes 0.15 s, once: not in the robot's time
    beam, rng = RealBeam(z0, u0, truth, vessel(path)), np.random.default_rng(seed)
    estimator = None if ADAPTATIONS[name] is None else Estimator(base, **ADAPTATIONS[name])
    controller = ms.NonlinearController(task, z0, u0, [copy.copy(p) for p in plans], routes, values, adapt=estimator is not None)
    belief = {"k": [], "stiffness_ratio": [], "measured_tip": []}

    def observe(now, beam, u):
        tip = beam.tip + 1e-3 * noise_mm * rng.normal(size=3)
        u = controller.u if estimator is None else estimator.update(beam.z, tip, controller.u)
        shape = believed(beam.z, u)
        u = u if shape is None else shape.u
        belief["k"].append(shape and shape.tip_stiffness)
        belief["stiffness_ratio"].append(shape and float(shape.ratios[0]))
        belief["measured_tip"].append(tip)
        return u

    log = ms.simulate(controller, task, beam, observe)
    ms.BELIEF = ms.Belief(paths.MODEL)
    return {**log, "belief": belief, "estimates": estimator.log if estimator else [], "truth": truth.__dict__}


AHEAD = (1, 2, 4, 8, 16, 32, 48)                         # steps


def replay(name, log, truth: Truth, path, base: fast.Model, z0, u0, others) -> dict:
    """What one of ADAPTATIONS would have learnt from a run that another one controlled, so that all are judged on the same motion. The error
    of the tip predicted 1 to 48 steps ahead, for the joint motions that followed; and the error of the tip and of the stability at other poses,
    where the robot has never been: `others` holds (name, joints and lengths, strains) for each."""
    ms.BELIEF = ms.Belief(base)
    estimator = None if ADAPTATIONS[name] is None else Estimator(base, **ADAPTATIONS[name])
    Z, tips, measured = np.array(log["z"]), to_world(1e-3 * np.array(log["tip_mm"])), np.array(log["belief"]["measured_tip"])
    u, ahead, elsewhere, groin = u0, [], [], Groin(truth, Z[0, 6:])
    for now in range(log["path_steps"]):
        groin.push(Z[now, 6:])
        if estimator is not None:
            u = estimator.update(Z[now], measured[now], u)
        else:
            shape = believed(Z[now], u)
            u = u if shape is None else shape.u
        if now % 8 == 0 and now:
            errors, start = [], u
            for later in range(1, max(AHEAD) + 1):
                shape = believed(Z[now + later], start) if now + later < len(Z) else None
                start = start if shape is None else shape.u
                if later in AHEAD:
                    errors.append(None if shape is None else 1e3 * float(np.linalg.norm(shape.tips[0] + ms.BELIEF.correction(Z[now + later])[0] - tips[now + later])))
            ahead.append({"step": now, "error_mm": errors})
        for other, z, start in others if now % 32 == 0 and now else ():
            shape, there = believed(z, start), copy.deepcopy(groin)
            there.push(z[6:])
            try:
                real = RealBeam(z, start, truth, vessel(path), groin=there).shape
            except RuntimeError:
                continue
            if shape is not None:
                off = shape.tips[0] + ms.BELIEF.correction(z)[0] - real.tips[0]
                elsewhere.append({"step": now, "name": other, "tip_error_mm": 1e3 * float(np.linalg.norm(off)),
                                  "k": [shape.tip_stiffness, real.tip_stiffness], "stiffness_ratio": [float(shape.ratios[0]), float(real.ratios[0])]})
    ms.BELIEF = ms.Belief(paths.MODEL)
    return {"ahead": ahead, "elsewhere": elsewhere}
