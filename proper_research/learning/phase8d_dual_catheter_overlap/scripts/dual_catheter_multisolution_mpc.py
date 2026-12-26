"""An MPC that follows any 3D tip path and first chooses, among all solutions for the magnet, the best one; and simpler controllers.

The multi-solution MPC
    1. looks up, before it starts, the best route to every kind of final pose (which side of the head, attracting or repelling) in the pose map of
       the path (dual_catheter_paths.py), and turns the cheapest one into a plan: joint motions to the end of the path, improved by SQP. If that
       fails, it takes the next one;
    2. also makes the plan of the one-start MPC (below), and takes the cheaper of the two. If neither keeps both the limits and the path, because the
       tip leaves too early for the magnet, the tip waits at its start, as briefly as possible;
    3. tries to regrasp the tip where that can be cheaper still: while the tip waits at its start, the robot lets go of it and takes hold again in the
       pose from which the cheapest of all routes leads on. It can let go at the head: where the two rings are about 5.5 mm apart, their opposite
       moments cancel, and the magnet turns without moving the tip;
    4. at every step applies the first motion of the plan and improves it again from where the robot now is.
It can also keep the plans of several routes, bring them up to date while it moves, and repeat the look-up, so that it can still change its mind
(`first_plans`, and `NonlinearController` with `routes`). dual_catheter_route_search.py shows that this brings nothing.
The objective is that of dual_catheter_multibranch_mpc.py: tracking + effort + smoothness + stability 0.002 (ln k)^2, with k the
tip stiffness in N/m, and limits on speed, joints, distance to the head, table, insertion point and stiffness ratio. Two things differ,
because a real beam can be several mm away from its path: a tip error beyond 0.5 mm counts in proportion and not with its square, and no tip
error is worth breaking a limit of the robot. As a last check, `allowed` bends or cuts every command that would break one all the same.

The controllers it is compared with see the same beam, limits and path, and start in the same pose:
    inverse Jacobian    one step ahead: the least motion that puts the tip on the next point of the path, as a QP;
    linear MPC          15 steps ahead, with the beam linearised at the current state;
    stable linear MPC   the same with the stability term and the limit on the stiffness ratio;
    one-start MPC       the full nonlinear MPC with the same objective and horizon as the multi-solution MPC, but without the map: its
                        only plan is the better of two local ones, from a robot that stands still and from the stable linear MPC.

`BELIEF` is what a controller takes the beam to be. dual_catheter_adaptive.py changes it while the controller runs.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import io
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

import dual_catheter_analytic as an
import dual_catheter_fast as fast
with contextlib.redirect_stdout(io.StringIO()):
    import dual_catheter_multibranch_mpc as mb
import dual_catheter_paths as paths
from dual_catheter_head_map import AXES, HEAD, SCENE, STABILITY_WEIGHT, to_local, to_world
from dual_catheter_multibranch_mpc import STEP_LIMIT, TWIST_LIMIT, Z_MAX, Z_MIN, Task, mpc
from dual_catheter_paths import HOLD, LOWEST_M, MIN_RATIO, TOOL_POINTS_M, TipPath
from instrument_spec_dual import CLOSEST_TIPS_M

DH, TOOL = fast.arm_parameters()
DIPOLE_AXIS = mb._DIPOLE_AXIS
CENTRE, SEMI_AXES = np.array(HEAD.centre), np.array(HEAD.semi_axes)
ALONG_TOOL = np.r_[0.0, TOOL_POINTS_M]
MM5 = mb.MM5                                             # distances to a limit are counted in units of 5 mm,
RATIO_UNIT = 0.01                                        # and in units of this for the stiffness ratio
LIMIT_PRICES = (1.0, 10.0, 100.0, 1000.0)                # cost of breaking a limit of the robot, per unit and stage (speeds: unit = the limit per
KEPT = 0.05                                              # step). The lowest price is used at which a plan breaks them by less than this in all
RATIO_PRICE = 1.0                                        # the same for the stiffness ratio
PUSH_UNIT = 5e-4                                         # N, and for the push of the vessel walls, all added up, where that is limited
KNEE_M = 5e-4                                            # up to here the tip error counts with its square, beyond in proportion. Not at the lowest
                                                         # price when a plan is made: a rough first guess has large errors, and they have to pull

LINEAR_HORIZON = 15
BRANCHES = 4                                             # solutions kept alive at most
REFRESH, RECHECK = 4, 16                                 # steps between updates of the other branches, and between look-ups in the map
BACKGROUND = 10                                          # steps after which a branch from a look-up is ready: it takes about 1 s to compute
SWITCH_GAIN = 0.02                                       # change solution only for a cost at least this fraction lower
DROP = 2.0                                               # forget a branch that costs this many times the best one
CAUTION = 1.0                                            # the limit on the stiffness ratio also holds for a beam this many standard deviations worse
FOLD_TILT = 100.0                                        # 1/m, see `worst_ratios`
HOPELESS = 4.0                                           # stop improving a first guess that still costs this many times the best plan
MOST_ITERATIONS = 50                                     # of the beam solver at one stage; it needs 3-10 unless there is no stable shape near
SUB_STEPS = 5                                            # the beam is followed through this many steps between two control steps
SNAP_M = 0.001                                           # tip motion within a sub-step of a sub-step that counts as a snap
SETTLED = 16                                             # steps until the tip has to be on its path: a real beam does not start where its model says


# ---------------------------------------------------------------------------
# What the controller takes the beam to be
# ---------------------------------------------------------------------------
@dataclass
class Belief:
    model: fast.Model
    feed: np.ndarray = field(default_factory=lambda: np.zeros(2))         # inserted lengths beyond the commanded ones, m
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))       # tip error that the model does not explain, m
    slope: np.ndarray = field(default_factory=lambda: np.zeros((3, 8)))   # and how it changes with z around `at`
    at: np.ndarray = field(default_factory=lambda: np.zeros(8))
    reach: float = 1.5                                   # it fades over this many step limits away from `at`
    softer: float = 1.0                                  # the inner catheter may be softer by this factor,
    closer: float = 0.0                                  # and the two tips nearer to each other by this (m), than the model says

    def correction(self, z) -> tuple[np.ndarray, np.ndarray]:
        """What to add to the tip at z, and to its Jacobian."""
        away = (z - self.at) / STEP_LIMIT / self.reach
        weight, shift = np.exp(-0.5 * away @ away), self.slope @ (z - self.at)
        return self.offset + weight * shift, weight * (self.slope - np.outer(shift, away / STEP_LIMIT / self.reach))


BELIEF = Belief(paths.MODEL)
MARGINS = 4 + len(ALONG_TOOL) + 2                        # of a stage: insertion point, tips apart, 2 stiffness ratios, tool to head, table, push of the walls
IS_RATIO = np.isin(np.arange(MARGINS), (2, 3))
OF_ROBOT = ~np.isin(np.arange(MARGINS), (2, 3, MARGINS - 1))               # the others are limits of the beam, which cost RATIO_PRICE


# ---------------------------------------------------------------------------
# One stage of a plan, compiled. These take the place of the functions of the same name in dual_catheter_multibranch_mpc.
# ---------------------------------------------------------------------------
@dataclass
class Stage(mb.Stage):
    arm_slope: np.ndarray = None
    dipole: np.ndarray = None
    normals: np.ndarray = None

    @property
    def start(self) -> fast.Shape:                       # with its slopes, which predict the shape at the next pose
        return self.cfg


def magnet(q) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pose (4, 4), dipole moment, axis of the tool, and arm Jacobian."""
    T, axis, J = fast.arm(DH, TOOL, q)
    return T, SCENE.moment * T[:3, :3] @ DIPOLE_AXIS, axis, J


def theta_of(z, r, m, belief=None) -> np.ndarray:
    return np.r_[r, m, z[6:] + (belief or BELIEF).feed]


@lru_cache(maxsize=1)
def fold() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """What the push between the two tip magnets takes off the stiffness ratio of a straight beam that nothing else acts on: distances between
    the tips (m), the part taken there, its slope, and the distance where it is largest. At 1 the tube between the tips folds, and more does
    not count. The part depends on nothing but this distance and the stiffness of the inner catheter, and goes with 1 / that."""
    def taken(apart):
        beam = an.Configuration(np.zeros(3 * an.N_SEG), 0.1, 0.1 - apart, np.zeros(3), np.zeros(3), np.zeros(3), np.eye(3))
        beam.loads = beam.loads[:3]                                        # without the weight
        scale = 1.0 / np.sqrt((beam.h[:, None] * an.K_SEG).reshape(-1))
        return 1.0 - np.linalg.eigvalsh(scale[:, None] * beam.hessian() * scale)[0]
    apart = np.arange(max(CLOSEST_TIPS_M, 5e-5), 12e-3, 5e-5)
    part = np.minimum([taken(gap) for gap in apart], 1.0)
    return apart, part, np.gradient(part, apart), float(apart[part == part.max()][-1])


def worst_ratios(ratios, apart) -> tuple[np.ndarray, float]:
    """The stiffness ratios of a beam that is as much worse than the model as `BELIEF` allows for, when the model has the tips `apart` from
    each other (m), and their slope in that. If the tips are closer together than that, the push between the magnets can be another one all of a
    sudden. A slope would not show it, so it is looked up in `fold`. Closer than where it takes most, it counts as a little worse still, so that a
    plan finds its way out."""
    if BELIEF.softer == 1.0 and BELIEF.closer == 0.0:
        return ratios, 0.0
    gaps, part, slopes, most = fold()
    closest = apart - BELIEF.closer
    here, there = np.interp((apart, max(closest, most)), gaps, part)
    climb, climb_there = np.interp((apart, closest), gaps, slopes, left=0.0, right=0.0)
    if closest < most:
        there, climb_there = there + FOLD_TILT * (most - closest), -FOLD_TILT
    weight = BELIEF.softer * an._K_INNER[1] / BELIEF.model.K_inner[1]
    return 1.0 - BELIEF.softer * (1.0 - ratios) - weight * (there - here), weight * (climb - climb_there)


def robot_margins(r, axis) -> tuple[np.ndarray, np.ndarray]:
    """How far the magnet and its tool stay clear of the insertion point, the head and the table, beyond what is required, in units of 5 mm; and
    the direction away from the head at each point of the tool."""
    points = (r - SCENE.p0 - ALONG_TOOL[:, None] * axis) @ AXES.T
    skin = [fast.head_distance(CENTRE, SEMI_AXES, p) for p in points]
    return np.r_[np.linalg.norm(r - SCENE.p0) - mpc.R_KEEPOUT_M, np.array([d for d, _ in skin]) - HEAD.clearance,
                 points[0, 2] - LOWEST_M] * MM5, np.array([n for _, n in skin]) @ AXES


def robot_slopes(r, axis, normals, J) -> np.ndarray:
    """How `robot_margins` change with the six joint angles."""
    head = [normal @ J[:3] + along * np.cross(normal, axis) @ J[3:] for along, normal in zip(ALONG_TOOL, normals)]
    return np.vstack([(r - SCENE.p0) / np.linalg.norm(r - SCENE.p0) @ J[:3], *head, SCENE.normal @ J[:3]]) * MM5


def solve_stage(job) -> Stage | None:
    """The beam and the distance to every limit; None if the beam has no stable shape there."""
    z, u, head, mode = job
    free = z[6] - z[7] + BELIEF.feed[0] - BELIEF.feed[1]                   # length of the inner catheter beyond the outer one
    if free < 0.5 * mpc.L_GAP_MIN:
        return None
    T, m, axis, J = magnet(z[:6])
    r = T[:3, 3]
    shape = fast.solve(BELIEF.model, theta_of(z, r, m), u, max_iter=MOST_ITERATIONS)
    if shape is None:
        return None
    robot, normals = robot_margins(r, axis)
    robot[:-1] -= mb.LIMIT_MARGIN_M * MM5
    margins = np.r_[robot[0], (free - mpc.L_GAP_MIN) * MM5, (worst_ratios(shape.ratios, free)[0] - MIN_RATIO) / RATIO_UNIT, robot[1:],
                    (MOST_PUSH - shape.wall_force) / PUSH_UNIT]
    log_k = min(0.0, float(np.log(shape.tip_stiffness)))                    # above 1 N/m, which takes a wall, more is not better
    return Stage(z, shape.u, shape, shape.tips[0] + BELIEF.correction(z)[0], log_k, shape.alignment, T, margins, head, mode, arm_slope=J, dipole=m,
                 normals=normals)


def add_slopes(stage: Stage | None, stability=True) -> Stage | None:
    """Without `stability`, the slopes of the tip stiffness and of the stiffness ratios are left at zero."""
    if stage is None or not stage.cfg.add_slopes(tips_only=not stability):
        return None
    s, J, r = stage, stage.arm_slope, stage.pose[:3, 3]
    axis = (s.pose[:3, :3] @ np.linalg.inv(TOOL[:3, :3]))[:, 2]
    rows = an.to_joint_space(np.vstack([s.cfg.d_tips[0], s.cfg.d_log_k, s.cfg.d_ratios, s.cfg.d_wall_force]), J, s.dipole)
    slopes = np.zeros((MARGINS, 8))
    slopes[OF_ROBOT & (np.arange(MARGINS) != 1), :6] = robot_slopes(r, axis, s.normals, J)
    slopes[1, 6:] = MM5, -MM5
    slopes[-1] = -rows[6] / PUSH_UNIT
    slopes[2:4] = BELIEF.softer * rows[4:6] / RATIO_UNIT
    slopes[2:4, 6:] += np.array([1.0, -1.0]) * worst_ratios(s.cfg.ratios, s.z[6] - s.z[7] + BELIEF.feed[0] - BELIEF.feed[1])[1] / RATIO_UNIT
    return replace(s, tip_slope=rows[:3] + BELIEF.correction(s.z)[1], log_k_slope=rows[3] * (s.log_k < 0.0), pose_slope=np.hstack([J, np.zeros((6, 2))]),
                   margin_slopes=slopes)


def evaluate(job) -> Stage | None:
    return add_slopes(solve_stage(job))


PRICE, KNEE = LIMIT_PRICES[0], KNEE_M                    # those in use
MOST_PUSH = 1.0                                          # N, more than the walls ever push: no limit. A study can set a lower one


@dataclass
class Branch(mb.Branch):
    price: float = LIMIT_PRICES[0]                       # to begin with next time
    hard: float = 0.0                                    # tracking cost that was left after the last extra effort


def pull_of(miss) -> np.ndarray:
    """Weight of the squared tip error, for tip errors `miss` (n, 3): 1 up to the knee, and smaller beyond, so that the cost grows in proportion."""
    return np.minimum(1.0, KNEE / np.maximum(np.linalg.norm(miss, axis=1), 1e-12))


def cost_of(stages, times, now, z0, v_prev, task) -> tuple[float, dict]:
    if any(s is None for s in stages):
        return np.inf, {}
    dt = np.diff(np.r_[now, times]).astype(float)
    weight = dt + mb.END_WEIGHT * (np.arange(len(dt)) == len(dt) - 1)
    v = np.diff(np.array([z0] + [s.z for s in stages]), axis=0) / dt[:, None]
    miss = np.linalg.norm(np.array([s.tip for s in stages]) - task.reference(times), axis=1)
    small = np.minimum(miss, KNEE)
    broken = np.maximum(-np.array([s.margins for s in stages]), 0.0).sum(axis=0)
    robot = float(broken[OF_ROBOT].sum() + np.maximum(np.abs(mb.magnet_moves(stages, z0)) - dt[:, None], 0.0).sum())
    parts = {"tracking": mpc.W_TRACK_INNER * weight @ (small * (2.0 * miss - small)),
             "stability": STABILITY_WEIGHT * weight @ np.array([s.log_k**2 for s in stages]),
             "effort": mpc.W_INPUT * dt @ np.sum(v**2, axis=1),
             "smoothness": mpc.W_RATE * np.sum(np.diff(np.vstack([v_prev, v]), axis=0) ** 2),
             "limits": RATIO_PRICE * broken[~OF_ROBOT].sum() + PRICE * robot}
    return float(sum(parts.values())), {**{k: float(x) for k, x in parts.items()}, "broken": float(broken[IS_RATIO].sum()) + robot, "robot": robot}


def qp_step(stages, times, now, z0, v_prev, task, trust, tried=None):
    """As in dual_catheter_multibranch_mpc, with the prices of the limits and the weight of large tip errors that `cost_of` has."""
    M, n, prices = len(stages), mpc.NZ, np.where(OF_ROBOT, PRICE, RATIO_PRICE)
    dt = np.diff(np.r_[now, times]).astype(float)
    weight = dt + mb.END_WEIGHT * (np.arange(M) == M - 1)
    Z, tips = np.array([s.z for s in stages]), np.array([s.tip for s in stages])
    v = np.diff(np.vstack([z0, Z]), axis=0) / dt[:, None]
    back = sp.diags([np.ones(M), -np.ones(M - 1)], [0, -1])
    at_stage = lambda rows, stage: sp.csr_matrix(                          # rows of 8 numbers, put in the columns of their stage
        (rows.ravel(), (n * stage[:, None] + np.arange(n)).ravel(), n * np.arange(len(rows) + 1)), shape=(len(rows), M * n))
    V = sp.kron(sp.diags(1.0 / dt) @ back, sp.diags(STEP_LIMIT))           # speeds from the scaled changes
    A = sp.kron(back, sp.eye(n)) @ V                                       # and changes of speed
    effort = mpc.W_INPUT * V.T @ sp.diags(np.repeat(dt, n))
    q = effort @ v.reshape(-1) + mpc.W_RATE * A.T @ (v - np.vstack([v_prev, v[:-1]])).reshape(-1)
    miss = tips - task.reference(times)
    pull, blocks, rows, low = mpc.W_TRACK_INNER * weight * pull_of(miss), [], [], []
    bent = (lambda value, slope, j: 0.0) if tried is None else (
        lambda value, slope, j: getattr(tried[1][j], value) - getattr(stages[j], value) - getattr(stages[j], slope) @ tried[0][j])
    for j, s in enumerate(stages):
        J, g = s.tip_slope * STEP_LIMIT, s.log_k_slope * STEP_LIMIT
        if s.curvature is None:
            B = STABILITY_WEIGHT * np.outer(g, g)
        else:
            values, vectors = np.linalg.eigh(s.curvature)
            B = 0.5 * (vectors * np.maximum(values, 0.0)) @ vectors.T
        blocks.append(pull[j] * J.T @ J + weight[j] * B)
        q[j * n:j * n + n] += pull[j] * J.T @ (miss[j] + bent("tip", "tip_slope", j)) + weight[j] * STABILITY_WEIGHT * s.log_k * g
        slopes, margins = s.margin_slopes * STEP_LIMIT, s.margins + bent("margins", "margin_slopes", j)
        near = margins < trust * np.abs(slopes).sum(axis=1)                # the limits this step could break
        rows.append(prices[near, None] * slopes[near])
        low.append(-prices[near] * margins[near])
    P = sp.csr_matrix(effort @ V + mpc.W_RATE * A.T @ A + at_stage(np.concatenate(blocks), np.repeat(np.arange(M), n)))
    P = P + 1e-11 * P.diagonal().max() * sp.eye(M * n)                     # keeps P convex to rounding when a stage is close to a snap
    limit, moved = np.repeat(dt, n), (v / STEP_LIMIT * dt[:, None]).reshape(-1)
    room = lambda bound: ((bound - Z) / STEP_LIMIT).reshape(-1)
    twist = np.concatenate([s.pose_slope * STEP_LIMIT / TWIST_LIMIT[:, None] for s in stages])
    travel = sp.kron(back, sp.eye(6)) @ at_stage(twist, np.repeat(np.arange(M), 6))
    gone, far, near = mb.magnet_moves(stages, z0).reshape(-1), np.repeat(dt, 6), np.concatenate(low)   # the magnet's own speed
    if tried is not None:
        gone = mb.magnet_moves(tried[1], z0).reshape(-1) - travel @ (tried[0] / STEP_LIMIT).reshape(-1)
    hard = sp.vstack([sp.kron(back, sp.eye(n)), sp.eye(M * n)])
    soft = sp.vstack([PRICE * travel, at_stage(np.concatenate(rows), np.repeat(np.arange(M), [len(r) for r in rows]))]).tocsr()
    floor, ceiling = np.r_[PRICE * (-far - gone), near], np.r_[PRICE * (far - gone), np.full(len(near), np.inf)]
    x = mb.solve_qp(2.0 * P, 2.0 * q, sp.vstack([hard, soft]), np.r_[-limit - moved, np.maximum(-trust, room(Z_MIN)), floor],
                    np.r_[limit - moved, np.minimum(trust, room(Z_MAX)), ceiling], np.r_[np.zeros(2 * M * n), np.ones(len(floor))])
    if x is None:
        return None, 0.0
    broken = lambda rows: np.sum(np.maximum(floor - rows, 0.0) + np.maximum(rows - ceiling, 0.0))
    return x.reshape(M, n) * STEP_LIMIT, float(broken(np.zeros(len(floor))) - broken(soft @ x) - x @ (P @ x) - 2.0 * q @ x)


def learn_curvature(old, new, pull, trusted, _learn=mb.learn_curvature):
    """As in dual_catheter_multibranch_mpc, for a tip error that pulls no harder than at the knee."""
    return _learn(old, new, pull * min(1.0, 2.0 * mpc.W_TRACK_INNER * KNEE / max(np.linalg.norm(pull), 1e-12)), trusted)


mb.solve_stage, mb.add_slopes, mb.evaluate = solve_stage, add_slopes, evaluate
mb.cost_of, mb.qp_step, mb.learn_curvature = cost_of, qp_step, learn_curvature


@contextlib.contextmanager
def priced(price, knee=KNEE_M):
    """Inside, breaking a limit of the robot costs `price` in `cost_of` and `qp_step`."""
    global PRICE, KNEE
    PRICE, KNEE = price, knee
    try:
        yield
    finally:
        PRICE, KNEE = LIMIT_PRICES[0], KNEE_M


def judged(branch: Branch, now, z, v_prev, task) -> Branch:
    """The plan with the cost by which plans are compared: at the lowest price if it keeps the limits of the robot, at the highest if not."""
    branch.cost, branch.parts = cost_of(branch.stages, branch.times, now, z, v_prev, task)
    if branch.parts and branch.parts["robot"] >= KEPT:
        branch.cost += (LIMIT_PRICES[-1] - LIMIT_PRICES[0]) * branch.parts["robot"]
    return branch


def improve(branch: Branch, now, z, v_prev, task, iterations=1, attempts=6) -> Branch:
    """SQP iterations (dual_catheter_multibranch_mpc.improve) at the lowest price that keeps the limits of the robot. The highest one from the start
    would keep them too, but SQP then creeps along them and often ends at a worse plan."""
    first = LIMIT_PRICES.index(branch.price)
    for level in range(first, len(LIMIT_PRICES)):
        with priced(LIMIT_PRICES[level]):
            branch = mb.improve(branch, now, z, v_prev, task, iterations, attempts)
        if not branch.parts or branch.parts["robot"] < KEPT:
            break
    branch.price = LIMIT_PRICES[max(0, level - (level == first))]
    return judged(branch, now, z, v_prev, task)


def joints_near(q, position, dipole, tolerance=1e-8, max_iter=100):
    """As dual_catheter_multibranch_mpc.joints_near, with the compiled arm."""
    p, R = to_world(position), mb.upright(dipole @ AXES)
    for _ in range(max_iter):
        T, _, J = fast.arm(DH, TOOL, q)
        E = R @ T[:3, :3].T
        w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        s = np.linalg.norm(w)
        error = np.r_[p - T[:3, 3], w * (np.arctan2(s, (np.trace(E) - 1) / 2) / s if s > 1e-9 else 1.0)]
        size = np.abs(error).max()
        if size < 1e-9:
            return q
        step = np.linalg.solve(J.T @ J + 1e-4 * np.eye(6), J.T @ error)
        q = q + step * min(1.0, 0.2 / np.abs(step).max())
    return q if size < tolerance else None


mb.joints_near = joints_near


# ---------------------------------------------------------------------------
# From a route on the map to a branch
# ---------------------------------------------------------------------------
def along_route(routes: paths.RouteMap, route, now, z, u, window=9):
    """Joints and lengths at every step from `now` on, with corners rounded off, and the strains to start from."""
    t, i = np.array([a for a, _ in route]), np.array([b for _, b in route])
    q = np.vstack([z[:6], routes.q[i]])
    q[:, 5] = np.unwrap(q[:, 5])
    known, fine = np.r_[now, t], np.arange(now, len(routes.travelled))
    x = np.column_stack([np.interp(fine, known, c) for c in np.column_stack([q, np.r_[z[6], routes.L_inner[i]], np.r_[z[7], routes.L_outer[i]]]).T])
    padded = np.vstack([2 * x[0] - x[window // 2:0:-1], x, np.tile(x[-1], (window // 2, 1))])       # odd about the start, which stays
    x = np.column_stack([np.convolve(c, np.ones(window) / window, "valid") for c in padded.T])
    return x, np.vstack([u, routes.u[i]])[np.argmin(np.abs(fine[:, None] - known[None]), axis=1)]


def make_branch(name, routes, route, now, z, u, v_prev, task, iterations, best=np.inf, other=None) -> Branch | None:
    """A route as a plan, improved by SQP; None if that does not lead to a plan within the limits. `best` as in `settle`, `other` as in
    `usable`."""
    return branch_along(name, *along_route(routes, route, now, z, u), now, z, u, v_prev, task, iterations, best, other)


def branch_along(name, motion, strains, now, z, u, v_prev, task, iterations, best=np.inf, other=None) -> Branch | None:
    """The same for joints and lengths at every step from `now` on, with strains to start from."""
    times = task.stage_times(now)
    pick = np.minimum(times - now, len(motion) - 1)
    if np.any(motion < Z_MIN - 1e-9) or np.any(motion > Z_MAX + 1e-9):
        motion = np.clip(motion, Z_MIN, Z_MAX)
    Z = mb.within_speed(motion[pick], z, np.diff(np.r_[now, times]).astype(float))
    stages = [evaluate((s, strains[j], task.head, None)) for s, j in zip(Z, pick)]
    solved = np.array([s is not None for s in stages])
    if not solved[-1]:
        return None
    branch = settle(Branch(None, times[solved], [s for s in stages if s is not None]), now, z, u, v_prev, task, iterations, best)
    branch.name = name
    return branch if usable(branch, other) else None


def followed(branch: Branch, z, u) -> Branch:
    """The plan with the shapes that the beam takes one after the other when it comes from strains u at z. Between vessel walls the beam can have
    several stable shapes at the same pose. Stages solved on their own can then have one that the beam does not get into on the way."""
    stages = []
    for s in branch.stages:
        parts = max(1, int(np.ceil(np.max(np.abs(s.z - z) / STEP_LIMIT))))
        for part in range(1, parts):
            now = z + part / parts * (s.z - z)
            T, m, _, _ = magnet(now[:6])
            u = fast.solve(BELIEF.model, theta_of(now, T[:3, 3], m), u, ratios=False, max_iter=MOST_ITERATIONS) or u
        stage = evaluate((s.z, u, s.head, None))
        stages.append(stage and replace(stage, curvature=s.curvature))
        z, u = s.z, u if stage is None else stage.start
    return solvable(replace(branch, stages=stages))


def settle(branch: Branch, now, z, u, v_prev, task, iterations, best=np.inf) -> Branch:
    """SQP until 8 iterations gain less than 0.2 %, with stages added on the way wherever they are needed; or until it is clear that the
    plan will not come near one that costs `best`. If it then breaks a limit of the robot, once more at the next higher price."""
    for price in LIMIT_PRICES:
        branch.cost, fill = np.inf, 3
        with priced(price, np.inf if price == LIMIT_PRICES[0] else KNEE_M):
            for n in range(max(1, iterations // 8)):
                before = branch.cost
                branch = mb.improve(mb.add_stages(branch, task), now, z, v_prev, task, 8)
                if BELIEF.model.wall and np.isfinite(branch.cost):
                    planned, branch = branch.cost, followed(branch, z, u)
                    branch.cost, branch.parts = cost_of(branch.stages, branch.times, now, z, v_prev, task) if branch.stages else (np.inf, {})
                    if planned * 1.02 < branch.cost < np.inf:              # the beam gets into other shapes than planned: go on from those
                        continue
                if n and branch.cost > HOPELESS * best:
                    break
                if not branch.cost < 0.998 * before:
                    fill -= 1                                              # the last iterations can have opened a gap: fill it before the end
                    if not (fill and np.isfinite(branch.cost) and mb.wide_gaps(branch).any()):
                        break
        if not np.isfinite(branch.cost) or branch.parts["robot"] < KEPT or branch.cost > HOPELESS * best:
            break
    if np.isfinite(branch.cost):
        branch = judged(branch, now, z, v_prev, task)
        if mb.wide_gaps(branch).any():                                     # something in between that was never solved
            branch.cost = np.inf
    return branch


def usable(branch: Branch, other: Branch | None = None) -> bool:
    """Whether a plan keeps the limits, or at least breaks them no more than `other`: if the robot is already beyond one, all plans are."""
    most = max(KEPT, 1.02 * other.parts.get("broken", 0.0)) if other is not None and np.isfinite(other.cost) else KEPT
    return bool(np.isfinite(branch.cost)) and branch.parts.get("broken", 1.0) < most


def follows(branch: Branch, task) -> bool:
    """Whether a plan also keeps the tip on its path, up to the knee of the cost. A plan can keep all limits by letting the tip go."""
    return usable(branch) and np.linalg.norm(np.array([s.tip for s in branch.stages]) - task.reference(branch.times), axis=1).max() < KNEE_M


def same_solution(a: Branch, b: Branch) -> bool:
    x, y = a.stages[-1], b.stages[-1]
    turn = x.dipole @ y.dipole / (np.linalg.norm(x.dipole) * np.linalg.norm(y.dipole))
    return bool(np.linalg.norm(x.pose[:3, 3] - y.pose[:3, 3]) < 0.020 and turn > np.cos(np.radians(20)))


def distinct(branches: list[Branch]) -> list[Branch]:
    """The cheapest branches that are different solutions."""
    kept = []
    for b in sorted((b for b in branches if b is not None), key=lambda b: b.cost):
        if len(kept) < BRANCHES and b.cost <= DROP * (kept[0].cost if kept else np.inf) and not any(same_solution(b, k) for k in kept):
            kept.append(b)
    return kept


def look_up(routes, values, now, z, alignment) -> dict:
    """Kind of final pose -> (cost on the map, route) from where the robot is now, cheapest first."""
    T, m, _, _ = magnet(z[:6])
    found = {kind: routes.route(V, now, z[:6], to_local(T[:3, 3]), AXES @ m / np.linalg.norm(m), z[7], alignment) for kind, V in values.items()}
    return dict(sorted(((k, r) for k, r in found.items() if r is not None), key=lambda item: item[1][0]))


# ---------------------------------------------------------------------------
# Controllers. Each is made once per run and then asked for the next motion at every step.
# ---------------------------------------------------------------------------
class LinearController:
    """Takes the beam to be straight around the current state: the tip moves by J dz over the whole horizon."""

    def __init__(self, task: Task, horizon: int, smooth: bool, stable: bool):
        self.task, self.horizon, self.smooth, self.stable = task, horizon, smooth, stable
        self.v_prev, self.u = np.zeros(8), None

    def step(self, now, z, u) -> np.ndarray:
        stage = solve_stage((z, u, self.task.head, None))
        stage = (add_slopes(stage) if self.stable else None) or add_slopes(stage, stability=False)
        if stage is None:                                                  # the model has no stable shape here: stand still
            self.v_prev = np.zeros(8)
            return self.v_prev
        self.u = stage.u
        goals, N, n = self.task.reference(now + 1 + np.arange(self.horizon)), self.horizon, 8
        back = sp.diags([np.ones(N), -np.ones(N - 1)], [0, -1]) if N > 1 else sp.eye(1)
        V = sp.kron(back, sp.diags(STEP_LIMIT)).tocsr()                    # speeds, for z changes in units of STEP_LIMIT
        J, W = stage.tip_slope * STEP_LIMIT, mpc.W_TRACK_INNER * pull_of(stage.tip - goals)
        P = sp.kron(sp.diags(W), J.T @ J) + mpc.W_INPUT * V.T @ V
        q = (W[:, None] * (stage.tip - goals) @ J).reshape(-1)
        if self.smooth:
            A = sp.kron(back, sp.eye(n)) @ V
            first = np.r_[-self.v_prev, np.zeros((N - 1) * n)]
            P, q = P + mpc.W_RATE * A.T @ A, q + mpc.W_RATE * A.T @ first
        keep = np.arange(len(stage.margins)) != 1
        if self.stable:
            g = stage.log_k_slope * STEP_LIMIT
            P, q = P + sp.kron(sp.eye(N), STABILITY_WEIGHT * np.outer(g, g)), q + np.tile(STABILITY_WEIGHT * stage.log_k * g, N)
        else:
            keep[2:4] = False                                              # it does not know the stiffness ratio
        prices = np.where(OF_ROBOT, LIMIT_PRICES[-1], RATIO_PRICE)[keep]
        slopes, margins = prices[:, None] * stage.margin_slopes[keep] * STEP_LIMIT, prices * stage.margins[keep]
        hard = sp.vstack([sp.kron(back, sp.eye(n)), sp.eye(N * n), sp.kron(sp.eye(N), sp.csr_matrix(stage.margin_slopes[1:2] * STEP_LIMIT))])
        soft = sp.vstack([sp.kron(back, sp.csr_matrix(LIMIT_PRICES[-1] * stage.pose_slope * STEP_LIMIT / TWIST_LIMIT[:, None])),
                          sp.kron(sp.eye(N), sp.csr_matrix(slopes))])
        one, turn, room = np.ones(N * n), np.full(6 * N, LIMIT_PRICES[-1]), lambda bound: np.tile((bound - z) / STEP_LIMIT, N)
        x = mb.solve_qp(sp.csr_matrix(2.0 * P), 2.0 * q, sp.vstack([hard, soft]).tocsr(),
                        np.r_[-one, room(Z_MIN), np.full(N, min(0.0, -stage.margins[1])), -turn, np.tile(-margins, N)],
                        np.r_[one, room(Z_MAX), np.full(N, np.inf), turn, np.full(N * len(margins), np.inf)],
                        np.r_[np.zeros(2 * N * n + N), np.ones(6 * N + N * len(margins))], band=3 * n - 1)
        self.v_prev = np.zeros(8) if x is None else np.clip(x[:8], -1.0, 1.0) * STEP_LIMIT
        return self.v_prev


def solvable(branch: Branch) -> Branch:
    """The plan without the stages where the beam, as it is now taken to be, has no stable shape."""
    kept = [s for s in branch.stages if s is not None]
    if len(kept) == len(branch.stages):
        return branch
    if not kept:
        return replace(branch, stages=[], cost=np.inf)
    solved = np.array([s is not None for s in branch.stages])
    if not solved[-1]:                                                     # the end of the plan has to stay
        solved[-1], kept = True, [*kept, kept[-1]]
    return replace(branch, times=branch.times[solved], stages=kept)


LOCAL = "local plan"


def rollout(now, z, u, v_prev, task) -> Branch | None:
    """What the stable linear MPC does from here to the end, on the model itself, as a plan."""
    local, times, motion = LinearController(task, LINEAR_HORIZON, smooth=True, stable=True), task.stage_times(now), {}
    local.v_prev, local.u = v_prev, u
    for t in range(now, times[-1]):
        z = np.clip(z + local.step(t, z, local.u), Z_MIN, Z_MAX)
        motion[t + 1] = z, local.u
    stages = [evaluate((*motion[t], task.head, None)) for t in times]
    solved = np.array([s is not None for s in stages])
    return Branch(None, times[solved], [s for s in stages if s is not None]) if solved[-1] else None


class NonlinearController:
    """The MPC that follows and improves the cheapest of its plans; with `routes`, it also keeps the others up to date and looks for new ones on the
    map. If no plan is left, the stable linear MPC takes over until a new local plan is ready."""

    def __init__(self, task: Task, z0, u0, plans, routes=None, values=None, adapt=False):
        self.task, self.routes, self.values, self.v_prev, self.u, self.adapt = task, routes, values, np.zeros(8), u0, adapt
        self.events, self.history, self.waiting, self.seconds = [], [], [], {"main": [], "background": []}
        self.branches = list(plans)
        self.active, self.local = self.branches[0], LinearController(task, LINEAR_HORIZON, smooth=True, stable=True)

    def refresh(self, branch, now, z) -> Branch:
        """A plan brought up to date with where the robot is, and with what the beam is now taken to be."""
        branch = solvable(mb.advance(branch, now, self.task)) if now else branch
        Z = np.array([s.z for s in branch.stages])
        dt = np.diff(np.r_[now, branch.times]).astype(float)
        moved = np.abs(np.diff(np.vstack([z, Z]), axis=0)) / STEP_LIMIT > 1.0001 * dt[:, None]
        fixed = mb.within_speed(Z, z, dt) if moved.any() else Z
        if BELIEF.model.wall:
            branch = followed(replace(branch, stages=[replace(s, z=new) for new, s in zip(fixed, branch.stages)]), z, self.u)
        elif moved.any() or self.adapt:
            stages = [evaluate((new, s.start, self.task.head, None)) for new, s in zip(fixed, branch.stages)]
            branch = solvable(replace(branch, stages=[s and replace(s, curvature=old.curvature) for s, old in zip(stages, branch.stages)]))
        return branch

    def improved(self, branch, now, z, iterations=1, attempts=1) -> Branch:
        name = branch.name
        branch = self.refresh(branch, now, z)
        if branch.stages and not (np.isinf(branch.cost) and now):
            branch = improve(branch, now, z, self.v_prev, self.task, iterations, attempts)
            if branch.parts and branch.parts["tracking"] > max(0.05, 1.2 * branch.hard):    # the tip has become harder to hold: try harder
                branch = improve(branch, now, z, self.v_prev, self.task, 3)
                branch.hard = branch.parts.get("tracking", 0.0)
        branch.name = name
        return branch

    def step(self, now, z, u) -> np.ndarray:
        self.u, others, clock = u, [b for b in self.branches if b is not self.active], time.perf_counter()
        self.active = self.improved(self.active, now, z)
        self.seconds["main"].append(time.perf_counter() - clock)
        search, clock = self.routes is not None and now < self.task.path_steps, time.perf_counter()
        fair = search and now % REFRESH == 0                               # costs are compared only when all are up to date
        if fair and (now or self.adapt):
            others = [self.improved(b, now, z, 2, 3) for b in others]
            others = [b for b in others if usable(b, self.active) and b.cost <= DROP * self.active.cost and not same_solution(b, self.active)]
        if search and now and now % RECHECK == 0:
            self.waiting += [(now + BACKGROUND, b) for b in self.new_branches(now, z, u, others)]
        for ready, b in [w for w in self.waiting if w[0] == now]:
            b, fair = self.improved(b, now, z, 4, 6), True
            if usable(b, self.active) and b.cost <= DROP * self.active.cost and not any(same_solution(b, k) for k in [self.active, *others]):
                others.append(b)
        self.waiting = [w for w in self.waiting if w[0] > now]
        self.seconds["background"].append(time.perf_counter() - clock)
        best = min([self.active, *others], key=lambda b: b.cost)
        if best is not self.active and (fair or not np.isfinite(self.active.cost)) and best.cost < (1.0 - SWITCH_GAIN) * self.active.cost:
            self.events.append({"step": now, "from": self.active.name, "to": best.name, "cost": [self.active.cost, best.cost]})
            others, self.active = [b for b in [self.active, *others] if b is not best], best
        self.branches = [self.active, *others]
        if now % RECHECK == 0:
            self.history.append({"step": now, "branches": [summary(b) for b in self.branches]})
        if np.isfinite(self.active.cost):
            self.v_prev = np.clip((self.active.stages[0].z - z) / (self.active.times[0] - now), -STEP_LIMIT, STEP_LIMIT)
            return self.v_prev
        if not self.waiting:
            self.events.append({"step": now, "from": self.active.name, "to": "stable linear MPC", "cost": [None, None]})
            branch = rollout(now, z, u, self.v_prev, self.task)
            if branch is not None:
                branch = settle(branch, now, z, u, self.v_prev, self.task, 16)
                branch.name = LOCAL
                self.waiting.append((now + BACKGROUND, branch))
        self.local.v_prev = self.v_prev
        self.v_prev = self.local.step(now, z, u)
        return self.v_prev

    def new_branches(self, now, z, u, others) -> list[Branch]:
        found, new = look_up(self.routes, self.values, now, z, self.active.stages[0].a), []
        known = {paths.KINDS[int(paths.kind_of(to_local(b.stages[-1].pose[:3, 3]), b.stages[-1].a))] for b in [self.active, *others]}
        for kind, (_, route) in found.items():
            if paths.KINDS[kind] not in known and len(others) + len(new) + 1 < BRANCHES:
                branch = make_branch(paths.KINDS[kind], self.routes, route, now, z, u, self.v_prev, self.task, 16, other=self.active)
                if branch is not None and branch.cost <= DROP * self.active.cost and not any(same_solution(branch, b) for b in [self.active, *others, *new]):
                    new.append(branch)
                break                                                      # one new branch per look-up keeps the step short
        return new


def summary(branch: Branch) -> dict:
    """A plan in the form that the figures use."""
    return {"name": branch.name, "cost": branch.cost, "parts": branch.parts, "steps": branch.times.tolist(),
            "tip_mm": (1e3 * to_local(np.array([s.tip for s in branch.stages]))).tolist(),
            "magnet_mm": (1e3 * to_local(np.array([s.pose[:3, 3] for s in branch.stages]))).tolist(),
            "k": np.exp([s.log_k for s in branch.stages]).tolist(), "alignment": [float(s.a) for s in branch.stages],
            "ratio": [float(s.cfg.ratios[0]) for s in branch.stages],
            "end": {"z": branch.stages[-1].z.tolist(), "u": branch.stages[-1].u.tolist()}}


# ---------------------------------------------------------------------------
# Plans at the start
# ---------------------------------------------------------------------------
def start_state(routes: paths.RouteMap, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Joints, lengths and strains for a pose of the map. The last joint starts as close to its middle as it can."""
    q = routes.q[start].copy()
    q[5] = (q[5] + np.pi) % (2 * np.pi) - np.pi
    return np.r_[q, routes.L_inner[start], routes.L_outer[start]], routes.u[start].copy()


PLANS, PLAN_ITERATIONS = 4, 400                          # routes made into plans at the start, and most SQP iterations for each at one price
WAITS = (0, 8, 16, 24, 32, 40, 48, 64, 96, 128)          # steps of 0.1 s for which the tip may wait at its start
REGRASP = "regrasp"
OFF_M = 0.0055                                           # between the two rings: there the magnet moves the tip least when it turns


def values_of(routes: paths.RouteMap) -> dict:
    """Kind of final pose -> least cost from every pose of the map at every step to the end of the path."""
    return {kind: routes.value(kind, mb.END_WEIGHT) for kind in range(len(paths.KINDS))}


def plan_ahead(routes, values, z0, u0) -> tuple[int, list[Branch]]:
    """What the multi-solution MPC does before it starts: it makes the cheapest route of the map that SQP can improve into a plan, and the local plan.
    If neither of them keeps both the limits and the path, the tip waits at its start, as briefly as possible. Then it tries to regrasp the tip, which
    needs a wait of its own. Returns the plans, the cheapest first, and for how many steps the tip waits with that one. Without any, the robot must
    not start from here."""
    here, wait, plans = solve_stage((z0, u0, HEAD, None)), 0, []
    for steps in WAITS:
        later = routes.waiting(steps)
        task = make_task(later.path)
        plans = [plan for plan in [local_plan(z0, u0, task)] if follows(plan, task)]
        for kind, (_, route) in look_up(later, values_of(later) if steps else values, 0, z0, here.a).items():
            plan = make_branch(paths.KINDS[kind], later, route, 0, z0, u0, np.zeros(8), task, PLAN_ITERATIONS)
            if plan is not None and follows(plan, task):
                plans.append(plan)
                break
        if plans:
            wait = steps
            break
    plans.sort(key=lambda plan: plan.cost)
    other = regrasp(routes, values, z0, u0, plans[0].cost if plans else np.inf)
    return (wait, plans) if other is None else (other[0], [other[1], *plans])


def part_way(a, b, part):
    """The direction that far on the way from direction a to b."""
    angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
    return a if angle < 1e-6 else (np.sin((1.0 - part) * angle) * a + np.sin(part * angle) * b) / np.sin(angle)


def switched_off(z0, position, dipole, lengths) -> np.ndarray | None:
    """Joints and lengths at every step on a way from z0 to a pose of the map on which the magnet hardly moves the tip: the outer catheter is fed until
    the two rings are OFF_M apart, the magnet goes round the head while it turns, and the outer catheter is drawn back. None if the arm cannot do
    that."""
    T, m, _, _ = magnet(z0[:6])
    start, reach = to_local(T[:3, 3]), SEMI_AXES + HEAD.clearance
    ends, dipoles = (np.array([start, position]) - CENTRE) / reach, (AXES @ m / np.linalg.norm(m), dipole)
    far, heading, rise = np.linalg.norm(ends, axis=1), [np.arctan2(d[1], d[0]) for d in dipoles], [np.arcsin(d[2]) for d in dipoles]
    ways, mix = [], lambda pair, part: (1.0 - part) * pair[0] + part * pair[1]
    for turn in (heading[1] - heading[0]) % (2.0 * np.pi) - np.array([0.0, 2.0 * np.pi]):              # about the vertical, as the tool stays upright
        z, last = np.r_[z0[:7], max(z0[7], z0[6] - OFF_M)], (start, dipoles[0])
        way = [(0.0, z0), ((z[7] - z0[7]) / STEP_LIMIT[7], z)]
        for part in np.linspace(0.025, 1.0, 40):
            p = CENTRE + reach * mix(far, part) * part_way(ends[0] / far[0], ends[1] / far[1], part)
            up, along, inner = mix(rise, part), heading[0] + part * turn, mix((z0[6], lengths[0]), part)
            d = np.array([np.cos(up) * np.cos(along), np.cos(up) * np.sin(along), np.sin(up)])
            q = joints_near(z[:6], p, d)
            if q is None or np.any(np.abs(q[:5]) > mb.JOINT_LIMIT[:5]):
                break
            new = np.r_[q, inner, max(inner - OFF_M, mix((z0[7], lengths[1]), part))]
            steps = max(np.max(np.abs(new - z) / STEP_LIMIT), np.max(np.abs(p - last[0])) / TWIST_LIMIT[0], np.arccos(np.clip(d @ last[1], -1.0, 1.0)) / TWIST_LIMIT[3])
            z, last = new, (p, d)
            way.append((way[-1][0] + 1.05 * steps, z))
        else:
            ways.append([*way, (way[-1][0] + (z[7] - lengths[1]) / STEP_LIMIT[7], np.r_[z[:7], lengths[1]])])
    if not ways:
        return None
    steps, Z = (np.array(x) for x in zip(*min(ways, key=lambda way: way[-1][0])))
    return np.column_stack([np.interp(np.arange(np.ceil(steps[-1]) + 1), steps, c) for c in Z.T])


def regrasp(routes, values, z0, u0, best=np.inf) -> tuple[int, Branch] | None:
    """The plan for which the robot lets go of the tip and takes hold of it again in the pose where the cheapest of all routes starts, while the tip
    waits. With the two rings about 5.5 mm apart their moments cancel, and the magnet can turn at the head without moving the tip (`switched_off`, the
    first guess for SQP). Returns the wait in steps and the plan; None if there is no good one that costs less than `best`. Waiting has its price,
    too."""
    least = {kind: np.where(routes.slice == 0, V[0], np.inf) for kind, V in values.items()}
    kind = min(least, key=lambda k: least[k].min())
    goal = int(np.argmin(least[kind]))
    way = switched_off(z0, routes.position[goal], routes.dipole[goal], np.r_[routes.L_inner[goal], routes.L_outer[goal]]) if np.isfinite(least[kind][goal]) else None
    if way is None:
        return None
    wait, end = 8 * int(np.ceil((len(way) - 1) / 8)), way[-1]
    if 0.9 * (least[kind][goal] + wait * routes.stage_cost[goal]) > best:                               # SQP does not gain more than that
        return None
    found = routes.route(values[kind], 0, end[:6], routes.position[goal], routes.dipole[goal], end[7], routes.a[goal])
    if found is None:
        return None
    later, before = routes.waiting(wait), np.arange(wait)
    motion, strains = along_route(later, [(wait + t, i) for t, i in found[1]], wait, end, routes.u[goal])
    motion = np.vstack([way[np.minimum(before, len(way) - 1)], motion])
    part = before[:, None] / wait                                                                       # the solver starts from a straight beam
    strains = np.vstack([np.where(part < 0.1, u0, np.where(part > 0.9, routes.u[goal], 0.0)), strains])  # while the catheter is switched off
    task = make_task(later.path)
    plan = branch_along(REGRASP, motion, strains, 0, z0, u0, np.zeros(8), task, PLAN_ITERATIONS, best)
    return (wait, plan) if plan is not None and follows(plan, task) and plan.cost < best else None


def local_plan(z0, u0, task) -> Branch:
    """What an MPC finds without the map: the better of the plans that SQP reaches from a robot that stands still, and from the motion of
    the stable linear MPC."""
    still, times, plans, cost = evaluate((z0, u0, task.head, None)), task.stage_times(0), [], np.inf
    for start in (rollout(0, z0, u0, np.zeros(8), task), Branch(None, times, [still] * len(times))):
        if start is not None:
            plans.append(settle(start, 0, z0, u0, np.zeros(8), task, PLAN_ITERATIONS, cost))
            cost = min(cost, plans[-1].cost if usable(plans[-1]) else np.inf)
    best = min(plans, key=lambda b: (not usable(b), b.cost))
    best.name = LOCAL
    return best


def random_guess(rng, path, task, z0, u0) -> Branch | None:
    """The magnet goes round the head to a random place near it and turns to a random direction, while the inner catheter is fed along
    the path and the outer one to a random length. None if the arm or the beam cannot do that."""
    reach, last = SEMI_AXES + HEAD.clearance + 0.005, path.wait + path.steps
    T, m, _, _ = magnet(z0[:6])
    place = (to_local(T[:3, 3]) - CENTRE) / reach
    height, dipole = np.linalg.norm(place), AXES @ m / np.linalg.norm(m)
    while True:
        goal, turned = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        end = CENTRE + reach * goal
        if end[2] > LOWEST_M and np.linalg.norm(end) > mpc.R_KEEPOUT_M:
            break
    outer = rng.uniform(Z_MIN[7], min(Z_MAX[7], z0[6] + path.length - 0.005))
    times, q, Z = task.stage_times(0), z0[:6], []
    for step in np.minimum(times, last):
        part = step / last
        q = joints_near(q, CENTRE + reach * part_way(place / height, goal, part) * (height + (1.0 - height) * part), part_way(dipole, turned, part))
        if q is None:
            return None
        Z.append(np.r_[q, z0[6] + path.travelled[step], z0[7] + part * (outer - z0[7])])
    stages, u = [], u0
    for z in mb.within_speed(np.clip(Z, Z_MIN, Z_MAX), z0, np.diff(np.r_[0, times]).astype(float)):
        stages.append(evaluate((z, u, task.head, None)))
        u = u if stages[-1] is None else stages[-1].u
    solved = np.array([s is not None for s in stages])
    return Branch(None, times[solved], [s for s in stages if s is not None]) if solved[-1] else None


def first_plans(routes, values, z0, u0, task) -> list[Branch]:
    """The distinct solutions at the start, cheapest first: from the cheapest routes of the map, and from the start itself (`local_plan`)."""
    local = local_plan(z0, u0, task)
    plans, best = [], local.cost if usable(local) else np.inf
    for kind, (_, route) in list(look_up(routes, values, 0, z0, solve_stage((z0, u0, task.head, None)).a).items())[:PLANS]:
        plans.append(make_branch(paths.KINDS[kind], routes, route, 0, z0, u0, np.zeros(8), task, PLAN_ITERATIONS, best))
        best = min(best, plans[-1].cost if plans[-1] is not None else np.inf)
    return distinct([*plans, local if usable(local) else None]) or [local]


# ---------------------------------------------------------------------------
# The beam that is controlled, and the closed loop
# ---------------------------------------------------------------------------
def slide(model, theta, u):
    """The stable shape that the beam slides into from strains u. If it is balanced on a ridge, a small push decides; after a snap it can take
    a long way to come to rest."""
    rng = np.random.default_rng(0)
    for size in (0.0, 1e-3, 1e-2, 0.1, 1.0, 3.0, 10.0):
        shape = fast.solve(model, theta, u + size * rng.normal(size=np.shape(u)), max_iter=1000)
        if shape is not None:
            return shape
    return None


class Beam:
    """The real beam. It follows the robot in small steps and always takes the stable shape it slides into, so a snap is a real jump
    from one stable shape to another. Here it is the controller's own model; dual_catheter_adaptive.py makes it differ."""

    def __init__(self, z, u, model=paths.MODEL):
        self.model, self.z, self.u, self.snaps = model, np.array(z), u, []
        self.shape = self._solve(self.z, u)

    def _solve(self, z, u):
        T, m, _, _ = magnet(z[:6])
        return slide(self.model, np.r_[T[:3, 3], m, z[6:]], u)

    def move(self, z_new, now) -> None:
        z_old, jump = self.z, 0.0
        for part in range(SUB_STEPS):
            a, b = (z_old + (part + f) / SUB_STEPS * (z_new - z_old) for f in (0.0, 1.0))
            shape = self._solve(b, self.u)
            if shape is None or np.linalg.norm(shape.tips[0] - self.shape.tips[0]) > SNAP_M:       # a snap, or just a fast move?
                for f in np.arange(1, 21) / 20:
                    finer = self._solve(a + f * (b - a), self.u)
                    if finer is None:
                        raise RuntimeError(f"step {now}: the beam has no stable shape")
                    step = np.linalg.norm(finer.tips[0] - self.shape.tips[0])
                    jump = max(jump, step if step > SNAP_M else 0.0)
                    self.shape, self.u = finer, finer.u
            else:
                self.shape, self.u = shape, shape.u
        self.z = np.array(z_new)
        if jump:
            self.snaps.append({"step": now, "jump_mm": 1e3 * float(jump)})

    @property
    def tip(self) -> np.ndarray:
        return self.shape.tips[0]


def record(log, beam: Beam, goal) -> None:
    T, m, _, _ = magnet(beam.z[:6])
    s = beam.shape
    values = {"z": beam.z, "u": beam.u, "tip_mm": 1e3 * to_local(s.tips[0]), "beam_mm": 1e3 * to_local(s.nodes), "error_mm": 1e3 * np.linalg.norm(s.tips[0] - goal),
              "k": s.tip_stiffness, "stiffness_ratio": s.ratios[0], "alignment": s.alignment, "total_uJ": 1e6 * s.energy, "wall_mN": 1e3 * s.wall_force,
              "magnet_mm": 1e3 * to_local(T[:3, 3]), "dipole": AXES @ m / np.linalg.norm(m),
              "skin_mm": 1e3 * fast.head_distance(CENTRE, SEMI_AXES, to_local(T[:3, 3]))[0]}
    for key, value in values.items():
        log.setdefault(key, []).append(np.asarray(value).tolist())


def allowed(z, v) -> np.ndarray:
    """Where a commanded step takes the robot. A step that would break a limit of the robot (speed of the magnet, distance to the head, the insertion
    point and the table) is bent along that limit and, if this is not enough, cut short. It uses nothing about the beam, and holds for every
    controller. If the robot is too close to something already, it may only move away."""
    T0, _, axis0, _ = magnet(z[:6])
    least = np.minimum(robot_margins(T0[:3, 3], axis0)[0], 0.0)

    def look(new):
        T, _, axis, J = magnet(new[:6])
        margins, normals = robot_margins(T[:3, 3], axis)
        speed = np.abs(np.r_[T[:3, 3] - T0[:3, 3], Rotation.from_matrix(T[:3, :3] @ T0[:3, :3].T).as_rotvec()] / TWIST_LIMIT).max()
        return least - margins, max(speed, np.abs((new - z) / STEP_LIMIT).max()), lambda: robot_slopes(T[:3, 3], axis, normals, J) * STEP_LIMIT[:6]

    def fine(new):
        short, speed, _ = look(new)
        return speed < 1.001 and short.max() < 1e-6

    new = np.clip(z + v, Z_MIN, Z_MAX)
    for _ in range(5):
        short, _, slopes = look(new)
        if short.max() < 1e-6:
            break
        over = short > -0.01                                               # the least change of the joints that takes it back
        new[:6] += STEP_LIMIT[:6] * np.linalg.lstsq(slopes()[over], np.maximum(short[over] + 1e-4, 0.0), rcond=1e-6)[0]
        new = np.clip(new, Z_MIN, Z_MAX)
    if fine(new):
        return new
    low, high = 0.0, 1.0
    for _ in range(12):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if fine(z + middle * (new - z)) else (low, middle)
    return z + low * (new - z)


def simulate(controller, task: Task, beam: Beam, observe=None) -> dict:
    """The closed loop to the end of the hold. The controller gets the joint positions and its own last strains; what `observe` does with
    the measured tip is up to the adaptive controller."""
    log, seconds, u, cut = {}, [], beam.u, []
    for now in range(task.path_steps + HOLD):
        record(log, beam, task.reference(now))
        clock = time.perf_counter()
        if observe is not None:
            u = observe(now, beam, u)
        else:
            u = beam.u
        v = controller.step(now, beam.z, u)
        seconds.append(time.perf_counter() - clock)
        z = allowed(beam.z, v)
        cut.append(round(float(np.linalg.norm(z - np.clip(beam.z + v, Z_MIN, Z_MAX)) / max(np.linalg.norm(v), 1e-12)), 4))
        beam.move(z, now)
    record(log, beam, task.reference(task.path_steps + HOLD))
    return {**log, "snaps": beam.snaps, "seconds_per_step": getattr(controller, "seconds", {"main": seconds}), "path_steps": task.path_steps,
            "cut": cut,
            "events": getattr(controller, "events", []), "history": getattr(controller, "history", [])}


CONTROLLERS = ("inverse Jacobian", "linear MPC", "stable linear MPC", "one-start MPC", "multi-solution MPC")


def make_controller(name, task, z0, u0, plan=None):
    """`plan` is the one of `local_plan` for the one-start MPC, and the first of `plan_ahead` for the multi-solution MPC."""
    if name == "inverse Jacobian":
        return LinearController(task, 1, smooth=False, stable=False)
    if name in ("linear MPC", "stable linear MPC"):
        return LinearController(task, LINEAR_HORIZON, smooth=True, stable=name.startswith("stable"))
    return NonlinearController(task, z0, u0, [plan])


def make_task(path: TipPath) -> Task:
    return Task(to_world(path.point(path.travelled)), path.wait + path.steps, HEAD)


def arm_angles(position, dipole) -> np.ndarray:
    """Joint angles for a pose of the map, with the tool upright, from one posture so that neighbours have similar angles; nan if the arm
    stays further off than 5 mm."""
    q = joints_near(mb.POSTURES[0], position, dipole, 0.005, 60)
    return q if q is not None and np.all(np.abs(q[:5]) <= mb.JOINT_LIMIT[:5]) else np.full(6, np.nan)
