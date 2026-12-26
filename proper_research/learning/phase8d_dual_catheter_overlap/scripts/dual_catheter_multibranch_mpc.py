"""Multi-branch MPC for the two catheters, with a 3D patient head that the magnet has to go around.

The magnet starts on one side of the head and the tip has to move away from it. There are two ways:
    repel    stay on this side and push the tip away;
    attract  carry the magnet round the head and pull the tip from the other side.
A normal MPC only improves the motion it already has, so it cannot jump from one to the other. This one
    1. searches a map of all holding poses for the best route to each kind of final pose (dual_catheter_head_map.py);
    2. turns each route into a branch: joint motions over the whole remaining path, improved by SQP;
    3. applies the first step of the cheapest branch, then improves it again at every step, and repeats
       the search from the current pose every RECHECK steps, in case another branch has become better.

Every branch has the same objective, so their costs can be compared:
    tracking 4e6 |tip - path|^2 + effort 1 |v|^2 + smoothness 4 |dv|^2  (as in dual_catheter_mpc_sim.py)
    + stability 0.002 (ln k)^2,  k = tip stiffness in N/m  (as in dual_catheter_mpc_modes.py).
Every plan must also keep the stiffness ratio above MIN_RATIO, because the tip stiffness does not show every kind of snap.
The only difference between branches is how they must end once the tip has arrived: repelling (a <= -0.5) or attracting
(a >= 0.5), with a = M.B / (|M||B|) at the inner tip magnet. The magnet can only repel the tip away from its own side,
and only attract it from the other side. What lies between, "torque" (|a| <= 0.5), is not a third solution here:
planned as a branch, it ends on the border to one of these two.

This file uses the rig's calibrated tool (proper_research/rig_calibration.py): the magnet hangs
0.43 m below the flange with its dipole across the tool. dual_catheter_mpc_sim.py has a placeholder tool.

Run: python3 dual_catheter_head_map.py, then python3 dual_catheter_multibranch_mpc.py
Outputs: runs/phase8d_dual_catheter_overlap/multibranch/
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import io
import json
import time
from dataclasses import dataclass, field, replace
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp
from scipy.linalg import LinAlgError, cho_solve_banded, cholesky_banded, eigh
from scipy.spatial.transform import Rotation

import dual_catheter_analytic as an
import dual_catheter_configurations as conf
import dual_catheter_head_map as hm
with contextlib.redirect_stdout(io.StringIO()):
    import dual_catheter_mpc_modes as mm
from dual_catheter_head_map import AXES, SCENE, STABILITY_WEIGHT, Head, Routes, to_local, to_world
from dual_catheter_mpc_modes import mpc

from proper_research.rig_calibration import SOURCE_DIPOLE_BODY_AXIS, TCP_TO_MAGNET_POSE6

OUT_DIR = hm.OUT_DIR
STEP_LIMIT = np.array([mpc.V_JOINT_MAX] * 6 + [mpc.V_LENGTH_MAX] * 2)
# The same +-2.5 rad box as before, except for the last joint: it only spins the magnet, and may do a full turn.
JOINT_LIMIT = np.array([mpc.Q_LIMIT] * 5 + [2.0 * np.pi])
Z_MIN = np.r_[-JOINT_LIMIT, mpc.L_INNER_BOUNDS[0], mpc.L_OUTER_BOUNDS[0]]
Z_MAX = np.r_[JOINT_LIMIT, mpc.L_INNER_BOUNDS[1], mpc.L_OUTER_BOUNDS[1]]

FINE = 6                     # the plan has every one of the next 6 steps,
MIDDLE, MIDDLE_REACH = 8, 64 # then every 8th up to 64 steps ahead,
FAR = 16                     # then every 16th, and more wherever two stages differ by more than this:
MAX_FIELD_TURN, MAX_TRAVEL_M = np.radians(25), 0.025     # field on the tip magnet, magnet position
HOLD = 48                    # steps held at the end of the path; the plan never looks less far ahead
END_WEIGHT = 24              # the last stage counts this many extra steps, for the time after the plan
RECHECK = 16                 # steps between searches for a better branch
SWITCH_GAIN = 0.02           # change branch only for a cost at least this fraction lower
MODE_LIMIT = 0.5
MIN_RATIO = 0.3              # the magnets may take away at most 70% of the beam's own stiffness in any way of bending
LOWEST_M = -1e-4             # with a patient, the magnet stays level with the catheters or above them
CONVERGED = 2e-5             # stop when the QP expects a smaller relative gain than this
CORRECTIONS = 3              # times one SQP step may be corrected for curvature before it is judged
LIMIT_MARGIN_M = 5e-5        # plan this far inside the limits, because they are linearised
TOOL_POINTS_M = (0.04, 0.08, 0.14, 0.22)     # points up the tool shaft that must clear the head as well


# ---------------------------------------------------------------------------
# Robot with the calibrated tool
# ---------------------------------------------------------------------------
_TOOL = mpc.urik.pose6_to_T(np.asarray(TCP_TO_MAGNET_POSE6, float))
_DIPOLE_AXIS = np.asarray(SOURCE_DIPOLE_BODY_AXIS, float) / np.linalg.norm(SOURCE_DIPOLE_BODY_AXIS)


def arm(q):
    return mpc.urik.forward_kinematics(np.asarray(q, float), mpc._DH, _TOOL)


def arm_jacobian(q):
    return mpc.urik.geometric_jacobian(q, mpc._DH, _TOOL)


def magnet_pose(q):
    """Position (3,), dipole moment (3,) and tool axis (3,) of the external magnet, in the robot frame."""
    pose = arm(q)
    return pose.T_R_target[:3, 3], SCENE.moment * pose.T_R_target[:3, :3] @ _DIPOLE_AXIS, pose.T_R_F[:3, 2]


def upright(dipole):
    """Magnet orientation with the dipole along `dipole` (robot frame) and the tool as vertical as it can be."""
    b = _DIPOLE_AXIS - np.array([0, 0, 1.0]) * _DIPOLE_AXIS[2]
    b /= np.linalg.norm(b)
    z = (SCENE.normal @ dipole) * dipole - SCENE.normal
    z /= np.linalg.norm(z)
    return np.column_stack([dipole, np.cross(z, dipole), z]) @ np.column_stack([b, np.cross([0, 0, 1.0], b), [0, 0, 1.0]]).T


def joints_near(q, position, dipole, tolerance=1e-8, max_iter=100):
    """Joint angles for a magnet pose (local axes), by damped Newton from q; None if they stay further off than
    `tolerance` (m and rad), for example because the pose is out of reach."""
    p, R = to_world(position), upright(dipole @ AXES)
    for _ in range(max_iter):
        T = arm(q).T_R_target
        E = R @ T[:3, :3].T
        w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        s = np.linalg.norm(w)
        error = np.r_[p - T[:3, 3], w * (np.arctan2(s, (np.trace(E) - 1) / 2) / s if s > 1e-9 else 1.0)]
        if np.abs(error).max() < 1e-9:
            return q
        J = arm_jacobian(q)
        step = np.linalg.solve(J.T @ J + 1e-4 * np.eye(6), J.T @ error)
        q = q + step * min(1.0, 0.2 / np.abs(step).max())
    return q if np.abs(error).max() < tolerance else None


# ---------------------------------------------------------------------------
# One stage of a plan
# ---------------------------------------------------------------------------
@dataclass
class Stage:
    """The beam at one point of a plan. `solve_stage` fills in the values, `add_slopes` their derivatives."""
    z: np.ndarray
    u: np.ndarray
    cfg: an.Configuration
    tip: np.ndarray
    log_k: float
    a: float                                # alignment
    pose: np.ndarray                        # of the magnet in the robot frame, (4, 4)
    margins: np.ndarray                     # a limit holds while margin + slope . dz >= 0
    head: Head | None
    mode: str | None
    tip_slope: np.ndarray = None            # (3, 8)
    log_k_slope: np.ndarray = None
    pose_slope: np.ndarray = None           # (6, 8), position and rotation
    margin_slopes: np.ndarray = None
    curvature: np.ndarray = None            # (8, 8), see learn_curvature

    @property
    def start(self):
        """What the beam solver starts from at a pose near this one."""
        return self.u


MM5 = 200.0                                 # margins are in units of 5 mm, or of 0.1 in alignment and stiffness ratio
MODE_BOUNDS = {"repel": [(-1, MODE_LIMIT)], "attract": [(1, MODE_LIMIT)], "torque": [(1, -MODE_LIMIT), (-1, -MODE_LIMIT)]}


def snap_modes(cfg: an.Configuration) -> tuple[np.ndarray, np.ndarray]:
    """The two softest ways to bend the beam: their stiffness relative to the beam without magnets (0: it snaps), and
    their shapes. The tip stiffness does not show all of them. With the tips 2 to 3 mm apart, the two tip magnets push
    each other so hard that the piece of tube between them almost folds over, and that hardly moves the tip."""
    scale = 1.0 / np.sqrt((cfg.h[:, None] * an.K_SEG).reshape(-1))
    values, shapes = eigh(scale[:, None] * cfg.hessian() * scale, subset_by_index=(0, 1))
    return values, scale[:, None] * shapes


def solve_stage(job) -> Stage | None:
    """The beam and the distance to every limit; None if the beam has no stable shape there."""
    z, u, head, mode = job
    if z[6] - z[7] < 0.5 * mpc.L_GAP_MIN:
        return None
    r, m, tool = magnet_pose(z[:6])
    solution = an.solve(z[6], z[7], r, m, SCENE.p0, SCENE.q0, u)
    if not solution.converged:
        return None
    cfg, a = solution.configuration, conf.alignment(solution.configuration.loads[0])
    k = conf.tip_stiffness(cfg)
    if not k > 0:
        return None
    margins = [(np.linalg.norm(r - SCENE.p0) - mpc.R_KEEPOUT_M - LIMIT_MARGIN_M) * MM5, (z[6] - z[7] - mpc.L_GAP_MIN) * MM5]
    margins += [(ratio - MIN_RATIO) * 10.0 for ratio in snap_modes(cfg)[0]]
    if head is not None:
        margins += [(head.distance(to_local(r - along * tool))[0] - head.clearance - LIMIT_MARGIN_M) * MM5
                    for along in (0.0, *TOOL_POINTS_M)]
        margins.append((SCENE.normal @ (r - SCENE.p0) - LOWEST_M) * MM5)            # the patient lies on a table
    margins += [(sign * a - bound) * 10.0 for sign, bound in MODE_BOUNDS.get(mode, [])]
    return Stage(z, solution.u_flat, cfg, cfg.tips[0], float(np.log(k)), a, arm(z[:6]).T_R_target, np.array(margins), head, mode)


def stability_slopes(cfg: an.Configuration, du, r, m, lengths) -> np.ndarray:
    """Slopes (3, 8) in theta along the equilibrium: ln(tip stiffness) and the two ratios of `snap_modes`. As
    mm.log_tip_stiffness_gradient, but with one-sided differences, and without the direction along the dipole: a robot
    can turn a magnet, not strengthen it."""
    S, H = cfg.tip_strain_jacobian()[:3], cfg.hessian()
    values, vectors = np.linalg.eigh(S @ np.linalg.solve(H, S.T))
    (ratios, shapes), e, theta, slopes = snap_modes(cfg), vectors[:, -1], np.r_[r, m, lengths], np.zeros((3, 8))
    turns = np.linalg.svd(m[None])[2][1:]
    for along, size in [*((row, 1e-5) for row in np.eye(3, 8)), *((np.r_[np.zeros(3), t, 0, 0], 1e-4 * np.linalg.norm(m)) for t in turns),
                        *((row, 1e-6) for row in np.eye(8)[6:])]:
        t = theta + size * along
        moved = an.Configuration(cfg.u.reshape(-1) + size * du @ along, t[6], t[7], t[:3], t[3:6], cfg.p[0], cfg.R[0])
        H, elastic, bend = moved.hessian(), (moved.h[:, None] * an.K_SEG).reshape(-1), moved.tip_strain_jacobian()[:3].T @ e
        softer = bend @ np.linalg.solve(H, bend) / values[-1]
        change = np.sum(shapes * (H @ shapes), axis=0) / (elastic @ shapes**2) - ratios      # exact to first order with the shapes held
        slopes += np.outer(np.r_[-np.log(softer) if softer > 0 else np.nan, change], along) / size
    return slopes


def add_slopes(stage: Stage | None) -> Stage | None:
    """Exact derivatives in [q1..q6, L_inner, L_outer]; None so close to a snap that they mean nothing."""
    if stage is None:
        return None
    s, cfg = stage, stage.cfg
    r, m, tool = magnet_pose(s.z[:6])
    Jg = arm_jacobian(s.z[:6])
    G, d_tips = cfg.parameter_derivatives()
    du = -np.linalg.solve(cfg.hessian(), G)
    J = an.to_joint_space(np.vstack([d_tips[:3] + cfg.tip_strain_jacobian()[:3] @ du, stability_slopes(cfg, du, r, m, s.z[6:]),
                                     mm.alignment_gradient(cfg, du, d_tips[:3])]), Jg, m)      # tip (3), ln k, two ratios, alignment
    if not np.all(np.isfinite(J)):
        return None
    moves = lambda along: np.r_[along @ Jg[:3], 0, 0] * MM5
    slopes = [moves((r - SCENE.p0) / np.linalg.norm(r - SCENE.p0)), np.r_[np.zeros(6), 1, -1] * MM5, *(10.0 * J[4:6])]
    if s.head is not None:
        for along in (0.0, *TOOL_POINTS_M):
            normal = s.head.distance(to_local(r - along * tool))[1] @ AXES
            slopes.append(np.r_[normal @ (Jg[:3] + along * an.skew(tool) @ Jg[3:]), 0, 0] * MM5)
        slopes.append(moves(SCENE.normal))
    slopes += [sign * J[6] * 10.0 for sign, _ in MODE_BOUNDS.get(s.mode, [])]
    return replace(s, tip_slope=J[:3], log_k_slope=J[3], pose_slope=np.hstack([Jg, np.zeros((6, 2))]), margin_slopes=np.array(slopes))


def evaluate(job) -> Stage | None:
    return add_slopes(solve_stage(job))


# ---------------------------------------------------------------------------
# QP solver
# ---------------------------------------------------------------------------
def solve_qp(H, c, A, low, high, soft=None, band=3 * mpc.NZ - 1, iterations=60, plain=30) -> np.ndarray | None:
    """min 1/2 x'Hx + c'x with low <= Ax <= high, by a primal-dual interior-point method (Mehrotra's).
    Rows marked `soft` may be broken, at a cost of 1 per unit, so there is always a solution. Very rarely the
    method goes round in circles close to it; up to `plain` simpler steps then lead there. Or rounding errors
    keep it a little above its tolerance; then the best point that it found is taken.

    A stage of a plan only touches its neighbours, so every linear system is banded and takes well under 1 ms.
    OSQP needs over 10,000 iterations on these problems, because holding the tip weighs so much more than the rest."""
    bounds = np.r_[high, -low]
    used = np.isfinite(bounds)
    G, h = sp.vstack([A, -A]).tocsr()[used], bounds[used]
    soft = np.zeros(len(h)) if soft is None else np.r_[soft, soft][used].astype(float)
    Gt, scale, count = G.T.tocsr(), 1.0 + np.abs(c).max(), len(h) + soft.sum()
    best, closest = None, 1000.0                                           # further from the solution than this many tolerances is none

    def factor(weight):
        K = (H + Gt @ G.multiply(weight[:, None]).tocsr()).tocoo()
        lower, banded = K.row >= K.col, np.zeros((band + 1, len(c)))
        banded[(K.row - K.col)[lower], K.col[lower]] = K.data[lower]
        return cholesky_banded(banded, lower=True, check_finite=False), True

    room = lambda v, dv: min(1.0, 0.995 * np.min(-v[dv < 0] / dv[dv < 0], initial=np.inf))
    try:
        x = cho_solve_banded(factor(np.ones(len(h))), Gt @ h - c, check_finite=False)
        gap = h - G @ x
        # Gx + s - t = h: slack s with multiplier y; for soft rows also the amount broken t, with multiplier w = 1 - y.
        s, y = np.maximum(gap, 0.01), 1.0 - 0.5 * soft
        t, w = np.maximum(-gap, 0.01) * soft, 1.0 - 0.5 * soft
        for n in range(iterations + plain):
            dual, primal, mu = H @ x + c + Gt @ y, G @ x + s - t - h, (s @ y + t @ w) / count
            off = max(np.abs(dual).max() / scale, np.abs(primal).max(), 100.0 * mu / scale) / 1e-9
            if off < 1.0:
                return x
            if off < closest:
                best, closest = x, off
            D = 1.0 / (s / y + t / w)
            chol = factor(D)

            def direction(sy, tw):
                push = primal - sy / y + tw / w
                dx = cho_solve_banded(chol, -dual - Gt @ (D * push), check_finite=False)
                dy = D * (G @ dx + push)
                change = dx, -(sy + s * dy) / y, dy, -(tw - t * dy) / w, -dy * soft
                return change, min(room(v, dv) for v, dv in zip((s, y, t, w), change[1:]))

            (_, ds, dy, dt, dw), size = direction(s * y, t * w)
            ahead = ((s + size * ds) @ (y + size * dy) + (t + size * dt) @ (w + size * dw)) / count
            centre, bend = ((ahead / mu) ** 3 * mu, 1.0) if n < iterations else (0.2 * mu, 0.0)
            change, size = direction(s * y + bend * ds * dy - centre, (t * w + bend * dt * dw - centre) * soft)
            x, s, y, t, w = (v + size * dv for v, dv in zip((x, s, y, t, w), change))
    except (LinAlgError, ValueError):
        pass
    return best


# ---------------------------------------------------------------------------
# A branch: a plan over the remaining path, improved by SQP
# ---------------------------------------------------------------------------
@dataclass
class Task:
    """What all branches share: the tip path (one point per step, robot frame), and the head, or None."""
    path: np.ndarray
    path_steps: int
    head: Head | None

    def reference(self, times):
        return self.path[np.minimum(times, len(self.path) - 1)]

    def stage_times(self, now, reach=None):
        if reach is not None:                                              # the short horizon of the plain MPC
            return now + 1 + np.arange(reach)
        end = FAR * int(np.ceil((max(self.path_steps, now) + HOLD) / FAR))
        later = np.arange(now + FINE + 1, end + 1)
        keep = (later % FAR == 0) | ((later % MIDDLE == 0) & (later <= now + MIDDLE_REACH))
        return np.r_[now + 1 + np.arange(FINE), later[keep]]


@dataclass
class Branch:
    mode: str | None
    times: np.ndarray
    stages: list
    cost: float = np.inf
    parts: dict = field(default_factory=dict)
    trust: float = 1.0
    history: list = field(default_factory=list)


TWIST_LIMIT = np.repeat([hm.SPEED_M, hm.TURN_RAD], 3)


def magnet_moves(stages, z0) -> np.ndarray:
    """How far the magnet travels and turns to get to each stage, along each axis, in units of its limits per step."""
    T = np.array([arm(z0[:6]).T_R_target, *(s.pose for s in stages)])
    turns = Rotation.from_matrix(T[1:, :3, :3] @ T[:-1, :3, :3].transpose(0, 2, 1)).as_rotvec()
    return np.hstack([np.diff(T[:, :3, 3], axis=0), turns]) / TWIST_LIMIT


def cost_of(stages, times, now, z0, v_prev, task) -> tuple[float, dict]:
    if any(s is None for s in stages):
        return np.inf, {}
    dt = np.diff(np.r_[now, times]).astype(float)
    weight = dt + END_WEIGHT * (np.arange(len(dt)) == len(dt) - 1)
    v = np.diff(np.array([z0] + [s.z for s in stages]), axis=0) / dt[:, None]
    miss = np.array([s.tip for s in stages]) - task.reference(times)
    broken = sum(np.maximum(-s.margins, 0.0).sum() for s in stages)
    broken += np.maximum(np.abs(magnet_moves(stages, z0)) - dt[:, None], 0.0).sum()
    parts = {"tracking": mpc.W_TRACK_INNER * weight @ np.sum(miss**2, axis=1),
             "stability": STABILITY_WEIGHT * weight @ np.array([s.log_k**2 for s in stages]),
             "effort": mpc.W_INPUT * dt @ np.sum(v**2, axis=1),
             "smoothness": mpc.W_RATE * np.sum(np.diff(np.vstack([v_prev, v]), axis=0) ** 2),
             "limits": broken}
    return float(sum(parts.values())), {k: float(x) for k, x in parts.items()}


def qp_step(stages, times, now, z0, v_prev, task, trust, tried=None):
    """Change of every stage that minimises the cost with each stage linearised, inside a trust box; and how much
    the cost should then fall. `tried` is a step and the stages it led to: the QP is then corrected for the
    curvature that step met."""
    M, n = len(stages), mpc.NZ
    dt = np.diff(np.r_[now, times]).astype(float)
    weight = dt + END_WEIGHT * (np.arange(M) == M - 1)
    Z = np.array([s.z for s in stages])
    v = np.diff(np.vstack([z0, Z]), axis=0) / dt[:, None]
    back = sp.diags([np.ones(M), -np.ones(M - 1)], [0, -1])
    at_stage = lambda rows, stage: sp.csr_matrix(                          # rows of 8 numbers, put in the columns of their stage
        (rows.ravel(), (n * stage[:, None] + np.arange(n)).ravel(), n * np.arange(len(rows) + 1)), shape=(len(rows), M * n))
    V = sp.kron(sp.diags(1.0 / dt) @ back, sp.diags(STEP_LIMIT))           # speeds from the scaled changes
    A = sp.kron(back, sp.eye(n)) @ V                                       # and changes of speed
    effort = mpc.W_INPUT * V.T @ sp.diags(np.repeat(dt, n))
    q = effort @ v.reshape(-1) + mpc.W_RATE * A.T @ (v - np.vstack([v_prev, v[:-1]])).reshape(-1)
    reference, blocks, rows, low = task.reference(times), [], [], []
    bent = (lambda value, slope, j: 0.0) if tried is None else (
        lambda value, slope, j: getattr(tried[1][j], value) - getattr(stages[j], value) - getattr(stages[j], slope) @ tried[0][j])
    for j, s in enumerate(stages):
        J, g = s.tip_slope * STEP_LIMIT, s.log_k_slope * STEP_LIMIT
        if s.curvature is None:
            B = STABILITY_WEIGHT * np.outer(g, g)
        else:
            values, vectors = np.linalg.eigh(s.curvature)
            B = 0.5 * (vectors * np.maximum(values, 0.0)) @ vectors.T
        blocks.append(weight[j] * (mpc.W_TRACK_INNER * J.T @ J + B))
        q[j * n:j * n + n] += weight[j] * (mpc.W_TRACK_INNER * J.T @ (s.tip + bent("tip", "tip_slope", j) - reference[j]) + STABILITY_WEIGHT * s.log_k * g)
        slopes, margins = s.margin_slopes * STEP_LIMIT, s.margins + bent("margins", "margin_slopes", j)
        near = margins < trust * np.abs(slopes).sum(axis=1)                # the limits this step could break
        rows.append(slopes[near])
        low.append(-margins[near])
    P = sp.csr_matrix(effort @ V + mpc.W_RATE * A.T @ A + at_stage(np.concatenate(blocks), np.repeat(np.arange(M), n)))
    P = P + 1e-11 * P.diagonal().max() * sp.eye(M * n)                     # keeps P convex to rounding when a stage is close to a snap
    limit, moved = np.repeat(dt, n), (v / STEP_LIMIT * dt[:, None]).reshape(-1)
    room = lambda bound: ((bound - Z) / STEP_LIMIT).reshape(-1)
    twist = np.concatenate([s.pose_slope * STEP_LIMIT / TWIST_LIMIT[:, None] for s in stages])
    travel = sp.kron(back, sp.eye(6)) @ at_stage(twist, np.repeat(np.arange(M), 6))
    gone, far, near = magnet_moves(stages, z0).reshape(-1), np.repeat(dt, 6), np.concatenate(low)      # the magnet's own speed
    if tried is not None:
        gone = magnet_moves(tried[1], z0).reshape(-1) - travel @ (tried[0] / STEP_LIMIT).reshape(-1)
    hard = sp.vstack([sp.kron(back, sp.eye(n)), sp.eye(M * n)])
    soft = sp.vstack([travel, at_stage(np.concatenate(rows), np.repeat(np.arange(M), [len(r) for r in rows]))]).tocsr()
    floor, ceiling = np.r_[-far - gone, near], np.r_[far - gone, np.full(len(near), np.inf)]
    x = solve_qp(2.0 * P, 2.0 * q, sp.vstack([hard, soft]), np.r_[-limit - moved, np.maximum(-trust, room(Z_MIN)), floor],
                 np.r_[limit - moved, np.minimum(trust, room(Z_MAX)), ceiling], np.r_[np.zeros(2 * M * n), np.ones(len(floor))])
    if x is None:
        return None, 0.0
    broken = lambda rows: np.sum(np.maximum(floor - rows, 0.0) + np.maximum(rows - ceiling, 0.0))
    return x.reshape(M, n) * STEP_LIMIT, float(broken(np.zeros(len(floor))) - broken(soft @ x) - x @ (P @ x) - 2.0 * q @ x)


def learn_curvature(old: Stage, new: Stage, pull, trusted) -> np.ndarray | None:
    """Second derivative of the stability term plus `pull` times the tip position, per unit weight and in units of
    STEP_LIMIT, from how their slope changed over the last step (damped BFGS). The QP would otherwise take both
    to be straight, and only very short steps would work. `trusted` scales what was learnt before."""
    slope = lambda s: (2.0 * STABILITY_WEIGHT * s.log_k * s.log_k_slope + pull @ s.tip_slope) * STEP_LIMIT
    x, y = (new.z - old.z) / STEP_LIMIT, slope(new) - slope(old)
    B = None if old.curvature is None else trusted * old.curvature
    if np.linalg.norm(x) < 3e-3:
        return B
    if B is None:
        B = max(x @ y / (x @ x), 0.1 * np.linalg.norm(y) / np.linalg.norm(x)) * np.eye(len(x))
    Bx = B @ x
    if x @ y < 0.2 * x @ Bx:                                               # keeps B positive definite
        y = Bx + 0.8 * x @ Bx / (x @ Bx - x @ y) * (y - Bx)
    return B - np.outer(Bx, Bx) / (x @ Bx) + np.outer(y, y) / (x @ y)


def improve(branch: Branch, now, z0, v_prev, task, iterations=1, attempts=6, run=map) -> Branch:
    """SQP iterations on a branch. A step is taken only if the real cost goes down. If it does not, the
    step is first corrected for the curvature it met, and then made shorter. `run` is map, or a pool's map."""
    modes = [branch.mode if t >= task.path_steps else None for t in branch.times]
    price = lambda stages: cost_of(stages, branch.times, now, z0, v_prev, task)
    solve = lambda tried=None: qp_step(branch.stages, branch.times, now, z0, v_prev, task, branch.trust, tried)
    move = lambda step: list(run(solve_stage, [(s.z + d, s.start, task.head, mode) for s, d, mode in zip(branch.stages, step, modes)]))
    branch.cost, branch.parts = price(branch.stages)
    branch.history.append(branch.cost)
    left = attempts * iterations
    while iterations and left and np.isfinite(branch.cost):
        left -= 1
        step, expected = solve()
        if step is not None and expected < CONVERGED * branch.cost:
            if all(s.curvature is None for s in branch.stages):
                break
            branch.stages = [replace(s, curvature=None) for s in branch.stages]       # is that so, or was too much curvature learnt?
            branch.trust = min(branch.trust, 0.3)
            continue
        cost = np.inf
        if step is not None:
            trial = move(step)
            cost, parts = price(trial)
            for _ in range(CORRECTIONS):                                   # correct the step for the curvature it met
                if not branch.cost - 0.5 * expected < cost < np.inf:
                    break
                corrected, _ = solve((step, trial))
                if corrected is None:
                    break
                its_trial = move(corrected)
                its_cost, its_parts = price(its_trial)
                if not its_cost < cost:
                    break
                step, trial, cost, parts = corrected, its_trial, its_cost, its_parts
        if cost < branch.cost:
            trial = list(run(add_slopes, trial))
        if not cost < branch.cost or any(s is None for s in trial):
            branch.trust = max(0.35 * branch.trust, 0.01)
            continue
        good = (branch.cost - cost) / expected                             # 1 if the QP was right, 2 if there was no curvature
        for old, new, goal in zip(branch.stages, trial, task.reference(branch.times)):
            new.curvature = learn_curvature(old, new, 2.0 * mpc.W_TRACK_INNER * (new.tip - goal), np.clip(2.0 - good, 0.25, 1.0))
        branch.trust = float(np.clip(branch.trust * (2.0 if good > 0.5 else 0.5 if good < 0.1 else 1.0), 0.01, 4.0))
        branch.stages, branch.cost, branch.parts = trial, cost, parts
        branch.history.append(cost)
        iterations -= 1
    return branch


def fill_in(branch: Branch, times, task, run=map) -> Branch:
    """The same motion with stages at `times`. New ones are interpolated and the beam is solved there."""
    known, old_z = dict(zip(branch.times, branch.stages)), np.array([s.z for s in branch.stages])
    new = [t for t in times if t not in known]
    jobs, curvatures = [], []
    for t in new:
        z = np.array([np.interp(t, branch.times, old_z[:, c]) for c in range(mpc.NZ)])
        nearest = branch.stages[int(np.argmin(np.abs(branch.times - t)))]
        jobs.append((z, nearest.start, task.head, branch.mode if t >= task.path_steps else None))
        curvatures.append(nearest.curvature)
    for t, stage, curvature in zip(new, run(evaluate, jobs), curvatures):
        known[t] = stage and replace(stage, curvature=curvature)
    return replace(branch, times=np.array(times), stages=[known[t] for t in times])


def wide_gaps(branch: Branch) -> np.ndarray:
    """Marks where the field on the tip magnet, or the magnet itself, changes too much between two stages. There
    a plan could jump from repelling to attracting without anything checking the tip."""
    angle = np.arccos(np.clip([s.a for s in branch.stages], -1, 1))
    travel = np.linalg.norm(np.diff([s.pose[:3, 3] for s in branch.stages], axis=0), axis=1)
    return (np.diff(branch.times) > 1) & ((np.abs(np.diff(angle)) > MAX_FIELD_TURN) | (travel > MAX_TRAVEL_M))


def add_stages(branch: Branch, task, run=map) -> Branch:
    """Puts stages into the wide gaps. Where the beam has no stable shape yet, the gap stays for the next try."""
    failed = set()
    while all(s is not None for s in branch.stages):
        middle = (branch.times[:-1] + branch.times[1:])[wide_gaps(branch)] // 2
        middle = set(middle.tolist()) - failed
        if not middle:
            break
        filled = fill_in(branch, sorted({*branch.times.tolist(), *middle}), task, run)
        failed |= {int(t) for t, s in zip(filled.times, filled.stages) if s is None}
        solved = [s is not None for s in filled.stages]
        branch = replace(filled, times=filled.times[solved], stages=[s for s in filled.stages if s is not None])
    return branch


def for_task(branch: Branch, task, run=map) -> Branch:
    """A plan from step 0 as a first guess for another task: another tip path, or no head."""
    times = task.stage_times(0)
    times = sorted({*times.tolist(), *(t for t in branch.times.tolist() if t <= times[-1])})
    jobs = [(s.z, s.start, task.head, branch.mode if t >= task.path_steps else None) for t, s in zip(times, fill_in(branch, times, task, run).stages)]
    return Branch(branch.mode, np.array(times), list(run(evaluate, jobs)))


def converge(branch: Branch, now, z0, v_prev, task, iterations=240, run=map) -> Branch:
    """SQP until nothing more is gained, with stages added on the way wherever they are needed."""
    for _ in range(iterations // 8):
        before = branch.cost
        branch = improve(add_stages(branch, task, run), now, z0, v_prev, task, 8, run=run)
        if branch.cost == before:
            break
    if np.isfinite(branch.cost) and wide_gaps(branch).any():               # something in between that was never solved
        branch.cost = np.inf
    return branch


def advance(branch: Branch, now, task, reach=None) -> Branch:
    """The same plan one step later: stages in the past drop out and new ones come in at the far end."""
    times = {*task.stage_times(now, reach).tolist(), *(t for t in branch.times.tolist() if t > now and reach is None)}
    branch = add_stages(fill_in(branch, sorted(times), task), task)
    return replace(branch, trust=min(1.0, 2.0 * branch.trust), history=[])


# ---------------------------------------------------------------------------
# From a route on the map to a branch
# ---------------------------------------------------------------------------
BRANCHES = ("repel", "attract")      # not "torque", which always ends on the border to one of these (see the guide)


def can_reach(job) -> bool:
    """Whether the arm gets the magnet to a pose with the tool upright, or closer than 10 mm to it."""
    q = joints_near(*job, 0.01, 60)
    return q is not None and np.all(np.abs(q[:5]) <= JOINT_LIMIT[:5])


def best_routes(routes: Routes, start: int, tip_laterals, kinds=BRANCHES) -> dict:
    """Mode -> (cost, route) for the cheapest route to each kind of final pose that can be reached in time.
    The repel branch keeps repelling from the starting side all the way; the others are free until the end."""
    found, free = {}, routes.costs(start, tip_laterals)
    turned = (routes.a > -0.3) | (routes.position[:, 1] < 0.0)
    for mode in kinds:
        cost = routes.costs(start, tip_laterals, turned) if mode == "repel" else free
        total = cost[-1] + END_WEIGHT * routes.stage_cost
        total[np.abs(routes.tip - tip_laterals[-1]) > 0.0016] = np.inf
        ends = np.flatnonzero(conf.MODES[mode](routes.a) & np.isfinite(total))
        if len(ends):
            end = ends[np.argmin(total[ends])]
            found[mode] = (float(total[end]), routes.trace(cost, int(end)))
    return found


def smooth_poses(routes: Routes, route, steps, head, window=13):
    """Pose at every step along a route: (position, dipole, L_inner, L_outer) with corners rounded off, and u."""
    t, i = np.array([a for a, _ in route]), np.array([b for _, b in route])
    columns = np.column_stack([routes.position[i], routes.dipole[i], routes.L_inner[i], routes.L_outer[i]])
    fine = np.arange(steps + 1)
    x = np.column_stack([np.interp(fine, t, c) for c in columns.T])
    padded = np.vstack([np.tile(x[0], (window // 2, 1)), x, np.tile(x[-1], (window // 2, 1))])
    x = np.column_stack([np.convolve(c, np.ones(window) / window, "valid") for c in padded.T])
    for row in x:
        if head is not None:
            distance, normal = head.distance(row[:3])
            row[:3] += max(0.0, head.clearance + 2 * LIMIT_MARGIN_M - distance) * normal
        row[:3] *= max(1.0, (mpc.R_KEEPOUT_M + 2 * LIMIT_MARGIN_M) / np.linalg.norm(row[:3]))
        row[3:6] /= np.linalg.norm(row[3:6])
    return x, routes.u[i[np.argmin(np.abs(fine[:, None] - t[None]), axis=1)]]


def joint_path(poses, q0):
    """Joints along a route. A first guess may be 20 mm off where the arm cannot quite reach; the SQP repairs that."""
    q, out = q0, []
    for row in poses:
        q = joints_near(q, row[:3], row[3:6], 0.02, 30)
        if q is None:
            return None
        out.append(q)
    return np.array(out)


def within_speed(Z, z0, dt):
    """The closest plan to Z that the joints can follow."""
    M, n = Z.shape
    back = sp.kron(sp.diags([np.ones(M), -np.ones(M - 1)], [0, -1]), sp.eye(n))
    first, limit = np.r_[z0 / STEP_LIMIT, np.zeros((M - 1) * n)], 0.98 * np.repeat(dt, n)
    return solve_qp(sp.eye(M * n), -(Z / STEP_LIMIT).reshape(-1), back, first - limit, first + limit).reshape(M, n) * STEP_LIMIT


def make_branch(mode, routes, route, now, z0, v_prev, task, iterations, run=map) -> Branch | None:
    """A route from the map as joint motions from z0 at step `now`, improved by SQP."""
    times = task.stage_times(now)
    poses, u = smooth_poses(routes, route, times[-1] - now, task.head)
    q = joint_path(poses, z0[:6])
    if q is None:
        return None
    pick = times - now
    Z = within_speed(np.clip(np.column_stack([q, poses[:, 6:]])[pick], Z_MIN, Z_MAX), z0, np.diff(np.r_[now, times]).astype(float))
    stages = list(run(evaluate, [(z, u[j], task.head, mode if t >= task.path_steps else None) for z, j, t in zip(Z, pick, times)]))
    solved = np.array([s is not None for s in stages])                     # leave out a first guess without a stable shape
    if not solved[-1]:
        return None
    return converge(Branch(mode, times[solved], [s for s in stages if s is not None]), now, z0, v_prev, task, iterations, run)


def tip_path(start_lateral, end_lateral, path_steps):
    """Tip target at each step: a straight line with trapezoidal speed, then held."""
    s = mpc.trapezoid_arclength_fraction(np.linspace(0, 1, path_steps + 1), mpc.TRAPEZOID_ACCEL_FRACTION)
    lateral = np.r_[start_lateral + (end_lateral - start_lateral) * s, np.full(HOLD, end_lateral)]
    return to_world(np.column_stack([np.full(len(lateral), hm.TIP_FORWARD_M), lateral, np.zeros(len(lateral))])), lateral


# ---------------------------------------------------------------------------
# What is recorded: energies, and how much each one stiffens the tip
# ---------------------------------------------------------------------------
ENERGIES = ("bending, inner catheter", "bending, outer catheter", "inner tip magnet", "outer tip magnet", "between tip magnets", "weight")


def energies(cfg: an.Configuration) -> list[float]:
    """The parts of the total energy (J), in the order of ENERGIES. Their sum is cfg.energy()."""
    strain2, loads = cfg.h[:, None] * cfg.u**2, [load.energy for load in cfg.loads]
    return [0.5 * np.sum(strain2 * an._K_INNER), 0.5 * np.sum(strain2[:an.N_OVERLAP] * an._K_OUTER), *loads[:3], sum(loads[3:])]


def stiffness_parts(cfg: an.Configuration) -> tuple[np.ndarray, list[float]]:
    """The tip's weakest direction, and what each energy adds to its stiffness there (N/m).

    Moving the tip by 1 m along e bends the beam by w = k H^-1 S'e, and k = w'H w. H is a sum over the
    energies, so k splits into w'H_i w without any remainder."""
    S, H = cfg.tip_strain_jacobian()[:3], cfg.hessian()
    e = np.linalg.eigh(S @ np.linalg.solve(H, S.T))[1][:, -1]
    w = np.linalg.solve(H, S.T @ e)
    w /= e @ S @ w
    bend2 = cfg.h[:, None] * w.reshape(-1, 3) ** 2
    inner, outer = np.sum(bend2 * an._K_INNER), np.sum(bend2[:an.N_OVERLAP] * an._K_OUTER)
    loads, parts = cfg.loads, [inner, outer]
    for some in (loads[:1], loads[1:2], loads[2:3], loads[3:]):
        cfg.loads = some
        parts.append(w @ cfg.hessian() @ w - inner - outer)
    cfg.loads = loads
    return e, [float(x) for x in parts]


def energy_well(z, u, reach=0.025, step=0.0005) -> dict:
    """Energies (uJ, against the stable shape) with the inner tip pushed along its weakest direction and the rest of the
    beam free to follow. It ends where the tip can no longer be held, or after `reach`."""
    r, m, _ = magnet_pose(z[:6])
    start = an.solve(z[6], z[7], r, m, SCENE.p0, SCENE.q0, u).configuration
    e, n = stiffness_parts(start)[0], start.u.size
    e = e if e @ SCENE.lateral >= 0 else -e
    here, rows = np.array(energies(start)), {0.0: [0.0] * len(ENERGIES)}
    for sign in (1, -1):
        bend, force = start.u.reshape(-1), 0.0
        for push in sign * step * np.arange(1, int(reach / step) + 1):
            for _ in range(40):                                            # Newton on the shape and the force that holds the tip
                cfg = an.Configuration(bend, z[6], z[7], r, m, SCENE.p0, start.R[0])
                tip, parts = cfg.tips[0], energies(cfg)
                D = e @ cfg.lever(tip, 0, an.N_SEG)
                cfg.loads = cfg.loads + [an.Force(an.INNER.node, tip, force * e)]
                miss, H = np.r_[cfg.gradient(), e @ (tip - start.tips[0]) - push], cfg.hessian()
                scale = np.r_[1.0 / np.sqrt((cfg.h[:, None] * an.K_SEG).reshape(-1)), 1e-4]
                move = -scale * np.linalg.solve(scale[:, None] * np.block([[H, -D[:, None]], [D[None], np.zeros((1, 1))]]) * scale, scale * miss)
                size = np.abs(move[:n]).max()
                if size < 1e-6 and abs(miss[-1]) < 1e-9:
                    break
                bend, force = bend + min(1.0, 8.0 / size) * move[:n], force + min(1.0, 8.0 / size) * move[-1]
            free = np.linalg.qr(D[:, None], mode="complete")[0][:, 1:]
            if size >= 1e-6 or np.linalg.eigvalsh(free.T @ H @ free)[0] <= 0:
                break
            rows[push] = (1e6 * (np.array(parts) - here)).tolist()
    pushed = sorted(rows)
    return {"push_mm": [1e3 * x for x in pushed], "energy_uJ": [rows[x] for x in pushed], "direction": (AXES @ e).tolist()}


def record(log, now, z, u, task: Task) -> np.ndarray:
    """Solves the beam at the real state, stores everything the figures need, and returns the strains."""
    r, m, tool = magnet_pose(z[:6])
    solution = an.solve(z[6], z[7], r, m, SCENE.p0, SCENE.q0, u)
    if not solution.converged:
        raise RuntimeError(f"step {now}: the beam has no stable shape")
    cfg = solution.configuration
    e, parts = stiffness_parts(cfg)
    joints = to_local(arm(z[:6]).link_points_R_m)
    skin = lambda p: 1e3 * hm.HEAD.distance(p)[0]
    values = {
        "z": z, "magnet_mm": 1e3 * to_local(r), "dipole": AXES @ m / np.linalg.norm(m), "tool": AXES @ tool,
        "beam_mm": 1e3 * to_local(cfg.p), "tip_mm": 1e3 * to_local(cfg.tips[0]), "u": solution.u_flat,
        "error_mm": 1e3 * np.linalg.norm(cfg.tips[0] - task.reference(now)), "k": conf.tip_stiffness(cfg),
        "weakest_direction": AXES @ e, "alignment": conf.alignment(cfg.loads[0]), "stiffness_ratio": solution.stiffness_ratio,
        "energy_uJ": 1e6 * np.array(energies(cfg)), "total_uJ": 1e6 * cfg.energy(), "stiffness_parts": parts,
        "skin_mm": skin(to_local(r)), "insertion_mm": 1e3 * np.linalg.norm(r - SCENE.p0),
        "tool_skin_mm": min(skin(to_local(r - x * tool)) for x in np.linspace(0.02, _TOOL[2, 3], 15)),
        "arm_skin_mm": min(skin(a + f * (b - a)) for a, b in zip(joints[:-1], joints[1:]) for f in np.linspace(0, 1, 6)),
    }
    for key, value in values.items():
        log.setdefault(key, []).append(np.asarray(value).tolist())
    return solution.u_flat


# ---------------------------------------------------------------------------
# Closed loop
# ---------------------------------------------------------------------------
def simulate(task: Task, z0, u0, branches: dict | None, routes: Routes, laterals, reach=None) -> dict:
    """Runs the MPC to the end of the hold. `branches` are the plans made at the start, by mode. With
    `reach` it is a plain MPC that looks that many steps ahead and has no branches."""
    z, u, v_prev, log, choices = np.array(z0), u0, np.zeros(mpc.NZ), {}, []
    if reach is None:
        active = min(branches.values(), key=lambda b: b.cost)
    else:
        still = evaluate((z, u, task.head, None))
        active = Branch(None, task.stage_times(0, reach), [still] * reach)
    seconds = []
    for now in range(task.path_steps + HOLD):
        u = record(log, now, z, u, task)
        log.setdefault("mode", []).append(active.mode)
        clock = time.perf_counter()
        if now:
            active = advance(active, now, task, reach)
        active = improve(active, now, z, v_prev, task, attempts=1)
        if active.parts and active.parts["tracking"] > 0.05:                     # the tip is hard to hold here: try harder
            active = improve(active, now, z, v_prev, task, 3)
        if reach is None and now and now % RECHECK == 0 and now < task.path_steps:
            position, dipole = np.array(log["magnet_mm"][-1]) / 1e3, np.array(log["dipole"][-1])
            tips = laterals[np.minimum(now + np.arange(task.path_steps + HOLD - now + 1), len(laterals) - 1)]
            found = best_routes(routes, routes.nearest(position, dipole, z[7], tips[0]), tips, branches)
            choices.append({"step": now, "map_cost": {mode: c for mode, (c, _) in found.items()}, "active": active.mode,
                            "active_cost": active.cost})
            best = min(found, key=lambda mode: found[mode][0], default=active.mode)
            if best != active.mode and (active.mode not in found or found[best][0] < (1 - SWITCH_GAIN) * found[active.mode][0]):
                other = make_branch(best, routes, found[best][1], now, z, v_prev, task, 20)
                if other is not None and other.cost < (1 - SWITCH_GAIN) * active.cost:
                    choices[-1]["switched_to"], choices[-1]["new_cost"] = best, other.cost
                    active = other
        seconds.append(time.perf_counter() - clock)
        if not np.isfinite(active.cost):
            log["lost_at"] = now
            break
        first = active.stages[0]
        v_prev, z = first.z - z, first.z
    record(log, len(log["k"]), z, u, task)
    log["mode"].append(active.mode)
    return {**log, "choices": choices, "seconds_per_step": seconds, "path_steps": task.path_steps, "head": task.head is not None}


def planned(branch: Branch) -> dict:
    """A plan in the form the figures use."""
    poses = [magnet_pose(s.z[:6]) for s in branch.stages]
    return {"mode": branch.mode, "cost": branch.cost, "parts": branch.parts, "steps": branch.times.tolist(),
            "iterations": len(branch.history) - 1, "k": [float(np.exp(s.log_k)) for s in branch.stages],
            "alignment": [float(s.a) for s in branch.stages],
            "magnet_mm": [(1e3 * to_local(r)).tolist() for r, _, _ in poses],
            "dipole": [(AXES @ m / np.linalg.norm(m)).tolist() for _, m, _ in poses]}


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------
START_MM, START_MODE = np.array([169.0, 84.0, 0.0]), "repel"         # beside the head, level with the catheter
END_LATERAL_M = -0.012                                              # the tip starts straight and moves away from the magnet
PATHS = {"slow": 192, "fast": 48}                                   # steps the tip takes to get there
TIME_SCAN = (160, 128, 112, 96, 80, 64, 48)                         # other path lengths, to see when each branch is the best
POSTURES = np.radians([[111, -48, 62, 77, 90, 26], [111, -70, 96, -116, -90, -154]])   # arm over the head, tool down
RUNS = {   # name: (path, head, branches the MPC may use: all, only the best, or only the other one of the two; steps ahead)
    "Head, MPC's choice": ("slow", True, "all", None),
    "Head, other solution": ("slow", True, "other", None),
    "Head, fast path, MPC's choice": ("fast", True, "all", None),
    "No head, MPC's choice": ("slow", False, "all", None),
    "No head, other solution": ("slow", False, "other", None),
    "Head, plain MPC": ("slow", True, None, mpc.HORIZON),
    "No head, plain MPC": ("slow", False, None, mpc.HORIZON),
}


def start_pose(routes: Routes) -> int:
    here = np.linalg.norm(routes.position - START_MM / 1e3, axis=1) < 2e-3
    options = np.flatnonzero(here & (np.abs(routes.tip) < 1e-9) & [conf.MODES[START_MODE](a) for a in routes.a])
    return int(options[np.argmax(routes.k[options])])


def start_joints(routes: Routes, start: int, found: list) -> np.ndarray:
    """The arm posture for the start pose that stays inside the joint limits along every route, with least travel."""
    options = []
    for posture in POSTURES:
        for turn in np.radians(np.arange(-180, 181, 60)):
            q = joints_near(posture + np.r_[np.zeros(5), turn], routes.position[start], routes.dipole[start])
            if q is not None and np.abs(q - posture)[:5].max() < 0.7:
                options += [q + np.r_[np.zeros(5), w] for w in (-2 * np.pi, 0.0, 2 * np.pi) if abs(q[5] + w) <= 2 * np.pi]
    scores = []
    for q0 in options:
        paths = [joint_path(smooth_poses(routes, route, route[-1][0], hm.HEAD)[0][::4], q0) for route in found]
        if any(path is None for path in paths):
            scores.append((np.inf, np.inf))
            continue
        beyond = max(np.maximum(np.abs(path) - JOINT_LIMIT, 0.0).max() for path in paths)
        scores.append((round(beyond, 3), sum(np.abs(np.diff(path, axis=0)).sum() for path in paths)))
    return options[min(range(len(options)), key=lambda i: scores[i])]


def costs_by_time(plans, routes, start, z0, run) -> dict:
    """How the choice depends on the time there is: the cost of each kind of plan with the tip path made shorter and shorter. It is
    the better of two: the plan for the next longer path, made shorter, and a new one from the map."""
    costs, v = {mode: {PATHS["slow"]: b.cost} for mode, b in plans.items()}, np.zeros(mpc.NZ)
    for mode, branch in plans.items():
        for steps in TIME_SCAN:
            path, laterals = tip_path(0.0, END_LATERAL_M, steps)
            task, found = Task(path, steps, hm.HEAD), best_routes(routes, start, laterals, [mode])
            tries = [branch and converge(for_task(branch, task, run), 0, z0, v, task, 80, run),
                     found and make_branch(mode, routes, found[mode][1], 0, z0, v, task, 240, run)]
            tries = [b for b in tries if b and np.isfinite(b.cost) and b.parts["limits"] + b.parts["tracking"] <= 0.1]
            branch = min(tries, key=lambda b: b.cost, default=None)
            costs[mode][steps] = branch.cost if branch else np.inf
        print(f"Cost of {mode} by path length: " + ", ".join(f"{t}: {c:.2f}" for t, c in costs[mode].items()), flush=True)
    return costs


def _simulate(job):
    name, arguments = job
    return name, simulate(*arguments)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    maps = {True: Routes("head"), False: Routes("no_head")}
    paths = {name: tip_path(0.0, END_LATERAL_M, steps) for name, steps in PATHS.items()}
    with Pool(12) as pool:
        run = lambda f, jobs: pool.map(f, jobs, chunksize=2)
        for m in maps.values():
            m.usable = np.array(pool.map(can_reach, [(POSTURES[0], p, d) for p, d in zip(m.position, m.dipole)], chunksize=100))
        routes = maps[True]
        start = start_pose(routes)
        starts = {True: start, False: maps[False].nearest(routes.position[start], routes.dipole[start], routes.L_outer[start], 0.0)}
        found = {(path, head): best_routes(maps[head], starts[head], paths[path][1]) for path, head in dict.fromkeys(run_[:2] for run_ in RUNS.values())}
        q0 = start_joints(routes, start, [route for (_, head), by_mode in found.items() if head for _, route in by_mode.values()])
        z0, u0 = np.r_[q0, routes.L_inner[start], routes.L_outer[start]], routes.u[start]
        print("\nThe arm reaches " + " and ".join(f"{m.usable.sum()} of the {len(m.k)} poses with{'' if head else 'out'} a head" for head, m in maps.items())
              + f".\nStart: magnet at "
              f"{np.round(1e3 * routes.position[start])} mm, alignment {routes.a[start]:+.2f}, tip stiffness {routes.k[start]:.4f} N/m, "
              f"joints {np.round(np.degrees(q0))} deg", flush=True)

        plans, clock = {}, time.perf_counter()
        for (path, head), by_mode in found.items():
            task = Task(paths[path][0], PATHS[path], hm.HEAD if head else None)
            plans[path, head] = {}
            for mode, (map_cost, route) in by_mode.items():
                branch = make_branch(mode, maps[head], route, 0, z0, np.zeros(mpc.NZ), task, 240, run)
                if not head and mode in plans.get((path, True), {}):       # the plan with the head is allowed without it as well
                    other = converge(for_task(plans[path, True][mode], task, run), 0, z0, np.zeros(mpc.NZ), task, run=run)
                    branch = min((b for b in (branch, other) if b is not None), key=lambda b: b.cost)
                if branch is None or not np.isfinite(branch.cost):
                    continue
                plans[path, head][mode] = branch
                k, miss = np.exp([s.log_k for s in branch.stages]), np.array([s.tip for s in branch.stages]) - task.reference(branch.times)
                print(f"{path} path, {'head' if head else 'no head':7s} {mode:8s} map cost {map_cost:.2f}, cost {branch.cost:.3f} after "
                      f"{len(branch.history) - 1} iterations (stability {branch.parts['stability']:.2f}, effort "
                      f"{branch.parts['effort'] + branch.parts['smoothness']:.2f}, tracking {branch.parts['tracking']:.3f}) | tip stiffness "
                      f"{k[0]:.4f} -> {k[-1]:.4f}, lowest {k.min():.4f} N/m | worst tip error {1e3 * np.linalg.norm(miss, axis=1).max():.3f} mm", flush=True)
        print(f"All plans: {time.perf_counter() - clock:.0f} s", flush=True)

        clock = time.perf_counter()
        by_time = costs_by_time(plans["slow", True], routes, start, z0, run)
        print(f"Path lengths: {time.perf_counter() - clock:.0f} s", flush=True)

        jobs = []
        for name, (path, head, allowed, reach) in RUNS.items():
            task, branches = Task(paths[path][0], PATHS[path], hm.HEAD if head else None), None
            if allowed:
                by_cost = sorted(plans[path, head], key=lambda mode: plans[path, head][mode].cost)
                keep = by_cost if allowed == "all" else [{"attract": "repel", "repel": "attract"}[by_cost[0]]]
                branches = {mode: plans[path, head][mode] for mode in keep}
            jobs.append((name, (task, z0, u0, branches, maps[head], paths[path][1], reach)))
        clock = time.perf_counter()
        results = dict(pool.imap_unordered(_simulate, jobs, chunksize=1))
        print(f"All closed loops: {time.perf_counter() - clock:.0f} s\n")

    for name in RUNS:
        log = results[name]
        k, e, a, m = (np.array(log[key]) for key in ("k", "error_mm", "alignment", "magnet_mm"))
        print(f"{name:30s} {str(log['mode'][-1]):8s} {'LOST at ' + str(log['lost_at']) if 'lost_at' in log else 'tracks'}: error {e.mean():.3f} / "
              f"{e.max():.3f} mm | tip stiffness {k[0]:.4f} -> {k[-1]:.4f}, mean {k.mean():.4f}, lowest {k.min():.4f} (step {k.argmin()}) | "
              f"lowest stiffness ratio {min(log['stiffness_ratio']):.2f} | "
              f"alignment {a[0]:+.2f} -> {a[-1]:+.2f} | magnet {np.round(m[0])} -> {np.round(m[-1])}, highest {m[:, 2].max():.0f} | skin "
              f"{min(log['skin_mm']):.2f}, tool {min(log['tool_skin_mm']):.1f}, arm {min(log['arm_skin_mm']):.0f}, insertion point "
              f"{min(log['insertion_mm']):.2f} mm | {np.mean(log['seconds_per_step']):.2f} s per step"
              + "".join(f" | step {c['step']}: switched to {c['switched_to']}" for c in log["choices"] if "switched_to" in c))
    (OUT_DIR / "multibranch.json").write_text(json.dumps({
        "p0": SCENE.p0.tolist(), "axes": AXES.tolist(), "energies": ENERGIES, "runs": results, "cost_by_path_steps": by_time,
        "wells": {name: {end: energy_well(np.array(log["z"][j]), np.array(log["u"][j])) for end, j in (("start", 0), ("end", -1))}
                  for name, log in results.items()},
        "plans": {f"{path}, {'head' if head else 'no head'}": {mode: {**planned(b), "map_cost": found[path, head][mode][0]} for mode, b in by_mode.items()}
                  for (path, head), by_mode in plans.items()},
        "head": {"centre_mm": [1e3 * c for c in hm.HEAD.centre], "semi_axes_mm": [1e3 * a for a in hm.HEAD.semi_axes],
                 "clearance_mm": 1e3 * hm.HEAD.clearance},
        "paths": {name: {"steps": PATHS[name], "lateral_mm": (1e3 * laterals).tolist()} for name, (_, laterals) in paths.items()}}))
    print(f"Wrote {OUT_DIR / 'multibranch.json'}")


if __name__ == "__main__":
    main()
