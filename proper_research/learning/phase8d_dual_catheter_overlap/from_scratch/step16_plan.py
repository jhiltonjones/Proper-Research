"""Step 16. A plan over the whole path, made by SQP (sequential quadratic programming): take the slopes at
every stage of the plan, solve a QP for the best change of all stages, keep the change if the real cost
falls, and repeat. And the MPC that follows such a plan."""
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

from step10_arm import arm
from step11_limits import MAGNET_STEP, STEP, Z_MAX, Z_MIN
from step12_qp import solve_qp
from step14_state import BELIEF, HOLD, Path, look, slopes
from step15_linear import (KNEE, PRICE_RATIO, W_RATE, W_SPEED, W_STABLE, W_TRACK, LinearController, RealBeam,
                           pull, run)

END_WEIGHT = 24  # the last stage counts for this many steps more: for the time after the plan
PRICES = 1.0, 1000.0  # for breaking a limit of the robot: a low one, and one that no plan can pay
LOOSE = 0.01  # part of the weight of the tip error with which a new plan begins
KEPT = 0.05  # units (of 5 mm, or of one step) by which a plan may break them, in all


@dataclass
class Plan:
    path: Path
    times: np.ndarray  # the steps at which it has a stage
    states: list       # and the robot and the beam there
    name: str = "local plan"
    bends: list = None  # what was learnt about the curvature at each stage
    trust: float = 1.0  # most change of a stage in one iteration, in units of STEP
    price: float = PRICES[0]
    tight: float = 1.0  # the weight of the tip error is this times W_TRACK
    cost: float = np.inf
    parts: dict = field(default_factory=dict)

    def __post_init__(self):
        self.bends = self.bends or [None] * len(self.states)


def stage_times(path, now):
    """Every one of the next 6 steps, then every 8th up to 64 steps ahead, and then every 16th until the
    end of the hold."""
    end = 16 * int(np.ceil((max(path.steps, now) + HOLD) / 16))
    later = np.arange(now + 7, end + 1)
    return np.r_[now + np.arange(1, 7), later[(later % 16 == 0) | (later % 8 == 0) & (later <= now + 64)]]


def travel(states, z):
    """How far the magnet moves and turns on the way to each stage (M, 6), in units of its limits for one
    step."""
    poses = [arm(z[:6])[:2], *(s.magnet for s in states)]
    way = lambda a, b: np.r_[b[0] - a[0], Rotation.from_matrix(b[1] @ a[1].T).as_rotvec()]
    return np.array([way(a, b) for a, b in zip(poses, poses[1:])]) / MAGNET_STEP


def within_speed(Z, z, dt):
    """The motion through the stages Z (M, 8), dt steps apart, starting at z, held back wherever it is faster
    than the robot."""
    out = []
    for new, steps in zip(Z, dt):
        z = z + np.clip(new - z, -steps * STEP, steps * STEP)
        out.append(z)
    return np.array(out)


def cost_of(plan, states, now, z, v_last):
    """What a plan with these states costs, and the parts of it."""
    if any(s is None for s in states):  # the beam has no stable shape at some stage
        return np.inf, {}
    dt = np.diff(np.r_[now, plan.times]).astype(float)
    weight = dt + END_WEIGHT * (plan.times == plan.times[-1])
    v = np.diff(np.vstack([z, *(s.z for s in states)]), axis=0) / dt[:, None]
    miss = np.linalg.norm(np.array([s.tip for s in states]) - plan.path.goal(plan.times), axis=1)
    small = np.minimum(miss, KNEE)
    broken = np.maximum(-np.array([s.margins for s in states]), 0.0)
    robot = broken[:, :-2].sum() + np.maximum(np.abs(travel(states, z)) - dt[:, None], 0.0).sum()
    changes = np.diff(np.vstack([v_last, v]), axis=0)
    parts = {"tracking": plan.tight * W_TRACK * weight @ (small * (2.0 * miss - small)),
             "stability": W_STABLE * weight @ np.array([s.log_k**2 for s in states]),
             "motion": W_SPEED * dt @ np.sum(v**2, axis=1) + W_RATE * np.sum(changes**2),
             "limits": PRICE_RATIO * broken[:, -2:].sum() + plan.price * robot}
    return sum(parts.values()), {**parts, "robot": robot}


def diagonal(blocks):
    return sp.block_diag([sp.csr_matrix(block) for block in blocks])


def best_change(plan, now, z, v_last):
    """The change of every stage (M, 8) that costs least if all curves are straight, and by how much the cost
    should then fall."""
    states, M = plan.states, len(plan.states)
    dt = np.diff(np.r_[now, plan.times]).astype(float)
    weight = dt + END_WEIGHT * (np.arange(M) == M - 1)
    Z = np.array([s.z for s in states])
    v = np.diff(np.vstack([z, Z]), axis=0) / dt[:, None]
    miss = np.array([s.tip for s in states]) - plan.path.goal(plan.times)
    # Unknown: x, the changes of all stages, in units of STEP
    back = sp.diags([np.ones(M), -np.ones(M - 1)], [0, -1], shape=(M, M))
    V = sp.kron(sp.diags(1.0 / dt) @ back, sp.diags(STEP)).tocsr()  # x -> changes of the speeds
    A = sp.kron(back, sp.eye(8)) @ V  # x -> changes of the changes of speed
    VW = V.T @ sp.diags(np.repeat(W_SPEED * dt, 8))
    q = VW @ v.reshape(-1) + W_RATE * A.T @ (v - np.vstack([v_last, v[:-1]])).reshape(-1)
    blocks, force = [], plan.tight * W_TRACK * weight * pull(miss)
    for j, (s, bend) in enumerate(zip(states, plan.bends)):
        J, g = s.tip_slope * STEP, s.log_k_slope * STEP
        bent = W_STABLE * np.outer(g, g) if bend is None else 0.5 * bend
        blocks.append(force[j] * J.T @ J + weight[j] * bent)
        q[8 * j:8 * j + 8] += force[j] * miss[j] @ J + weight[j] * W_STABLE * s.log_k * g
    P = (VW @ V + W_RATE * A.T @ A + diagonal(blocks)).tocsr()
    # Hard limits: the speeds, then the range of z together with the trust box
    hard = sp.vstack([sp.kron(back, sp.eye(8)), sp.eye(8 * M)])
    gone, speed = (np.diff(np.vstack([z, Z]), axis=0) / STEP).reshape(-1), np.repeat(dt, 8)
    room = lambda bound: ((bound - Z) / STEP).reshape(-1)
    least = np.r_[-speed - gone, np.maximum(-plan.trust, room(Z_MIN))]
    most = np.r_[speed - gone, np.minimum(plan.trust, room(Z_MAX))]
    # Soft limits, times their prices: the speed of the magnet, and all others
    prices = np.r_[np.full(len(states[0].margins) - 2, plan.price), PRICE_RATIO, PRICE_RATIO]
    turning = diagonal([plan.price * s.magnet_slope * STEP / MAGNET_STEP[:, None] for s in states])
    others = diagonal([prices[:, None] * s.margin_slopes * STEP for s in states])
    soft = sp.vstack([sp.kron(back, sp.eye(6)) @ turning, others]).tocsr()
    gone, speed = plan.price * travel(states, z).reshape(-1), plan.price * np.repeat(dt, 6)
    low = np.r_[-speed - gone, np.concatenate([-prices * s.margins for s in states])]
    high = np.r_[speed - gone, np.full(M * len(prices), np.inf)]
    x = solve_qp(2.0 * P, 2.0 * q, sp.vstack([hard, soft]).tocsr(), np.r_[least, low], np.r_[most, high],
                 np.r_[np.zeros(16 * M), np.ones(len(low))], band=23)
    if x is None:
        return None, 0.0
    broken = lambda rows: np.sum(np.maximum(low - rows, 0.0) + np.maximum(rows - high, 0.0))
    return x.reshape(M, 8) * STEP, broken(np.zeros(len(low))) - broken(soft @ x) - x @ (P @ x) - 2.0 * q @ x


def learn_bend(bend, old, new, miss, tight, trusted):
    """How the slope of (stability term + tracking term) changes with z at one stage, from the slopes
    before and after a step: a damped BFGS update. Without it the QP takes the curves to be straight, and
    only very short steps work."""
    force = 2.0 * tight * W_TRACK * miss * min(1.0, KNEE / max(np.linalg.norm(miss), 1e-12))
    slope = lambda s: (2.0 * W_STABLE * s.log_k * s.log_k_slope + force @ s.tip_slope) * STEP
    x, y = (new.z - old.z) / STEP, slope(new) - slope(old)
    B = None if bend is None else trusted * bend
    if np.linalg.norm(x) < 3e-3:
        return B
    if B is None:
        B = max(x @ y / (x @ x), 0.1 * np.linalg.norm(y) / np.linalg.norm(x)) * np.eye(8)
    Bx = B @ x
    if x @ y < 0.2 * x @ Bx:  # keeps B positive definite, so that the QP has one solution
        y = Bx + 0.8 * x @ Bx / (x @ Bx - x @ y) * (y - Bx)
    return B - np.outer(Bx, Bx) / (x @ Bx) + np.outer(y, y) / (x @ y)


def improve(plan, now, z, v_last, iterations=1, attempts=6, belief=BELIEF):
    """SQP iterations. A step is taken only if the real cost falls. If it does not, the next one is
    shorter."""
    plan = replace(plan)
    plan.cost, plan.parts = cost_of(plan, plan.states, now, z, v_last)
    done, left = 0, attempts * iterations
    while done < iterations and left and np.isfinite(plan.cost):
        left -= 1
        change, expected = best_change(plan, now, z, v_last)
        if change is not None and expected < 2e-5 * plan.cost:  # nothing more to gain
            break
        cost = np.inf
        if change is not None:
            states = [look(s.z + d, s.u, belief) for s, d in zip(plan.states, change)]
            cost, parts = cost_of(plan, states, now, z, v_last)
        if not cost < plan.cost:
            plan.trust = max(0.35 * plan.trust, 0.01)
            continue
        good = (plan.cost - cost) / expected  # 1 if the QP was right about the gain
        miss = np.array([s.tip for s in states]) - plan.path.goal(plan.times)
        states = [slopes(s) for s in states]
        both = zip(plan.bends, plan.states, states, miss)
        plan.bends = [learn_bend(*stage, plan.tight, np.clip(2.0 - good, 0.25, 1.0)) for stage in both]
        change = 2.0 if good > 0.5 else 0.5 if good < 0.1 else 1.0
        plan.trust = float(np.clip(change * plan.trust, 0.01, 4.0))
        plan.states, plan.cost, plan.parts, done = states, cost, parts, done + 1
    return plan


def settle(plan, now, z, v_last, iterations=200, belief=BELIEF):
    """SQP until 8 iterations gain little. First with a low weight on the tip error: near a curved path only
    short steps keep the tip on it, and a new plan has a long way to go. Then with the full weight; and if the
    plan still breaks a limit of the robot, at the high price."""
    rounds = (LOOSE, PRICES[0], 0.02), (1.0, PRICES[0], 0.005), (1.0, PRICES[1], 0.005)
    for plan.tight, plan.price, gain in rounds:
        plan.bends, plan.trust, before = [None] * len(plan.states), 1.0, np.inf
        for _ in range(iterations // 8):
            plan = improve(plan, now, z, v_last, 8, 6, belief)
            if not plan.cost < (1.0 - gain) * before:
                break
            before = plan.cost
        if not np.isfinite(plan.cost) or plan.tight == 1.0 and plan.parts["robot"] < KEPT:
            break
    return plan


def usable(plan, belief=BELIEF):
    """Whether the plan keeps all limits, and the beam really takes these shapes when it goes through the plan
    in small steps."""
    if not np.isfinite(plan.cost) or plan.parts["limits"] > max(1.0, plan.price) * KEPT:
        return False
    beam, z = RealBeam(plan.states[0].z, plan.states[0].u, belief), plan.states[0].z
    for state, steps in zip(plan.states[1:], np.diff(plan.times)):
        for part in np.arange(1, steps + 1) / steps:
            beam.move(z + part * (state.z - z))
        z = state.z
        if beam.jumps or np.linalg.norm(beam.beam.tips[0] + belief.offset - state.tip) > 1e-4:
            return False
    return True


def plan_from(path, now, motion, strains, name, belief=BELIEF):
    """A plan from z at every step from `now` on (n, 8), with strains to start the beam solver from. None
    if the beam has no stable shape at some stage."""
    times = stage_times(path, now)
    states = [look(motion[i], strains[i], belief) for i in np.minimum(times - now, len(motion) - 1)]
    return None if any(s is None for s in states) else Plan(path, times, [slopes(s) for s in states], name)


def local_plan(path, z, u):
    """The plan that SQP finds from what the linear MPC with stability does."""
    log = run(LinearController(path, stable=True), path, RealBeam(z, u))
    return settle(plan_from(path, 0, log["z"], log["u"], "local plan"), 0, z, np.zeros(8))


class PlanController:
    """Follows one plan, and improves it by one SQP iteration at every step."""

    def __init__(self, path, plan):
        self.path, self.plan, self.v_last = path, plan, np.zeros(8)

    def refresh(self, plan, now, z, belief):
        """The plan as it is from here on: stages in the past drop out, new ones come in, and all are within
        reach from z."""
        times = np.array(sorted({*stage_times(self.path, now), *(t for t in plan.times if t > now)}))
        old = np.array([s.z for s in plan.states])
        Z = np.column_stack([np.interp(times, plan.times, old[:, i]) for i in range(8)])
        stages = []
        for t, new in zip(times, within_speed(Z, z, np.diff(np.r_[now, times]))):
            nearest = int(np.argmin(np.abs(plan.times - t)))
            state = plan.states[nearest]
            if state.beam.model is belief.model and np.abs(new - state.z).max() < 1e-12:
                state = replace(state, tip=state.beam.tips[0] + belief.offset)  # only this can be new
            else:
                state = look(new, state.u, belief)
                state = state and slopes(state)
            if state is not None:
                stages.append((t, state, plan.bends[nearest]))
        times, states, bends = zip(*stages)
        return replace(plan, times=np.array(times), states=list(states), bends=list(bends),
                       trust=min(1.0, 2.0 * plan.trust))

    def command(self, now, z):
        self.v_last = np.clip((self.plan.states[0].z - z) / (self.plan.times[0] - now), -STEP, STEP)
        return self.v_last

    def improved(self, plan, now, z, belief, iterations, attempts):
        plan = improve(self.refresh(plan, now, z, belief), now, z, self.v_last, iterations, attempts, belief)
        # it pays to break a limit of the robot now: raise the price
        if plan.price < PRICES[1] and plan.parts and plan.parts["robot"] > KEPT:
            plan.price = PRICES[1]
            plan = improve(plan, now, z, self.v_last, 3, 3, belief)
        return plan

    def step(self, now, z, u, belief=BELIEF):
        self.plan = self.improved(self.plan, now, z, belief, 1, 1)
        return self.command(now, z)


if __name__ == "__main__":
    from time import perf_counter

    from step15_linear import example, summary
    path, z, u = example()
    clock = perf_counter()
    plan = local_plan(path, z, u)
    parts = " + ".join(f"{plan.parts[k]:.2f} ({k})" for k in ("tracking", "stability", "motion", "limits"))
    print(f"local plan: cost {plan.cost:.2f} = {parts}")
    print(f"   k in the end {1e3 * np.exp(plan.states[-1].log_k):.1f} mN/m, usable: {usable(plan)}"
          f"  ({perf_counter() - clock:.0f} s)")
    clock = perf_counter()
    log = run(PlanController(path, plan), path, RealBeam(z, u))
    print(f"one-start nonlinear MPC: {summary(log)}  ({perf_counter() - clock:.0f} s)")
