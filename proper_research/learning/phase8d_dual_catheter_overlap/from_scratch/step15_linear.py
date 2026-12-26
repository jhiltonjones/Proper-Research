"""Step 15. The closed loop, and three controllers that follow the slopes of the model at the present state:

    inverse Jacobian         LinearController(path, horizon=1)
    linear MPC               LinearController(path, horizon=15)
    linear MPC, stability    LinearController(path, horizon=15, stable=True)
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

from step01_instrument import LIGHT
from step07_solve import solve
from step09_stability import alignment, tip_stiffness
from step10_arm import arm, theta_of
from step11_limits import HEAD, MAGNET_STEP, STEP, Z_MAX, Z_MIN, robot_margins
from step12_qp import solve_qp
from step14_state import BELIEF, PATHS, look, slopes

# weights: tip error^2 (m), change of z^2, change of that^2, (ln k)^2
W_TRACK, W_SPEED, W_RATE, W_STABLE = 4e6, 1.0, 4.0, 0.002
KNEE = 5e-4  # m: up to here a tip error counts with its square, beyond in proportion
PRICE_ROBOT, PRICE_RATIO = 1000.0, 1.0  # for breaking a limit, by unit


def pull(miss):
    """Weight for tip errors `miss` (n, 3): 1 up to the knee, and less beyond, so that the cost only grows in
    proportion there."""
    return np.minimum(1.0, KNEE / np.maximum(np.linalg.norm(miss, axis=1), 1e-12))


class LinearController:
    """Takes the tip to move by J dz over the whole horizon."""

    def __init__(self, path, horizon=15, stable=False):
        self.path, self.horizon, self.stable, self.v_last = path, horizon, stable, np.zeros(8)

    def step(self, now, z, u, belief=BELIEF):
        """The change of z for the next step."""
        state = look(z, u, belief)
        if state is None:  # the model has no stable shape here: stand still
            self.v_last = np.zeros(8)
            return self.v_last
        state, M = slopes(state), self.horizon
        # Unknown: x, the changes of z from now to each of the M stages, in units of STEP
        back = sp.diags([np.ones(M), -np.ones(M - 1)], [0, -1], shape=(M, M))  # stage j minus stage j - 1
        V = sp.kron(back, sp.diags(STEP)).tocsr()  # x -> the speed v at every stage
        J, miss = state.tip_slope * STEP, state.tip - self.path.goal(now + 1 + np.arange(M))
        weight = W_TRACK * pull(miss)
        P = sp.kron(sp.diags(weight), J.T @ J) + W_SPEED * V.T @ V
        q = (weight[:, None] * miss @ J).reshape(-1)
        if M > 1:  # an MPC also avoids sudden changes of the speed
            A = sp.kron(back, sp.eye(8)) @ V
            P, q = P + W_RATE * A.T @ A, q + W_RATE * A.T @ np.r_[-self.v_last, np.zeros(8 * (M - 1))]
        margins, rows = state.margins, state.margin_slopes * STEP
        prices = np.r_[np.full(len(margins) - 2, PRICE_ROBOT), PRICE_RATIO, PRICE_RATIO]
        if self.stable:  # raise ln k along its slope
            g = state.log_k_slope * STEP
            P = P + sp.kron(sp.eye(M), W_STABLE * np.outer(g, g))
            q = q + np.tile(W_STABLE * state.log_k * g, M)
        else:  # it does not know about stability
            margins, rows, prices = margins[:-2], rows[:-2], prices[:-2]
        # Hard limits: the speeds, and the range of z
        hard = sp.vstack([sp.kron(back, sp.eye(8)), sp.eye(8 * M)])
        # Soft limits, times their prices: the speed of the magnet, and all others
        turning = PRICE_ROBOT * state.magnet_slope * STEP / MAGNET_STEP[:, None]
        soft = sp.vstack([sp.kron(back, sp.csr_matrix(turning)),
                          sp.kron(sp.eye(M), sp.csr_matrix(prices[:, None] * rows))])
        one, turn = np.ones(8 * M), np.full(6 * M, PRICE_ROBOT)
        room = lambda bound: np.tile((bound - z) / STEP, M)
        x = solve_qp(sp.csr_matrix(2.0 * P), 2.0 * q, sp.vstack([hard, soft]).tocsr(),
                     np.r_[-one, room(Z_MIN), -turn, np.tile(-prices * margins, M)],
                     np.r_[one, room(Z_MAX), turn, np.full(M * len(margins), np.inf)],
                     np.r_[np.zeros(16 * M), np.ones(6 * M + M * len(margins))], band=23)
        self.v_last = np.zeros(8) if x is None else np.clip(x[:8], -1.0, 1.0) * STEP
        return self.v_last


def allowed(z, v):
    """The state to which a command v takes the robot. A command that would break a limit is bent along that
    limit and, if this is not enough, cut short. Nothing here depends on the beam: the robot stays within its
    limits even if the model is wrong."""
    r0, R0, _ = arm(z[:6])
    least = np.minimum(robot_margins(z)[0], 0.0)  # where it is too close already, it may only move away

    def fine(new):
        r, R, _ = arm(new[:6])
        moved = np.r_[r - r0, Rotation.from_matrix(R @ R0.T).as_rotvec()] / MAGNET_STEP
        return np.abs(moved).max() < 1.001 and np.all(robot_margins(new)[0] > least - 1e-6)

    new = np.clip(z + np.clip(v, -STEP, STEP), Z_MIN, Z_MAX)
    for _ in range(5):
        margins, rows = robot_margins(new)
        short = least - margins
        if short.max() < 1e-6:
            break
        over = short > -0.01
        wanted = np.maximum(short[over] + 1e-4, 0.0)
        new = np.clip(new + STEP * np.linalg.lstsq(rows[over] * STEP, wanted, rcond=1e-6)[0], Z_MIN, Z_MAX)
    if fine(new):
        return new
    low, high = 0.0, 1.0
    for _ in range(12):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if fine(z + middle * (new - z)) else (low, middle)
    return z + low * (new - z)


SNAP = 0.001  # m: a tip that moves further than this within 1/100 of a step has snapped


class RealBeam:
    """The beam that is controlled. It follows the robot in small steps, so it always slides into the next
    stable shape, as a real one does."""

    def __init__(self, z, u, truth=BELIEF):
        """`truth`: what this beam is really like. Here that is just what the controller believes; step 20
        makes the two differ."""
        self.truth, self.z, self.beam, self.jumps = truth, z, None, []
        self.beam = self.settle(z, u)

    def move(self, z_new):
        def follow(a, b, parts):
            biggest = 0.0
            for f in np.arange(1, parts + 1) / parts:
                new = self.settle(a + f * (b - a), self.beam.u)
                biggest, self.beam = max(biggest, np.linalg.norm(new.tips[0] - self.beam.tips[0])), new
            return biggest

        for part in range(5):
            a, b = (self.z + f / 5 * (z_new - self.z) for f in (part, part + 1))
            before = self.beam
            if follow(a, b, 1) > SNAP:  # a snap, or only a fast move? Look closer
                self.beam = before
                jump = follow(a, b, 20)
                if jump > SNAP:
                    self.jumps.append(jump)
        self.z = z_new

    def settle(self, z, u):
        rng, theta = np.random.default_rng(0), theta_of(z) + np.r_[np.zeros(6), self.truth.feed]
        for push in (0.0, 1e-2, 1.0, 10.0):  # balanced on a ridge: a small push decides
            beam = solve(theta, u + push * rng.normal(size=u.shape), self.truth.model, max_iter=1000)
            if beam is not None:
                return beam
        raise RuntimeError("the beam has no stable shape")


def run(controller, path, real, measure=None):
    """The closed loop until the end of the hold. `measure(now, real)` can change what the controller believes
    (step 20)."""
    log = []
    for now in range(path.last + 1):
        b = real.beam
        log.append(dict(z=real.z, u=b.u, tip=b.tips[0], error=np.linalg.norm(b.tips[0] - path.goal(now)),
                        k=tip_stiffness(b)[0], ratio=b.ratios[0], alignment=alignment(b), beam=b.p,
                        magnet=arm(real.z[:6])[0]))
        if now < path.last:
            u, belief = (b.u, BELIEF) if measure is None else measure(now, real)
            real.move(allowed(real.z, controller.step(now, real.z, u, belief)))
    return {**{name: np.array([entry[name] for entry in log]) for name in log[0]}, "jumps": real.jumps}


def summary(log):
    error = 1e3 * log["error"][16:]  # after the first moments, in which the tip has to find the path
    snaps = f"; {len(log['jumps'])} SNAPS of up to {1e3 * max(log['jumps']):.0f} mm" if log["jumps"] else ""
    return (f"tip error up to {error.max():.2f} mm, in the end {error[-1]:.2f} mm; in the end k "
            f"{1e3 * log['k'][-1]:.1f} mN/m, alignment {log['alignment'][-1]:+.2f}; lowest ratio "
            f"{log['ratio'].min():.2f}{snaps}")


def example():
    """The path and the start that the next steps share, with the magnet above the head: the S-bend, in the pose that
    pushes. With LIGHT=1 (step 1) it is the side branch, in the pose that pulls."""
    from step13_hold import start_state
    path = PATHS["side branch" if LIGHT else "S-bend"]
    return path, *start_state(HEAD.touching([0.3, 0.0, 1.0]), path.at([0.0])[0], 0.060, pull=LIGHT)


def try_out(name, options):
    path, z, u = example()
    return f"{name}: {summary(run(LinearController(path, **options), path, RealBeam(z, u)))}"


if __name__ == "__main__":
    from multiprocessing import Pool
    kinds = [("inverse Jacobian", {"horizon": 1}), ("linear MPC", {}),
             ("linear MPC, stability", {"stable": True})]
    with Pool(3) as pool:  # side by side, because each run takes some seconds
        print(*pool.starmap(try_out, kinds), sep="\n")
