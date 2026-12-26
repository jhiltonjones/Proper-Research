"""Step 20. Adaptation: a real beam that is not like the model, and an estimator that learns the difference
from the measured tip."""
import os
import pickle
from multiprocessing import Pool

import numpy as np

from step01_instrument import AXES, K_INNER, K_OUTER, N, N_OVERLAP, P0, R0
from step02_rotations import cross, rotation, skew
from step06_beam import Model
from step07_solve import solve
from step08_jacobian import add_slopes
from step10_arm import theta_of
from step14_state import Belief
from step15_linear import RealBeam, run, summary
from step16_plan import PlanController
from step18_multi_solution import FILE

# The eight parameters x: ln of the two stiffnesses, relative to the model; the start of the beam turned
# sideways and up (rad), and shifted sideways and up (m); how much longer the two catheters are (m)
PRIOR = np.array([0.25, 0.25, 0.06, 0.06, 1.5e-3, 1.5e-3, 2e-3, 2e-3])  # how far they may be from 0 (1 sigma)
LEAST_NOISE = 1e-4  # m: the fit never trusts a measured tip more than this
WINDOW, SPACING = 13, 8  # samples that the fit uses, and steps between them
# axes for turning the start of the beam: sideways, up
TURNS = np.column_stack([cross(AXES[0], AXES[1]), cross(AXES[0], AXES[2])])


def belief_for(x) -> Belief:
    """The beam with parameters x."""
    turned = rotation((TURNS @ x[2:4])[None])[0][0]
    return Belief(Model(tuple(np.exp(x[:2])), P0 + x[4:6] @ AXES[1:], turned @ R0), feed=x[6:8].copy())


def slopes_in_x(beam, x):
    """How the inner tip changes with the eight parameters (3, 8). `beam` has its slopes already."""
    J, r, m, p0 = beam.J[:3], beam.theta[:3], beam.theta[3:6], beam.model.p0
    K = np.stack([np.tile(np.exp(x[0]) * K_INNER, (N, 1)), np.tile(np.exp(x[1]) * K_OUTER, (N, 1))], axis=2)
    K[N_OVERLAP:, :, 1] = 0.0  # the outer tube ends there
    elastic = (beam.h[:, None] * beam.u)[:, :, None] * K  # dg/d(ln stiffness)
    soft = np.linalg.solve(beam.H, beam.S[:3].T).T  # d(tip)/d(force on the strains)
    stiffer = -soft @ elastic.reshape(3 * N, 2)
    # Moving the start of the beam is the same as moving everything, and then the external magnet back. Turning it
    # is the same too, but then the direction of the weights also has to be turned back
    shift = np.eye(3) - J[:, :3]
    turn = -skew(beam.tips[0] - p0) + J[:, :3] @ skew(r - p0) + J[:, 3:6] @ skew(m)
    for load in beam.loads:
        if load.kind == "weight":
            turn = turn + soft @ beam.lever(load.c, load.node).T @ skew(load.F)
    turned = rotation((TURNS @ x[2:4])[None])[1][0] @ TURNS
    return np.column_stack([stiffer, turn @ turned, shift @ AXES[1:].T, J[:, 6:]])


if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import slopes_in_x


class Estimator:
    def __init__(self, parameters=True):
        self.parameters, self.x, self.C, self.samples = parameters, np.zeros(8), np.diag(PRIOR**2), []
        self.belief = belief_for(self.x)

    def compare(self, x, with_slopes=False):
        """For every sample: what is left of the measured tip, and how the model's tip changes with x."""
        belief, miss, slopes = belief_for(x), [], []
        for sample in self.samples:
            z, tip, u = sample
            beam = solve(theta_of(z) + np.r_[np.zeros(6), belief.feed], u, belief.model)
            if beam is None:  # no stable shape with these parameters
                miss.append(np.full(3, 0.01))
                slopes.append(np.zeros((3, 8)))
                continue
            miss.append(tip - beam.tips[0])
            if with_slopes:
                sample[2] = beam.u
                slopes.append(slopes_in_x(add_slopes(beam), x))
        return np.concatenate(miss), np.vstack(slopes) if with_slopes else None

    def fit(self):
        """One Gauss-Newton step towards the parameters that fit the measured tips best, each weighed
        against what was assumed beforehand. The worse the fit, the less the tips count: what the model
        does not know must not pass for a softer catheter."""
        miss, H = self.compare(self.x, with_slopes=True)
        noise2 = max(LEAST_NOISE**2, np.mean(miss**2))
        A = np.diag(PRIOR**-2.0) + H.T @ H / noise2
        self.C = np.linalg.inv(A)
        step = self.C @ (H.T @ miss / noise2 - self.x / PRIOR**2)
        step *= min(1.0, 1.0 / np.abs(step / PRIOR).max())  # at most one sigma at a time,
        worth = lambda x, miss: np.sum((x / PRIOR) ** 2) + miss @ miss / noise2
        for part in (1.0, 0.5, 0.2):  # and only to a better fit
            if worth(self.x + part * step, self.compare(self.x + part * step)[0]) < worth(self.x, miss):
                self.x = self.x + part * step
                break

    def update(self, now, z, tip, u):
        """Takes in one measured tip. Returns the strains of the model there, and what the controller should
        believe."""
        if self.parameters and now % SPACING == 0:
            self.samples = [*self.samples, [z, tip, u]][-WINDOW:]
            for _ in range(3 if now < SPACING else 1):
                self.fit()
            self.belief = belief_for(self.x)
            # the limit on the ratio also holds for a beam one sigma softer
            self.belief.softer = float(np.exp(np.sqrt(self.C[0, 0])))
        beam = solve(theta_of(z) + np.r_[np.zeros(6), self.belief.feed], u, self.belief.model)
        if beam is None:
            return u, self.belief
        # what is still left. With the parameters off, this is all there is
        self.belief.offset = tip - beam.tips[0]
        return beam.u, self.belief


# how the real beam differs
REAL = np.array([-0.25, 0.10, np.radians(3.0), np.radians(-2.0), 1.0e-3, -0.5e-3, 1.0e-3, -0.5e-3])


def closed_loop(learns):
    """The multi-solution MPC of step 18 on a beam that it does not know."""
    path, z, u, plan, _ = pickle.load(open(FILE, "rb"))
    real, estimator = RealBeam(z, u, belief_for(REAL)), Estimator(learns == "parameters and offset")
    rng, strains = np.random.default_rng(0), u

    def measure(now, real):
        nonlocal strains
        if learns != "nothing":
            tip = real.beam.tips[0] + 5e-5 * rng.normal(size=3)  # the camera has 0.05 mm of noise
            strains, _ = estimator.update(now, real.z, tip, strains)
        return strains, estimator.belief

    log = run(PlanController(path, plan), path, real, measure)
    return learns, log, estimator


if __name__ == "__main__":
    from step01_instrument import off
    path, z, u, *_ = pickle.load(open(FILE, "rb"))
    x, measured = 0.5 * REAL, np.empty((3, 8))
    predict = lambda x: solve(theta_of(z) + np.r_[np.zeros(6), x[6:8]], u, belief_for(x).model)
    for i, e in enumerate(1e-5 * np.eye(8)):
        measured[:, i] = (predict(x + e).tips[0] - predict(x - e).tips[0]) / 2e-5
    mine = slopes_in_x(add_slopes(predict(x)), x)
    print("slopes in the parameters off by", [f"{off(mine[:, i], measured[:, i]):.0e}" for i in range(8)])
    with Pool(3) as pool:
        for learns, log, estimator in pool.imap(closed_loop, ("nothing", "offset", "parameters and offset")):
            print(f"learns {learns}: mean tip error {1e3 * log['error'][16:].mean():.2f} mm; {summary(log)}")
    readable = lambda x: np.round(np.r_[100 * np.expm1(x[:2]), np.degrees(x[2:4]), 1e3 * x[4:]], 1)
    print("            stiffness (%)  turned (deg)  shifted (mm)  longer (mm)")
    for name, x in (("real beam", REAL), ("learnt", estimator.x), ("1 sigma", np.sqrt(np.diag(estimator.C)))):
        print(f"{name:10s}", "".join(f"  {a:+5.1f} {b:+5.1f} " for a, b in readable(x).reshape(4, 2)))
