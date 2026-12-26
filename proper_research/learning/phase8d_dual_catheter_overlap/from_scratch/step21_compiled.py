"""Step 21. The same beam in C: the project's compiled model (dual_catheter_fast.c) behind the names of steps
7, 8 and 9. With COMPILED=1 all steps use it, for example

    COMPILED=1 python3 step18_multi_solution.py"""
import sys
from pathlib import Path

import numpy as np

from step01_instrument import AXES, BEND_AT, INNER, N, OUTER
from step02_rotations import cross, rotation

sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))
import dual_catheter_fast as fast

TRANSLATED = {}


def translated(model):
    """The Model of step 6 as the structure that the C code reads."""
    if id(model) not in TRANSLATED:
        struct = fast.Model.nominal(model.p0, [1.0, 0.0, 0.0, 0.0], model.stiffness)
        struct.set(R0=model.R0, weight=[[0.0, 0.0, -model.weight * m.weight] for m in (INNER, OUTER)])
        struct.bend_at = BEND_AT
        if model.walls is not None:
            struct.set_walls(model.walls.points, model.walls.radius)
        TRANSLATED[id(model)] = struct, model  # the model is kept too, so that its id is not used again
    return TRANSLATED[id(model)][0]


class CompiledBeam:
    """The part of a Beam that the later steps use."""

    def __init__(self, shape, theta, model):
        self.theta, self.model, self.iterations = np.array(theta, float), model, shape.iterations
        self.shape, self.u, self.p = shape, shape.u.reshape(N, 3), shape.nodes.copy()
        self.tips, self.ratios = shape.tips.copy(), shape.ratios.copy()
        self.k, self.weakest, self.a = shape.tip_stiffness, shape.weakest.copy(), shape.alignment

    def __getstate__(self):  # what goes to another process: no pointers into C
        return {name: value for name, value in self.__dict__.items() if name != "shape"}


def solve(theta, u=None, model=None, tol=1e-7, max_step=10.0, max_iter=200):
    if model is None:
        from step06_beam import NOMINAL as model
    shape = fast.solve(translated(model), theta, u, tol=tol, max_step=max_step, max_iter=max_iter)
    return None if shape is None else CompiledBeam(shape, theta, model)


def add_slopes(beam):
    shape = beam.shape
    shape.add_slopes()
    beam.J, beam.d_beam = shape.d_tips.reshape(6, 8).copy(), shape.d_beam.copy()
    beam.stability = np.vstack([shape.d_log_k, shape.d_ratios])
    return beam


def tip_stiffness(beam):
    return beam.k, beam.weakest


def alignment(beam):
    return beam.a


def stability_slopes(beam):
    return beam.stability


def slopes_in_x(beam, x):
    turns = np.column_stack([cross(AXES[0], AXES[1]), cross(AXES[0], AXES[2])])
    D = beam.d_beam  # in ln stiffness (2), turn (3) and shift (3) of the start
    turned = rotation((turns @ x[2:4])[None])[1][0] @ turns
    return np.column_stack([D[:, :2], D[:, 2:5] @ turned, D[:, 5:] @ AXES[1:].T, beam.J[:3, 6:]])


if __name__ == "__main__":
    from time import perf_counter

    import step07_solve
    import step08_jacobian
    import step09_stability
    from step01_instrument import SOURCE, off, to_world
    assert step07_solve.solve is not solve, "this check compares the two versions: run it without COMPILED=1"
    rng, worst, seconds, count = np.random.default_rng(0), {}, np.zeros(4), 0
    for _ in range(60):  # random poses of the magnet
        direction, dipole = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        L_outer = rng.uniform(0.04, 0.09)
        place = to_world(np.array([0.1, 0, 0]) + 0.1 * direction)
        theta = np.r_[place, SOURCE * dipole, L_outer + rng.uniform(0.002, 0.04), L_outer]
        clock = [perf_counter()]
        mine = step07_solve.solve(theta)
        clock.append(perf_counter())
        theirs = solve(theta)
        clock.append(perf_counter())
        if mine is None or theirs is None or mine.ratios[0] < 0.05:
            continue
        stability = step09_stability.stability_slopes(step08_jacobian.add_slopes(mine))
        clock.append(perf_counter())
        add_slopes(theirs)
        seconds, count = seconds + np.diff([*clock, perf_counter()]), count + 1
        k = step09_stability.tip_stiffness(mine)[0]
        found = {"tips": (mine.tips, theirs.tips), "Jacobian": (mine.J, theirs.J), "k": (k, theirs.k),
                 "ratios": (mine.ratios, theirs.ratios), "their slopes": (stability, theirs.stability)}
        worst = {name: max(worst.get(name, 0.0), off(*both)) for name, both in found.items()}
    print(f"{count} shapes; Python and C differ by", {name: f"{value:.0e}" for name, value in worst.items()})
    seconds *= 1e3 / count
    print(f"a shape: {seconds[0]:.2f} ms in Python, {seconds[1]:.2f} ms in C")
    print(f"its slopes: {seconds[2]:.2f} ms in Python, {seconds[3]:.2f} ms in C")
