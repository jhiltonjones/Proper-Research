"""Step 7. The shape that the beam takes: downhill in the energy with Newton steps, until nothing is out of
balance."""
import os

import numpy as np

from step01_instrument import N
from step06_beam import NOMINAL, Beam, example_theta

ROUNDING = 1e-16  # J: smaller changes of the energy mean nothing


def solve(theta, u=None, model=NOMINAL, tol=1e-7, max_step=10.0, max_iter=200):
    """The stable shape that the beam slides into from strains u (straight, if none are given); None if it
    finds none.

    The shape comes with `ratios`: its two smallest stiffnesses, relative to a beam without magnets. At 0
    the beam snaps."""
    beam = Beam(np.zeros(3 * N) if u is None else u, theta, model)
    # in these units a beam without magnets has H = I
    scale = 1.0 / np.sqrt(beam.h[:, None] * beam.K).reshape(-1)
    for iteration in range(1, max_iter + 1):
        energy, g = beam.energy(), beam.gradient()
        values, modes = np.linalg.eigh(scale[:, None] * beam.hessian() * scale)
        # downhill, also where the energy curves down
        step = -scale * (modes @ ((modes.T @ (scale * g)) / np.maximum(np.abs(values), 1e-6)))
        size = np.abs(step).max()
        if size < tol:  # rad/m: the shape does not change any more
            if values[0] <= 0.0:
                return None  # balanced on a ridge
            beam = Beam(beam.u.reshape(-1) + step, theta, model)
            if model.walls is not None:  # the ratios are those of tube and magnets alone (step 19)
                values, modes = np.linalg.eigh(scale[:, None] * beam.hessian(firm=False) * scale)
            beam.ratios, beam.modes, beam.iterations = values[:2], scale[:, None] * modes[:, :2], iteration
            return beam
        step *= min(1.0, max_step / size)
        fraction = 1.0
        while True:  # shorter, until the energy really falls
            trial = Beam(beam.u.reshape(-1) + fraction * step, theta, model)
            if trial.energy() <= energy + 1e-4 * fraction * (g @ step) + ROUNDING or fraction < 1e-8:
                break
            fraction *= 0.5
        beam = trial
    return None


if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import solve


if __name__ == "__main__":
    from time import perf_counter

    from step01_instrument import to_local
    theta = example_theta()
    clock = perf_counter()
    beam = solve(theta)
    print(f"{beam.iterations} iterations, {1e3 * (perf_counter() - clock):.0f} ms")
    print(f"what is left of the gradient: {np.abs(beam.gradient()).max():.0e} N m^2")
    print("inner tip (forward, sideways, up):", 1e3 * to_local(beam.tips[0]), "mm")
    print("outer tip                        :", 1e3 * to_local(beam.tips[1]), "mm")
    print("energy (uJ):", 1e6 * beam.energy(), "; of the loads:", *(1e6 * load.energy for load in beam.loads))
    print("stiffness ratios:", beam.ratios)
