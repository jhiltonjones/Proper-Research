"""Step 9. How firmly the beam is held: tip stiffness, stiffness ratio and alignment, how they change, what a
snap is, and how far away it is."""
import os

import numpy as np

from step01_instrument import N
from step06_beam import Beam, example_theta
from step07_solve import solve
from step08_jacobian import add_slopes


def tip_stiffness(beam):
    """k (N/m): the force that moves the inner tip by a small distance, in its weakest direction; and that
    direction."""
    if beam.ratios[0] <= 0.0:  # only a wall keeps the beam in this shape (step 19)
        return 1e-6, np.array([1.0, 0.0, 0.0])
    S = beam.lever(beam.tips[0], N)
    softness = S @ np.linalg.solve(beam.hessian(firm=False), S.T)  # d(tip)/d(force on the tip), 3 x 3
    values, directions = np.linalg.eigh(softness)
    return 1.0 / values[-1], directions[:, -1]


def alignment(beam):
    """Cosine between the inner tip magnet and the field there. +1: attracted, -1: repelled, 0: only
    turned."""
    load = beam.loads[0]
    MB = -load.energy  # M.B, and its torque is M x B
    return MB / np.hypot(MB, np.linalg.norm(load.tau))  # because (M.B)^2 + |M x B|^2 = (|M||B|)^2


def stability_slopes(beam):
    """d[ln k, first ratio, second ratio]/dtheta (3, 8), by a small step along the curve of stable shapes.
    No new solve is needed, because `beam.du` says how the strains follow, and because k and the ratios do
    not depend on small errors of their directions."""
    k, e = tip_stiffness(beam)
    slopes, moment = np.empty((3, 8)), np.linalg.norm(beam.theta[3:6])
    steps = np.r_[np.full(3, 1e-6), np.full(3, 1e-5 * moment), 1e-7, 1e-7]
    for i, step in enumerate(steps):
        moved = Beam(beam.u.reshape(-1) + step * beam.du[:, i], beam.theta + step * np.eye(8)[i], beam.model)
        H, s = moved.hessian(firm=False), moved.lever(moved.tips[0], N).T @ e
        elastic = (moved.h[:, None] * moved.K).reshape(-1)
        ratios = np.sum(beam.modes * (H @ beam.modes), axis=0) / (elastic @ beam.modes**2)
        # d(ln k) = -k d(1/k)
        slopes[:, i] = np.r_[1.0 - k * s @ np.linalg.solve(H, s), ratios - beam.ratios] / step
    return slopes


if os.environ.get("COMPILED"):  # step 21: the same in C
    from step21_compiled import alignment, stability_slopes, tip_stiffness


def distance_to_snap(beam):
    """About how little the external magnet has to move (m), or its dipole to turn (rad), for a snap (Eq. 33).
    Close to one, the ratio falls like the square root of the distance, so that is ratio / (2 |slope|)."""
    slope, m = stability_slopes(beam)[1], beam.theta[3:6]
    for_turning = np.linalg.norm(np.cross(m, slope[3:6]))  # only what is across the dipole turns it
    return beam.ratios[0] / 2.0 / np.linalg.norm(slope[:3]), beam.ratios[0] / 2.0 / for_turning


if __name__ == "__main__":
    from step01_instrument import off, to_local

    def describe(beam):
        sideways, k = 1e3 * to_local(beam.tips[0])[1], 1e3 * tip_stiffness(beam)[0]
        shift, turn = distance_to_snap(add_slopes(beam))
        return (f"tip {sideways:+6.1f} mm sideways, k {k:5.1f} mN/m, ratio {beam.ratios[0]:.2f}, alignment "
                f"{alignment(beam):+.2f}, snap about {1e3 * shift:3.0f} mm or {np.degrees(turn):3.0f} deg away")

    beam = add_slopes(solve(example_theta()))
    measured = np.empty((3, 8))
    for i, step in enumerate(np.r_[np.full(3, 1e-5), np.full(3, 1e-3), 1e-5, 1e-5]):
        a, b = (solve(beam.theta + sign * step * np.eye(8)[i], beam.u) for sign in (1, -1))
        change = np.log(tip_stiffness(a)[0] / tip_stiffness(b)[0])
        measured[:, i] = np.r_[change, a.ratios - b.ratios] / (2 * step)
    pairs = zip(stability_slopes(beam), measured)
    print("slopes of ln k and of the two ratios, off by", [f"{off(mine, true):.0e}" for mine, true in pairs])

    print("The same magnet, turned slowly. The beam follows:")
    u = solve(example_theta(0)).u
    for degrees in np.arange(0, 361, 15):
        beam = solve(example_theta(degrees), u)
        u = beam.u
        print(f"   dipole at {degrees:3d} deg: {describe(beam)}")
