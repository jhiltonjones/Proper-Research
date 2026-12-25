"""Step 13. One place for the tip, many ways to hold it: the idea behind the whole controller."""
import numpy as np

from step01_instrument import AXES, SOURCE, to_local, to_world
from step06_beam import NOMINAL
from step07_solve import solve
from step08_jacobian import add_slopes
from step09_stability import alignment, tip_stiffness
from step10_arm import POSTURE, joints_for
from step11_limits import HEAD


def hold_tip(place, dipole, L_inner, L_outer, target, u=None, model=NOMINAL, iterations=15):
    """Turns the dipole of a magnet at `place`, and feeds the inner catheter, until the inner tip is at
    `target` (all in the robot's frame): three unknowns, three equations, Newton's method. Returns (dipole,
    L_inner, beam), or None if it gets nowhere."""
    dipole, last = dipole / np.linalg.norm(dipole), np.inf
    for n in range(iterations):
        beam = solve(np.r_[place, SOURCE * dipole, L_inner, L_outer], u, model)
        if beam is None:
            return None
        u, miss = beam.u, target - beam.tips[0]
        size = np.abs(miss).max()
        if size < 1e-6:
            return dipole, L_inner, beam
        if n >= 4 and size > 0.5 * last:  # it is not getting there
            return None
        last = size
        J = add_slopes(beam).J[:3]
        across = np.linalg.svd(dipole[None])[2][1:].T  # the two directions in which a unit vector can turn
        A = np.column_stack([J[:, 3:6] @ (SOURCE * across), J[:, 6]])
        if np.linalg.cond(A / np.abs(A).max(axis=0)) > 1e10:
            return None
        step = np.linalg.solve(A, miss)
        step *= min(1.0, 0.25 / max(np.linalg.norm(step[:2]), 1e-12), 0.01 / max(abs(step[2]), 1e-12))
        dipole = dipole + across @ step[:2]
        dipole, L_inner = dipole / np.linalg.norm(dipole), L_inner + step[2]
        if not L_outer + 0.002 < L_inner < 0.150:
            return None
    return None


def ways_to_hold(place, target, L_outer, tries=60, seed=0):
    """All different ways that are found from random dipole directions: firmest first."""
    rng, found = np.random.default_rng(seed), []
    for _ in range(tries):
        pose = hold_tip(place, rng.normal(size=3), 1.02 * np.linalg.norm(to_local(target)), L_outer, target)
        if pose is not None and not any(pose[0] @ other[0] > np.cos(np.radians(4)) for other in found):
            found.append(pose)
    return sorted(found, key=lambda pose: -tip_stiffness(pose[2])[0])


def start_state(place, target, L_outer, attract):
    """z and the strains for the firmest way with this magnet place (forward, sideways, up) that attracts,
    or repels, the tip."""
    for dipole, L_inner, beam in ways_to_hold(to_world(place), to_world(target), L_outer):
        q = joints_for(POSTURE, to_world(place), dipole)
        if (alignment(beam) > 0) == attract and beam.ratios[0] > 0.3 and q is not None:
            return np.r_[q, L_inner, L_outer], beam.u
    raise ValueError("there is no such pose")


if __name__ == "__main__":
    L_OUTER = 0.040
    past_the_crown = HEAD.touching([1, 0, 0])
    places = {"above the head": HEAD.touching([0, 0, 1]), "beside the head": HEAD.touching([0, 1, 0]),
              "past the crown, 60 mm lower": np.array([*past_the_crown[:2], -0.060])}
    # the tip dips by 15 mm
    way_down = [np.array([0.105 + 0.003 * f, 0.0, -0.015 * f]) for f in np.linspace(0, 1, 11)]

    def describe(dipole, beam):
        return (f"dipole {np.round(AXES @ dipole, 2)}, k {1e3 * tip_stiffness(beam)[0]:.1f} mN/m, "
                f"ratio {beam.ratios[0]:.2f}, alignment {alignment(beam):+.2f}")

    for name, place in places.items():
        for dipole, L_inner, beam in ways_to_hold(to_world(place), to_world(way_down[0]), L_OUTER):
            print(f"magnet {name}: {describe(dipole, beam)}")
            for target in way_down[1:]:  # the magnet stays where it is, and turns
                pose = hold_tip(to_world(place), dipole, L_inner, L_OUTER, to_world(target), beam.u)
                if pose is None:
                    print(f"   cannot follow the tip below {1e3 * to_local(beam.tips[0])[2]:.1f} mm")
                    break
                dipole, L_inner, beam = pose
            else:
                print(f"   15 mm lower: {describe(dipole, beam)}")
