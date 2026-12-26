"""Step 13. One place for the tip, and the two ways to hold it from each place of the magnet: the idea behind the
whole controller."""
import numpy as np

from step01_instrument import AXES, INNER, N, SOURCE, to_local, to_world
from step06_beam import NOMINAL, Beam
from step07_solve import solve
from step08_jacobian import add_slopes, slopes_of_gradient
from step09_stability import alignment, tip_stiffness
from step10_arm import POSTURE, joints_for
from step11_limits import HEAD, LEAST_RATIO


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


class NaturalShape:
    """The beam with its tip at `target` because a force pushes there, across the end of the beam, and with no
    external magnet. This is close to every shape that holds the tip there, so its slopes tell which dipoles
    can do it."""
    NOWHERE = np.r_[0.0, 0.0, 50.0, np.zeros(3)]  # for the external magnet: far away, and without strength

    def __init__(self, target, L_outer, model=NOMINAL):
        u, L_inner = np.zeros(3 * N), 1.02 * np.linalg.norm(target - model.p0)
        for _ in range(30):
            beam = Beam(u, np.r_[self.NOWHERE, L_inner, L_outer], model)
            S, along = beam.lever(beam.tips[0], INNER.node), slopes_of_gradient(beam)[1][:3, 6]
            # what the strains do: `free` if nothing pushes at the tip, and `soft` for each newton there
            H, miss = beam.hessian(), target - beam.tips[0]
            soft, free = np.linalg.solve(H, S.T), -np.linalg.solve(H, beam.gradient())
            # unknown: the force (3), and how far the catheter is fed. The force is across the end of the beam
            A = np.block([[S @ soft, along[:, None]], [along[None], np.zeros((1, 1))]])
            answer = np.linalg.solve(A, np.r_[miss - S @ free, 0.0])
            du = free + soft @ answer[:3]
            if np.abs(du).max() < 1e-6 and np.abs(miss).max() < 1e-8:
                break
            part = min(1.0, 8.0 / np.abs(du).max())
            u, L_inner = u + part * du, L_inner + part * answer[3]
        self.beam, self.S, self.H, self.along, self.g = beam, S, H, along, beam.gradient()

    def two_ways(self, place):
        """Eq. 32, for a magnet at `place`: how much of the dipole it takes to hold the beam in this shape. Then,
        for the dipole that pulls at the tip and for the one that pushes: its direction, the length of the inner
        catheter, and the strains."""
        beam, (L_inner, L_outer) = self.beam, self.beam.theta[6:]
        slope = lambda d: Beam(beam.u, np.r_[place, SOURCE * d, L_inner, L_outer], beam.model).gradient()
        G = np.column_stack([self.g - slope(d) for d in np.eye(3)])  # the slope is linear in the dipole d
        # the tip stays, across the end of the beam, if A d = b: two equations
        across = np.linalg.svd(self.along[None])[2][1:]
        X = across @ np.linalg.solve(self.H, self.S.T).T
        A, b = X @ G, X @ self.g
        m0, n = np.linalg.pinv(A) @ b, np.cross(A[0], A[1])  # the shortest solution, and what may be added
        share, n = np.linalg.norm(m0), n / np.linalg.norm(n)
        if share >= 1.0:  # the magnet is too weak. The best that it can do
            dipoles = [m0 / share]
        else:  # a line meets a sphere in two points
            dipoles = [m0 + np.sqrt(1.0 - share**2) * n, m0 - np.sqrt(1.0 - share**2) * n]
        ways = []
        for d in dipoles:
            du = np.linalg.solve(self.H, G @ d - self.g)
            feed = -self.along @ (self.S @ du) / (self.along @ self.along)
            ways.append((d, L_inner + feed, beam.u + du.reshape(N, 3)))
        # the one that pulls first: there the energy of the tip magnet in the field is lower
        energy = lambda d: Beam(beam.u, np.r_[place, SOURCE * d, L_inner, L_outer], beam.model).loads[0].energy
        return share, sorted(ways, key=lambda way: energy(way[0]))


def ways_to_hold(place, target, L_outer):
    """The share of the dipole that holds the beam, and the poses that pull and push, made exact. There is None
    in place of a pose that no stable beam can take."""
    share, ways = NaturalShape(target, L_outer).two_ways(place)
    return share, [hold_tip(place, d, L_inner, L_outer, target, u) for d, L_inner, u in ways]


def start_state(place, target, L_outer, pull=True):
    """z and the strains for the pose that pulls at the tip, or the one that pushes it, with the magnet at this
    place (forward, sideways, up)."""
    _, poses = ways_to_hold(to_world(place), to_world(target), L_outer)
    pose = poses[0 if pull else -1]
    if pose is None or pose[2].ratios[0] < LEAST_RATIO:
        raise ValueError("there is no such pose")
    q = joints_for(POSTURE, to_world(place), pose[0])
    return np.r_[q, pose[1], L_outer], pose[2].u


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
        share, poses = ways_to_hold(to_world(place), to_world(way_down[0]), L_OUTER)
        print(f"magnet {name}: {share:.0%} of its dipole holds the beam")
        for way, pose in zip(("pull", "push"), poses):
            if pose is None:
                print(f"   {way}: not stable")
                continue
            dipole, L_inner, beam = pose
            print(f"   {way}: {describe(dipole, beam)}")
            for target in way_down[1:]:  # the magnet stays where it is, and turns
                pose = hold_tip(to_world(place), dipole, L_inner, L_OUTER, to_world(target), beam.u)
                if pose is None:
                    print(f"      cannot follow the tip below {1e3 * to_local(beam.tips[0])[2]:.1f} mm")
                    break
                dipole, L_inner, beam = pose
            else:
                print(f"      15 mm lower: {describe(dipole, beam)}")

    print("another tip, 78 mm straight ahead, and a magnet above the head that is lifted off:")
    away = np.array([0.3, 0.0, 1.0])
    for lift in np.arange(0.0, 0.031, 0.005):
        place = HEAD.touching(away) + lift * away / np.linalg.norm(away)
        share, poses = ways_to_hold(to_world(place), to_world(np.array([0.078, 0.0, 0.0])), 0.060)
        told = [f"{way} " + ("-" if pose is None else f"{alignment(pose[2]):+.2f} (ratio {pose[2].ratios[0]:.2f})")
                for way, pose in zip(("pull", "push"), poses)]
        print(f"   {1e3 * lift:2.0f} mm: {share:4.0%} of the dipole; alignment: {', '.join(told)}")
