"""Step 10. The robot arm: where it holds the magnet, how that changes with the joints, and the joints for
a wanted pose."""
import numpy as np

from step01_instrument import SOURCE, to_world
from step02_rotations import cross

# Calibrated Denavit-Hartenberg numbers of the UR10e, one row for each joint:
# a (m), d (m), alpha (rad), offset of the angle (rad)
DH = np.array([[+0.000016232, +0.180705862, +1.570808577, -0.000020755],
               [-0.612707414, -0.000021071, -0.000767866, -0.000430171],
               [-0.571567078, -0.000021064, +0.002107055, +0.001323391],
               [+0.000035035, +0.174128955, +1.570525216, -0.000191301],
               [-0.000028907, +0.119877239, -1.571676408, -0.000400639],
               [+0.000023862, +0.116464877, +0.000385808, +0.000515131]])
TOOL = 0.43  # the magnet hangs this far below the flange (m)
# and its dipole lies across the tool. In the frame of the flange:
DIPOLE = np.array([0.910293410, -0.413963475, 0.000386004])
DIPOLE = DIPOLE / np.linalg.norm(DIPOLE)


def arm(q):
    """Place of the magnet (3), its frame (3, 3), and the Jacobian [place; turning] (6, 6), for six joint
    angles."""
    T, origins, axes = np.eye(4), [], []
    for angle, (a, d, alpha, offset) in zip(q, DH):
        origins.append(T[:3, 3])
        axes.append(T[:3, 2])  # this joint turns about the z axis of the frame before it
        c, s, ca, sa = np.cos(angle + offset), np.sin(angle + offset), np.cos(alpha), np.sin(alpha)
        T = T @ np.array([[c, -s * ca, s * sa, a * c],
                          [s, c * ca, -c * sa, a * s],
                          [0, sa, ca, d],
                          [0, 0, 0, 1]])
    r = T[:3, 3] + TOOL * T[:3, 2]
    axes = np.array(axes)
    return r, T[:3, :3], np.vstack([cross(axes, r - np.array(origins)).T, axes.T])


def theta_of(z):
    """The inputs of the beam for z = [six joint angles, L_inner, L_outer]."""
    r, R, _ = arm(z[:6])
    return np.r_[r, SOURCE * R @ DIPOLE, z[6:]]


def to_joints(slopes, z):
    """From slopes in theta (n, 8) to slopes in z (n, 8), Eq. 13."""
    _, R, J = arm(z[:6])
    m = SOURCE * R @ DIPOLE
    dm = cross(J[3:].T, m).T  # a turning magnet turns its moment: dm = omega x m
    return np.hstack([slopes[:, :3] @ J[:3] + slopes[:, 3:6] @ dm, slopes[:, 6:]])


def upright(dipole):
    """The frame that points the dipole along `dipole` (robot frame), with the tool as vertical as that
    allows."""
    up = np.array([0.0, 0.0, 1.0])
    tool = dipole[2] * dipole - up  # downwards, but across the dipole
    tool /= np.linalg.norm(tool)
    across = DIPOLE - DIPOLE[2] * up
    across /= np.linalg.norm(across)
    wanted = np.column_stack([dipole, cross(tool, dipole), tool])
    return wanted @ np.column_stack([across, cross(up, across), up]).T


def joints_for(q, place, dipole, tolerance=1e-8, iterations=100):
    """Joint angles near q that bring the magnet to `place` with its dipole along `dipole` (robot frame):
    damped Newton steps. None if out of reach."""
    goal = upright(dipole)
    for _ in range(iterations):
        r, R, J = arm(q)
        E = goal @ R.T  # the turn that is still missing, as a rotation vector
        w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        s = np.linalg.norm(w)
        error = np.r_[place - r, w * (np.arctan2(s, 0.5 * (np.trace(E) - 1.0)) / s if s > 1e-9 else 1.0)]
        if np.abs(error).max() < 1e-9:
            return q
        step = np.linalg.solve(J.T @ J + 1e-4 * np.eye(6), J.T @ error)
        q = q + step * min(1.0, 0.2 / np.abs(step).max())
    return q if np.abs(error).max() < tolerance else None


# the arm above the head, with the tool pointing down
POSTURE = np.radians([111.0, -48.0, 62.0, 77.0, 90.0, 26.0])


if __name__ == "__main__":
    from step01_instrument import AXES, off, to_local
    from step07_solve import solve
    from step08_jacobian import add_slopes
    np.set_printoptions(precision=3, suppress=True, linewidth=110)
    r, R, J = arm(POSTURE)
    print("magnet at (forward, sideways, up)", 1e3 * to_local(r), "mm, dipole along", AXES @ R @ DIPOLE)
    place = lambda q: arm(q)[0]
    measured = np.column_stack([(place(POSTURE + e) - place(POSTURE - e)) / 2e-6 for e in 1e-6 * np.eye(6)])
    print("Jacobian of the arm off by", off(J[:3], measured))
    q = joints_for(POSTURE, to_world([0.10, 0.10, 0.0]), np.array([-1.0, 0.0, 0.0]) @ AXES)
    print("joints for the example of step 6:", np.degrees(q), "deg")
    z = np.r_[q, 0.100, 0.075]
    beam = add_slopes(solve(theta_of(z)))
    J, tip = to_joints(beam.J[:3], z), lambda z: solve(theta_of(z), beam.u).tips[0]
    measured = np.column_stack([(tip(z + e) - tip(z - e)) / 2e-5 for e in 1e-5 * np.eye(8)])
    print("d(inner tip)/d[six joints] in mm per degree, and /d[L_inner, L_outer]:")
    print(J * np.r_[np.full(6, 1e3 * np.pi / 180), 1, 1])
    print("off by", off(J, measured))
