"""Step 11. What the robot may do: speeds, joint angles, lengths, and the distance to the head, the table
and the insertion point."""
import numpy as np

from step01_instrument import AXES, P0, SIZE, to_local
from step02_rotations import cross
from step10_arm import arm

DT = 0.1  # s, one step of the controller
STEP = np.r_[np.full(6, 0.02), 0.003, 0.003]  # most change of z in one step: rad for a joint, m for a length
# and of the magnet along each axis: m, rad (50 mm/s and 0.3 rad/s)
MAGNET_STEP = np.r_[np.full(3, 0.005), np.full(3, 0.03)]
Z_MIN = np.r_[np.full(5, -2.5), -2 * np.pi, 0.040, 0.030]
Z_MAX = np.r_[np.full(5, 2.5), 2 * np.pi, 0.150, 0.135]
KEEP_OUT = 0.150  # m: the magnet stays this far from the point where the catheters go in
LEAST_GAP = 5e-4  # m: the outer catheter has to stay the shorter one
TABLE = -0.060  # m: the magnet stays above this height
# m up the tool: points that must clear the head. The first is the magnet itself
TOOL_POINTS = np.array([0.0, 0.04, 0.08, 0.14, 0.22])
LEAST_RATIO = 0.5  # the loads may take at most half of the beam's own stiffness away


class Head:
    """An ellipsoid that the magnet may not enter. Places are (forward, sideways, up)."""
    # m: a head of 220 x 152 x 194 mm
    centre, axes = np.array([0.100, 0.0, 0.0]), np.array([0.110, 0.076, 0.097])
    clearance = 1e-3 * np.ceil(1e3 * np.hypot(SIZE, SIZE) / 2)  # 36 mm from the skin to the middle of the magnet

    def distance(self, place):
        """Distance to the skin, negative inside, and the direction away from it. The closest point of the
        skin is y = a^2 x / (a^2 + t), with t the largest root of sum (a x / (a^2 + t))^2 = 1. Newton's
        method finds it from the left."""
        x, a = np.asarray(place) - self.centre, self.axes
        i = np.argmin(a)
        t = a[i] * abs(x[i]) - a[i] ** 2
        if np.sum((x / a) ** 2) > 1.0:
            t = max(t, 0.0)
        for _ in range(50):
            q = a * x / (a * a + t)
            step = (q @ q - 1.0) / (2.0 * np.sum(q * q / (a * a + t)))
            t += step
            if abs(step) < 1e-16:
                break
        y = a * a * x / (a * a + t)
        away = y / a**2 / np.linalg.norm(y / a**2)
        return (x - y) @ away, away

    def touching(self, direction):
        """The place where a magnet touches the head on the side where the skin faces `direction`."""
        n = np.asarray(direction, float) / np.linalg.norm(direction)
        return self.centre + self.axes**2 * n / np.linalg.norm(self.axes * n) + self.clearance * n


HEAD = Head()
UNIT = 0.005  # m: distances to a limit are counted in units of 5 mm


def robot_margins(z):
    """How far the robot is from its limits, in units of 5 mm (negative: broken), and the slopes in z (8,
    8): distance to the insertion point, to the head for five points of the tool, to the table, and between
    the tips."""
    r, R, J = arm(z[:6])
    away, tool = (r - P0) / np.linalg.norm(r - P0), R[:, 2]
    margins, slopes = [np.linalg.norm(r - P0) - KEEP_OUT], [away @ J[:3]]
    for up in TOOL_POINTS:
        distance, normal = HEAD.distance(to_local(r - up * tool))
        normal = normal @ AXES
        margins.append(distance - HEAD.clearance)
        # the point r - up tool moves by dr - up omega x tool
        slopes.append(normal @ J[:3] + up * cross(normal, tool) @ J[3:])
    margins.append(to_local(r)[2] - TABLE)
    slopes.append(AXES[2] @ J[:3])
    slopes = np.vstack([np.hstack([slopes, np.zeros((len(slopes), 2))]), np.r_[np.zeros(6), 1.0, -1.0]])
    return np.r_[margins, z[6] - z[7] - LEAST_GAP] / UNIT, slopes / UNIT


if __name__ == "__main__":
    from step01_instrument import off, to_world
    from step10_arm import POSTURE, joints_for
    np.set_printoptions(precision=3, suppress=True, linewidth=110)
    top = HEAD.touching([0, 0, 1])
    print("closest place above the head (mm):", 1e3 * top, " from the skin:", 1e3 * HEAD.distance(top)[0])
    place = to_world(HEAD.touching([0.3, 0.6, 1.0]))
    z = np.r_[joints_for(POSTURE, place, np.array([0.0, 1.0, 0.0])), 0.100, 0.075]
    margins, slopes = robot_margins(z)
    of = lambda z: robot_margins(z)[0]
    measured = np.column_stack([(of(z + e) - of(z - e)) / 2e-6 for e in 1e-6 * np.eye(8)])
    print("margins (mm):", 1e3 * UNIT * margins)
    print("slopes off by", off(slopes, measured))
