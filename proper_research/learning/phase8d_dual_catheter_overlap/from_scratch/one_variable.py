"""The whole project in one variable: a compass needle on a spring, in a field that can be turned and made
stronger. Chapter "The whole project in one variable" of STUDY_GUIDE.md explains it.

    phi             angle of the needle: "the tip"
    theta, b        direction of the field, and its strength relative to the spring: "the magnet"
    delta           theta - phi, the angle between needle and field; cos(delta) is the alignment
"""
import numpy as np
from scipy.optimize import lsq_linear

B_MIN, B_MAX = 1.1, 2.0            # how strong the field can be: "the head and the reach of the arm"
SPEED = np.array([0.10, 0.05])     # most change of theta and b in one step
W_TRACK, W_STABLE = 1e4, 0.02      # weights of the squared error of phi, and of (ln rho)^2


def slope(phi, theta, b):          # of the energy 1/2 phi^2 - b cos(theta - phi): zero at rest
    return phi - b * np.sin(theta - phi)


def ratio(phi, theta, b):          # its curvature, the "stiffness ratio"; 1 without a field, 0 at a snap
    return 1.0 + b * np.cos(theta - phi)


def settle(phi, theta, b):
    """Where the needle comes to rest if it starts at phi: Newton's method, always downhill."""
    for _ in range(200):
        step = -slope(phi, theta, b) / max(abs(ratio(phi, theta, b)), 0.05)
        phi += np.clip(step, -0.05, 0.05)
        if abs(step) < 1e-12:
            break
    return phi


def jacobian(phi, theta, b):       # how phi changes with theta and b
    return np.array([b * np.cos(theta - phi), np.sin(theta - phi)]) / ratio(phi, theta, b)


def log_ratio_slope(phi, theta, b):  # how ln(rho) changes with theta and b, with the needle following
    turn = np.array([1.0, 0.0]) - jacobian(phi, theta, b)  # change of delta
    return (np.array([0.0, np.cos(theta - phi)]) - b * np.sin(theta - phi) * turn) / ratio(phi, theta, b)


def distance_to_snap(phi, theta, b):
    """How far the field can still turn before the needle flips: followed in small steps, and estimated from the
    ratio and its slope."""
    slope_of_ratio = ratio(phi, theta, b) * log_ratio_slope(phi, theta, b)[0]
    estimate, turned = -ratio(phi, theta, b) / (2.0 * slope_of_ratio), 0.0
    while ratio(new := settle(phi, theta + turned + 1e-4, b), theta + turned + 1e-4, b) > 0 and abs(new - phi) < 0.05:
        phi, turned = new, turned + 1e-4
    return turned, estimate


def controller(phi, theta, b, goal, stable):
    """One step of an inverse Jacobian controller, with or without the cost of a soft needle."""
    rows, right = [np.sqrt(W_TRACK) * jacobian(phi, theta, b)], [np.sqrt(W_TRACK) * (goal - phi)]
    if stable:
        rows.append(np.sqrt(W_STABLE) * log_ratio_slope(phi, theta, b))
        right.append(-np.sqrt(W_STABLE) * (np.log(ratio(phi, theta, b)) - np.log(1.0 + B_MAX)))
    low, high = np.maximum(-SPEED, [-1.0, B_MIN - b]), np.minimum(SPEED, [1.0, B_MAX - b])
    return lsq_linear(np.vstack([*rows, np.eye(2)]), np.r_[right, 0.0, 0.0], (low - 1e-9, high + 1e-9)).x


def run(goals, stable, phi=0.9, b=1.15):
    theta = phi + np.pi - np.arcsin(phi / b)  # the field repels the needle
    log = [(phi, theta, b, ratio(phi, theta, b))]
    for goal in goals:
        move = controller(phi, theta, b, goal, stable)
        for _ in range(20):        # the needle follows in small steps
            theta, b = theta + move[0] / 20, b + move[1] / 20
            phi = settle(phi, theta, b)
        log.append((phi, theta, b, ratio(phi, theta, b)))
    return np.array(log)


GOALS = np.interp(np.arange(1, 161), [0, 40, 60, 140, 160], [0.9, 1.3, 1.3, 0.2, 0.2])

if __name__ == "__main__":
    for b in (0.5, 1.0, 1.5):      # two ways to hold the needle at the same angle
        for name, delta in (("attracted", np.arcsin(0.4 / b)), ("repelled", np.pi - np.arcsin(0.4 / b))):
            print(f"phi 0.4, b {b}: {name:9s} rho {ratio(0.4, 0.4 + delta, b):+.2f}")
    for b in (0.6, 0.45, 0.41, 0.4):  # and how they meet
        delta = np.arcsin(0.4 / b)
        print(f"phi 0.4, b {b:.2f}: angle to the field {np.degrees(delta):3.0f} or {180 - np.degrees(delta):3.0f} deg")
    at, e = (settle(0.9, 3.0, 1.15), 3.0, 1.15), 1e-5
    measured = [(settle(at[0], 3.0 + e, 1.15) - settle(at[0], 3.0 - e, 1.15)) / 2e-5,
                (settle(at[0], 3.0, 1.15 + e) - settle(at[0], 3.0, 1.15 - e)) / 2e-5]
    print("Jacobian", jacobian(*at), "by differences", np.array(measured))
    print("the field can turn by %.4f rad before the snap; estimated: %.4f" % distance_to_snap(*at))
    for name, stable in (("inverse Jacobian", False), ("with stability", True)):
        log = run(GOALS, stable)
        jumps = np.flatnonzero(np.abs(np.diff(log[:, 0])) > 0.5)
        print(f"{name:17s}: lowest rho {log[:, 3].min():.2f}, in the end {log[-1, 3]:.2f};",
              f"SNAP at step {jumps[0] + 1}" if len(jumps) else "no snap")
