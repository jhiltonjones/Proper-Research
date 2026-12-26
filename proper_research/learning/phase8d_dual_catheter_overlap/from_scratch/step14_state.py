"""Step 14. The path of the tip, and all that a controller wants to know about one state of the robot: values,
limits, and their slopes."""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from step01_instrument import to_world
from step06_beam import NOMINAL, Model
from step07_solve import solve
from step08_jacobian import add_slopes
from step09_stability import alignment, stability_slopes, tip_stiffness
from step10_arm import arm, theta_of, to_joints
from step11_limits import LEAST_RATIO, robot_margins

HOLD = 48  # steps for which the tip is held at the end of its path


def trapezoid(x, ramp=0.25):
    """Part of the way after the part x of the time: the speed rises, stays, and falls at the end."""
    top = 1.0 / (1.0 - ramp)  # the constant speed in the middle
    first, last = 0.5 * top * x**2 / ramp, 1.0 - 0.5 * top * (1.0 - x) ** 2 / ramp
    return np.where(x < ramp, first, np.where(x > 1.0 - ramp, last, top * (x - 0.5 * ramp)))


@dataclass
class Path:
    """A smooth curve through corners (forward, sideways, up) in mm. The tip waits at its start for `wait` steps,
    travels in `steps` steps, and is held at the end."""
    corners: tuple
    steps: int = 192
    wait: int = 0

    def __post_init__(self):
        corners = 1e-3 * np.array(self.corners, float)
        chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
        self.curve = CubicSpline(chord, corners, bc_type="natural")(np.linspace(0, chord[-1], 4001))
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.curve, axis=0), axis=1))]
        way = np.r_[np.zeros(self.wait), trapezoid(np.linspace(0, 1, self.steps + 1)), np.ones(HOLD)]
        self.travelled, self.last = self.s[-1] * way, len(way) - 1  # the way at every step, and the last step
        # where the tip has to be at every step, in the robot's frame
        self.goals = to_world(self.at(self.travelled))

    def at(self, travelled):
        """The place after so many metres (forward, sideways, up)."""
        return np.column_stack([np.interp(travelled, self.s, self.curve[:, i]) for i in range(3)])

    def goal(self, step):
        return self.goals[np.minimum(step, len(self.goals) - 1)]


PATHS = {"down": Path(((105, 0, 0), (106, 0, -5), (107, 0, -10), (108, 0, -15))),
         "side branch": Path(((80, 0, 0), (90, 0, 2), (100, -6, 5), (105, -16, 7), (107, -28, 7))),
         "S-bend": Path(((78, 0, 0), (86, 7, 4), (94, 12, 10), (102, 4, 15), (108, -9, 15), (113, -20, 10))),
         "loop": Path(((82, 0, 0), (92, 8, 2), (98, 16, 10), (96, 14, 20), (100, 2, 25), (108, -10, 20),
                       (113, -14, 10)), steps=256)}


@dataclass
class Belief:
    """What the controller takes the beam to be. Step 20 changes it while the controller runs."""
    model: Model = NOMINAL
    # how much longer the two catheters are than the robot thinks, m
    feed: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # tip error that the model does not explain, m
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # the inner catheter may be softer than the model by this factor: keep a margin for that
    softer: float = 1.0


BELIEF = Belief()
RATIO_UNIT = 0.01  # the stiffness ratio is counted in hundredths
MARGIN = 0.01  # stay this many units (0.05 mm) inside every limit: the QP takes them to be straight


@dataclass
class State:
    """The beam and the limits at one z. A limit holds while its margin is not negative. The last two margins
    are those of the stiffness ratio."""
    z: np.ndarray
    u: np.ndarray  # strains, to start the solver from at a state near this one
    beam: object
    tip: np.ndarray
    log_k: float  # of the tip stiffness in N/m, or 0 if it is above 1 N/m: firmer than that is no better
    margins: np.ndarray
    magnet: tuple  # its place and its frame
    alignment: float
    softer: float                 # that of the belief
    robot_slopes: np.ndarray      # of all margins but the last two
    magnet_slope: np.ndarray      # (6, 8): how the magnet moves and turns
    tip_slope: np.ndarray = None  # (3, 8), and so on: what `slopes` adds
    log_k_slope: np.ndarray = None
    margin_slopes: np.ndarray = None


def look(z, u=None, belief=BELIEF) -> State | None:
    """None if the beam has no stable shape there."""
    if z[6] - z[7] < 2.5e-4:
        return None
    theta = theta_of(z) + np.r_[np.zeros(6), belief.feed]
    beam = solve(theta, u, belief.model)
    if beam is None:
        return None
    robot, robot_slopes = robot_margins(z)
    r, R, J = arm(z[:6])
    ratios = 1.0 - belief.softer * (1.0 - beam.ratios)  # the magnets take more from a softer beam
    margins = np.r_[robot - MARGIN, (ratios - LEAST_RATIO) / RATIO_UNIT]
    log_k = min(0.0, float(np.log(tip_stiffness(beam)[0])))
    return State(z, beam.u, beam, beam.tips[0] + belief.offset, log_k, margins, (r, R), alignment(beam),
                 belief.softer, robot_slopes, np.hstack([J, np.zeros((6, 2))]))


def slopes(state) -> State:
    """Adds how everything changes with z."""
    beam = add_slopes(state.beam)
    rows = to_joints(np.vstack([beam.J[:3], stability_slopes(beam)]), state.z)
    state.tip_slope, state.log_k_slope = rows[:3], rows[3] * (state.log_k < 0.0)
    state.margin_slopes = np.vstack([state.robot_slopes, state.softer * rows[4:] / RATIO_UNIT])
    return state


if __name__ == "__main__":
    from time import perf_counter

    from step01_instrument import off
    from step11_limits import HEAD
    from step13_hold import start_state
    path = PATHS["S-bend"]
    speed = 1e4 * np.diff(path.travelled).max()
    print(f"S-bend: {1e3 * path.s[-1]:.0f} mm in {path.steps / 10:.1f} s; fastest {speed:.1f} mm/s")
    z, u = start_state(HEAD.touching([0.3, 0.0, 1.0]), path.at([0.0])[0], 0.060, pull=False)
    clock = perf_counter()
    state = slopes(look(z, u))
    print(f"one state with all slopes: {1e3 * (perf_counter() - clock):.0f} ms")
    measured = []
    for e in 1e-5 * np.eye(8):
        a, b = look(z + e, state.u), look(z - e, state.u)
        measured.append(np.r_[a.tip - b.tip, a.log_k - b.log_k, a.margins - b.margins] / 2e-5)
    measured = np.array(measured).T
    print(f"slopes off by: tip {off(state.tip_slope, measured[:3]):.0e}, ln k "
          f"{off(state.log_k_slope, measured[3]):.0e}, limits {off(state.margin_slopes, measured[4:]):.0e}")
    print(f"start: k {1e3 * np.exp(state.log_k):.1f} mN/m, alignment {state.alignment:+.2f}, "
          f"ratio {state.beam.ratios[0]:.2f}, z = {np.round(z, 3)}")
