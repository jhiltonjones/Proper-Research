"""The closed-form two-catheter beam in compiled form: the numbers of dual_catheter_analytic.py, about 20 times faster.

dual_catheter_fast.c holds the equations. It is compiled at the first import, with the system's C compiler, and again
whenever it changes. The model's parameters are arguments here, not constants, so that a controller can adapt them.

Run: python3 dual_catheter_fast.py        checks everything against the Python model, and times both.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import ctypes
import hashlib
import io
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.linalg.cython_lapack
from scipy.interpolate import CubicSpline

import dual_catheter_analytic as an

SOURCE = Path(__file__).with_name("dual_catheter_fast.c")
FLAGS = ("-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-fPIC", "-shared")
TUBE_RADII_M = (0.9e-3, 1.75e-3)                         # inner and outer catheter
WALL_STIFFNESS = 60.0                                    # N/m at each point: 100 to 1000 times stiffer than the tip
WALL_SAMPLE_M = 1e-3
HELD_BY_WALL = 1e-6                                      # N/m, the tip stiffness where nothing but the walls keeps the beam in its shape
_double3 = ctypes.c_double * 3
_row = ctypes.c_double * 8


class Model(ctypes.Structure):
    """The beam's parameters. `Model.nominal()` is the instrument of dual_catheter_analytic.py."""
    _fields_ = [("K_inner", _double3), ("K_outer", _double3), ("moment", _double3 * 2), ("length", ctypes.c_double * 2),
                ("p0", _double3), ("R0", _double3 * 3), ("wall_free", ctypes.c_double * 2), ("wall_stiffness", ctypes.c_double),
                ("wall", ctypes.c_void_p), ("samples", ctypes.c_int)]

    @classmethod
    def nominal(cls, p0, q0, stiffness=(1.0, 1.0)) -> Model:
        """`stiffness` scales the inner and the outer catheter."""
        w, x, y, z = np.asarray(q0, float) / np.linalg.norm(q0)
        S = an.skew(np.array([x, y, z]))
        model = cls()
        model.set(K_inner=stiffness[0] * an._K_INNER, K_outer=stiffness[1] * an._K_OUTER,
                  moment=np.array([an.INNER.moment_body, an.OUTER.moment_body]), length=[an.INNER.length_m, an.OUTER.length_m],
                  p0=p0, R0=np.eye(3) + 2.0 * w * S + 2.0 * S @ S)
        return model

    def set(self, **values) -> None:
        for name, value in values.items():
            np.ctypeslib.as_array(getattr(self, name))[...] = value

    def set_walls(self, line: np.ndarray, radius: float, stiffness: float = WALL_STIFFNESS) -> None:
        """Puts the beam into a vessel of this radius around the smooth curve through the points `line` (n, 3), all in m."""
        along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        curve, s = CubicSpline(along, line), np.linspace(0.0, along[-1], int(along[-1] / WALL_SAMPLE_M) + 2)
        self._wall = np.ascontiguousarray(np.hstack([curve(s), curve(s, 1) * s[1]]))         # kept here: the C side has only a pointer
        self.wall, self.samples, self.wall_stiffness = self._wall.ctypes.data, len(s), stiffness
        self.wall_free[:] = np.maximum(radius - np.array(TUBE_RADII_M), 2e-4)

    def share_walls(self, other: Model) -> None:
        """Takes over the vessel of another model, if it has one."""
        if other.wall:
            self._wall, self.wall, self.samples, self.wall_stiffness = other._wall, other.wall, other.samples, other.wall_stiffness
            self.wall_free[:] = other.wall_free[:]


class _Shape(ctypes.Structure):
    _fields_ = [("tips", _double3 * 2), ("nodes", _double3 * (an.N_SEG + 1)), ("energy", ctypes.c_double),
                ("tip_stiffness", ctypes.c_double), ("alignment", ctypes.c_double), ("wall_force", ctypes.c_double),
                ("ratios", ctypes.c_double * 2), ("weakest", _double3),
                ("d_tips", _row * 3 * 2), ("d_log_k", _row), ("d_ratios", _row * 2), ("d_alignment", _row)]


class Shape:
    """A stable shape: tips (2, 3), nodes, energy (J), tip_stiffness (N/m), alignment, wall_force (N), ratios (2,), weakest (3,); and once
    `add_slopes` has run d_tips (2, 3, 8), d_log_k, d_ratios, d_alignment in theta = [r, m, L_inner, L_outer]. The tip stiffness and the
    ratios are those that tube and magnets give without the stiffness of the walls."""

    def __init__(self, model, theta, u, raw, iterations):
        self.model, self.theta, self.u, self._raw, self.iterations = model, theta, u, raw, iterations

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = getattr(self._raw, name)
        return value if isinstance(value, float) else np.ctypeslib.as_array(value)

    def add_slopes(self, tips_only=False) -> bool:
        """False if the shape is so close to a snap that the slopes mean nothing."""
        ok = _c.describe(ctypes.byref(self.model), self.theta, self.u, 1 if tips_only else 2, ctypes.byref(self._raw))
        return bool(ok) and (tips_only or bool(np.all(np.isfinite(self.d_log_k))))


def _load() -> ctypes.CDLL:
    code = SOURCE.read_bytes()
    library = Path(tempfile.gettempdir()) / f"dual_catheter_fast_{os.getuid()}_{hashlib.sha256(code + ' '.join(FLAGS).encode()).hexdigest()[:16]}.so"
    if not library.exists():
        fresh = library.with_suffix(f".{os.getpid()}")
        subprocess.run(["cc", *FLAGS, str(SOURCE), "-lm", "-o", str(fresh)], check=True)
        fresh.replace(library)                                              # so that parallel processes never see half a file
    c = ctypes.CDLL(str(library))
    capsule = scipy.linalg.cython_lapack.__pyx_capi__["dsyevr"]
    ctypes.pythonapi.PyCapsule_GetName.restype, ctypes.pythonapi.PyCapsule_GetName.argtypes = ctypes.c_char_p, [ctypes.py_object]
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    c.prepare.argtypes = [ctypes.c_void_p]
    c.prepare(ctypes.pythonapi.PyCapsule_GetPointer(capsule, ctypes.pythonapi.PyCapsule_GetName(capsule)))
    vector = np.ctypeslib.ndpointer(float, flags="C_CONTIGUOUS")
    c.solve.argtypes = [ctypes.POINTER(Model), vector, vector, ctypes.c_double, ctypes.c_double, ctypes.c_int]
    c.describe.argtypes = [ctypes.POINTER(Model), vector, vector, ctypes.c_int, ctypes.POINTER(_Shape)]
    c.arm.argtypes, c.arm.restype = [vector] * 6, None
    c.head_distance.argtypes, c.head_distance.restype = [vector] * 4, ctypes.c_double
    return c


_c = _load()


def solve(model: Model, theta, u=None, *, ratios=True, tol=1e-7, max_step=10.0, max_iter=200) -> Shape | None:
    """The stable shape reached from strains `u`, as dual_catheter_analytic.solve; None if there is none. Without
    `ratios`, the two stiffness ratios are left out, which saves a third of the time."""
    theta = np.array(theta, float)
    u = np.zeros(3 * an.N_SEG) if u is None else np.array(u, float).reshape(-1)
    iterations = _c.solve(ctypes.byref(model), theta, u, tol, max_step, max_iter)
    if iterations <= 0:
        return None
    raw = _Shape()
    if not _c.describe(ctypes.byref(model), theta, u, 0 if ratios else 1, ctypes.byref(raw)):
        return None
    return Shape(model, theta, u, raw, iterations)


def arm(dh: np.ndarray, tool: np.ndarray, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pose of the magnet (4, 4), axis of the flange (3,), and Jacobian [position; rotation] (6, 6)."""
    T, axis, J = np.empty((4, 4)), np.empty(3), np.empty((6, 6))
    _c.arm(dh, tool, np.array(q, float), T, axis, J)
    return T, axis, J


def head_distance(centre: np.ndarray, semi_axes: np.ndarray, point) -> tuple[float, np.ndarray]:
    normal = np.empty(3)
    return _c.head_distance(centre, semi_axes, np.array(point, float), normal), normal


# ---------------------------------------------------------------------------
# Checks against the Python model
# ---------------------------------------------------------------------------
def main() -> None:
    import dual_catheter_configurations as conf
    import dual_catheter_head_map as hm
    with contextlib.redirect_stdout(io.StringIO()):
        import dual_catheter_multibranch_mpc as mb
    data = np.load(hm.OUT_DIR / "map_head.npz")
    poses = {name: data[name] for name in ("position", "dipole", "L_inner", "L_outer", "u")}
    rng, model, worst = np.random.default_rng(0), Model.nominal(hm.SCENE.p0, hm.SCENE.q0), {}
    relative = lambda a, b: float(np.abs(np.asarray(a) - b).max() / max(np.abs(b).max(), 1e-300))
    seconds, both, only_one = [0.0] * 4, 0, 0
    for i in rng.choice(len(poses["u"]), 300, replace=False):
        theta = np.r_[hm.to_world(poses["position"][i] + 0.01 * rng.normal(size=3)), hm.SCENE.moment * (poses["dipole"][i] @ hm.AXES),
                      poses["L_inner"][i], poses["L_outer"][i]]
        start = poses["u"][i] if i % 3 else None                            # some from a straight beam, far from the solution
        clock = [time.perf_counter()]
        python = an.solve(theta[6], theta[7], theta[:3], theta[3:6], hm.SCENE.p0, hm.SCENE.q0, start)
        clock.append(time.perf_counter())
        fast = solve(model, theta, start)
        clock.append(time.perf_counter())
        if python.converged != (fast is not None):
            only_one += 1
            continue
        if fast is None:
            continue
        both += 1
        cfg = python.configuration
        G, d_tips = cfg.parameter_derivatives()
        du = -np.linalg.solve(cfg.hessian(), G)
        stability = mb.stability_slopes(cfg, du, theta[:3], theta[3:6], theta[6:])
        bends = cfg.jacobian(), mb.mm.alignment_gradient(cfg, du, d_tips[:3])
        clock.append(time.perf_counter())
        assert fast.add_slopes()
        clock.append(time.perf_counter())
        seconds = [s + b - a for s, a, b in zip(seconds, clock[:-1], clock[1:])]
        for name, a, b in (("strains", fast.u, python.u_flat), ("tips", fast.tips, cfg.tips), ("energy", fast.energy, cfg.energy()),
                           ("tip stiffness", fast.tip_stiffness, conf.tip_stiffness(cfg)), ("alignment", fast.alignment, conf.alignment(cfg.loads[0])),
                           ("stiffness ratios", fast.ratios, mb.snap_modes(cfg)[0]), ("tip Jacobian", fast.d_tips.reshape(6, 8), bends[0]),
                           ("alignment slope", fast.d_alignment, bends[1]), ("tip stiffness slope", fast.d_log_k, stability[0]),
                           ("stiffness ratio slopes", fast.d_ratios, stability[1:])):
            worst[name] = max(worst.get(name, 0.0), relative(a, b))
    print(f"{both} shapes compared; {only_one} where only one of the two solvers found a stable shape")
    for name, value in worst.items():
        print(f"  {name:24s} largest relative difference {value:.1e}")
    print(f"Solve: {1e3 * seconds[0] / both:.2f} ms in Python, {1e3 * seconds[1] / both:.3f} ms compiled; "
          f"slopes: {1e3 * seconds[2] / both:.2f} and {1e3 * seconds[3] / both:.3f} ms")

    dh, tool = arm_parameters()
    miss = 0.0
    for q in rng.uniform(-2.5, 2.5, (200, 6)):
        pose = mb.arm(q)
        T, axis, J = arm(dh, tool, q)
        miss = max(miss, np.abs(T - pose.T_R_target).max(), np.abs(axis - pose.T_R_F[:3, 2]).max(), np.abs(J - mb.arm_jacobian(q)).max())
    print(f"Arm: largest difference {miss:.1e}")
    centre, semi_axes, miss = np.array(hm.HEAD.centre), np.array(hm.HEAD.semi_axes), 0.0
    for p in rng.uniform(-0.25, 0.25, (500, 3)) + centre:
        (a, n), (b, m) = head_distance(centre, semi_axes, p), hm.HEAD.distance(p)
        miss = max(miss, abs(a - b), np.abs(n - m).max())
    print(f"Head: largest difference {miss:.1e}")


def arm_parameters() -> tuple[np.ndarray, np.ndarray]:
    """The robot's joint parameters and the pose of the magnet on its flange, for `arm`."""
    with contextlib.redirect_stdout(io.StringIO()):
        import dual_catheter_multibranch_mpc as mb
    dh = mb.mpc._DH
    return np.ascontiguousarray(np.column_stack([dh.a_m, dh.d_m, dh.alpha_rad, dh.theta_offset_rad]), float), np.ascontiguousarray(mb._TOOL, float)


if __name__ == "__main__":
    main()
