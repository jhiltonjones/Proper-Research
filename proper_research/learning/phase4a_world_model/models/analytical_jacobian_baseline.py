"""Phase 4A Section 10, Model A: the analytical-Jacobian baseline, no
learning. A LOCAL linearization of the nonlinear beam equilibrium,
frozen at one "linearization state" (Section 15's open-loop definition:
initial measurement + candidate action sequence only -- no future
re-measurement).

Chain rule: d(tip)/d(state7) = d(tip)/d(p7) @ d(p7)/d(state7)
  - d(tip)/d(p7): the model's own closed-form/implicit-differentiation
    Jacobian (model.jacobian_tip_pose7), ~0.27s per call (measured) --
    cheap enough to call ONCE per linearization point, NOT per training
    sample or per tick.
  - d(p7)/d(state7): pure forward-kinematics sensitivity (no beam solve
    involved) -- finite-differenced here since it is a kinematic
    map, not a nonlinear equilibrium; this finite-difference is itself
    cheap (microseconds), unlike finite-differencing the beam solve.

This is NOT a re-derivation of the production AnalyticalBeamJacobianProvider
(which linearizes along a reference-tracking schedule's indexed states);
it is a fresh, schedule-independent local Jacobian usable at ANY
state7, needed because Phase 4A's free-exploration transitions are not
tied to a reference trajectory.
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np

Array = np.ndarray
_buf = io.StringIO()


def _fk_jacobian_p7_wrt_state7(plant, state7: Array, eps: Array | None = None) -> Array:
    """(7,7) finite-difference Jacobian of p7_from_state7 (pure
    kinematics, no solver call) -- cheap by construction."""
    if eps is None:
        eps = np.array([1e-5] * 6 + [1e-6])
    n = state7.shape[0]
    J = np.zeros((7, n))
    p0 = plant.p7_from_state7(state7)
    for i in range(n):
        s = state7.copy()
        s[i] += eps[i]
        J[:, i] = (plant.p7_from_state7(s) - p0) / eps[i]
    return J


@dataclass
class LocalJacobianLinearization:
    state7_0: Array
    tip0_base_m: Array
    dtip_dstate7: Array  # (3, 7)

    def predict(self, state7_future: Array) -> Array:
        delta = state7_future - self.state7_0
        return self.tip0_base_m + self.dtip_dstate7 @ delta


def linearize(plant, state7_0: Array) -> LocalJacobianLinearization:
    """Builds one frozen local linearization, in the beam-BASE frame
    (Section 7's coordinate convention), by solving once (via the
    plant.py wrapper, which already does the robot-to-base
    transform for the tip point) and rotating the model's own
    robot-frame Jacobian into the base frame with base_frame's linear
    (translation-free) vector map. Call ONCE per rollout window (e.g.
    once at the start of each open-loop evaluation episode), not once
    per tick."""
    with contextlib.redirect_stdout(_buf):
        sol0 = plant.solve(state7_0, commit=True, reuse_cache=True)
        p7_0 = plant.p7_from_state7(state7_0)
        dtip_r_dp7 = plant.model.jacobian_tip_pose7(p7_0)  # (3,7), robot frame
        dp7_dstate7 = _fk_jacobian_p7_wrt_state7(plant, state7_0)  # (7,7), frame-agnostic parameter Jacobian
    R_base_from_r = np.array([plant.base_frame.vector_to_base(e) for e in np.eye(3)]).T
    dtip_base_dp7 = R_base_from_r @ dtip_r_dp7
    dtip_dstate7 = dtip_base_dp7 @ dp7_dstate7
    return LocalJacobianLinearization(state7_0=state7_0.copy(), tip0_base_m=sol0.tip_base_m.copy(), dtip_dstate7=dtip_dstate7)


__all__ = ["LocalJacobianLinearization", "linearize"]
