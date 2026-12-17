"""Reuse of the EXISTING, already-validated delay/execution-accumulator
convention (2026-12-13 Phase 3A directive, step 6) -- no new delay model
is invented here.

Physical facts (confirmed from
``proper_research.controllers.mpc_delay_aware.prediction`` and
``CONTROLLER_JUSTIFICATION.md`` SS2, not re-derived):

- Six UR joints: ``delay_samples=2``. A command's first joint-velocity
  term (``u_{q,0}``) affects the PHYSICAL joint configuration only from
  the 3rd predicted stage onward (``q_phys_{3|k}``); stages 1-2 are
  already-committed history (``c_{k-1}``, ``c_k``).
- Insertion: UNDELAYED (identified separately from the six joints).
- The real system's own command-accumulator convention, read directly
  out of ``replay_common.reconstruct_solve_inputs`` (which rebuilds
  ``solve_delay_aware`` kwargs from an actual logged run, not an
  independent re-derivation):

      c_0 = q_meas_0                      (accumulator seeded from the
                                            first measurement)
      c_{k+1} = c_k + dt * u_{q,0,k}       (accumulator advances by
                                            THIS tick's chosen command)
      q_cmd fed into tick k's solve  = c_k      (the accumulator's
                                                  value going INTO this
                                                  tick, i.e. already
                                                  advanced by tick k-1's
                                                  command)
      q_cmd_prev fed into tick k's solve = c_{k-1}
      q_phys_k (the TRUE physical joint configuration realized this
                tick, in a from-scratch simulation rather than a replay
                of real hardware) = c_{k-2}   (2-sample delay)

  Insertion has no such split: L_phys_k = L_k = L_{k-1} + dt*u_{L,0,k-1}
  (updated every tick, no accumulator/physical distinction).

This module owns exactly this bookkeeping (``DelayAccumulator``) plus a
thin re-export of ``prediction.py``'s condensed matrices for anyone
wanting the closed-form (E, S) horizon-prediction operator instead of
the step-by-step recursion.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from proper_research.controllers.mpc_delay_aware.prediction import (
    build_delay_prediction_matrices,
    predict_z_phys,
)

Array = np.ndarray

DELAY_SAMPLES_JOINTS = 2  # frozen, validated (CONTROLLER_JUSTIFICATION.md SS2); not re-tuned here
CONTROL_PERIOD_S = 0.1  # 10 Hz outer control tick, matches the frozen production controller


@dataclass
class DelayAccumulator:
    """Maintains the execution-C accumulator and the 2-sample physical-
    joint delay queue for ONE simulated episode. Separate from the
    nonlinear plant itself: this class only tracks WHICH commanded
    joint vector becomes "physical" on each tick; the plant
    (``nonlinear_plant.py``) is what actually re-solves the beam
    equilibrium at that physical configuration.
    """

    c_hist: list[Array] = field(default_factory=list)  # c_hist[i] = accumulator value at tick i (i=0 is c_0)
    L: float = 0.0
    delay_samples: int = DELAY_SAMPLES_JOINTS
    dt: float = CONTROL_PERIOD_S

    def reset(self, *, q0: Array, L0: float) -> None:
        q0 = np.asarray(q0, dtype=float).reshape(6)
        self.c_hist = [q0.copy()]
        self.L = float(L0)

    @property
    def tick(self) -> int:
        """Index of the NEXT tick to be solved (= len(c_hist) - 1, since
        c_hist already contains c_0..c_{tick})."""
        return len(self.c_hist) - 1

    def q_cmd_pair(self) -> tuple[Array, Array]:
        """(q_cmd, q_cmd_prev) to feed solve_delay_aware() for the CURRENT
        tick -- i.e. (c_k, c_{k-1}), using c_{-1}=c_0 for the very first
        tick (matches reconstruct_solve_inputs's i==0/i==1 special cases)."""
        k = self.tick
        c_k = self.c_hist[k]
        c_km1 = self.c_hist[k - 1] if k >= 1 else self.c_hist[0]
        return c_k.copy(), c_km1.copy()

    def q_phys(self) -> Array:
        """The TRUE physical joint configuration realized at the CURRENT
        tick: c_{k - delay_samples}, clamped to c_0 for the startup
        transient (matches real hardware: before the pipe fills, the
        physical joints simply haven't moved yet)."""
        k = self.tick
        idx = max(0, k - self.delay_samples)
        return self.c_hist[idx].copy()

    def advance(self, u_joint_rate: Array, u_insertion_rate: float) -> None:
        """Apply ONE tick's chosen command: advance the accumulator (joints)
        and the insertion state (undelayed) by one control period."""
        u_joint_rate = np.asarray(u_joint_rate, dtype=float).reshape(6)
        c_next = self.c_hist[-1] + self.dt * u_joint_rate
        self.c_hist.append(c_next)
        self.L = float(self.L + self.dt * float(u_insertion_rate))


__all__ = [
    "DelayAccumulator", "DELAY_SAMPLES_JOINTS", "CONTROL_PERIOD_S",
    "build_delay_prediction_matrices", "predict_z_phys",
]
