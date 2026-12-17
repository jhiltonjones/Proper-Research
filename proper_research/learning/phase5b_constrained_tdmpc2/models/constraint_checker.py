"""Phase 5B Section 4 -- full-horizon, non-learned geometric feasibility
checking, reused by the constrained planner (constrained_planner.py).

Root-cause context (see ../../runs/phase5b_constrained_tdmpc2_v1/
SECTION2_FAILURE_DIAGNOSIS.md): every Phase 5A evaluation failure was a
TCP-workspace violation that Phase 5A's planner could not see, because
its single-step feasibility check structurally omitted
`tcp_workspace_margin_m` (it needs the magnet position in the ROBOT
frame, computed via forward kinematics, which that check never called).
This module fixes that by independently propagating the REAL
`DelayAccumulator` bookkeeping (not the learned latent dynamics) for
every candidate action SEQUENCE across the full planning horizon, using
the plant's own forward kinematics (`NonlinearFreeSpacePlant.
p7_from_state7` -- closed-form, ~0.15ms/call, NOT the nonlinear beam
equilibrium solve `plant.solve()`) to get the real magnet/TCP position
at each stage.

Constraint families enforced (all backed by real deployed
`ActuatorLimits` values, same convention as `constraints.py`):
  - joint/insertion state-box margin (`joint_insertion_box_margin`)
  - TCP/magnet workspace-box margin (`tcp_workspace_margin_m`) -- via FK
  - raw velocity margin (`velocity_margin`)
  - command-increment / joint-acceleration margin (`acceleration_margin`,
    NEW in Phase 5B: `ActuatorLimits.joint_acceleration_limit_rad_s2` is
    a real, already-deployed limit that was never checked anywhere in
    the Phase 5A/5B learning pipeline before this)

Explicitly NOT computed, for the same reason `constraints.py` already
discloses: magnet-exclusion-radius and magnet-Z-workspace margins exist
in the real production controller but are only active when specific
plan metadata (`magnet_exclusion`, `magnet_exclusion_clearance`) is set,
which the rectangle plan used throughout this environment does not set.
Confirmed inapplicable (checked `GuidewireTrackingEnv`'s plan loading --
no such metadata is ever populated here), not silently skipped.

"Pending delayed-command tail": even after a candidate's H-step horizon
ends, the last `delay_samples` (=2) commanded joint vectors have not
yet become physical (`DelayAccumulator.q_phys()`'s 2-sample lag). This
checker evaluates the physical states those already-committed-but-not-
yet-realized commands will eventually produce too, not just the states
realized strictly within the nominal horizon.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proper_research.learning.phase3a_sim.constraints import (
    joint_insertion_box_margin, tcp_workspace_margin_m, velocity_margin,
)
from proper_research.learning.phase3a_sim.state import ActuatorLimits, DEFAULT_LIMITS
from proper_research.learning.phase3a_sim.delay_model import DELAY_SAMPLES_JOINTS, CONTROL_PERIOD_S
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant

Array = np.ndarray


def acceleration_margin(u_t: Array, u_prev: Array, limits: ActuatorLimits, dt: float = CONTROL_PERIOD_S) -> float:
    """NEW (Phase 5B): command-increment / joint-acceleration margin,
    |u_t[:6] - u_prev[:6]| / dt <= joint_acceleration_limit_rad_s2.
    Negative means the increment between consecutive commands already
    violates the real deployed acceleration limit."""
    u_t = np.asarray(u_t, dtype=float).reshape(7)
    u_prev = np.asarray(u_prev, dtype=float).reshape(7)
    accel = np.abs(u_t[:6] - u_prev[:6]) / dt
    return float(np.min(limits.joint_acceleration_limit_rad_s2 - accel))


@dataclass
class CandidateFeasibility:
    feasible: Array  # (N,) bool
    margin_box: Array  # (N,) min over all checked stages+tail
    margin_tcp: Array  # (N,) min over all checked stages+tail (NaN if check_tcp=False)
    margin_vel: Array  # (N,) min over horizon
    margin_accel: Array  # (N,) min over horizon
    rejection_reason: list  # (N,) str family name or None


class FullHorizonConstraintChecker:
    def __init__(self, plant: NonlinearFreeSpacePlant, limits: ActuatorLimits = DEFAULT_LIMITS,
                 delay_samples: int = DELAY_SAMPLES_JOINTS, dt: float = CONTROL_PERIOD_S):
        self.plant = plant
        self.limits = limits
        self.delay_samples = delay_samples
        self.dt = dt

    def _propagate_one(self, c_hist_real: list[Array], L_real: float, prev_action_real: Array,
                        candidate_env: Array, check_tcp: bool) -> dict:
        """candidate_env: (H, 7) env-unit actions. Returns the minimum
        margin for each constraint family across every horizon stage AND
        the pending delayed-command tail, for this ONE candidate."""
        c_hist = list(c_hist_real)  # copy of the list; entries are only appended to, never mutated in place
        L = float(L_real)
        H = candidate_env.shape[0]
        margins_box, margins_tcp, margins_vel, margins_accel = [], [], [], []
        u_prev = np.asarray(prev_action_real, dtype=float)

        for t in range(H):
            u_t = np.asarray(candidate_env[t], dtype=float)
            margins_vel.append(velocity_margin(u_t, self.limits))
            margins_accel.append(acceleration_margin(u_t, u_prev, self.limits, self.dt))
            u_prev = u_t
            c_hist.append(c_hist[-1] + self.dt * u_t[:6])
            L = L + self.dt * float(u_t[6])

            k = len(c_hist) - 1
            idx = max(0, k - self.delay_samples)
            state7 = np.concatenate([c_hist[idx], [L]])
            margins_box.append(joint_insertion_box_margin(state7, self.limits))
            if check_tcp:
                magnet_pos_r = self.plant.p7_from_state7(state7)[0:3]
                margins_tcp.append(tcp_workspace_margin_m(magnet_pos_r, self.limits))

        k_final = len(c_hist) - 1
        for extra in range(1, self.delay_samples + 1):
            idx = k_final - self.delay_samples + extra
            if 0 <= idx <= k_final:
                state7 = np.concatenate([c_hist[idx], [L]])  # insertion undelayed: already final
                margins_box.append(joint_insertion_box_margin(state7, self.limits))
                if check_tcp:
                    magnet_pos_r = self.plant.p7_from_state7(state7)[0:3]
                    margins_tcp.append(tcp_workspace_margin_m(magnet_pos_r, self.limits))

        return {
            "margin_box": min(margins_box) if margins_box else float("inf"),
            "margin_tcp": min(margins_tcp) if margins_tcp else float("nan"),
            "margin_vel": min(margins_vel) if margins_vel else float("inf"),
            "margin_accel": min(margins_accel) if margins_accel else float("inf"),
        }

    def check_batch(self, c_hist_real: list[Array], L_real: float, prev_action_real: Array,
                     candidates_env: Array, check_tcp: bool = True) -> CandidateFeasibility:
        """candidates_env: (N, H, 7). Independent of the learned model
        throughout -- every margin here comes from the real
        `DelayAccumulator` bookkeeping, the real plant's forward
        kinematics, and the real deployed `ActuatorLimits`."""
        N = candidates_env.shape[0]
        feasible = np.zeros(N, dtype=bool)
        mbox = np.zeros(N); mtcp = np.full(N, np.nan); mvel = np.zeros(N); macc = np.zeros(N)
        reasons: list = [None] * N
        for i in range(N):
            m = self._propagate_one(c_hist_real, L_real, prev_action_real, candidates_env[i], check_tcp)
            mbox[i], mtcp[i], mvel[i], macc[i] = m["margin_box"], m["margin_tcp"], m["margin_vel"], m["margin_accel"]
            ok = (m["margin_box"] >= 0) and (m["margin_vel"] >= 0) and (m["margin_accel"] >= 0)
            if check_tcp:
                ok = ok and (m["margin_tcp"] >= 0)
            feasible[i] = ok
            if not ok:
                candidates_list = [("box", m["margin_box"]), ("velocity", m["margin_vel"]), ("acceleration", m["margin_accel"])]
                if check_tcp:
                    candidates_list.append(("tcp_workspace", m["margin_tcp"]))
                reasons[i] = min(candidates_list, key=lambda kv: kv[1])[0]
        return CandidateFeasibility(feasible, mbox, mtcp, mvel, macc, reasons)

    def check_single(self, c_hist_real: list[Array], L_real: float, prev_action_real: Array,
                      candidate_env: Array, check_tcp: bool = True) -> tuple[bool, dict]:
        """Convenience wrapper for re-verifying ONE sequence (e.g. the
        elite-averaged mean) after batch selection."""
        result = self.check_batch(c_hist_real, L_real, prev_action_real, candidate_env[None], check_tcp)
        m = {"margin_box": result.margin_box[0], "margin_tcp": result.margin_tcp[0],
             "margin_vel": result.margin_vel[0], "margin_accel": result.margin_accel[0],
             "reason": result.rejection_reason[0]}
        return bool(result.feasible[0]), m


__all__ = ["FullHorizonConstraintChecker", "CandidateFeasibility", "acceleration_margin"]
