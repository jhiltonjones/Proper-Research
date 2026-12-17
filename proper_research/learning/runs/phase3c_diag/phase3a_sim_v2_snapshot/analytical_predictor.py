"""Component B: the EXISTING analytical delay-aware MPC prediction
machinery (2026-12-13 Phase 3A directive, step 2.B). No new controller
is written here -- this module only constructs and wraps the real,
frozen, already-validated ``StagewiseTaskNullspaceDelayAwareMPC``
(gamma=0, R700, N=15, dt=0.1s, d=2 -- see ``CONTROLLER_JUSTIFICATION.md``)
through its verified ``solve_delay_aware()`` path, reusing the exact
construction helpers (``replay_common.build_mpc_config`` /
``build_beam_config`` / ``build_schedule``) the project's own offline
ablation studies use, NOT the generic ``.solve()`` path inherited from
the undelayed base class.

The existing analytical Jacobian (``step.jacobian_used``) is preserved
and exposed as-is -- per the directive, it is NOT replaced by M3's
autodiff Jacobian anywhere in this package.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from proper_research.controllers.mpc_delay_aware.stagewise_task_nullspace import (
    StagewiseTaskNullspaceDelayAwareMPC,
)
from proper_research.simulation.simulations.simulate_time_parameterized_configuration_mpc import (
    ConfigurationReference, load_configuration_reference,
)
from proper_research.studies.mpc_ablations import replay_common as rc

Array = np.ndarray

#   2026-09-12 base-calibration catch: the ORIGINAL rectangle plan
#   (plans/rectangle_10x15mm_skipglobal_2026-09-12, cited throughout
#   CONTROLLER_JUSTIFICATION.md's live-hardware evidence) is
#   STALE relative to this repository's CURRENT model calibration
#   (resolve_experiment/rig_calibration.py): solving THIS plan's own
#   reference.state[0] with the current model gives a tip 145mm/-50mm/
#   -23mm away from the plan's own desired_position_m[0], even though
#   the plan's own stored planned_position_error_m[0] is exactly 0.0
#   (i.e. it matched PERFECTLY against whatever model built it at the
#   time). The live hardware run also tracked that plan to ~1.1mm final
#   error, confirming the mismatch is specific to a LATER calibration
#   change, not a bug in the plan or the live system. The
#   "_basecorrected_2026-11-03" plan family was regenerated after that
#   change: solving ITS reference.state[0] with the CURRENT model
#   matches its own desired_position_m[0] to ~0.2mm (verified directly
#   before adopting it here) -- this is the plan this package uses.
DEFAULT_PLAN_DIR = "plans/rectangle_10x15mm_skipglobal_basecorrected_2026-11-03/time_parameterized_configuration_path"
DEFAULT_SCHEDULE_CACHE = "proper_research/learning/runs/phase3a_v1/rectangle_basecorrected_schedule_nocontact.npy"

# Frozen production values (CONTROLLER_JUSTIFICATION.md), reused verbatim --
# not retuned for this phase.
GAMMA = 0.0
INPUT_TRACKING_WEIGHT_R700 = 7.0
DELAY_SAMPLES = 2
BETA_D = 1.0
HORIZON_N = 15

# replay_common.build_mpc_config's OWN default for this one field (0.5
# rad/s^2) does NOT match the real deployed live-run config (confirmed
# from close_loop_logs/myrun/mpc_delay_aware_accumC_20260918T165039Z/
# summary.json: "joint_acceleration_limit_rad_s2": 0.4, matching
# CONTROLLER_JUSTIFICATION.md SS10's frozen |Delta u_q|<=0.04rad/0.1s tick).
# Passed explicitly below rather than relying on the helper's default --
# per the directive's "do not invent replacement actuator limits," the
# REAL deployed value is used, not the ablation-study helper's own
# (looser, undocumented-as-different) default.
JOINT_ACCELERATION_LIMIT_RAD_S2 = 0.4


def load_reference(plan_dir: str = DEFAULT_PLAN_DIR) -> ConfigurationReference:
    return load_configuration_reference(plan_dir, require_planned_beam_feasible=False)


def build_jacobian_schedule(
    plan_dir: str = DEFAULT_PLAN_DIR, cache_path: str = DEFAULT_SCHEDULE_CACHE,
) -> Array:
    """The genuine (contact=False) analytical-Jacobian schedule for the
    reference trajectory, precomputed once per reference sample and
    cached to disk (~90-150s the first time, per replay_common's own
    docstring -- this IS the "measured computational cost" the directive
    asks to establish before any larger evaluation)."""
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    schedule = rc.build_schedule(plan_dir, cache_path, contact=False)
    elapsed = time.time() - t0
    if elapsed > 1.0:
        print(f"[analytical_predictor] built fresh Jacobian schedule for {plan_dir} in {elapsed:.1f}s "
              f"-> cached at {cache_path}")
    return schedule


def build_controller(
    reference: ConfigurationReference, schedule: Array,
    *, horizon: int = HORIZON_N,
) -> StagewiseTaskNullspaceDelayAwareMPC:
    dt = float(reference.sample_period_s)
    mpc_config = rc.build_mpc_config(
        dt=dt, horizon=horizon, input_tracking_weight=INPUT_TRACKING_WEIGHT_R700,
        joint_acceleration_limit_rad_s2=JOINT_ACCELERATION_LIMIT_RAD_S2,
    )
    beam_config = rc.build_beam_config()
    return StagewiseTaskNullspaceDelayAwareMPC(
        gamma=GAMMA, reference=reference, config=mpc_config, beam_config=beam_config,
        reference_position_jacobians=schedule, delay_samples=DELAY_SAMPLES, beta_d=BETA_D,
    )


@dataclass
class AnalyticalPrediction:
    command: Array  # (7,) u_0 to apply THIS tick
    predicted_beam_positions_m: Array  # (N, 3), beam-base-equivalent R-frame per the MPC's own convention
    predicted_states: Array  # (N, 7) physical (delayed) predicted actuator configs
    predicted_commands: Array  # (N, 7) commanded (accumulator) predicted configs
    jacobian_used: Array  # (3, n) -- the EXISTING analytical Jacobian at this tick, preserved as-is
    success: bool
    solve_time_s: float
    objective: float
    raw_step: Any


class AnalyticalDelayAwareMPC:
    """Component B wrapper. One MPC instance per episode (its internal
    warm-start/jacobian-adaptation state is NOT reset between calls
    within an episode; call ``reset()`` or build a fresh instance for a
    new episode, matching the real controller's own lifecycle)."""

    def __init__(self, reference: ConfigurationReference, schedule: Array, *, horizon: int = HORIZON_N) -> None:
        self.reference = reference
        self.schedule = schedule
        self.horizon = horizon
        self.controller = build_controller(reference, schedule, horizon=horizon)

    def reset(self) -> None:
        self.controller = build_controller(self.reference, self.schedule, horizon=self.horizon)

    def predict_for_candidate(
        self, *, z_meas: Array, q_cmd: Array, q_cmd_prev: Array, insertion_m: float,
        measured_beam_position: Array, control_index: int, previous_input: Array,
        candidate_sequence: Array,
    ) -> Array:
        """Evaluate an ARBITRARY candidate control sequence (H,7) -- not
        necessarily the QP's own solution -- through the SAME linear
        beam-prediction map ``solve_delay_aware`` uses for the sequence
        it actually chooses (2026-11-19 fix's own documented formula:
        ``predicted_beam = desired_position + G@v + constant_error``,
        see ``delay_aware_mpc.py`` lines ~1460-1479). Read-only: does not
        advance the controller's warm-start or jacobian-adaptation
        state (``_dynamic_qp_terms_exec`` is a pure function of its
        arguments; only ``solve_delay_aware``'s QP ``.solve()``/
        ``_jac_adapt.step()`` calls mutate controller state, and neither
        is invoked here). Returns (H, 3) predicted beam/tip positions in
        the controller's native ROBOT FRAME R, truncated/padded to the
        controller's own horizon N if ``candidate_sequence`` has a
        different length."""
        ctrl = self.controller
        z_meas = np.asarray(z_meas, dtype=float).reshape(7)
        q_cmd = np.asarray(q_cmd, dtype=float).reshape(6)
        q_cmd_prev = np.asarray(q_cmd_prev, dtype=float).reshape(6)
        previous = np.asarray(previous_input, dtype=float).reshape(7)
        beam_position = np.asarray(measured_beam_position, dtype=float).reshape(3)
        x_exec = np.concatenate([q_cmd, q_cmd_prev, [float(insertion_m)]])

        instantaneous, estimated = ctrl._estimate_output_residual(
            measured_state=z_meas, measured_beam_position=beam_position, control_index=control_index,
        )
        q_meas6 = z_meas[:6].copy()
        _, _, beam_terms = ctrl._dynamic_qp_terms_exec(
            x_exec=x_exec, previous_input=previous, control_index=control_index,
            estimated_residual=estimated, jacobian_adaptation_g=0.0, jacobian_adaptation_q_meas6=q_meas6,
        )
        v = np.zeros(ctrl.nu)
        cand = np.asarray(candidate_sequence, dtype=float).reshape(-1, ctrl.m)
        n_fill = min(cand.shape[0], ctrl.N)
        v = v.reshape(ctrl.N, ctrl.m)
        v[:n_fill] = cand[:n_fill]
        v = v.reshape(ctrl.nu)

        predicted_beam_vector = (
            beam_terms["desired_position"].reshape(3 * ctrl.N) + beam_terms["G"] @ v + beam_terms["constant_error"]
        )
        return predicted_beam_vector.reshape(ctrl.N, 3)[:n_fill]

    def predict(
        self, *, z_meas: Array, q_cmd: Array, q_cmd_prev: Array, insertion_m: float,
        measured_beam_position: Array, control_index: int, previous_input: Array,
    ) -> AnalyticalPrediction:
        t0 = time.time()
        step = self.controller.solve_delay_aware(
            z_meas=z_meas, q_cmd=q_cmd, q_cmd_prev=q_cmd_prev, insertion_m=insertion_m,
            measured_beam_position=measured_beam_position, control_index=control_index,
            previous_input=previous_input,
        )
        solve_time_s = time.time() - t0
        return AnalyticalPrediction(
            command=np.asarray(step.command, dtype=float).copy(),
            predicted_beam_positions_m=np.asarray(step.predicted_beam_positions, dtype=float).copy(),
            predicted_states=np.asarray(step.predicted_states, dtype=float).copy(),
            predicted_commands=np.asarray(step.predicted_commands, dtype=float).copy(),
            jacobian_used=np.asarray(step.jacobian_used, dtype=float).copy(),
            success=bool(step.success), solve_time_s=solve_time_s,
            objective=float(step.objective), raw_step=step,
        )


__all__ = [
    "AnalyticalDelayAwareMPC", "AnalyticalPrediction", "load_reference", "build_jacobian_schedule",
    "build_controller", "DEFAULT_PLAN_DIR", "DEFAULT_SCHEDULE_CACHE", "GAMMA",
    "INPUT_TRACKING_WEIGHT_R700", "DELAY_SAMPLES", "BETA_D", "HORIZON_N",
]
