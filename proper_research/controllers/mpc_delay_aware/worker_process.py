"""Process-isolated MPC solve (2026-09-18).

Root cause established via `rectangle_stage_a/mpc_stationary_stress_test.py`
(no-motion, 180s, 1800 ticks): a SUSTAINED run of moderately-heavy per-tick
QP solves (5 consecutive ticks at 55-104ms, one exceeding the full 100ms
control period) directly precedes a PERMANENT freeze of the RTDE receive
connection -- both a value-based check and an independent
`rtde_receive.getTimestamp()`-based check age in exact lockstep with
wall-clock time from that point on, confirming a genuine connection wedge
(matching the "heavy CPU-bound work in the same process" mechanism this
project's rectangle_stage_a/README.md already documents for the LTV
schedule build, just triggered here by a burst of per-tick solves instead
of one long block). `close_loop_path_follow.py`'s existing reconnect-and-
verify logic only runs once, before the control loop starts -- nothing
recovers a mid-loop freeze.

Fix: move the QP solve to a SEPARATE process (not a thread -- the GIL is
exactly what let per-tick solve cost starve the RTDE/camera threads).
Process A (the caller: RTDE + camera + servoJ dispatch + the execution-C
accumulator) owns every hardware handle and is the single source of truth
for q_cmd/q_cmd_prev/u_applied_prev. Process B (this module's
`_worker_main`) owns only the MPC instance -- it never touches RTDE, the
camera, servoJ or the advancer, and never advances q_cmd/u_prev itself;
every solve is against a fresh, immutable snapshot A sends it.

2026-09-18, second pass: a full-pipeline dry-run (worker spawn happening
AFTER camera/robot were already connected, inside `build_offline_solver`)
still hit stale_vision at tick 5. Spawning a `spawn`-context process is
itself real, one-time CPU-bound work in the parent (fork + a fresh Python
interpreter re-importing numpy/scipy/osqp in the child) -- landing that
burst at the same moment the existing solver-build staleness window is
already fragile compounds it. Fix: the LIFECYCLE now hard-orders worker
startup before ANY hardware connection --

    1. spawn the worker
    2. worker imports everything, builds both MPC controllers, and runs
       ONE representative dummy solve (so lazy OSQP/BLAS/numpy init costs
       are paid here, not on the first real tick) -- only THEN sends ready
    3. caller opens RTDE, camera, preflight/freshness checks
    4. control loop starts

`MPCWorkerHandle` records `t_spawn_start`/`t_worker_ready` so a caller can
log the full lifecycle (t_spawn_start, t_worker_ready, t_rtde_connect,
t_camera_connect, t_first_fresh_packet, t_control_start) and tell exactly
which phase a freeze happened in, rather than inferring it from console
output.

This module deliberately lives OUTSIDE `proper_research.hardware.online`
(despite being hardware-adjacent in purpose) -- that package's `__init__.py`
eagerly imports `CameraSource`/`RobotSink`/`AdvancerSink` at import time,
and since a `spawn` child re-imports its target function's module fresh,
importing a worker module that LIVES inside that package would drag the
whole RTDE/camera import graph into the worker process too, even though
`_worker_main` never touches any of it. Keeping this module under
`controllers/mpc_delay_aware/` (whose own package imports -- see
`proper_research/controllers/__init__.py` -- are hardware-free) keeps the
worker's import graph terminating at numpy/scipy/osqp/the MPC controllers.

Protocol (over a `multiprocessing.Pipe`, `spawn` context -- NOT the default
`fork`, since forking a process that already owns RTDE/camera sockets and
background threads is exactly what this is trying to avoid):

    A -> B: {"seq": int, "kind": "old"|"new", "z_meas": (7,),
             "q_cmd": (6,), "q_cmd_prev": (6,), "insertion_cmd": float,
             "measured_beam_position": (3,), "control_index": int,
             "previous_input": (7,)}
    B -> A: {"seq": int, "status": "ok"|"error", "command": (7,) or None,
             "predicted_beam_positions": (N,3) or None,
             "t_solve_ms": float, "error": str or None}

Exactly one request may be outstanding at a time -- A never enqueues a
second problem behind an unanswered one (a QP solved against tick k-3's
state is worse than not solving at all). A response whose `seq` doesn't
match the currently-outstanding request is discarded by the caller, not by
this module (see `MPCWorkerHandle.try_solve`).

On a deadline miss, timeout, stale seq, or worker error, the caller's
convention (not this module's) is: apply u=0 (hold q_cmd, don't advance
the accumulator) for that tick, and feed the NEXT solve's `previous_input`
from what was actually applied (0), never from a late/rejected u0 -- see
`process_isolated_adapter.py`'s adapters.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import threading
import time
from typing import Optional

import numpy as np

Array = np.ndarray


def _force_single_threaded_blas() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _worker_main(
    conn: "mp.connection.Connection",
    *,
    plan_dir: str,
    schedule_path: str,
    mpc_config_kwargs: dict,
    beam_config_kwargs: dict,
    delay_samples: int,
    beta_d: float,
    single_threaded: bool,
    enable_nullspace_r700: bool = False,
    nullspace_r700_config_kwargs: Optional[dict] = None,
    insertion_state_anchor_weight: float = 0.0,
    enable_exact_qn_zero: bool = False,
    exact_qn_zero_config_kwargs: Optional[dict] = None,
    magnet_exclusion_kwargs: Optional[dict] = None,
    magnet_workspace_kwargs: Optional[dict] = None,
    magnet_y_bound_kwargs: Optional[dict] = None,
    magnet_z_floor_kwargs: Optional[dict] = None,
    magnet_exclusion_clearance_kwargs: Optional[dict] = None,
    magnet_workspace_clearance_kwargs: Optional[dict] = None,
    tcp_workspace_kwargs: Optional[dict] = None,
    magnetic_force_preference_kwargs: Optional[dict] = None,
    dipole_alignment_preference_kwargs: Optional[dict] = None,
    jacobian_adaptation_kwargs: Optional[dict] = None,
    right_shift_m: float = 0.0,
    jacobian_source_kwargs: Optional[dict] = None,
) -> None:
    """Entry point for Process B. Constructs its OWN MPC instances (old +
    new, so one worker can answer requests for either condition -- the
    live A/B alternates between them run-to-run, not tick-to-tick), then
    runs ONE dummy solve of each kind before signaling ready -- pays lazy
    OSQP/BLAS initialization cost here, not on the first real control tick.

    `enable_nullspace_r700`: also build the exact-task-nullspace/gamma=0/
    R700 controller (`StagewiseTaskNullspaceDelayAwareMPC`, the SAME class
    validated offline via `stagewise_task_nullspace_self_test.py`'s
    gamma=1<->M0 equivalence test and the axis-resolved/Q_N-ablation replay
    campaign, 2026-09-20 -- see that package's README). No new projector
    algebra lives here: this worker only constructs the already-tested
    class and, once, verifies the projector properties hold over the FULL
    stored schedule before reporting ready (see the assertions block
    below) -- the live per-tick solve path is untouched from what was
    replayed.

    `enable_exact_qn_zero` (2026-09-23): also build
    `ExactQNZeroTaskNullspaceDelayAwareMPC` -- the vessel-navigation
    model-necessity study's frozen Q_N=0 condition (P_N=P_R=0 exactly at
    every stage, not merely gamma=0, which leaves P_N fully active). Kept
    fully separate from `enable_nullspace_r700`/`null_controller` -- both
    may be enabled simultaneously without interacting; each is dispatched
    by its own `kind` string. Verified offline (before this was wired in)
    to reproduce the study's own `DecoupledProjectorMPC(projector=None)`
    bit-for-bit (max command diff 0.0 across 6 test states).
    """
    if single_threaded:
        _force_single_threaded_blas()

    import math

    from proper_research.controllers.mpc_delay_aware.delay_aware_mpc import (
        DelayAwareBeamOutputTrackingMPC,
    )
    from proper_research.simulation.simulations.simulate_time_parameterized_beam_output_mpc import (
        BeamOutputMPCConfig, BeamOutputTrackingMPC,
    )
    from proper_research.simulation.simulations.simulate_time_parameterized_configuration_mpc import (
        ConfigurationMPCConfig, load_configuration_reference,
    )

    reference = load_configuration_reference(plan_dir, require_planned_beam_feasible=False)
    schedule = np.load(schedule_path)
    mpc_config = ConfigurationMPCConfig(**mpc_config_kwargs)
    beam_config = BeamOutputMPCConfig(**beam_config_kwargs)

    old_controller = BeamOutputTrackingMPC(
        reference=reference, config=mpc_config, beam_config=beam_config,
        reference_position_jacobians=schedule,
    )
    new_controller = DelayAwareBeamOutputTrackingMPC(
        reference=reference, config=mpc_config, beam_config=beam_config,
        reference_position_jacobians=schedule, delay_samples=delay_samples, beta_d=beta_d,
    )

    null_controller = None
    if enable_nullspace_r700:
        from proper_research.controllers.mpc_delay_aware.stagewise_task_nullspace import (
            build_stagewise_projectors,
        )
        from proper_research.controllers.mpc_delay_aware.insertion_anchor_mpc import (
            InsertionAnchoredTaskNullspaceMPC,
        )
        from proper_research.controllers.mpc_delay_aware.target_consistent import (
            build_beam_plane_projection,
        )

        null_mpc_config = ConfigurationMPCConfig(**(nullspace_r700_config_kwargs or {}))
        # InsertionAnchoredTaskNullspaceMPC subclasses the plain gamma=0/R700
        # nullspace controller and adds nothing when
        # insertion_state_anchor_weight=0.0 -- verified bit-identical by
        # insertion_anchor_self_test.py (H/f/u0 diff = 0.00e+00). Using it
        # here unconditionally (default weight 0.0) is a strict, regression-
        # tested generalization, not a behavior change for existing callers.
        null_controller = InsertionAnchoredTaskNullspaceMPC(
            gamma=0.0, insertion_state_anchor_weight=insertion_state_anchor_weight,
            reference=reference, config=null_mpc_config, beam_config=beam_config,
            reference_position_jacobians=schedule, delay_samples=delay_samples, beta_d=beta_d,
            # 2026-11-04: thread the same tcp_workspace kwarg exact_qn0_controller
            # already receives below -- this class inherits the identical
            # _configure_tcp_workspace/tcp_workspace machinery from
            # StagewiseTaskNullspaceDelayAwareMPC -> DelayAwareBeamOutputTrackingMPC,
            # it was just never wired in at this specific call site before.
            tcp_workspace=tcp_workspace_kwargs,
            # 2026-11-18: same fix, same class, for magnet_exclusion/dipole_
            # alignment_preference -- both were already accepted by
            # DelayAwareBeamOutputTrackingMPC.__init__ (StagewiseTaskNullspace-
            # DelayAwareMPC/InsertionAnchoredTaskNullspaceMPC both forward
            # **kwargs straight through, see their own __init__s), they were
            # just never threaded past this call site, so every rectangle-
            # stage-A run using kind="nullspace_r700" (not "exact_qn0") built
            # a controller that silently ignored both kwargs even when the
            # caller passed them.
            magnet_exclusion=magnet_exclusion_kwargs,
            dipole_alignment_preference=dipole_alignment_preference_kwargs,
            jacobian_adaptation=jacobian_adaptation_kwargs,
            magnet_y_bound=magnet_y_bound_kwargs,
            magnet_z_floor=magnet_z_floor_kwargs,
            # 2026-11-24: same fix, same class, for magnet_workspace/magnet_
            # workspace_clearance -- missed in the 2026-11-18 pass above.
            # Root-caused live: a vessel-navigation nullspace_r700 run
            # tripped magnet_z_out_of_bounds repeatedly regardless of
            # --magnet-workspace-robust-margin-mm (3/5/10mm) or
            # --magnet-workspace-live-relinearize, because this call site
            # never passed magnet_workspace through at all -- the QP's z
            # ceiling was never actually configured for this controller
            # kind, so no value of either flag could have had any effect.
            # exact_qn0_controller below already receives both kwargs
            # correctly; this makes nullspace_r700 match it.
            magnet_workspace=magnet_workspace_kwargs,
            magnet_workspace_clearance=magnet_workspace_clearance_kwargs,
        )
        if jacobian_adaptation_kwargs is not None:
            print(f"[worker] (nullspace_r700) jacobian adaptation mode="
                  f"{jacobian_adaptation_kwargs.get('mode')!r}")
        if magnet_exclusion_kwargs is not None:
            margin_mm = null_controller._magnet_excl_min_nominal_margin_m * 1e3
            print(f"[worker] (nullspace_r700) magnet-exclusion constraint wired INTO the QP "
                  f"(radius={magnet_exclusion_kwargs['radius_m']*1e3:.1f}mm, "
                  f"min nominal margin over reference={margin_mm:.1f}mm)")
        if dipole_alignment_preference_kwargs is not None:
            print(f"[worker] (nullspace_r700) dipole-to-point alignment PREFERENCE wired "
                  f"INTO the QP (weight={dipole_alignment_preference_kwargs['weight']:.3g}, "
                  f"sign={dipole_alignment_preference_kwargs['sign']:+.0f}, "
                  "purely kinematic, live-relinearized every solve, distance-blind by "
                  "construction -- see controllers.dipole_alignment)")
        if magnet_workspace_kwargs is not None:
            print(f"[worker] (nullspace_r700) magnet z-workspace constraint wired INTO the QP "
                  f"(z in [{magnet_workspace_kwargs['z_min_m']*1e3:.1f}, "
                  f"{magnet_workspace_kwargs['z_max_m']*1e3:.1f}]mm)")
        if magnet_y_bound_kwargs is not None:
            print(f"[worker] (nullspace_r700) magnet Y-bound constraint wired INTO the QP "
                  f"(y <= {magnet_y_bound_kwargs['y_max_m']*1e3:.3f}mm)")
        if magnet_z_floor_kwargs is not None:
            print(f"[worker] (nullspace_r700) magnet Z-floor constraint wired INTO the QP "
                  f"(z >= {magnet_z_floor_kwargs['z_min_m']*1e3:.3f}mm)")
        if magnet_workspace_clearance_kwargs is not None:
            print(f"[worker] (nullspace_r700) magnet z-workspace SOFT clearance cost wired "
                  f"INTO the QP (gain={magnet_workspace_clearance_kwargs['gain']:.3g}, "
                  f"soft_margin={magnet_workspace_clearance_kwargs['soft_margin_m']*1e3:.1f}mm)")

        # --- startup assertions (frozen-spec item 13): verify the exact
        # projector properties the gamma=1<->M0 unit test relies on, over
        # the FULL stored schedule, using the SAME beam-plane projection C
        # and numerical-rank rule as the validated replay implementation
        # (build_stagewise_projectors, unchanged, default rank_tol). This
        # is a one-time verification pass, not the live solve path -- the
        # per-tick solve still recomputes P_N,j from the SAME function
        # inside StagewiseTaskNullspaceDelayAwareMPC._dynamic_qp_terms_exec,
        # exactly as replayed. ---
        C = build_beam_plane_projection(axial_axis_R=(-1.0, 0.0, 0.0), normal_axis_R=(0.0, 0.0, -1.0))
        state_scale = np.asarray(null_mpc_config.state_error_scale, dtype=float)
        P_R_full, P_N_full, ranks_full = build_stagewise_projectors(
            J_schedule=schedule, C=C, state_error_scale=state_scale,
        )
        idempotent_err = float(np.max(np.abs(
            np.einsum("nij,njk->nik", P_N_full, P_N_full) - P_N_full
        )))
        symmetric_err = float(np.max(np.abs(P_N_full - np.transpose(P_N_full, (0, 2, 1)))))
        task_annih_err = 0.0
        for j in range(schedule.shape[0]):
            J_s = (C @ schedule[j]) * state_scale[None, :]
            task_annih_err = max(task_annih_err, float(np.max(np.abs(J_s @ P_N_full[j]))))
        eps = 1.0e-6
        assert idempotent_err < eps, f"P_N not idempotent: max err={idempotent_err:.3e}"
        assert symmetric_err < eps, f"P_N not symmetric: max err={symmetric_err:.3e}"
        assert task_annih_err < 1.0e-5, f"J^t S_z P_N not ~0: max err={task_annih_err:.3e}"
        unique_ranks = sorted(set(int(r) for r in ranks_full.tolist()))
        print(f"[worker] nullspace projector startup checks PASS over full schedule "
              f"{schedule.shape}: idempotent_err={idempotent_err:.2e} "
              f"symmetric_err={symmetric_err:.2e} task_annihilation_err={task_annih_err:.2e} "
              f"ranks={unique_ranks}")
        print("[worker] state cost: exact task-nullspace only, gamma=0")
        print(f"[worker] insertion state anchor: w_L={insertion_state_anchor_weight} "
              f"(0.0 = bit-identical to plain R700/gamma=0, regression-tested)")
        print(f"[worker] R multiplier: 700 (input_tracking_weight="
              f"{null_mpc_config.input_tracking_weight})")
        # 2026-11-19: R's magnitude alone does not say which REFERENCE the
        # input-penalty term is taken around (u_ref,planned vs 0) -- that
        # is diagnostic_zero_input_reference_in_R, a separate boolean.
        # Printed explicitly here, read directly off the real config
        # object the QP construction code actually consumes, so this is
        # an observation of the effective setting, not an inference from
        # R's size or from the CLI flag that requested it.
        _zero_ref = bool(getattr(null_mpc_config, "diagnostic_zero_input_reference_in_R", False))
        print(f"[worker] input_penalty_mode (effective, from ConfigurationMPCConfig."
              f"diagnostic_zero_input_reference_in_R)={'zero_centered' if _zero_ref else 'planned'}")
        print(f"[worker] Rd: baseline {null_mpc_config.input_increment_weight}, "
              f"increment scale explicitly pinned={null_mpc_config.input_increment_scale}")
        print(f"[worker] delay_samples={delay_samples} beta_d={beta_d} "
              f"horizon={mpc_config.prediction_horizon} terminal_cost=False (V_f=0)")

    exact_qn0_controller = None
    if enable_exact_qn_zero:
        from proper_research.controllers.mpc_delay_aware.exact_qn_zero_mpc import (
            ExactQNZeroTaskNullspaceDelayAwareMPC,
        )

        exact_qn0_mpc_config = ConfigurationMPCConfig(**(exact_qn_zero_config_kwargs or {}))
        exact_qn0_controller = ExactQNZeroTaskNullspaceDelayAwareMPC(
            gamma=0.0, reference=reference, config=exact_qn0_mpc_config, beam_config=beam_config,
            reference_position_jacobians=schedule, delay_samples=delay_samples, beta_d=beta_d,
            magnet_exclusion=magnet_exclusion_kwargs,
            magnet_workspace=magnet_workspace_kwargs,
            magnet_y_bound=magnet_y_bound_kwargs,
            magnet_z_floor=magnet_z_floor_kwargs,
            magnet_exclusion_clearance=magnet_exclusion_clearance_kwargs,
            magnet_workspace_clearance=magnet_workspace_clearance_kwargs,
            tcp_workspace=tcp_workspace_kwargs,
            magnetic_force_preference=magnetic_force_preference_kwargs,
            dipole_alignment_preference=dipole_alignment_preference_kwargs,
            jacobian_adaptation=jacobian_adaptation_kwargs,
        )
        print("[worker] exact Q_N=0 controller built (P_N=P_R=0 at every stage, "
              f"input_tracking_weight={exact_qn0_mpc_config.input_tracking_weight})")
        if magnet_exclusion_kwargs is not None:
            margin_mm = exact_qn0_controller._magnet_excl_min_nominal_margin_m * 1e3
            print(f"[worker] magnet-exclusion constraint wired INTO the QP "
                  f"(radius={magnet_exclusion_kwargs['radius_m']*1e3:.1f}mm, "
                  f"min nominal margin over reference={margin_mm:.1f}mm)")
        if magnet_workspace_kwargs is not None:
            print(f"[worker] magnet z-workspace constraint wired INTO the QP "
                  f"(z in [{magnet_workspace_kwargs['z_min_m']*1e3:.1f}, "
                  f"{magnet_workspace_kwargs['z_max_m']*1e3:.1f}]mm)")
        if magnet_y_bound_kwargs is not None:
            print(f"[worker] magnet Y-bound constraint wired INTO the QP "
                  f"(y <= {magnet_y_bound_kwargs['y_max_m']*1e3:.3f}mm)")
        if magnet_z_floor_kwargs is not None:
            print(f"[worker] magnet Z-floor constraint wired INTO the QP "
                  f"(z >= {magnet_z_floor_kwargs['z_min_m']*1e3:.3f}mm)")
        if tcp_workspace_kwargs is not None:
            _tcp_min, _tcp_max = tcp_workspace_kwargs["xyz_min"], tcp_workspace_kwargs["xyz_max"]
            print(f"[worker] TCP Cartesian-workspace constraint wired INTO the QP "
                  f"(x in [{_tcp_min[0]*1e3:.1f},{_tcp_max[0]*1e3:.1f}]mm, "
                  f"y in [{_tcp_min[1]*1e3:.1f},{_tcp_max[1]*1e3:.1f}]mm, "
                  f"z in [{_tcp_min[2]*1e3:.1f},{_tcp_max[2]*1e3:.1f}]mm)")
        if magnet_exclusion_clearance_kwargs is not None:
            print(f"[worker] magnet-exclusion CLEARANCE COST wired INTO the QP "
                  f"(gain={magnet_exclusion_clearance_kwargs['gain']:.3g}, "
                  f"soft_radius={magnet_exclusion_clearance_kwargs['soft_radius_m']*1e3:.1f}mm, "
                  f"active only below soft_radius, separate from the hard exclusion radius above)")
        if magnet_workspace_clearance_kwargs is not None:
            print(f"[worker] magnet z-workspace CLEARANCE COST wired INTO the QP "
                  f"(gain={magnet_workspace_clearance_kwargs['gain']:.3g}, "
                  f"soft_margin={magnet_workspace_clearance_kwargs['soft_margin_m']*1e3:.1f}mm, "
                  f"active only within soft_margin of either z bound, separate from the hard "
                  f"z-workspace bound above)")
        if jacobian_adaptation_kwargs is not None:
            print(f"[worker] jacobian adaptation mode="
                  f"{jacobian_adaptation_kwargs.get('mode')!r}")
        if magnetic_force_preference_kwargs is not None:
            print(f"[worker] magnetic force/torque PREFERENCE wired INTO the QP "
                  f"(lambda_force={magnetic_force_preference_kwargs['lambda_force']:.3g}, "
                  f"lambda_torque={magnetic_force_preference_kwargs['lambda_torque']:.3g}, "
                  "soft tie-breaker only -- never relaxes the task-tracking cost or any "
                  "hard constraint above)")
        if dipole_alignment_preference_kwargs is not None:
            print(f"[worker] dipole-to-point alignment PREFERENCE wired INTO the QP "
                  f"(weight={dipole_alignment_preference_kwargs['weight']:.3g}, "
                  f"sign={dipole_alignment_preference_kwargs['sign']:+.0f}, "
                  "purely kinematic, live-relinearized every solve, distance-blind by "
                  "construction -- see controllers.dipole_alignment)")

    # --- smooth validity-gated J1/J3 contact-Jacobian hybrid (2026-10-14,
    # offline-validated in this plan's history: substantially improves the
    # local model at ticks 278/366-style contact-specific transients,
    # blends smoothly back to the plain schedule J1 outside its validated
    # (s_q,DeltaL) region -- see contact_jacobian_hybrid.py module
    # docstring). Only constructed/active for exact_qn0_controller, the
    # class the live vessel controller actually uses. `nominal_
    # reference_positions_m` DOES matter here -- it feeds the PRIMARY
    # beam-position-tracking cost via _beam_prediction_terms_exec, which
    # ExactQNZeroTaskNullspaceDelayAwareMPC still calls; only the SEPARATE
    # state-tracking/posture nullspace term is zeroed by Q_N=0 (see that
    # class's _dynamic_qp_terms_exec) -- so both reference_position_
    # jacobians AND nominal_reference_positions_m must be patched
    # consistently per tick, not just the former. ---
    jacobian_hybrid_model = None
    s_of_ref_for_hybrid = None
    pristine_schedule_J1 = None
    pristine_nominal_J1 = None
    if jacobian_source_kwargs is not None and exact_qn0_controller is not None:
        from proper_research.controllers.contact_jacobian_hybrid import (
            ContactJacobianHybridModel, HybridMapConfig,
        )

        _hybrid_D = np.concatenate([
            np.asarray(exact_qn0_mpc_config.velocity_limit[:6], dtype=float) * float(exact_qn0_mpc_config.sample_period_s),
            [np.asarray(exact_qn0_mpc_config.velocity_limit[6], dtype=float) * float(exact_qn0_mpc_config.sample_period_s)],
        ])
        jacobian_hybrid_model = ContactJacobianHybridModel(
            HybridMapConfig(map_dir=jacobian_source_kwargs["map_dir"]), D=_hybrid_D,
        )
        # s_of_ref: map each of this run's 527-ish reference-index rows to
        # the hybrid model's own physical path coordinate s, via nearest-
        # configuration match -- same validated convention used throughout
        # this map's offline construction (never conflate the reference's
        # own time-resampled index space with the hybrid model's native,
        # geometric s_m_arr space).
        ref_states_q = np.asarray(reference.state[:, :6], dtype=float)
        s_of_ref_for_hybrid = np.zeros(ref_states_q.shape[0])
        for _k in range(ref_states_q.shape[0]):
            _dists = np.linalg.norm(
                (jacobian_hybrid_model.states_arr[:, :6] - ref_states_q[_k][None, :])
                / jacobian_hybrid_model.D_Q[None, :],
                axis=1,
            )
            s_of_ref_for_hybrid[_k] = jacobian_hybrid_model.s_m_arr[int(np.argmin(_dists))]
        print(f"[worker] contact-Jacobian J1/J3 hybrid ENABLED "
              f"(map_dir={jacobian_source_kwargs['map_dir']}, "
              f"r_a={jacobian_hybrid_model.r_a:.3f} r_b={jacobian_hybrid_model.r_b:.3f}, "
              f"{len(jacobian_hybrid_model.tiles)} tiles loaded)")

    def _apply_frame_transform(controller, R_fit: np.ndarray, t_fit: np.ndarray) -> None:
        """Planner(P)->live-robot(R) frame-mismatch fix (2026-09-21): p_des
        and p_nominal are the ONLY quantities wrong here (they default from
        reference.desired_position_m, the raw un-registered planner-frame
        reference this worker was necessarily constructed from -- see
        module docstring). measured_beam_position, the reference_position_
        jacobians schedule, and the task-nullspace projector C are already
        natively robot-frame (J is built via real robot FK, independent of
        the planner's own abstract path coordinates) and are NOT touched.
        An earlier attempt to instead transform measured_beam_position at
        the adapter boundary was reverted after an equivalence unit test
        showed that approach mixes frames unless R_fit happens to be
        near-identity -- this is the mathematically exact fix, not an
        approximation.

        Neither p_des nor p_nominal is baked into any constructor-time
        cached quantity (H/the OSQP sparsity pattern depend only on
        Qbar/Rbar/Rdbar/Sp -- cost weights and prediction matrices -- never
        on reference values; the stagewise nullspace projectors depend only
        on the schedule/C/state_error_scale). Both are read fresh from
        `controller.reference`/`controller.nominal_reference_positions_m`
        on every solve, so mutating them here needs no re-warm."""
        from dataclasses import replace as dc_replace

        des_planner = np.asarray(controller.reference.desired_position_m, dtype=float)
        des_R = des_planner @ R_fit.T + t_fit
        replace_kwargs = {"desired_position_m": des_R}
        tan_planner = getattr(controller.reference, "desired_tangent", None)
        if tan_planner is not None:
            tan_R = np.asarray(tan_planner, dtype=float) @ R_fit.T  # rotation only, no translation
            replace_kwargs["desired_tangent"] = tan_R
        controller.reference = dc_replace(controller.reference, **replace_kwargs)
        controller.nominal_reference_positions_m = des_R.copy()

    def _apply_right_shift(controller, shift_m: float) -> None:
        """2026-10-01: shifts ONLY the live tracking target
        (controller.reference.desired_position_m), a fixed `shift_m` toward
        the "right" wall, leaving the offline plan (q_nom/timing/schedule),
        the vessel/wall model the contact Jacobian and magnet-exclusion
        constraint use, and nominal_reference_positions_m untouched -- for
        the exact_qn0 controller this is the whole effect, since Q_N=0
        already means nominal_reference_positions_m feeds nothing (P_N=P_R=0
        at every stage). Must run AFTER _apply_frame_transform (operates on
        the already robot-frame-registered desired_position_m). "Right" use
        the SAME convention as live_vessel_alignment_overlay.py / this
        project's draw_centerline_radius_overlay (left=green/right=red):
        normal = +90deg rotation of the local in-plane (robot xy) tangent,
        right = centerline - shift_m * normal. Computed directly in robot
        frame (the vessel is planar in robot z here, consistent with every
        other robot-frame lumen/contact computation this session)."""
        if shift_m == 0.0:
            return
        from dataclasses import replace as dc_replace

        des = np.asarray(controller.reference.desired_position_m, dtype=float)
        tangent = np.gradient(des[:, :2], axis=0)
        tnorm = np.linalg.norm(tangent, axis=1, keepdims=True)
        tangent = tangent / np.clip(tnorm, 1e-9, None)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        des_shifted = des.copy()
        des_shifted[:, :2] = des[:, :2] - shift_m * normal
        controller.reference = dc_replace(controller.reference, desired_position_m=des_shifted)
        print(f"[worker] right-shift applied to the LIVE TRACKING TARGET only: "
              f"{shift_m*1e3:.2f}mm toward the right wall (plan/schedule/wall-model untouched); "
              f"max displacement from original target = "
              f"{np.linalg.norm(des_shifted - des, axis=1).max()*1e3:.3f}mm")

    # warm-up: one real solve of each kind, at the reference's own start
    # state, result discarded -- purely to force one-time lazy costs
    # (OSQP setup, BLAS thread-pool spin-up, etc.) to happen now.
    q0 = np.asarray(reference.state[0, :6], dtype=float)
    l0 = float(reference.state[0, 6])
    p0 = np.asarray(reference.desired_position_m[0], dtype=float)
    zeros7 = np.zeros(7, dtype=float)
    old_controller.solve(
        measured_state=np.concatenate([q0, [l0]]), measured_beam_position=p0,
        control_index=0, previous_input=zeros7,
    )
    new_controller.solve_delay_aware(
        z_meas=np.concatenate([q0, [l0]]), q_cmd=q0, q_cmd_prev=q0, insertion_m=l0,
        measured_beam_position=p0, control_index=0, previous_input=zeros7,
    )
    if null_controller is not None:
        null_controller.solve_delay_aware(
            z_meas=np.concatenate([q0, [l0]]), q_cmd=q0, q_cmd_prev=q0, insertion_m=l0,
            measured_beam_position=p0, control_index=0, previous_input=zeros7,
        )
    if exact_qn0_controller is not None:
        exact_qn0_controller.solve_delay_aware(
            z_meas=np.concatenate([q0, [l0]]), q_cmd=q0, q_cmd_prev=q0, insertion_m=l0,
            measured_beam_position=p0, control_index=0, previous_input=zeros7,
        )

    # 2026-11-19: report the ACTUAL runtime BLAS thread configuration
    # from inside this worker, immediately after all initialization
    # (nullspace checks + the warm-up solve(s) above, which are
    # representative of the real per-tick solve) and before the ready
    # handshake -- a direct observation, not an inference from the env
    # vars alone (see the single-thread enforcement fix above's own
    # comment: env vars reading '1' does not by itself prove the loaded
    # BLAS backend honored them).
    try:
        import threadpoolctl
        _threadpool_info = [
            {"user_api": d["user_api"], "internal_api": d["internal_api"], "num_threads": d["num_threads"]}
            for d in threadpoolctl.threadpool_info()
        ]
    except Exception as _e:
        _threadpool_info = f"threadpoolctl probe failed: {_e!r}"
    conn.send({"status": "ready", "threadpool_info": _threadpool_info})

    # frame_ready gates real solves (per set_frame_transform's docstring
    # above): a live run's measured_beam_position is meaningless against
    # this worker's p_des/p_nominal until the live planner->robot
    # registration has been applied. Offline replay callers that never
    # send set_frame_transform (every offline script in this project's
    # history) get frame_ready=True unconditionally the first time ANY
    # solve request arrives with no transform pending -- see the check
    # below: only a LIVE caller that explicitly intends to use this gate
    # sends set_frame_transform first, so gating on "have we ever been
    # asked" rather than an explicit opt-in flag would break every
    # existing offline replay script. Instead: frame_ready starts True by
    # default (preserves all existing offline-replay behavior identically)
    # and is only ever forced back to a wait-state by a caller that
    # explicitly sends {"cmd": "require_frame_transform"} before its first
    # solve -- see MPCWorkerHandle.require_frame_transform().
    frame_ready = True

    while True:
        try:
            req = conn.recv()
        except EOFError:
            return
        if req is None:  # sentinel: shut down
            return

        cmd = req.get("cmd")
        if cmd == "require_frame_transform":
            frame_ready = False
            conn.send({"cmd_ack": "require_frame_transform", "status": "ok"})
            continue
        if cmd == "reset_jacobian_adaptation":
            # 2026-11-18: explicit reset required between unrelated runs
            # sharing one long-lived worker process -- see delay_aware_
            # mpc.py's `reset_jacobian_adaptation` docstring.
            for _c in (null_controller, exact_qn0_controller):
                if _c is not None and hasattr(_c, "reset_jacobian_adaptation"):
                    _c.reset_jacobian_adaptation()
            conn.send({"cmd_ack": "reset_jacobian_adaptation", "status": "ok"})
            continue
        if cmd == "set_frame_transform":
            R_fit = np.asarray(req["R_fit"], dtype=float).reshape(3, 3)
            t_fit = np.asarray(req["t_fit"], dtype=float).reshape(3)
            orth_err = float(np.max(np.abs(R_fit.T @ R_fit - np.eye(3))))
            det = float(np.linalg.det(R_fit))
            if orth_err >= 1e-6 or abs(det - 1.0) >= 1e-6:
                conn.send({"cmd_ack": "set_frame_transform", "status": "error",
                           "error": f"R_fit invalid: orth_err={orth_err:.3e} det={det:.6f}"})
                continue
            _apply_frame_transform(old_controller, R_fit, t_fit)
            _apply_frame_transform(new_controller, R_fit, t_fit)
            if null_controller is not None:
                _apply_frame_transform(null_controller, R_fit, t_fit)
            if exact_qn0_controller is not None:
                _apply_frame_transform(exact_qn0_controller, R_fit, t_fit)
                _apply_right_shift(exact_qn0_controller, right_shift_m)
                if jacobian_hybrid_model is not None:
                    # pristine "J1" baseline for the hybrid blend MUST be
                    # captured AFTER frame/right-shift corrections, not at
                    # construction time -- _apply_frame_transform rewrites
                    # nominal_reference_positions_m in place (reference_
                    # position_jacobians itself is untouched by either, but
                    # captured here too for symmetry/clarity).
                    pristine_schedule_J1 = exact_qn0_controller.reference_position_jacobians.copy()
                    pristine_nominal_J1 = exact_qn0_controller.nominal_reference_positions_m.copy()
            frame_ready = True
            print(f"[worker] frame transform applied: |t_fit|={np.linalg.norm(t_fit)*1e3:.1f}mm "
                  f"det(R_fit)={det:+.6f} -- p_des/p_nominal now frame-consistent, frame_ready=True")
            conn.send({"cmd_ack": "set_frame_transform", "status": "ok"})
            continue

        if not frame_ready:
            conn.send({
                "seq": req.get("seq"), "status": "error", "command": None,
                "predicted_beam_positions": None, "t_solve_ms": float("nan"),
                "error": "frame transform required but not set -- call "
                         "MPCWorkerHandle.set_frame_transform() before the first live solve",
            })
            continue

        seq = req["seq"]
        try:
            if req.get("worker_sleep_s"):  # diagnostic-only artificial load injection
                time.sleep(float(req["worker_sleep_s"]))
            t0 = time.monotonic()
            if req["kind"] == "old":
                step = old_controller.solve(
                    measured_state=np.asarray(req["z_meas"], dtype=float),
                    measured_beam_position=np.asarray(req["measured_beam_position"], dtype=float),
                    control_index=int(req["control_index"]),
                    previous_input=np.asarray(req["previous_input"], dtype=float),
                )
            elif req["kind"] == "nullspace_r700":
                if null_controller is None:
                    raise RuntimeError(
                        "kind='nullspace_r700' requested but worker was not started with "
                        "enable_nullspace_r700=True"
                    )
                step = null_controller.solve_delay_aware(
                    z_meas=np.asarray(req["z_meas"], dtype=float),
                    q_cmd=np.asarray(req["q_cmd"], dtype=float),
                    q_cmd_prev=np.asarray(req["q_cmd_prev"], dtype=float),
                    insertion_m=float(req["insertion_cmd"]),
                    measured_beam_position=np.asarray(req["measured_beam_position"], dtype=float),
                    control_index=int(req["control_index"]),
                    previous_input=np.asarray(req["previous_input"], dtype=float),
                    measurement_frame_index=req.get("measurement_frame_index"),
                    measurement_age_s=req.get("measurement_age_s"),
                )
            elif req["kind"] == "exact_qn0":
                if exact_qn0_controller is None:
                    raise RuntimeError(
                        "kind='exact_qn0' requested but worker was not started with "
                        "enable_exact_qn_zero=True"
                    )
                if jacobian_hybrid_model is not None:
                    _z_meas = np.asarray(req["z_meas"], dtype=float)
                    _control_index = int(req["control_index"])
                    _window_idx = exact_qn0_controller._reference_indices(_control_index, future=True)
                    _J_h, _nom_h, _hyb_diag = jacobian_hybrid_model.horizon_jacobians_and_nominals(
                        q_meas=_z_meas[:6], L_meas=float(_z_meas[6]),
                        sched_J_window=pristine_schedule_J1[_window_idx],
                        sched_nominal_window=pristine_nominal_J1[_window_idx],
                        s_ref_window=s_of_ref_for_hybrid[_window_idx],
                    )
                    exact_qn0_controller.reference_position_jacobians[_window_idx] = _J_h
                    exact_qn0_controller.nominal_reference_positions_m[_window_idx] = _nom_h
                step = exact_qn0_controller.solve_delay_aware(
                    z_meas=np.asarray(req["z_meas"], dtype=float),
                    q_cmd=np.asarray(req["q_cmd"], dtype=float),
                    q_cmd_prev=np.asarray(req["q_cmd_prev"], dtype=float),
                    insertion_m=float(req["insertion_cmd"]),
                    measured_beam_position=np.asarray(req["measured_beam_position"], dtype=float),
                    control_index=int(req["control_index"]),
                    previous_input=np.asarray(req["previous_input"], dtype=float),
                    measurement_frame_index=req.get("measurement_frame_index"),
                    measurement_age_s=req.get("measurement_age_s"),
                )
            else:
                step = new_controller.solve_delay_aware(
                    z_meas=np.asarray(req["z_meas"], dtype=float),
                    q_cmd=np.asarray(req["q_cmd"], dtype=float),
                    q_cmd_prev=np.asarray(req["q_cmd_prev"], dtype=float),
                    insertion_m=float(req["insertion_cmd"]),
                    measured_beam_position=np.asarray(req["measured_beam_position"], dtype=float),
                    control_index=int(req["control_index"]),
                    previous_input=np.asarray(req["previous_input"], dtype=float),
                )
            # 2026-11-19 (corrected): this is a WALL-CLOCK interval
            # (time.monotonic() delta around the call), not a CPU-time or
            # pure-computation measurement. It necessarily includes any
            # time this process was descheduled by the OS inside that
            # interval (e.g. another process/thread holding the CPU,
            # GIL contention from this same interpreter, I/O waits inside
            # numpy/osqp calls). A long t_solve_ms does not by itself mean
            # the solve/estimator/assembly work itself was slow.
            t_solve_ms = (time.monotonic() - t0) * 1e3
            # Extra diagnostic-only fields (2026-09-28 instrumentation pass):
            # all read from values `step` already computed -- nothing here
            # feeds back into the solve, so a missing/odd value can never
            # change what gets commanded. `jacobian_used` only exists on
            # `DelayAwareBeamOutputMPCStep` (not the legacy "old" controller's
            # step type), hence the getattr default.
            jacobian_used = getattr(step, "jacobian_used", None)
            conn.send({
                "seq": seq, "status": "ok" if step.success else "infeasible",
                # 2026-11-19 (late-response timing instrumentation,
                # corrected 2026-11-19): a genuine worker-side
                # time.monotonic() reading -- CLOCK_MONOTONIC is a
                # system-wide clock, directly comparable to the PARENT's
                # own time.monotonic() readings on the same host (this is
                # a subprocess, not a remote machine).
                #
                # EXACT placement, stated precisely rather than implied:
                # taken here, immediately after `t_solve_ms` is computed
                # (i.e. after the QP solve itself has finished), but
                # BEFORE the remaining response-dict fields below are
                # assembled (several numpy array conversions:
                # predicted_beam_positions, predicted_states,
                # jacobian_used, dual_y, predicted_commands,
                # predicted_inputs), and BEFORE this dict is handed to
                # `conn.send()` for pickling and the actual pipe write.
                # It is named `_timestamp`, not `_sent_at`, because it is
                # NOT the moment the bytes left this process -- it is a
                # marker taken mid-construction of the response, closer
                # to "solve finished" than to "transmitted". Downstream,
                # `parent_send_to_worker_timestamp_s` (see
                # MPCWorkerHandle.try_solve) is derived from this and is
                # documented the same way: NOT a full round trip.
                "worker_response_timestamp": time.monotonic(),
                "command": np.asarray(step.command, dtype=float),
                "predicted_beam_positions": np.asarray(step.predicted_beam_positions, dtype=float),
                "t_solve_ms": t_solve_ms, "error": None,
                "predicted_states": np.asarray(step.predicted_states, dtype=float),
                "qp_objective": float(step.objective),
                "qp_status": str(step.status),
                "qp_success": bool(step.success),
                "qp_iterations": int(step.iterations),
                "qp_solve_time_s": float(step.solve_time_s),
                "qp_primal_residual": float(step.primal_residual),
                "qp_dual_residual": float(step.dual_residual),
                "jacobian_used": None if jacobian_used is None else np.asarray(jacobian_used, dtype=float),
                "dual_y": (
                    None if getattr(step, "dual_y", None) is None
                    else np.asarray(step.dual_y, dtype=float)
                ),
                "jacobian_adaptation_diagnostics": getattr(step, "jacobian_adaptation_diagnostics", None),
                "jacobian_scale_applied": float(getattr(step, "jacobian_scale_applied", 0.0)),
                # 2026-11-19 (future-run diagnosability): the Ec/Sc COMMAND
                # stack this solve's exclusion rows actually constrain --
                # DISTINCT from predicted_states (Ep/Sp, the delayed
                # PHYSICAL stack) above. Previously only predicted_states
                # was persisted, which a prior offline review mistook for
                # the commanded configuration -- see
                # test_predicted_commands_matches_exclusion_rows.py for the
                # check this gap motivated. `predicted_inputs` is the FULL
                # (N, m) solution, not only u0=command -- needed to verify
                # any stage, not just the first.
                "predicted_commands": (
                    None if getattr(step, "predicted_commands", None) is None
                    else np.asarray(step.predicted_commands, dtype=float)
                ),
                "predicted_inputs": np.asarray(step.predicted_inputs, dtype=float),
                "magnet_exclusion_mapping": getattr(step, "magnet_exclusion_mapping", None),
            })
        except Exception as exc:  # noqa: BLE001 -- must never crash silently, always reply
            conn.send({
                "seq": seq, "status": "error", "command": None,
                "worker_response_timestamp": time.monotonic(),
                "predicted_beam_positions": None, "t_solve_ms": float("nan"), "error": repr(exc),
                "predicted_states": None, "qp_objective": float("nan"), "qp_status": "error",
                "qp_success": False, "qp_iterations": 0, "qp_solve_time_s": float("nan"),
                "qp_primal_residual": float("nan"), "qp_dual_residual": float("nan"),
                "jacobian_used": None, "dual_y": None,
                "jacobian_adaptation_diagnostics": None, "jacobian_scale_applied": 0.0,
                "predicted_commands": None, "predicted_inputs": None,
                "magnet_exclusion_mapping": None,
            })


class MPCWorkerHandle:
    """Parent-side handle: spawns the worker, sends one request at a time,
    enforces the deadline, and discards stale/mismatched responses. Owns NO
    hardware state itself -- q_cmd/q_cmd_prev/previous_input bookkeeping
    stays in the caller (`ProcessIsolatedDelayAwareAdapter` /
    `ProcessIsolatedBaselineAdapter`), per this module's docstring.

    Construct this BEFORE opening any RTDE/camera connection -- see the
    module docstring's lifecycle-ordering note. `t_spawn_start`/
    `t_worker_ready` (`time.monotonic()`) are recorded for lifecycle
    logging.
    """

    def __init__(
        self, *, plan_dir: str, schedule_path: str, mpc_config_kwargs: dict,
        beam_config_kwargs: dict, delay_samples: int = 2, beta_d: float = 1.0,
        single_threaded: bool = True, startup_timeout_s: float = 30.0,
        enable_nullspace_r700: bool = False,
        nullspace_r700_config_kwargs: Optional[dict] = None,
        insertion_state_anchor_weight: float = 0.0,
        enable_exact_qn_zero: bool = False,
        exact_qn_zero_config_kwargs: Optional[dict] = None,
        magnet_exclusion_kwargs: Optional[dict] = None,
        magnet_workspace_kwargs: Optional[dict] = None,
        magnet_y_bound_kwargs: Optional[dict] = None,
        magnet_z_floor_kwargs: Optional[dict] = None,
        magnet_exclusion_clearance_kwargs: Optional[dict] = None,
        magnet_workspace_clearance_kwargs: Optional[dict] = None,
        tcp_workspace_kwargs: Optional[dict] = None,
        magnetic_force_preference_kwargs: Optional[dict] = None,
        dipole_alignment_preference_kwargs: Optional[dict] = None,
        jacobian_adaptation_kwargs: Optional[dict] = None,
        right_shift_m: float = 0.0,
        jacobian_source_kwargs: Optional[dict] = None,
        late_response_log_path: Optional[str] = None,
    ) -> None:
        self.t_spawn_start = time.monotonic()
        # 2026-11-19 fix: calling _force_single_threaded_blas() from
        # INSIDE _worker_main (as this used to be the only call site) is
        # too late -- this module's own top-level `import numpy as np`
        # (see this file's imports) has ALREADY executed by the time
        # _worker_main's body runs, because the spawn context must
        # re-import this whole module in the child just to obtain the
        # _worker_main function object it was told to call. OpenBLAS
        # reads its thread-count env vars at its own first
        # initialization, which that already-executed numpy import
        # triggers -- setting the env vars afterward, inside
        # _worker_main, has no effect on an already-initialized BLAS
        # backend (confirmed: threadpoolctl reported num_threads=16
        # despite the env vars correctly reading '1' from inside the
        # worker). Fixed by setting these env vars HERE, in the PARENT,
        # before the child process is even spawned: `multiprocessing`'s
        # spawn context builds the child's initial environment from the
        # parent's os.environ at this exact moment, so the child's own
        # numpy/OpenBLAS import (triggered by the same re-import above)
        # now sees the limit from the very first line of the new
        # process, before any BLAS initialization can happen. The call
        # inside _worker_main is left in place as a harmless no-op
        # defense-in-depth for any BLAS backend that reads these per
        # call rather than only at load time.
        if single_threaded:
            _force_single_threaded_blas()
        ctx = mp.get_context("spawn")
        self._parent_conn, child_conn = ctx.Pipe()
        self._proc = ctx.Process(
            target=_worker_main, daemon=True,
            kwargs=dict(
                conn=child_conn, plan_dir=plan_dir, schedule_path=schedule_path,
                mpc_config_kwargs=mpc_config_kwargs, beam_config_kwargs=beam_config_kwargs,
                delay_samples=delay_samples, beta_d=beta_d, single_threaded=single_threaded,
                enable_nullspace_r700=enable_nullspace_r700,
                nullspace_r700_config_kwargs=nullspace_r700_config_kwargs,
                insertion_state_anchor_weight=insertion_state_anchor_weight,
                enable_exact_qn_zero=enable_exact_qn_zero,
                exact_qn_zero_config_kwargs=exact_qn_zero_config_kwargs,
                magnet_exclusion_kwargs=magnet_exclusion_kwargs,
                magnet_workspace_kwargs=magnet_workspace_kwargs,
                magnet_y_bound_kwargs=magnet_y_bound_kwargs,
                magnet_z_floor_kwargs=magnet_z_floor_kwargs,
                magnet_exclusion_clearance_kwargs=magnet_exclusion_clearance_kwargs,
                magnet_workspace_clearance_kwargs=magnet_workspace_clearance_kwargs,
                tcp_workspace_kwargs=tcp_workspace_kwargs,
                magnetic_force_preference_kwargs=magnetic_force_preference_kwargs,
                dipole_alignment_preference_kwargs=dipole_alignment_preference_kwargs,
                jacobian_adaptation_kwargs=jacobian_adaptation_kwargs,
                right_shift_m=right_shift_m,
                jacobian_source_kwargs=jacobian_source_kwargs,
            ),
        )
        self._proc.start()
        self._seq = 0
        self._pending_seq: Optional[int] = None
        # 2026-11-19 (minimal async request/response timing instrumentation):
        # when a request's own deadline is missed, the TRUE worker-side solve
        # time is otherwise unrecoverable -- the response, if it arrives
        # late, was previously drained and discarded with no record of when
        # it showed up or how late it was. `_pending_sent_at` is the
        # monotonic send time for the currently-outstanding seq;
        # `late_response_log` records (seq, sent_at, drained_at, lateness_s)
        # for every response drained AFTER its own deadline already expired
        # -- purely diagnostic, never fed back into control (the drained
        # response is still discarded exactly as before; see try_solve).
        self._pending_sent_at: Optional[float] = None
        self._pending_deadline_s: Optional[float] = None
        self._pending_control_index: Optional[int] = None
        self.late_response_log: list[dict] = []
        # 2026-11-19 (corrected): a synchronous write-then-send-after
        # ordering was NOT sufficient -- it still runs file I/O on the
        # CONTROL thread (try_solve), which can block the next tick's
        # response handling and consume control-loop budget whenever the
        # write is slow (a busy disk, a full buffer, a hung filesystem).
        # Fixed properly: the control thread only ever does a bounded,
        # non-blocking `queue.Queue.put_nowait()` -- real file I/O
        # (open/write/flush) happens exclusively on a SEPARATE writer
        # thread that owns the file handle. The control thread never
        # touches a file handle or lock. Overflow (the queue is full,
        # e.g. the writer thread is stuck) and writer errors are both
        # counted, never silently dropped or allowed to raise into
        # control code.
        self._late_response_queue: "queue.Queue[Optional[dict]]" = queue.Queue(maxsize=256)
        self.late_response_queue_overflow_count = 0
        self.late_response_shutdown_drain_complete: Optional[bool] = None  # set by close()
        self.late_response_pending_at_shutdown: Optional[int] = None  # set by close()
        self.late_response_writer_error_count = 0
        self._late_response_writer_thread: Optional[threading.Thread] = None
        self._late_response_log_path: Optional[str] = None
        if late_response_log_path:
            self._start_late_response_writer(late_response_log_path)
        if not self._parent_conn.poll(startup_timeout_s):
            raise RuntimeError("MPC worker process did not start in time")
        ready = self._parent_conn.recv()
        if ready.get("status") != "ready":
            raise RuntimeError(f"MPC worker process failed to start: {ready}")
        # 2026-11-19: the worker's own threadpoolctl.threadpool_info()
        # observation, captured right before this ready handshake was
        # sent -- i.e. after all initialization/warm-up, immediately
        # before the real per-tick solve loop starts. A direct runtime
        # observation, not an inference from env vars.
        self.worker_threadpool_info = ready.get("threadpool_info")
        # 2026-11-19 fix: this is the actual "worker ready" lifecycle point
        # (the startup handshake above just confirmed it) -- t_worker_ready
        # was previously (incorrectly) set inside set_late_response_log_path,
        # a LATER, unrelated, optional call. A caller computing
        # (t_worker_ready - t_spawn_start) as the spawn latency before
        # set_late_response_log_path ever ran would hit
        # AttributeError: no attribute 't_worker_ready' -- exactly what
        # spawn_and_warm_worker does. Fixed at the true ready point; the
        # line inside set_late_response_log_path below is removed, not
        # duplicated.
        self.t_worker_ready = time.monotonic()

    @property
    def pending_seq(self) -> Optional[int]:
        """2026-11-20: public read of the request seq submitted at send
        time, not only recoverable from a received response. None when no
        request is currently outstanding. A caller can capture this
        BEFORE calling try_solve() and compare it to the value AFTER the
        call to distinguish: a NEW request was sent this call (the value
        changed to a new seq, whether or not it resolved in time) from no
        new request being sent (try_solve()'s one-outstanding-request
        invariant held off because an OLDER request was still pending --
        the value is unchanged). See process_isolated_adapter.py's own
        use of this for exactly that distinction.
        """
        return self._pending_seq

    def _start_late_response_writer(self, path: str) -> None:
        """Starts the dedicated writer thread for `path`. The writer
        thread (NOT the control thread) opens the file, blocks on
        `queue.get()`, and writes+flushes each record as it arrives. A
        `None` sentinel tells it to stop (used by close()). Any
        open/write/flush exception is caught, counted in
        `late_response_writer_error_count`, and does NOT crash the
        thread or the control path -- the writer keeps trying to serve
        subsequent queue items."""
        self._late_response_log_path = path

        def _writer_loop():
            fh = None
            try:
                fh = open(path, "a", encoding="utf-8")
            except Exception:
                self.late_response_writer_error_count += 1
                fh = None
            while True:
                item = self._late_response_queue.get()
                if item is None:
                    break
                if fh is None:
                    self.late_response_writer_error_count += 1
                    continue
                try:
                    fh.write(json.dumps(item, default=str) + "\n")
                    fh.flush()
                except Exception:
                    self.late_response_writer_error_count += 1
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    self.late_response_writer_error_count += 1

        self._late_response_writer_thread = threading.Thread(target=_writer_loop, daemon=True)
        self._late_response_writer_thread.start()

    def _enqueue_late_response(self, record: dict) -> None:
        """Control-thread side: NEVER blocks, NEVER touches a file. A full
        queue (writer stuck/slow) increments an observable overflow
        counter and drops the record rather than blocking try_solve."""
        if self._late_response_writer_thread is None:
            return
        try:
            self._late_response_queue.put_nowait(record)
        except queue.Full:
            self.late_response_queue_overflow_count += 1

    def set_late_response_log_path(self, path: str) -> None:
        """Starts (or restarts, pointed at a new path) the late-response
        writer thread after construction -- for callers (the real
        hardware runner) whose own output directory isn't created until
        AFTER this worker is spawned (see spawn_and_warm_worker's "spawn
        BEFORE any hardware connection" lifecycle note), so the path
        can't be passed to __init__ in the first place. Safe to call
        before any try_solve(); any already-buffered late_response_log
        entries are NOT retroactively written (there won't be any yet in
        the normal spawn-then-set-path ordering this exists for)."""
        if self._late_response_writer_thread is not None:
            self._late_response_queue.put(None)  # stop the old writer
            self._late_response_writer_thread.join(timeout=2.0)
            self._late_response_writer_thread = None
        self._start_late_response_writer(path)

    def require_frame_transform(self, *, timeout_s: float = 5.0) -> None:
        """Force the worker to refuse any solve until `set_frame_transform`
        is called -- opt-in, so every existing offline replay caller that
        never calls this (or set_frame_transform) is completely unaffected.
        Call this once, right after spawn/warm-up, for any LIVE run whose
        p_des/p_nominal need the live planner->robot registration applied
        before they're meaningful (see `_apply_frame_transform`'s
        docstring in `_worker_main`)."""
        self._parent_conn.send({"cmd": "require_frame_transform"})
        if not self._parent_conn.poll(timeout_s):
            raise RuntimeError("worker did not ack require_frame_transform in time")
        resp = self._parent_conn.recv()
        if resp.get("status") != "ok":
            raise RuntimeError(f"require_frame_transform failed: {resp}")

    def set_frame_transform(self, R_fit: Array, t_fit: Array, *, timeout_s: float = 5.0) -> None:
        """One-time, blocking: apply the live planner(P)->robot(R)
        registration to every controller's p_des/p_nominal (leaves the
        schedule/J/projectors/warm-up path untouched -- see
        `_apply_frame_transform`). Call this exactly once, after preflight
        computes R_fit/t_fit, before the first real control tick. Must not
        be called concurrently with `try_solve` (this uses the same pipe
        with a direct blocking send/recv, not the one-outstanding-request
        protocol) -- safe because nothing else talks to the worker during
        this one-time startup handshake."""
        R_fit = np.asarray(R_fit, dtype=float).reshape(3, 3)
        t_fit = np.asarray(t_fit, dtype=float).reshape(3)
        self._parent_conn.send({
            "cmd": "set_frame_transform",
            "R_fit": R_fit.tolist(), "t_fit": t_fit.tolist(),
        })
        if not self._parent_conn.poll(timeout_s):
            raise RuntimeError("worker did not ack set_frame_transform in time")
        resp = self._parent_conn.recv()
        if resp.get("status") != "ok":
            raise RuntimeError(f"set_frame_transform failed: {resp}")

    def reset_jacobian_adaptation(self, *, timeout_s: float = 5.0) -> None:
        """Explicit, blocking reset of the jacobian-adaptation estimator's
        accumulated state in whichever real controller(s) the worker built
        -- see delay_aware_mpc.py's `reset_jacobian_adaptation`. Call this
        between unrelated runs sharing one long-lived worker process (the
        offline test harness does; a fresh live run's own fresh
        MPCWorkerHandle never needs it). Must not be called concurrently
        with `try_solve`, same constraint as `set_frame_transform`."""
        self._parent_conn.send({"cmd": "reset_jacobian_adaptation"})
        if not self._parent_conn.poll(timeout_s):
            raise RuntimeError("worker did not ack reset_jacobian_adaptation in time")
        resp = self._parent_conn.recv()
        if resp.get("status") != "ok":
            raise RuntimeError(f"reset_jacobian_adaptation failed: {resp}")

    def try_solve(
        self, *, kind: str, z_meas: Array, measured_beam_position: Array,
        control_index: int, previous_input: Array, deadline_s: float,
        q_cmd: Optional[Array] = None, q_cmd_prev: Optional[Array] = None,
        insertion_cmd: Optional[float] = None, worker_sleep_s: float = 0.0,
        measurement_frame_index: Optional[int] = None, measurement_age_s: Optional[float] = None,
    ) -> Optional[dict]:
        """Enforces AT MOST ONE outstanding request at a time (a QP solved
        against a stale snapshot is worse than not solving at all -- see
        module docstring). If a PRIOR request's response is still
        outstanding:

          - it may have arrived since the last call -- drain it (it's
            necessarily stale now, since we're past its own deadline, so
            it's discarded either way, never applied) -- then this tick
            proceeds to send its own fresh request;
          - if the worker is STILL working on it, this tick does NOT
            enqueue a second problem behind the first -- it returns None
            immediately (a miss) without sending anything, leaving the
            prior request outstanding for a future tick to drain.

        Returns the matching response dict on a hit within `deadline_s`,
        else None (miss -- timeout, stale seq, or worker still busy on an
        older request). The caller's fallback (apply u=0, hold q_cmd) is
        identical for every None case.
        """
        # 2026-11-19 (point 2b): the drained-late-response record is
        # WRITTEN TO DISK below, but only AFTER this tick's own new
        # request has already been sent -- see the deferred-write block
        # near the end of this method. This keeps the (rare) blocking
        # file write off the deadline-sensitive critical path: it only
        # happens on a tick that follows a miss, and even then, the new
        # request goes out first.
        deferred_late_record = None

        if self._pending_seq is not None:
            if self._parent_conn.poll(0.0):
                drained_at = time.monotonic()
                stale = self._parent_conn.recv()
                if stale.get("seq") == self._pending_seq:
                    # 2026-11-19 (point 2, corrected 2026-11-19): record how
                    # late this arrived relative to its own deadline, purely
                    # for diagnosis -- it is discarded either way, exactly
                    # as before (see the drained-not-returned path below);
                    # nothing here changes which response (if any) is
                    # returned to the caller. Two DISTINCT, non-overlapping
                    # quantities, neither of which is a full round trip:
                    #  - drain_delay_s: deadline-expiry -> this poll(0.0)
                    #    noticing it. Bounded by whenever the NEXT call
                    #    happened to check -- NOT when the worker actually
                    #    finished. Does not identify the worker's bottleneck.
                    #  - parent_send_to_worker_timestamp_s: THIS call's own
                    #    request-send -> the worker's `worker_response_
                    #    timestamp` (a genuine worker-side time.monotonic()
                    #    reading, comparable to ours on the same host). That
                    #    worker-side timestamp is taken AFTER the QP solve
                    #    finishes but BEFORE several remaining response-dict
                    #    array conversions and BEFORE conn.send()'s own
                    #    pickling/pipe write -- see worker_process.py's
                    #    _worker_main for the exact spot. So this quantity
                    #    excludes: the rest of dict assembly, pickling, the
                    #    pipe write, and this side's own poll/recv -- it is
                    #    NOT the full round trip, only the send-to-near-
                    #    solve-completion portion of it.
                    #
                    # 2026-11-19 (corrected): `parent_timeout_at` is the
                    # instant this tick's own `poll(deadline_s)` gave up
                    # waiting. Correct description: "No response was
                    # available to the parent within the configured
                    # wait." That is a CENSORED observation -- it does
                    # NOT prove a response eventually arrived, and if one
                    # did, this value does not say when. It must never be
                    # read as "the worker finished at this time," nor as
                    # proof the worker ever produced a response at all.
                    worker_ts = stale.get("worker_response_timestamp")
                    record = {
                        "request_id": self._pending_seq,
                        "reference_index": self._pending_control_index,
                        "parent_sent_at": self._pending_sent_at,
                        "parent_timeout_at": (
                            None if self._pending_sent_at is None or self._pending_deadline_s is None
                            else self._pending_sent_at + self._pending_deadline_s
                        ),
                        "parent_drained_at": drained_at,
                        "deadline_s": self._pending_deadline_s,
                        "drain_delay_s": (
                            None if self._pending_sent_at is None or self._pending_deadline_s is None
                            else (drained_at - self._pending_sent_at) - self._pending_deadline_s
                        ),
                        "worker_response_timestamp": worker_ts,
                        "parent_send_to_worker_timestamp_s": (
                            None if worker_ts is None or self._pending_sent_at is None
                            else worker_ts - self._pending_sent_at
                        ),
                        "worker_reported_t_solve_ms": stale.get("t_solve_ms"),
                        # 2026-11-19 (bounded offline profile gap closed):
                        # OSQP's OWN internally-measured solve time (step.
                        # solve_time_s = result.info.run_time), the one
                        # genuinely separable sub-component of t_solve_ms
                        # available anywhere in this pipeline. Was missing
                        # from this record's schema -- added so a FUTURE
                        # saved late-response file can split "OSQP solve"
                        # from "everything else inside solve_delay_aware"
                        # (estimator work + matrix assembly + Python glue,
                        # which remain NOT separable from each other with
                        # the timestamps that exist today).
                        "worker_reported_qp_solve_time_s": stale.get("qp_solve_time_s"),
                        # The gain THAT REQUEST's worker-side solve actually
                        # used -- read from the late response itself, NOT
                        # the parent-side 0.0 hold-value that gets logged
                        # into path_follow.jsonl/controller_metadata for a
                        # miss (see point 1: that 0.0 is a default, never
                        # an observation of this quantity).
                        "gain_actually_used": stale.get("jacobian_scale_applied"),
                        "resolved": True,
                    }
                    self.late_response_log.append(record)
                    deferred_late_record = record  # written to disk AFTER the new request is sent, see below
                    self._pending_seq = None  # drained -- worker is free again
                    self._pending_sent_at = None
                    self._pending_deadline_s = None
                    self._pending_control_index = None
                # a mismatched seq here would mean two responses queued up,
                # which try_solve's one-outstanding-request invariant should
                # make impossible; left undrained is not silently ignored --
                # the next call's poll(0.0) will surface it.
            if self._pending_seq is not None:
                return None  # worker still busy -- do not enqueue a second problem

        self._seq += 1
        seq = self._seq
        self._pending_seq = seq
        self._pending_sent_at = time.monotonic()
        self._pending_deadline_s = float(deadline_s)
        self._pending_control_index = int(control_index)
        self._parent_conn.send({
            "seq": seq, "kind": kind,
            "z_meas": np.asarray(z_meas, dtype=float),
            "q_cmd": None if q_cmd is None else np.asarray(q_cmd, dtype=float),
            "q_cmd_prev": None if q_cmd_prev is None else np.asarray(q_cmd_prev, dtype=float),
            "insertion_cmd": insertion_cmd,
            "measured_beam_position": np.asarray(measured_beam_position, dtype=float),
            "control_index": int(control_index),
            "previous_input": np.asarray(previous_input, dtype=float),
            "worker_sleep_s": float(worker_sleep_s),
            "measurement_frame_index": measurement_frame_index,
            "measurement_age_s": measurement_age_s,
        })

        # 2026-11-19 (corrected): a synchronous write here -- even placed
        # after the new request is sent -- can still block THIS call's
        # return (and thus the caller's own response handling / next-tick
        # scheduling) and consume control-loop budget on a slow or stuck
        # disk. Only a bounded, non-blocking enqueue happens on this
        # thread; the actual write runs on the separate writer thread.
        if deferred_late_record is not None:
            self._enqueue_late_response(deferred_late_record)

        if not self._parent_conn.poll(deadline_s):
            # 2026-11-19 (corrected wording): no response was available to
            # the parent within the configured wait. This does NOT prove
            # a response eventually arrived -- the worker may still be
            # solving, may never finish, or may have crashed. Seq stays
            # pending, drained (and timed, if it does arrive) by a future
            # call.
            return None
        resp = self._parent_conn.recv()
        if resp.get("seq") != seq:
            return None  # shouldn't happen given the invariant above; treat as a miss
        self._pending_seq = None
        self._pending_sent_at = None
        self._pending_deadline_s = None
        self._pending_control_index = None
        return resp

    def close(self) -> None:
        # 2026-11-19 (point 3): a request can still be outstanding at
        # shutdown (e.g. the last tick of a run missed its deadline and
        # nothing drained it before close() was called). Whatever response
        # the worker eventually produces for it will never be read -- the
        # process is about to be torn down -- so its timing is genuinely
        # unresolved, not merely late. Record that explicitly rather than
        # silently losing the request.
        if self._pending_seq is not None:
            record = {
                "request_id": self._pending_seq,
                "reference_index": self._pending_control_index,
                "parent_sent_at": self._pending_sent_at,
                "parent_timeout_at": (
                    None if self._pending_sent_at is None or self._pending_deadline_s is None
                    else self._pending_sent_at + self._pending_deadline_s
                ),
                "parent_drained_at": None,
                "deadline_s": self._pending_deadline_s,
                "drain_delay_s": None,
                "worker_response_timestamp": None,
                "parent_send_to_worker_timestamp_s": None,
                "worker_reported_t_solve_ms": None,
                "worker_reported_qp_solve_time_s": None,
                "gain_actually_used": None,
                "resolved": False,
                "unresolved_reason": "pending_request_at_shutdown -- worker's eventual response, if any, was never read",
            }
            self.late_response_log.append(record)
            self._enqueue_late_response(record)
            self._pending_seq = None
            self._pending_sent_at = None
            self._pending_deadline_s = None
            self._pending_control_index = None
        # 2026-11-19: shutdown-drain completeness made observable, not
        # assumed. Signal the writer to stop (the None sentinel), THEN
        # wait for it to actually exit -- if the queue had anything still
        # unwritten (the writer was behind, or stuck), that is reported
        # via `late_response_shutdown_drain_complete`/`..._pending_count`
        # rather than silently dropped on the floor.
        self.late_response_shutdown_drain_complete = True
        self.late_response_pending_at_shutdown = 0
        if self._late_response_writer_thread is not None:
            self._late_response_queue.put(None)
            self._late_response_writer_thread.join(timeout=5.0)
            if self._late_response_writer_thread.is_alive():
                self.late_response_shutdown_drain_complete = False
            self.late_response_pending_at_shutdown = self._late_response_queue.qsize()
            if self.late_response_pending_at_shutdown > 0:
                self.late_response_shutdown_drain_complete = False
            self._late_response_writer_thread = None
        try:
            self._parent_conn.send(None)
        except Exception:
            pass
        self._proc.join(timeout=2.0)
        if self._proc.is_alive():
            self._proc.terminate()
