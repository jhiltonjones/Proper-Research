"""CLI: full runtime cost per MPC control step -- NOT network-only inference.

The task is explicit: "benchmark complete runtime cost, including feature
construction and horizon evaluation. ... Do not ... claim that
network-only inference time represents the complete control-loop cost."

Horizon accounting (audited from
``controllers/mpc_delay_aware/delay_aware_mpc.py``): the real controller
computes ONE Jacobian per control step and TILES it across the whole
``N``-step horizon for the QP's linear dynamics (``np.tile(J_live[None],
(self.N, 1, 1))``) -- it does NOT re-linearize at every horizon node. So
"horizon evaluation cost" is not "N times the per-step cost"; it is the
SAME per-step cost, amortized over N steps of actuation before the next
Jacobian is computed. The accuracy counterpart of that reuse pattern
(does one linearization still predict well N steps later) is measured
separately by ``displacement_metrics.py``'s ``horizon_steps=15`` case,
not by this script.

Five things are timed, each averaged over multiple trials:

1. **Live nonlinear solve** (forward + implicit-Jacobian) -- the
   fallback path when no precomputed schedule exists, or for
   ``--jacobian-adaptation-mode active``/live-relinearize flags.
2. **Precomputed schedule lookup** -- the REAL system's actual default
   (``--jacobian-source schedule``): a numpy array index, built offline.
3. **Frozen Jacobian** -- a cached array, no computation.
4. **Full-feature learned model**: forward solve (STILL needed -- most
   of its 224 inputs are Tier B) + feature extraction + inference.
5. **Cheap-feature learned model**: NO forward solve -- robot FK only
   (microseconds) + feature extraction + inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    DEFAULT_INPUT_FEATURE_NAMES,
    BeamBaseFrame,
    assemble_input_vector,
    expand_scale_vector,
    extract_features,
    jacobian_rows_to_base_frame,
)
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.planning.vessel_context import build_vessel_planning_context

MPC_HORIZON_N = 15  # run_mpc_delay_aware_vessel.py's own --horizon default


def _time_calls(fn, n_trials: int) -> dict:
    times = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    arr = np.array(times)
    return {"mean_s": float(arr.mean()), "median_s": float(np.median(arr)), "p90_s": float(np.percentile(arr, 90))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-checkpoint", type=Path, required=True)
    parser.add_argument("--cheap-checkpoint", type=Path, required=True)
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-trials", type=int, default=8)
    parser.add_argument(
        "--plant-contact", action="store_true",
        help="Benchmark against the contact-aware (real vessel lumen) plant instead of "
        "no-contact. Default no-contact matches this phase's scope (contact geometry "
        "paused per explicit instruction -- see README); contact solves are slower, so "
        "using them here would overstate the learned model's speedup.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    exp_cfg, bundle, cpack, _out, _lc, _lr, _prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=args.plant_contact,
    )
    model, adapter = cpack["plant_model_owned"], cpack["plant_joint_adapter"]
    p0 = cpack["p0"]
    base_frame = BeamBaseFrame.from_model(model)

    full_model = MLPJacobianModel.load(args.full_checkpoint)
    cheap_model = MLPJacobianModel.load(args.cheap_checkpoint)

    rng = np.random.default_rng(0)

    def perturbed_state():
        p = p0.copy()
        p[:6] += rng.uniform(-0.03, 0.03, size=6)
        p[6] = float(np.clip(p0[6] + rng.uniform(-0.002, 0.002), 0.0, args.insertion_max_m))
        return p

    report: dict = {"mpc_horizon_n": MPC_HORIZON_N, "note": "Jacobian is computed once per control step and tiled across the horizon (see module docstring); these numbers are per-control-step, NOT per-horizon-node."}

    # 1. Live nonlinear solve
    state = perturbed_state()
    report["live_nonlinear_solve"] = _time_calls(
        lambda: (adapter.forward_output(state, commit=True), adapter.continuous_output_jacobian(state)),
        args.n_trials,
    )

    # 2. Precomputed schedule lookup (simulated: index into a prebuilt array)
    schedule = np.tile(adapter.continuous_output_jacobian(state)[None, :, :], (500, 1, 1))
    idx_counter = {"i": 0}
    def schedule_lookup():
        idx_counter["i"] = (idx_counter["i"] + 1) % 500
        return schedule[idx_counter["i"]]
    report["schedule_lookup"] = _time_calls(schedule_lookup, args.n_trials)

    # 3. Frozen Jacobian (cached array)
    frozen = adapter.continuous_output_jacobian(state)
    report["frozen_jacobian"] = _time_calls(lambda: frozen, args.n_trials)

    # 4. Full-feature learned model: forward solve + feature extraction + inference
    def full_pipeline():
        s = perturbed_state()
        adapter.forward_output(s, commit=True)
        solve_result = model.solve(s, commit=True, reuse_cache=True)
        features = extract_features(
            state7=s, model=model, adapter=adapter, solve_result=solve_result,
            base_frame=base_frame, source_moment_body_A_m2=model.m_body,
        )
        x = assemble_input_vector(features, DEFAULT_INPUT_FEATURE_NAMES) / expand_scale_vector(features, DEFAULT_INPUT_FEATURE_NAMES)
        return full_model.predict_jacobian(x[None, :])
    report["full_model_pipeline"] = _time_calls(full_pipeline, args.n_trials)

    # 5. Cheap-feature learned model: NO forward solve, FK only
    def cheap_pipeline():
        s = perturbed_state()
        T = adapter.magnet_transform(s)
        J_M = adapter.magnet_geometric_jacobian(s)
        # Build only the Tier-A features directly (no beam solve) -- see
        # feature_schema.CHEAP_INPUT_FEATURE_NAMES; this mirrors
        # extract_features' Tier-A computation without its Tier-B half.
        from proper_research.learning.feature_schema import quat_wxyz_to_rotation_matrix, _rotation_matrix_to_canonical_quat
        magnet_pos_base = base_frame.point_to_base(T[:3, 3])
        magnet_rot_base = base_frame.rotation_to_base(T[:3, :3])
        quat = _rotation_matrix_to_canonical_quat(magnet_rot_base)
        J_M_base = np.vstack([base_frame.R_r_to_base.T @ J_M[:3, :], base_frame.R_r_to_base.T @ J_M[3:, :]])
        singular_values = np.linalg.svd(J_M, compute_uv=False)
        manip = float(np.prod(singular_values[:3]))
        cond = float(singular_values[0] / max(singular_values[-1], 1e-12))
        gravity_base = np.zeros(3)
        features = {
            "q_joint_rad": s[:6], "insertion_m": s[6], "magnet_position_base_m": magnet_pos_base,
            "magnet_orientation_base_quat_wxyz": quat, "robot_jacobian_flat": J_M_base.reshape(-1),
            "robot_jacobian_manipulability": manip, "robot_jacobian_cond": cond, "gravity_in_beam_frame": gravity_base,
            "magnet_to_base_origin_vector_base_m": -magnet_pos_base, "magnet_moment_body_A_m2": model.m_body,
        }
        x = assemble_input_vector(features, CHEAP_INPUT_FEATURE_NAMES) / expand_scale_vector(features, CHEAP_INPUT_FEATURE_NAMES)
        return cheap_model.predict_jacobian(x[None, :])
    report["cheap_model_pipeline"] = _time_calls(cheap_pipeline, args.n_trials)

    report["speedup_vs_live_solve"] = {
        "full_model": report["live_nonlinear_solve"]["mean_s"] / max(report["full_model_pipeline"]["mean_s"], 1e-9),
        "cheap_model": report["live_nonlinear_solve"]["mean_s"] / max(report["cheap_model_pipeline"]["mean_s"], 1e-9),
    }
    report["vs_schedule_lookup"] = {
        "note": "The production default is already a near-free precomputed lookup; neither learned model beats "
                "it on raw per-step speed. Their value is not needing a precomputed path at all -- see README.",
        "full_model_slower_by_factor": report["full_model_pipeline"]["mean_s"] / max(report["schedule_lookup"]["mean_s"], 1e-9),
        "cheap_model_slower_by_factor": report["cheap_model_pipeline"]["mean_s"] / max(report["schedule_lookup"]["mean_s"], 1e-9),
    }

    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
