"""CLI: full evaluation report for the trained Jacobian model (step 6/8).

Produces, all in one JSON report:

1. Learned-model Frobenius error on the held-out eval split, stratified
   by region (near/expanded) and by contact mode (contact/no_contact) --
   "performance across configuration/contact regions."
2. The same error restricted to samples with a LOW finite-difference
   chain-rule discrepancy (``chain_rule_relative_error < fd_trust_threshold``)
   vs the rest -- separates "the model disagrees with a trustworthy
   label" from "the label itself is questionable here" (failure /
   extrapolation cases).
3. Frozen-Jacobian baseline error on the SAME eval split.
4. Scheduled-Jacobian baseline error, evaluated ONLY along one held-out
   trajectory it was built from (see ``baselines.py``).
5. Inference speed: learned-model prediction time vs. the profiled
   nonlinear-solver Jacobian solve time (``PROFILED_TIMINGS``).
6. Coordinate-independence test results (rigid relabeling).
7. The distinct-beam-base-placement check (NOT claimed as generalization
   either way -- see ``coordinate_tests.py``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.baselines import (
    FrozenJacobianBaseline,
    ScheduledJacobianBaseline,
    frobenius_errors,
)
from proper_research.learning.coordinate_tests import (
    test_distinct_beam_base_placement_requires_new_data,
    test_rigid_world_relabeling,
)
from proper_research.learning.dataset_generation import PROFILED_TIMINGS
from proper_research.learning.experiment_provenance import resolve_experiment
from proper_research.learning.experiment_variants import build_xy_planar_context
from proper_research.learning.feature_schema import (
    BeamBaseFrame,
    jacobian_rows_to_base_frame,
    scale_vector_from_layout,
)
from proper_research.learning.jacobian_model import MLPJacobianModel


def summarize(errors: np.ndarray) -> dict:
    if len(errors) == 0:
        return {"n": 0}
    return {
        "n": int(len(errors)),
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "p90": float(np.percentile(errors, 90)),
        "max": float(np.max(errors)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-split", type=Path, required=True)
    parser.add_argument("--shifted-placement-dataset", type=Path, default=None)
    parser.add_argument(
        "--context", choices=["xy", "contact"], default="xy",
        help="Which live context to resolve for the frozen-Jacobian baseline and the "
        "coordinate-independence test: 'xy' (no-contact, 25-80mm insertion, the current "
        "task) or 'contact' (the original planning_context.build_planning_context).",
    )
    parser.add_argument("--fd-trust-threshold", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = MLPJacobianModel.load(args.checkpoint)
    d = np.load(args.eval_split, allow_pickle=True)
    X_eval, J_eval = d["X_eval"], d["J_eval"]
    region_eval = d["region_eval"]
    contact_eval = d["contact_mode_eval"]
    chain_error_eval = d["chain_rule_relative_error_eval"]
    step_index_eval = d["step_index_eval"]
    trajectory_id_eval = d["trajectory_id_eval"]

    t0 = time.time()
    J_pred = model.predict_jacobian(X_eval)
    predict_wall_s = (time.time() - t0) / max(len(X_eval), 1)

    learned_errors = frobenius_errors(J_pred, J_eval)

    report: dict = {}
    report["learned_model"] = {
        "overall": summarize(learned_errors),
        "by_region": {
            region: summarize(learned_errors[region_eval == region])
            for region in np.unique(region_eval)
        },
        "by_contact_mode": {
            mode: summarize(learned_errors[contact_eval == mode])
            for mode in np.unique(contact_eval)
        },
        "fd_trusted_subset": summarize(
            learned_errors[np.nan_to_num(chain_error_eval, nan=1.0) < args.fd_trust_threshold]
        ),
        "fd_untrusted_subset": summarize(
            learned_errors[np.nan_to_num(chain_error_eval, nan=0.0) >= args.fd_trust_threshold]
        ),
        "mean_predict_wall_s_per_sample": predict_wall_s,
    }
    report["inference_speed_comparison"] = {
        "learned_model_predict_s": predict_wall_s,
        "nonlinear_solver_jacobian_solve_s": PROFILED_TIMINGS["jacobian_solve_s"],
        "speedup_factor": PROFILED_TIMINGS["jacobian_solve_s"] / max(predict_wall_s, 1e-9),
    }

    # Frozen-Jacobian baseline: solver's own Jacobian at p0, reused everywhere.
    if args.context == "xy":
        exp_cfg, bundle, controller_pack, _out_root = build_xy_planar_context(plant_contact=False)
    else:
        _provenance, exp_cfg, bundle, controller_pack = resolve_experiment()
    cmodel = controller_pack["plant_model_owned"]
    cadapter = controller_pack["plant_joint_adapter"]
    p0 = controller_pack["p0"]
    base_frame = BeamBaseFrame.from_model(cmodel)
    J_frozen_r = cadapter.continuous_output_jacobian(p0)
    J_frozen = jacobian_rows_to_base_frame(J_frozen_r, base_frame)
    frozen_baseline = FrozenJacobianBaseline(J_frozen=J_frozen)
    frozen_pred = frozen_baseline.predict(len(J_eval))
    frozen_errors = frobenius_errors(frozen_pred, J_eval)
    report["frozen_jacobian_baseline"] = {
        "overall": summarize(frozen_errors),
        "by_region": {
            region: summarize(frozen_errors[region_eval == region]) for region in np.unique(region_eval)
        },
    }

    # Scheduled-Jacobian baseline: evaluated only along one held-out trajectory.
    held_out_traj_mask = trajectory_id_eval == trajectory_id_eval[region_eval == "near"][0] if np.any(region_eval == "near") else np.zeros_like(region_eval, dtype=bool)
    if np.any(held_out_traj_mask):
        traj_steps = step_index_eval[held_out_traj_mask]
        traj_J = J_eval[held_out_traj_mask]
        traj_J_pred_learned = J_pred[held_out_traj_mask]
        schedule = ScheduledJacobianBaseline.build(traj_steps, traj_J, stride=10)
        schedule_pred = schedule.predict(traj_steps)
        schedule_errors = frobenius_errors(schedule_pred, traj_J)
        learned_on_same_traj_errors = frobenius_errors(traj_J_pred_learned, traj_J)
        report["scheduled_jacobian_baseline"] = {
            "trajectory_id": str(trajectory_id_eval[held_out_traj_mask][0]),
            "scheduled": summarize(schedule_errors),
            "learned_model_on_same_trajectory": summarize(learned_on_same_traj_errors),
        }
    else:
        report["scheduled_jacobian_baseline"] = {"note": "no held-out 'near' trajectory in eval split"}

    # Coordinate-independence test.
    rng_state = np.random.default_rng(0)
    q6 = p0[:6] + rng_state.uniform(-0.03, 0.03, size=6)
    state7 = np.concatenate([q6, [p0[6]]])
    cadapter.forward_output(state7, commit=True)
    solve_result = cmodel.solve(state7, commit=True, reuse_cache=True)
    coord_results = test_rigid_world_relabeling(
        state7=state7, model=cmodel, adapter=cadapter, solve_result=solve_result, n_transforms=5
    )
    report["coordinate_independence_test"] = {
        "all_passed": all(r.passed for r in coord_results),
        "max_feature_diff_across_trials": max(r.max_abs_feature_diff for r in coord_results),
        "max_jacobian_diff_across_trials": max(r.max_abs_jacobian_diff for r in coord_results),
    }

    # Distinct beam-base placement check.
    if args.shifted_placement_dataset is not None and args.shifted_placement_dataset.exists():
        ds = np.load(args.shifted_placement_dataset, allow_pickle=True)
        scale = scale_vector_from_layout(ds["layout_names"], ds["layout_start"], ds["layout_end"])
        X_far = ds["X"] / scale
        J_far = ds["J"]

        def predict_fn(X):
            return model.predict_jacobian(X)

        placement_result = test_distinct_beam_base_placement_requires_new_data(
            model_predict_fn=predict_fn,
            dataset_X=X_eval,
            dataset_J=J_eval,
            far_placement_X=X_far,
            far_placement_J=J_far,
        )
        report["distinct_beam_base_placement_test"] = {
            "passed": placement_result.passed,
            "details": placement_result.details,
        }
    else:
        report["distinct_beam_base_placement_test"] = {"note": "no shifted-placement dataset provided"}

    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"[evaluate_jacobian_model] wrote report to {args.output}")
    print(json.dumps({k: v for k, v in report.items() if k != "learned_model"}, indent=2, default=str))
    print(json.dumps(report["learned_model"], indent=2, default=str))


if __name__ == "__main__":
    main()
