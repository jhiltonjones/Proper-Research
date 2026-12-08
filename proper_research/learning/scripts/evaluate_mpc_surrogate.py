"""CLI: the ONE evaluation of the untouched test set. Run this once, at
the end, after every model/feature/hyperparameter decision has already
been made using only ``train.npz``. Reports, for BOTH the full
(comparator) and cheap (candidate) models:

1. Frobenius relative error, stratified by region/contact mode.
2. Realistic actuator-to-tip displacement error (1-step and
   15-step/horizon), NOT only Frobenius norm.
3. Frozen- and scheduled-Jacobian baselines on the same test data.
4. Inference wall-time per sample (see ``benchmark_runtime.py`` for the
   full feature-construction + horizon cost, which this script does not
   duplicate).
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
from proper_research.learning.displacement_metrics import evaluate_displacement_errors, summarize as summarize_disp
from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    DEFAULT_INPUT_FEATURE_NAMES,
    BeamBaseFrame,
    jacobian_rows_to_base_frame,
    scale_vector_from_layout,
)
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.planning.vessel_context import build_vessel_planning_context


def _column_indices(feature_names, layout_names, layout_start, layout_end):
    cols = []
    for name in feature_names:
        i = layout_names.index(name)
        cols.extend(range(int(layout_start[i]), int(layout_end[i])))
    return np.array(cols)


def summarize_errors(errors: np.ndarray) -> dict:
    if len(errors) == 0:
        return {"n": 0}
    return {
        "n": int(len(errors)), "mean": float(np.mean(errors)), "median": float(np.median(errors)),
        "p90": float(np.percentile(errors, 90)), "max": float(np.max(errors)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dataset", type=Path, required=True)
    parser.add_argument("--full-checkpoint", type=Path, required=True)
    parser.add_argument("--cheap-checkpoint", type=Path, required=True)
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-displacement-trials", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    d = np.load(args.test_dataset, allow_pickle=True)
    X_raw, J = d["X"], d["J"]
    region, contact_mode = d["region"], d["contact_mode"]
    trajectory_id, step_index = d["trajectory_id"], d["step_index"]
    chain_error = d["chain_rule_relative_error"]
    layout_names = list(d["layout_names"])
    scale_full = scale_vector_from_layout(d["layout_names"], d["layout_start"], d["layout_end"])

    full_cols = _column_indices(DEFAULT_INPUT_FEATURE_NAMES, layout_names, d["layout_start"], d["layout_end"])
    cheap_cols = _column_indices(CHEAP_INPUT_FEATURE_NAMES, layout_names, d["layout_start"], d["layout_end"])
    q_cols = _column_indices(("q_joint_rad", "insertion_m"), layout_names, d["layout_start"], d["layout_end"])
    p7_all = X_raw[:, q_cols]  # [q1..q6, insertion_m], raw units -- the state every sample was solved at

    X_full = X_raw[:, full_cols] / scale_full[full_cols]
    X_cheap = X_raw[:, cheap_cols] / scale_full[cheap_cols]

    full_model = MLPJacobianModel.load(args.full_checkpoint)
    cheap_model = MLPJacobianModel.load(args.cheap_checkpoint)

    report: dict = {"n_test_total": int(len(X_raw))}

    for label, model, X in [("full", full_model, X_full), ("cheap", cheap_model, X_cheap)]:
        t0 = time.time()
        J_pred = model.predict_jacobian(X)
        predict_s_per_sample = (time.time() - t0) / max(len(X), 1)
        errors = frobenius_errors(J_pred, J)
        report[f"{label}_model"] = {
            "overall": summarize_errors(errors),
            "by_region": {r: summarize_errors(errors[region == r]) for r in np.unique(region)},
            "by_contact_mode": {c: summarize_errors(errors[contact_mode == c]) for c in np.unique(contact_mode)},
            "fd_trusted_subset": summarize_errors(errors[np.nan_to_num(chain_error, nan=1.0) < 0.05]),
            "mean_predict_wall_s_per_sample": predict_s_per_sample,
        }

    # Frozen + scheduled baselines, computed once per contact mode (need a
    # live context for the ground-truth seed Jacobian / FK).
    for contact_flag, mode_name in [(True, "contact"), (False, "disabled")]:
        mask = contact_mode == mode_name
        if not np.any(mask):
            continue
        exp_cfg, bundle, cpack, _out, _lc, _lr, _prov = build_vessel_planning_context(
            lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=contact_flag,
        )
        cmodel, cadapter = cpack["plant_model_owned"], cpack["plant_joint_adapter"]
        base_frame = BeamBaseFrame.from_model(cmodel)
        J_frozen = jacobian_rows_to_base_frame(cadapter.continuous_output_jacobian(cpack["p0"]), base_frame)
        frozen_pred = FrozenJacobianBaseline(J_frozen=J_frozen).predict(int(mask.sum()))
        report.setdefault("frozen_baseline", {})[mode_name] = summarize_errors(frobenius_errors(frozen_pred, J[mask]))

        # Scheduled baseline: only meaningful along one real trajectory.
        traj_mask = mask & (region == "real_trajectory")
        if np.any(traj_mask):
            one_traj = trajectory_id[traj_mask][0]
            tmask = traj_mask & (trajectory_id == one_traj)
            if tmask.sum() >= 4:
                sched = ScheduledJacobianBaseline.build(step_index[tmask], J[tmask], stride=5)
                sched_pred = sched.predict(step_index[tmask])
                report.setdefault("scheduled_baseline", {})[mode_name] = {
                    "trajectory_id": str(one_traj), **summarize_errors(frobenius_errors(sched_pred, J[tmask])),
                }

        # Actuator-to-tip displacement error, for both models, at this
        # contact mode's subset, using the SAME context's adapter to
        # re-solve perturbations.
        p7_subset = p7_all[mask]
        for label, model, X in [("full", full_model, X_full), ("cheap", cheap_model, X_cheap)]:
            J_pred_subset = model.predict_jacobian(X[mask])
            for horizon_steps, horizon_name in [(1, "one_step"), (15, "horizon_15")]:
                disp = evaluate_displacement_errors(
                    states7=p7_subset, J_predicted=J_pred_subset, model=cmodel, adapter=cadapter,
                    n_trials_per_sample=args.n_displacement_trials, horizon_steps=horizon_steps, seed=0,
                )
                report.setdefault("displacement_error", {}).setdefault(mode_name, {}).setdefault(label, {})[
                    horizon_name
                ] = summarize_disp(disp)

    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"[evaluate_mpc_surrogate] wrote report to {args.output}")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
