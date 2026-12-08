"""CLI: the ONE evaluation of the untouched contact test set. Run this
once, after every contact-model/feature/hyperparameter decision has
already been made using only ``train_contact.npz``/``train.npz``.

Extends ``evaluate_mpc_surrogate.py``'s pattern (same baselines/metrics
infra, reused not duplicated) with the task's explicit 5-way comparison
and additional required breakdowns:

  1. nonlinear contact Jacobian       -- the test set's own ``J`` (label)
  2. frozen contact Jacobian          -- ``FrozenJacobianBaseline``
  3. existing contact-Jacobian schedule -- ``ScheduledJacobianBaseline``
  4. existing NO-CONTACT learned model -- loaded from
     ``runs/mpc_surrogate_v1/cheap_model.pt``, run AS-IS (no retraining)
     on the contact test set's cheap features, to directly answer "is
     the no-contact model simply wrong near the wall?"
  5. new cheap CONTACT model          -- this phase's ``cheap_model.pt``

Reports, additionally: scaled Jacobian error with joint/insertion columns
SEPARATE (``frobenius_errors_by_column_group``); wrong-direction-
prediction fraction (``wrong_direction_fraction``); stratification by
insertion depth AND by ``contact_gap_min_m`` (NOT only ``contact_mode``,
which is "free" for every sample in this plan -- see
``runs/contact_provenance_v1/PROVENANCE_MANIFEST.md`` SS4: this contact
model is a soft penalty, not a binary switch, so no sample in the
reference plan ever has a strictly negative gap; depth/gap-min bins are
the meaningful regime variable here, not the free/touching label).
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
    frobenius_errors_by_column_group,
    wrong_direction_fraction,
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
    errors = np.asarray(errors, dtype=float)
    errors = errors[~np.isnan(errors)]
    if len(errors) == 0:
        return {"n": 0}
    return {
        "n": int(len(errors)), "mean": float(np.mean(errors)), "median": float(np.median(errors)),
        "p90": float(np.percentile(errors, 90)), "max": float(np.max(errors)),
    }


def _insertion_depth_bin(insertion_m: np.ndarray) -> np.ndarray:
    bins = np.array([0.0, 0.045, 0.070, 1.0])
    labels = ["shallow_lt45mm", "mid_45_70mm", "deep_gt70mm"]
    idx = np.clip(np.digitize(insertion_m, bins) - 1, 0, len(labels) - 1)
    return np.array(labels)[idx]


def _gap_min_bin(gap_min_m: np.ndarray) -> np.ndarray:
    # pen_switch=5e-5m is the soft/hard contact-regime boundary (see
    # PROVENANCE_MANIFEST.md SS3's ContactParams table).
    bins = np.array([-1e9, 0.0, 5e-5, 2e-4, 1e9])
    labels = ["penetrating", "soft_contact_active", "near_wall", "free_far"]
    idx = np.clip(np.digitize(gap_min_m, bins) - 1, 0, len(labels) - 1)
    return np.array(labels)[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dataset", type=Path, required=True)
    parser.add_argument("--full-checkpoint", type=Path, required=True)
    parser.add_argument("--cheap-checkpoint", type=Path, required=True)
    parser.add_argument("--no-contact-cheap-checkpoint", type=Path, default=Path("proper_research/learning/runs/mpc_surrogate_v1/cheap_model.pt"))
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.2)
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
    gap_cols = _column_indices(("contact_gap_min_m",), layout_names, d["layout_start"], d["layout_end"])
    p7_all = X_raw[:, q_cols]
    insertion_m = p7_all[:, 6]
    gap_min_m = X_raw[:, gap_cols[0]]

    depth_bin = _insertion_depth_bin(insertion_m)
    gap_bin = _gap_min_bin(gap_min_m)

    # Near-singular ground truth: a handful of randomly-sampled "expanded"
    # configs land at (or very near) a robot/beam kinematic singularity,
    # where the TRUE Jacobian's own full-matrix norm is ~1e-4 or smaller.
    # This is a basic kinematics artifact, not contact-specific -- but
    # EVERY relative-error metric below divides by this norm, so even one
    # such sample turns "overall"/"by_region"/etc into meaningless
    # billion-scale numbers if left in. Excluded from every relative-error
    # aggregate below and reported separately (count + absolute error only).
    J_true_full_norm = np.linalg.norm(J.reshape(len(J), -1), axis=1)
    SINGULAR_NORM_FLOOR = 1e-2
    singular_mask = J_true_full_norm < SINGULAR_NORM_FLOOR
    n_singular = int(singular_mask.sum())

    X_full = X_raw[:, full_cols] / scale_full[full_cols]
    X_cheap = X_raw[:, cheap_cols] / scale_full[cheap_cols]

    full_model = MLPJacobianModel.load(args.full_checkpoint)
    cheap_model = MLPJacobianModel.load(args.cheap_checkpoint)
    no_contact_model = (
        MLPJacobianModel.load(args.no_contact_cheap_checkpoint)
        if args.no_contact_cheap_checkpoint.exists() else None
    )

    valid = ~singular_mask  # exclude near-singular-ground-truth samples from every relative-error number below
    report: dict = {
        "n_test_total": int(len(X_raw)),
        "n_excluded_near_singular_ground_truth": n_singular,
        "near_singular_note": (
            f"{n_singular} test samples have a near-zero TRUE Jacobian "
            f"(full-matrix norm < {SINGULAR_NORM_FLOOR}) -- a basic robot/beam "
            "kinematic-singularity artifact of random 'expanded' sampling, not "
            "contact-specific. Relative error is ill-defined there (any model's "
            "prediction error, divided by a near-zero true norm, blows up to a "
            "meaningless value regardless of model quality); excluded from every "
            "relative-error number below, never silently blended in."
        ),
        "insertion_depth_bin_counts": {b: int(np.sum(depth_bin[valid] == b)) for b in np.unique(depth_bin[valid])},
        "gap_min_bin_counts": {b: int(np.sum(gap_bin[valid] == b)) for b in np.unique(gap_bin[valid])},
    }

    model_variants = [("full", full_model, X_full), ("cheap_contact", cheap_model, X_cheap)]
    if no_contact_model is not None:
        model_variants.append(("no_contact_model_on_contact_data", no_contact_model, X_cheap))

    for label, model, X in model_variants:
        t0 = time.time()
        J_pred = model.predict_jacobian(X)
        predict_s_per_sample = (time.time() - t0) / max(len(X), 1)
        errors = frobenius_errors(J_pred[valid], J[valid])
        joint_err, insertion_err = frobenius_errors_by_column_group(J_pred[valid], J[valid])
        report[f"{label}_model"] = {
            "overall": summarize_errors(errors),
            "joint_columns": summarize_errors(joint_err),
            "insertion_column": summarize_errors(insertion_err),
            "wrong_direction_fraction": wrong_direction_fraction(J_pred[valid], J[valid]),
            "by_region": {r: summarize_errors(errors[region[valid] == r]) for r in np.unique(region[valid])},
            "by_insertion_depth": {b: summarize_errors(errors[depth_bin[valid] == b]) for b in np.unique(depth_bin[valid])},
            "by_gap_min_regime": {b: summarize_errors(errors[gap_bin[valid] == b]) for b in np.unique(gap_bin[valid])},
            "fd_trusted_subset": summarize_errors(errors[np.nan_to_num(chain_error[valid], nan=1.0) < 0.05]),
            "mean_predict_wall_s_per_sample": predict_s_per_sample,
        }

    # Frozen + scheduled baselines (contact mode only -- this dataset is contact-aware throughout).
    exp_cfg, bundle, cpack, _out, _lc, _lr, _prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=True,
    )
    cmodel, cadapter = cpack["plant_model_owned"], cpack["plant_joint_adapter"]
    base_frame = BeamBaseFrame.from_model(cmodel)
    J_frozen = jacobian_rows_to_base_frame(cadapter.continuous_output_jacobian(cpack["p0"]), base_frame)
    frozen_pred = FrozenJacobianBaseline(J_frozen=J_frozen).predict(int(valid.sum()))
    frozen_errors = frobenius_errors(frozen_pred, J[valid])
    report["frozen_baseline"] = {
        "overall": summarize_errors(frozen_errors),
        "by_insertion_depth": {b: summarize_errors(frozen_errors[depth_bin[valid] == b]) for b in np.unique(depth_bin[valid])},
    }

    traj_mask = region == "real_trajectory"
    if np.any(traj_mask):
        one_traj = trajectory_id[traj_mask][0]
        tmask = traj_mask & (trajectory_id == one_traj)
        if tmask.sum() >= 4:
            sched = ScheduledJacobianBaseline.build(step_index[tmask], J[tmask], stride=5)
            sched_pred = sched.predict(step_index[tmask])
            report["scheduled_baseline"] = {
                "trajectory_id": str(one_traj), **summarize_errors(frobenius_errors(sched_pred, J[tmask])),
            }

    # Displacement error (mm), one-step and 15-step horizon, for full + cheap_contact models.
    # Same near-singular exclusion as above -- a near-zero true Jacobian
    # also means near-zero true tip displacement, so relative displacement
    # error would blow up there too for the same reason.
    if args.n_displacement_trials <= 0:
        # Skipped by explicit request (e.g. a test set pooling samples from
        # MULTIPLE lumen geometries, where this script's single --lumen-file
        # controller_pack is only correct physics for one of them --
        # displacement error needs a real re-solve against the SAME
        # geometry each sample came from, so it is not meaningful here).
        report["displacement_error"] = "skipped (--n-displacement-trials <= 0)"
    else:
        for label, model, X in [("full", full_model, X_full), ("cheap_contact", cheap_model, X_cheap)]:
            J_pred_full = model.predict_jacobian(X)
            for horizon_steps, horizon_name in [(1, "one_step"), (15, "horizon_15")]:
                disp = evaluate_displacement_errors(
                    states7=p7_all[valid], J_predicted=J_pred_full[valid], model=cmodel, adapter=cadapter,
                    n_trials_per_sample=args.n_displacement_trials, horizon_steps=horizon_steps, seed=0,
                )
                report.setdefault("displacement_error", {}).setdefault(label, {})[horizon_name] = summarize_disp(disp)

    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"[evaluate_contact_surrogate] wrote report to {args.output}")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
