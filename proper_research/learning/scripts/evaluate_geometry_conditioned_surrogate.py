"""CLI: evaluate the geometry-blind / geometry-conditioned / per-geometry
cheap Jacobian models trained by ``train_geometry_conditioned_surrogate.py``,
per geometry, on actuator-scaled DISPLACEMENT error (mm of tip motion for
the real MPC's own per-step actuator magnitude) as well as Jacobian
Frobenius error -- the task's explicit instruction not to rely on
Frobenius error alone.

Three comparisons, matching the explicit audit directive:
  1. Per-geometry test-set accuracy: geometry-blind pooled vs.
     geometry-conditioned pooled vs. each geometry's own separate model,
     all evaluated on that geometry's OWN held-out test samples.
  2. Matched-configuration cross-geometry probe: the SAME (q, L) queried
     against each geometry's geometry-conditioned input -- confirms the
     new columns actually differ across geometries (unlike the original
     cheap input, SS10.2), then checks the model's prediction differs
     correspondingly.
  3. Fully-held-out geometry: geometry-blind vs. geometry-conditioned
     models trained on {15,35,75}deg only (``heldout55/``), evaluated on
     the untouched 55deg test set, compared against the all-4-geometry
     pooled models' OWN scores on that same 55deg set (no leakage either
     way -- the held-out variant never saw 55deg in training or model
     selection).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.baselines import frobenius_errors_by_column_group, wrong_direction_fraction
from proper_research.learning.displacement_metrics import evaluate_displacement_errors, summarize as summarize_disp
from proper_research.learning.feature_schema import scale_vector_from_layout
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.planning.vessel_context import build_vessel_planning_context

GEOMETRIES = ["synthbend15deg", "synthbend35deg", "synthbend55deg", "synthbend75deg"]
LUMEN_MAX_INSERTION_M = 0.2


def _column_indices(feature_names, layout_names, layout_start, layout_end) -> np.ndarray:
    cols = []
    for name in feature_names:
        i = layout_names.index(name)
        cols.extend(range(int(layout_start[i]), int(layout_end[i])))
    return np.array(cols)


def _load_npz(path: Path):
    d = np.load(path, allow_pickle=True)
    return dict(d)


def _subset_by_geometry_tag(d: dict, tag: str) -> dict:
    traj = d["trajectory_id"]
    keep = np.array([str(t).split("__", 1)[0] == tag for t in traj])
    out = dict(d)
    for k in ["X", "J", "trajectory_id", "region", "chain_rule_relative_error", "step_index", "contact_mode"]:
        if k in out:
            out[k] = out[k][keep]
    return out


def _predict(model: MLPJacobianModel, d: dict) -> np.ndarray:
    layout_names = list(d["layout_names"])
    scale_full = scale_vector_from_layout(d["layout_names"], d["layout_start"], d["layout_end"])
    cols = _column_indices(model.feature_names, layout_names, d["layout_start"], d["layout_end"])
    X_scaled = d["X"][:, cols] / scale_full[cols]
    return model.predict_jacobian(X_scaled)


def _states7(d: dict) -> np.ndarray:
    layout_names = list(d["layout_names"])
    i_q = layout_names.index("q_joint_rad")
    i_l = layout_names.index("insertion_m")
    q = d["X"][:, d["layout_start"][i_q]:d["layout_end"][i_q]]
    L = d["X"][:, d["layout_start"][i_l]:d["layout_end"][i_l]]
    return np.concatenate([q, L], axis=1)


def _jacobian_error_summary(J_pred: np.ndarray, J_true: np.ndarray) -> dict:
    joint_err, insertion_err = frobenius_errors_by_column_group(J_pred, J_true)
    wdf = wrong_direction_fraction(J_pred, J_true)
    return {
        "n_samples": int(len(J_true)),
        "joint_frobenius_rel_mean": float(np.mean(joint_err)),
        "joint_frobenius_rel_median": float(np.median(joint_err)),
        "insertion_frobenius_rel_mean": float(np.mean(insertion_err)),
        "insertion_frobenius_rel_median": float(np.median(insertion_err)),
        "wrong_direction_fraction": float(wdf),
    }


def _lumen_file_for_tag(tag: str) -> str:
    return f"vessel_lumen_robot_frame_{tag}.json"


def _displacement_summary(d: dict, J_pred: np.ndarray, tag: str, n_probe: int, seed: int) -> dict:
    lumen_file = _lumen_file_for_tag(tag)
    _exp, _bundle, controller_pack, _out, _lc, _lr, _prov = build_vessel_planning_context(
        lumen_file=lumen_file, insertion_max_m=LUMEN_MAX_INSERTION_M, plant_contact=True,
    )
    model = controller_pack["plant_model_owned"]
    adapter = controller_pack["plant_joint_adapter"]
    states7 = _states7(d)
    n = len(states7)
    idx = np.linspace(0, n - 1, min(n_probe, n)).astype(int)
    result = evaluate_displacement_errors(
        states7=states7[idx], J_predicted=J_pred[idx], model=model, adapter=adapter,
        n_trials_per_sample=1, horizon_steps=1, seed=seed,
    )
    return summarize_disp(result)


def evaluate_variant(label: str, model_path: Path, d_test: dict, tag: str, n_disp_probe: int, seed: int) -> dict:
    model = MLPJacobianModel.load(model_path, device="cpu")
    J_pred = _predict(model, d_test)
    out = _jacobian_error_summary(J_pred, d_test["J"])
    out["displacement_mm"] = _displacement_summary(d_test, J_pred, tag, n_disp_probe, seed)
    print(f"[evaluate_geometry_conditioned_surrogate] {label} / {tag}: "
          f"n={out['n_samples']} joint_rel_median={out['joint_frobenius_rel_median']:.3f} "
          f"wrong_dir={out['wrong_direction_fraction']:.3f} "
          f"disp_abs_mean_mm={out['displacement_mm']['abs_error_mm']['mean']:.4f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surrogate-dir", type=Path, default=Path("proper_research/learning/runs/contact_surrogate_geomcond_v1"))
    parser.add_argument("--pooled-test-dataset", type=Path,
                         default=Path("proper_research/learning/runs/contact_provenance_v1/geom_conditioned_v1/synthbend_pooled_test.npz"))
    parser.add_argument("--per-geometry-test", type=str, nargs="+", default=[])
    parser.add_argument("--heldout55-test", type=Path,
                         default=Path("proper_research/learning/runs/contact_provenance_v1/geom_conditioned_v1/synthbend55deg_test.npz"))
    parser.add_argument("--n-displacement-probe", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("proper_research/learning/runs/contact_provenance_v1/geom_conditioned_v1/evaluation_report.json"))
    args = parser.parse_args()

    d_pooled_test = _load_npz(args.pooled_test_dataset)
    report: dict = {"per_geometry_comparison": {}, "matched_configuration_probe": {}, "held_out_55deg": {}}

    # --- 1. Per-geometry comparison ---
    per_geo_test_paths = dict(p.split("=", 1) for p in args.per_geometry_test)
    for tag in GEOMETRIES:
        d_tag_from_pooled = _subset_by_geometry_tag(d_pooled_test, tag)
        report["per_geometry_comparison"][tag] = {
            "geometry_blind_pooled": evaluate_variant(
                "geometry_blind_pooled", args.surrogate_dir / "pooled_geometry_blind.pt", d_tag_from_pooled, tag, args.n_displacement_probe, args.seed,
            ),
            "geometry_conditioned_pooled": evaluate_variant(
                "geometry_conditioned_pooled", args.surrogate_dir / "pooled_geometry_conditioned.pt", d_tag_from_pooled, tag, args.n_displacement_probe, args.seed,
            ),
        }
        per_geo_model_path = args.surrogate_dir / f"per_geometry_{tag}.pt"
        if per_geo_model_path.exists() and tag in per_geo_test_paths:
            d_own_test = _load_npz(Path(per_geo_test_paths[tag]))
            report["per_geometry_comparison"][tag]["per_geometry_own_model"] = evaluate_variant(
                "per_geometry_own_model", per_geo_model_path, d_own_test, tag, args.n_displacement_probe, args.seed,
            )

    # --- 2. Matched-configuration cross-geometry probe ---
    # Reuse one real sample's (q, L) and query every geometry's own
    # geom_* columns at that SAME (q, L) -- unlike SS10.2's original
    # cheap-input probe (bit-identical across geometries), the new
    # columns should now differ, since they query each geometry's own
    # cached centreline.
    layout_names = list(d_pooled_test["layout_names"])
    i_q = layout_names.index("q_joint_rad")
    i_l = layout_names.index("insertion_m")
    i_clear = layout_names.index("geom_nominal_clearance_m")
    i_rad = layout_names.index("geom_local_radius_m")
    probe_idx = int(len(d_pooled_test["X"]) // 2)
    q_probe = d_pooled_test["X"][probe_idx, d_pooled_test["layout_start"][i_q]:d_pooled_test["layout_end"][i_q]]
    L_probe = float(d_pooled_test["X"][probe_idx, d_pooled_test["layout_start"][i_l]])
    own_tag = str(d_pooled_test["trajectory_id"][probe_idx]).split("__", 1)[0]
    report["matched_configuration_probe"]["probe_state"] = {"q_joint_rad": q_probe.tolist(), "insertion_m": L_probe, "own_geometry": own_tag}

    model_cond = MLPJacobianModel.load(args.surrogate_dir / "pooled_geometry_conditioned.pt", device="cpu")
    model_blind = MLPJacobianModel.load(args.surrogate_dir / "pooled_geometry_blind.pt", device="cpu")
    for tag in GEOMETRIES:
        lumen_file = _lumen_file_for_tag(tag)
        _exp, _bundle, controller_pack, _out, lumen_C, lumen_R, _prov = build_vessel_planning_context(
            lumen_file=lumen_file, insertion_max_m=LUMEN_MAX_INSERTION_M, plant_contact=True,
        )
        from proper_research.learning.feature_schema import BeamBaseFrame, LumenGeometryCache, _BEAM_AXIAL_AXIS_R
        model_geom = controller_pack["plant_model_owned"]
        base_frame = BeamBaseFrame.from_model(model_geom)
        cache = LumenGeometryCache.from_robot_frame_arrays(lumen_C, lumen_R, base_frame)
        axial_base = base_frame.vector_to_base(_BEAM_AXIAL_AXIS_R)
        clearance, radius = cache.query(L_probe * axial_base)

        row = d_pooled_test["X"][probe_idx:probe_idx + 1].copy()
        row[0, d_pooled_test["layout_start"][i_clear]] = clearance
        row[0, d_pooled_test["layout_start"][i_rad]] = radius
        d_fake = dict(d_pooled_test)
        d_fake["X"] = row
        J_cond = _predict(model_cond, d_fake)[0]
        J_blind = _predict(model_blind, d_fake)[0]
        report["matched_configuration_probe"][tag] = {
            "geom_nominal_clearance_m": clearance, "geom_local_radius_m": radius,
            "J_cond_frobenius_norm": float(np.linalg.norm(J_cond)),
            "J_blind_frobenius_norm": float(np.linalg.norm(J_blind)),
        }
    print("[evaluate_geometry_conditioned_surrogate] matched-configuration probe (same q,L, varying geometry input):")
    for tag in GEOMETRIES:
        r = report["matched_configuration_probe"][tag]
        print(f"    {tag}: clearance={r['geom_nominal_clearance_m']*1000:.3f}mm "
              f"J_cond_norm={r['J_cond_frobenius_norm']:.4f} J_blind_norm={r['J_blind_frobenius_norm']:.4f}")

    # --- 3. Fully-held-out geometry ---
    d_55_test = _load_npz(args.heldout55_test)
    heldout_dir = args.surrogate_dir / "heldout55"
    report["held_out_55deg"] = {
        "trained_without_55deg": {
            "geometry_blind": evaluate_variant("heldout_blind", heldout_dir / "pooled_geometry_blind.pt", d_55_test, "synthbend55deg", args.n_displacement_probe, args.seed),
            "geometry_conditioned": evaluate_variant("heldout_cond", heldout_dir / "pooled_geometry_conditioned.pt", d_55_test, "synthbend55deg", args.n_displacement_probe, args.seed),
        },
        "trained_with_55deg_included": {
            "geometry_blind": evaluate_variant("full_blind", args.surrogate_dir / "pooled_geometry_blind.pt", d_55_test, "synthbend55deg", args.n_displacement_probe, args.seed),
            "geometry_conditioned": evaluate_variant("full_cond", args.surrogate_dir / "pooled_geometry_conditioned.pt", d_55_test, "synthbend55deg", args.n_displacement_probe, args.seed),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"[evaluate_geometry_conditioned_surrogate] wrote {args.output}")


if __name__ == "__main__":
    main()
