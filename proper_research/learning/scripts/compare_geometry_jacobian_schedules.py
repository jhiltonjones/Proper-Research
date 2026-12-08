"""CLI: compare precomputed Jacobian SCHEDULES across the geometry-blind,
geometry-conditioned, and per-geometry cheap models against a freshly
re-solved ground truth, BEFORE any live closed-loop test -- isolating
the effect of the new geometry inputs on its own, per the explicit audit
directive (2026-12-07): "First compare the resulting precomputed
schedules, isolating the effect of geometry inputs. Then separately test
live learned-Jacobian evaluation..." (the live test is a separate script,
``evaluate_live_jacobian_closed_loop.py``).

No real logged MPC run exists for the synthetic-bend geometries
(``generate_synthetic_bend_contact_dataset.py``'s own docstring), so a
NEW schedule isn't planned from scratch here. Instead the REAL vessel's
own existing, already-planned commanded path
(``plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540``) is reused
as the COMMANDED (q, insertion) sequence -- the (q, L) trajectory itself
does not depend on which lumen is solved underneath it, only the
resulting equilibrium/Jacobian does, so re-solving the SAME commanded
sequence against each of the 4 synthetic-bend lumens gives a genuine,
smooth, physically sensible schedule window for every geometry, with no
new planner run needed.

For each geometry and each sample in the window: one FRESH ground-truth
solve (``model.solve`` + ``continuous_output_jacobian``, reusing the
warm-start cache between consecutive samples -- matching
``precompute_reference_beam_jacobians``'s own production behavior, not
a departure from it) supplies BOTH the ground-truth Jacobian and the one
set of Tier-A/A2/B features this script needs; the three cheap models
then predict from the Tier-A(+A2) SUBSET of that same feature dict --
zero additional solves for them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import (
    BeamBaseFrame,
    CHEAP_INPUT_FEATURE_NAMES,
    GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES,
    LumenGeometryCache,
    assemble_input_vector,
    extract_features,
    jacobian_rows_to_base_frame,
    scale_vector_from_layout,
    feature_vector_layout_from_example,
)
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.simulation.simulations.simulate_time_parameterized_configuration_mpc import (
    load_configuration_reference,
)

GEOMETRIES = ["synthbend15deg", "synthbend35deg", "synthbend55deg", "synthbend75deg"]


def _lumen_file_for_tag(tag: str) -> str:
    return f"vessel_lumen_robot_frame_{tag}.json"


def run_schedule_for_geometry(
    tag: str, states7: np.ndarray, models: dict[str, MLPJacobianModel], insertion_max_m: float,
) -> dict:
    lumen_file = _lumen_file_for_tag(tag)
    _exp, _bundle, controller_pack, _out, lumen_C, lumen_R, _prov = build_vessel_planning_context(
        lumen_file=lumen_file, insertion_max_m=insertion_max_m, plant_contact=True,
    )
    model = controller_pack["plant_model_owned"]
    adapter = controller_pack["plant_joint_adapter"]
    base_frame = BeamBaseFrame.from_model(model)
    cache = LumenGeometryCache.from_robot_frame_arrays(lumen_C, lumen_R, base_frame)

    rows = []
    for i, state7 in enumerate(states7):
        adapter.forward_output(state7, commit=True)
        solve_result = model.solve(state7, commit=True, reuse_cache=True)
        if not bool(solve_result.info.get("success", False)):
            print(f"[compare_geometry_jacobian_schedules] {tag} step {i}: solver failure, skipped")
            continue
        J_true = jacobian_rows_to_base_frame(adapter.continuous_output_jacobian(state7), base_frame)
        features = extract_features(
            state7=state7, model=model, adapter=adapter, solve_result=solve_result,
            base_frame=base_frame, source_moment_body_A_m2=model.m_body, lumen_geometry_cache=cache,
        )
        layout = feature_vector_layout_from_example(features, GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES)
        layout_names = [n for n, _, _ in layout]
        layout_start = np.array([s for _, s, _ in layout])
        layout_end = np.array([e for _, _, e in layout])
        scale_cond = scale_vector_from_layout(layout_names, layout_start, layout_end)
        x_cond = assemble_input_vector(features, GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES) / scale_cond
        # CHEAP_INPUT_FEATURE_NAMES is a strict NAME prefix of the
        # conditioned tuple (see feature_schema.py), but the two tuples
        # differ in FLATTENED dim count (names have different block
        # sizes) -- slice by the end offset of the last cheap-tier name
        # in this sample's own layout, not by name count.
        n_cheap_dims = int(layout_end[len(CHEAP_INPUT_FEATURE_NAMES) - 1])
        x_blind = x_cond[:n_cheap_dims]

        J_blind = models["geometry_blind_pooled"].predict_jacobian(x_blind[None])[0]
        J_cond = models["geometry_conditioned_pooled"].predict_jacobian(x_cond[None])[0]
        J_per_geo = models["per_geometry"][tag].predict_jacobian(x_blind[None])[0]

        def frob_rel(J_pred):
            joint_err = np.linalg.norm((J_pred - J_true)[:, :6]) / max(np.linalg.norm(J_true[:, :6]), 1e-9)
            ins_err = np.linalg.norm((J_pred - J_true)[:, 6]) / max(np.linalg.norm(J_true[:, 6]), 1e-9)
            return float(joint_err), float(ins_err)

        rows.append({
            "step": i, "insertion_m": float(state7[6]),
            "geom_nominal_clearance_m": float(features["geom_nominal_clearance_m"]),
            "geometry_blind": frob_rel(J_blind),
            "geometry_conditioned": frob_rel(J_cond),
            "per_geometry_model": frob_rel(J_per_geo),
        })
    return {"tag": tag, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", default="plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540/time_parameterized_configuration_path")
    parser.add_argument("--window-start", type=int, default=195)
    parser.add_argument("--window-len", type=int, default=15)
    parser.add_argument("--insertion-max-m", type=float, default=0.2)
    parser.add_argument("--surrogate-dir", type=Path, default=Path("proper_research/learning/runs/contact_surrogate_geomcond_v1"))
    parser.add_argument("--output", type=Path, default=Path("proper_research/learning/runs/contact_provenance_v1/geom_conditioned_v1/schedule_comparison.json"))
    args = parser.parse_args()

    reference = load_configuration_reference(args.plan_dir, require_planned_beam_feasible=False)
    states7 = np.asarray(reference.state, dtype=float)[args.window_start: args.window_start + args.window_len, :7]
    print(f"[compare_geometry_jacobian_schedules] window [{args.window_start}:{args.window_start + args.window_len}], "
          f"{len(states7)} samples, insertion range "
          f"{states7[:, 6].min()*1000:.1f}-{states7[:, 6].max()*1000:.1f}mm")

    models = {
        "geometry_blind_pooled": MLPJacobianModel.load(args.surrogate_dir / "pooled_geometry_blind.pt", device="cpu"),
        "geometry_conditioned_pooled": MLPJacobianModel.load(args.surrogate_dir / "pooled_geometry_conditioned.pt", device="cpu"),
        "per_geometry": {tag: MLPJacobianModel.load(args.surrogate_dir / f"per_geometry_{tag}.pt", device="cpu") for tag in GEOMETRIES},
    }

    report = {}
    for tag in GEOMETRIES:
        result = run_schedule_for_geometry(tag, states7, models, args.insertion_max_m)
        report[tag] = result
        rows = result["rows"]
        for variant in ["geometry_blind", "geometry_conditioned", "per_geometry_model"]:
            joint_errs = [r[variant][0] for r in rows]
            print(f"[compare_geometry_jacobian_schedules] {tag} / {variant}: "
                  f"joint_rel mean={np.mean(joint_errs):.3f} max={np.max(joint_errs):.3f} (n={len(rows)})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"[compare_geometry_jacobian_schedules] wrote {args.output}")


if __name__ == "__main__":
    main()
