"""CLI: does the contact-aware beam equilibrium depend on warm start?

Real hardware runs on contact-aware vessel conditions show BIMODAL final-
error distributions across otherwise-identical repeated runs (see
``runs/contact_provenance_v1/PROVENANCE_MANIFEST.md`` ``SS3``, citing
``VESSEL_SHAPE_RUN_INVENTORY_2026-11-24.txt`` and
``scratch_report/JACOBIAN_SCHEDULING_COMPARISON_REPORT_REVISED_SECTIONS_4-6_PLUS_TIMING.md``),
never explained there because hardware has confounds (vision jitter, servo
timing) that this simulation does not have.

This script solves the SAME target configuration (state7 = [q1..q6, L])
from three different warm-start histories, in a noise-free simulation, and
compares the resulting equilibrium (tip position) and Jacobian:

  cold   -- model.reset_cache() then solve directly at the target. No
            warm start at all (whatever the optimizer's own cold-start
            default is).
  warm_sequential -- solve the plan's PRECEDING node first (as the real
            MPC does, one control step at a time), then solve the target.
  warm_adversarial -- solve a deliberately very different seed
            configuration (near-zero insertion, i.e. mostly retracted)
            first, then solve the target.

If cold/warm_sequential/warm_adversarial disagree on tip position or
Jacobian by more than the solver's own stated tolerance, that is genuine
equilibrium branching in the contact model -- not a label-generation bug,
and not something a learned surrogate should be expected to resolve
(a single state7 would then map to multiple valid labels; see written
note on how that is handled in dataset generation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import BeamBaseFrame
from proper_research.planning.vessel_context import build_vessel_planning_context


def _solve_tip_and_jacobian(model, adapter, state7: np.ndarray):
    solve_result = model.solve(state7, commit=True, reuse_cache=False)
    tip_m = np.asarray(solve_result.tip, dtype=float).reshape(-1)[:3]
    J = np.asarray(adapter.continuous_output_jacobian(state7), dtype=float)
    info = dict(solve_result.info) if solve_result.info else {}
    gap_min_raw = info.get("parts", {}).get("gap_min") if isinstance(info.get("parts"), dict) else None
    info["gap_min"] = float(gap_min_raw) if gap_min_raw is not None and np.isfinite(gap_min_raw) else None
    return tip_m, J, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan-dir",
        default="plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540/time_parameterized_configuration_path",
    )
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.2)
    parser.add_argument(
        "--test-node-indices", type=int, nargs="+", default=[50, 150, 270, 400, 530],
        help="Indices into the plan's own state array to test -- spread across "
        "the plan's insertion-depth range to cover different contact regimes.",
    )
    parser.add_argument("--adversarial-insertion-m", type=float, default=0.025)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    exp_cfg, bundle, cpack, _out, _lc, _lr, _prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=True,
    )
    model, adapter = cpack["plant_model_owned"], cpack["plant_joint_adapter"]
    base_frame = BeamBaseFrame.from_model(model)

    plan_npz = np.load(Path(args.plan_dir) / "time_parameterized_configuration_path.npz", allow_pickle=True)
    state = np.asarray(plan_npz["state"], dtype=float)
    n = len(state)

    results = []
    for idx in args.test_node_indices:
        if not (0 <= idx < n):
            print(f"[warm_start_branch_test] skipping out-of-range index {idx} (plan has {n} samples)")
            continue
        target = state[idx].copy()
        preceding = state[max(idx - 1, 0)].copy()
        # A genuinely different joint configuration (not just a different
        # insertion at the SAME joint angles) -- the far end of the plan,
        # which also differs substantially in q, not only L. A weaker
        # same-angles-different-L adversarial seed (tried first) showed
        # ZERO effect; this tests whether a different APPROACH DIRECTION
        # into the same target config changes the converged Jacobian.
        adversarial = state[0].copy() if idx != 0 else state[-1].copy()

        model.reset_cache()
        tip_cold, J_cold, info_cold = _solve_tip_and_jacobian(model, adapter, target)

        model.reset_cache()
        _solve_tip_and_jacobian(model, adapter, preceding)
        tip_warm_seq, J_warm_seq, info_warm_seq = _solve_tip_and_jacobian(model, adapter, target)

        model.reset_cache()
        _solve_tip_and_jacobian(model, adapter, adversarial)
        tip_warm_adv, J_warm_adv, info_warm_adv = _solve_tip_and_jacobian(model, adapter, target)

        tip_diff_seq_mm = float(np.linalg.norm(tip_warm_seq - tip_cold) * 1000.0)
        tip_diff_adv_mm = float(np.linalg.norm(tip_warm_adv - tip_cold) * 1000.0)
        J_diff_seq = float(np.linalg.norm(J_warm_seq - J_cold) / max(np.linalg.norm(J_cold), 1e-12))
        J_diff_adv = float(np.linalg.norm(J_warm_adv - J_cold) / max(np.linalg.norm(J_cold), 1e-12))

        results.append({
            "node_index": int(idx),
            "insertion_m": float(target[6]),
            "gap_min_cold": info_cold.get("gap_min"),
            "gap_min_warm_sequential": info_warm_seq.get("gap_min"),
            "gap_min_warm_adversarial": info_warm_adv.get("gap_min"),
            "tip_position_mm": {
                "cold": (tip_cold * 1000.0).tolist(),
                "warm_sequential": (tip_warm_seq * 1000.0).tolist(),
                "warm_adversarial": (tip_warm_adv * 1000.0).tolist(),
            },
            "tip_diff_vs_cold_mm": {
                "warm_sequential": tip_diff_seq_mm,
                "warm_adversarial": tip_diff_adv_mm,
            },
            "jacobian_relative_diff_vs_cold": {
                "warm_sequential": J_diff_seq,
                "warm_adversarial": J_diff_adv,
            },
        })
        print(f"[warm_start_branch_test] node {idx} (L={target[6]*1000:.1f}mm): "
              f"tip_diff seq={tip_diff_seq_mm:.4f}mm adv={tip_diff_adv_mm:.4f}mm | "
              f"J_rel_diff seq={J_diff_seq:.4f} adv={J_diff_adv:.4f}")

    max_tip_diff_mm = max(
        max(r["tip_diff_vs_cold_mm"]["warm_sequential"], r["tip_diff_vs_cold_mm"]["warm_adversarial"])
        for r in results
    ) if results else 0.0
    report = {
        "results": results,
        "max_tip_diff_mm_across_all_tests": max_tip_diff_mm,
        "interpretation": (
            "If max_tip_diff_mm_across_all_tests is at the sub-micron/solver-tolerance "
            "level, the contact equilibrium is warm-start-independent at these test "
            "points and single labels per state7 are valid. If it is at the "
            "millimetre scale, this IS genuine equilibrium branching: a single "
            "state7 can have multiple valid contact-equilibrium labels depending on "
            "contact history, and dataset generation must record warm-start "
            "provenance per sample rather than silently picking/averaging one."
        ),
    }
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"[warm_start_branch_test] max tip diff across all tests: {max_tip_diff_mm:.4f}mm")
    print(f"[warm_start_branch_test] wrote {args.output}")


if __name__ == "__main__":
    main()
