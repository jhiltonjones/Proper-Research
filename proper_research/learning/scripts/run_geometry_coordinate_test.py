"""Phase 6 deliverable: persist the geometry coordinate-frame-consistency
check's result (``coordinate_tests.test_rigid_world_relabeling_with_
geometry``) to disk, rather than leaving it as an ad hoc terminal check."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from proper_research.learning.coordinate_tests import test_rigid_world_relabeling_with_geometry
from proper_research.learning.feature_schema import BeamBaseFrame
from proper_research.planning.vessel_context import build_vessel_planning_context


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lumen-file", type=str, default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.2)
    parser.add_argument("--n-transforms", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    exp_cfg, bundle, controller_pack, out_root, lumen_C, lumen_R, prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=True,
    )
    model = controller_pack["plant_model_owned"]
    base_frame = BeamBaseFrame.from_model(model)

    results = test_rigid_world_relabeling_with_geometry(
        lumen_C_r_m=lumen_C, lumen_R_m=lumen_R, base_frame=base_frame,
        insertion_m=0.08, n_transforms=args.n_transforms,
    )
    payload = {
        "lumen_file": args.lumen_file,
        "all_passed": all(r.passed for r in results),
        "n_trials": len(results),
        "max_abs_feature_diff_over_all_trials": max(r.max_abs_feature_diff for r in results),
        "trials": [asdict(r) for r in results],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"[run_geometry_coordinate_test] all_passed={payload['all_passed']} "
          f"max_diff={payload['max_abs_feature_diff_over_all_trials']:.2e} -> {args.output}")


if __name__ == "__main__":
    main()
