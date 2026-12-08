"""CLI: the distinct-beam-base-placement dataset, for the XY/no-contact task.

Same purpose as ``generate_shifted_placement_dataset.py`` (see that
module's docstring), rebuilt on ``experiment_variants.build_xy_planar_context``
so it matches the current task's contact mode and insertion range.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset
from proper_research.learning.experiment_variants import build_xy_planar_context
from proper_research.learning.sampling_xy import XYPlaneSamplingConfig, generate_xy_sample_configs
from proper_research.simulation.simulations.initial_conditions import make_initial_poses


def shifted_initial_poses(delta_m: np.ndarray) -> tuple:
    pivot_point, start_point, L0, dt = make_initial_poses()
    pivot_point = pivot_point.copy()
    start_point = start_point.copy()
    pivot_point[:3] += delta_m
    start_point[:3] += delta_m
    return pivot_point, start_point, L0, dt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--delta-x-m", type=float, default=0.0)
    parser.add_argument("--delta-y-m", type=float, default=0.03)
    parser.add_argument("--delta-z-m", type=float, default=0.0)
    parser.add_argument("--n-near-clusters", type=int, default=4)
    parser.add_argument("--cluster-walk-steps", type=int, default=40)
    parser.add_argument("--n-far-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    delta_m = np.array([args.delta_x_m, args.delta_y_m, args.delta_z_m])
    initial_poses = shifted_initial_poses(delta_m)

    exp_cfg, bundle, controller_pack, _out_root = build_xy_planar_context(
        plant_contact=False, initial_poses=initial_poses
    )
    model = controller_pack["plant_model_owned"]

    sampling_cfg = XYPlaneSamplingConfig(
        seed=args.seed, n_near_clusters=args.n_near_clusters,
        cluster_walk_steps=args.cluster_walk_steps, n_far_samples=args.n_far_samples,
    )
    samples, task_space_meta, ik_failures = generate_xy_sample_configs(
        controller_pack=controller_pack, model=model, cfg=sampling_cfg
    )
    print(f"[generate_xy_shifted_placement_dataset] delta_m={delta_m.tolist()}, "
          f"{len(samples)} samples queued ({len(ik_failures)} IK failures)")

    ledger_path = generate_dataset(samples, args.output_dir, controller_pack=controller_pack)
    dataset_path = finalize_dataset(ledger_path)
    (args.output_dir / "placement_delta_m.json").write_text(json.dumps(delta_m.tolist()))
    print(f"[generate_xy_shifted_placement_dataset] finalized dataset at {dataset_path}")


if __name__ == "__main__":
    main()
