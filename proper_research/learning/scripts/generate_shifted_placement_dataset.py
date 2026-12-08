"""CLI: generate a small dataset at a GENUINELY different beam-base placement.

For ``coordinate_tests.test_distinct_beam_base_placement_requires_new_data``.
Shifts the calibrated pivot/start pose translation by a documented offset
(default +30mm in robot-base Y) -- keeping the SAME relative magnet/beam-
base geometry, but a different absolute mounting point in robot-base
coordinates, which forces the robot into a different absolute joint
configuration (different manipulability/singularity structure) to reach
it. This is deliberately NOT a coordinate relabeling (see
``coordinate_tests.py``'s module docstring for why that distinction
matters): a model trained only on the primary placement's data is not
expected to transfer here just because its features are beam-base-
relative.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset
from proper_research.learning.experiment_provenance import resolve_experiment
from proper_research.learning.sampling import SamplingConfig, generate_sample_configs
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

    provenance, exp_cfg, bundle, controller_pack = resolve_experiment(
        initial_poses=initial_poses
    )
    p0 = controller_pack["p0"]
    p_min = controller_pack["p_min"]
    p_max = controller_pack["p_max"]

    sampling_cfg = SamplingConfig(
        seed=args.seed,
        n_near_clusters=args.n_near_clusters,
        cluster_walk_steps=args.cluster_walk_steps,
        n_far_samples=args.n_far_samples,
    )
    samples = generate_sample_configs(p0, p_min, p_max, sampling_cfg)
    print(f"[generate_shifted_placement_dataset] delta_m={delta_m.tolist()}, {len(samples)} samples queued")

    ledger_path = generate_dataset(
        samples, args.output_dir, initial_poses=initial_poses
    )
    dataset_path = finalize_dataset(ledger_path)
    (args.output_dir / "placement_delta_m.json").write_text(json.dumps(delta_m.tolist()))
    print(f"[generate_shifted_placement_dataset] finalized dataset at {dataset_path}")


if __name__ == "__main__":
    main()
