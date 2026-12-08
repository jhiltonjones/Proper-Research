"""CLI: generate the no-contact, XY-constrained Jacobian dataset.

Supersedes ``generate_jacobian_dataset.py`` for the first RL task, per
explicit user requirements (see ``sampling_xy.py``'s module docstring):
no contact, insertion 25-80mm, magnet kept in a documented radius band
around the beam base, always on the beam's own side (never "behind" the
mount), height fixed (XY-only), with the magnet's spin about its own
mounting axis swept over the full range so the dataset covers both
strong (dipole-aligned) and weak (misaligned) attraction regimes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset
from proper_research.learning.experiment_variants import build_xy_planar_context
from proper_research.learning.sampling_xy import XYPlaneSamplingConfig, generate_xy_sample_configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--radius-min-m", type=float, default=0.21)
    parser.add_argument("--radius-max-m", type=float, default=0.35)
    parser.add_argument("--insertion-min-m", type=float, default=0.025)
    parser.add_argument("--insertion-max-m", type=float, default=0.08)
    parser.add_argument("--n-near-clusters", type=int, default=10)
    parser.add_argument("--cluster-walk-steps", type=int, default=50)
    parser.add_argument("--n-far-samples", type=int, default=2000)
    parser.add_argument("--fd-check-every", type=int, default=20)
    parser.add_argument("--fd-check-cap", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    exp_cfg, bundle, controller_pack, _out_root = build_xy_planar_context(
        plant_contact=False, insertion_min_m=args.insertion_min_m, insertion_max_m=args.insertion_max_m
    )
    model = controller_pack["plant_model_owned"]

    sampling_cfg = XYPlaneSamplingConfig(
        seed=args.seed,
        radius_min_m=args.radius_min_m,
        radius_max_m=args.radius_max_m,
        insertion_min_m=args.insertion_min_m,
        insertion_max_m=args.insertion_max_m,
        n_near_clusters=args.n_near_clusters,
        cluster_walk_steps=args.cluster_walk_steps,
        n_far_samples=args.n_far_samples,
    )
    samples, task_space_meta, ik_failures = generate_xy_sample_configs(
        controller_pack=controller_pack, model=model, cfg=sampling_cfg
    )
    print(
        f"[generate_xy_jacobian_dataset] {len(samples)} IK-feasible samples queued "
        f"({len(ik_failures)} IK failures logged)"
    )
    (args.output_dir / "sampling_config.json").write_text(json.dumps(sampling_cfg.__dict__, indent=2))
    (args.output_dir / "ik_failures.json").write_text(json.dumps(ik_failures, indent=2))
    (args.output_dir / "task_space_meta.json").write_text(json.dumps(task_space_meta))

    ledger_path = generate_dataset(
        samples,
        args.output_dir,
        controller_pack=controller_pack,
        fd_check_every=args.fd_check_every,
        fd_check_cap=args.fd_check_cap,
    )
    print(f"[generate_xy_jacobian_dataset] ledger written to {ledger_path}")

    dataset_path = finalize_dataset(ledger_path)
    print(f"[generate_xy_jacobian_dataset] finalized dataset at {dataset_path}")


if __name__ == "__main__":
    main()
