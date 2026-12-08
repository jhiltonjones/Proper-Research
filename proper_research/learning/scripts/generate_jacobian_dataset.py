"""CLI: generate a labeled Jacobian dataset with a stated, bounded compute budget.

Usage
-----
    python -m proper_research.learning.scripts.generate_jacobian_dataset \\
        --output-dir proper_research/learning/runs/dataset_v1 \\
        --n-near-clusters 10 --cluster-walk-steps 50 --n-far-samples 2000

Budget
------
Profiled on this machine (2026-12-03): forward solve ~0.07s, implicit-
Jacobian solve ~0.26s, FD chain-rule spot check +~0.37s. The default
sample counts below (500 "near" + 2000 "expanded" = 2500 samples, ~80 of
them FD-checked) are sized for a ~15 minute bounded run:
``2500 * 0.33s + 80 * 0.37s ~= 855s``. Re-run ``profile_solver`` and
rescale if this is run on different hardware or a different experiment
config (contact mode changes solver cost).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from proper_research.learning.dataset_generation import (
    finalize_dataset,
    generate_dataset,
    profile_solver,
)
from proper_research.learning.experiment_provenance import resolve_experiment
from proper_research.learning.sampling import SamplingConfig, generate_sample_configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-near-clusters", type=int, default=10)
    parser.add_argument("--cluster-walk-steps", type=int, default=50)
    parser.add_argument("--n-far-samples", type=int, default=2000)
    parser.add_argument("--near-joint-step-rad", type=float, default=0.02)
    parser.add_argument("--near-insertion-step-m", type=float, default=0.0005)
    parser.add_argument("--far-joint-delta-rad", type=float, default=0.35)
    parser.add_argument("--far-insertion-delta-m", type=float, default=0.01)
    parser.add_argument("--fd-check-every", type=int, default=20)
    parser.add_argument("--fd-check-cap", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plant-contact", action="store_true", default=True)
    parser.add_argument("--skip-profile", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_profile:
        profile = profile_solver(plant_contact=args.plant_contact)
        (args.output_dir / "solver_profile.json").write_text(json.dumps(profile, indent=2))
        print("[generate_jacobian_dataset] solver profile:", profile)

    provenance, exp_cfg, bundle, controller_pack = resolve_experiment(
        plant_contact=args.plant_contact
    )
    p0 = controller_pack["p0"]
    p_min = controller_pack["p_min"]
    p_max = controller_pack["p_max"]

    sampling_cfg = SamplingConfig(
        seed=args.seed,
        near_joint_step_rad=args.near_joint_step_rad,
        near_insertion_step_m=args.near_insertion_step_m,
        n_near_clusters=args.n_near_clusters,
        cluster_walk_steps=args.cluster_walk_steps,
        far_joint_delta_rad=args.far_joint_delta_rad,
        far_insertion_delta_m=args.far_insertion_delta_m,
        n_far_samples=args.n_far_samples,
    )
    samples = generate_sample_configs(p0, p_min, p_max, sampling_cfg)
    (args.output_dir / "sampling_config.json").write_text(
        json.dumps(sampling_cfg.__dict__, indent=2)
    )
    print(f"[generate_jacobian_dataset] {len(samples)} sampled configurations queued")

    ledger_path = generate_dataset(
        samples,
        args.output_dir,
        plant_contact=args.plant_contact,
        fd_check_every=args.fd_check_every,
        fd_check_cap=args.fd_check_cap,
    )
    print(f"[generate_jacobian_dataset] ledger written to {ledger_path}")

    dataset_path = finalize_dataset(ledger_path)
    print(f"[generate_jacobian_dataset] finalized dataset at {dataset_path}")


if __name__ == "__main__":
    main()
