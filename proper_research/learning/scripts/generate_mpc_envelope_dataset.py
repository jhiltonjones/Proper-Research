"""CLI: generate the MPC-envelope dataset (train+val) and an untouched test set.

Builds FOUR sample batches, each requiring its own correctly-contact-mode
context (``build_vessel_planning_context``, real digitized vessel lumen
when contact-aware):

  train_contact      -- real-trajectory anchors (runs 0,1) + expanded, contact=True
  train_nocontact    -- real-trajectory anchors (runs 3,4) + expanded, contact=False
  test_contact       -- real-trajectory anchors (run 2, held out) + a FRESH
                         expanded batch (distinct seed), contact=True
  test_nocontact     -- real-trajectory anchors (run 5, held out) + a FRESH
                         expanded batch (distinct seed), contact=False

The test batches are never touched by anything in this repo until
``evaluate_mpc_surrogate.py`` reads them for a final report -- no
hyperparameter, architecture, or feature-set decision may be made by
looking at them. FD-check coverage on the test batches is much higher
than train (see ``--test-fd-check-every``), per the task's explicit
instruction to expand finite-difference verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset, merge_datasets
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.learning.sampling_mpc import (
    MPCEnvelopeSamplingConfig,
    sample_expanded_envelope,
    sample_real_trajectory_anchors,
)
from proper_research.rig_calibration import BEAM_BASE_XYZ_M


def generate_batch(
    *,
    output_dir: Path,
    plant_contact: bool,
    lumen_file: str,
    insertion_max_m: float,
    run_indices: list[int],
    cfg: MPCEnvelopeSamplingConfig,
    fd_check_every: int,
    fd_check_cap: int,
    seed_offset: int,
    real_trajectories_path: Path | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg, bundle, controller_pack, _out_root, lumen_C, lumen_R, _prov = build_vessel_planning_context(
        lumen_file=lumen_file, insertion_max_m=insertion_max_m, plant_contact=plant_contact,
    )
    exclusion_point_r = BEAM_BASE_XYZ_M.copy()

    traj_samples, traj_rejected = sample_real_trajectory_anchors(
        controller_pack=controller_pack, cfg=cfg, run_indices=run_indices,
        contact_label=plant_contact, exclusion_point_r=exclusion_point_r,
        real_trajectories_path=real_trajectories_path,
    )
    exp_samples, exp_rejected = sample_expanded_envelope(
        controller_pack=controller_pack, cfg=cfg, exclusion_point_r=exclusion_point_r, seed_offset=seed_offset,
    )
    samples = traj_samples + exp_samples
    rejected = traj_rejected + exp_rejected
    print(
        f"[generate_mpc_envelope_dataset] {output_dir.name}: "
        f"{len(traj_samples)} real-trajectory + {len(exp_samples)} expanded = {len(samples)} samples "
        f"({len(rejected)} rejected by magnet-exclusion check)"
    )
    (output_dir / "rejected_samples.json").write_text(json.dumps(rejected, indent=2))

    ledger_path = generate_dataset(
        samples, output_dir, controller_pack=controller_pack,
        fd_check_every=fd_check_every, fd_check_cap=fd_check_cap,
    )
    return finalize_dataset(ledger_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-expanded-train", type=int, default=400)
    parser.add_argument("--n-expanded-test", type=int, default=150)
    parser.add_argument("--train-fd-check-every", type=int, default=15)
    parser.add_argument("--train-fd-check-cap", type=int, default=150)
    parser.add_argument("--test-fd-check-every", type=int, default=2)
    parser.add_argument("--test-fd-check-cap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--contact-modes", choices=["nocontact", "contact", "both"], default="nocontact",
        help="Contact-mode solves against the real (6-10mm radius) vessel lumen are "
        "~2.4x-50x slower and occasionally pathological (profiled 2026-12-03); default "
        "'nocontact' matches the user's explicit instruction to complete the no-contact "
        "free-space-equivalent path first, since contact geometry is significantly harder "
        "to learn. Pass 'contact' or 'both' to also generate the contact batches.",
    )
    parser.add_argument(
        "--real-trajectories-npz", type=Path, default=None,
        help="Override the real-trajectory anchor source (default: real_mpc_trajectories.npz, "
             "the original geometry's own logged runs). Pass a different geometry's npz "
             "(same schema: n_runs, {i}_name/q/L/contact) to generate a dataset for it instead.",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    train_cfg = MPCEnvelopeSamplingConfig(seed=args.seed, n_expanded_samples=args.n_expanded_train)
    test_cfg = MPCEnvelopeSamplingConfig(seed=args.seed + 500, n_expanded_samples=args.n_expanded_test)

    all_batches = {
        "contact": [
            ("train_contact", True, [0, 1], train_cfg, args.train_fd_check_every, args.train_fd_check_cap, 0),
            ("test_contact", True, [2], test_cfg, args.test_fd_check_every, args.test_fd_check_cap, 500),
        ],
        "nocontact": [
            ("train_nocontact", False, [3, 4], train_cfg, args.train_fd_check_every, args.train_fd_check_cap, 1),
            ("test_nocontact", False, [5], test_cfg, args.test_fd_check_every, args.test_fd_check_cap, 501),
        ],
    }
    if args.contact_modes == "both":
        batches = all_batches["contact"] + all_batches["nocontact"]
    else:
        batches = all_batches[args.contact_modes]

    paths = {}
    for name, contact, run_idx, cfg, fd_every, fd_cap, seed_off in batches:
        out = args.output_root / name
        path = generate_batch(
            output_dir=out, plant_contact=contact, lumen_file=args.lumen_file,
            insertion_max_m=args.insertion_max_m, run_indices=run_idx, cfg=cfg,
            fd_check_every=fd_every, fd_check_cap=fd_cap, seed_offset=seed_off,
            real_trajectories_path=args.real_trajectories_npz,
        )
        paths[name] = path
        print(f"[generate_mpc_envelope_dataset] {name} -> {path}")

    (args.output_root / "batch_paths.json").write_text(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))

    import shutil

    def _combine(sources: list[Path], out_name: str) -> Path:
        out_path = args.output_root / out_name
        if len(sources) > 1:
            return merge_datasets(sources, out_path)
        shutil.copy(sources[0], out_path)
        return out_path

    train_sources = [paths[n] for n in ("train_contact", "train_nocontact") if n in paths]
    test_sources = [paths[n] for n in ("test_contact", "test_nocontact") if n in paths]
    train_path = _combine(train_sources, "train.npz")
    test_path = _combine(test_sources, "test.npz")
    print(f"[generate_mpc_envelope_dataset] merged train -> {train_path}")
    print(f"[generate_mpc_envelope_dataset] merged test (UNTOUCHED until final eval) -> {test_path}")
    print("[generate_mpc_envelope_dataset] all batches complete")


if __name__ == "__main__":
    main()
