"""CLI: generate the full-geometry-conditioned contact-Jacobian dataset
(2026-12-07 directive, Phase 3): matched ``(q, insertion)`` configurations
solved against MANY vessel geometries spanning bend angle, bend
direction, bend location, vessel radius, and multi-bend structure (see
``geometry_campaign_configs.py``), rather than ``generate_synthetic_bend_
contact_dataset.py``'s single-axis bend-angle-only sweep.

Matched configs: ONE shared ``(q, insertion)`` sample list is drawn ONCE
(from the FIRST geometry's controller_pack -- the robot's own joint
limits/seed pose ``p0``/``p_min``/``p_max`` and the magnet-exclusion
rejection check do not depend on the lumen geometry at all, only on the
robot kinematics, so this is valid), then solved against EVERY geometry
in the sweep -- this is what makes "does the Jacobian change with
geometry at the SAME configuration" a directly answerable question
later, not something inferred indirectly.

Failed solves and rejected (magnet-exclusion) samples are NEVER silently
dropped: every ``dataset.jsonl`` ledger line is kept (``ok: false`` +
``failure_reason`` for failures), and this script additionally writes
``campaign_manifest.json`` with per-geometry solve/failure/penetration
counts. Unlike ``generate_synthetic_bend_contact_dataset.py``, this
script does NOT call a ``_drop_penetrating_samples`` step -- penetrating
(``gap_min < 0``) samples are KEPT in the dataset and their count is
reported explicitly, per the task's "do not silently discard difficult
samples" instruction.

Resumable: ``generate_dataset`` already skips ledger indices already
present (see ``dataset_generation._load_done_indices``), so re-running
this script with the same output root continues rather than restarts.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset, merge_datasets
from proper_research.learning.sampling_mpc import MPCEnvelopeSamplingConfig, sample_expanded_envelope
from proper_research.learning.scripts.build_general_synthetic_lumen import build_general_synthetic_lumen
from proper_research.learning.scripts.geometry_campaign_configs import (
    build_extrapolation_configs,
    build_interpolation_domain_configs,
    build_pilot_configs,
)
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.rig_calibration import BEAM_BASE_XYZ_M

CONTACT_SOLVER_GTOL = 1e-9
CONTACT_SOLVER_FTOL = 1e-16
CONTACT_SOLVER_MAXITER = 300


def _retag_trajectory_ids(npz_path: Path, tag: str) -> None:
    d = dict(np.load(npz_path, allow_pickle=True))
    d["trajectory_id"] = np.array([f"{tag}__{t}" for t in d["trajectory_id"]], dtype=object)
    np.savez(npz_path, **d)


def _count_penetrating(npz_path: Path) -> int:
    d = np.load(npz_path, allow_pickle=True)
    layout_names = list(d["layout_names"])
    if "contact_gap_min_m" not in layout_names:
        return 0
    i = layout_names.index("contact_gap_min_m")
    start, end = int(d["layout_start"][i]), int(d["layout_end"][i])
    gap_min = d["X"][:, start:end].reshape(-1)
    return int((gap_min < 0.0).sum())


def _write_lumen_and_build_context(lumen_cfg, tag: str, lumen_dir: Path, insertion_max_m: float):
    lumen_dict = build_general_synthetic_lumen(lumen_cfg, tag=tag)
    lumen_path = lumen_dir / f"vessel_lumen_robot_frame_{tag}.json"
    lumen_path.write_text(json.dumps(lumen_dict, indent=2))
    exp_cfg, bundle, controller_pack, out_root, lumen_C, lumen_R, prov = build_vessel_planning_context(
        lumen_file=str(lumen_path), insertion_max_m=insertion_max_m, plant_contact=True,
    )
    model = controller_pack["plant_model_owned"]
    model.beam = dataclasses.replace(
        model.beam, optimizer_gtol=CONTACT_SOLVER_GTOL, optimizer_ftol=CONTACT_SOLVER_FTOL,
        optimizer_maxfun=200_000, maxiter=CONTACT_SOLVER_MAXITER,
    )
    return controller_pack, lumen_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="use the small 4-geometry pilot set instead of the full sweep")
    parser.add_argument("--include-extrapolation", action="store_true")
    parser.add_argument("--n-shared-configs", type=int, default=30)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--fd-check-every", type=int, default=15)
    parser.add_argument("--fd-check-cap", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    lumen_dir = args.output_root / "lumen_files"
    lumen_dir.mkdir(parents=True, exist_ok=True)

    geometries = build_pilot_configs() if args.pilot else build_interpolation_domain_configs()
    if args.include_extrapolation:
        geometries = geometries + build_extrapolation_configs()

    print(f"[generate_full_geometry_contact_dataset] {len(geometries)} geometries, "
          f"{args.n_shared_configs} shared matched configs each "
          f"({len(geometries) * args.n_shared_configs} total planned solves)")

    t0 = time.time()
    first_cfg, first_tag = geometries[0]
    first_pack, _ = _write_lumen_and_build_context(first_cfg, first_tag, lumen_dir, args.insertion_max_m)
    exclusion_point_r = BEAM_BASE_XYZ_M.copy()
    sampling_cfg = MPCEnvelopeSamplingConfig(seed=args.seed, n_expanded_samples=args.n_shared_configs, insertion_max_m=args.insertion_max_m)
    shared_samples, rejected = sample_expanded_envelope(
        controller_pack=first_pack, cfg=sampling_cfg, exclusion_point_r=exclusion_point_r, seed_offset=args.seed,
    )
    print(f"[generate_full_geometry_contact_dataset] shared matched-config sample set: "
          f"{len(shared_samples)} accepted, {len(rejected)} rejected (magnet exclusion)")
    (args.output_root / "shared_samples_rejected.json").write_text(json.dumps(rejected, indent=2))

    manifest: dict = {"geometries": [], "shared_n_configs": len(shared_samples), "n_rejected_shared": len(rejected)}
    npz_paths = []
    for idx, (lumen_cfg, tag) in enumerate(geometries):
        geom_dir = args.output_root / f"geom_{tag}"
        t_geom0 = time.time()
        if idx == 0:
            controller_pack = first_pack
        else:
            controller_pack, _ = _write_lumen_and_build_context(lumen_cfg, tag, lumen_dir, args.insertion_max_m)
        ledger_path = generate_dataset(
            shared_samples, geom_dir, controller_pack=controller_pack,
            fd_check_every=args.fd_check_every, fd_check_cap=args.fd_check_cap,
        )
        npz_path = finalize_dataset(ledger_path)
        _retag_trajectory_ids(npz_path, tag=tag)
        n_penetrating = _count_penetrating(npz_path)

        n_ok = sum(1 for line in ledger_path.read_text().splitlines() if line.strip() and json.loads(line).get("ok", False))
        n_failed = len(shared_samples) - n_ok
        failure_reasons = {}
        if n_failed:
            for line in ledger_path.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not rec.get("ok", False):
                    failure_reasons[rec.get("failure_reason", "unknown")] = failure_reasons.get(rec.get("failure_reason", "unknown"), 0) + 1

        geom_elapsed = time.time() - t_geom0
        manifest["geometries"].append({
            "tag": tag, "n_bends": len(lumen_cfg.bends), "radius_m": lumen_cfg.radius,
            "n_ok": n_ok, "n_failed": n_failed, "n_penetrating_kept": n_penetrating,
            "failure_reasons": failure_reasons, "wall_s": geom_elapsed, "npz_path": str(npz_path),
        })
        npz_paths.append(npz_path)
        print(f"[generate_full_geometry_contact_dataset] [{idx + 1}/{len(geometries)}] {tag}: "
              f"{n_ok} ok, {n_failed} failed, {n_penetrating} penetrating-kept, {geom_elapsed:.1f}s")

    merged_path = merge_datasets(npz_paths, args.output_root / "pooled.npz")
    manifest["pooled_path"] = str(merged_path)
    manifest["total_wall_s"] = time.time() - t0
    (args.output_root / "campaign_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[generate_full_geometry_contact_dataset] DONE: pooled -> {merged_path}, "
          f"total wall {manifest['total_wall_s']:.1f}s, manifest -> campaign_manifest.json")


if __name__ == "__main__":
    main()
