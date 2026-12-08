"""Bounded configuration-coverage data generation (2026-12-07, fifth
directive). Proposed budget (stated here, executed exactly, no more):

  - ONE new shared matched-config pool, drawn with a FRESH seed (100,
    never used before), ~80 requested draws from the same sampler/
    distribution as the original 28-config pool
    (`MPCEnvelopeSamplingConfig`/`sample_expanded_envelope`, unchanged).
    Split, by draw ORDER (deterministic, reproducible), into:
      * HELDOUT_CONFIGS: the first 24 accepted draws -- frozen here,
        NEVER added to any training pool at any stage.
      * STAGE1_CONFIGS: the next 24 -- added at stage 1.
      * STAGE2_CONFIGS: the next 24 -- added at stage 2.
    (if fewer than 72 are accepted after rejection, stages shrink
    proportionally and the actual counts are recorded, not padded.)
  - Solve ALL new configs against the 26 EXISTING geometries (the same
    ones `full_campaign/pooled.npz` already used) -- ~80 x 26 ~= 2080
    new solves.
  - 2 BRAND-NEW geometries (`build_fresh_interpolation_geometries`),
    genuinely untouched by anything in this project before today,
    solved against BOTH the original 28-config pool (regenerated
    deterministically with seed=0, matching the original campaign
    exactly) AND all new configs above -- ~(28+80) x 2 ~= 216 new
    solves.

Total proposed: ~2300 new nonlinear contact solves, ~20-40 minutes wall
time at this machine's observed ~0.1-1.2s/solve range (see
`benchmark_geometry_latency.py`'s `live_nonlinear_solve_s`). No existing
file under `full_campaign/` is read back or modified -- geometries are
REBUILT from the same deterministic config-construction functions
already used before (`geometry_campaign_configs.py`), so their lumen
JSON is byte-identical to what is already on disk, but written fresh
into this study's own directory, touching nothing in `full_campaign/`.

Resumable (`generate_dataset` skips already-done ledger indices), and
every failed/rejected sample is recorded, never silently dropped, same
discipline as `generate_full_geometry_contact_dataset.py`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset, merge_datasets
from proper_research.learning.sampling_mpc import MPCEnvelopeSamplingConfig, sample_expanded_envelope
from proper_research.learning.scripts.generate_full_geometry_contact_dataset import (
    _count_penetrating, _retag_trajectory_ids, _write_lumen_and_build_context,
)
from proper_research.learning.scripts.geometry_campaign_configs import (
    build_extrapolation_configs, build_fresh_interpolation_geometries, build_interpolation_domain_configs,
)
from proper_research.rig_calibration import BEAM_BASE_XYZ_M

NEW_CONFIG_SEED = 100
N_NEW_CONFIG_DRAWS = 80
N_HELDOUT = 24
N_STAGE1 = 24
N_STAGE2 = 24
ORIGINAL_CONFIG_SEED = 0
ORIGINAL_N_SHARED_CONFIGS = 30


def _solve_one_tag_batch(lumen_cfg, tag: str, samples: list, lumen_dir: Path, out_root: Path,
                          insertion_max_m: float, batch_name: str) -> dict:
    controller_pack, _ = _write_lumen_and_build_context(lumen_cfg, tag, lumen_dir, insertion_max_m)
    geom_dir = out_root / f"geom_{tag}__{batch_name}"
    t0 = time.time()
    ledger_path = generate_dataset(samples, geom_dir, controller_pack=controller_pack, fd_check_every=15, fd_check_cap=10)
    npz_path = finalize_dataset(ledger_path)
    _retag_trajectory_ids(npz_path, tag=tag)
    n_penetrating = _count_penetrating(npz_path)
    n_ok = sum(1 for line in ledger_path.read_text().splitlines() if line.strip() and json.loads(line).get("ok", False))
    elapsed = time.time() - t0
    print(f"[config_coverage_gen] {tag}/{batch_name}: {n_ok}/{len(samples)} ok, "
          f"{n_penetrating} penetrating-kept, {elapsed:.1f}s")
    return {"tag": tag, "batch": batch_name, "n_ok": n_ok, "n_requested": len(samples),
            "n_penetrating_kept": n_penetrating, "wall_s": elapsed, "npz_path": str(npz_path)}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    lumen_dir = args.output_root / "lumen_files"
    lumen_dir.mkdir(parents=True, exist_ok=True)

    existing_geometries = build_interpolation_domain_configs() + build_extrapolation_configs()
    fresh_geometries = build_fresh_interpolation_geometries()
    print(f"[config_coverage_gen] {len(existing_geometries)} existing geometries, "
          f"{len(fresh_geometries)} fresh geometries")

    # ---- Draw the NEW shared config pool (fresh seed, reference geometry = first existing one) ----
    t0 = time.time()
    ref_cfg, ref_tag = existing_geometries[0]
    ref_pack, _ = _write_lumen_and_build_context(ref_cfg, f"{ref_tag}__ref", lumen_dir, args.insertion_max_m)
    exclusion_point_r = BEAM_BASE_XYZ_M.copy()
    new_sampling_cfg = MPCEnvelopeSamplingConfig(seed=NEW_CONFIG_SEED, n_expanded_samples=N_NEW_CONFIG_DRAWS, insertion_max_m=args.insertion_max_m)
    new_samples, new_rejected = sample_expanded_envelope(
        controller_pack=ref_pack, cfg=new_sampling_cfg, exclusion_point_r=exclusion_point_r, seed_offset=NEW_CONFIG_SEED,
    )
    print(f"[config_coverage_gen] NEW config pool: {len(new_samples)} accepted "
          f"(requested {N_NEW_CONFIG_DRAWS}), {len(new_rejected)} rejected")
    n_heldout = min(N_HELDOUT, len(new_samples))
    n_stage1 = min(N_STAGE1, max(0, len(new_samples) - n_heldout))
    n_stage2 = min(N_STAGE2, max(0, len(new_samples) - n_heldout - n_stage1))
    heldout_configs = new_samples[:n_heldout]
    stage1_configs = new_samples[n_heldout:n_heldout + n_stage1]
    stage2_configs = new_samples[n_heldout + n_stage1:n_heldout + n_stage1 + n_stage2]
    print(f"[config_coverage_gen] split: heldout={len(heldout_configs)} stage1={len(stage1_configs)} stage2={len(stage2_configs)}")

    # ---- Regenerate the ORIGINAL 28-config pool deterministically (for the fresh geometries only) ----
    orig_sampling_cfg = MPCEnvelopeSamplingConfig(seed=ORIGINAL_CONFIG_SEED, n_expanded_samples=ORIGINAL_N_SHARED_CONFIGS, insertion_max_m=args.insertion_max_m)
    orig_samples, orig_rejected = sample_expanded_envelope(
        controller_pack=ref_pack, cfg=orig_sampling_cfg, exclusion_point_r=exclusion_point_r, seed_offset=ORIGINAL_CONFIG_SEED,
    )
    print(f"[config_coverage_gen] regenerated ORIGINAL config pool: {len(orig_samples)} accepted (should match full_campaign's 28)")

    (args.output_root / "config_pools.json").write_text(json.dumps({
        "new_config_seed": NEW_CONFIG_SEED, "n_new_accepted": len(new_samples), "n_new_rejected": len(new_rejected),
        "n_heldout": len(heldout_configs), "n_stage1": len(stage1_configs), "n_stage2": len(stage2_configs),
        "n_original_regenerated": len(orig_samples),
    }, indent=2))

    manifest: dict = {"existing_geometry_batches": [], "fresh_geometry_batches": []}

    # ---- Solve ALL new configs (heldout+stage1+stage2) against the 26 EXISTING geometries ----
    all_new_configs = heldout_configs + stage1_configs + stage2_configs
    npz_paths_existing_new = []
    for idx, (lumen_cfg, tag) in enumerate(existing_geometries):
        info = _solve_one_tag_batch(lumen_cfg, tag, all_new_configs, lumen_dir, args.output_root,
                                     args.insertion_max_m, "newconfigs")
        manifest["existing_geometry_batches"].append(info)
        npz_paths_existing_new.append(Path(info["npz_path"]))
        print(f"[config_coverage_gen] existing geometries: [{idx + 1}/{len(existing_geometries)}] done")
    pooled_existing_new = merge_datasets(npz_paths_existing_new, args.output_root / "pooled_existing_geoms_new_configs.npz")
    print(f"[config_coverage_gen] pooled (existing geoms x new configs) -> {pooled_existing_new}")

    # ---- Solve BOTH pools against the 2 FRESH geometries ----
    npz_paths_fresh = []
    for lumen_cfg, tag in fresh_geometries:
        info_orig = _solve_one_tag_batch(lumen_cfg, tag, orig_samples, lumen_dir, args.output_root,
                                          args.insertion_max_m, "origconfigs")
        info_new = _solve_one_tag_batch(lumen_cfg, tag, all_new_configs, lumen_dir, args.output_root,
                                         args.insertion_max_m, "newconfigs")
        manifest["fresh_geometry_batches"].extend([info_orig, info_new])
        npz_paths_fresh.extend([Path(info_orig["npz_path"]), Path(info_new["npz_path"])])
    pooled_fresh = merge_datasets(npz_paths_fresh, args.output_root / "pooled_fresh_geoms.npz")
    print(f"[config_coverage_gen] pooled (fresh geoms x orig+new configs) -> {pooled_fresh}")

    manifest["total_wall_s"] = time.time() - t0
    manifest["pooled_existing_geoms_new_configs"] = str(pooled_existing_new)
    manifest["pooled_fresh_geoms"] = str(pooled_fresh)
    (args.output_root / "config_coverage_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[config_coverage_gen] DONE total_wall_s={manifest['total_wall_s']:.1f}")


if __name__ == "__main__":
    main()
