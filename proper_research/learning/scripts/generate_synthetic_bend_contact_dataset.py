"""CLI: generate a POOLED contact-Jacobian dataset across several
synthetic, parametric bend/radius/length vessel geometries (built by
``build_synthetic_bend_lumen.py``), instead of one single real digitized
vessel.

Motivation (explicit user request, 2026-12-05): a single real geometry's
contact severity is whatever it happens to be; this generates a SWEEP of
bend angles at a fixed radius/length (matching the real vessel's scale)
so the beam's stem contacts the wall with deliberately varying severity,
teaching the model actual contact MECHANICS rather than one fixed
operating point. Sanity-checked before running the full sweep: gap_min
at L=100mm is ~0.14mm at bend_angle=15deg vs ~0.07mm at 75deg -- a real,
monotonic severity gradient, not four near-identical geometries.

No real logged MPC run exists for these synthetic geometries (they were
never deployed), so this uses ONLY ``sample_expanded_envelope`` (IID
random joint/insertion configs within the real excursion range) --
``sample_real_trajectory_anchors`` is not applicable here and is not
called. This is a real, explicit scope difference from
``generate_contact_jacobian_dataset.py`` (the real-geometry script, which
anchors on real logged trajectories AND samples the expanded envelope),
not an oversight.

Applies the SAME contact-solver-tolerance fix documented in
``runs/contact_provenance_v1/PROVENANCE_MANIFEST.md`` SS4
(``optimizer_gtol=1e-9``, ``optimizer_ftol=1e-16`` -- found there to fix
FD-validation failures near contact, and ALSO found during this
synthetic-geometry work to fix a warm-start-sequential FD-validation
failure in supposedly-easy, non-contact configurations too; see this
dataset's own FD-check numbers for confirmation it is applied
proactively here, not discovered painfully again).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset, merge_datasets
from proper_research.learning.sampling_mpc import MPCEnvelopeSamplingConfig, sample_expanded_envelope
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.rig_calibration import BEAM_BASE_XYZ_M

CONTACT_SOLVER_GTOL = 1e-9
CONTACT_SOLVER_FTOL = 1e-16
CONTACT_SOLVER_MAXITER = 300

DEFAULT_BEND_ANGLES_DEG = (15.0, 35.0, 55.0, 75.0)


def _lumen_file_for(bend_angle_deg: float) -> str:
    return f"vessel_lumen_robot_frame_synthbend{int(bend_angle_deg)}deg.json"


def _retag_trajectory_ids(npz_path: Path, tag: str) -> None:
    """Prefix every sample's trajectory_id with ``tag`` (the geometry it
    came from) so a POOLED/merged dataset can still be stratified by
    source geometry downstream -- resaves npz_path in place."""
    d = dict(np.load(npz_path, allow_pickle=True))
    d["trajectory_id"] = np.array([f"{tag}__{t}" for t in d["trajectory_id"]], dtype=object)
    np.savez(npz_path, **d)


def _drop_penetrating_samples(npz_path: Path) -> None:
    d = dict(np.load(npz_path, allow_pickle=True))
    layout_names = list(d["layout_names"])
    i = layout_names.index("contact_gap_min_m")
    start, end = int(d["layout_start"][i]), int(d["layout_end"][i])
    gap_min = d["X"][:, start:end].reshape(-1)
    keep = gap_min >= 0.0
    n_dropped = int((~keep).sum())
    if n_dropped:
        print(f"[generate_synthetic_bend_contact_dataset] dropping {n_dropped} penetrating (gap_min<0) samples from {npz_path}")
        per_sample_keys = ["X", "J", "trajectory_id", "region", "chain_rule_relative_error", "step_index", "contact_mode"]
        for k in per_sample_keys:
            d[k] = d[k][keep]
        np.savez(npz_path, **d)


def generate_one_geometry(
    *,
    output_dir: Path,
    bend_angle_deg: float,
    insertion_max_m: float,
    n_expanded: int,
    fd_check_every: int,
    fd_check_cap: int,
    seed: int,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    lumen_file = _lumen_file_for(bend_angle_deg)
    exp_cfg, bundle, controller_pack, _out_root, lumen_C, lumen_R, _prov = build_vessel_planning_context(
        lumen_file=lumen_file, insertion_max_m=insertion_max_m, plant_contact=True,
    )
    model = controller_pack["plant_model_owned"]
    model.beam = dataclasses.replace(
        model.beam, optimizer_gtol=CONTACT_SOLVER_GTOL, optimizer_ftol=CONTACT_SOLVER_FTOL,
        optimizer_maxfun=200_000, maxiter=CONTACT_SOLVER_MAXITER,
    )

    cfg = MPCEnvelopeSamplingConfig(seed=seed, n_expanded_samples=n_expanded, insertion_max_m=insertion_max_m)
    exclusion_point_r = BEAM_BASE_XYZ_M.copy()
    samples, rejected = sample_expanded_envelope(
        controller_pack=controller_pack, cfg=cfg, exclusion_point_r=exclusion_point_r, seed_offset=seed,
    )
    print(
        f"[generate_synthetic_bend_contact_dataset] bend={bend_angle_deg}deg {output_dir.name}: "
        f"{len(samples)} expanded samples ({len(rejected)} rejected by magnet-exclusion check)"
    )
    (output_dir / "rejected_samples.json").write_text(json.dumps(rejected, indent=2))

    ledger_path = generate_dataset(
        samples, output_dir, controller_pack=controller_pack,
        fd_check_every=fd_check_every, fd_check_cap=fd_check_cap,
    )
    npz_path = finalize_dataset(ledger_path)
    _retag_trajectory_ids(npz_path, tag=f"synthbend{int(bend_angle_deg)}deg")
    _drop_penetrating_samples(npz_path)
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bend-angles-deg", type=float, nargs="+", default=list(DEFAULT_BEND_ANGLES_DEG))
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-expanded-train", type=int, default=120)
    parser.add_argument("--n-expanded-test", type=int, default=50)
    parser.add_argument("--train-fd-check-every", type=int, default=20)
    parser.add_argument("--train-fd-check-cap", type=int, default=15)
    parser.add_argument("--test-fd-check-every", type=int, default=10)
    parser.add_argument("--test-fd-check-cap", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    train_paths, test_paths = [], []
    for i, ang in enumerate(args.bend_angles_deg):
        train_paths.append(generate_one_geometry(
            output_dir=args.output_root / f"train_synthbend{int(ang)}deg",
            bend_angle_deg=ang, insertion_max_m=args.insertion_max_m,
            n_expanded=args.n_expanded_train, fd_check_every=args.train_fd_check_every,
            fd_check_cap=args.train_fd_check_cap, seed=args.seed + i,
        ))
        test_paths.append(generate_one_geometry(
            output_dir=args.output_root / f"test_synthbend{int(ang)}deg",
            bend_angle_deg=ang, insertion_max_m=args.insertion_max_m,
            n_expanded=args.n_expanded_test, fd_check_every=args.test_fd_check_every,
            fd_check_cap=args.test_fd_check_cap, seed=args.seed + 500 + i,
        ))

    train_path = merge_datasets(train_paths, args.output_root / "train.npz")
    test_path = merge_datasets(test_paths, args.output_root / "test.npz")
    print(f"[generate_synthetic_bend_contact_dataset] pooled train ({len(args.bend_angles_deg)} geometries) -> {train_path}")
    print(f"[generate_synthetic_bend_contact_dataset] pooled test (UNTOUCHED until final eval) -> {test_path}")


if __name__ == "__main__":
    main()
