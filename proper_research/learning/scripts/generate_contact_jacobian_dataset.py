"""CLI: generate the contact-aware MPC-envelope dataset (train+val) and an
untouched test set, for the authoritative contact plan/geometry pair
documented in ``runs/contact_provenance_v1/PROVENANCE_MANIFEST.md``.

This is the contact-mode counterpart of ``generate_mpc_envelope_dataset.py``
(which this phase deliberately deferred the contact batches of -- see that
script's ``--contact-modes`` default and docstring). Reuses the exact same
sampling (``sampling_mpc.py``) and labeling (``dataset_generation.py``)
infrastructure, unmodified, with ONE additive change local to this script's
own model instance (never touching any shared default):

**Solver tolerance fix, found and verified by
``contact_warm_start_branch_test.py`` and a follow-up FD-validation
investigation (both documented in full in
``runs/contact_provenance_v1/PROVENANCE_MANIFEST.md`` SS4)**: at the
DEFAULT ``optimizer_gtol=1e-5``, the implicit-Jacobian label at a
trajectory-anchor sample warm-started from its true immediate
predecessor (as the real deployed MPC always does) could differ from a
cold-started solve of the SAME target by up to 36.6% relative Frobenius
error at this plan's deepest insertion node. Tightening ``gtol`` alone
to ``1e-9`` made that specific warm-start discrepancy vanish, but a
SEPARATE, more fundamental problem was then found: finite-difference
validation of the analytic Jacobian (``validate_chain_rule``) failed
catastrophically (relative error 90-110%, independent of FD step size)
at every sample with the beam within ~3mm of the wall, REGARDLESS of
warm start. Root cause, confirmed directly: this was never genuine
non-differentiability -- it was ``optimizer_ftol`` (default ``1e-8``, a
RELATIVE function-value stopping criterion for L-BFGS-B, a SEPARATE
knob from ``gtol``) triggering prematurely, because the contact
penalty's stiffness (k=1e8-1e10 against sub-mm gaps) inflates the
objective's magnitude near the wall, so a small RELATIVE function-value
change there still corresponds to a large ABSOLUTE position error.
Tightening ``optimizer_ftol`` to ``1e-16`` alongside ``gtol=1e-9``
(confirmed empirically across all 5 of this plan's depth-spanning test
nodes) collapses FD relative error to 0.01-2.5% -- a normal, trustworthy
level. The cost is real and NOT negligible this time: this fix makes the
solver run many more L-BFGS-B iterations near the wall (e.g. ~125 vs ~50
at ``L=77mm``), so both the base solve (0.6-5.3s depending on depth) and
especially each ``validate_chain_rule`` FD check (14 extra solves:
6.9-72.6s depending on depth) are substantially more expensive than the
earlier (WRONG) tight-gtol-only profiling assumed -- this script's
sample counts and FD-check budget below are sized for THIS corrected
cost, not the earlier estimate. All three overrides
(``optimizer_gtol=1e-9``, ``optimizer_ftol=1e-16``,
``optimizer_maxfun=200_000``, ``maxiter=300``) are a local override of
this script's own model instance (``controller_pack["plant_model_owned"].beam``),
never a change to ``config.py``'s shared default (which other,
unrelated callers -- including the production schedule-precomputation
path -- still use unchanged).

Produces the same four-batch structure as the no-contact script:

  train_contact -- real-trajectory anchors (vessel_contact_condition_A
                   runs 0,1 from real_mpc_trajectories.npz) + expanded
  test_contact  -- real-trajectory anchor (run 2, held out; a different
                   run than train, same plan/condition family) + a FRESH
                   expanded batch (distinct seed) -- untouched until
                   evaluate_contact_surrogate.py's final report
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from proper_research.learning.dataset_generation import finalize_dataset, generate_dataset, merge_datasets, profile_solver
from proper_research.learning.sampling_mpc import (
    MPCEnvelopeSamplingConfig,
    sample_expanded_envelope,
    sample_real_trajectory_anchors,
)
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.rig_calibration import BEAM_BASE_XYZ_M

CONTACT_SOLVER_GTOL = 1e-9  # see module docstring
CONTACT_SOLVER_FTOL = 1e-16  # see module docstring -- the critical fix, not gtol alone
CONTACT_SOLVER_MAXITER = 300


def generate_batch(
    *,
    output_dir: Path,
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
        lumen_file=lumen_file, insertion_max_m=insertion_max_m, plant_contact=True,
    )
    model = controller_pack["plant_model_owned"]
    model.beam = dataclasses.replace(
        model.beam, optimizer_gtol=CONTACT_SOLVER_GTOL, optimizer_ftol=CONTACT_SOLVER_FTOL,
        optimizer_maxfun=200_000, maxiter=CONTACT_SOLVER_MAXITER,
    )

    exclusion_point_r = BEAM_BASE_XYZ_M.copy()
    traj_samples, traj_rejected = sample_real_trajectory_anchors(
        controller_pack=controller_pack, cfg=cfg, run_indices=run_indices,
        contact_label=True, exclusion_point_r=exclusion_point_r,
        real_trajectories_path=real_trajectories_path,
    )
    exp_samples, exp_rejected = sample_expanded_envelope(
        controller_pack=controller_pack, cfg=cfg, exclusion_point_r=exclusion_point_r, seed_offset=seed_offset,
    )
    samples = traj_samples + exp_samples
    rejected = traj_rejected + exp_rejected
    print(
        f"[generate_contact_jacobian_dataset] {output_dir.name}: "
        f"{len(traj_samples)} real-trajectory + {len(exp_samples)} expanded = {len(samples)} samples "
        f"({len(rejected)} rejected by magnet-exclusion check)"
    )
    (output_dir / "rejected_samples.json").write_text(json.dumps(rejected, indent=2))

    ledger_path = generate_dataset(
        samples, output_dir, controller_pack=controller_pack,
        fd_check_every=fd_check_every, fd_check_cap=fd_check_cap,
    )
    npz_path = finalize_dataset(ledger_path)
    return _drop_penetrating_samples(npz_path)


def _drop_penetrating_samples(npz_path: Path) -> Path:
    """Defense in depth alongside the insertion-range fix above: drop any
    sample where contact_gap_min_m < 0 (the beam already penetrating the
    wall -- not a borderline-trust label, an invalid one; see
    PROVENANCE_MANIFEST.md SS5). Resaves npz_path in place."""
    d = dict(np.load(npz_path, allow_pickle=True))
    layout_names = list(d["layout_names"])
    i = layout_names.index("contact_gap_min_m")
    start, end = int(d["layout_start"][i]), int(d["layout_end"][i])
    gap_min = d["X"][:, start:end].reshape(-1)
    keep = gap_min >= 0.0
    n_dropped = int((~keep).sum())
    if n_dropped:
        print(f"[generate_contact_jacobian_dataset] dropping {n_dropped} penetrating (gap_min<0) samples from {npz_path}")
        per_sample_keys = ["X", "J", "trajectory_id", "region", "chain_rule_relative_error", "step_index", "contact_mode"]
        for k in per_sample_keys:
            d[k] = d[k][keep]
        np.savez(npz_path, **d)
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--lumen-file", default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.2, help="Matches the real deployed --insertion-max-mm 200.0 QP bound (see provenance manifest), not an independent choice.")
    parser.add_argument("--n-expanded-train", type=int, default=150)
    parser.add_argument("--n-expanded-test", type=int, default=60)
    parser.add_argument("--real-traj-stride", type=int, default=12)
    parser.add_argument("--train-fd-check-every", type=int, default=25)
    parser.add_argument("--train-fd-check-cap", type=int, default=15)
    parser.add_argument("--test-fd-check-every", type=int, default=12)
    parser.add_argument("--test-fd-check-cap", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile-only", action="store_true", help="Run profile_solver and exit, no dataset generation.")
    parser.add_argument(
        "--real-trajectories-npz", type=Path, default=None,
        help="Override the real-trajectory anchor source (default: real_mpc_trajectories.npz, "
             "the original geometry's own logged runs). Pass a different geometry's npz "
             "(same schema: n_runs, {i}_name/q/L/contact) to generate a dataset for it instead.",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.profile_only:
        timings = profile_solver(plant_contact=True)
        print(json.dumps(timings, indent=2))
        return

    # NOTE: deliberately NOT passing insertion_max_m=args.insertion_max_m
    # here. args.insertion_max_m=0.2 is the QP/context's hard SAFETY
    # bound (matches the real deployed --insertion-max-mm 200.0), not an
    # envelope to actually SAMPLE across -- this plan's own real
    # observed range is only 24.5-96.1mm (see PROVENANCE_MANIFEST.md
    # SS1's observed-ranges table). MPCEnvelopeSamplingConfig's own
    # default (insertion_max_m=0.13, "covers observed usage with margin,
    # short of the full (apparently never-exercised) 200mm bound" --
    # sampling_mpc.py's own module docstring) is exactly right here; an
    # earlier version of this script incorrectly reused the QP bound for
    # BOTH purposes, which generated "expanded" samples as deep as
    # 194mm -- genuinely outside this vessel's registered geometry, one
    # of them with the beam already penetrating the wall (gap_min<0) --
    # and those samples' FD-validated Jacobian labels were catastrophic
    # (100-1080% relative error), not a solver-tuning problem but a
    # sampling-scope bug. See PROVENANCE_MANIFEST.md SS5 for the numbers.
    train_cfg = MPCEnvelopeSamplingConfig(
        seed=args.seed, n_expanded_samples=args.n_expanded_train,
        real_traj_stride=args.real_traj_stride,
    )
    test_cfg = MPCEnvelopeSamplingConfig(
        seed=args.seed + 500, n_expanded_samples=args.n_expanded_test,
        real_traj_stride=args.real_traj_stride,
    )

    batches = [
        ("train_contact", [0, 1], train_cfg, args.train_fd_check_every, args.train_fd_check_cap, 0),
        ("test_contact", [2], test_cfg, args.test_fd_check_every, args.test_fd_check_cap, 500),
    ]

    paths = {}
    for name, run_idx, cfg, fd_every, fd_cap, seed_off in batches:
        out = args.output_root / name
        path = generate_batch(
            output_dir=out, lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m,
            run_indices=run_idx, cfg=cfg, fd_check_every=fd_every, fd_check_cap=fd_cap, seed_offset=seed_off,
            real_trajectories_path=args.real_trajectories_npz,
        )
        paths[name] = path
        print(f"[generate_contact_jacobian_dataset] {name} -> {path}")

    (args.output_root / "batch_paths.json").write_text(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))

    import shutil
    train_path = args.output_root / "train.npz"
    test_path = args.output_root / "test.npz"
    shutil.copy(paths["train_contact"], train_path)
    shutil.copy(paths["test_contact"], test_path)
    print(f"[generate_contact_jacobian_dataset] train -> {train_path}")
    print(f"[generate_contact_jacobian_dataset] test (UNTOUCHED until final eval) -> {test_path}")
    print("[generate_contact_jacobian_dataset] all batches complete")


if __name__ == "__main__":
    main()
