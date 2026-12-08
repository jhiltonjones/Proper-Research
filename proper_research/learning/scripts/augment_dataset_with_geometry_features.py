"""CLI: augment an EXISTING Jacobian-learning npz with the new, solve-free
geometry descriptor features (``geom_nominal_clearance_m``,
``geom_local_radius_m`` -- see ``feature_schema.LumenGeometryCache``),
without touching the source file or re-running any beam solve.

Motivation (explicit user directive, 2026-12-07): fix the geometry-input
ambiguity documented in ``PROVENANCE_MANIFEST.md`` SS10.2 (the original
cheap input set cannot distinguish which vessel a sample came from) by
adding a cached, beam-base-frame centreline/radius descriptor -- but
"preserve existing datasets and checkpoints" and "identical data splits"
rule out regenerating any npz from scratch. This script instead:

1. Loads an existing dataset's ``X``/``J``/layout arrays unchanged.
2. Determines each sample's source geometry from its ``trajectory_id``
   (the ``synthbend{N}deg__...`` prefix ``generate_synthetic_bend_contact_
   dataset.py`` already writes) or a single ``--lumen-file`` override for
   single-geometry datasets whose trajectory_id carries no such prefix.
3. Builds ONE ``LumenGeometryCache`` per distinct geometry present (a
   one-time, solve-free frame rotation of that geometry's own centreline/
   radius arrays -- ``build_vessel_planning_context`` is called only to
   obtain those arrays and a ``BeamBaseFrame``, NOT to run any solve).
4. For every sample, reads its already-stored ``magnet_position_base_m``
   out of ``X`` (no solve -- it is already in the layout) and queries
   that sample's geometry cache against it.
5. Writes a NEW npz (``--output``, never the input path) with the two
   new columns appended to ``X`` and the layout arrays extended to
   match -- every other field (``J``, ``trajectory_id``, splits, etc.)
   copied through byte-for-byte.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import (
    BeamBaseFrame,
    LumenGeometryCache,
    _BEAM_AXIAL_AXIS_R,
)
from proper_research.planning.vessel_context import build_vessel_planning_context

REAL_VESSEL_LUMEN_FILE = "vessel_lumen_robot_frame_NEW_2026-11-24.json"


def _lumen_file_for_tag(tag: str) -> str:
    # tag like "synthbend15deg"
    return f"vessel_lumen_robot_frame_{tag}.json"


def _geometry_tag_for_trajectory_id(traj_id: str, default_lumen_file: str) -> str:
    return traj_id.split("__", 1)[0] if "__" in traj_id else "__default__"


def build_geometry_caches(
    tags: set[str], default_lumen_file: str, insertion_max_m: float
) -> dict[str, tuple[LumenGeometryCache, np.ndarray]]:
    caches: dict[str, tuple[LumenGeometryCache, np.ndarray]] = {}
    for tag in sorted(tags):
        lumen_file = default_lumen_file if tag == "__default__" else _lumen_file_for_tag(tag)
        _exp_cfg, _bundle, controller_pack, _out_root, lumen_C, lumen_R, _prov = (
            build_vessel_planning_context(
                lumen_file=lumen_file, insertion_max_m=insertion_max_m, plant_contact=True,
            )
        )
        model = controller_pack["plant_model_owned"]
        base_frame = BeamBaseFrame.from_model(model)
        axial_base = base_frame.vector_to_base(_BEAM_AXIAL_AXIS_R)
        caches[tag] = (
            LumenGeometryCache.from_robot_frame_arrays(lumen_C, lumen_R, base_frame),
            axial_base,
        )
        print(f"[augment_dataset_with_geometry_features] built geometry cache for "
              f"tag='{tag}' lumen_file='{lumen_file}' ({len(lumen_C)} centreline pts, "
              f"radius {lumen_R.min()*1000:.2f}-{lumen_R.max()*1000:.2f}mm)")
    return caches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--default-lumen-file", type=str, default=REAL_VESSEL_LUMEN_FILE,
        help="Lumen file for samples whose trajectory_id carries no "
             "'<tag>__...' geometry prefix (single-geometry datasets).",
    )
    parser.add_argument("--insertion-max-m", type=float, default=0.2)
    args = parser.parse_args()

    if args.output.resolve() == args.input.resolve():
        raise ValueError("--output must not overwrite --input; existing datasets are preserved.")

    d = dict(np.load(args.input, allow_pickle=True))
    layout_names = list(d["layout_names"])
    start, end = d["layout_start"], d["layout_end"]
    i_ins = layout_names.index("insertion_m")
    insertion_all = d["X"][:, start[i_ins]:end[i_ins]].reshape(-1)  # (n,), meters

    traj_ids = [str(t) for t in d["trajectory_id"]]
    tags = {
        _geometry_tag_for_trajectory_id(t, args.default_lumen_file) for t in traj_ids
    }
    caches = build_geometry_caches(tags, args.default_lumen_file, args.insertion_max_m)

    # Rigid-rod proxy point in the beam-base frame: insertion_m * axial_base
    # (see feature_schema.extract_features's own comment on why this, not
    # the magnet's FK position, is the physically meaningful query point --
    # zero beam solve, pure function of insertion_m and a fixed direction).
    n = len(insertion_all)
    clearance = np.empty(n, dtype=float)
    radius = np.empty(n, dtype=float)
    for i in range(n):
        tag = _geometry_tag_for_trajectory_id(traj_ids[i], args.default_lumen_file)
        cache, axial_base = caches[tag]
        rigid_rod_point_base = insertion_all[i] * axial_base
        clearance[i], radius[i] = cache.query(rigid_rod_point_base)

    new_cols = np.stack([clearance, radius], axis=1)
    d["X"] = np.concatenate([d["X"], new_cols], axis=1)
    old_offset = int(end[-1])
    d["layout_names"] = np.array(
        layout_names + ["geom_nominal_clearance_m", "geom_local_radius_m"], dtype=object
    )
    d["layout_start"] = np.concatenate([start, [old_offset, old_offset + 1]])
    d["layout_end"] = np.concatenate([end, [old_offset + 1, old_offset + 2]])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **d)
    print(f"[augment_dataset_with_geometry_features] wrote {args.output} "
          f"({n} samples, X now {d['X'].shape[1]} cols, +2 geometry cols). "
          f"Input {args.input} left untouched.")
    print(f"[augment_dataset_with_geometry_features] clearance range: "
          f"{clearance.min()*1000:.3f}mm to {clearance.max()*1000:.3f}mm")


if __name__ == "__main__":
    main()
