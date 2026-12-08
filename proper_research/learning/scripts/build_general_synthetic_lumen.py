"""Generalized synthetic-vessel-lumen builder (2026-12-07, explicit user
directive, Phase 3 of the full-geometry-conditioned learning study):
unlike ``build_synthetic_bend_lumen.py`` (bend ANGLE only, one bend,
fixed axis/radius), this exposes the FULL parameter space
``lumen_geometry.LumenConfig`` already supports -- multiple bends (each
with its own angle/location/axis, i.e. direction), and an optional
radius taper (``radius_profile``) -- without writing any new centreline
math: ``make_lumen_centerline_multi_turning``/``build_lumen_geometry``
already implement all of this; this module is a thin JSON-schema
wrapper + provenance recorder around it, matching
``build_synthetic_bend_lumen.py``'s own output schema (``frame``,
``lumen_C_m``, ``lumen_R_m``, ``provenance``) so the existing pipeline
(``build_vessel_planning_context`` etc.) needs zero changes to consume
it.

Same fixed beam-base pivot/tangent convention as every other synthetic
lumen in this project, so the beam still inserts straight along its
real stem before any bend takes over.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from proper_research.simulation.magnetic_beam.lumen_geometry import (
    LumenBend,
    LumenConfig,
    build_lumen_geometry,
)

PIVOT_XYZ_R_M = np.array([0.670575, -0.719727, -0.039627])
BEAM_AXIAL_AXIS_R = np.array([-1.0, 0.0, 0.0])
IDENTITY_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0])  # R0=I => t0 = -x, matching BEAM_AXIAL_AXIS_R


def build_general_synthetic_lumen(lumen_cfg: LumenConfig, *, tag: str) -> dict:
    lumen_cfg.validate()
    lumen_C, lumen_R, _lumen_path, _s_path = build_lumen_geometry(
        p0_ur_lumen=PIVOT_XYZ_R_M, q0_ur_lumen=IDENTITY_QUAT_WXYZ, lumen_cfg=lumen_cfg,
    )
    return {
        "frame": "R",
        "lumen_C_m": lumen_C.tolist(),
        "lumen_R_m": lumen_R.tolist(),
        "provenance": {
            "synthetic": True,
            "generator": "build_general_synthetic_lumen.py",
            "tag": tag,
            "lumen_config": {
                "length": lumen_cfg.length, "n_pts": lumen_cfg.n_pts, "n_ref_pts": lumen_cfg.n_ref_pts,
                "radius": lumen_cfg.radius,
                "bends": [asdict(b) for b in lumen_cfg.bends],
                "radius_profile": list(lumen_cfg.radius_profile),
            },
            "beam_axial_axis_R": BEAM_AXIAL_AXIS_R.tolist(),
            "pivot_xyz_R_m": PIVOT_XYZ_R_M.tolist(),
            "note": "Not a real digitized vessel -- general parametric bend-direction/"
                    "location/radius/multi-bend synthetic lumen (Phase 3, 2026-12-07 "
                    "directive), generalizing build_synthetic_bend_lumen.py's "
                    "single-bend-angle-only sweep.",
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", type=Path, required=True,
                         help="JSON file: {length, n_pts, n_ref_pts, radius, "
                              "bends: [{bend_angle_deg, bend_start_m, bend_end_m, bend_axis}], "
                              "radius_profile: [[s_m, r_m], ...]}")
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    spec = json.loads(args.config_json.read_text())
    bends = tuple(
        LumenBend(
            bend_angle_rad=float(np.deg2rad(b["bend_angle_deg"])),
            bend_start=float(b["bend_start_m"]), bend_end=float(b["bend_end_m"]),
            bend_axis=tuple(b.get("bend_axis", (0.0, 0.0, 1.0))),
        )
        for b in spec.get("bends", [])
    )
    cfg = LumenConfig(
        length=float(spec.get("length", 0.13)), n_pts=int(spec.get("n_pts", 160)),
        n_ref_pts=int(spec.get("n_ref_pts", 80)), radius=float(spec.get("radius", 0.008)),
        bends=bends, radius_profile=tuple(tuple(p) for p in spec.get("radius_profile", [])),
    )
    d = build_general_synthetic_lumen(cfg, tag=args.tag)
    args.output.write_text(json.dumps(d, indent=2))
    print(f"[build_general_synthetic_lumen] wrote {args.output} (tag={args.tag}, "
          f"{len(cfg.bends)} bend(s), radius_profile={'yes' if cfg.radius_profile else 'no'})")


if __name__ == "__main__":
    main()
