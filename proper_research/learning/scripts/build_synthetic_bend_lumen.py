"""CLI: build a synthetic, parametric vessel-lumen JSON (same schema as the
real digitized ``vessel_lumen_robot_frame_*.json`` files: ``frame``,
``lumen_C_m``, ``lumen_R_m``, ``provenance``) directly from a
(bend_angle, radius, length) triple, using the existing generic
``LumenBend``/``make_lumen_centerline_turning`` machinery
(``proper_research/simulation/magnetic_beam/lumen_geometry.py``) instead
of a real digitized boundary.

Centreline starts AT the same beam-base pivot used by every real vessel
geometry in this project (``[0.670575, -0.719727, -0.039627]``, robot
frame), with initial tangent ``[-1, 0, 0]`` -- matching the real lumen
files' own recorded ``beam_axial_axis_R``, so the beam inserts straight
along this lumen's "stem" exactly as it does for the real digitized ones,
before the bend (``bend_start``..``bend_end``) curves the path away. The
curve lives in the robot XY plane (z held at the pivot's own z, matching
every real lumen file, which are also planar).

This lets the existing pipeline (``build_vessel_planning_context``,
``generate_contact_jacobian_dataset.py``, etc.) consume a synthetic
geometry with ZERO changes -- it only ever reads ``lumen_file``'s JSON,
never cares whether the points came from a digitized boundary or this
generator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proper_research.simulation.magnetic_beam.lumen_geometry import (
    LumenBend,
    make_lumen_centerline_turning,
)

PIVOT_XYZ_R_M = np.array([0.670575, -0.719727, -0.039627])
BEAM_AXIAL_AXIS_R = np.array([-1.0, 0.0, 0.0])


def build_synthetic_bend_lumen(
    *,
    bend_angle_deg: float,
    radius_m: float,
    length_m: float,
    bend_start_m: float,
    bend_end_m: float,
    n_pts: int = 60,
    bend_axis: tuple = (0.0, 0.0, 1.0),
) -> dict:
    C = make_lumen_centerline_turning(
        PIVOT_XYZ_R_M, BEAM_AXIAL_AXIS_R,
        length=length_m, n_pts=n_pts, bend_axis=bend_axis,
        bend_angle=np.deg2rad(bend_angle_deg), bend_start=bend_start_m, bend_end=bend_end_m,
    )
    return {
        "frame": "R",
        "lumen_C_m": C.tolist(),
        "lumen_R_m": [float(radius_m)] * n_pts,
        "provenance": {
            "synthetic": True,
            "generator": "build_synthetic_bend_lumen.py",
            "bend_angle_deg": float(bend_angle_deg),
            "radius_m": float(radius_m),
            "length_m": float(length_m),
            "bend_start_m": float(bend_start_m),
            "bend_end_m": float(bend_end_m),
            "bend_axis": list(bend_axis),
            "n_pts": int(n_pts),
            "beam_axial_axis_R": BEAM_AXIAL_AXIS_R.tolist(),
            "pivot_xyz_R_m": PIVOT_XYZ_R_M.tolist(),
            "note": "Not a real digitized vessel -- a parametric bend/radius/"
                     "length synthetic lumen, built to test contact-Jacobian "
                     "generalization across contact severity rather than a "
                     "single fixed real geometry.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bend-angle-deg", type=float, required=True)
    parser.add_argument("--radius-m", type=float, default=0.008)
    parser.add_argument("--length-m", type=float, default=0.13)
    parser.add_argument("--bend-start-m", type=float, default=0.03)
    parser.add_argument("--bend-end-m", type=float, default=0.07)
    parser.add_argument("--n-pts", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    d = build_synthetic_bend_lumen(
        bend_angle_deg=args.bend_angle_deg, radius_m=args.radius_m, length_m=args.length_m,
        bend_start_m=args.bend_start_m, bend_end_m=args.bend_end_m, n_pts=args.n_pts,
    )
    args.output.write_text(json.dumps(d, indent=2))
    print(f"[build_synthetic_bend_lumen] wrote {args.output} "
          f"(bend_angle_deg={args.bend_angle_deg}, radius_m={args.radius_m}, length_m={args.length_m})")


if __name__ == "__main__":
    main()
