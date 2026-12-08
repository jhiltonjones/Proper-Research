"""Bounded, documented sweep of ``LumenConfig``s for the full-geometry-
conditioned learning study (2026-12-07 directive, Phase 3). Not random:
a small stratified grid over bend angle, bend DIRECTION, bend LOCATION,
vessel RADIUS, and multi-bend structure, plus two deliberately
out-of-range EXTRAPOLATION geometries held out of every training grid.

**Bend-direction scope finding (caught empirically, not assumed)**: an
earlier draft of this sweep used a literal second 3D bend axis
(``(0,1,0)``) for "direction" variation. That bends the tangent out of
the robot's XY plane, so the resulting centreline's Z coordinate drifts
away from the fixed beam-base pivot height -- and
``build_vessel_planning_context`` correctly REFUSED it, via its
existing 2026-10-03 stale-lumen-Z safety guard (built for a different
bug -- a pre-recalibration digitized file -- but equally correct here,
since this pipeline's contact model, calibration, and every REAL
digitized vessel file all assume a Z-constant, planar vessel). Rotating
the fixed initial tangent ``(-1,0,0)`` about the X axis does nothing
(a vector parallel to its own rotation axis is unchanged by Rodrigues'
formula regardless of angle), so the ONLY bend axis that keeps this
pipeline's planarity invariant AND actually moves the tangent is the Z
axis -- meaning "bend direction" in this verified, valid domain reduces
to the SIGN of a Z-axis bend angle (turning left vs turning right in
the plane), not an arbitrary 3D direction. This sweep uses exactly that
(explicit, not a workaround): true out-of-plane bend direction remains
UNSUPPORTED by this pipeline and is not claimed here.

Sizing is a conscious, bounded choice, not a default: this grid is small
enough to solve a few hundred matched configurations against in a
genuinely bounded wall-clock run, while still spanning every
IN-PIPELINE-VALID axis the directive names (angle, left/right direction,
location, radius, multi-bend), plus 2 extrapolation geometries
evaluated only, never trained on.
"""
from __future__ import annotations

import numpy as np

from proper_research.simulation.magnetic_beam.lumen_geometry import LumenBend, LumenConfig

RADII_M = (0.006, 0.008, 0.010)
Z_AXIS = (0.0, 0.0, 1.0)  # the only axis that keeps this pipeline's planarity invariant
EARLY = (0.02, 0.06)
MID = (0.045, 0.085)
LATE = (0.07, 0.11)


def _deg(d: float) -> float:
    return float(np.deg2rad(d))


def _single_bend(angle_deg: float, start_end, radius_m: float, tag: str) -> tuple[LumenConfig, str]:
    """``angle_deg`` sign IS the bend direction (left turn vs right turn), see module docstring."""
    start, end = start_end
    cfg = LumenConfig(
        length=0.13, n_pts=160, n_ref_pts=80, radius=radius_m,
        bends=(LumenBend(bend_angle_rad=_deg(angle_deg), bend_start=start, bend_end=end, bend_axis=Z_AXIS),),
    )
    return cfg, tag


def build_pilot_configs() -> list[tuple[LumenConfig, str]]:
    """4 geometries, spanning angle AND direction, for a fast
    pre-campaign sanity check (convergence/runtime/differentiation)."""
    return [
        _single_bend(25.0, MID, 0.008, "mg_a25_L_mid_r8"),
        _single_bend(65.0, MID, 0.008, "mg_a65_L_mid_r8"),
        _single_bend(-45.0, MID, 0.008, "mg_a45_R_mid_r8"),
        _single_bend(45.0, MID, 0.006, "mg_a45_L_mid_r6"),
    ]


def build_interpolation_domain_configs() -> list[tuple[LumenConfig, str]]:
    cfgs: list[tuple[LumenConfig, str]] = []
    for angle in (25.0, 45.0, 65.0):
        for sign, dir_name in ((1.0, "L"), (-1.0, "R")):
            for radius in RADII_M:
                r_tag = f"r{int(radius * 1000)}"
                cfgs.append(_single_bend(sign * angle, MID, radius, f"mg_a{int(angle)}_{dir_name}_mid_{r_tag}"))
    # location-only sweep at a fixed angle/direction/radius
    for loc_name, loc in (("early", EARLY), ("late", LATE)):
        cfgs.append(_single_bend(45.0, loc, 0.008, f"mg_a45_L_{loc_name}_r8"))

    # multi-bend (S-shape / C-shape) geometries, both legs in-plane (Z axis)
    def _multi(bends, tag):
        return LumenConfig(length=0.13, n_pts=160, n_ref_pts=80, radius=0.008, bends=bends), tag

    cfgs.append(_multi(
        (LumenBend(_deg(45.0), 0.02, 0.055, Z_AXIS), LumenBend(_deg(-45.0), 0.075, 0.11, Z_AXIS)), "mg_s_45_m45",
    ))
    cfgs.append(_multi(
        (LumenBend(_deg(65.0), 0.02, 0.055, Z_AXIS), LumenBend(_deg(-45.0), 0.075, 0.11, Z_AXIS)), "mg_s_65_m45",
    ))
    cfgs.append(_multi(
        (LumenBend(_deg(30.0), 0.02, 0.05, Z_AXIS), LumenBend(_deg(30.0), 0.07, 0.10, Z_AXIS)), "mg_c_30_30",
    ))
    cfgs.append(_multi(
        (LumenBend(_deg(50.0), 0.02, 0.05, Z_AXIS), LumenBend(_deg(-60.0), 0.07, 0.10, Z_AXIS)), "mg_s_50_m60",
    ))
    return cfgs


def build_fresh_interpolation_geometries() -> list[tuple[LumenConfig, str]]:
    """2 geometries for the configuration-coverage study (2026-12-07,
    fifth directive): genuinely NEW points strictly INSIDE the existing
    training grid's domain (angle in [25,65]deg, radius in [6,10]mm) --
    angle=35/55deg (never 25/45/65), radius=9/7mm (never 6/8/10) -- never
    touched by any training, selection, or exploratory analysis before
    this study, unlike the `mg_extrap_*` geometries (deliberately
    OUTSIDE the domain) or every other geometry in this module (all
    already inspected in aggregate at least once). Distinct from
    extrapolation: this tests INTERPOLATION within an already-learned
    domain, on a truly fresh geometry."""
    return [
        _single_bend(35.0, MID, 0.009, "mg_fresh_a35_L_mid_r9"),
        _single_bend(-55.0, MID, 0.007, "mg_fresh_a55_R_mid_r7"),
    ]


def build_extrapolation_configs() -> list[tuple[LumenConfig, str]]:
    """Deliberately OUTSIDE every axis range used above: a bend angle
    well beyond the 25-65deg training grid, and a genuine 3-bend
    geometry (training grid uses only 1 or 2 bends). Evaluated only --
    never included in any train/val split."""
    return [
        _single_bend(85.0, MID, 0.008, "mg_extrap_a85_L"),
        (
            LumenConfig(
                length=0.13, n_pts=160, n_ref_pts=80, radius=0.007,
                bends=(
                    LumenBend(_deg(35.0), 0.015, 0.04, Z_AXIS),
                    LumenBend(_deg(-40.0), 0.05, 0.075, Z_AXIS),
                    LumenBend(_deg(25.0), 0.085, 0.11, Z_AXIS),
                ),
            ),
            "mg_extrap_triplebend",
        ),
    ]


__all__ = [
    "build_pilot_configs", "build_interpolation_domain_configs", "build_extrapolation_configs",
    "build_fresh_interpolation_geometries",
]
