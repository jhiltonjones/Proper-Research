"""Full vessel-geometry representation for the geometry-conditioned
Jacobian model (2026-12-07, explicit user directive).

Audit (Phase 1 of that directive): does centreline + radius describe
ALL geometry the real contact implementation uses?

Read directly from `proper_research/simulation/magnetic_beam/contact.py`:
`LumenQuery(C, R)` takes an `(M, 3)` polyline `C` and an `(M,)` radius
array `R`; `contact_barrier_energy_and_force_fast` computes the signed
gap as `Rloc - delta - r_beam` where `delta` is the point-to-centreline
distance and `Rloc` is `R` LINEARLY INTERPOLATED along the active
segment -- i.e. the lumen's cross-section at every point is modeled as
a CIRCLE of radius `Rloc` centred on the centreline, isotropic in the
plane perpendicular to the local tangent. Independently confirmed from
the on-disk schema: every `vessel_lumen_robot_frame_*.json` file
(`build_vessel_planning_context`'s own input) stores exactly
`{"frame", "lumen_C_m", "lumen_R_m", "provenance"}` -- no eccentricity,
no cross-sectional shape parameter, nothing else geometric at all.

**Centreline + radius is therefore the COMPLETE geometric input this
simulator's contact model uses for the circular-lumen case it
implements -- confirmed by reading the force law itself, not assumed.**

**Explicit limitation, stated per the task's own instruction**: this
representation CANNOT describe an arbitrary non-circular cross-section
(elliptical, lobed, eccentric, or any lumen whose boundary depends on
the angle around the local tangent, not just distance from it). The
contact force law has no mechanism to depend on that angle at all --
`grad_phi`/`gap_arr` only ever see radial distance and interpolated
radius. If the real vessel is meaningfully non-circular, this geometry
encoder (and the underlying simulator itself) is a reduced model of it,
not a faithful one -- this is a property of the SIMULATOR
(`contact.py`), which this encoder deliberately mirrors exactly rather
than inventing extra shape information the simulator cannot use anyway.

Arc-length (`s`) and a valid-length mask are NOT things `contact.py`
itself needs (one `LumenQuery` is always built for one fixed-size
array), but are added here because a geometry ENCODER consuming
multiple different vessels needs (a) a position-along-vessel
coordinate distinct from raw `(x,y,z)` -- arc-length is frame-invariant
and monotonic, a natural ordering cue for a sequence encoder -- and
(b) a mask, since different generated geometries may have different
point counts / lengths and must be padded to a common size for batched
encoding.

Frame and scale: centreline points are rotated into the BEAM-BASE frame
(same convention as every other vector feature in `feature_schema.py`)
and kept in PHYSICAL METERS, divided only by a FIXED, documented
characteristic scale (not a per-dataset statistic) -- preserving
relative placement, bend direction, and radius variation exactly as
the simulator sees them; nothing is normalized away.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from proper_research.learning.feature_schema import BeamBaseFrame

POINT_FEATURE_DIM = 5  # [x_base_m, y_base_m, z_base_m, radius_m, arclength_m]
MAX_GEOMETRY_SEQ_LEN = 128  # pad/truncate target; generated geometries here use <=80 points

# Fixed, documented characteristic scales -- NOT fit to any dataset.
# Position: same 0.3m scale feature_schema.py already uses for every
# other beam-base-frame position feature (magnet_position_base_m, etc).
GEOMETRY_POSITION_SCALE_M = 0.3
# Radius: real digitized vessel radius range is 6.44-10.20mm; synthetic
# geometries used 6-10mm too. 1cm is a round scale of the right order.
GEOMETRY_RADIUS_SCALE_M = 0.01
# Arc-length: generated/real vessel lengths used in this project range
# ~0.12-0.2m (LumenConfig's own default length=0.12m; insertion_max_m up
# to 0.2m). 0.15m is a round scale of the right order.
GEOMETRY_ARCLENGTH_SCALE_M = 0.15


@dataclass
class VesselGeometryCache:
    """Padded, beam-base-frame, physically-scaled representation of one
    vessel, built ONCE per geometry and reused for every sample/query
    against it (see ``geometry_jacobian_model.py``'s cached-embedding
    path)."""

    points_padded: np.ndarray  # (MAX_GEOMETRY_SEQ_LEN, POINT_FEATURE_DIM), characteristic-scale-divided
    mask_padded: np.ndarray  # (MAX_GEOMETRY_SEQ_LEN,) bool
    n_valid: int
    geometry_hash: str  # sha256 of the RAW (unscaled, un-rotated) lumen_C_m/lumen_R_m arrays
    source_lumen_file: str


def geometry_provenance_hash(lumen_C_m: np.ndarray, lumen_R_m: np.ndarray) -> str:
    """A content hash of the RAW geometry (before any frame rotation or
    scaling), so two cache objects can be confirmed to come from the
    EXACT same vessel bytes, not just a same-named file that might have
    been regenerated differently."""
    h = hashlib.sha256()
    h.update(np.asarray(lumen_C_m, dtype=np.float64).tobytes())
    h.update(np.asarray(lumen_R_m, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def build_vessel_geometry_cache(
    lumen_C_r_m: np.ndarray, lumen_R_m: np.ndarray, base_frame: BeamBaseFrame, *, source_lumen_file: str = "",
) -> VesselGeometryCache:
    C_r = np.asarray(lumen_C_r_m, dtype=float)
    R = np.asarray(lumen_R_m, dtype=float).reshape(-1)
    n = C_r.shape[0]
    if n > MAX_GEOMETRY_SEQ_LEN:
        raise ValueError(
            f"geometry has {n} points, exceeds MAX_GEOMETRY_SEQ_LEN={MAX_GEOMETRY_SEQ_LEN}; "
            "raise the constant (and retrain any existing checkpoint) rather than silently truncating."
        )

    C_base = base_frame.points_to_base(C_r)
    seg_len = np.linalg.norm(np.diff(C_base, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_len)])

    points = np.zeros((MAX_GEOMETRY_SEQ_LEN, POINT_FEATURE_DIM), dtype=float)
    points[:n, 0:3] = C_base / GEOMETRY_POSITION_SCALE_M
    points[:n, 3] = R / GEOMETRY_RADIUS_SCALE_M
    points[:n, 4] = s / GEOMETRY_ARCLENGTH_SCALE_M

    mask = np.zeros(MAX_GEOMETRY_SEQ_LEN, dtype=bool)
    mask[:n] = True

    return VesselGeometryCache(
        points_padded=points, mask_padded=mask, n_valid=n,
        geometry_hash=geometry_provenance_hash(lumen_C_r_m, lumen_R_m),
        source_lumen_file=source_lumen_file,
    )


__all__ = [
    "POINT_FEATURE_DIM", "MAX_GEOMETRY_SEQ_LEN",
    "GEOMETRY_POSITION_SCALE_M", "GEOMETRY_RADIUS_SCALE_M", "GEOMETRY_ARCLENGTH_SCALE_M",
    "VesselGeometryCache", "geometry_provenance_hash", "build_vessel_geometry_cache",
]
