"""Geometric constraint margins (2026-12-13 Phase 3A directive, steps 4
and 9), reusing the EXISTING production hard-limit VALUES from
``state.ActuatorLimits`` -- no new constraints invented.

Disclosed, bounded scope (honest, not silently omitted): this module
computes the joint/insertion state-box margin and the TCP/magnet
workspace-box margin (both directly backed by real deployed constants).
It does NOT compute a magnet-exclusion-radius margin or a magnet
Z-workspace margin -- those exist in the real controller
(``_magnet_excl_radius``, ``_magnet_ws_z_min`` in ``delay_aware_mpc.py``)
but are only activated by specific plan metadata the rectangle plan used
in this phase's initial integration does not set; wiring them up is left
for the next trajectory (e.g. a plan with substantial magnet-orientation
change) rather than approximated here.
"""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase3a_sim.state import ActuatorLimits

Array = np.ndarray


def joint_insertion_box_margin(state7_rad_m: Array, limits: ActuatorLimits) -> float:
    """Signed distance (rad or m, whichever is smaller) to the nearest
    joint/insertion state-box face; negative means outside the box."""
    q = np.asarray(state7_rad_m[:6], dtype=float)
    L = float(state7_rad_m[6])
    joint_margin = min(
        float(np.min(q - limits.joint_state_min_rad)),
        float(np.min(limits.joint_state_max_rad - q)),
    )
    insertion_margin = min(L - limits.insertion_min_m, limits.insertion_max_m - L)
    return min(joint_margin, insertion_margin)


def tcp_workspace_margin_m(magnet_pos_robot_frame_m: Array, limits: ActuatorLimits) -> float:
    """Signed distance (m) from the magnet/TCP position (ROBOT frame R,
    NOT beam-base) to the nearest workspace-box face; negative means
    outside the box."""
    p = np.asarray(magnet_pos_robot_frame_m, dtype=float).reshape(3)
    lo = np.asarray(limits.workspace_xyz_min_m, dtype=float)
    hi = np.asarray(limits.workspace_xyz_max_m, dtype=float)
    return float(min(np.min(p - lo), np.min(hi - p)))


def velocity_margin(u: Array, limits: ActuatorLimits) -> float:
    """Signed distance to the nearest velocity-limit face (negative means
    the RAW requested action -- before clipping -- already violates it)."""
    u = np.asarray(u, dtype=float).reshape(7)
    joint_margin = float(np.min(limits.joint_velocity_limit_rad_s - np.abs(u[:6])))
    insertion_margin = float(limits.insertion_rate_limit_m_s - abs(u[6]))
    return min(joint_margin, insertion_margin)


__all__ = ["joint_insertion_box_margin", "tcp_workspace_margin_m", "velocity_margin"]
