"""Generalize layer1_magnet_xy_constraint.py (X-floor + Y-ceiling, an
allowed-region corner-cut) to a full FOUR-SIDED allowed-region box: the
magnet's (x, y) must stay within [x_min_m, x_max_m] x [y_min_m, y_max_m]
for the whole Layer-1 solve. Needed for the 2026-12-16 "extended2" vessel
build, whose keep-in box was taught as 4 physical corners (not just one
restricted corner like the flower-15mm build), so both a floor AND a
ceiling are required on each axis.

Same injection mechanism as layer1_magnet_y_constraint.py /
layer1_magnet_xy_constraint.py: a monkeypatched subclass of
oic._CompositeExclusionConstraint that appends whichever of the four
extra sub-constraints (x-floor, x-ceiling, y-floor, y-ceiling) were
configured for this solve, restored immediately after the `with` block.
The shared production file is never edited. Classes are duplicated
(not imported) from the sibling modules to keep each file independently
usable, matching their own stated convention.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any

import numpy as np

import proper_research.planning.offline_inverse_configuration_head_exclusion as oic

Array = np.ndarray


class _MagnetXFloorConstraint:
    """g(state) = (x - x_floor_m) / scale   >= 0  (x >= x_floor_m)."""

    def __init__(self, *, provider: Any, x_floor_m: float, scale_m: float = 0.05):
        self.provider = provider
        self.x_floor_m = float(x_floor_m)
        self.scale_m = float(scale_m)
        if self.scale_m <= 0.0 or not math.isfinite(self.scale_m):
            raise ValueError("scale_m must be finite and positive.")

    def value(self, state: Any) -> float:
        x = self.provider.position(state)[0]
        return float((x - self.x_floor_m) / self.scale_m)

    def jacobian(self, state: Any) -> Array:
        J = self.provider.position_jacobian(state)
        gradient = np.asarray(J[0, :], dtype=float) / self.scale_m
        if gradient.shape != (7,) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Magnet X-floor constraint Jacobian is invalid.")
        return gradient

    def physical_metrics(self, state: Any) -> tuple[float, float, bool]:
        x = float(self.provider.position(state)[0])
        margin = x - self.x_floor_m
        return x, margin, bool(margin >= -1.0e-6)


class _MagnetXCeilingConstraint:
    """g(state) = (x_ceiling_m - x) / scale   >= 0  (x <= x_ceiling_m)."""

    def __init__(self, *, provider: Any, x_ceiling_m: float, scale_m: float = 0.05):
        self.provider = provider
        self.x_ceiling_m = float(x_ceiling_m)
        self.scale_m = float(scale_m)
        if self.scale_m <= 0.0 or not math.isfinite(self.scale_m):
            raise ValueError("scale_m must be finite and positive.")

    def value(self, state: Any) -> float:
        x = self.provider.position(state)[0]
        return float((self.x_ceiling_m - x) / self.scale_m)

    def jacobian(self, state: Any) -> Array:
        J = self.provider.position_jacobian(state)
        gradient = -np.asarray(J[0, :], dtype=float) / self.scale_m
        if gradient.shape != (7,) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Magnet X-ceiling constraint Jacobian is invalid.")
        return gradient

    def physical_metrics(self, state: Any) -> tuple[float, float, bool]:
        x = float(self.provider.position(state)[0])
        margin = self.x_ceiling_m - x
        return x, margin, bool(margin >= -1.0e-6)


class _MagnetYFloorConstraint:
    """g(state) = (y - y_floor_m) / scale   >= 0  (y >= y_floor_m)."""

    def __init__(self, *, provider: Any, y_floor_m: float, scale_m: float = 0.05):
        self.provider = provider
        self.y_floor_m = float(y_floor_m)
        self.scale_m = float(scale_m)
        if self.scale_m <= 0.0 or not math.isfinite(self.scale_m):
            raise ValueError("scale_m must be finite and positive.")

    def value(self, state: Any) -> float:
        y = self.provider.position(state)[1]
        return float((y - self.y_floor_m) / self.scale_m)

    def jacobian(self, state: Any) -> Array:
        J = self.provider.position_jacobian(state)
        gradient = np.asarray(J[1, :], dtype=float) / self.scale_m
        if gradient.shape != (7,) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Magnet Y-floor constraint Jacobian is invalid.")
        return gradient

    def physical_metrics(self, state: Any) -> tuple[float, float, bool]:
        y = float(self.provider.position(state)[1])
        margin = y - self.y_floor_m
        return y, margin, bool(margin >= -1.0e-6)


class _MagnetYCeilingConstraint:
    """g(state) = (y_ceiling_m - y) / scale   >= 0  (y <= y_ceiling_m).
    Duplicated (not imported) from layer1_magnet_y_constraint.py, same
    convention as layer1_magnet_xy_constraint.py's own copy."""

    def __init__(self, *, provider: Any, y_ceiling_m: float, scale_m: float = 0.05):
        self.provider = provider
        self.y_ceiling_m = float(y_ceiling_m)
        self.scale_m = float(scale_m)
        if self.scale_m <= 0.0 or not math.isfinite(self.scale_m):
            raise ValueError("scale_m must be finite and positive.")

    def value(self, state: Any) -> float:
        y = self.provider.position(state)[1]
        return float((self.y_ceiling_m - y) / self.scale_m)

    def jacobian(self, state: Any) -> Array:
        J = self.provider.position_jacobian(state)
        gradient = -np.asarray(J[1, :], dtype=float) / self.scale_m
        if gradient.shape != (7,) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Magnet Y-ceiling constraint Jacobian is invalid.")
        return gradient

    def physical_metrics(self, state: Any) -> tuple[float, float, bool]:
        y = float(self.provider.position(state)[1])
        margin = self.y_ceiling_m - y
        return y, margin, bool(margin >= -1.0e-6)


class _CompositeExclusionConstraintWithXYBox(oic._CompositeExclusionConstraint):
    """Drop-in replacement for oic._CompositeExclusionConstraint: identical
    four-kwarg signature, plus whichever of the four extra sub-constraints
    (x-floor, x-ceiling, y-floor, y-ceiling) were set by
    `magnet_xy_box_constrained_solve` for the duration of one solve call,
    plus an optional ABSOLUTE z-floor (distinct from the base class's own
    z_floor, which is relative to the solve's own starting Z via
    config.enforce_magnet_z_no_decrease -- this one is a fixed world value,
    e.g. "stay above 83.4mm while inside this XY box", added 2026-12-16 for
    the "extended2" vessel's fly-over-then-descend magnet strategy: the box
    itself already restricts the magnet to this XY region for the whole
    solve, so an absolute floor active for the WHOLE solve is equivalent to
    "floor applies within the box's footprint" -- no separate outside-box
    floor is needed here since the box was extended to cover the vessel's
    full XY extent (see build script's own box-coverage check)."""

    _x_floor_singleton: _MagnetXFloorConstraint | None = None
    _x_ceiling_singleton: _MagnetXCeilingConstraint | None = None
    _y_floor_singleton: _MagnetYFloorConstraint | None = None
    _y_ceiling_singleton: _MagnetYCeilingConstraint | None = None
    _absolute_z_floor_singleton: Any | None = None

    def __init__(self, *, lumen=None, z_floor=None, z_ceiling=None, base=None):
        super().__init__(lumen=lumen, z_floor=z_floor, z_ceiling=z_ceiling, base=base)
        if self._x_floor_singleton is not None:
            self._subs.append(self._x_floor_singleton)
        if self._x_ceiling_singleton is not None:
            self._subs.append(self._x_ceiling_singleton)
        if self._y_floor_singleton is not None:
            self._subs.append(self._y_floor_singleton)
        if self._y_ceiling_singleton is not None:
            self._subs.append(self._y_ceiling_singleton)
        if self._absolute_z_floor_singleton is not None:
            self._subs.append(self._absolute_z_floor_singleton)

    # 2026-12-16 fix: the base class's physical_metrics (offline_inverse_
    # configuration_head_exclusion.py's _CompositeExclusionConstraint,
    # left untouched per this file's own "shared production file is never
    # edited" convention) only ever reports self._lumen's own satisfied
    # flag -- hardcoding True whenever there is no lumen sub-constraint,
    # and otherwise still ignoring z_floor/z_ceiling/base entirely. Every
    # OTHER sub-constraint (z_floor, z_ceiling, base, and this file's own
    # x/y floor/ceiling + absolute z-floor) DOES feed into the real SLSQP
    # inequality constraints via value()/jacobian(), so the optimizer
    # genuinely gets pushed toward satisfying them -- but SLSQP's
    # numerical convergence is not exact, especially against the
    # ill-conditioned (rank-5-of-6) Jacobian this vessel's region
    # produces, so residual violations were silently never caught by
    # node.feasible. Found via the 2026-12-16 Phase A build
    # (node11->node43, extended2 vessel): all_nodes_feasible=True while a
    # post-hoc recompute found 138/240 checkpointed nodes actually
    # violating the box/Z-floor. Fix: aggregate EVERY active sub's own
    # physical_metrics()'s satisfied flag with AND (not just lumen's), and
    # report whichever sub has the worst (most negative) margin for
    # diagnostics, so a node violating ONLY the box/Z constraints is no
    # longer reported feasible.
    def physical_metrics(self, state: Any):
        if not self._subs:
            return (float("nan"), float("nan"), -1, True)
        worst_margin = float("inf")
        worst_distance = float("nan")
        worst_segment = -1
        all_satisfied = True
        for sub in self._subs:
            metrics = sub.physical_metrics(state)
            if len(metrics) == 4:
                distance, margin, segment, satisfied = metrics
            else:
                distance, margin, satisfied = metrics
                segment = -1
            all_satisfied = all_satisfied and bool(satisfied)
            if float(margin) < worst_margin:
                worst_margin = float(margin)
                worst_distance = float(distance)
                worst_segment = int(segment)
        return (worst_distance, worst_margin, worst_segment, all_satisfied)


@contextmanager
def magnet_xy_box_constrained_solve(*, adapter: Any, state_min: Array, state_max: Array,
                                     config: Any, x_min_m: float | None = None,
                                     x_max_m: float | None = None,
                                     y_min_m: float | None = None,
                                     y_max_m: float | None = None,
                                     absolute_z_floor_m: float | None = None):
    """Context manager: inside the `with` block, the magnet's (x, y) is
    kept within whichever of [x_min_m, x_max_m] x [y_min_m, y_max_m] bounds
    are given (any subset -- pass only the ones you need), composed
    alongside whatever z-floor/base-exclusion/lumen-exclusion
    sub-constraints `config` already configures (none of those are
    touched or replaced).

    ``absolute_z_floor_m``: optional additional FIXED (not start-relative)
    world-Z floor the magnet must stay above for the whole solve -- reuses
    oic._MagnetZFloorConstraint directly (same class the base composite
    constraint's own z_floor uses), just with an absolute value instead of
    the base class's z0-relative one. Both can be active simultaneously
    without conflict (the stricter one simply dominates)."""
    if all(v is None for v in (x_min_m, x_max_m, y_min_m, y_max_m, absolute_z_floor_m)):
        raise ValueError("at least one of x_min_m, x_max_m, y_min_m, y_max_m, "
                          "absolute_z_floor_m must be provided.")
    provider = oic._MagnetPositionProvider(
        adapter=adapter, state_min=state_min, state_max=state_max, config=config,
    )
    x_floor = x_ceiling = y_floor = y_ceiling = abs_z_floor = None
    if x_min_m is not None:
        x_floor = _MagnetXFloorConstraint(provider=provider, x_floor_m=x_min_m)
        _CompositeExclusionConstraintWithXYBox._x_floor_singleton = x_floor
    if x_max_m is not None:
        x_ceiling = _MagnetXCeilingConstraint(provider=provider, x_ceiling_m=x_max_m)
        _CompositeExclusionConstraintWithXYBox._x_ceiling_singleton = x_ceiling
    if y_min_m is not None:
        y_floor = _MagnetYFloorConstraint(provider=provider, y_floor_m=y_min_m)
        _CompositeExclusionConstraintWithXYBox._y_floor_singleton = y_floor
    if y_max_m is not None:
        y_ceiling = _MagnetYCeilingConstraint(provider=provider, y_ceiling_m=y_max_m)
        _CompositeExclusionConstraintWithXYBox._y_ceiling_singleton = y_ceiling
    if absolute_z_floor_m is not None:
        abs_z_floor = oic._MagnetZFloorConstraint(provider=provider, z_floor_m=absolute_z_floor_m)
        _CompositeExclusionConstraintWithXYBox._absolute_z_floor_singleton = abs_z_floor

    original = oic._CompositeExclusionConstraint
    oic._CompositeExclusionConstraint = _CompositeExclusionConstraintWithXYBox
    try:
        yield (x_floor, x_ceiling, y_floor, y_ceiling, abs_z_floor)
    finally:
        oic._CompositeExclusionConstraint = original
        _CompositeExclusionConstraintWithXYBox._x_floor_singleton = None
        _CompositeExclusionConstraintWithXYBox._x_ceiling_singleton = None
        _CompositeExclusionConstraintWithXYBox._y_floor_singleton = None
        _CompositeExclusionConstraintWithXYBox._y_ceiling_singleton = None
        _CompositeExclusionConstraintWithXYBox._absolute_z_floor_singleton = None
