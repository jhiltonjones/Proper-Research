"""Phase 5D revision -- a feasibility-gated wrapper for ANY raw
controller (the analytical teacher, a random baseline, etc.), so every
comparator in a closed-loop comparison is held to the identical
constraint-enforcement standard the planners already apply internally
(re-verify the proposed action against the real, independent
`FullHorizonConstraintChecker`; fall back to zero if it fails). Fixes
the Section 7 finding that the bare analytical teacher -- run
unwrapped -- applied real, substantive acceleration-limit violations
(not just a floating-point-boundary artifact) that no other controller
in that comparison was permitted to.
"""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase3a_sim.state import ActuatorLimits, DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker

Array = np.ndarray


def feasibility_gated_action(proposed_action: Array, checker: FullHorizonConstraintChecker, c_hist_real: list,
                              L_real: float, prev_action_real: Array, limits: ActuatorLimits = DEFAULT_LIMITS) -> tuple[Array, dict]:
    """Re-verifies ONE proposed action (reshaped to a length-1 candidate
    sequence) against the same independent checker every planner in
    this project already uses before acting on it, and the SAME
    fallback the planners use if it fails -- falls back to zero,
    not to a clipped/adjusted version of the proposed action, since
    clipping a candidate ad hoc has no feasibility guarantee of its
    own and would just move the problem rather than resolve it."""
    proposed = np.asarray(proposed_action, dtype=np.float32).reshape(7)
    feasible, margins = checker.check_single(c_hist_real, L_real, prev_action_real, proposed.reshape(1, 7), check_tcp=True)
    if feasible:
        return proposed, {"fallback_used": False, "fallback_reason": None, "proposed_action": proposed.tolist()}
    zero = np.zeros(7, dtype=np.float32)
    zero_feasible, _ = checker.check_single(c_hist_real, L_real, prev_action_real, zero.reshape(1, 7), check_tcp=True)
    return zero, {
        "fallback_used": True,
        "fallback_reason": "proposed_action_infeasible_used_verified_zero_hold" if zero_feasible else "infeasibility_termination",
        "proposed_action": proposed.tolist(), "rejection_reason": margins.get("reason"),
    }


__all__ = ["feasibility_gated_action"]
