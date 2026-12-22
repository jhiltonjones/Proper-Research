# Phase 5D Section 9 — timing profile and focused tests

Script: `phase5d_structured_prediction/scripts/section9_timing_and_tests.py`
Data: `runs/phase5d_structured_prediction/section9_timing_and_tests.json`

## 9.1 Focused correctness checks

Three targeted checks on pieces every other section in this phase depended on, run once and
reported here rather than re-asserted silently throughout:

| Check | Result |
|---|---|
| `magnet_pose_base_from_state7` (FK-only helper) exactly matches `plant.solve()`'s own magnet pose/dipole direction for the same state7 | **PASS** (0.0mm position diff, ~2e-15 dipole-direction diff — floating-point noise floor) |
| `propagate_state7_sequence` exactly matches `FullHorizonConstraintChecker._propagate_one`'s own delay-bookkeeping recipe at every horizon stage | **PASS** (0.0 max diff) |
| The explicit objective module (`explicit_objective.py`) calls the real `compute_step_reward` object, not a reimplementation (checked by Python identity, `is`, not just matching behavior) | **PASS** |

## 9.2 Timing profile — decision latency vs. the real 0.1s deployed tick

| Controller | Mean decision latency | vs. `CONTROL_PERIOD_S=0.1s` |
|---|---|---|
| zero_hold | 2.9µs | trivial |
| frozen_tdmpc2 | 0.132s | **1.3x over budget** |
| analytical_teacher | 1.41s | 14x over budget |
| structured_planner_B | 4.57s | 46x over budget |
| structured_planner_A (Jacobian) | 5.07s | 51x over budget |

**None of the non-trivial controllers run in real time at their Section 7 configuration,
including the preserved frozen TD-MPC2 checkpoint's own existing planner** — this is not a
regression introduced by this phase; it reflects the planners' and CEM search's own cost at the
settings used, measured honestly rather than assumed. The structured/Jacobian planners are
substantially further from real-time than the frozen checkpoint, mainly because Section 7
already had to cut their CEM budget once (horizon 5→3, samples 16→8, iterations 2→1; §7.1) to
keep *this evaluation itself* bounded — the reported 4.6–5.1s is after that cut, not before it.
Any future work aiming at actual deployment would need either a much smaller candidate budget,
a faster per-candidate tip predictor, or both — this is named here as a concrete gap, not
glossed over.

## Task status

Task #204 complete. Proceeding to §10 (deliverables + decision manifest).
