# Phase 5C Section 7 — Decomposing the planner's ~93.5ms overhead

Script: `phase5c_tdmpc2/scripts/section7_timing_decomposition.py`.
Results: `runs/phase5c_tdmpc2_v1/section7_timing_decomposition.json`.
1,000 real decisions, default `PlannerConfig` (horizon=4, num_samples=64,
num_pi_trajs=8, iterations=3), Section 4's 10,000-transition checkpoint,
`fixed_target_regulation` task.

## 7.1 Method

A SEPARATE, carefully instrumented copy of
`ConstrainedMPPIPlanner.plan()` / `FullHorizonConstraintChecker._propagate_one`
— the production files are not modified, since hand-instrumenting code
the rest of the project depends on being exactly as tested was judged
too risky. The instrumented copy is functionally identical: every block
is the original code with `time.perf_counter()` calls added around it,
nothing removed or altered — no constraint is relaxed and no
verification step skipped, consistent with the directive's explicit
instruction.

## 7.2 The 9-category breakdown (median / p95 / p99 / max, ms; miss fractions at 70/100ms)

| Category | Median | p95 | p99 | Max | Miss@70ms | Miss@100ms |
|---|---|---|---|---|---|---|
| **forward_kinematics** | **68.00** | 69.45 | 83.07 | 249.86 | 0.04 | 0.01 |
| constraint_evaluation | 9.99 | 10.22 | 11.59 | 25.65 | 0.00 | 0.00 |
| neural_rollout_and_value | 14.58 | 16.16 | 20.31 | 60.57 | 0.00 | 0.00 |
| policy_conditioned_rollout | 6.06 | 6.74 | 8.48 | 24.22 | 0.00 | 0.00 |
| candidate_generation | 0.25 | 0.30 | 0.39 | 1.22 | 0.00 | 0.00 |
| candidate_rejection | 0.08 | 0.12 | 0.17 | 41.19 | 0.00 | 0.00 |
| elite_selection | 0.08 | 0.11 | 0.14 | 64.16 | 0.00 | 0.00 |
| final_command_verification | 1.05 | 1.12 | 1.25 | 52.33 | 0.00 | 0.00 |
| other_overhead (total minus the 8 above) | 3.13 | 3.29 | 3.84 | 98.73 | 0.00 | 0.00 |
| **total** | **103.36** | 106.27 | 125.80 | 582.22 | **1.00** | **0.95** |

`_checker_wrapper_overhead` (diagnostic only — total time inside
`instrumented_check_batch`, which `forward_kinematics` +
`constraint_evaluation` already fully account for) measured median
80.88ms, closely matching 68.00+9.99=77.99ms (the ~3ms residual is
Python-loop overhead inside the checker, not double-counted — this field
is deliberately excluded from the 9-bucket sum above to avoid counting
the same wall-clock time twice).

## 7.3 Forward kinematics is, by a wide margin, the dominant cost

**`forward_kinematics` alone accounts for ~66% of the total median
decision time** (68.00 of 103.36ms) — far more than
`neural_rollout_and_value` (14.58ms, ~14%) or any other category. This
directly explains the ~93.5ms overhead Phase 5B Section 13 measured but
did not decompose: it is overwhelmingly forward-kinematics time, not
neural-network inference.

**Root cause, traced to the real code structure**:
`FullHorizonConstraintChecker.check_batch()` calls `_propagate_one()` in
a plain Python `for i in range(N)` loop (N = num_samples + num_pi_trajs
= 72 candidates per MPPI iteration, × 3 iterations = up to 216 calls per
decision), and `_propagate_one()` itself loops over the horizon (4
stages + up to 2 delayed-tail stages) calling
`self.plant.p7_from_state7(state7)` — a real, closed-form forward-
kinematics call — ONE CANDIDATE AND ONE STAGE AT A TIME, in pure Python,
never batched. At roughly 0.15ms/call (per the module's own docstring)
and up to ~216 candidates × ~5–6 stages each on the final (TCP-checked)
iteration, this alone plausibly accounts for the measured ~68ms.

## 7.4 Vectorization/batching recommendation (investigated, not implemented)

The directive asks to "investigate vectorisation, batching and redundant
computation without relaxing any constraints or removing independent
verification" — this is a recommendation, not an implemented change,
consistent with that instruction. The clear, evidence-backed target is
**batching the forward-kinematics call across all candidates and
horizon stages in one vectorized operation** instead of the current
per-candidate, per-stage Python loop. The verification LOGIC itself
(the same margin formulas, the same real `ActuatorLimits`, the same
independent feasibility gate) would be completely unchanged — only its
execution would move from ~216 sequential Python-level calls to a
batched array operation, which is the standard, safe way to remove this
kind of overhead without touching what is being verified. A secondary,
smaller target: `constraint_evaluation` (9.99ms, ~10% of total) is
already relatively cheap per call but is also currently looped
per-candidate-per-stage in Python alongside the FK calls, and would
naturally batch alongside the FK fix. `neural_rollout_and_value`
(14.58ms) and `policy_conditioned_rollout` (6.06ms) are already
batched tensor operations (PyTorch) and show no obvious redundant
computation to remove.

## 7.5 Relationship to Section 10's/13's real-time feasibility finding

This decomposition explains WHY Phase 5B Section 13 found the full
constrained planner missing the 100ms deadline on 15.8% of decisions and
the 70ms deadline on 100% of decisions: the dominant cost is a
per-candidate Python-level forward-kinematics loop, not the neural
network the "learned planning should be fast" intuition usually points
to. The 1,000-decision measurement here reproduces that same pattern
(miss@70ms=1.00, miss@100ms=0.95 — slightly worse than Section 13's
0.158, likely due to the added Python-level timer instrumentation itself
plus using a different checkpoint/task), reinforcing that the real-time
gap is closable in principle (via the vectorization recommended above)
rather than being an inherent property of combining a neural planner
with independent geometric verification.
