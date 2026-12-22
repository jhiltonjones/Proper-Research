# Section 7 (audit): Timing-instrumentation verification and real-path re-measurement

Script: `phase5c_tdmpc2_v2_audit/scripts/section7_timing_verification.py`
Data: `runs/phase5c_tdmpc2_v2_audit/section7_timing_verification.json`

Addresses directive point 7. Does not implement batched FK/constraint evaluation — that
remains a recommendation, per the original Section 7 (§7.4, "investigated, not implemented")
and this audit's binding no-new-architecture constraint. Two things only: (1) verify the
original Section 7's hand-instrumented planner copy actually reproduces the real, production
`ConstrainedMPPIPlanner.plan()`'s output; (2) re-measure the REAL, unmodified controller path
black-box (no internal instrumentation) over 1200 decisions.

## 7.1 Instrumentation fidelity: confirmed exact

At 20 real decision points along a `fixed_target_regulation` rollout, both the production
`ConstrainedMPPIPlanner.plan()` and the separately-instrumented `instrumented_plan()` (from
`phase5c_tdmpc2/scripts/section7_timing_decomposition.py`) were called with an identical
`torch.manual_seed()` immediately beforehand (so the exact same sequence of `torch.randn` /
stochastic-policy draws is consumed in the same order by both) and an identical warm-start
mean carried over between calls.

**Result: 0 of 20 points mismatched; max absolute action difference across all 20 points =
0.0 (bit-exact).** The hand-instrumented copy used for the original Section 7's decomposition
is confirmed, executably, to be a faithful reproduction of the real planner — not merely
"functionally identical by inspection" as originally stated. This directive requirement is
fully satisfied.

## 7.2 Real controller path, black-box, 1200 decisions

No internal instrumentation; `time.perf_counter()` wraps only the whole `planner.plan()` call
and, separately, the whole `env.step()` call (the nonlinear plant). Same checkpoint, same task,
default `PlannerConfig` (horizon=4, num_samples=64, num_pi_trajs=8, iterations=3) as the
original Section 7.

| | Median | p95 | p99 | Max | Miss@70ms | Miss@100ms |
|---|---|---|---|---|---|---|
| **planner.plan()** | **104.89ms** | 110.45ms | 125.83ms | 265.72ms | **1.00** | **0.998** |
| plant env.step() (simulation cost — see note below) | 47.81ms | 65.20ms | 71.34ms | 83.05ms | 0.025 | 0.000 |
| total per tick (approx.) | 153.71ms | 174.81ms | 187.98ms | 321.93ms | 1.00 | 1.00 |

**The real, uninstrumented planner's timing (median 104.89ms, miss@100ms=99.8%) matches the
original Section 7's hand-instrumented measurement (median 103.36ms, miss@100ms=95%) closely.**
This directly **refutes** the original Section 7's own speculative explanation for why its
measurement (95–99.8% miss) was so much worse than Phase 5B Section 13's original figure
(15.8% miss): "likely due to the added Python-level timer instrumentation itself." The
instrumentation overhead is now shown, by direct black-box re-measurement of the real code, to
explain essentially none of that gap — the real planner genuinely misses the 100ms control
period on effectively every decision on this hardware, independent of any instrumentation. The
discrepancy with Phase 5B Section 13's 15.8% figure remains unresolved (different
checkpoint/task/hardware/load are the remaining candidate explanations) and is not claimed to
be explained here — raising it as an open discrepancy rather than re-asserting the
instrumentation explanation the data no longer supports.

**Note on `env.step()`'s ~48–83ms**: this is the wall-clock cost of running the nonlinear plant
solver in *this simulation*, not a cost a real deployed controller would pay — in a physical
deployment the plant evolves in real time regardless of software, so this number is reported
separately and explicitly excluded from the planner's own real-time feasibility verdict. It is
included only so total-per-tick is not misread as purely planner cost, and as a reminder that
closing the planner's own ~105ms gap to 100ms would not, by itself, make this *simulation's*
total loop real-time — a distinct, simulation-specific cost.

## 7.3 Conclusion

Per the directive's explicit instruction, **no real-time feasibility claim is made from the
batching optimization alone** — it was not implemented, only verified not to be already
present and recommended (unchanged) in the original Section 7. What this audit adds: the
severity of the original timing finding is now confirmed by an independent, black-box
measurement of the actual, unmodified production code path (not just the hand-instrumented
copy), at a larger sample (1200 vs. 1000 decisions), with the instrumentation itself now
confirmed both exactly faithful and not the source of the apparent severity.

## Task status

Task #195 complete. Proceeding to Section 8 (decision report).
