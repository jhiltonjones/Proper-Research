# Phase 3B step 8 — before/after re-run

**No change to the production controller**: gamma, cost weights, delay
model, actuator limits, and the reference trajectory are all identical
to Phase 3A (confirmed by the step-4 equivalence audit). The only
change is the Phase 3B step-7 fix to the SIMULATION environment's
termination logic (`FreeSpaceMPCEnv.step()`), which now checks real
geometric constraint compliance independently of solver status, instead
of only checking solver success. Running the SAME baseline script
against the SAME controller on the SAME plan:

| metric | before (Phase 3A, ran full 212 ticks) | after (Phase 3B, terminates at violation) |
|---|---|---|
| ticks run | 212 / 212 (100%) | **150 / 212 (71%)** |
| termination reason | none logged (ran to truncation) | **geometric_violation_tcp_workspace** |
| tracking RMSE | 9.08 mm | 5.47 mm |
| tracking mean | 6.52 mm | 3.28 mm |
| tracking max | 17.66 mm | 12.12 mm |
| tracking final | 17.31 mm | 12.12 mm |
| solver infeasible | 0 / 212 (0%) | 0 / 150 (0%) — **unchanged: the solver was never the problem** |
| MPC solve time (mean/max) | 3.3 / 39.0 ms | 2.3 / 6.6 ms (shorter run, same per-tick cost) |
| min TCP workspace margin | −0.333 m | −0.0059 m (run stops at FIRST violation, not worst) |
| min joint/insertion margin | 0.075 | 0.075 — unchanged |
| wall time | 6.1 s | 4.0 s (shorter run) |

The before/after numbers look "better" after the fix only because the
episode now stops at the first real failure instead of continuing to
accumulate error in a regime the controller was never evaluated to
tolerate. **This is not the controller performing better** — it is the
simulation correctly recognizing failure instead of silently reporting
a successful completion over a trajectory that spent its final third
outside the documented safe envelope. Per the directive: the drift
itself is reported as found, not tuned away. See
`ROOT_CAUSE_FINDINGS.md` for why this drift is NOT attributable to
`gamma=0` alone — a genuine, not-fully-explained forward-model/
reference inconsistency starting around tick ~90 is an independent,
compounding contributor that this phase's gamma=1 comparison could not
and did not rule out.

Plots: `before_after_comparison.png` (left: tip path, before vs after;
middle: tracking error with the violation tick marked; right: the
reference path's own OPEN-LOOP TCP margin, confirming the PLAN itself
never leaves the workspace box — only the MPC's closed-loop drift does).
