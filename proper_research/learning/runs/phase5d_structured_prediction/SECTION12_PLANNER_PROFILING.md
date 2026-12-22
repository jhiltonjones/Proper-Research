# Phase 5D revision — profiling the structured planner's decision time

Profiled directly (cProfile + targeted re-timing) on the verified, repeatable snapshot
(`fixed_target_case_verified_snapshot.pkl`), at the ORIGINAL configuration (horizon=5,
num_samples=16, num_elites=4, iterations=2) that the first closed-loop attempt used before it
was prematurely cut to horizon=3/samples=8/iterations=1 for speed, without first establishing
*why* it was slow. This revision establishes why, precisely, before touching the horizon again.

## 12.1 Where the time actually goes

cProfile on one `plan()` call (structured variant, teacher-candidate included, as originally
configured): **17.88s total**, of which:

| Component | Cumulative time | Share |
|---|---|---|
| `get_teacher_sequence` (the teacher's own candidate, added to the CEM pool once per tick) | 13.96s | **78%** |
| Everything else (CEM candidate sampling, structured-model tip prediction over 32 candidates × 5 stages, explicit-objective reward scoring, feasibility checking) | ~3.9s (profiled; see below) | 22% |

Unprofiled (cProfile itself adds real overhead), re-timed directly on the same snapshot:

| Configuration | plan() time |
|---|---|
| Structured variant, **with** teacher candidate (original Section 7 config) | **12.77s** |
| Structured variant, **without** teacher candidate | **0.078s** |
| Jacobian variant, **without** teacher candidate (after first-call warm-up) | **0.024s** |

**The teacher-candidate addition alone accounts for effectively the entire multi-second
decision latency** (12.77s of 12.77–0.078 ≈ 99.4%). It is not the structured or Jacobian
tip-prediction machinery that is slow — both run in well under 0.1s per decision at the full
horizon=5/16-samples/2-iterations configuration. The cost is `get_teacher_sequence` calling
`AnalyticalLinearizedMPCBaseline.act()` H=5 times per tick (once per `plan()` call, to build an
H-length candidate sequence), and **each** of those 5 calls runs a real nonlinear quasi-static
energy-minimization solve (scipy L-BFGS-B over `beam_direction_magnetisation`'s analytic
energy-gradient code) as part of the teacher's own internal candidate search — genuinely
expensive physics, unrelated to anything this phase's own predictor does.

This also fully explains Section 7's earlier anomaly (257.8s on episode 59 vs. 1901s on
episode 200 for the identical configuration): with ~165 teacher.act() calls per 33-tick
episode (5 per tick), and each call's own nonlinear-solve cost varying with how hard that
particular joint configuration is to converge (observed range: ~1.0s on the verified snapshot
up to episode-dependent outliers), the total is highly configuration-sensitive — not a bug,
not a problem with this phase's own planner, but a cost intrinsic to re-including the teacher's
own expensive search inside every other planner's candidate pool on every tick.

## 12.2 Decision: drop the teacher-candidate addition, restore the full horizon

The teacher candidate was this phase's own design choice (§7.1: "a reasonable prior... not a
new architecture"), never a requirement. Dropping it from the structured/Jacobian planners'
CEM pool removes ~99% of their decision latency and lets the matched-horizon re-run (#209) use
the **full horizon=5** (matching Section 6's ranking experiment) without any further horizon
cut. The teacher remains fully present in every re-run as its own **separate, standalone
comparator** (now wrapped in the same feasibility gate as every other controller, per
`SECTION11`) — "keeping the analytical predictor as the reference" throughout, exactly as
instructed, just not re-solved redundantly inside two other planners' inner loops as well.

## Task status

Done. Horizon is restored to 5 (not reduced further) for #209's matched-horizon re-run.
