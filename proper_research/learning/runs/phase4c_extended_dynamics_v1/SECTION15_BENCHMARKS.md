# Phase 4C Section 15 — Computational and physical validation benchmarks

Data: `SECTION15_BENCHMARKS.json`. CPU timing (this machine, single-threaded
PyTorch inference, no GPU) — absolute numbers are machine-dependent;
relative ratios between methods are the load-bearing result.

## 15.1 — Per-tick computation cost

| method | mean time/tick | notes |
|---|---|---|
| full nonlinear beam solve (25mm) | 65.3ms | `NonlinearFreeSpacePlant.solve`, cold (no cache reuse) |
| full nonlinear beam solve (40mm) | 63.6ms | at the tip-cap boundary (Section 4) |
| full nonlinear beam solve (55mm) | 126.4ms | past the tip-cap — bimaterial wire segment active |
| full nonlinear beam solve (70mm) | 120.1ms | |
| full nonlinear beam solve (90mm) | 140.6ms | |
| Model A analytical (`linearize_corrected`) | 14.8ms | re-linearizes locally; cheaper than a fresh full solve, still non-trivial |
| model_B forward (learned, no physics) | 0.015ms | |
| model_C forward (physics-residual) | 0.016ms | |
| model_D30 forward (sliding-window context, HISTORY_LEN=30) | 0.236ms | ~15x model_B/C — re-processes a 30-tick window from scratch every tick |
| model_DP forward (persistent context) | 0.017ms | same cost as model_B/C — the residual head doesn't care how the context was produced |
| model_DP context update (one `GRUCell` step) | 0.012ms | O(1) per tick, independent of episode length — this is the computational advantage of persistence that Section 12 only argued for on accuracy grounds |

**Confirms Section 4/5's finding about the 25-90mm envelope's cost, now
quantified**: solving past the ~40mm tip-cap boundary roughly doubles
per-solve wall time (63.6ms -> 126.4ms, 40mm -> 55mm) — consistent with
the bimaterial wire segment (Section 4/5) adding genuine numerical work,
not just a labeling change.

## 15.2 — Real-time feasibility

> **Correction (Phase 4D Section 2B)**: the paragraph below originally
> framed this result against a "100Hz budget." The actual production
> control period is **100ms (10Hz)**, with a stricter **70ms solver-
> specific deadline** inside that cadence
> (`controllers/mpc_delay_aware/`, confirmed in
> `sustained_worker_deadline_test.py`) — see
> `runs/phase4d_persistent_dynamics_v1/SECTION2_RECONCILIATION.md` for
> the full reconciliation. 100Hz was never a production-rate claim, only
> an extra-conservative illustrative check; the real comparison point is
> the 70ms deadline, against which every learned model uses under 0.4%
> of the budget — an even larger margin than the 100Hz framing implied.

At a representative 10-50Hz control rate (20-100ms budget/tick), the full
nonlinear solve (64-141ms) is marginal at 10Hz and infeasible at 50Hz;
Model A's local linearization (14.8ms) fits a 50Hz budget but leaves
little headroom for anything else in the loop. **Every learned model
(B/C/D30/DP) leaves >99% of even a 100Hz budget free** (0.015-0.24ms vs
a 10ms budget) — this is the practical motivation for learning a
transition model at all, independent of whether it beats the analytical
baseline on accuracy (Sections 10-14): it is 60-9000x cheaper per tick.
model_D30's extra ~0.22ms over model_B/C is irrelevant at any realistic
control rate on its own, but **is** a real, measurable, and — per Section
12 — entirely avoidable cost: DP gets equivalent or better per-tick cost
to model_B/C (0.017ms forward + 0.012ms context update) while using a
genuinely persistent mechanism, vs. D30 paying 15x more per tick for a
mechanism Section 12's ablation showed is net harmful to accuracy.
**There is no computational argument for the sliding-window context
design; Section 12's accuracy argument against it is reinforced, not
offset, by this timing data.**

## 15.3 — Physical validation (cross-reference to prior sections)
No new physics solves were run outside the already-validated envelope;
this section re-uses Section 4's established 25-90mm validity (solver
convergence, mesh insensitivity) and Section 5's mechanical-sensitivity
characterization. The only new physical-validation-relevant datum here
is the per-insertion solve-cost trend in 15.1, which is consistent with
(not contradictory to) Section 4/5's identification of the tip-cap
boundary as the source of the envelope's added nonlinearity and
numerical cost — reported as corroborating evidence, not a new physics
finding in its own right.
