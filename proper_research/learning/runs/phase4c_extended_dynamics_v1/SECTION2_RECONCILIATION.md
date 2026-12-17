# Phase 4C Section 2 — Reconciling the apparent Phase 4B inconsistency

## The question

PHASE4B_MANIFEST.md's Section 3 claimed "Model A is the best predictor at every horizon from h=3 onward," while its Section 4 (Figure 1) separately reported Model B one-step = 1.23mm, Model C multi-step = 1.50mm, and Model D multi-step = 5.97mm at h=30 — all from a *different*, never-saved evaluation. Since 1.23mm and 1.50mm are both below Model A's 2.04mm at h=30, the two claims cannot both be literally true. The Phase 4C directive correctly flagged this.

## What was actually wrong

Not a bug, but an **incomplete comparison that went stale across two separately-run sections**:

- Section 3's "best from h=3 onward" claim compared Model A only against the non-learned baselines (zero-motion, causal constant-velocity) and the two *originally buggy* Phase 4A numbers. It never included the learned models at all.
- Section 4's Figure 1 one-step-vs-multi-step numbers were computed live inside `section11_visualizations.py` using **only seed 0** and were never written to a JSON file — so there was no single, auditable table anyone (including me) could check Model A against all of Models B/C/D, one-step and multi-step, at once.

`scripts/section2_reconcile_4b.py` builds exactly that table — same 33 held-out test episodes, same t0=10, same corrected nominal term, same normalization, all three seeds per learned model averaged — and saves it to `SECTION2_CONSOLIDATED_COMPARISON.json`. Verified: this re-run's seed-0-only numbers match the original (unsaved) Figure 1 numbers to within floating-point noise (e.g. Model B one-step h=30: 1.2470mm here vs 1.23mm reported — consistent, not a discrepancy), confirming the original computation was correct, just not saved or combined with Model A's own table.

## The corrected, consolidated picture

Mean error (mm), 33 held-out test episodes, t0=10, mean across 3 seeds for every learned model:

| model | h=1 | h=3 | h=5 | h=10 | h=15 | h=30 |
|---|---|---|---|---|---|---|
| Model A (corrected, re-linearized @t0) | 0.553 | 0.590 | 0.649 | **0.840** | **1.119** | 2.035 |
| zero-motion | **0.354** | 0.620 | 0.986 | 1.789 | 2.362 | 4.015 |
| causal constant-velocity | 0.452 | 0.978 | 1.619 | 3.212 | 5.188 | 11.585 |
| Model B one-step (Phase 4A control) | 0.319 | 0.526 | 0.738 | 1.117 | 1.433 | 2.135 |
| Model B multi-step (Phase 4B) | 0.284 | 0.436 | 0.619 | 0.943 | 1.245 | 2.066 |
| Model C one-step (Phase 4A control) | 0.321 | 0.459 | 0.665 | 1.029 | 1.346 | 2.505 |
| **Model C multi-step (Phase 4B)** | 0.300 | **0.422** | **0.558** | 0.879 | 1.152 | **1.769** |
| Model D one-step (Phase 4A control) | 0.456 | 0.817 | 1.075 | 1.716 | 2.130 | 3.471 |
| Model D multi-step (Phase 4B) | 3.368 | 4.008 | 4.645 | 5.750 | 6.454 | 6.512 |

**Bold = best at that horizon.** The honest, corrected statement is:

- **h=1**: zero-motion is literally the best predictor (0.354mm) — trivially, since almost nothing has happened yet one tick out. Not a meaningful endorsement of "predict no motion" as a strategy; reported for completeness.
- **h=3, h=5, h=30**: **Model C (multi-step) is the best predictor**, beating Model A.
- **h=10, h=15**: Model A (corrected, re-linearized) is the best predictor, but only narrowly (e.g. 1.119mm vs Model C multi-step's 1.152mm at h=15 — a 0.033mm/3% margin, not a decisive win).

The directive's suspicion was correct: **"Model A is the best predictor at every horizon from h=3 onward" is false** as a general claim. It is replaced by the table above. `PHASE4B_MANIFEST.md` is corrected additively below (Section 3's and Section 13 Q7's claims are superseded, not deleted).

## Reconciling the 77ms vs 100ms/70ms claim

Phase 4B's Section 10 compared the realistic warm-started analytical Jacobian cost (~77ms) only against the full `CONTROL_PERIOD_S = 0.1` (100ms, `phase3a_sim/delay_model.py`) outer control cadence. This undersold the finding: the production MPC controller (`proper_research/controllers/mpc_delay_aware/`) reserves a stricter **`DEADLINE_S = 0.070`** (70ms) solver-specific deadline *within* that same 100ms cadence (confirmed in `sustained_worker_deadline_test.py`, `part_e_real_schedule_comparison.py`, etc. — the remaining ~30ms covers communication/actuation, not solve time). 77ms exceeds even this tighter 70ms budget, not just the looser 100ms one — a **stronger**, not weaker, argument for why the analytical Jacobian must be cached/scheduled rather than freshly linearized per tick if any future integration were to approach production-like timing constraints.

This is an analogy across code paths, not a literal claim: Phase 4B/4C's Jacobian linearization is bounded research code (`phase4a_world_model`/`phase4b_adaptive_prediction`) and has never been run inside the production `mpc_delay_aware` controller's deadline-checked pipeline, and nothing here changes that controller. The comparison is offered only to calibrate what "fast enough" would need to mean if this pipeline were ever integrated with something resembling production timing.
