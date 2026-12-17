# Phase 5A Section 2 — Bounded reconciliation of Phase 4D reporting

Additive, time-bounded corrections to Phase 4D's own documents, per the
Phase 5A directive's explicit instruction not to open a new large
diagnostic campaign. Each item below is independently verified against
the actual data/code, not just reworded.

## A. Dataset counts — confirmed bug, fixed

The true split (`SECTION9_SPLIT_ASSIGNMENT.json`, confirmed by direct
count): **710 train / 159 val / 155 test**, exactly matching the
directive's own expectation. Phase 4D's `SECTION6_TRAINING_RESULTS.md`
had miswritten this as "test=255 (...39.../...107...)" — a transcription
error (155→255, and 40/115→39/107), not a computation bug: the actual
per-model numbers in that section's table were computed by filtering
`split_of_episode_id` directly and are unaffected (verified by
re-running the identical filter: 40 short / 115 long, matching Section
2's own original, correct table). `SECTION9_FUTURE_PREDICTION_EVAL.md`
had independently propagated the same wrong "255" when describing its
own (separately, correctly computed) 3-band split. Both documents are
now corrected in place (see their own inline `[Corrected, Phase 5A
Section 2A]` notes).

## B. Model-selection metric — confirmed bug, fixed

`SECTION6_TRAINING_RESULTS.md` §6.3 and `PHASE4D_MANIFEST.md` §12 both
labeled their table "15-step lateral RMSE" while actually reporting mean
3D displacement error (no squaring, not lateral-only — confirmed by
reading `evaluate_horizons()`'s own implementation:
`np.linalg.norm(pred_disp - true_disp)` averaged, the full 3D vector
norm). Recomputed the genuine lateral (Y,Z-plane) RMSE under an
identical t0=10/h=15 protocol and the same 40/115 split
(`section2_reconciliation_lateral_rmse.py`,
`SECTION2B_LATERAL_RMSE_RECONCILIATION.json`). Both documents are now
corrected with the genuine numbers; the headline ranking (model_B wins
both bands) is unchanged, but DP's short-band weakness turns out to be
roughly twice as large under the genuine metric as the mislabeled one
suggested, and DP/BP's long-band ranking flips. See both documents'
inline corrections for the full numbers.

## C. Section 10's "BP is the strongest absolute predictor" claim — confirmed bug, fixed

`SECTION10_TDMPC2_READINESS.md` §10.3 claimed "Sections 6, 7 and 9 all
found BP to be the most accurate open-loop predictor of the four
models." This was wrong on two counts, both confirmed by rereading the
actual sections: Sections 7 and 9 only ever compared three models
(Model A, BP, DP) — model_B was never included in either; and Section
6.3's own table (which *does* include model_B, as a reference row) shows
model_B beating BP outright at every horizon and band. Corrected in
place: BP is the most accurate of the three models Sections 7/9 actually
compared; model_B, not evaluated there, remains the strongest absolute
predictor overall by both the original and the corrected (B, above)
metric.

## D. Four distinct "analytical baseline" notions — now documented, not conflated

Confirmed by reading the actual code (not assumed) that all four exist
as genuinely separate things already in this codebase:

1. **Episode-start frozen Jacobian** — `linearize_corrected(plant,
   episode[0].observable)`, called once at episode tick 0 and reused
   (frozen) for every subsequent prediction in that episode regardless
   of forecast-start tick. This is what "Model A" means in every Phase
   4D section (6-10) and in Phase 4C's own Section 13 — confirmed both
   use the identical `ep[0].observable` call site. Phase 4D's own
   internal comparisons (BP/DP/model_B vs "Model A") are therefore
   mutually consistent with each other and with Phase 4C's established
   convention; they are not, however, comparisons against anything
   stronger than this single cheapest baseline.
2. **Forecast-start local linearization** — `rollout_analytical_corrected(episode,
   plant, t0)` in `phase4b_adaptive_prediction/models/causal_baselines.py`,
   explicitly re-linearizing at the actual forecast-start tick t0 (its
   own docstring: "Model A, re-linearized at t0, not necessarily episode
   start"). This function exists and is genuinely different from #1, but
   was **not used anywhere in Phase 4D** — every Phase 4D "Model A"
   number is #1, never this. For long episodes where the beam's local
   geometry/stiffness at t0 differs meaningfully from episode-start, #2
   would likely be a tougher, more locally-accurate comparator than #1;
   this has not been measured and is not claimed either way here.
3. **Scheduled analytical Jacobian** — `build_jacobian_schedule[_verified]`
   in `phase3a_sim/analytical_predictor.py`: a Jacobian precomputed once
   per sample along a *known, fully-specified reference trajectory*
   (the whole point Phase 5A Section 5 explicitly asks the new RL agent
   to avoid depending on). Categorically more information than #1 or #2,
   which only ever see the current single observable.
4. **Actual production delay-aware MPC prediction** — the real, frozen,
   validated `StagewiseTaskNullspaceDelayAwareMPC.solve_delay_aware()`
   path, wrapped by `analytical_predictor.py`'s "Component B": uses #3's
   schedule plus the genuine two-step delay model plus the nullspace/
   task-space formulation. This is the actual thing intended for
   hardware, not merely a Jacobian.

**None of Phase 4D's "Model A beats/loses to BP/DP" findings say anything
about #3 or #4.** Every "Model A" comparison in Phase 4D, and in this
reconciliation's own §B, is against #1 only — the cheapest and weakest
of the four. Phase 5A Section 14's planned comparison against "existing
analytical delay-aware MPC with the established scheduled Jacobian"
must use #3/#4, not be satisfied by reusing Phase 4D's "Model A" numbers.

## E. Neural inference timing vs. full planning-loop timing — clarified, not a bug

Phase 4D's `SECTION11_COMPUTATIONAL_BENCHMARK.md` measured only neural
forward-pass and context-update cost (plus a sequential multi-step
rollout of those same calls) — there was no planner, candidate search,
or optimization loop in Phase 4D to benchmark, since none was built
yet. Those numbers (~0.02-0.05ms/step) are not, and were never claimed
to be, a full TD-MPC2 planning-loop latency. Phase 5A Section 16's own
real-time benchmark (once a planner exists, Section 13) is the correct
place to measure the full loop — observation preprocessing, forward
kinematics, encoder, policy prior, candidate generation, latent
rollouts, reward/critic evaluation, decoding, constraint checking,
ranking, and action selection together — against the 100ms/70ms budgets.
This item required no code change, only this explicit note, since
Section 11's own text already scoped itself to "single-step forward +
context-update cost" and did not claim to represent a full planning
loop; it is restated here so the distinction is not lost when Section 11
is cited later.
