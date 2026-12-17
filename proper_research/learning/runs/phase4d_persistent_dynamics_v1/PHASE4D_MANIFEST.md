# Phase 4D — Persistent adaptive world-model development and final model
# selection before TD-MPC2 integration: final manifest

Directive executed autonomously, simulation-only, branch `rl_train`.
Builds on Phase 4A (`runs/phase4a_world_model_v1/`), Phase 4B
(`runs/phase4b_adaptive_prediction_v1/`), and Phase 4C
(`runs/phase4c_extended_dynamics_v1/`). **Nothing in this phase touched
hardware, any production controller, any shared calibration constant, or
committed anything to git. No RL/TD-MPC2 policy was trained — this
bounded phase stops before that step, per the directive's closing
instruction.**

## Section index

| # | Title | File |
|---|---|---|
| 2 | Reconcile Phase 4C's own control-rate framing | `SECTION2_RECONCILIATION.md` |
| 3-4 | Model BP (persistent, fully-learned dynamics) | implemented in `models/persistent_dynamics.py` |
| 5 | Persistent-memory correctness + regression tests | `tests/test_persistent_dynamics.py` (6/6 pass) |
| 6 | Matched training of BP/DP on the full 73.4k-transition dataset | `SECTION6_TRAINING_RESULTS.md` |
| 7 | Context ablations + diagnostic probes | `SECTION7_ABLATIONS_AND_PROBES.md` |
| 8 | Mechanical adaptation experiment (A-H conditions) | `SECTION8_MECHANICAL_ADAPTATION.md` |
| 9 | Future prediction evaluation, 3 insertion bands, Protocol A/B | `SECTION9_FUTURE_PREDICTION_EVAL.md` |
| 10 | TD-MPC2 candidate-ranking readiness | `SECTION10_TDMPC2_READINESS.md` |
| 11 | Computational readiness benchmarks | `SECTION11_COMPUTATIONAL_BENCHMARK.md` |
| 12-14 | Model selection, outputs, final decisions | this file |

## Section 12 — Model selection

**Primary criterion (directive): 15-step lateral prediction RMSE.**
**[Corrected, Phase 5A Section 2B]** The table originally here was
mislabeled: it reproduced Section 6.3's mean 3D displacement error, not
lateral RMSE. The genuine lateral RMSE (Y,Z-plane error, recomputed in
`SECTION2B_LATERAL_RMSE_RECONCILIATION.json`, same t0=10/h=15 protocol,
same 40/115 short/long split) is larger for every model and changes one
material detail (DP's short-band ranking relative to BP) though not the
headline conclusion:

| model | short h15 lateral RMSE (mm) | long h15 lateral RMSE (mm) |
|---|---|---|
| **model_B** (Phase 4C, memoryless, full curriculum) | **2.83** | **3.40** |
| Model A (analytical, no learning) | 2.88 | 7.17 |
| **BP** (this phase) | 3.15 | 7.83 |
| **DP** (this phase) | 6.26 | 7.11 |

(For reference, the original mean-3D-displacement numbers, still useful
as a different statistic, not a substitute: model_B 1.63/3.15, Model A
1.81/4.96, BP 2.35/4.55, DP 2.54/4.79 — see Section 6.3.)

**model_B — the existing memoryless baseline, with no persistent context
at all — wins the primary criterion outright on both metrics, at every
horizon and both insertion lengths tested, with the gap widening at
longer horizons** (h30 mean-3D, long: model_B 4.48mm vs. BP 8.14mm vs.
DP 9.11mm, Section 6.3). Under the genuine lateral metric, DP's
short-band weakness is far more pronounced than the mislabeled metric
showed (6.26mm vs BP's 3.15mm — nearly double, not the ~8% gap the
mean-3D number implied), while DP is actually marginally *better* than
BP in the long band (7.11 vs 7.83mm) — a ranking the old metric also
obscured. This is the single most important, and least convenient, finding of this
phase: **neither new model (BP, DP) beats the baseline this phase was
built to try to improve on.**

Secondary criteria, in the order the directive lists them:

- **Long/short-insertion accuracy** — covered above; model_B dominates
  both bands. Section 9's finer 3-band split (short/intermediate/long,
  Protocol A/B) shows the same ordering wherever a direct comparison is
  possible.
- **p95/tail error** — not separately tabulated for model_B here (outside
  this phase's own re-run scope), but Section 9's own p95 numbers for
  BP/DP (e.g. BP long-band h15 Protocol A p95 not shown above but see
  `SECTION9_FUTURE_PREDICTION_EVAL.json`) show no sign that either new
  model's tail behavior compensates for its worse mean/RMSE.
- **Adaptation benefit** — Section 8's central, decisive finding: **no
  model tested (BP, DP, nor a simple recursive gain/bias estimator) shows
  a genuine, condition-specific adaptive response** to an introduced
  mechanical change; their general accuracy advantage over the
  non-adaptive Model A baseline is present identically whether or not a
  real change occurred. There is no adaptation benefit to credit BP/DP
  for.
- **Candidate-selection regret** — Section 10's finding: Model A and DP
  (both physics-anchored) rank 8 candidate action sequences far more
  reliably against the genuine nonlinear simulator (top-1 agreement 1.00
  / 0.42, Kendall τ 0.93 / 0.66) than model_B or BP (top-1 agreement 0.61
  / 0.14, τ 0.64 / 0.47) — **BP, despite its lower point-wise error than
  Model A/DP in some bands, is the single worst candidate-ranker of the
  four**, which matters directly for an MPC-style planner.
- **Computational cost** — Section 11's finding: a non-issue. BP and DP
  are both ~500-4,700x cheaper than a full nonlinear solve and within the
  same order of magnitude as model_B's own forward cost; both use under
  0.31% of even the tightest (10ms) control budget per step. Computation
  does not favor or disqualify any model here.
- **Genuine persistent-context benefit** — Section 7's finding, confirmed
  independently by Section 8: the learned context carries real
  information about actuator/trajectory identity but **essentially no
  information about the hidden mechanical condition** (all four
  diagnostic probes — stiffness, coupling, insertion-estimation bias,
  transmission gain — scored R² ≤ 0 on held-out pairings; the ablation
  study found causal context indistinguishable from a context grounded
  on a matched trajectory under *different* mechanics). The persistent
  context mechanism, as trained here, is not doing the job it was built
  for.

### Recommendation

**Carry `model_B` (Phase 4C's memoryless, physics-free learned transition
model) forward as the primary world model for the next phase**, on the
strength of the primary criterion and every insertion-band breakdown
available. Where a planner specifically needs reliable local
sensitivity/candidate-ranking behavior (Section 10's concern, likely
relevant for an MPC-style TD-MPC2 planner), **Model A or Model C**
(physics-residual, no persistent context, not directly re-tested in this
phase's Section 10 but structurally the more natural candidate than DP
given Section 10's finding that the physics anchor — not the persistent
context — is what drives good ranking) are the safer choice than BP or
DP; this specific comparison (Model C's own candidate-ranking behavior)
is flagged as unfinished and a natural first follow-up, not resolved
here. **BP is not recommended for any role in the next phase** — it is
simultaneously the worst primary-criterion performer among the physics-
free models at long horizons and the worst candidate-ranker of all four
models tested in Section 10. DP is a defensible fallback if a persistent
context is wanted for other reasons (e.g. future online-adaptation work)
despite this phase not finding evidence it earns its keep yet.

This conclusion requires a correction to Phase 4C's own closing framing
(`README.md` §22, `PHASE4C_MANIFEST.md`), which described the
persistent-context prototype as "ablation-confirmed net helpful... a
promising direction, not a finished fix," based on a smaller, unmatched
training budget. With the full, matched, bug-fixed training and
evaluation this phase ran, that characterization does not hold up: once
properly trained on the matched budget, BP/DP's advantage over the
analytical baseline shrinks or reverses depending on band/horizon, model_B
beats both outright, and the mechanism central to the "promising
direction" claim (persistent context) is shown (Section 7, independently
reinforced by Section 8) not to carry the information it would need to
for that promise to materialize. The README is updated below to reflect
this correction.

## Section 13 — Outputs

- This manifest (`PHASE4D_MANIFEST.md`).
- `proper_research/learning/README.md` updated with a new §23 summarizing
  Phase 4D and explicitly correcting §22's "promising direction" framing
  of the persistent-context prototype.
- All section reports (`SECTION{2,6,7,8,9,10,11}_*.md`) and their
  underlying JSON results, checkpoints (`checkpoints/{BP,DP}_seed{0,1,2}.pt`),
  and the shared normalization stats (`section6_norm_stats.npz`) are left
  in place in `runs/phase4d_persistent_dynamics_v1/` for inspection and
  reuse.
- The genuinely held-out Rectangle B confirmation trajectory remains
  **reserved, not generated** (Section 9.3) — its own stated purpose is
  to be generated only after model selection is frozen, which this
  section now is; generating and evaluating it is accordingly the
  correct next action for whoever picks this phase back up, not something
  this phase should do for itself retroactively.

## Section 14 — Final research-decision answers

1. **Does a persistent learned mechanical context improve open-loop
   prediction accuracy over the existing memoryless baseline?** No — on
   the primary 15-step RMSE criterion, model_B (memoryless) beats both BP
   and DP at every horizon and insertion band tested (Section 6.3, 12).
2. **Does that context carry genuine information about the hidden
   mechanical condition (stiffness, coupling, insertion bias/gain)?** No
   — all four diagnostic probes scored R² ≤ 0 on held-out data (Section
   7.3); the context instead encodes trajectory/actuator identity.
3. **Can the learned models (BP/DP) adapt to an unknown mechanical change
   more effectively than a simple recursive online gain/bias estimator?**
   No — none of BP, DP, or the recursive estimator show a condition-
   specific adaptive response; their accuracy advantage over the
   non-adaptive Model A baseline is identical whether or not a real
   change occurred (Section 8.2, 8.4).
4. **Is a fully-learned persistent model (BP) safe to use for candidate
   ranking in an MPC-style planner?** No — it is the least reliable
   ranker of the four models tested (top-1 agreement 0.14, barely above
   the 1-in-8 chance rate), despite having competitive or better absolute
   accuracy in some bands (Section 10).
5. **Does adding a physics anchor to a persistent context (DP) fix that
   ranking problem?** Largely yes — DP ranks far more reliably than BP
   (top-1 agreement 0.42 vs 0.14, τ 0.66 vs 0.47), though still behind
   Model A's own near-perfect ranking (Section 10), suggesting the
   physics anchor, not the persistent context, is what drives reliable
   ranking.
6. **Is computation a limiting factor for deploying BP or DP inside a
   TD-MPC2 planning loop?** No — both cost a small fraction of a
   millisecond per step and under 1.5ms for a full 30-step, 32-candidate
   batched rollout, against a 70-100ms control budget (Section 11).
7. **Which model should be carried forward as the primary world model for
   TD-MPC2 integration?** model_B (Phase 4C's memoryless learned
   transition model), on the primary accuracy criterion; Model A or
   Model C if planner-side candidate-ranking reliability is prioritized
   over raw accuracy (Section 12). BP is not recommended for any role.
8. **Was Phase 4C's characterization of the persistent-context prototype
   as "a promising direction" correct once properly (bug-fixed, matched-
   budget) trained?** No — this phase's full, corrected training and
   evaluation does not support that characterization; the README is
   corrected accordingly (Section 12, 13).
9. **Were there real implementation bugs in this phase's own training
   pipeline, and were they found before being reported as a scientific
   result?** Yes, twice — a sparse-grounding bug and a dying-ReLU/batching
   bug, both found by inspecting intermediate model behavior (not by
   external correction), fixed, and the training re-run from scratch
   before any of Sections 6-11's numbers were finalized (Section 6.0).
10. **Does this phase proceed into RL/TD-MPC2 policy training?** No —
    per the directive's explicit closing instruction, this bounded phase
    stops here. No RL training of any kind was performed in this phase.

## What this phase did NOT establish (disclosed limitations)

- Model C's own candidate-ranking behavior (Section 10) was not directly
  tested — only Model A, model_B, BP, and DP were. Section 12's
  recommendation to consider Model C is a structural inference, not a
  measured result.
- The genuinely held-out Rectangle B trajectory remains ungenerated
  (Section 9.3), deliberately, per its own stated purpose and this
  phase's dataset-generation scope restriction.
- Section 10's geometric/workspace constraint-feasibility classification
  (the directive's other explicit candidate-ranking metric) was not
  computed — no existing standalone constraint-check function was reused,
  and building one was out of scope for this already-large section.
- Only a single seed's checkpoint (seed 0) was used for Sections 9-11;
  Section 6's full 3-seed training exists and could sharpen the
  confidence on these numbers, but the qualitative conclusions (model_B
  wins primary accuracy; BP is the worst ranker) are consistent across
  every section and metric computed, not a single-seed artifact.

## Artifacts

Checkpoints: `checkpoints/{BP,DP}_seed{0,1,2}.pt`. Shared normalization
stats: `section6_norm_stats.npz`. Result JSONs alongside each section's
`.md` report: `SECTION{6,7,8,9,10,11}_*.json`. Scripts:
`phase4d_persistent_dynamics/scripts/section{6,7,8,9,10,11}_*.py`, model
code `phase4d_persistent_dynamics/models/persistent_dynamics.py`,
regression tests `phase4d_persistent_dynamics/tests/test_persistent_dynamics.py`.
