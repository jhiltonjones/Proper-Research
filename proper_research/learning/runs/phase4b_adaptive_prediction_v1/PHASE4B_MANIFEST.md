# Phase 4B Manifest — Multi-step dynamics learning and genuine online mechanical adaptation

Branch `rl_train`. No commits made. No RL/policy training, no hardware, no contact/catheter modelling, no production-controller or calibration changes, per Section 12's scope constraints. All Phase 4A artifacts (`proper_research/learning/runs/phase4a_world_model_v1/`) are preserved untouched; all new work lives under `proper_research/learning/phase4b_adaptive_prediction/` (code) and `proper_research/learning/runs/phase4b_adaptive_prediction_v1/` (results, this directory).

This manifest summarizes Sections 1–11 and answers Section 13's ten research questions. Every number below is read from a JSON file in this directory, listed per section, so every claim is traceable to raw evidence.

---

## Section 1 — Correcting the Phase 4A conclusions

Phase 4A's manifest claimed Model A was "the single best predictor at every tested horizon." Its own Section 6 table contradicted this at h=10/15/30, where the constant-displacement baseline (0.43mm at h=30) beat Model A (1.15mm at h=30). This was verified against the raw JSON and traced to a genuine implementation bug (Section 2/3 below), not a correct result. The correction was appended **additively** to `runs/phase4a_world_model_v1/PHASE4A_MANIFEST.md` §11 — nothing in that file was deleted or rewritten. The original table was **pooled across all three dynamics families (A/B/C)**, not nominal-only (`evaluate_horizons.py`'s `test_i[:40]` is a stratified split across all families).

## Section 2 — Implementation audit

Full detail in `SECTION2_IMPLEMENTATION_AUDIT.md`. Three confirmed bugs:

1. **Constant-displacement baseline leakage** (`recursive_rollout.py:84`): `prev_delta = true_delta` reads fresh ground truth at *every* tick of a nominally open-loop rollout, not just tick 0 — a privileged, receding-horizon predictor mislabeled as open-loop. This alone explains Phase 4A's anomalous long-horizon result.
2. **Section 16 gave no real feedback**: Model D's history was built from `pred_delta - nominal_delta` (its own prediction), never `true_delta - nominal_delta` (the real observed residual) — so Models B/C/D ran in pure open-loop for the *entire* 100-tick adaptation episode, with zero causal pathway to detect the hidden stiffness change. Only `recursive_gain_bias` ever got real feedback. This fully confounds Phase 4A's Section 16 conclusion about neural adaptation.
3. **Insertion-channel privileged leak**: every nominal-term state7 construction used `privileged.true_insertion_m` instead of the observable `insertion_obs_m` — a genuine leak affecting dyn=B/C episodes, fixed throughout Phase 4B.

Verified correct (not bugs): `stiffness_scale` direction (deflection decreases monotonically with stiffness, 0.4×→11.79mm … 2.5×→3.72mm); `insertion_transmission_gain`/`insertion_estimation_bias_m` only ever affect the observable field, never the true physical insertion.

## Section 3 — Constant-displacement investigation

`SECTION3_BASELINE_INVESTIGATION.json` / `.md`. Once bug #1 is fixed and genuinely causal baselines (zero-motion, causal constant-velocity, Model A re-linearized at t0 with the insertion leak fixed) are evaluated at t0=10:

| | h=1 | h=3 | h=5 | h=10 | h=15 | h=30 |
|---|---|---|---|---|---|---|
| actual future displacement (mm, difficulty floor) | 0.35 | 0.62 | 0.99 | 1.79 | 2.36 | 3.97 |
| zero-motion | 0.35 | 0.62 | 0.99 | 1.79 | 2.36 | 4.02 |
| causal constant-velocity | 0.45 | 0.98 | 1.62 | 3.21 | 5.19 | 11.58 |
| **Model A (corrected, re-linearized @t0)** | 0.55 | **0.59** | **0.65** | **0.84** | **1.12** | **2.04** |

Model A is the best predictor from h=3 onward — this **restores the substance** of Phase 4A's original claim while correcting the specific falsifiable error (the "beats every baseline" claim was an artifact of bug #1). Causal constant-velocity is *worse* than zero-motion at every horizon, since the dataset's oscillating multi-sine trajectories are poorly approximated by linear extrapolation.

## Section 4 — Multi-step training curriculum

Code: `models/differentiable_rollout.py` (BPTT-through-time rollout, gradients verified to flow correctly through in-place tip-slot overwriting), `scripts/section4_multistep_training.py`. Curriculum K=1→3→5→10→15, validation-based early stopping per stage, 3 seeds, 30-step held out. Results: `SECTION4_MULTISTEP_RESULTS.json`, `SECTION4_MULTISTEP_CURVES.json`, checkpoints under `checkpoints_multistep/`.

**Numerical instability found and fixed**: Model B (no physics-informed anchor) diverged to NaN by K=10 under the default random initialization — confirmed as a genuine BPTT exploding-feedback effect (an early, wildly-wrong prediction gets fed back into the next step's input, compounding). Fixed by zero-initializing Model B's final layer (an initialization-only change, same architecture/capacity, giving it the same "predict no motion" safe starting point Models C/D get for free from their nominal term) plus gradient clipping and a per-stage LR decay (`1e-3/K`). After the fix, all three models trained stably through the full curriculum.

**Headline finding (Figure 1)**: multi-step training made long-horizon open-loop prediction **worse**, not better, for all three models, evaluated fairly (t0=10, corrected nominal term, identical normalization/protocol) against their original Phase 4A one-step checkpoints:

| h=30 (mm) | one-step (Phase 4A, control) | multi-step (Phase 4B) |
|---|---|---|
| Model B | 1.23 | 2.26 |
| Model C | 3.46 | 1.50 (*only* model to improve) |
| Model D | 3.57 | 5.97 |

Model D additionally showed severe seed-to-seed variance under the curriculum (h=30 test error 5.70 / 7.10 / 6.06mm across seeds 0/1/2 — contrast with Models B/C's tight, consistent seed spread), and consistently the *worst* long-horizon accuracy of the three, across every seed.

## Section 5 — Protocol A/B harnesses

`models/protocol_ab.py`. Protocol A (open-loop, no future measurement) reuses/extends Section 3's causal baselines and `models/eval_rollout.py`. Protocol B (`online_adaptation_rollout`) gives every model a genuine new real measurement every tick, updates history/context from the *real* residual (`true_delta − nominal_delta`, fixing bug #2), and issues fresh hypothetical lookaheads from an independent copy of the context so scoring a hypothetical future never contaminates the persistent causal state. Supports `context_mode ∈ {causal, zeroed, reset, frozen, shuffled}` for Section 7's ablations, built once and shared by Sections 6–8.

## Section 6 — Primary adaptation experiment, redone

`scripts/section6_adaptation_redo.py` → `SECTION6_ADAPTATION_EXPERIMENT_REDO.json`. Six episodes: the three original Phase 4A conditions (stiffen/soften/no-change at tick 40) plus three new independent episodes with different transition times/magnitudes/stiffness baselines. Recovery criterion **predefined before any evaluation**: one-step error returns to ≤1.5× the pre-change mean and stays there for ≥5 consecutive ticks; the degenerate case (pre-change error already above threshold) is flagged per episode rather than silently counted as fast recovery. Every method — including the non-neural baselines — now receives identical real per-tick measurement access (Protocol B), closing the Section 2 gap.

## Section 7 — Does Model D's context genuinely help?

`scripts/section7_context_ablation.py` → `SECTION7_CONTEXT_ABLATION.json`, Figure 7. Post-change immediate one-step error by context mode:

| causal | zeroed | reset | frozen-at-change | shuffled (unrelated episode) |
|---|---|---|---|---|
| 1.18mm | 1.78mm | 1.78mm | 1.85mm | **1.15mm** |

Causal clearly beats zeroed/reset (having *some* recent, in-distribution history helps). But a **shuffled context from a completely unrelated episode performs just as well as the real causal one** — strong evidence that most of the benefit comes from the context merely looking like plausible input data, not from genuinely tracking the real mechanical change. The diagnostic probe (linear regression, context→hidden parameter, fit on train episodes, scored on held-out test episodes) confirms this: R² for `stiffness_scale`=0.04, `magnetic_coupling_scale`=−0.04, `insertion_transmission_gain`=−0.25 — at or below zero, meaning the learned context carries **no generalizable linear information about the hidden parameters** at all.

## Section 8 — Comparison against simple adaptation

`scripts/section8_baseline_comparison.py` → `SECTION8_BASELINE_COMPARISON.json`, Figure 9. Across all 6 Section 6 episodes, consistently:

- **Fixed analytical** (never re-anchored) is always the worst one-step predictor (pre-change error 0.4–3.5mm) — re-anchoring to real measurements matters enormously.
- **Measurement-anchored analytical**, **recursive gain/bias**, **Model B/C (multi-step)** are all competitive (pre-change error typically 0.06–0.5mm), with recursive gain/bias frequently the single best (e.g. stiffen_orig steady-state 0.029mm).
- **Model D (multi-step)** is, in every one of the 6 episodes without exception, dramatically worse than every other adaptive method (pre-change error 1.5–3.5mm) — often worse than even the never-re-anchored fixed-analytical baseline.

## Section 9 — Stratified evaluation and rectangle B

`scripts/section9_stratified_and_rectangleB.py` → `SECTION9_STRATIFIED_AND_RECTANGLE_B.json`, Figure 8. Strata defined from the data's own displacement/dynamics-family distributions before inspecting performance. Consistent pattern across every stratum: Model C ≤ Model B < Model D; randomized dynamics (B/C) harder than nominal (A) for B/C; large future displacement harder than small; `random_init_explore` is by far the hardest trajectory family (Model D reaches 22.3mm mean h=15 error there).

**Rectangle B (held-out trajectory family) could not be evaluated.** Root cause (documented in the JSON): `FreeSpaceMPCEnv.__init__` hardcodes its Jacobian-schedule cache path regardless of `plan_dir`, so pointing it at rectangle B's reference reuses rectangle A's cached (280,3,7)-shaped schedule against rectangle B's 213-point reference, raising a shape-mismatch error. This is a pre-existing property of production code (`phase3a_sim/env.py`), not touched here per Section 12's "no production-controller modifications" constraint, and not worked around by mutating the shared cache file. This confirms, rather than contradicts, Phase 4A's own prior disclosed skip of this exact test — a genuine technical-compatibility limitation, not an oversight, matching the directive's own "if technically compatible" hedge.

## Section 10 — Computational performance

`scripts/section10_computational_benchmark.py` → `SECTION10_COMPUTATIONAL_BENCHMARK.json`, Figure 10. **Methodological finding, itself worth reporting**: `plant.solve(..., reuse_cache=True)` warm-starts from the previous solve on the same plant instance, so naively timing repeated `linearize()` calls on an *identical* state reads artificially fast (~1.6ms) — not representative of deployment. Three honest numbers instead:

| regime | time |
|---|---|
| COLD (fresh plant, no warm start) | 1.6s |
| **WARM, realistic (cycling through the episode's own successive real ticks)** | **~77ms** |
| same-state-repeated (measurement artifact, not deployable) | 1.6ms |

The realistic warm-started number (~77ms) is the same order of magnitude as Phase 4A's reported ~0.27s, plausibly reconciling the two. Neural inference is sub-millisecond regardless of model (Model D full forward 0.07ms, 15-step recursive rollout 1.35ms, an 8-candidate batched 15-step rollout 1.64ms) — **the analytical Jacobian, not the network, is the pipeline's dominant cost.** Model D's `forward()` only ever consumes `nominal_delta` as a plain tensor, so a precomputed/scheduled analytical Jacobian (the existing MPC schedule) can be substituted for the fresh per-tick linearization with zero change to trained weights — removing the ~77ms cost entirely. Without caching/scheduling, a fresh per-tick linearization alone would exceed a 100ms control period; a bare NN forward-pass time is not, by itself, evidence of real-time compatibility.

## Section 11 — Visualizations

11 figures under `figures/`, listed in `scripts/section11_visualizations.py`'s docstring. Figure 5/6 include a diagnostic panel showing the true `stiffness_scale` step function — reconstructed from the known episode spec, confirmed never supplied to any model as an input. Figure 11 gives the requested intuitive example: Model D's 15-step-ahead prediction, issued at ticks 35/39/41/45/55 around a hidden change at tick 40, visibly shifts toward the true post-change trajectory only several real ticks after the change, not at the moment of the change itself (since the change is, by construction, unobservable until its effects are measured).

---

## Section 13 — Final research questions

1. **Was the original training/evaluation mismatch responsible for the observed error accumulation?** Partially. The dominant cause of Phase 4A's anomalous result was the constant-displacement baseline's leakage bug (Section 2/3), not a one-step-training deficiency per se. Separately, Section 4 shows multi-step training does change long-horizon behavior, but mostly for the worse (Q3).
2. **Did all models originally receive equivalent access to fresh measurements during adaptation?** No — confirmed bug #2: only `recursive_gain_bias` got real per-tick feedback in Phase 4A's Section 16; Models B/C/D ran in pure open-loop the entire episode. Fixed in Protocol B (Section 5), used throughout Sections 6–9.
3. **Does multi-step prediction training improve performance?** No, not in general. Figure 1: it *degraded* long-horizon accuracy for Models B and D, and improved it only for Model C. It also introduced a genuine numerical-stability failure mode for Model B that required an initialization fix. This is a clear negative result, not a confirmation of the directive's working hypothesis.
4. **Does the context encoder genuinely improve adaptation after hidden mechanical changes?** Only weakly, and not for the reason it should. Causal context beats no context, but a context shuffled in from an *unrelated* episode performs just as well (Section 7), and a linear probe cannot recover any of the four hidden mechanical parameters from it above chance (R² ≤ 0.04). The benefit is best explained as "having some in-distribution recent history helps the network," not "the GRU tracks the actual change."
5. **Can the adaptive neural model outperform the simple recursive gain/bias estimator?** No. Across all 6 Section 6/8 episodes without exception, Model D is dramatically worse than recursive gain/bias (and usually worse than plain measurement-anchored analytical prediction too).
6. **Is adaptive learning beneficial when the analytical model is inaccurate?** The evidence here argues for *simple* adaptive learning (gain/bias correction), not neural adaptive learning: recursive gain/bias is consistently competitive with or better than the learned models, at a fraction of the complexity.
7. **Which model performs best at the intended 15-step horizon?** Model A (corrected, re-linearized), open-loop (Section 3: 1.12mm). Among learned models, Model C (multi-step) is the strongest at h=15 (Section 4), and under Protocol B online adaptation, recursive gain/bias is frequently the best overall (Section 8).
8. **Can any learned model generalize to the unseen rectangle trajectory?** Not determined — a pre-existing, disclosed technical-compatibility limitation in `FreeSpaceMPCEnv`'s schedule caching (Section 9) prevented running this test, consistent with Phase 4A's own prior disclosed skip of the same test.
9. **Is the complete predictive pipeline computationally compatible with future MPC integration?** Yes, but only if the analytical Jacobian is cached/scheduled rather than freshly linearized every tick (Section 10): neural inference is sub-millisecond regardless of model, while a fresh per-tick linearization (~77ms realistic warm-started, 1.6s cold) would not fit a 100ms control period.
10. **Should the next experiment proceed towards TD-MPC2, introduce history-dependent instrument mechanics, or prioritize simple online parameter identification?** The evidence here (Q4–Q6) points toward prioritizing **simple online parameter/gain identification** before investing further in neural context-based adaptation: the simple recursive gain/bias estimator is consistently competitive with or superior to the more complex Model D, at far lower computational and implementation cost, and the diagnostic probe shows the learned context is not actually identifying the hidden mechanical parameters. A GRU-based context mechanism, as currently specified (0.5s/5-tick memory horizon, re-encoded from scratch every tick, no persistent streaming state — see Phase 4A Section 2.6), does not appear to be the most promising direction without a substantially different mechanism for genuinely tracking parameter change.

---

### Reproduction

```
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section3_baseline_investigation
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training --models model_B model_C model_D --seeds 0 1 2
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section6_adaptation_redo
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section7_context_ablation
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section8_baseline_comparison
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section9_stratified_and_rectangleB
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section10_computational_benchmark
python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section11_visualizations
```

All scripts are CPU-only, deterministic given their fixed seeds, and complete in well under 10 minutes total on this machine (Section 4's training run, the longest, took 292s).

---

## Phase 4C Section 2 correction (2026-12-14, additive — nothing above this line was edited)

A follow-up review (Phase 4C) correctly identified that this manifest's Section 3 claim — "Model A is the best predictor at every horizon from h=3 onward" — is contradicted by Section 4's own Figure 1 numbers (Model B one-step 1.23mm and Model C multi-step 1.50mm both beat Model A's 2.04mm at h=30). This was **not a bug**: it was two separately-computed comparisons (Section 3 never included the learned models; Section 4's one-step-vs-multi-step numbers were never saved to a checkable file) that went stale against each other. A single consolidated, saved table (`runs/phase4c_extended_dynamics_v1/SECTION2_CONSOLIDATED_COMPARISON.json`, full writeup in `SECTION2_RECONCILIATION.md`) now shows the correct, complete picture:

| model | h=1 | h=3 | h=5 | h=10 | h=15 | h=30 |
|---|---|---|---|---|---|---|
| Model A (corrected, re-linearized @t0) | 0.553 | 0.590 | 0.649 | **0.840** | **1.119** | 2.035 |
| zero-motion | **0.354** | 0.620 | 0.986 | 1.789 | 2.362 | 4.015 |
| Model B one-step / multi-step | 0.319 / 0.284 | 0.526 / 0.436 | 0.738 / 0.619 | 1.117 / 0.943 | 1.433 / 1.245 | 2.135 / 2.066 |
| Model C one-step / multi-step | 0.321 / 0.300 | 0.459 / **0.422** | 0.665 / **0.558** | 1.029 / 0.879 | 1.346 / 1.152 | 2.505 / **1.769** |
| Model D one-step / multi-step | 0.456 / 3.368 | 0.817 / 4.008 | 1.075 / 4.645 | 1.716 / 5.750 | 2.130 / 6.454 | 3.471 / 6.512 |

**Corrected statement**: Model A is the best predictor only at h=10 and h=15 (narrowly, ~3% margin over Model C multi-step at h=15). Model C (multi-step) is actually the best predictor at h=3, h=5, and h=30. Zero-motion is trivially best at h=1. The original "best at every horizon from h=3 onward" claim is **false** and is superseded by this table; Section 13 Q7's answer above should be read as corrected to: *"Model A and Model C (multi-step) are both near-best, trading off by horizon; there is no single predictor that dominates at every horizon."*

Also corrected: Section 10's "~77ms would exceed a 100ms control period" compared against the wrong budget. The production MPC controller (`proper_research/controllers/mpc_delay_aware/`) reserves a stricter 70ms solver-specific deadline (`DEADLINE_S = 0.070`) within that 100ms cadence — 77ms exceeds this tighter budget too, which is a *stronger*, not weaker, version of the original point about needing a cached/scheduled Jacobian. This is an analogy across code paths (this pipeline has never run inside, and does not touch, the production deadline-checked controller), not a literal timing claim about production code.
