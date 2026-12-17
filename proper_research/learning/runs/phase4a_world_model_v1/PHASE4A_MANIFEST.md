# PHASE 4A MANIFEST — Learning adaptive predictive dynamics for the magnetic guidewire (free-space, no contact)

Branch: `rl_train`. Repository root for all paths below: `proper_research/`.
No hardware execution, no production-controller changes, no commits made by this work. Builds on the Phase 3F-corrected simulator (`proper_research/learning/phase3a_sim/plant.py`).

## Provenance and reproduction

- Base commit (working tree, `rl_train` branch, built on but did not modify): `c3f85e9b02bfe550f5751df8604f15a396041e82`. This phase's own files were never committed (per directive).
- Python 3.12.9; `torch` 2.15.0 (CPU only — `torch.cuda.is_available() == False`, confirmed), `numpy` 2.5.1, `scipy` 1.18.0, `matplotlib` 3.11.0.
- Reproduction, in order, all with `PYTHONPATH=<repo root>`:
  1. `python -m proper_research.learning.phase4a_world_model.scripts.audit_simulator_dynamics`
  2. `python -m proper_research.learning.phase4a_world_model.scripts.verify_randomization_knobs`
  3. `python -m proper_research.learning.phase4a_world_model.scripts.generate_transition_dataset --n-episodes 370 --out main_v1` (resumable; re-running with the same `--out` continues from its checkpoint)
  4. `python -m proper_research.learning.phase4a_world_model.scripts.analyze_dataset_coverage main_v1`
  5. `python -m proper_research.learning.phase4a_world_model.scripts.train_models`
  6. `python -m proper_research.learning.phase4a_world_model.scripts.evaluate_horizons`
  7. `python -m proper_research.learning.phase4a_world_model.scripts.section16_adaptation_experiment`
  8. `python -m proper_research.learning.phase4a_world_model.scripts.benchmark_latency`
  9. `python -m proper_research.learning.phase4a_world_model.scripts.make_plots`
- Dataset seeds are deterministic (`--seed-offset`, default 0; episode `seed = seed_offset + episode_index`). Training seeds: 0, 1, 2 (hardcoded in `train_models.py`). Section 16 seeds: 100, 101, 102 (hardcoded in `section16_adaptation_experiment.py`).
- All source files: `proper_research/learning/phase4a_world_model/{envs,models,scripts}/*.py` (16 files). All result artifacts: `proper_research/learning/runs/phase4a_world_model_v1/` (9 checkpoints, 4 figures, 7 JSON result files, this manifest, plus `datasets/{pilot_v1,pilot_v2,main_v1}/`).

## 0. Scope actually delivered vs. the full directive

This is a **bounded initial investigation**, consistent with the directive's own repeated instruction not to scale up chasing a favourable result. Concretely, relative to the full 20-section directive:

- Dataset: 370 episodes / **19,798 transitions** (directive's pilot target was ~2,000; the initial training budget was 20,000-50,000 — this lands at the low end of that range, chosen after profiling the pilot at ~34ms/transition and finding generation runtime and solver reliability (0 failures) supported it).
- Models: small MLP/GRU (128 hidden units, 1 GRU layer, context dim 8), trained up to 150 epochs with early stopping, 3 seeds each — deliberately modest, CPU-only (no CUDA in this environment).
- Reference (B) (`rectangle_13x19p5mm_3sided...`) was **never used anywhere in dataset generation or training** — reserved untouched, per Section 14's explicit instruction. It was not run even for a final held-out-trajectory-family figure this phase (Figure #12 of Section 18 is explicitly skipped, not faked) — a disclosed scope reduction, not an oversight.
- Predicted outputs: **tip 3D displacement only**. Full beam-shape (node-position) prediction, curvature/tangent auxiliary outputs, and uncertainty estimation were NOT implemented this phase (Section 12's "investigate auxiliary outputs" — not pursued; flagged as future work in Section 9 below).
- Section 11's reward/actor/critic/planner/replay-buffer components are **interface stubs only** (`models/world_model_interfaces.py`) — they raise `NotImplementedError` and are never called. Only the dynamics-learning/physical-prediction components are actually implemented and trained.
- Dipole-direction (magnet orientation) diversity in the dataset is modest (~8-9 degree mean pairwise angle even after widening the orientation_sweep family) — see Section 4 below. This limits how strongly conclusions here generalize to large magnet-orientation changes specifically.

## 1. Simulator dynamics audit (Section 4)

Script: `scripts/audit_simulator_dynamics.py`. Output: `SECTION4_AUDIT_FINDINGS.json`.

Two claims tested on the Phase-3F-corrected `NonlinearFreeSpacePlant`:

1. **Warm-start/history independence**: the same target state7, reached via two different 8-step approach paths plus a cold (no-reuse-cache) solve, converged to the same equilibrium at three tested configurations (small/moderate/larger bend). Max disagreement **< 0.0004mm** — within solver tolerance. **No hysteresis or multi-stability artifact from warm-starting** in this free-space regime.
2. **Markov sufficiency of the actuator/delay pipeline**: two `DelayAccumulator` instances diverged in their `c_hist` tails, were forced to share the same last-3-commanded-joint-vectors state, and then produced **bit-identical** future rollouts (0.0 disagreement) regardless of the older, now-discarded history. The full `c_hist` list is *not* required; the last `delay_samples + 1` commanded joint vectors, `L`, and `previous_input` are Markov-sufficient.

**Explicit report, as the directive requires**: the free-space beam itself has **no intrinsic history-dependent mechanical behaviour** in this simulator. What exists is: (B) a quasistatic nonlinear equilibrium mapping (state7 -> shape), re-solved at every tick; (D) a pure kinematic 2-sample (200ms) transport delay on the 6 joint commands, undelayed insertion; (C) numerical solver warm-starting, verified history-independent (category A, genuine physical dynamics — friction, hysteresis, buckling, transient/inertial deformation — is **absent**, confirmed, not merely unexamined); (E) no measurement-delay model (Phase 3F's ~15-45ms real camera/joint staleness is not simulated). This simulator cannot, and does not, teach a model friction, hysteresis, buckling, or transient deformation, because none of those phenomena are present in it. Any claim in this manifest about a model "learning changing mechanical behaviour" refers only to the synthetic stiffness/coupling perturbations injected in Section 8, never to any of the absent phenomena above.

## 2. Transition-learning environment (Sections 5-7)

`envs/observation_types.py` (`ObservableState`, `PrivilegedState`, `TaskInfo`, `Phase4ATransition`) and `envs/world_model_env.py` (`Phase4AWorldModelEnv`), wrapping the existing `FreeSpaceMPCEnv` without modifying it.

- **Action space (Section 6)**: confirmed unchanged from the existing convention — a 7-dim *velocity* `[qdot_1..qdot_6 (rad/s), Ldot (m/s)]`, integrated via the existing `DelayAccumulator` (2-sample joint delay, undelayed insertion), `CONTROL_PERIOD_S=0.1`. Not re-derived; `ACTION_CONVENTION` constant documents this in code.
- **Coordinate frame (Section 7)**: all spatial observable/privileged fields (`magnet_pos_rel_base_m`, `dipole_dir_rel_base`, `measured_tip_rel_base_m`, `node_positions_rel_base_m`) are expressed in the beam-base frame via the existing `BeamBaseFrame.point_to_base`/`vector_to_base`, never the absolute robot frame. `dipole_dir_rel_base` is a continuous unit vector (no Euler/sign discontinuity).
- **get_state()/restore_state() verified**: round-tripped exactly (0.0mm difference) for a fixed action; a tiny (~1.6e-6 rad) mismatch was observed only when the action itself came from the *stateful* analytical MPC controller re-queried after a restore — an already-documented, inherited limitation of the underlying `FreeSpaceMPCEnv` (OSQP warm-start is not part of saved/restored state), not a defect introduced here.
- `evaluate_candidate_sequences()` verified non-contaminating across candidates (each restores the saved state before evaluating the next).

## 3. Domain randomization (Section 8)

`envs/dynamics_randomization.py` (`DynamicsRandomizationConfig`, `DynamicsOverrideContext`, environments A/B/C) and `scripts/verify_randomization_knobs.py` -> `SECTION8_KNOB_VERIFICATION.json`.

Every knob was verified to produce a genuine, reversible physical change before use (not assumed):

| Knob | Mechanism | Verified effect |
|---|---|---|
| `stiffness_scale` | wraps `model.Kinv_fun` (compliance) | 0.6x/1.5x -> 1.8-2.6mm tip shift at a moderate-bend test state; exact revert |
| `magnetic_coupling_scale` | scales `model.m_body` | 0.6x/1.5x -> 2.0-2.2mm tip shift; exact revert |
| beam-base XY offset | `resolve_experiment(initial_poses=...)` | 20mm injected offset -> 19.8mm tip shift (near 1:1, as expected for a frame translation) |
| `delay_samples` | `DelayAccumulator` field | 0 vs 4 samples -> clearly different `q_phys()` after 3 ticks |
| insertion transmission gain / bias | observable-layer arithmetic | by construction |

**Scoping decision, disclosed**: beam-base-offset randomization is **excluded from the routine per-episode sweep** in Environments B/C (held at 0 there) because it requires reconstructing the whole plant (~1.3s measured per construction) and invalidates the existing reference trajectories' `desired_position_m`. It remains verified and available; a future phase could afford it with a batched-by-pose (not per-episode) reconstruction strategy.

Three families: **A** (nominal, no randomization), **B** (episode-level: ±30% stiffness/coupling, ±5mm insertion offset, ±10% transmission gain, ±3mm estimation bias, small measurement noise — all held constant within an episode), **C** (within-episode: a mid-episode stiffness step-change, 0.85-1.15x pre-change to a deliberately large 0.5-0.75x post-change — a proxy for "changing instrument/environment interaction," never claimed to be a validated physical friction/contact model). All B/C ranges are explicitly labeled synthetic stress-test ranges, not independently experimentally validated.

## 4. Dataset (Section 9)

Scripts: `scripts/generate_transition_dataset.py`, `scripts/analyze_dataset_coverage.py`. Data: `datasets/main_v1/` (370 episodes, 19,798 transitions, **0 solver failures**, all terminated cleanly — none truncated by constraint violation). `datasets/pilot_v1/`, `datasets/pilot_v2/` preserved as the profiling runs that preceded it.

Trajectory families: `mpc_rect_A` (analytical-MPC-tracked rectangle reference, dyn A/B), `smooth_curve` (multi-sine joint+insertion), `insertion_ramp` (extension then retraction, near-zero joint motion), `orientation_sweep` (wrist-dominant q4/q5/q6 motion, isolating magnetic steering from pure insertion), `random_init_explore` (perturbed initial joint config), `within_episode_change` (dynamics family C). Counts: mpc_rect_A=111, smooth_curve=93, orientation_sweep=74, insertion_ramp=37, within_episode_change=37, random_init_explore=18.

Coverage (`datasets/main_v1/coverage_report.json`): joint range per axis 0.3-0.63 rad; insertion 17-40mm; magnet position spans roughly -390 to +176mm (X), -179 to +176mm (Y), -141 to +120mm (Z) in base frame; tip excursion from each episode's own start: mean 3.6mm, p90 7.9mm, max 31.6mm, only 9.2% of ticks near-zero (<0.5mm) motion — the dataset is not dominated by near-static samples. Mechanical parameter coverage (dyn=B episodes): stiffness_scale realized range ~0.78-1.27, magnetic_coupling_scale ~0.82-1.29, consistent with the configured ±30% range.

**Disclosed limitation**: dipole-direction diversity is modest — mean pairwise angle between sampled dipole directions across the dataset is **~8-9 degrees**, even after widening `orientation_sweep`'s amplitude and adding a third wrist-adjacent joint (q4) mid-phase (8.1 deg -> 8.6 deg, a negligible improvement). Most trajectory families keep the magnet's overall orientation roughly similar; only the dedicated orientation_sweep episodes vary it meaningfully, and they are a minority of the dataset. This was investigated and is reported honestly rather than chased further with more parameter tuning (per the directive's explicit instruction not to iterate indefinitely for a favourable number) — it limits how strongly any conclusion here generalizes to large magnet-orientation changes specifically, and is flagged as a concrete target for a future, orientation-focused data campaign (Section 9 recommendation, see Section 10 below).

## 5. Models (Section 10) and training (Section 13)

`models/analytical_jacobian_baseline.py` (Model A), `models/transition_models.py` (Models B/C/D + simple baselines), `scripts/train_models.py`. Checkpoints: `checkpoints/model_{B,C,D}_seed{0,1,2}.pt`. Full results: `SECTION10_13_TRAINING_RESULTS.json`, training curves: `SECTION13_TRAINING_CURVES.json`, normalization stats: `normalization_stats.json`.

**Model A** (analytical Jacobian baseline): NOT a reuse of the production reference-schedule-coupled `AnalyticalBeamJacobianProvider` (which assumes a reference trajectory this free-exploration dataset doesn't have). Instead, a fresh, schedule-independent local linearization: chain rule `d(tip)/d(state7) = d(tip)/d(p7) @ d(p7)/d(state7)`, where `d(tip)/d(p7)` is the model's own closed-form/implicit-differentiation Jacobian (`model.jacobian_tip_pose7`, ~0.27s/call) and `d(p7)/d(state7)` is a cheap finite-difference of the pure forward-kinematics map (no solver call). Frozen once per rollout window (episode start), consistent with Section 15's open-loop definition. Verified against the true nonlinear solve: 0.13mm error for a small joint perturbation, growing (as expected for any local linearization) to 2.87mm for a large one.

**Models B/C/D**: all take the same 23-dim `ObservableState` flat vector + 7-dim action (Section 14: equivalent information across models). Model C/D's analytical nominal term is deliberately computed on an **unrandomized** plant (never given the episode's true hidden stiffness/coupling), mirroring what a real deployed analytical controller would compute — it does not know the hidden domain-randomization parameters, by the same Section 8 rule that forbids giving them to any model as an observation. Model C's residual head is zero-initialized (verified: reproduces the analytical baseline exactly at init). Model D's GRU context encoder consumes only observable (obs, action, nominal-model-residual) history, never ground truth.

**One-step results** (held-out test episodes, n=1781 ticks, mean 3D tip error):

| Model | mean 3D err (mm) |
|---|---|
| Model A (analytical) | **0.299** |
| baseline: recursive gain/bias | 0.293 |
| Model D (adaptive residual) | 0.319 ± 0.007 (3 seeds) |
| Model C (physics residual) | 0.331 ± 0.016 |
| Model B (pure learned) | 0.391 ± 0.050 |
| baseline: constant displacement | 0.446 |

**Finding, reported honestly**: on one-step prediction, the existing analytical Jacobian baseline is already competitive with or better than every learned model at this phase's scale, and a trivial recursive gain/bias correction matches it almost exactly. None of the learned models beat Model A on one-step accuracy in this dataset.

## 6. Horizon evaluation (Section 15, open-loop definition A)

Script: `scripts/evaluate_horizons.py`. Output: `SECTION15_HORIZON_EVALUATION.json`. 34 held-out test episodes, recursive open-loop rollout (model's own prior prediction feeds the next step; no future measurements), horizons 1/3/5/10/15/30 ticks (0.1-3.0s):

| Model | h=1 | h=3 | h=5 | h=10 | h=15 | h=30 |
|---|---|---|---|---|---|---|
| Model A (analytical) | 0.22 | 0.21 | 0.25 | 0.40 | 0.52 | **1.15** |
| baseline: constant displacement | 0.25 | 0.38 | 0.32 | 0.39 | 0.34 | 0.43 |
| Model B | 0.39 | 0.33 | 0.37 | 0.53 | 0.70 | 0.90 |
| Model D | 0.29 | 0.40 | 0.51 | 0.87 | 1.20 | 1.88 |
| Model C | 0.31 | 0.50 | 0.72 | 1.14 | 1.70 | **3.37** |

(all mm, mean 3D tip error at that horizon)

**Finding, reported honestly — and genuinely counterintuitive**: Model A (frozen-linearization analytical prediction) remains the single best predictor at every tested horizon. The physics-informed residual models (C, D) accumulate error *faster* than either the pure-analytical or the pure-learned model under open-loop recursive rollout — Model C in particular degrades to 3.37mm at 30 steps, worse than everything else tested, including the naive constant-displacement baseline (0.43mm at 30 steps). Model D's history/context mechanism measurably reduces this compounding relative to C (1.88mm vs 3.37mm at h=30) but does not eliminate it. A plausible mechanism (not independently confirmed this phase): the one-step-trained residual networks learn to correct small one-step analytical errors, but under recursive open-loop rollout their own correction errors compound multiplicatively against the already-small nominal term, whereas the constant-displacement baseline's error stays roughly bounded because the underlying motion is locally close to constant-velocity across this dataset's smooth action sequences. This is flagged as a concrete finding for Section 20 and a target for a future phase's multi-step/open-loop training objective (Section 13 describes but this phase did not have time to run open-loop recursive *training*, only one-step training with open-loop *evaluation* — see Section 9 recommendations below).

## 7. Primary adaptation experiment (Section 16)

Script: `scripts/section16_adaptation_experiment.py`. Output: `SECTION16_ADAPTATION_EXPERIMENT.json`. Three conditions (3 seeds each, 100-tick episodes, smooth multi-sine action sequences, hidden stiffness step at tick 40): **stiffen** (1.0x -> 1.4x), **soften** (1.0x -> 0.6x), and a **no-change control** (stiffness held at 1.0x throughout). Recovery criterion, predefined before any test episode was run: error returns to within 1.5x its own pre-change mean and stays there for >= 5 consecutive ticks.

| Model | Condition | pre-change mean (mm) | post-change immediate (mm) | steady-state (mm) | recovery ticks (3 seeds) |
|---|---|---|---|---|---|
| Model A (analytical) | stiffen | 2.62 | 3.91 | 2.21 | 0, 0, 20 |
| Model A | soften | 2.62 | 4.83 | 3.48 | 8, 0, 17 |
| Model A | **no-change control** | 2.62 | — | **2.37** | — |
| baseline: recursive gain/bias | stiffen | 1.44 | 1.41 | 2.22 | 0, 0, 0 |
| baseline: recursive gain/bias | soften | 1.44 | 2.22 | 2.72 | 2, 13, 0 |
| baseline: recursive gain/bias | **no-change control** | 1.44 | — | **2.31** | — |
| Model B (learned) | stiffen | 1.11 | 2.95 | 3.24 | 8, 12, 12 |
| Model B | soften | 1.11 | 1.84 | 4.44 | 0, 22, 7 |
| Model B | **no-change control** | 1.11 | — | **3.42** | — |
| Model C (physics residual) | stiffen | 2.19 | 4.04 | 10.62 | 0, None, None |
| Model C | soften | 2.19 | 4.64 | 8.62 | None, None, None |
| Model C | **no-change control** | 2.19 | — | **9.85** | — |
| Model D (adaptive residual) | stiffen | 2.23 | 3.87 | 9.67 | 0, 3, 18 |
| Model D | soften | 2.23 | 4.27 | 7.71 | 3, None, 18 |
| Model D | **no-change control** | 2.23 | — | **8.83** | — |

**The no-change control is the critical, decisive result here** — it is precisely what Section 16 asks it to detect: false adaptation / confounded degradation. Models C and D drift to a steady-state error of **8.8-9.9mm over the no-change control's 100 ticks, with NO hidden parameter change at all** — essentially indistinguishable from their steady-state error in the stiffen/soften conditions (8.6-10.6mm). This means Models C and D's apparent post-change degradation is **not meaningfully attributable to the hidden stiffness change** — it is dominated by the same open-loop recursive error-compounding problem already identified in Section 15's horizon evaluation (Model C alone reached 3.37mm by 30 steps; by 100 steps in this longer episode it compounds far further). Model B shows a smaller but qualitatively similar confound (no-change steady-state 3.42mm vs. stiffen/soften steady-states of 3.24-4.44mm — barely distinguishable). **Only Model A and the non-neural recursive gain/bias baseline show a clean, interpretable signature**: a clear post-change error spike (1.4-1.9x the pre-change mean) followed by recovery to a steady-state close to (recursive gain/bias) or near (Model A) the pre-change level, with no comparable drift in the no-change control. Recursive gain/bias recovers fastest and most consistently (0, 0, 0 ticks under stiffening — because the threshold is already satisfied before 5 ticks accumulate given measurement-driven per-tick updates).

**Section 16's headline finding, reported honestly**: at this phase's scale, **no neural model (B, C, or D) demonstrates genuine, cleanly-attributable adaptation to the hidden mechanical change** — their behavior after a real change is statistically indistinguishable from their behavior with no change at all, because a larger, unrelated open-loop compounding-error problem swamps the (much smaller) adaptation signal Section 16 was designed to isolate. The simple, non-neural recursive gain/bias estimator is both more accurate and more interpretable than any of the learned models at this specific task. This directly matches Section 15's independent finding (physics-residual models degrade fastest under open-loop rollout) and strengthens confidence that the cause is the one-step-only training objective (Section 13), not an artifact of the adaptation experiment's specific design.

## 8. Compute feasibility (Section 17)

Script: `scripts/benchmark_latency.py`. Output: `SECTION17_LATENCY_BENCHMARK.json`. CPU only (`torch.cuda.is_available() == False`, confirmed). Median single-query (batch=1) latency: Model B ≈ Model C (fused analytical+residual, no history) well under 0.1ms; Model D (GRU context encoder) ≈0.07ms. At batch=128 (candidate-sequence evaluation), Model D ≈0.15ms median. All three models are far below the existing controller's 100ms control period even at large candidate-batch sizes — inference cost is not the bottleneck for any future real-time integration. **Caveat, per the directive**: these are single-inference-call timings only; feature construction, multi-step rollout composition, and the analytical nominal term's own (not-batched-in-this-benchmark) cost are not included, so this does not by itself establish full-pipeline real-time feasibility.

## 9. Visualizations (Section 18)

Script: `scripts/make_plots.py`. Output: `figures/` (4 PNG files, covering 7 of the directive's 12 requested figures — see §0's disclosed scope reductions for the 5 skipped).

- `fig01_fig04_combined.png` — Fig 1 (true vs. predicted tip trajectory, lateral Y-Z plane, one representative held-out nominal episode) + Fig 4 (nominal-vs-varied mechanical-condition error, all 4 models). Visually confirms the numeric findings: Model D's open-loop trajectory diverges substantially from the true path over the episode; Model C already shows elevated error even under purely nominal conditions (2.60mm vs. Model A's 0.56mm and Model B's 0.40mm on this specific episode), and all four models degrade further under domain-randomized (varied) conditions.
- `fig03_error_vs_horizon.png` — Fig 3 (Section 15 horizon curve). The clearest single figure in this phase: Model A and the constant-displacement baseline stay flat/shallow out to 3s; Models C and D grow steeply and near-linearly; Model B sits between.
- `fig05_fig06_fig07_combined.png` — Figs 5/6/7 (Section 16). The middle and right panels show per-tick error with NO visible change in slope at the dotted "hidden change" line for any model — the decisive visual evidence behind Section 16's "no cleanly-attributable adaptation" finding.
- `fig11_latency.png` — Fig 11 (Section 17 latency bars by model and batch size).

**Skipped, disclosed (not fabricated)**: Fig 2 (predicted beam shape — no model in this phase predicts full shape, only tip position), Fig 8 (latent context evolution — would need a dedicated extraction/PCA pass over Model D's GRU hidden state, not done this phase), Fig 9/10 (error vs. insertion length / vs. bending magnitude — not computed as dedicated figures, though the underlying per-transition data needed for them already exists in `datasets/main_v1/episodes.pkl` for a future pass), Fig 12 (held-out trajectory-family generalization — reference (B) was deliberately never touched this phase, per Section 14, so there is no result to plot).

## 10. Final decision (Section 20)

1. **Can we accurately learn the transition dynamics of the magnetic guidewire?** Partially, and only under tight conditions. One-step prediction is accurate for all models (0.3-0.45mm mean error), but **none of the learned models (B, C, D) beat the existing analytical Jacobian** at this task even on one step, and all three degrade substantially faster than the analytical baseline under multi-step open-loop rollout. "Learning the dynamics" in the sense of *replacing* the analytical predictor is not demonstrated; in the sense of *matching* it with a differently-structured model, partially (Model D comes within ~7% of Model A on one-step accuracy).

2. **Is the analytical predictor still the best model under nominal conditions?** **Yes, clearly**, at every horizon tested (1-30 steps / 0.1-3.0s) and in the one-step comparison. This is the single most robust finding in this phase.

3. **Does the residual architecture improve prediction under model mismatch?** **No, not as trained here.** Models C and D (residual architectures) have the *worst* multi-step and long-episode accuracy of any model tested, including under domain-randomized (mismatched) conditions — their own open-loop error compounding dominates whatever benefit the residual term provides. The hypothesis motivating Model C/D's design (residual correction helps under mismatch) is not supported by this phase's results; if anything the data argues against the specific architecture and one-step training objective used here, not against the general idea.

4. **Does history-based adaptation genuinely identify changing mechanical behaviour?** **Not demonstrated.** Section 16's no-change control shows Model D's post-change degradation is statistically indistinguishable from its baseline (no-change) degradation. The history/context mechanism measurably *reduces* Model C's compounding problem (Model D's steady-state error is consistently lower than Model C's across all three Section 16 conditions: ~7.7-9.7mm vs. ~8.6-10.6mm), suggesting the GRU context encoder is doing *something* useful, but not cleanly attributable to genuine hidden-parameter inference as opposed to generically dampening compounding error.

5. **How quickly does the adaptive model recover after a hidden parameter change?** The recovery-ticks metric is not meaningfully interpretable for Models C/D given finding #4 (no clean change-locked signal to recover from). For Model A and the non-neural recursive gain/bias baseline, recovery was fast and consistent (0-20 ticks, i.e. 0-2 seconds) — but Model A requires no "recovery" mechanism at all (it has no learned state to perturb), and recursive gain/bias is the most consistent (0,0,0 ticks for stiffening).

6. **Does the improvement generalize to unseen trajectories and mechanical conditions?** Not assessed this phase in the form the directive requests — the held-out trajectory family (reference (B)) was never generated this phase (§0, §9). Generalization to unseen *mechanical* conditions (dyn=B test episodes, same trajectory families as training) was assessed (Fig 4): all models degrade under varied conditions, with no model showing resilience the others lack.

7. **Can the model predict meaningful future beam deformation over a 15-step horizon?** Model A: yes, 0.52mm mean error at 15 steps (1.5s) — accurate and useful. Models B/C/D: degraded (0.70/1.70/1.20mm respectively) — Model B remains usable-ish, Models C/D are substantially worse than simply using the existing analytical predictor.

8. **Are the learned dynamics suitable for TD-MPC2 integration?** Not as currently trained. The interface stubs in `models/world_model_interfaces.py` are structurally ready (ObservationEncoder/LatentDynamics/PhysicalDecoder map cleanly onto Models B/C/D's existing structure), and inference latency is far below the 100ms control budget even at large candidate batch sizes (Section 17) — so there is no *architectural* or *computational* barrier. The barrier is the open-loop multi-step accuracy problem (#1, #3): a planner sampling candidate action sequences and scoring them with Model C or D's current one-step-trained weights would be scoring against a model whose errors compound badly over exactly the horizons (several hundred ms to seconds) a real planner needs.

9. **What physical phenomena remain absent from the simulator and therefore cannot yet be learned?** Per Section 4's audit: friction, hysteresis, buckling, and transient/inertial deformation are **not present** in this simulator at all (confirmed, not merely unexamined) — nothing trained or evaluated this phase can be claimed to represent learning any of those phenomena. The only "mechanical change" learnable or testable this phase is the synthetic stiffness/magnetic-coupling perturbation injected via Section 8's `DynamicsOverrideContext`, explicitly labeled as a stress-test proxy, not a validated physical mechanism.

10. **What is the smallest justified next phase?** Not a new architecture or a bigger dataset. The evidence points specifically at the **training objective**: every learned model here was trained on one-step targets only and evaluated (Sections 15/16) under open-loop multi-step/long-episode rollout — exactly the mismatch Section 13 anticipated ("Compare one-step vs multi-step training... Include open-loop recursive prediction training") but this phase did not have time to run. The smallest justified next step is to **add multi-step/open-loop recursive-rollout training losses** (already specified, not yet implemented, in Section 13) to Models C and D specifically, and re-run exactly the same Section 15 horizon evaluation and Section 16 adaptation experiment already built here, before touching model size, dataset size, or architecture. If multi-step training does not close the gap to Model A, that is itself an important, reportable result about this architecture class's suitability for this problem — not a reason to scale up further. Orientation-diversity data augmentation (§4's disclosed limitation) is a secondary, smaller follow-up.

---

## 11. PHASE 4B CORRECTIONS (2026-12-14, additive — nothing above this line was edited)

A follow-up review correctly identified that **this manifest's own Section 6 claim — "Model A (frozen-linearization analytical prediction) remains the single best predictor at every tested horizon" — is contradicted by its own table**:

| | h=1 | h=3 | h=5 | h=10 | h=15 | h=30 |
|---|---|---|---|---|---|---|
| Model A | 0.22 | 0.21 | 0.25 | **0.40** | **0.52** | **1.15** |
| constant displacement | 0.25 | 0.38 | 0.32 | **0.39** | **0.34** | **0.43** |

The constant-displacement baseline is **better** than Model A at h=10 (0.39 < 0.40), h=15 (0.34 < 0.52), and h=30 (0.43 < 1.15), verified directly against `SECTION15_HORIZON_EVALUATION.json` (unchanged, re-read, numbers confirmed exact). The "best at every horizon" claim was wrong and has not been edited away — it is corrected here, additively, per the review's explicit instruction.

**Root cause, investigated and confirmed (not merely suspected)**: the constant-displacement baseline, as implemented in `recursive_rollout.py:84` (`prev_delta = true_delta`, where `true_delta` is read directly from the dataset's ground-truth tip positions at **every tick of the rollout**, not just the first), is **not actually open-loop**. It receives a fresh real measurement every single tick and simply repeats the last one — a privileged, receding-horizon-style baseline mislabeled as a Section-15 open-loop comparator. Every other row in that table (Model A, B, C, D) genuinely never sees a ground-truth tip measurement after tick 0. This is an unequal-information-access bug, not evidence that naive persistence beats physics-based prediction. A full investigation, corrected baselines (zero-motion and a genuinely causal constant-velocity predictor), and a re-run comparison are in Phase 4B's `runs/phase4b_adaptive_prediction_v1/` (see `SECTION3_BASELINE_INVESTIGATION.md` there for the full account, and `SECTION15_HORIZON_EVALUATION_CORRECTED.json` for the re-run numbers).

**A second, independent, more consequential bug was found during the same review's required implementation audit**: Section 16's adaptation experiment (`section16_adaptation_experiment.py`) builds Model D's (and B's and C's) rolling history from the model's **own predicted residual**, never the actual post-tick ground-truth residual — meaning Models B, C and D ran in pure open-loop for their *entire* 100-tick Section-16 episode, in every condition, including after the hidden stiffness change. Only the recursive-gain/bias baseline ever received a real measurement after tick 0 in that experiment. This means Section 16, as run, could not have detected genuine neural adaptation even if the trained models were capable of it — the finding "no neural model shows a change-locked adaptation signal" is **confounded by this bug** and is corrected, not reaffirmed, pending a genuine online-adaptation re-run (Phase 4B Section 5/6, `scripts/protocol_b_online_adaptation.py` and `SECTION16_ADAPTATION_EXPERIMENT_REDO.json`). The independent evidence that Models C/D compound error badly even with **no** hidden change (the no-change control, Section 7 of this manifest) remains valid on its own terms — that part of the original finding is not affected by this bug, since it never depended on cross-tick measurement feedback.

**A third, smaller issue**: the analytical nominal-physics term (Model A, and the nominal component inside Models C/D) was built from `privileged.true_insertion_m` everywhere in Phase 4A's code, not the observable `insertion_obs_m` a real deployed controller would actually have — a genuine privileged-information leak for domain-randomized (dyn=B/C) episodes specifically (zero effect on dyn=A, where the two are numerically identical). Magnitude quantified in Phase 4B's `SECTION2_IMPLEMENTATION_AUDIT.md`.

**Was the table pooled or nominal-only?** Pooled — `evaluate_horizons.py`'s `test_i[:40]` draws from a stratified split across *all three* dynamics families (A/B/C), not a nominal-only subset. A nominal-only vs. randomized-only breakdown was not computed in Phase 4A and is added in Phase 4B (Section 9 stratification).

Full detail, corrected code, and re-run results: `proper_research/learning/runs/phase4b_adaptive_prediction_v1/PHASE4B_MANIFEST.md`.
