# Phase 3F — Apply the verified forward-model correction and re-establish the free-space MPC–RL simulation baseline

2026-12-14 directive. Builds directly on Phase 3E
(`runs/phase3e_model_reconciliation/PHASE3E_MANIFEST.md`), which located
but did not apply a one-line bug in
`proper_research/learning/phase3a_sim/plant.py`'s
`NonlinearFreeSpacePlant.solve()`: it computed the correct magnet pose
`p7` via forward kinematics but called `self.model.solve(state7, ...)`
instead of `self.model.solve(p7, ...)`. This phase **applies** that fix
and repeats every affected experiment against the corrected simulator.

No RL training. No hardware execution. No production-controller
modification. No change to magnetic calibration, beam stiffness,
geometric constraints, or physical parameters. No contact modelling. No
tuning of gamma or any other controller parameter. No previous run
overwritten; nothing committed.

## Part 1 — the fix, applied

`plant.py`'s `NonlinearFreeSpacePlant.solve()` now calls
`self.model.solve(p7, commit=commit, reuse_cache=reuse_cache)` (was
`self.model.solve(state7, ...)`), with a comment pointing back to this
manifest and PHASE3E_MANIFEST.md. Nothing else in the method changed;
`commit`/`reuse_cache` behaviour is untouched.

**Regression suite, run against the fixed plant:**
- `test_delay_model.py`: 4/4 PASS, unaffected (delay-model logic never touches the plant's solve() call).
- `test_env_regression.py`: 7/7 PASS. One test (`test_episode_completion`) needed a correction: its 2026-12-13 Phase 3B assertion encoded the BUGGY plant's own behaviour (a TCP-workspace geometric-violation termination at tick 150, 44° posture drift) as "the correct" outcome. With the fix applied, the SAME plan/policy/seed now runs the full 212-tick reference to a clean truncation -- max joint posture deviation from q0 drops to ~10.2°, magnet-workspace margin stays positive (min ≈+0.19m) throughout. The original assertion is preserved in the docstring, not deleted, as evidence the fix changed something real; the test now asserts the corrected behaviour.
- New permanent suite `test_plant_fix_regression.py` (6 tests, all PASS), covering exactly what Part 1 asked for:
  1. `model.solve()` receives the FK-derived `p7`, confirmed `!= state7`, at 5 distinct magnet/insertion configurations (spied via a monkeypatched `model.solve`).
  2. `plant.solve().tip_r_m` matches `adapter.forward_output()` (the offline-planning entry point) to 1e-6m at those same 5 configurations.
  3. Perturbing a single joint by 0.25rad moves the FK magnet pose by ~207mm and the beam tip by ~7.3mm -- both solver inputs respond correctly and consistently.
  4. `get_state`/`restore_state`/`predict_sequence`/`evaluate_candidate_sequence` remain mutually consistent (a restore-then-repredict roundtrip reproduces the same trajectory to 1e-12m; `evaluate_candidate_sequence`'s own cost matches an independent recomputation).
  5. Interleaving two different candidate evaluations (A, B, A) through `predict_sequence(predictor="plant")` reproduces A's trajectory exactly both times -- no mutable-cache cross-contamination.
  6. The OLD buggy call (`model.solve(state7,...)`, reproduced locally in the test only -- `plant.py` itself is never touched by this test) disagrees with the adapter by >0.3mm at all 5 sampled states, demonstrating that reintroducing the bug would be caught by test 2.

## Part 2 — Phase 3E documentation corrections (appended, not edited away)

Two corrections appended directly to `PHASE3E_MANIFEST.md`:

1. **~95% → ~65%.** Two places in that manifest said fixing the argument "closes ~95% of the error at every tick tested" -- that figure came from a narrow 6-tick-per-run spot check (its own Part 2 table) and overstated the effect. The load-bearing number, from the full cross-run validation (38 evenly-strided ticks/run across all four 2026-11-24 runs), is **~65% mean-error reduction and ~65-70% max-error reduction**, not ~95%. Both instances are now followed by an explicit correction note; neither was silently edited.
2. **`insertion_m` provenance, traced rather than assumed.** `proper_research/hardware/online/advancer_sink.py`'s `AdvancerSink` is a pure open-loop, command-integrating actuator interface: `submit_rate()` integrates `rate*dt` into a software accumulator; it never reads a position sensor. The reader thread does parse optional firmware step-count telemetry (`_steps_reported`), but that value is **never used to correct** the accumulated position anywhere in the class -- it is diagnostic-only. So `insertion_m`/`insertion_length_m` as logged is a commanded/integrated estimate, **not an independently sensed physical insertion**, despite separate position and rate fields existing in the same log row. This means a systematic stepper bias (slip, backlash, an `mm_per_step` calibration offset) would be invisible to every comparison in this and the prior manifest. Flagged as a plausible, unconfirmed contributor to the residual discrepancy investigated in Part 7 below -- `rig_calibration`'s dipole-axis value is unrelated and untouched.

## Part 3 — reference-trajectory revalidation

Both references compared against the plan's own `desired_position_m` (never substituted) and `achieved_position_m`, using the CORRECTED simulator. **Frame note**: the plan's `desired_position_m`/`achieved_position_m` are stored in the model's own rig ("r") frame, not the beam-base frame `plant.solve()` also returns -- confirmed directly (`tip_r_m` matches both to ~1e-11m at sample 0); all comparisons below use `tip_r_m` accordingly, not `tip_base_m`.

| Reference | n samples | buggy mean err vs desired | **fixed mean err vs desired** | fixed max err vs desired | mean lateral excursion from straight (genuine bending) | max lateral excursion |
|---|---|---|---|---|---|---|
| (A) `rectangle_10x15mm_skipglobal_basecorrected_2026-11-03` | 213 | 5.17mm | **0.038mm** | 0.046mm | 5.16mm | 10.58mm |
| (B) `rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24` | 280 | 7.02mm | **0.039mm** | 0.069mm | 7.00mm | 13.84mm |

**The original ~10.6mm discrepancy (A) and ~13.8mm discrepancy (B) fully disappear** -- the corrected simulator reproduces the plan's own desired/achieved tip positions to ~0.04mm (solver-tolerance level), not ~5-10x worse. Both paths carry genuine, non-trivial magnetic bending (mean lateral excursion from the straight/undeformed tip: 5.2mm (A), 7.0mm (B); never near-zero -- minimum excursion 0.23mm (A)/0.47mm (B), both at the very start of the path where insertion is shortest). Zero solver failures on either reference. Confirms both references are valid, physically meaningful bending trajectories for Part 4's closed-loop baseline, and that the corrected simulator -- not a substituted self-reference -- reproduces the offline planner's own stored results.

## Part 4 — closed-loop MPC baseline, corrected plant

Two configs, both gamma=0/N=15/dt=0.1s/delay_samples=2 (unchanged, no tuning), run against reference (A):

| Config | Magnet-exclusion QP constraint | Completion | Termination | Tracking mean/RMS/max (mm) | Max joint posture deviation | Min magnet-workspace margin | Min magnet-to-beam-base distance | Solver infeasibilities | Solve time mean/max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 1: original Phase 3A | off | 100% (212/212) | clean truncation, reason=`none` | 0.192 / — / — mm | **10.2°** | +0.190m | 274.6mm (unconstrained) | 0 | 1.70 / 3.03 |
| 2: + production insertion-anchor's magnet-exclusion (233mm keep-out) | on | 100% (212/212) | clean truncation, reason=`none` | 0.192mm (identical) | **10.2°** (identical) | +0.190m | 274.6mm, margin **+41.6mm** (enforced, never binds) | 0 | 1.75 / 5.33 |

**The previously-reported 44° posture drift and the TCP/magnet-workspace violation (margin going negative) do NOT persist** with the corrected plant, under either config. Both configs are numerically identical in tracking/posture because the magnet never comes within 41.6mm of the 233mm exclusion boundary on this reference -- the constraint is honestly reported as enforced-but-never-binding here, not fabricated as consequential. `insertion_state_anchor_weight` in the production "insertion_anchor" runner defaults to 0.0 (its own "restored to 0" comment), so it contributes nothing to config 2 either; the magnet-exclusion sphere is config 2's only real addition. Per-row OSQP active-constraint-set detail is not exposed by the existing `AnalyticalDelayAwareMPC` wrapper (disclosed, not worked around); every constraint that IS tracked (magnet/TCP workspace box, joint/insertion box, and, for config 2, the magnet-exclusion sphere) has its per-tick margin in `part4_mpc_baseline_corrected.json`'s `_series`, which shows none of them ever binds on this reference.

## Part 5 — Phase 2 M3 re-evaluation (NOT retrained)

Four predictors compared at 7 representative ticks (10/50/90/120/150/180/205) of reference (A), horizons 1/3/5/10/15/30, identical initial states/delay histories/command sequences for all:

| Predictor | H1 mean err | H5 mean err | H15 mean err | H30 mean err | Directional cosine (typ.) |
|---|---|---|---|---|---|
| Corrected nonlinear plant | 0 (ground truth) | — | — | — | — |
| Existing analytical Jacobian | ~0.00mm | ~0.01mm | ~0.02mm | N/A (bound to MPC's own N=15 horizon) | ≈1.0 |
| M3 learned (absolute) | 0.3-10.6mm | 0.4-10.7mm | 0.3-10.8mm | 0.3-10.9mm | moderate-to-poor at later ticks |
| M3 learned (measurement-anchored) | 0.0-0.3mm | 0.0-1.2mm | 0.1-3.3mm | 0.1-8.1mm | better than absolute, degrades with horizon |

**The analytical Jacobian is now far more accurate than M3 at every horizon it can reach** (sub-0.1mm vs several mm) -- a reversal from Phase 3A's own framing of M3 as a candidate improvement on the analytical predictor; with the bug fixed, the analytical predictor's local linearization tracks the TRUE corrected plant almost exactly over this horizon range, consistent with the existing README §14 finding that "the existing analytical Jacobian stays near-perfectly directional." Measurement anchoring still reliably helps M3 (lower error than absolute at every tick/horizon checked), reproducing Phase 3A's qualitative finding. All 7 representative ticks fell inside the Phase 2 `free_space_v1` "main" (in-distribution) sampling band (magnet-to-beam-base distance 276-293mm, vs. the documented `extrap_close` 90-120mm / `extrap_far` 550-850mm bands) -- this specific reference never leaves M3's training envelope, so no in/out-of-distribution contrast is available from this trajectory alone; Phase 2's own existing extrapolation reports (`runs/free_space_v1/`) remain the source for that split and were not re-derived here.

## Part 6 — candidate-ranking repeat, corrected plant as reference

Same 8-candidate set (mpc/hold/zero/3 perturbations/2 alt-orientation), same identical cost definition, 7 representative ticks, horizon 10:

| Evaluator | Top-1 agreement w/ plant | Top-3 overlap (of 3) | Mean Spearman ρ | Mean cost regret (abs, m²) | Regret in displacement-equivalent (√regret) |
|---|---|---|---|---|---|
| Analytical | **100%** (7/7) | 3.0/3 | 0.98 | 0.0 | 0.0mm |
| M3 absolute | 0% | 1.6/3 | 0.46 | 5.6e-6 | ≈2.4mm |
| M3 anchored | 0% | 1.6/3 | 0.39 | 6.2e-6 | ≈2.5mm |

No tick was near-tied (best vs. 2nd-best plant cost within 5%) in this sample -- the "mpc" candidate was the plant's own top-1 choice at all 7 ticks, by a clear margin. **The analytical predictor now reliably selects the best candidate outright** (a reversal of Phase 3A's buggy-plant finding of only 14% top-1 agreement). M3 never matches top-1 exactly, but its absolute cost regret is tiny (≈2.4-2.5mm of displacement-equivalent cost, not the 10+mm of its raw position error at longer horizons) -- consistent with Phase 3A's original finding that a fast model can identify a genuinely good action without finding the exact minimum. **Methodological note**: the `improvement_over_random_frac`/`improvement_over_mpc_nominal_frac` relative metrics are ill-conditioned here (reported values in the thousands-of-percent range) because the denominator (the random/MPC candidate's own plant cost) is itself near-zero in this well-tracked free-space regime -- the absolute `cost_regret` numbers above are the reliable summary; the relative fractions are reported in the raw JSON for completeness but should not be read as literal percentages.

## Part 7 — full-tick hardware replay (every tick, not strided)

Every tick (not strided) of the three selection runs plus the held-out run, corrected plant (now live in `plant.py` itself, no local-only fix needed):

| Run | n ticks | Abs position error mean/max (mm) | **Relative deformation error** mean/max (mm) | Constant-offset-anchored error mean (mm) | Held out? |
|---|---|---|---|---|---|
| `...141140Z` (Phase 3D's) | 301 | 3.86 / 7.26 | **2.10** / 5.53 | 2.18 | no |
| `...142853Z` (cross-run) | 301 | 3.83 / 5.61 | **2.04** / 4.40 | 2.05 | no |
| `...143027Z` (cross-run) | 301 | 3.97 / 7.05 | **2.19** / 4.85 | 2.05 | no |
| `...135021Z` (**held out**) | 301 | 4.05 / 6.87 | **2.30** / 4.95 | 2.21 | **yes** |

This confirms, at full tick resolution (previously only 38 strided ticks/run), the ~3.9mm mean absolute error Phase 3E/3F Part 2 reported -- not an artifact of strided sampling. (Matches the manifest's earlier stride-8 numbers to within 0.1-0.2mm, as expected.)

**Residual-error decomposition (the requested investigation)**: relative deformation error (sim-vs-measured bending magnitude, isolated from any fixed offset) is **~2.1mm**, about HALF of the ~3.9mm absolute error. Subtracting each run's own constant mean (measured − predicted) offset vector -- a diagnostic check only, no parameter was fit into the model -- drops the mean absolute error to ~2.0-2.2mm, matching the deformation-only error almost exactly. **The two offset vectors are nearly identical across all four independent runs** (including the held-out one, never used to compute anything): roughly `[-2.8 to -3.0, +1.2 to +1.4, +0.35 to +0.50]mm` in every case. A highly reproducible, run-independent, near-constant bias of this kind is far more consistent with a **static calibration/frame offset** (e.g. the beam-base pose calibration, a camera-to-robot extrinsic, or a systematic stepper bias in the open-loop `insertion_m` estimate flagged in Part 2) than with a genuine nonlinear-model error, which would be expected to vary with configuration, not repeat nearly unchanged across four separate runs.

Camera-vs-joint measurement staleness (`camera_vision_age_s` vs `joint_sample_age_at_use_s`, both already logged in `path_follow.jsonl`) shows a real ~11-18ms mean differential across all four runs -- the joint sample used is consistently ~11-18ms staler than the camera frame in the same logged row. This is flagged, not ruled in: a timing lag of this kind would be expected to produce velocity-correlated error (larger during fast segments, smaller during slow ones), not the near-constant offset actually observed, so it is reported as a candidate but *not* the leading explanation for the dominant constant-offset component; it may still contribute to the remaining ~2mm deformation-only error or to the per-tick max spikes. No new physical parameter was fit to test or correct for either candidate cause -- both are reported as open, diagnosed-but-unresolved items for a future, explicitly-scoped calibration investigation, not acted on here.

## Part 8 — RL readiness assessment

**1. Does the corrected simulator now reproduce the original offline planner's magnetic bending?**
**Yes.** Part 3: corrected-simulator tip position matches the plan's own `desired_position_m`/`achieved_position_m` to ~0.04mm mean (vs. 5.2-7.0mm with the bug), with genuine, non-trivial magnetic bending on both references (5.2mm / 7.0mm mean lateral excursion from the straight/undeformed tip, never near-zero).

**2. Does the original MPC complete genuine bending trajectories without the previously reported artificial drift?**
**Yes.** Part 4: both configs complete 100% of the 212-tick reference with a clean truncation (no geometric-violation termination). Max joint posture deviation drops from the previously-reported 44° to ~10.2°; the magnet/TCP-workspace margin stays positive (min ≈+0.19m) throughout, never crossing zero as it did under the bug.

**3. Is M3 more accurate than Phase 3A suggested?**
**No, not in absolute terms.** Phase 3A's own M3 numbers were ALSO measured against the buggy plant as "ground truth" (its prediction-horizon and candidate-ranking scripts call `env.predict_sequence(predictor="plant")`/`evaluate_candidate_sequence`, which go through the same buggy `plant.solve()`). Re-measured against the corrected ground truth: M3-absolute's error is slightly WORSE, not better (H1 4.31mm→5.70mm, H15 4.86mm→6.40mm, H30 4.73mm→6.97mm). M3-anchored IS numerically better against the corrected ground truth (H1 0.46mm→0.085mm, H15 3.82mm→1.14mm) -- but this reflects anchoring cancelling M3's absolute bias well once the reference it anchors to is itself correct, not an improvement in M3's own learned dynamics.

**4. Can M3 predict useful nonlinear future motion beyond the local analytical Jacobian approximation?**
**No, not in the regime tested here.** The existing analytical Jacobian is now dramatically MORE accurate than M3 at every horizon it can reach (mean error 0.001-0.014mm vs. M3's 5.7-6.4mm, roughly 2-3 orders of magnitude) -- a full reversal of Phase 3A's framing. All evaluated states were in-distribution for M3 (magnet-to-beam-base distance 276-293mm, inside the documented "main" training band) and within the analytical Jacobian's valid small-deflection linearization range; M3 offers no demonstrated advantage here. Whether M3 would add value in a regime where the local linearization genuinely breaks down (closer-range/high-deflection, or far-field/weak-deflection) was not tested in this phase and is not claimed either way.

**5. Can M3 reliably rank candidate command sequences?**
**Not reliably at top-1** (0% agreement with the corrected plant, vs. the analytical predictor's 100%), **but its choices are not bad** -- mean absolute cost regret ≈2.4-2.5mm of displacement-equivalent cost, not catastrophic. The analytical predictor is strictly better at this task in the tested regime (100% top-1, zero regret, same inference cost).

**6. Is the corrected simulator suitable for a bounded RL pilot?**
**Yes, with one disclosed caveat.** Physics now reproduce genuine, correctly-signed bending consistent with the offline planner (Part 3) and the live closed-loop behaviour is sensible, without artificial drift (Part 4); zero solver failures across every evaluation in this phase. Caveat: Part 7 found a small (~2-4mm), highly reproducible constant offset between the corrected simulator and real camera-measured hardware across all four independent runs tested -- diagnosed but not root-caused or corrected here (no new parameter was fit). This is a real, outstanding sim-to-real gap that should be resolved before results are transferred to hardware, though it does not block a simulation-only RL pilot restricted to the free-space regime validated in this phase (magnet-to-beam-base distance roughly 270-295mm, modest 5-14mm lateral bending).

**7. Should the initial RL value function be trained directly against the corrected simulator, or using M3-assisted rollouts?**
**Directly against the corrected simulator** (the nonlinear plant for ground truth, the existing analytical Jacobian -- not M3 -- as the fast surrogate wherever one is needed, e.g. for cheaper rollout steps or reward shaping). M3 currently adds no measured benefit over the analytical predictor, which is now both far more accurate (point 4) and already ~230x faster than a full nonlinear solve (unchanged from Phase 3A's own finding on relative speed). Revisit M3's role only if a future RL exploration regime pushes states outside the analytical Jacobian's valid local range (e.g. much closer to the magnet or near a geometric constraint), where a learned nonlinear model could plausibly outperform a local linearization -- not demonstrated or claimed here.

**Overall recommendation**: the corrected simulator is sound and ready for a bounded, free-space-only RL pilot in the regime validated by this phase. Before any broader-envelope or hardware-facing use: (a) root-cause the ~2-4mm constant sim-to-real offset found in Part 7 (candidates: beam-base/camera extrinsic calibration, or the open-loop `insertion_m` estimate's systematic stepper bias flagged in Part 2 -- neither confirmed), and (b) re-run Part 5/6's predictor comparison in a close-range or high-deflection regime before relying on the analytical Jacobian there, since its near-perfect accuracy here is specific to the modest-deflection free-space regime tested.

## Part 9 — deliverables

**Corrected simulator and tests** (in place, not under this run directory):
- `proper_research/learning/phase3a_sim/plant.py` (the fix; sha256 `1498d204ae01...` at time of writing)
- `proper_research/learning/phase3a_sim/scripts/test_plant_fix_regression.py` (new, 6 permanent regression tests)
- `proper_research/learning/phase3a_sim/scripts/test_env_regression.py` (existing suite, test 6 corrected with an appended docstring explaining why; 7/7 pass)

**This directory** (`runs/phase3f_corrected_baseline/`):
- `PHASE3F_MANIFEST.md` -- this file
- `part3_reference_revalidation.{json,png}` -- Part 3
- `part4_mpc_baseline_corrected.{json,png}` -- Part 4 (both configs)
- `part5_prediction_horizons_corrected.{json,png}` -- Part 5
- `part6_candidate_ranking_corrected.{json,png}` -- Part 6
- `part7_full_tick_hardware_replay.{json,png}` -- Part 7

**Reproduction** (from the repo root, with `PYTHONPATH=.`):
```
python -m proper_research.learning.phase3a_sim.scripts.test_env_regression
python -m proper_research.learning.phase3a_sim.scripts.test_delay_model
python -m proper_research.learning.phase3a_sim.scripts.test_plant_fix_regression
python -m proper_research.learning.phase3a_sim.scripts.phase3f_revalidate_references
python -m proper_research.learning.phase3a_sim.scripts.phase3f_mpc_baseline
python -m proper_research.learning.phase3a_sim.scripts.phase3f_prediction_horizons
python -m proper_research.learning.phase3a_sim.scripts.phase3f_candidate_ranking
python -m proper_research.learning.phase3a_sim.scripts.phase3f_full_tick_hardware_replay
python -m proper_research.learning.phase3a_sim.scripts.phase3f_plots
```
Each uses `env.reset(seed=0)` or an explicit RNG seed; re-running reproduces the numbers in this manifest exactly (confirmed by two independent runs of Part 4 during this phase).

**Explicit RL-readiness decision**: see Part 8. Summary: **proceed with a bounded free-space RL pilot against the corrected simulator**, using the existing analytical Jacobian (not M3) as the fast surrogate; root-cause the Part 7 sim-to-real offset before any hardware-facing claim.

## Preservation

No file under `runs/phase3a_v1/`, `phase3b_diag/`, `phase3c_diag/`, `phase3d_diag/`, or `phase3e_model_reconciliation/` (other than the two appended corrections above, clearly marked as 2026-12-14 additions) was modified or overwritten. No production controller, `rig_calibration.py` value, magnetic calibration, beam stiffness, or geometric constraint value was changed -- `plant.py`'s fix only corrects which argument reaches an existing, unmodified solver call. No RL training was performed. No hardware was executed. Nothing in this phase was committed to git (per standing instruction); `plant.py`, the new test file, and the six `phase3f_*.py` scripts remain uncommitted working-tree changes alongside the rest of the `rl_train` branch's existing uncommitted state.
