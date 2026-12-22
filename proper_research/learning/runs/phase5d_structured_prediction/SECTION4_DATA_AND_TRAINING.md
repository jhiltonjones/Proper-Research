# Phase 5D Section 4 — Data audit, bounded dataset, splits, bounded training

Script: `phase5d_structured_prediction/scripts/section4_generate_and_train.py`
Data: `runs/phase5d_structured_prediction/section4_dataset_and_training.json`

## 4.1 Existing dataset audit (conclusion: none reusable, see Source Audit §2.12)

No persisted, action-conditioned transition dataset compatible with the corrected plant and
V2-reward free-space task exists anywhere under `runs/`. A small, explicitly bounded, fresh
dataset was generated instead — not a large new campaign (Phase 2's scale was tens of
thousands of samples; this is 1,464).

## 4.2 A real bug found and fixed during data generation (reported, not hidden)

The first generation attempt directly overrode `DelayAccumulator.c_hist`/`L` after
`env.reset()` to diversify starting insertion/joint configuration, but never refreshed
`GuidewireTrackingEnv`'s cached `_last_obs`/`_last_priv` (only ever set inside `reset()`/
`step()`, confirmed by direct reading). This made the FIRST recorded "present tip" of every
episode stale — reflecting the PRE-override configuration, not the actual overridden one —
producing a spurious, large fake "displacement" at tick 0 of every episode (observed: max
displacement 64.7mm in the first, buggy run, vs. a genuine 4.9mm max after the fix). **Fix**:
one real, discarded zero-action `env.step()` immediately after the override, forcing a fresh
`_build_observation()` at the correct configuration before any transition is recorded.
Episodes where this resync step itself terminates/fails are discarded outright (an infeasible
override, not a real dynamics observation).

## 4.3 Bounded generation budget (recorded before training, not tuned afterward)

60 episodes requested × 35 ticks = up to 2,100 transitions; insertion sampled uniformly in
**25–90mm** (the directive's target band) per episode; joint config perturbed ±0.4 rad around
the benchmark task's own reference start (same order of magnitude as the existing planner's
own candidate-sampling std, 0.5); actions drawn from a 50/50 mixture of small-Gaussian and
large-uniform draws (for action-magnitude coverage), accel-clipped to the real `ActuatorLimits`
relative to the actually-applied previous action. **45/60 episodes kept** (15 discarded: either
the resync step itself failed/terminated, or the episode ran fewer than 5 ticks before a real
termination) → **1,464 transitions**.

## 4.4 Coverage report (measured, not assumed)

| Axis | Coverage |
|---|---|
| Insertion length | 24.9–89.2mm; **99.7% of transitions fall inside the directive's 25–90mm target band** |
| Magnet position (base frame) | x∈[-469,235]mm, y∈[-492,387]mm, z∈[-674,260]mm |
| Magnet dipole direction | all 3 components span a wide range (e.g. x∈[0.45,1.00]) — genuinely varied orientation, not a single fixed direction |
| Tip deformation (1-tick displacement norm) | 0.003–4.9mm, mean 0.43mm |
| Action magnitude (joint velocity norm) | 0.004–0.154 rad/s |
| Mechanical parameter variation | **None** — `ENVIRONMENT_A_NOMINAL` fixed throughout (stiffness_scale=1.0, magnetic_coupling_scale=1.0); not varied in this phase, per the Source Audit §2.9 |

Episode-level splits (not window/tick-level — no leakage): **31 train / 6 val / 8 held-out
test** episodes (exact episode-ID lists in the JSON's `episode_split_ids`).

## 4.5 Training budget (recorded before training)

2-hidden-layer, 64-unit tanh MLP (same family as the existing `BeamShapeModel`/M3), **one-step
MSE loss only** — see §4.7 for why no multi-step curriculum was used. 3 seeds (0,1,2; weight
init only, same data), full-batch Adam, max 300 epochs, early-stop patience 20 on validation
loss. No hyperparameter search was run.

## 4.6 One-step results, and the input-sufficiency ablation

| Variant | Test MAE (mm) | vs. predict-zero-displacement baseline (0.267mm) |
|---|---|---|
| Anchored (present tip + FK pose), seed 0 | 0.276 | **slightly worse** |
| Anchored, seed 1 | 0.275 | slightly worse |
| Anchored, seed 2 | 0.279 | slightly worse |
| No-anchor ablation (M3-absolute style, same data/architecture) | 0.277 | slightly worse |

**At one-step (0.1s), single-tick granularity, neither the anchored nor the no-anchor variant
beats the trivial "nothing moved" baseline**, and the two variants are statistically
indistinguishable from each other. This is a genuinely different picture from the motivating
hypothesis in Source Audit §2.6 (that anchoring would help, following Phase 3F's post-hoc
anchoring result on a frozen M3) — the true one-tick displacement signal here (mean 0.43mm)
is apparently too small, relative to this bounded dataset's size and noise, for either input
structure to produce a measurable improvement over doing nothing. **The input-sufficiency
question is therefore answered: present-tip anchoring, specifically, is not established as
necessary or sufficient here** — the dominant limitation at this timescale appears to be
signal-to-data-size, not input structure.

## 4.7 Free-running multi-step evaluation (open-loop, never trained on a multi-step loss)

Per the directive's explicit instruction ("Do not assume multi-step training will help;
earlier phases found otherwise"), **no multi-step training curriculum was used** — the model
above (seed 0) is evaluated open-loop (feeding back its own prediction, never the ground
truth) against the analytical Jacobian baseline (`linearize`, re-linearized once per episode)
and a trivial "hold" (predict no motion at all) baseline, on the 8 held-out test episodes'
actual recorded action sequences:

| Lead time | Structured model (mm) | Analytical Jacobian (mm) | Hold baseline (mm) |
|---|---|---|---|
| 1 | 0.090 | **0.0003** | 0.062 |
| 5 | 0.730 | **0.038** | 0.673 |
| 15 | 1.700 | **0.168** | 1.534 |

**The analytical Jacobian is 9–260x more accurate than the structured learned model at every
lead time tested, and the structured model is consistently, slightly WORSE than the trivial
hold baseline at every lead time** — reproducing, with a freshly-trained, displacement-
anchored model built from explicitly FK-derived inputs, the same qualitative finding Phase 3F
reported for the older, absolute-shape M3 (§2.6). **This directly answers the directive's own
framing question: giving the model explicit physical structure (FK-derived magnet pose/dipole
inputs, never asking it to rediscover kinematics) does not, by itself, let it beat a simple
local linearization in this modest-deflection, free-space regime** — consistent with, not
contradicting, the prior M3 finding, and now shown not to be an artifact of M3's specific
absolute/non-anchored design.

**Note on the apparent tension with Phase 4D**: Phase 4D Section 6.1 found one-step-only
training catastrophic for its own BP/DP models (recurrent, persistent internal state carried
across many steps) and required a full multi-step curriculum. That section's SAME dataset also
found its memoryless model_B baseline (closer in spirit to this phase's stateless, externally
FK-anchored predictor) *beat* both curriculum-trained persistent models on nominal accuracy.
Both findings are reported for context; this phase follows the current directive's explicit
instruction (no multi-step training) rather than Phase 4D's BP/DP-specific recipe, since the
model classes differ materially (no internal hidden state carried here).

## Reproduction

```
PYTHONPATH=. python3 proper_research/learning/phase5d_structured_prediction/scripts/section4_generate_and_train.py
```
Seeded throughout (data generation rng seed 12345, split seed 0, training seeds 0/1/2).

## Reproducibility caveat (found in §7, appended 2026-12-21)

While building Section 7's held-out closed-loop evaluation, replaying this section's exact
`generate_dataset()` recipe (same RNG seed 12345, same sequential `env.reset(seed=ep)` order,
same override/resync-discard rule) in a **separate process run** reproduced a **different**
resync outcome for at least one episode id (7) than this section's own recorded
`episode_split_ids.test_episode_ids` lists it as (recorded there as kept; failed resync on
replay). The declared RNG (`np.random.default_rng(12345)`) controls the override draw itself,
but something else in the plant/env/solver pipeline that the resync check depends on is not
fully determined by that RNG alone, so the SAME numeric episode id is not guaranteed to
reproduce the SAME physical starting condition or discard outcome across separate runs. This
does not change this section's own in-process results above (generated and evaluated within
one run, internally consistent) — it means `test_episode_ids` should not be assumed
externally replayable byte-for-byte in a fresh process, which is why Section 7 builds its own
independently-seeded (seed 999, ids >= 60) held-out set rather than attempting to exactly
reproduce this section's recorded split from a new process.

## Task status

Task #199 complete. Proceeding to §5 (explicit objective wiring + critic contract check).
