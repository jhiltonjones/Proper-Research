# Phase 4D Section 6 — Matched Training of Model BP and Model DP

**This document fully supersedes an earlier version of itself.** The first
training run reported here was built on two real implementation bugs,
caught and fixed in place during this phase (not hidden — see 6.0 below for
the full account, since the diagnostic trail is itself informative). Every
number in this document is from the corrected run.

Scripts: `phase4d_persistent_dynamics/scripts/section6_matched_training.py`
(final training run); throwaway methodology-selection scripts used along the
way are not checked into the repo's scripts dir, but their JSON outputs are
preserved in this run directory for the record
(`SECTION6_METHODOLOGY_SELECTION.json` → first, buggy pass;
`SECTION6_METHODOLOGY_SELECTION_V2.json` → after fixing bug 1 only;
`SECTION6_METHODOLOGY_SELECTION_V3_BATCHED.json` → after fixing bug 2 too,
the one actually trusted). Data: `runs/phase4c_extended_dynamics_v1/datasets/full`
(dataset **L**). Split: `runs/phase4c_extended_dynamics_v1/SECTION9_SPLIT_ASSIGNMENT.json`,
reused unchanged — train=710 episodes / 73,381 transitions, val=159,
test=255 (test_short ≤40mm n=39 episodes, test_long >40mm n=107 episodes).

## 6.0 Two bugs found and fixed during this section (full account)

**Bug 1 — sparse context grounding.** The first draft of `rollout_episode`
grounded the real persistent context in a genuine measured residual only
**once per K-tick training window**, not once per tick. At the multi-step
curriculum's larger stages (K=10, K=15) this meant the context-update
mechanism was exercised during training at only 1/10th–1/15th the density
it is exercised at evaluation time (which always grounds every tick,
matching deployment). Fixed in `persistent_dynamics.py`: a new `_ground_step`
helper is now called once per **tick** (not once per window) inside
`rollout_episode`'s inner loop, decoupling the grounding cadence from the
loss-window size K entirely. All 6 of Section 5's regression tests were
re-run after the fix and still pass.

**Bug 2 — dying-ReLU network collapse (far more consequential).** The first
full training run (and the first two methodology-selection passes) called
`opt.step()` after **every single K=1 training window** — effectively batch
size 1, ~73,000 un-averaged stochastic gradient steps per epoch. This is
dramatically noisier than Phase 4B/4C's own `train_stage`, which batches
32–64 windows before every step. The result, confirmed by direct inspection
of all 6 trained checkpoints from that run: the second hidden layer of
**both** BP's and DP's head network had exactly **zero active units for
every input tried** (random, in-distribution, varying context, varying
obs/action — all identical). Both networks had collapsed to a **constant
output** (literally equal to the final layer's bias, nothing else) within
the first epoch or two of training, completely independent of any input.
This single bug explained every strange result that had been observed up to
that point:
- DP's residual being numerically identical to Model A's own analytical
  prediction to 3+ significant figures (because DP's "residual" was a fixed
  constant ≈0, so `DP ≈ nominal_delta + 0 ≈ Model A`).
- BP underperforming the memoryless model_B baseline at every horizon
  (because BP's "prediction" was a fixed constant delta vector applied at
  every tick, a crude straight-line extrapolation, not a real learned
  dynamics function).
- The Section 7 context ablations showing **bit-for-bit identical**
  predictions regardless of whether the context came from the correct
  episode, an unrelated episode, a matched-but-different-mechanics donor,
  or was just the zero vector — because the network's output didn't depend
  on *any* input, context included.
- The first two methodology-selection experiments (`_V1`/`_V2` JSON files)
  both finding one-step-only training "better" than the full multi-step
  curriculum — an artifact of both regimes collapsing to the same
  near-constant degenerate solution, with one-step-only simply collapsing
  slightly faster/cleaner, not because one-step training is genuinely
  better suited to this architecture.

A second, related factor compounded this: unlike DP (which gets a
zero-initialized final layer for free because it is a physics-residual
model), the fully-learned BP had no such protection. **Phase 4B's own
Section 4 notes already documented this exact failure mode** for its
memoryless Model B (no physics anchor): default init under recursive
multi-step BPTT drove validation MSE to 1e7, then 5.8e17, then NaN by K=5/
K=10, fixed there by zero-initializing the final layer so the model starts
from "predict no motion" rather than an unconstrained random function.

**Fixes applied** (`persistent_dynamics.py`, `section6_matched_training.py`):
1. `rollout_episode` gained `backward_only`/`loss_scale` parameters so a
   caller can accumulate gradients over a **batch of episodes** (32,
   matching Phase 4B/4C's own `batch_size`) before one `opt.step()`/
   `clip_grad_norm_` call, instead of one step per single transition.
2. **Both** BP and DP now get a zero-initialized final head layer (BP had
   the identical "no physics anchor" property Phase 4B's Model B has, and
   needed the identical documented fix).
3. Per-curriculum-stage learning-rate decay, `1e-3 / K`, matching Phase
   4B's own `stage_lr` — longer BPTT horizons are more unstable at a fixed
   LR.

After both fixes, direct inspection of the (newly) trained checkpoints
confirms the networks are alive: the second hidden layer has active units
for varied inputs (not uniformly zero), and `model(x, context=c1) !=
model(x, context=c2)` for different context vectors, by a non-trivial
margin. See 6.3 for how this changed the substantive results.

## 6.1 Methodology selection (validation only, per the directive) — final, trusted pass

With both bugs fixed, methodology selection was re-run a third time
(`SECTION6_METHODOLOGY_SELECTION_V3_BATCHED.json`; small subset, 150
train/60 val episodes, 5 epochs/stage, seed 0, held-out 15-step error as
the validation metric):

| config | val h=15 error (mm) |
|---|---|
| BP one_step_only + frozen | 3360.7 (unstable) |
| BP one_step_only + causal_hypothetical | 3360.7 (unstable) |
| BP full_curriculum + frozen | **28.0** |
| BP full_curriculum + causal_hypothetical | 108.8 |
| DP one_step_only + frozen | 13.4 |
| DP one_step_only + causal_hypothetical | 13.4 |
| DP full_curriculum + frozen | 5.30 |
| DP full_curriculum + causal_hypothetical | **5.12** |

The conclusion **flips entirely** once the two bugs are fixed: the full
multi-step curriculum now clearly wins for both models (this is the
expected, textbook result — matches why Phase 4B introduced the curriculum
in the first place: a model trained only on one-step targets has never
been exposed to its own compounding error and is unstable when chained
open-loop over 15+ steps, dramatically so for BP since it has no physics
term to fall back on). **Selected methodology: full curriculum
K=(1,3,5,10,15), frozen imagined context for BP, causal_hypothetical for
DP** (each model's own validation-preferred choice; the directive permits
this per-model flexibility).

This also retroactively explains why the *first two* methodology-selection
passes (bugs still present) found the opposite: a degenerate,
input-independent network reaches its (poor but stable-looking) fixed
output just as easily regardless of curriculum, so with both real training
dynamics masked by the bug, the noisier one-step regime happened to
"settle" slightly faster — a spurious signal with no connection to which
recipe is actually better for a working network.

## 6.2 Full training run (corrected)

Three seeds (0, 1, 2) × two models (BP, DP), full L train split (710
episodes / 73,381 transitions/epoch), full curriculum K=(1,3,5,10,15),
Adam with per-stage `lr=1e-3/K`, grad-norm clipping at 1.0, gradients
accumulated over batches of 32 episodes before each optimizer step, max 25
epochs/stage, early stopping patience 6 (reset at each new stage, matching
Phase 4B's `train_stage` convention). Checkpoints:
`checkpoints/{BP,DP}_seed{0,1,2}.pt` (overwrite the earlier, bugged
checkpoints). Raw results: `SECTION6_TRAINING_RESULTS.json`.

| model | seed | params | total epochs (all stages) | opt. steps | wall-clock | best val MSE (K=15 stage) |
|---|---|---|---|---|---|---|
| BP | 0 | 22,923 | 96 | 2,208 | 1,453s | 2.852e-05 |
| BP | 1 | 22,923 | 79 | 1,817 | 1,189s | 2.976e-05 |
| BP | 2 | 22,923 | 64 | 1,472 | 1,017s | 3.560e-05 |
| DP | 0 | 22,923 | 75 | 1,725 | 1,588s | 5.158e-05 |
| DP | 1 | 22,923 | 48 | 1,104 | 1,006s | 3.952e-05 |
| DP | 2 | 22,923 | 62 | 1,426 | 1,315s | 3.646e-05 |

"Total epochs" sums early-stopped epoch counts across all 5 curriculum
stages (e.g. BP seed 0: K=1→25, K=3→25, K=5→10, K=10→21, K=15→15 = 96 — see
`SECTION6_TRAINING_RESULTS.json` `curve` field for the full per-stage,
per-epoch breakdown for every seed/model). "Opt. steps" =
total `opt.step()` calls across all stages (≈⌈710/32⌉×epochs per stage,
summed). Training/validation curves for every stage are in the JSON's
`curve` list (tagged by `K` and `epoch`). Total wall-clock for all 6 runs:
7,813s (~2h 10m), run sequentially.

Unlike the earlier bugged run (where validation curves were flat/erratic
from epoch 0, consistent with a network that had already died), these
curves show **genuine, monotonically-decreasing training loss within each
stage** and a validation loss that rises predictably from stage to stage as
K grows (expected: longer open-loop horizons are intrinsically harder) --
the qualitative signature of a network that is actually learning, not one
that collapsed to a constant on step one.

## 6.3 Held-out test-set horizon error (corrected)

**[Corrected, Phase 5A Section 2A]** The test split is 155 episodes
total (710 train / 159 val / 155 test, confirmed against
`SECTION9_SPLIT_ASSIGNMENT.json`), not 255 as this section originally
stated — a transcription error (155 miswritten as 255), compounded by
also miswriting the short/long sub-counts as 39/107 instead of the
correct 40/115. The table below's own *numbers* were computed directly
from `split_of_episode_id`'s filter (not from the erroneous prose), so
are unaffected; only the surrounding text was wrong. Mean across 3 seeds,
3D tip displacement error from a fixed start (t0=10), mm, test_short
(≤40mm, n=40 episodes) / test_long (>40mm, n=115 episodes). **This table
reports mean 3D displacement error, not lateral RMSE — see the
correction below the table (Phase 5A Section 2B) for the genuine 15-step
lateral RMSE, which differs materially and is the directive's actual
primary selection criterion.**

| model | short h1 | short h15 | short h30 | long h1 | long h15 | long h30 |
|---|---|---|---|---|---|---|
| **BP** (this run) | 0.15 | 2.35 | 4.10 | 0.34 | 4.55 | 8.14 |
| **DP** (this run) | 0.16 | 2.54 | 5.01 | 0.28 | 4.79 | 9.11 |
| Model A (analytical, Phase 4C convention) | — | 1.81 | 3.81 | — | 4.96 | 8.08 |
| model_B (Phase 4C, memoryless, full curriculum) | 0.15 | 1.63 | 2.85 | 0.40 | 3.15 | 4.48 |

This is a materially different, far more interpretable picture than the
bugged run's "DP ≈ Model A exactly" artifact:

- **DP is no longer numerically identical to Model A** — its residual head
  is now doing real, non-trivial work (e.g. long h15: 4.79mm vs. Model A's
  4.96mm, a genuine if modest improvement; short h15: 2.54mm vs. 1.81mm, now
  genuinely *worse* than Model A rather than coincidentally identical).
- **BP now roughly matches or slightly beats Model A at h15** (long h15:
  4.55mm vs. 4.96mm) but both BP and DP still fall noticeably behind the
  memoryless model_B baseline at every horizon shown, and the gap widens at
  h30 (model_B long h30: 4.48mm vs. BP/DP's 8.14/9.11mm).
- Both persistent models still underperform their own memoryless
  counterpart on **nominal, unchanged-mechanics** accuracy, even with the
  bugs fixed and a properly matched training recipe (same curriculum, same
  batch size philosophy as model_B). This is now a trustworthy result, not
  an artifact — and Section 12's final selection must weigh it against
  whatever adaptation benefit (if any) Sections 7–8 find under *changing*
  mechanics, per the directive's explicit instruction not to reject
  persistent context on nominal performance alone.

### 6.3.1 Genuine 15-step lateral RMSE [added, Phase 5A Section 2B]

The table above is mean 3D displacement error (not RMSE, and not
lateral-only), despite having been used downstream (Phase 4D's manifest,
Section 12) as if it were "15-step lateral RMSE." Recomputed correctly
(`section2_reconciliation_lateral_rmse.py`, same t0=10/h=15 protocol, same
40/115 split, single seed — BP/DP seed0, model_A/model_B as in the table
above; n=39/108 after the same minimum-episode-length filter):

| model | short lateral RMSE (mm) | long lateral RMSE (mm) |
|---|---|---|
| model_A | 2.88 | 7.17 |
| **model_B** | **2.83** | **3.40** |
| BP | 3.15 | 7.83 |
| DP | 6.26 | 7.11 |

Every genuine lateral RMSE number is larger than the mean-3D-error number
previously reported for the same model/band — lateral error is a
substantial fraction, not the whole, of total 3D error, so RMSE (which
penalizes variance, not just mean magnitude) is consistently higher than
a plain mean. The qualitative ranking is **mostly unchanged** (model_B
still wins both bands by a wide margin, reinforcing Section 12's
recommendation), but one new, materially different finding emerges: **DP
is dramatically worse on genuine short-band lateral RMSE (6.26mm) than
its mean-3D number suggested (2.69mm, not shown per-model above but in
the JSON) — nearly double BP's short-band lateral RMSE (3.15mm)**, a gap
the mislabeled metric obscured entirely. In the long band, DP's lateral
RMSE (7.11mm) is actually slightly *better* than BP's (7.83mm) and
Model A's (7.17mm) — DP and BP's relative ranking flips between bands
under the genuine metric, which the old mean-3D table did not show either.
Full numbers: `SECTION2B_LATERAL_RMSE_RECONCILIATION.json`.

## 6.4 What this section establishes

- A validated, bug-fixed, fully reproducible training recipe (full
  multi-step curriculum, batch-accumulated gradients, zero-init both
  heads, per-stage LR decay) for BP and DP on the complete 73.4k-transition
  dataset, 3 seeds each.
- Two real implementation bugs were found, diagnosed, fixed, and the
  training re-run from scratch rather than rationalizing the original
  (degenerate) results. The regression-test suite (Section 5) continued to
  pass throughout, since those tests check structural/causal correctness
  properties that are orthogonal to whether the specific trained weights
  are any good.
- Both BP and DP are now genuinely learning (non-constant, context- and
  input-sensitive networks) and produce materially different, more
  plausible nominal-condition accuracy than before, though both still
  trail the memoryless model_B baseline on nominal accuracy specifically.
- Whether persistent context provides a genuine benefit under *changing*
  mechanics — the central question of this whole phase — is addressed in
  Sections 7–8, now against trustworthy checkpoints.
