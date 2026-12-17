# Phase 5A Section 9 — TD-MPC2 Latent World Model

Code: `phase5a_tdmpc2/models/world_model.py` (`WorldModel` and its six
components). Scaled down from the official architecture (Section 3):
`latent_dim=64` (vs 512), `mlp_dim=128` (vs 512), `num_q=3` (vs 5),
`num_bins=51` (vs 101) — all disclosed, not claimed equivalent.

## 9.1 Components (all six, confirmed working by direct test)

Encoder, delay-aware dynamics, reward head, Q-ensemble, policy prior, and
the physical decoder (Phase 5A's own explicit extension beyond standard
decoder-free TD-MPC2) are all implemented and smoke-tested: forward
passes produce finite, correctly-shaped outputs (`z`∈R^64 with SimNorm
groups summing to 1, `reward`/`q`∈R, `predicted_tip`∈R^3, `action`∈R^7),
261,597 total parameters (vs. the official single-task model's 5M —
appropriate for a ~43-dim observation/7-dim action problem, not a
multi-embodiment pixel benchmark).

## 9.2 A real design bug found and fixed before it compounded

The first version of this module fed the encoder the FULL 43-dim flat
observation (ObservableState + TaskInfo together) — meaning the latent
`z` (and therefore the dynamics transition and physical decoder) would
have implicitly depended on the desired Cartesian target, directly
violating the directive's explicit Section 9 requirement: "changing the
desired target must not change the predicted physical response to an
identical state and action sequence." Caught before any training code
was built on top of it. Fixed by splitting the observation
(`split_obs()`) into `OBS_PHYS_DIM=23` (ObservableState only, fed to
encoder/dynamics/decoder) and `TASK_DIM=20` (TaskInfo only, fed only to
the reward head, Q-ensemble, and policy prior, which legitimately depend
on the goal). This is a **deliberate, stricter deviation from the
official multi-task TD-MPC2**, whose own dynamics function *does* take a
task embedding (reasonable in their setting, where "task" can mean a
different physical embodiment with genuinely different dynamics — not
true here, where "task" only ever means "which path to follow").
Verified directly, not just by code inspection: encoding the same
physical observation twice with two different random task vectors gives
bit-identical latents, next-latents, and decoded tips.

## 9.3 Delay-aware dynamics

`z' = dynamics(z, action_window)` where `action_window` is the last
`DELAY_WINDOW=3` actions flattened (21 dims), not just the current
action — representing the real 2-sample joint delay directly in the
transition function's input, per the directive's explicit Section 9
instruction (`DELAY_SAMPLES_JOINTS=2`, confirmed in Phase 5A Section 4's
own read of `delay_model.py`). This is a genuine deviation from the
official TD-MPC2's `z'=d(z,a)` (single current action) — disclosed, not
silent.

## 9.4 Model B: investigated, not force-fitted

Phase 4C's `ModelB_LearnedTransition` operates directly in observation
space (`obs_action`[30] → `delta_tip`[3], a plain feedforward map with no
latent state at all) — structurally incompatible with a latent-space
TD-MPC2 world model (different input/output spaces, no encoder/dynamics
split to align weights against). **Directly transplanting its weights
into any component here was correctly ruled out** (directive's explicit
instruction), not attempted.

What Model B *is* used for:
1. **Benchmark controller** (Section 14's own baseline #3 — a
   memoryless Model-B-based predictive controller with the same
   candidate generator and explicit tracking cost, no learned actor/
   critic). Phase 4D's own Sections 6/9 already established Model B as
   the strongest absolute predictor among everything tested there — a
   genuinely informative comparison point for the new agent.
2. **Pretraining signal (data reuse, not weight reuse)**: Section 12's
   pretraining pass on the existing ~73.4k-transition Phase 4C dataset
   trains this world model's own encoder+dynamics+decoder stack with a
   supervised loss against true next-tip position — the *same kind* of
   supervision Model B itself was trained with, on the *same* dataset,
   but into our own, much smaller, latent-space architecture, not by
   copying Model B's own weights.

**Initialization strategy, decided and documented**: encoder + dynamics +
physical decoder are supervised-pretrained on Phase 4C's dataset
(next-tip prediction, matching Model B's own training objective) before
any RL training begins; the reward head, Q-ensemble, and policy prior are
NOT pretrained this way (no reward/task signal exists in that dataset) —
only random init, trained during the actual RL pilot (Section 12).

> **2026-12-16 Phase 5B correction note (not an edit to the record
> above, which is left as originally written):** this §9.4 text
> describes the ABOVE as a decided design, but it was never actually
> executed — `section12_train_pilot.py` never calls `load_state_dict`
> before RL training, and no pretraining script existed anywhere in
> `phase5a_tdmpc2/`. `PHASE5A_MANIFEST.md`'s "No dataset-based
> pretraining... was done" is the statement that matches what actually
> happened; this paragraph was the undelivered intention, not a report
> of completed work. See Phase 5B's
> `runs/phase5b_constrained_tdmpc2_v1/SECTION7_PRETRAINING_RECONCILIATION.md`
> for the full reconciliation and for pretraining now actually carried
> out (also note: the manifest's STATED REASON for skipping it --
> dataset schema incompatibility -- was itself incorrect; a directly
> compatible dataset already existed).

## 9.5 Disclosed limitations

- No multi-task embedding (Section 3.8) — appropriate for this
  single-system pilot, not a general TD-MPC2 implementation.
- Scale (9.1) is far below the official single-task baseline; this is a
  deliberate, bounded-pilot choice, not evidence about TD-MPC2's own
  capacity at proper scale.
- The physical decoder's own loss/training is specified here (predicted
  tip vs. true tip) but wired into the full training objective only in
  Section 10.
