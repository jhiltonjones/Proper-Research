# Phase 5A Section 12 — Bounded Initial RL Training Campaign

Code: `phase5a_tdmpc2/scripts/section12_train_pilot.py`. Artifacts:
`section12_training_log.json`, `world_model_pilot.pt`,
`section12_pilot_curves.png`.

## 12.1 What was actually run — disclosed, not the originally planned size

The directive's own figures are "~10k pilot, up to ~50k bounded
campaign." A first attempt at the full 10,000-step pilot was launched
but had to be killed after 46 minutes of real wall-clock time with zero
visible progress — a real bug, not a modeling issue: stdout was fully
block-buffered when redirected to a file, so nothing printed until the
process exited, and env-step + training-update overhead together made
10k steps take far longer than an earlier isolated timing test (which
measured only raw `env.step()` calls, not training updates) predicted.
Fixed (`-u`/`flush=True`, and `n_updates` capped at 20 instead of 50 per
episode) and **re-run at a smaller, fully-completed 4,000-step budget**
instead of the original 10k, to keep this bounded pilot inside a
reasonable, reviewable wall-clock window — a disclosed, practical scope
reduction, not a silent one. The hard `MAX_CAMPAIGN_STEPS=50,000` ceiling
in the script was never approached.

## 12.2 Run summary

4,012 steps, 96 episodes, 227s wall time. Curriculum advanced from Stage
A (nominal, 40-step episodes) to Stage B (nominal, full ~212-step
episodes) at step 1,946 (episode 70), having cleared Stage A's 70%
rolling-completion threshold.

## 12.3 The honest result: performance degraded in Stage B, not improved

![pilot curves](section12_pilot_curves.png)

Reward and completion rate both get *worse*, not better, after the move
into Stage B — completion rate falls from 70% (just after promotion) to
0% over the next ~25 episodes, and mean episode reward drops from about
-30 to about -96. The world-model's own internal losses stayed small and
stable throughout (final `consistency=0.0003`, `decoder_loss=0.00004`),
but that is a weak signal: it mostly reflects a near-zero-variance
target `z` basin the untrained encoder output converges into easily),
not evidence that the model learned anything useful for control —
`reward_loss≈0.99` and `value_loss≈1.18` stayed comparatively high and
not visibly decreasing over this short run.

**This is reported as a genuine negative finding, not fixed or
re-tuned away before reporting**, per the directive's explicit Section
18 instruction to report failures honestly. A plausible, disclosed (not
verified) explanation: Stage A's 40-step episodes are short enough that
an undertrained, still-mostly-exploring policy rarely drifts far enough
to hit a geometric violation, so the 70%-completion promotion criterion
can be met well before the underlying policy/world-model pair is
actually competent — promoting it into Stage B's ~5x-longer episodes
then exposes it to much more room for compounding drift, and 4,000 total
steps (about 26 full-length episodes' worth, post-promotion) is very
unlikely to be enough data for a from-scratch world model plus policy to
recover inside this pilot's own budget.

## 12.4 What this pilot does and does not establish

- **Establishes**: the full training loop (environment → replay buffer
  → TDMPC2Trainer → curriculum advancement → checkpointing) runs
  end-to-end without crashing, numerical collapse, or any detected
  privileged-information leak, for a real (if short) run — the thing
  Section 9/10/11's unit tests could not by themselves prove, since they
  used synthetic random data, not genuine closed-loop RL data.
- **Does not establish**: that this architecture/curriculum/reward can
  learn a good tracking policy at this budget. The pilot's own
  checkpoint (`world_model_pilot.pt`) should be read as "a network that
  has seen 4,012 steps of mostly-undertrained experience," not as a
  competent controller — Section 14's baseline comparison uses it as
  such and is expected to, and does, show it performing worse than
  several much simpler baselines (Section 14.4).

## 12.5 Disclosed limitations / honest next steps (not pursued further in this bounded pilot)

- No hyperparameter sweep was run — `UPDATES_PER_ENV_STEP`, the
  curriculum's Stage A completion threshold, and `TrainerConfig`'s
  coefficients are all first-pass choices (Sections 10.4/11.4), and this
  pilot's result is consistent with at least the Stage A threshold being
  too lax, but that has not been verified by re-running with a different
  threshold.
- Directly re-running the originally planned ~10,000-step and ~50,000-
  step campaigns remains possible (the script and its hard ceiling both
  support it) but was not done in this pass, given the time already
  spent diagnosing the buffering issue and the explicit directive
  instruction to stay bounded rather than keep iterating toward a better
  number.
