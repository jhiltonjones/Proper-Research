# Section 6 (audit): Bounded isolation tests

Script: `phase5c_tdmpc2_v2_audit/scripts/section6_bounded_isolation.py`
Checkpoint: `runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt`
Data: `runs/phase5c_tdmpc2_v2_audit/section6_bounded_isolation.json`

Addresses directive point 6. Section 5 found immediate-reward prediction weak (ρ≈0.22, CI
excludes zero but the model's own predicted-reward range is ~3.2x narrower than the true
range) and terminal value essentially uninformative (ρ≈−0.04 against a matched continuation
policy). Two bounded, targeted tests follow, each using a component substitution only to
answer one specific question, not a broader search.

## 6a. Can the reward head fit a small, fixed, real dataset at all?

**Setup**: 108 real (z, action, task, measured V2 reward, privileged true tip) transitions
collected from 4 real episodes under the checkpoint's own actor, policy-sampled (not
cherry-picked). Two fresh (randomly re-initialized) `RewardHead` instances were trained by
supervised regression, via the exact training loss (`discrete_regression_loss`, i.e. two-hot
cross-entropy against the same 51-bin, [−20, 20] discretization the real trainer uses — not a
substitute loss), for 2000 epochs with the encoder/dynamics/Q/policy frozen:

1. Fed the model's own **learned z** (from the already-trained, frozen encoder) + action + task.
2. Fed the **privileged true tip position** (ground truth, bypassing the encoder entirely) +
   action + task — an upper-bound input-sufficiency check.

| | fit on learned z | fit on privileged true tip |
|---|---|---|
| Initial loss | 3.93 | 3.93 |
| Final loss (2000 epochs) | 0.526 | 0.531 |
| Final correlation (pred vs. measured, train set) | **0.99999** | **0.99991** |
| Final mean absolute error | 0.012 | 0.031 |

**Scaling/precision checks**: 100% of the 108 real rewards fall inside the [−20, 20] bin range
(no clipping/scale mismatch); the two-hot encode/decode round-trip (expected value under the
two-hot target distribution itself, not run back through softmax) reproduces the original
reward values exactly to float precision.

**Conclusion**: the reward head's architecture, loss, and numeric scaling are **fully capable**
of fitting real V2 rewards to near-perfect correlation on this fixed dataset, whether given the
learned z or privileged ground truth — and the learned-z version is *not* worse than the
privileged-input version, so the encoder's z representation is not the limiting factor either.
**This rules out capacity, scaling, numerical precision, and z input-sufficiency as explanations
for the weak online reward-prediction correlation found in Section 5.** The defect is therefore
located in how the reward head was actually trained online (non-stationary targets / moving
encoder jointly during training / insufficient or poorly-distributed online training data /
some other property of the online RL loop) — not in what the reward head is capable of
representing. This is a decisive, narrowing result: it shifts the open question from "can this
architecture possibly work" to "why did online training not reach what offline supervised
fitting reaches so easily."

## 6b. Does the actor's own optimization step work correctly in isolation?

**Setup**: every WorldModel parameter except `model.pi.parameters()` set to
`requires_grad=False` (confirmed directly, not inferred from the optimizer's parameter group).
A fixed batch of 54 real (z, task) pairs from 2 real episodes under the checkpoint's own actor.
The exact training-time `pi_loss` formula (`entropy_coef * log_prob - q_pi`, `entropy_coef` =
1e-3, matching `TrainerConfig`) computed with a **fixed random seed every step** (so the
stochastic policy's sampling noise is held constant across updates, isolating the optimizer's
effect from resampling noise), then 20 Adam steps (lr=3e-4, matching the real `pi_optim`) on
`model.pi.parameters()` only.

| | value |
|---|---|
| Critic & all non-`pi` params confirmed frozen | Yes |
| pi_loss before any update | 4.3987 |
| pi_loss after 1 update | 4.3936 |
| pi_loss after 20 updates | 4.3828 |
| Decreased after 1 update | Yes |
| Decreased after 20 updates | Yes |
| Fraction of consecutive steps that decreased | 19/20 = 0.95 |

**Conclusion**: with the critic genuinely frozen, gradient descent on `pi_loss` decreases it
almost monotonically (19 of 20 consecutive steps) on a fixed real batch. **The actor's own
gradient computation and update mechanics are sound in isolation.** This supports — without yet
proving, since the full training loop was not rerun here — the hypothesis raised in this
audit's §1/§4.7 correction to the original Section 4: that the `pi_loss` instability observed
over the full 50k-step training run is more likely attributable to the **concurrently-trained,
moving critic** (whose own calibration Section 5 of this audit now shows is weak) than to a
defect in the actor-update step itself. A moving target that the actor is chasing, combined
with a critic whose predicted-Q values do not track true returns well (Section 5), is
sufficient to produce rising `pi_loss` even with mechanically correct actor gradients.

## Combined reading

Both bounded tests point the same direction: the **components** (reward head architecture,
actor optimizer) work correctly when isolated and given a stationary, correctly-scaled target.
The **defect is concentrated in what the online joint-training loop actually produces** —
particularly the reward head's online-trained discrimination and the terminal value's online-
trained calibration (Section 5) — not in any component's basic capacity or mechanics. This
narrows the "is the main unresolved issue reward prediction, dynamics, terminal value, action
handling, exploration, or evaluation?" question (answered fully in Section 8) toward **reward
and value learning dynamics during training**, with dynamics/action-handling/evaluation
plumbing already cleared by this audit's Section 4.

## Task status

Task #194 complete. Proceeding to Section 7 (timing-instrumentation verification).
