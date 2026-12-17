# Phase 5B Section 5 — Reward Audit and Correction

Audit script: `phase5b_constrained_tdmpc2/scripts/section5_reward_audit.py`
(output: `section5_reward_audit_output.txt`). Corrected reward:
`phase5b_constrained_tdmpc2/envs/reward.py` (`RewardConfigV2`,
`compute_step_reward`, `actual_progress_fraction`). Tests:
`tests/test_reward.py`, 8/8 pass.

## 5.1 Terminated/truncated TD-target handling — verified ALREADY CORRECT, not a bug

Checked before assuming anything was wrong (directive's explicit
instruction). `replay_buffer.py`:
`done_seq[b,k] = 1.0 if (is_last_transition_of_episode and
ep.terminated_at_end) else 0.0`, and `ep.terminated_at_end =
bool(terminated)` is set directly from the Gymnasium `terminated` flag
(`section12_train_pilot.py`). `tdmpc2_trainer.py`'s TD target is
`reward + gamma*(1-done)*target_q`. This is the textbook-correct
distinction: a genuine termination (geometric violation) gets `done=1`
(no bootstrap — the episode truly ended), while truncation (artificial
time-limit cutoff) gets `done=0` (correctly bootstraps a continuation
value, since the task could have gone on). **No change needed here —
reported as a verified-correct existing design, not silently assumed.**

## 5.2 CONFIRMED BUG: `path_fraction_complete` is a tick index, not instrument progress

Read directly out of `phase3a_sim/env.py`:
```
control_index = min(self.accumulator.tick, self.reference.sample_count - 1)
path_fraction = float(control_index) / float(max(1, self.reference.sample_count - 1))
```
This depends **only** on how many ticks have elapsed — never on the true
tip position, the action taken, or the beam's actual insertion state.
Directly answers the directive's explicit question: **merely the
reference/tick index, not actual instrument progress.**

Consequence, demonstrated numerically (not assumed) by
`section5_reward_audit.py`'s synthetic `"stationary_tip_never_moves"`
scenario (tip never advances, error grows to 50mm over the episode, no
constraint ever violated): under the unmodified Phase 5A reward, this
scenario still earns the **exact same +2.0 raw "progress" contribution**
as the `"perfect_tracking_completion"` scenario (confirmed: the entire
12.0-point gap between their raw totals is attributable only to the
tracking-error penalty, never the progress term) — i.e. a controller
that never moves receives full credit for "progress" purely because
time elapsed.

**Fix**: `actual_progress_fraction(insertion_m)` in the new reward module
maps the beam's own real insertion state through the real deployed
`ActuatorLimits.insertion_min_m/max_m` bounds (the same constants
`constraints.py` already uses) — a quantity a stationary policy
genuinely cannot move. `progress = max(0, frac_now - frac_prev)`, same
net-forward-only clamp as before (oscillating cannot be farmed), but now
tied to physics. Verified: the audit's corrected-reward column shows the
stationary scenario's raw return drop to -196.8 (losing both the
undeserved +2.0 progress credit and the undeserved completion bonus,
see 5.3) vs. perfect tracking's unchanged +12.0 — a materially starker,
correctly-motivated separation.

## 5.3 CONFIRMED (via explicit numeric comparison): terminal bonus/penalty is discounted into near-irrelevance at long horizons

Directive's explicit question: "can premature failure produce greater
discounted return than a successful tracked trajectory?" Direct
comparison, same reward, same gamma=0.95 (the trainer's own default),
same 212-tick real episode horizon:

| scenario | ticks | raw (V1) | discounted (V1) |
|---|---|---|---|
| perfect tracking, full completion | 212 | 12.000 | **0.189** |
| perfect tracking for 190 ticks, then a constraint violation | 191 | -8.198 | **0.188** |

These two discounted returns are **numerically indistinguishable**
(0.189 vs 0.188) — late failure essentially ties full success in
episode-level discounted-return terms. Mechanism, confirmed by
computation, not assumed: `gamma**190 = 0.95**190 ≈ 7e-5`, so a flat
±10 terminal bonus/penalty occurring that late contributes at most
`10 * 7e-5 ≈ 0.0007` to the return computed from episode start —
functionally zero regardless of its nominal size. **Early** failure does
NOT beat success, however (`early_termination` at tick 20: discounted
-3.46, clearly worse than perfect completion's 0.189) — so the exploit
is specifically a **late-failure-is-nearly-free** effect, not a general
"any failure beats success" one. This refutes an initial hypothesis
worth disclosing: a literally stationary controller does **not** beat
either successful or mostly-successful trajectories in this reward
(stationary scores -10.5 discounted, clearly worse than either) — the
real problem is narrower and more specific than "doing nothing wins."

**Important caveat, stated honestly rather than overclaiming**: this
finding is about the **episode-return metric** (used for
reporting/learning-curve plots, e.g. Section 9). It does not
automatically mean the trainer's actual 1-step bootstrapped TD learning
(verified correct in 5.1) is equally blind — value propagation happens
locally, state-to-state, not as one global sum from episode start, so a
well-trained critic evaluated at a state 20 ticks before a typical
failure point could in principle still carry a meaningful signal via
recursive bootstrapping. Both things can be true at once: the
*reported* episode-return metric is insensitive to late failure, while
the *trained value function* may or may not be, depending on how much
training data reaches states near episode end — this was not separately
verified here and is left as an open question for Section 9's actual
training runs to surface empirically.

**Fix attempted, and its real, disclosed limit**: the corrected reward
makes the completion bonus accuracy-conditioned (scaled by actual
tracking quality over the episode, zero if no accuracy evidence is
supplied — never an unconditional flat bonus for merely surviving) and
scales the failure penalty by how much real task progress was forfeited
(an early failure, forfeiting nearly the whole task, is penalized up to
2x more than a late one). Re-running the same late-vs-full comparison
under the corrected reward: **discounted returns are still 0.188 vs
0.189 — effectively unchanged.** This is an honest negative result,
stated directly rather than hidden: **a per-tick reward redesign alone
cannot fix a discounting-collapse effect that is structural to using
`gamma=0.95` over a ~200-step horizon** (`1/(1-0.95) = 20`-tick
effective horizon, far shorter than the episode). A real fix would need
either a higher gamma (e.g. 0.99+, appropriate for episodes this long)
or an architectural mitigation (e.g. explicitly weighting terminal
transitions in the critic loss) — outside Section 5's reward-shaping
scope, not attempted here, and explicitly NOT addressed by raising the
failure-penalty constant (which the directive explicitly disallows as a
non-fix: "Do not simply increase the failure penalty until the observed
learning curves become favourable").

## 5.4 Final corrected-reward component list (interpretable, as directed)

- `tracking_axial`, `tracking_lateral`: unchanged from Phase 5A (already
  interpretable, already separated by axis).
- `progress`: **fixed** — real insertion-state-derived, not tick-index-derived.
- `smoothness`: unchanged.
- `completion`: **fixed** — accuracy-conditioned, zero without accuracy evidence.
- `failure`: **fixed** — scaled by forfeited real progress at the point of failure.
- Hard constraints remain independently enforced by the environment's own
  nonlinear violation check and Section 4's planner-level feasibility
  checker — nothing in this reward module can bypass either.

## 5.5 Scope note

Phase 5A's original `reward.py` is left **unmodified** (it is what Section
2's diagnosis and this audit's V1 column both reproduce faithfully); the
corrected reward is a new module (`phase5b_constrained_tdmpc2/envs/reward.py`),
used starting with Section 9's retraining.
