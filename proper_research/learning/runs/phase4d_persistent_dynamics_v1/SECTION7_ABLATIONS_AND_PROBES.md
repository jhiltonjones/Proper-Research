# Phase 4D Section 7 — Context Ablations and Diagnostic Probes (corrected)

**Supersedes the ablation/probe numbers obtained against the pre-fix
checkpoints** (see SECTION6_TRAINING_RESULTS.md 6.0): the first pass showed
every ablation giving bit-for-bit identical predictions, because the
trained networks had collapsed to a constant, input-independent output (the
dying-ReLU bug). With that fixed and BP/DP properly retrained (Section 6),
the ablations below are genuine, trustworthy measurements.

Script: `phase4d_persistent_dynamics/scripts/section7_context_ablations_and_probes.py`.
Data: `runs/phase4c_extended_dynamics_v1/datasets/matched_conditions_AH`
(20 pairings × 9 conditions, identical actuator trajectories/timing within
each pairing, only the hidden mechanical condition differs). Reference tick
T0=60, forecast horizon 15 steps, Protocol-A-style (frozen context).
Checkpoints: `BP_seed0.pt` / `DP_seed0.pt` (the corrected Section 6 run).

## 7.1 Ablation results (mean mm error, lower is better)

Averaged over 4 physics-changed conditions (B/C stiffness ±20%, D/E coupling
±20%) × 20 pairings = 72 episodes (some pairings dropped for being too
short for T0+horizon):

| ablation | BP | DP |
|---|---|---|
| **causal** (correct episode's own true history) | **5.44** | **5.79** |
| matched_different_mechanics (same pairing, A_nominal's context) | 5.45 | 5.79 |
| zeroed / reset_every_tick (identical by construction — see note) | 6.33 | 7.21 |
| unrelated_episode (different pairing+condition entirely) | 7.52 | 7.45 |

(`zeroed` and `reset_every_tick` are mathematically identical under this
evaluation protocol: both simply mean "forecast using the zero context
vector," so there is no way for the model's output to distinguish *how*
a zero context arose. This is reported once as a methodological note, not
presented as two independent findings.)

Fraction of individual episodes where `causal` beats each alternative:

| | BP | DP |
|---|---|---|
| causal < matched_different_mechanics | 47% (a coin flip) | 56% (near coin flip) |
| causal < unrelated_episode | 69% | 65% |
| causal < zeroed | 65% | 64% |

**frozen_pre_change vs. causal_post_change** (G_step/G_gradual, n=38 each,
context frozen just before vs. allowed to update through a within-episode
stiffness change): BP 6.07mm vs. 6.09mm; DP 6.36mm vs. 6.00mm — essentially
no difference either way, i.e. allowing the context to keep updating across
the change did not produce a clearly better post-change forecast within
this window.

## 7.2 Interpretation — the directive's primary criterion, answered directly

The directive's Section 7 primary criterion is: *whether the context
corresponding to the correct mechanical condition gives better future
predictions than context from a different condition.* The answer, measured
directly and now on trustworthy checkpoints, is **essentially no**:
`causal` and `matched_different_mechanics` are statistically indistinguishable
(within ~0.2% of each other on mean error, and a near-coin-flip on
per-episode comparisons) for both BP and DP. What context **does** carry
real, useful information about is the **actuator/trajectory history** — it
clearly beats `unrelated_episode` (truly different actions/timing, ~7.5mm)
and `zeroed`/`reset_every_tick` (~6.3-7.2mm) by a real margin. Put plainly:
the context has learned to remember *what trajectory it's on*, not *what
the hidden mechanical condition is*. Since `matched_different_mechanics`'s
donor episode shares the exact same actions and timing as the true episode
(only the hidden stiffness/coupling differs), it looks almost exactly like
the correct donor to a context mechanism that is mostly keying off
trajectory identity rather than mechanical state.

This is consistent with, and explained by, the diagnostic-probe results
below, and is an important, honestly negative finding for this phase's
central question — not a degenerate artifact this time, since the same
context mechanism clearly *does* discriminate when the difference is
trajectory identity rather than mechanical condition.

## 7.3 Diagnostic probes (ridge-regularized linear, trained on 15 pairings, tested on held-out 5)

R² on held-out pairings, for each of the directive's probe targets
(`approx_curvature_per_m`'s norm at the reference tick stands in for
"current deformation sensitivity," since there is no single scalar field
for that in `PrivilegedState`):

| probe target | BP R² (held-out) | DP R² (held-out) |
|---|---|---|
| stiffness_scale | −0.001 | −0.041 |
| magnetic_coupling_scale | −0.001 | −0.036 |
| insertion_estimation_bias_m | −0.001 | −0.303 |
| insertion_transmission_gain | −0.002 | −0.284 |
| deformation_sensitivity_proxy (curvature norm) | −1.054 | −5.730 |

All R² values are at or below zero (a held-out R² of 0 means "no better
than predicting the training mean"; negative means worse than that trivial
baseline). **No probe recovers above-chance information about any of the
four genuine mechanical/measurement parameters**, for either model. This
directly corroborates 7.2: a linear read-out of context cannot recover
stiffness, coupling, insertion-transmission-gain, or insertion-bias, which
is exactly what the ablation result predicts if context mostly encodes
trajectory identity rather than mechanical state. The curvature-norm proxy
is actively worse than the training-mean baseline (especially for DP,
R²=−5.7), most plausibly because the instantaneous curvature at a fixed
reference tick is far more sensitive to each episode's own trajectory
shape/insertion progress than to the mechanical condition, and the probe
overfits that trajectory-specific structure on the 15-pairing training set
in a way that fails to generalize to the other 5 pairings' different
trajectories.

## 7.4 What this means for Sections 8 and 12

Section 8's mechanical-adaptation experiment must therefore be read with a
realistic prior set by this result: **if persistent context cannot even be
linearly decoded for the mechanical parameters it would need to adapt to,
and donating the wrong mechanical condition's context (at a matched
trajectory) costs essentially nothing relative to the correct one, there is
little basis to expect the kind of targeted, condition-specific adaptation
benefit the directive is probing for.** Section 8 tests this directly and
quantitatively (recovery time, steady-state error after a real mechanical
change) rather than relying on this section's inference alone — it is
possible that whatever coarse, trajectory-correlated signal context does
carry still helps smooth over a transient change even without encoding the
specific mechanical parameter — but Section 12's final selection should
weight this section's probe/ablation evidence as a serious, now-trustworthy
caution against assuming persistent context provides genuine mechanical
adaptation by default.
