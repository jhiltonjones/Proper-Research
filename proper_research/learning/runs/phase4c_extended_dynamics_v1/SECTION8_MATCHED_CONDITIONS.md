# Phase 4C Section 8 — Matched mechanical-response subset (conditions A–H)

Data: `datasets/matched_conditions_AH/{episodes_by_condition.pkl,episode_metadata.jsonl}`.
Reproduce: `python -m proper_research.learning.phase4c_extended_dynamics.scripts.section8_matched_conditions`.

**Design.** 20 "pairings" (random insertion ∈ [25,90]mm, random
smooth-curve action-seed, random change-tick ∈ [25,65) drawn from a
separate RNG stream than the action sequence). Each pairing runs **9**
condition variants — A nominal, B/C stiffness ↓0.8×/↑1.2×, D/E coupling
↓0.8×/↑1.2×, F insertion-estimation uncertainty (gain 0.9×, bias 3mm, noise
1mm — observable layer only), G_step/G_gradual (within-episode stiffness
1.0→0.8, instant vs. 15-tick ramp), H no-change control — using the
**identical action sequence and starting insertion within each pairing**,
so no model can infer the hidden condition from action identity or timing.
180 episodes, 16,992 transitions, wall time 1,191s.

## Verified: F is a measurement-layer-only change, not a physical one
Checked directly (not assumed): across all 20 pairings, F's **true**
insertion and **true** tip position are bit-for-bit identical to A's
(max difference 0.0mm) at every tick, while F's **observed** insertion
differs from A's by 2.3–3.0mm (from the injected gain/bias/noise). This is
an exact, verified confirmation that the insertion-estimation-uncertainty
condition changes only what is *measured*, never the plant's actual
mechanical response — precisely the distinction Section 8 required.

## Verified: B–E are genuine physical changes
Stiffness and coupling perturbations (±20%) produce real, nonzero tip
differences vs. nominal A, averaged over each pairing's full episode:
B (stiffness↓) 0.77mm, C (stiffness↑) 0.64mm, D (coupling↓) 0.79mm, E
(coupling↑) 0.63mm (ranges 0.22–1.67mm across pairings, insertion-dependent
— consistent with Section 5's finding that sensitivity grows with
insertion).

## A genuinely important finding: step vs. gradual look identical *after* the transition completes
By the end of the episode (tick 90–99, long after `change_tick+15`), G_step
and G_gradual's tip trajectories are **bit-for-bit identical** to each
other (and differ from H's no-change control by the same amount in both
cases — e.g. 1.087mm, 0.977mm, 0.673mm across three sampled pairings,
matching to the displayed precision). This is **not a bug**: the plant is a
memoryless, quasi-static equilibrium solver with no hysteresis — the tip
position at any tick depends only on the *current* state7 and the
*current* stiffness value, never on the path taken to reach it. Since both
conditions drive identical open-loop actions (state7 trajectories are
therefore identical too) and both fully reach `stiffness_after` well before
the episode ends, their post-transition tip trajectories must coincide
exactly.

**The only window where step and gradual are actually distinguishable is
the transition window itself** (`change_tick` to `change_tick+15`):
measured directly, step-vs-gradual tip disagreement during this window
ranges 0.11–1.53mm across sampled pairings (vs. ~0mm before, ~0mm after).
**This is an important, concrete implication for Section 13's evaluation
protocol**: any experiment claiming to distinguish step-change detection
from gradual-change detection must evaluate *during* the transition, not
on settled post-change error — settled error cannot tell them apart in
this plant, by construction.

## Summary for downstream sections
- F confirms the dataset can cleanly separate "looks different" (measurement)
  from "is different" (physics) — useful for Section 13's false-adaptation
  metric.
- B–E give a verified, nonzero, insertion-range-spanning ground truth for
  adaptation-recovery evaluation.
- G_step/G_gradual/H give a matched triple for adaptation-timing evaluation,
  with the above caveat about where the two change-types are actually
  separable.
