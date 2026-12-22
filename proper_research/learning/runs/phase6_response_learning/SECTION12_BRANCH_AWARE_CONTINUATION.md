# Section 12 — branch-aware continuation sequences and state-dependent prediction

Scripts: `phase6_response_learning/scripts/section12a_bistability_search.py`,
`section12b_continuation_sequences.py`, `section12c_stateless_vs_stateful.py`
Data: `runs/phase6_response_learning/section12a_bistability_search.json`,
`section12b_continuation_sequences.json`, `section12c_stateless_vs_stateful.json`

This follows directly from Section 8's confirmed equilibrium bifurcation. Per direct
instruction, it treats the Section 3 cold-start dataset as settled (see the retention decision
appended to `SECTION8_OUTLIER_INVESTIGATION.md`) and builds a separate, genuinely
path-connected dataset to study the transition itself.

## 1. Bounded search for a second nearby bistable configuration

5 candidate joint configurations near base config 37 (random offsets, FK-filtered into the
180–280mm band, 0 solves) were each checked with 2 random perturbation directions using the
same forward/reverse warm-continuation detector as Section 8 (coarsened to 11 points/sweep to
keep this cheap). 1 of 10 direction checks showed genuine hysteresis (gap_at_1 = 47.7mm, vs.
0.00mm everywhere else) — bistability recurs nearby, but is not common at this coarse sampling
density; 221 solves, 50s. This candidate is used below as the held-out "nearby configuration."

## 2. Continuation sequences (warm-started, path-connected — not cold-start pairs)

8-step sequences, each a **constant** small joint-velocity-like command per tick (not
re-randomized step to step, so the commanded motion is physically coherent), every step
warm-started from the previous converged shape (`commit=True`):

- **Two training sequences near config 37**, one seeded from each known branch (branch 2's
  seed reached via the same reverse-continuation trick as Section 8, independently of branch
  1). **The two branches stayed cleanly separated the entire 8 steps** (48–55mm apart
  throughout, never merging) — genuine, persistent, trainable bistable data.
- **A step-size-robustness replay**: branch 1's own path repeated at half the per-step
  magnitude (2x the steps). **Branch identity was exactly preserved** — maximum deviation from
  the original path's own states was 0.006mm, within solver precision. The continuation
  procedure is not an artifact of the step-size choice.
- **Two held-out sequences at the second bistable neighbor** (Section 1 above), one per branch.
  Unlike config 37, **these two branches merge after exactly one step**: states[0] are 47.7mm
  apart (confirming the bistability), but states[1] onward are identical (0.00mm apart) for
  both. This is itself an informative, unplanned finding: bistability's *persistence length*
  varies a great deal by location — some regions stay bistable for many steps, this one
  collapses after one.
- **Two ordinary, non-bifurcating sequences** at other existing base configs (0 and 10), for
  the routine-motion check.

112 new solves, 22s — small and bounded, as this follow-up investigation calls for.

## 3. Stateless vs. state-aware predictors

Trained **only** on the two config-37 sequences (16 step-examples total), deliberately simple
per direct instruction (a small 1-hidden-layer, 12-unit MLP, not the main phase's
architecture), 3 seeds. Two primary variants plus a diagnostic:

- **A (stateless)**: next magnet position/orientation + insertion only — identical in spirit to
  the main Phase 6 model.
- **B (state-aware, tip)**: same inputs, plus the *current observed tip position*.
- **D (diagnostic, full shape)**: same as B, but with the current full 10-node shape instead of
  just the tip — explicitly **not available on real hardware**, reported only as an upper-bound
  check, never proposed as deployable.

(Tip tangent — variant C — was not built: B alone already resolves within-branch
discrimination near-perfectly on the trained configuration, so there was no motivation to add
it; see below.)

## 4. Results — within-branch, in-sample fit (config 37, the branches the model was trained on)

| | Variant A (stateless) | Variant B (tip-aware) | Variant D (full-shape, diagnostic) |
|---|---|---|---|
| Branch 1, per-step error (mm) | 24.9–27.6 | 0.06–0.6 | 0.05–0.22 |
| Branch 2, per-step error (mm) | 25.1–27.5 | 0.1–0.67 | 0.09–0.31 |

**This is the clearest, most direct confirmation of the hypothesis.** The stateless model
cannot distinguish which branch it is on — it produces one compromise prediction, roughly
splitting the ~50mm true gap between the two branches, which is wrong by about half that gap
for *both* of them at *every* step. This is exactly the failure mode flagged directly:
averaging across two physically distinct shapes and treating that as if it were a satisfactory
answer. The tip-aware model resolves this almost completely (errors drop by two orders of
magnitude) — tip position alone, not tangent or full shape, is sufficient to tell the model
which branch it is continuing.

## 5. Results — the transition event (held-out, second bistable neighbor)

This is reported **separately from within-branch accuracy, never averaged with it**, per direct
instruction. At this configuration the two branches are genuinely 47.7mm apart at the input
state, and genuinely merge to the identical outcome one step later — so a *correct* prediction
here does **not** require distinguishing the branches; it requires correctly predicting they
converge.

| | Variant A | Variant B | Variant D |
|---|---|---|---|
| Branch 1 → transition error (mm) | 31.5–36.8 | 24.1–27.1 | 39.6–41.5 |
| Branch 2 → transition error (mm) | 31.5–36.8 | 28.9–33.1 | 20.2–21.6 |
| Predicted separation (mm), true = 0.0003mm | 0.00 | 13.2–14.3 | 37.4–39.8 |

**A genuine, specific new failure mode, found by testing this separately as instructed:** the
state-aware models (B and especially D) *wrongly predict continued separation* at a transition
where the true physics merges the branches. Variant A's statelessness is accidentally harmless
here — it cannot help but predict one answer, which happens to match the qualitative shape of
the true outcome (both branches converge) even though its absolute accuracy is still poor for
the same cross-configuration generalization reasons established throughout this phase. The more
state a model is given, the more confidently it predicts persistence of a separation that is
actually about to collapse (14mm spurious gap for tip-only, 38mm for full-shape). Conditioning
on current state fixes within-branch tracking but introduces a trade-off at genuine transitions
that was not visible before separating these two metrics.

## 6. Ordinary (non-bifurcating) sequences — the routine-motion check

| | Variant A | Variant B | Variant D |
|---|---|---|---|
| Ordinary config 0 (mm) | 30.2–32.5 | 23.4–38.0 | 50.5–58.1 |
| Ordinary config 10 (mm) | 24.8–38.3 | 48.7–58.9 | 29.1–36.8 |

**The branch-aware models do not clearly predict routine motion better, and in several cases
are worse**, than the stateless baseline. This is a second genuine, honestly-reported trade-off:
with only 16 training examples all drawn from one highly-bent, bifurcation-adjacent
configuration, the extra state input (tip position, or especially full shape) gives the model
more surface area to extrapolate badly on when the target configuration's tip/shape scale looks
nothing like what it saw in training. This is consistent with, and a direct instance of, the
cross-configuration generalization gap already established in Sections 5, 10 and 11 — it is not
a new, separate problem, but it does mean state-awareness is not a free improvement; it must be
weighed against this cost on ordinary motion, not adopted on the strength of the within-branch
result alone.

## Honest summary

- Tip-position state-awareness **clearly and dramatically solves within-branch tracking** on
  the configuration it was trained near — the central hypothesis motivating this section.
- It **introduces a new failure mode at genuine branch-transition events**: overconfident
  persistence of a separation that is actually about to collapse, worse with richer state
  (full-shape) than with tip alone.
- It **does not clearly improve, and sometimes degrades, ordinary smooth-motion prediction** —
  the same cross-configuration generalization weakness found throughout Phase 6, not a new
  discovery, but directly relevant to whether state-awareness should be adopted wholesale.
- All of this was learned from a deliberately small, bounded dataset (16 training examples);
  none of these findings should be read as final verdicts on architecture choice — only as a
  clean, correctly-separated characterization of what tip-conditioning does and does not fix,
  exactly as asked.

## Task status

Done (#223–#227).
