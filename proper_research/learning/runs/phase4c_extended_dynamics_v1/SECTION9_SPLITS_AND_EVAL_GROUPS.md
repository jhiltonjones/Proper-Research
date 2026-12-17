# Phase 4C Section 9 — Dataset splitting and leakage prevention

Data: `SECTION9_SPLITS_AND_EVAL_GROUPS.json`, `SECTION9_SPLIT_ASSIGNMENT.json`,
`normalization_stats_phase4c.json`. Reproduce:
`python -m proper_research.learning.phase4c_extended_dynamics.scripts.section9_splits`.

## Method
27 strata (26 `(family, insertion-band-midpoint)` groups for
orientation_sweep/smooth_curve/random_init_explore, plus 6 `(insertion_ramp,
start_mm)` groups — ramp +/- direction is pooled per start point since that
distinction wasn't retained in Section 6's episode metadata). Within each
stratum, episodes are shuffled (seed 42) and split 70/15/15 by **whole
episode** — every transition from one episode goes to exactly one split, so
there is no transition-level leakage. All 27 strata had ≥3 episodes, so
none were forced entirely into train.

**Result**: 710 train / 159 val / 155 test episodes (69.3% / 15.5% / 15.1%
— close to the 70/15/15 target; small deviations come from per-stratum
rounding).

## Interpolation vs. extrapolation
Train/val/test (main dataset), Section 8's matched-conditions dataset, and
the reserved Rectangle-B reference (35–56.4mm) are **all within the same
25–90mm research envelope** — every evaluation this phase performs is
**interpolation within the envelope**, never extrapolation beyond it. This
is disclosed explicitly rather than assumed: no claim of
extrapolation-robustness should be drawn from this phase's results.

## The 10 evaluation groups

| # | group | n |
|---|---|---|
| 1 | in-distribution nominal (test split) | 16,014 transitions |
| 2 | unseen actions (test episodes use seeds never in train/val) | 16,014 transitions |
| 3 | unseen initial configs (test-split `random_init_explore`) | 2,466 transitions |
| 4 | unseen mechanical-parameter combos (Section 8 B/C/D/E) | 80 episodes |
| 5 | short insertion, 25–40mm (test split) | 3,600 transitions |
| 6 | long insertion, 70–90mm (test split) | 4,120 transitions |
| 7 | large lateral bending, top decile (test split, ≥23.9mm) | 1,602 transitions |
| 8 | large orientation change | deferred to Section 13 (needs per-tick dipole-angle delta at eval time) |
| 9 | hidden step/gradual changes (Section 8 G_step+G_gradual) | 40 episodes |
| 10 | Rectangle-B untouched reference | **RESERVED, not yet generated** |

Groups 1/2 overlap by construction (the whole test split IS both the
in-distribution check and, individually, the unseen-action check — every
test episode's action seed is unique to that split by the per-stratum
split procedure). Two reference-only groups are also carried (measurement-
only F, no-change control H) for Section 13's false-adaptation metric.

## Rectangle B: still untouched
Per the directive's explicit instruction, Rectangle B
(`rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24`, 280
samples, insertion 35.0–56.4mm, cache-repaired in Section 3) is **not
generated or inspected anywhere in this phase so far**. It remains reserved
for group 10, to be generated only once Section 11/12's model selection is
frozen.

## Normalization
`normalization_stats_phase4c.json` (per-channel mean/std of
`ObservableState.as_flat_vector()`) is fit on the **train split only**
(74,467 transitions). No privileged field (`true_insertion_m`,
`true_dynamics_params`, full node positions, etc.) is ever part of the flat
feature vector any model's `forward()` receives — verified by construction,
since `as_flat_vector()` is defined on `ObservableState` alone and contains
no privileged fields.
