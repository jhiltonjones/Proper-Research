# Phase 4C Section 7 — Commanded-action vs. physical-response diversity

Data: `SECTION7_DIVERSITY_ANALYSIS.json`. Reproduce:
`python -m proper_research.learning.phase4c_extended_dynamics.scripts.section7_diversity_analysis`.
Computed on the full 106,047-transition dataset (Section 6).

## Headline: commanded diversity is high, physical diversity is not
- **Mean pairwise commanded-action direction angle: 89.98°** (joints 1–6,
  3000-sample pairwise estimate) — the randomized joint velocity commands
  are about as directionally diverse as random high-dimensional vectors get.
- **Mean pairwise dipole-direction angle: 10.09°** — barely above Phase
  4A/4B's old (13–40mm) dataset's **9.54°** (`phase4a_world_model_v1/
  datasets/main_v1/coverage_report.json`, exact stored value, not a
  paraphrase). **Extending the insertion range and reusing Phase 4A's same
  action-family generators did not meaningfully increase realized magnetic
  dipole-direction diversity.** This is reported as a genuine shortfall,
  not claimed as a success: Section 7's broadening intent was only
  partially met — the trajectory families were broadened for insertion
  coverage (Section 6), not independently re-tuned for dipole-orientation
  diversity beyond what Phase 4A already had.

## A new finding, applicable to the whole dataset family (not just Phase 4C)
Checked directly, also retroactively on the **old** Phase 4A/4B dataset
(`phase4a_world_model_v1/datasets/main_v1/episodes.pkl`, 19,798 transitions
— this statistic was never computed or reported before):

| | Phase 4C full (106,047) | Phase 4A/4B old (19,798) |
|---|---|---|
| magnet-tip separation mean | 227mm | 255mm |
| magnet-tip separation median | 223mm | 252mm |
| fraction with separation <50mm | 0.12% | 0.0% |
| fraction with separation <100mm | 2.2% | 0.2% |
| fraction with lateral deflection <1mm | 29.4% | 56.1% |

**The median simulated magnet-tip separation in both datasets is ~220–250mm
— roughly 7–8× the ~30mm standoff used in Section 5's controlled study and
in the illustrative figure shown to the user earlier this phase.** At that
distance the dipole field/torque driving beam bending is far weaker (field
and torque from a point dipole fall off steeply with distance), which
plausibly explains BOTH why ~30–56% of transitions show near-zero (<1mm)
lateral deflection AND why dipole-direction diversity stays low (~10°)
despite highly diverse commanded actions: most of the "diverse" joint
commands are moving a magnet that is, for a large fraction of the
workspace, too far from the beam tip to couple strongly, so small
orientation differences at that range produce correspondingly small
differences in the actual tip response.

**This is not a bug introduced in Phase 4C** — the random/structured
joint-space sampling methodology that produces it was inherited unchanged
from Phase 4A, and the old dataset's own equivalent statistic is at least
as extreme (56% near-zero-deflection vs. Phase 4C's 29% — Phase 4C's longer
insertion lengths alone, per Section 5, produce somewhat more bending even
without any standoff control). It had simply never been measured or
reported before this audit. **Flagged here as a methodological caveat for
the whole Phase 4A–4C dataset family**, worth addressing in a future phase
(not initiated here, per Section 18's explicit "do not initiate additional
dataset expansion" instruction) by sampling joint configurations with an
explicit magnet-tip-proximity constraint, the way Section 5's controlled
sensitivity study and Section 8's matched-conditions dataset already do.

## Other physical-response diversity
- Magnet position range: ~0.96m × 0.73m × 0.98m (x/y/z) — the randomized
  joint actions do explore a large fraction of the robot's reachable
  workspace box.
- Lateral tip displacement: mean 8.9mm, std 9.9mm, max 72.9mm — a genuinely
  wide range exists (the far-field cases pull the mean down, but
  close-coupling configurations inside the same dataset reach substantial
  bending).
- Max curvature: mean 12.6/m, max 353/m.
- True insertion range realized: 1.2mm–98.8mm (wider than the nominal
  25–90mm target — expected, since insertion-ramp episodes starting near a
  band edge can drift briefly outside it before the episode ends; these
  transitions are excluded from Section 6's per-band counts but are
  present, and valid, in the raw transition set used for this diversity
  analysis and for training in Section 10/11).

## Conclusion
Commanded-action diversity and physical-response diversity are genuinely
different quantities here, exactly as the directive warned: high joint
randomization did not translate into proportionally high dipole-orientation
diversity, and a newly-quantified magnet-tip-separation characteristic
(inherited from Phase 4A, not fixed here) plausibly explains much of why.
Reported honestly as a limitation of the current campaign and the dataset
family it extends, not papered over.
