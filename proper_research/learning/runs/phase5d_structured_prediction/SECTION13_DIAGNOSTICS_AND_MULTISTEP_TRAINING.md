# Phase 5D revision — small-dataset fit, sensitivity, and one-step vs. multi-step training

Script: `phase5d_structured_prediction/scripts/section13_diagnostics_and_multistep.py`
Data: `runs/phase5d_structured_prediction/section13_diagnostics_and_multistep.json`

## 13.1 Small-dataset overfitting check — rules out a pipeline bug

The same architecture and optimizer, given only 16 training transitions and 3,000 epochs (no
held-out set — this checks *capacity*, not generalization), drives training MAE from an initial
normalized loss of 1.05 down to **0.0069mm** displacement error on its own training points.
**The pipeline can fit signal when signal is there to fit.** Section 4's negative one-step
result (indistinguishable from a trivial zero-displacement baseline on the full, properly
held-out dataset) is therefore a genuine property of the task/data/architecture combination at
that scale, not an artifact of a broken training loop.

## 13.2 Displacement-sensitivity check — not degenerate, but tellingly lopsided

The one-step-trained model's output is **not** a near-constant function (`output_std_across_
batch_mm = 0.0102`, `passed_not_degenerate_constant: True`) — it does respond to its inputs.
But the finite-difference sensitivity by input group reveals a striking, physically backwards
imbalance:

| Input group | Mean |Δoutput| per unit perturbation |
|---|---|
| `dipole1` (next dipole direction) | **0.108** |
| `dipole0` (present dipole direction) | **0.057** |
| `present_tip` (anchor) | 0.0017 |
| `L0`/`L1` (insertion) | ~0.0012–0.0014 |
| `magnet_pos0`/`magnet_pos1` (magnet **position**) | **~0.0001** |

The model is roughly 400–1000x more sensitive to the magnet's *dipole direction* than to its
*position* — physically the wrong primary driver for predicting how an action (which moves the
magnet's position, via joint/insertion velocity) changes tip displacement in this free-space
regime. A model that is nearly blind to the position signal an action actually changes would
naturally produce similar predictions regardless of which candidate action is proposed —
directly consistent with, and a plausible mechanistic explanation for, both Section 4's
one-step result (predictions close to the trivial always-near-zero baseline) and Section 6's
finding that this model ranks action candidates markedly worse than the analytical Jacobian
(if the output barely varies with the actual candidate, ranking is close to noise).

## 13.3 One-step vs. multi-step training — tested directly, not assumed

The original directive instructed not to *assume* multi-step training would help (citing
Phase 4D's finding that it does, for different, persistent/recurrent model classes). This is
now tested directly: the same architecture, same dataset, trained with a K=(1,3,5,10,15)
open-loop curriculum (predictions fed back during training itself, loss backpropagated through
the full unrolled chain at each stage), compared against the existing one-step-trained model on
identical held-out metrics.

| Metric | One-step-trained | Multi-step-curriculum-trained |
|---|---|---|
| One-step test MAE (mm) | 0.276 | **2.644** (9.6x worse) |
| Multi-step open-loop, lead=1 (mm) | 0.090 | **2.611** (29x worse) |
| Multi-step open-loop, lead=5 (mm) | 0.730 | **10.871** (15x worse) |
| Multi-step open-loop, lead=15 (mm) | 1.700 | **23.651** (14x worse) |

**Multi-step training made this architecture dramatically worse at every metric, at every
horizon — including the one-step metric it never had to directly optimize for.** The
curriculum's own training loss rose monotonically as K increased (0.57 → 2.09 mm² across
K=1→15), meaning the optimization itself got harder and converged worse, not better, as the
unrolled horizon grew — plausibly because backpropagating through many stages of a small,
memoryless MLP's own compounding predictions is a much harder, noisier optimization problem
than one-step regression, with no architectural memory to make longer-horizon credit
assignment tractable. This directly confirms — by test, not assumption — that the original
directive's caution was warranted for this specific architecture: Phase 4D's multi-step-
curriculum necessity does not transfer to this phase's memoryless, FK-anchored design.

## Task status

Done (#208). All three evidence pieces point the same direction: the architecture and
training pipeline work correctly, the model is measurably responsive to its inputs but
mis-weighted toward the wrong physical signal, and multi-step training is actively
counterproductive here. None of this changes Section 4/6's headline finding (the structured
model underperforms the analytical Jacobian), but it replaces "the model might be degenerate
or the data might be too sparse" with a specific, evidenced mechanism.
