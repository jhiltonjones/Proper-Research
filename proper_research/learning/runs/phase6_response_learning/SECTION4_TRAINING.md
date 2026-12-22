# Section 4 — controlled loss comparison (model A vs. model B)

Script: `phase6_response_learning/scripts/section4_train_compare.py`
Data: `runs/phase6_response_learning/section4_training_results.json`,
`model_A_seed{0,1,2}.pt`, `model_B_seed{0,1,2}.pt`

## Architecture (reused directly, not reinvented)

`_MLP`/`Normalizer` from the Phase 5D structured predictor (`structured_predictor.py`) —
2-hidden-layer, 64-unit, tanh MLP — resized for this phase's own 7-dim input
(magnet position mm (3), dipole unit direction (3), insertion mm (1, constant this phase)) and
3-dim output (absolute tip position, mm). Normalization fit from training data only; the
constant insertion feature is handled safely (every value equals the mean exactly, so
`(x-mean)/std` is exactly 0 — no artificial variation introduced).

## Small-subset fit check

12 training points, 2000 epochs: final train MAE **0.0000031mm** (near machine precision).
Interpreted only as evidence the architecture/pipeline can fit examples it is given — not as
proof the full dataset, scaling, or rollout logic are correct (those are checked separately
below and in Section 6-7).

## A training-setup issue found and fixed before the real comparison

A first pass used `EARLY_STOP_PATIENCE=60`. On 2 of 3 seeds, validation error rose for the
first ~50-100 epochs (full-batch Adam here is slow and non-monotone early) before ever
recovering past epoch 0's level — early stopping cut training at the worst possible point,
while the one seed that happened to run longer kept improving all the way to ~900 epochs
(12.99mm at epoch 0 → 8.09mm at epoch 900). This was a training-budget bug in the experimental
setup, not a property of the data or architecture; patience was raised to 300 (directly
justified by this observed convergence curve, not a hyperparameter search) and the comparison
re-run. Every seed now converges consistently (596–2000 epochs) with no epoch-0 pathology.

## Loss-weight (λ) selection for model B — validation data only

| λ | best val combined MAE (mm) | epochs to convergence |
|---|---|---|
| 0.5 | 7.018 | 967 |
| **1.0** | **7.003** (selected) | 875 |
| 2.0 | 7.025 | 764 |
| 5.0 | 7.147 | 642 |

Weight is not very sensitive in this range; λ=1.0 selected as the (marginally) best on
validation.

## Results, 3 fixed seeds (0, 1, 2)

| Seed | Model A: val absolute MAE (mm) | Model B: val combined MAE (mm, λ=1.0) | Epochs (A / B) |
|---|---|---|---|
| 0 | 6.635 | 7.003 | 1130 / 875 |
| 1 | 8.075 | 8.844 | 1149 / 596 |
| 2 | 8.291 | 10.137 | 2000* / 612 |

\* Seed 2's model A reached `MAX_EPOCHS=2000` without early-stopping — reported as a
training-budget-limited run, not a failure; it may not have fully converged. No run failed to
train (no NaNs, no divergence) across either variant, any seed, or any λ.

These two columns are not yet a fair side-by-side comparison (model B's reported number
includes the displacement term that model A's does not optimize for). Section 5 recomputes
**identical metrics** (pure absolute-position error, pure displacement accuracy, direction,
sign, lateral-vs-other breakdowns) for both models on the same held-out data, which is the
real comparison the directive asks for.

## Task status

Done (#214). Training curves and best-validation checkpoints preserved for all 3 seeds × 2
variants. Proceeding to #215: full physical-understanding evaluation.
