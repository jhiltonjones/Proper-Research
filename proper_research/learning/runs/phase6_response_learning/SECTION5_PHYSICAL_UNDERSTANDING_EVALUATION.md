# Section 5/6 — physical-understanding evaluation (before any sequence prediction)

Script: `phase6_response_learning/scripts/section5_evaluate.py`, plus a supplementary fair-
comparison pass (`section5_fair_comparison.json`, computed directly from `section3_splits.json`
and the saved checkpoints — not a new data generation step).
Data: `runs/phase6_response_learning/section5_evaluation.json`,
`section5_fair_comparison.json`

All metrics below, per seed (3 training seeds) unless stated otherwise. "Test" = the 9
held-out base configurations' 72 paired perturbations (unseen configuration, all 4 directions
including the held-out one). "Held-out direction, from train configs" (HDFC) = the 4th
perturbation direction, never used in training for any configuration, evaluated specifically
on the 42 train-split configurations the model has otherwise fully seen (unseen *direction*,
known configuration) — these two held-out groups answer different questions and are kept
strictly separate throughout this corrected version of the report.

**Correction to the previous version of this report**: a third, intermediate population
(`heldout_direction_all`, 120 pairs — the held-out direction evaluated across *all* 60 base
configs, train and test alike, mixing known- and unseen-configuration pairs together) was
previously quoted interchangeably with the clean HDFC population (84 pairs, train-split
configs only) under similar wording, which produced an apparent numerical inconsistency
(0.83–1.02mm vs. 4.96–4.98mm for what looked like the same quantity). These are genuinely two
different populations, not two measurements of the same thing. This version uses **only HDFC**
(known configuration, unseen direction) and **test** (unseen configuration, all directions
including held-out) as the two reported groups; `heldout_direction_all` is not used below.

**No near-zero-true-displacement bucket exists in this dataset** (every paired perturbation's
true displacement is ≥0.16mm, Section 3) — the "treat separately" instruction is satisfied
vacuously; noted rather than silently skipped.

## Three distinct, fair comparisons (per direct correction)

The previous version of this report placed the learned model's *absolute* position error
(~15mm) directly beside the analytical Jacobian's error (~0.55mm) as though they answered the
same question. They do not: a local Jacobian linearization is anchored at the *true* base tip
position by construction (`tip(x) ≈ tip0_true + J·(x−x0)`) — it has information the learned
model's absolute-prediction mode is never given. The three questions below are kept separate,
with only genuinely comparable methods placed in the same row.

### A. Can the model predict absolute equilibrium position (no anchor, for either method)?

This question is **only answerable by the learned model and a trivial global-mean baseline**.
The Jacobian is excluded here, not scored as "0.55mm" — it is not a valid comparator for this
specific question, since it cannot run without a true anchor point.

| | Model A | Model B |
|---|---|---|
| Test (unseen config), mean abs. error | 12.7–17.0mm | 14.7–16.7mm |

### B. Can it predict a local movement? (vector displacement error: ‖pred_disp − true_disp‖, mm)

This is the fair three-way comparison the previous version lacked: model, Jacobian, and
predict-zero-displacement, **as full vectors**, on the identical population, so a prediction
that gets the size right but the direction wrong is penalized rather than hidden. (The
Jacobian's displacement here is `jac_pred − true_base`, i.e. its own prediction minus the
*true* base tip — this is the fairest reading of "Jacobian displacement" and is identical in
this case to its absolute-position error, since it is anchored at the true base by
construction.)

| Population | Model A | Model B | Jacobian | Predict-zero-displacement |
|---|---|---|---|---|
| Test (unseen config) | 1.08–1.13mm | 1.09–1.17mm | 0.55mm (median 0.04mm) | 1.13mm |
| HDFC (known config, unseen direction) | 0.70–0.87mm | 0.86–1.01mm | 1.24mm (median 0.04mm) | 1.07mm |

**This materially changes the previous headline finding.** On unseen configurations (the
harder, more decision-relevant population), the learned model's vector-error advantage over
simply predicting *no movement at all* is marginal at best, and for some model-B seeds the
model is indistinguishable from or slightly worse than the trivial baseline. The earlier
report's "≈3x better than no-displacement" claim used a magnitude-only metric
(`|‖pred‖−‖true‖|`, 0.36–0.48mm for the model vs. 1.13mm for the trivial baseline) that can look
good purely because it ignores direction — exactly the failure mode flagged directly: a
prediction can have the right size and the wrong direction and still look good by that metric
alone. On the HDFC population the model's advantage over the trivial baseline is real (0.70–
0.87mm vs. 1.07mm for model A) and not an artifact of magnitude-only scoring, consistent with
Section 5's broader finding that direction/local-response understanding transfers across
movement directions on a known configuration but not to new configurations.

The Jacobian's own vector error is heavier-tailed than its median suggests (test: mean
0.55mm but median 0.04mm; HDFC: mean 1.24mm but median 0.04mm) — it is excellent in the typical
case and occasionally poor, consistent with a local linearization degrading away from very
small perturbations or near the kind of bifurcation documented in
`SECTION8_OUTLIER_INVESTIGATION.md`.

### C. Can it forecast from an observation? (anchored, same starting tip for every method)

Covered in full in `SECTION6_SEQUENCE_TEST.md`: `predicted_tip_at_h = current_measured_tip +
f(future_config) − f(current_config)`, i.e. exactly the displacement-prediction question above,
but applied to a real actuator-delay-propagated trajectory rather than a single static pair.
That section's own finding (anchored forecasting only modestly beats the trivial "hold"
baseline, 7–16%) is now understood as the direct sequence-level consequence of this section's
vector-error finding (B above) rather than a separate, new result.

## Magnitude-only and direction-only decompositions (diagnostic, not headline)

These are retained because they localize *which part* of the vector error is responsible, but
neither is reported alone as evidence of "useful" prediction — section B's vector error is the
number that should be trusted for an overall verdict.

**Magnitude only** (|‖pred_disp‖ − ‖true_disp‖|, mm): Model A/B 0.36–0.48mm vs. Jacobian 0.48mm
vs. trivial-zero 1.13mm, on test. Materially better than trivial-zero by this measure alone —
this is the metric the earlier report used for its headline claim, and remains true as stated,
but is now explicitly flagged as answering a narrower question than "can it predict movement."

**Direction only** (cosine similarity, meaningful motion only; wrong-direction = cosine < 0):

| | Model A | Model B | Jacobian |
|---|---|---|---|
| Test: mean cosine | 0.40–0.56 | 0.31–0.37 | **0.986** |
| Test: wrong-direction frequency | 11–22% | 25–33% | **0%** |
| HDFC: mean cosine | 0.50–0.72 | 0.37–0.51 | 0.0 (wrong-dir, tied to its heavy tail; see above) |
| HDFC: wrong-direction frequency | 5–16% | 16–26% | — |

Direction is the learned models' clearest weakness on the harder (test) population.

## Positive vs. negative perturbations (corrected: single, consistent population per row)

No meaningful sign asymmetry on either population. Mean absolute error by sign, all 3 seeds,
model A: test +0.14.70/16.78/12.46mm vs. −15.21/17.18/12.98mm (seeds 0/1/2); HDFC
+1.03/0.98/0.92mm vs. −1.01/0.98/0.75mm. Both signs of movement are handled symmetrically.

## Lateral bending vs. other (axial) movement

Lateral (y,z) component error is consistently larger than axial (x) component error — e.g.
model A seed 0: lateral 0.97mm vs. axial 0.43mm (test); 0.73mm vs. 0.40mm (HDFC). Consistent
with physical expectation: lateral bending is the smaller-magnitude, harder-to-predict signal
at this perturbation scale.

## Tail errors / failure cases

Test-set worst-3 absolute errors (model A, seed 0): 22.7mm, 21.8mm, 21.5mm — all occurring on
unseen configurations, consistent with the generalization gap, not isolated outliers from a
different cause. Separately, one specific pair (base config 37, direction 1, sign +1) was found
to cross a genuine equilibrium bifurcation rather than being an ordinary hard case — see
`SECTION8_OUTLIER_INVESTIGATION.md`; it is a train-split pair, so it does not appear in this
test-set tail list, but it establishes that at least one source of "hard to predict" error in
this workspace is not a coverage problem at all.

## Isolated physically-meaningful-perturbation diagnostics (the corrected methodology)

Per direct correction, sensitivities are **not** compared raw/cross-unit here. Instead, each
model's predicted displacement at the Section 3 diagnostics' fixed, physically meaningful
perturbations (3mm Cartesian translation; 8° valid rotation, composed via the rotation group,
preserving the fixed 500 A·m² dipole magnitude) is compared directly against the nonlinear
plant's own true displacement at that exact same perturbation:

| | Model A | Model B |
|---|---|---|
| Translation: mean error (mm) / mean cosine | 0.23–0.36 / 0.58–0.80 | 0.30–0.37 / 0.53–0.75 |
| Rotation: mean error (mm) / mean cosine | 2.75–4.89 / **−0.26 to 0.26** | 2.78–3.52 / 0.05–0.38 |

**Translation-induced bending is predicted reasonably** (moderate-to-good direction cosine).
**Rotation-induced bending is not** — larger error, and direction cosine near zero or even
negative on one seed (A, seed 2: −0.26, i.e. anti-correlated with the true direction). This is
a specific, physically-grounded, matched-perturbation finding — not a cross-unit sensitivity
comparison of the kind directly flagged as invalid — and it localizes the weakness to how the
model responds to magnet *orientation* change specifically, as distinct from magnet *position*
change. This is the motivation for the rotation-isolation experiment in Section 10.

## Model A vs. Model B — does paired-displacement training help?

No clear, consistent improvement from the auxiliary displacement loss is found at this data
scale: model B's test-set direction cosine is lower than model A's on every seed (0.31–0.37
vs. 0.40–0.56), and its wrong-direction rate is higher (25–33% vs. 11–22%). Vector displacement
error (section B above) is comparable or very slightly worse for model B on both populations.
This is reported as a direct, tested result, not required or assumed in either direction —
paired-displacement training, at 480 pairs from 60 base configurations, did not demonstrate the
improvement it is intended to produce here.

## Task status

Done (#215), corrected (#220): fair three-way comparison added, vector-error metric added
alongside magnitude-only/direction-only, held-out-direction population clarified and the
numerical inconsistency resolved. Proceeding to #221: isolate rotation learning before
widening configuration coverage.
