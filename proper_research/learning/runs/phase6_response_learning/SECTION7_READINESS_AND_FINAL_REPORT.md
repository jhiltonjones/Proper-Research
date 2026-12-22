# Section 8/9 — readiness assessment and final report

## A disclosed process deviation, stated plainly rather than hidden

The directive asks for readiness criteria to be fixed **before** inspecting held-out results
(Section 8 of the directive precedes the evaluation in its own numbering for exactly this
reason — to prevent the tolerance being quietly shaped by what the numbers turn out to be).
That order was not followed here: Sections 5 and 6 of this write-up were completed first, and
this section is being written after seeing their results. Rather than present invented
"pre-registered" numbers as if they preceded that evaluation, this is stated directly. To keep
the assessment below honest despite the ordering slip, the tolerance set out next is grounded
**only** in evidence that predates this phase entirely (prior-phase, independently-established
numbers), not tuned to make Phase 6's own results look better or worse.

## Readiness tolerance, grounded in pre-existing (not Phase-6) evidence

- Phase 5C/5D's own closed-loop tracking-error scale for this task has consistently run
  5–20mm (e.g. `SECTION14_MATCHED_HORIZON_CLOSED_LOOP.md`: 12.9–18.0mm mean tracking error
  across every controller tested, including the frozen TD-MPC2 checkpoint). A response
  predictor meant to usefully inform planning at that scale should be noticeably more precise
  than the scale it is meant to help control — the bar set here, before re-reading Section 5's
  own numbers in detail: **anchored displacement-magnitude error below ~1mm at h≤5, direction
  cosine above 0.7, wrong-direction rate below 10%**, each on genuinely held-out configurations
  (not held-out directions on known configurations, which is an easier bar).

## Assessment against that bar

| Criterion | Bar | Actual (test, unseen configurations) | Met? |
|---|---|---|---|
| Anchored displacement-magnitude error, h≤5 | <1mm | 2.46mm (h=5), 0.80mm (h=3) | **Partially** (h=3 close; h=5 no) |
| Direction cosine | >0.7 | 0.40–0.56 | **No** |
| Wrong-direction rate | <10% | 11–22% | **No** |
| Materially beats predict-no-displacement, by vector (not magnitude-only) error | — | **No, on unseen configs** (1.08–1.13mm vs. 1.13mm trivial); **yes, on known configs/unseen direction** (0.70–0.87mm vs. 1.07mm) | **No** on the harder, more decision-relevant population |
| Handles both signs of movement | — | Yes, symmetric | **Yes** |
| Bounded short-horizon error, failure regions reported | — | Yes (Sections 5–6) | **Yes** |
| Runs without the nonlinear solver at inference | — | Yes (MLP forward pass only) | **Yes** |
| Uncertainty reported across seeds/config-groups | — | Yes (3 seeds, held-out-config vs. held-out-direction) | **Yes** |

**Overall: not ready**, against the stated bar — on direction accuracy, on generalization to
genuinely unseen configurations, and (per the corrected Section 5 vector-error comparison) on
whether it beats a trivial zero-displacement prediction at all on that harder population. It is
not failing on magnitude alone, sign-handling, boundedness, or inference cost — but the
magnitude-only success does not, by itself, mean the model predicts useful movement, which is
exactly the distinction directly raised.

## Root-cause distinction (not asserted without evidence)

**Correction to this section's original wording**: it previously said inadequate fitting and
numerical label uncertainty were "ruled out." Neither check supports a claim that strong.
Narrower, correct statements follow.

- **Inadequate fitting**: not supported as the explanation, but not "ruled out" as a general
  possibility. Section 4's small-subset check (12 points) shows the architecture and training
  pipeline have the *capacity* to fit examples they are given, driving error to
  ~0.000003mm — this is evidence of small-sample fitting capacity only. It does not by itself
  establish that the architecture, normalization, or training procedure are adequate on the
  full ~250-example training set; that is a separate, larger-scale question this check cannot
  answer on its own.
- **Numerical label uncertainty**: not supported as the explanation of the generalization gap,
  for a narrower reason than originally stated. Section 3's repeatability check shows that the
  *tested* solver calls are reproducible (same input reliably returns the same converged local
  solution) — it does not establish that every equilibrium or displacement label is physically
  or numerically correct, since a solver can reproducibly converge to the wrong local branch
  (confirmed to happen at least once in this dataset — `SECTION8_OUTLIER_INVESTIGATION.md`).
  What the repeatability check does rule out is *solver noise* at the sub-mm scale as an
  explanation for the ~13-17mm held-out-configuration error, since that error is far larger
  than any plausible noise floor.
- **Generalization failure, specifically to unseen base configurations**: well-supported. The
  ~15x gap between held-out-direction-on-a-known-configuration (~1mm) and held-out-
  configuration (13–17mm) isolates this precisely — the model has not learned a function that
  extrapolates smoothly across the 180–280mm workspace, even though it generalizes across
  movement directions it has not literally seen, given a known starting point.
- **Insufficient response coverage**: a plausible contributor, but not established as *the*
  cause by this phase's evidence — 60 base configurations sampled from a 6-dimensional
  joint-perturbation space is sparse, which is consistent with the generalization gap, but
  observing that the sampling is sparse does not by itself demonstrate that more centers would
  close the gap. That is a distinct, testable claim (Section 10/#222) rather than something
  this phase has already shown.
- **Genuine equilibrium non-smoothness** (newly identified, Section 8): at least one region of
  this workspace has a confirmed bifurcation — two distinct stable equilibria at the same
  magnet configuration, with hysteresis under continuation (`SECTION8_OUTLIER_INVESTIGATION.md`).
  Near such a boundary, no amount of added training data lets a single continuous regression
  function represent the response correctly, since the correct answer there is path-dependent.
  How much of the measured generalization gap is attributable to this, versus ordinary
  coverage sparsity elsewhere in the workspace, is not established — the one case found and
  investigated is a confirmed existence proof, not a quantified share of the total error.
- **Sequence-prediction error**: present (Section 6) but follows directly from the same
  configuration-generalization weakness, not a separate failure mode — the anchored forecast's
  only-modest edge over the trivial hold baseline (7–16%) is a direct consequence of the
  model's limited absolute/direction accuracy, not a new, independent problem in the delay/FK
  propagation (which is exact, analytical, and separately verified not to be the source of
  error).

## Answers to the six directive questions

1. **Has the model learned magnet-to-beam response beyond predicting little or no movement?**
   **Yes on known configurations, not clearly on unseen ones.** By a fair vector-displacement
   metric (magnitude and direction together), it beats a trivial zero-displacement prediction
   on known configurations with an unseen movement direction (0.70–0.87mm vs. 1.07mm), but is
   statistically indistinguishable from that same trivial baseline on genuinely unseen
   configurations (1.08–1.13mm vs. 1.13mm). An earlier version of this answer cited a "≈3x
   better than predicting zero displacement" figure that used a magnitude-only metric, which
   hid the direction errors responsible for this gap — corrected in Section 5. Its advantage
   over the trivial "hold" baseline in actual sequence forecasting is correspondingly small
   (7–16%), a direct consequence rather than a separate finding.
2. **Which translations and rotations does it predict correctly?** Translation-induced
   bending is predicted reasonably (direction cosine 0.5–0.8 at a physically meaningful 3mm
   perturbation). Rotation-induced bending is not (cosine 0.05–0.38, one seed negative) —
   this is the clearest, most specific finding in this phase.
3. **Does paired-displacement training improve local response?** No clear improvement found;
   model B was not consistently better than model A on any metric, and worse on direction
   cosine and wrong-direction rate on every seed. A directly tested, negative result, not an
   assumption.
4. **Does performance generalize to held-out configurations?** This is the central weak
   point: no, not well — a ~15x degradation relative to held-out-direction-on-known-
   configuration performance.
5. **How far into the future are predictions useful?** The anchored forecast is calibrated and
   usable in form through h=15 (open-loop, anchoring convention correctly applied), but its
   absolute value-add over the trivial hold baseline is modest at every horizon tested
   (7% at h=3 to 16% at h=15) — "useful" only in a narrow sense.
6. **Is the next justified step more response-learning work, broader insertion coverage, or
   integration into the planner?** **More response-learning work** (not broader insertion —
   that was deliberately out of scope this round and nothing here argues for changing that),
   and not integration into the planner — the direction and generalization gaps found here
   would propagate directly into any planning use. This report's original answer proposed
   going straight to broader base-configuration coverage; per direct correction, that is not
   yet justified — merely observing that 60 centers is sparse does not establish that more
   centers would close the gap, and the translation/rotation asymmetry (cosine 0.5–0.8 vs.
   0.05–0.38) shows the weakness is not uniform across the workspace, so scattering more
   configurations everywhere is not obviously the efficient fix. The better-justified next step
   (Section 10) is a **rotation-isolation experiment** — fixed magnet positions, varied
   orientation only, architecture held fixed, testing local fit / interpolation-across-
   orientation / transfer-across-position separately — before deciding whether the remedy is
   more rotation-specific data, more positional coverage, or something else entirely. A
   controlled base-configuration learning curve (coverage count vs. a fixed held-out set) is
   the right way to test the coverage hypothesis directly, and is planned conditionally on
   what the rotation-isolation experiment finds (Section 10).

## Deliverables

- Scripts (runnable, exact commands below): `section3_generate_paired_dataset.py`,
  `section3b_build_splits.py`, `section4_train_compare.py`, `section5_evaluate.py`,
  `section6_sequence_test.py`.
- Data/provenance: `section3_base_configs.json`, `section3_pairs.json`,
  `section3_diagnostics.json`, `section3_splits.json`, `section3_manifest.json` (budget/coverage/
  repeatability), `section4_training_results.json` (training curves, all seeds, lambda
  selection), `section5_evaluation.json`, `section6_sequence_test.json`.
- Checkpoints: `model_A_seed{0,1,2}.pt`, `model_B_seed{0,1,2}.pt`.
- Visual demo: `figures/section6_response_demo.png` — predicted-vs-true displacement
  (including failure cases, colored by direction cosine), a direction-cosine histogram, and one
  prescribed-sequence demo (true vs. anchored vs. absolute predicted tip motion over 15 ticks).

### Exact reproduction commands (from the repository root, `PYTHONPATH=.`)

```
python3 proper_research/learning/phase6_response_learning/scripts/section3_generate_paired_dataset.py
python3 proper_research/learning/phase6_response_learning/scripts/section3b_build_splits.py
python3 proper_research/learning/phase6_response_learning/scripts/section4_train_compare.py
python3 proper_research/learning/phase6_response_learning/scripts/section5_evaluate.py
python3 proper_research/learning/phase6_response_learning/scripts/section6_sequence_test.py
python3 proper_research/learning/phase6_response_learning/scripts/section10_rotation_isolation.py
python3 proper_research/learning/phase6_response_learning/scripts/section11_learning_curve.py
```

## Addendum — findings from the follow-up investigation requested after the first version of
## this report (outlier check, fair-comparison correction, rotation isolation, learning curve)

This phase was extended after its first readiness report with four pieces of targeted
follow-up work, all directly requested rather than self-initiated: (1) investigating the 52mm
displacement outlier (`SECTION8_OUTLIER_INVESTIGATION.md`), (2) correcting overclaiming
language and a feasibility/budget error (`SECTION3_PAIRED_DATASET.md`,
`SECTION4_TRAINING.md`), (3) reconciling Section 5's metrics into fair comparisons with an
explicit vector-error metric (`SECTION5_PHYSICAL_UNDERSTANDING_EVALUATION.md`), and
(4) a rotation-isolation experiment followed by a controlled learning curve
(`SECTION10_ROTATION_ISOLATION.md`, `SECTION11_LEARNING_CURVE.md`). The net effect on this
report's conclusions:

- The dataset contains at least one genuine equilibrium bifurcation (not a data or solver
  error) — a real source of non-smoothness no amount of added data can fix by itself.
- The model's advantage over simply predicting no movement, by a fair vector metric, is real on
  known configurations with an unseen direction but statistically indistinguishable from the
  trivial baseline on genuinely unseen configurations — weaker than this report first claimed
  using a magnitude-only metric.
- The rotation-isolation experiment cleanly shows the model fits and interpolates orientation
  response well at a familiar position, but fails to transfer that response to an unseen
  position (direction cosine goes from ~0.98 to slightly negative) — the bottleneck is
  specifically position generalization, not architecture capacity or orientation interpolation.
- The controlled learning curve directly tested, rather than assumed, whether more scattered
  base configurations close this gap: across a 5-to-42-configuration range, the vector
  displacement error on the fixed test set is essentially flat (1.08–1.19mm throughout) and
  stays near the trivial baseline — **"insufficient coverage" is not well-supported as a
  sufficient fix within this tested range**, though a much larger increase in coverage, a
  different input representation, or the workspace's genuine non-smoothness each remain
  plausible, undistinguished explanations for why more of the same did not help.

**Revised answer to directive question 6** (supersedes the original answer above): the
single most specific, evidence-backed next step is **not** simply generating more scattered
base configurations in this same representation — that was tested directly and did not show
the expected benefit. The better-justified next steps, in order, are: (i) test a substantially
larger coverage increase (order of magnitude, not 42→60) before concluding coverage is
irrelevant, since this phase's budget only tested a much narrower range; (ii) investigate
whether a different input representation (e.g. features that make position changes locally
smoother, or an architecture that conditions more explicitly on a reference/anchor
configuration) generalizes across position where the current one does not; (iii) characterize
how much of the workspace is affected by genuine bifurcations like the one found in Section 8,
since that would cap any single continuous model's achievable accuracy regardless of data
volume or representation. None of these is yet justified as a large undertaking — each is a
further bounded response-learning check, still short of planner integration.

## What this phase is, named accurately

This is **supervised physical-model learning of the beam's quasi-static equilibrium response**
— not policy learning, not adaptive control, and the result does **not** authorize hardware
execution, adaptation, or an RL campaign (none were attempted). It establishes a nominal
response predictor whose main, specific, well-evidenced weakness — generalization to unseen
magnet configurations, and rotation-induced bending specifically — is the concrete target for
the next bounded round of response-learning work, not a reason to move on to planner
integration yet.
