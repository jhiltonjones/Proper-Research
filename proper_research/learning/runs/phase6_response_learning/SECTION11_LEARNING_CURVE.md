# Section 11 — controlled base-configuration learning curve

Script: `phase6_response_learning/scripts/section11_learning_curve.py`
Data: `runs/phase6_response_learning/section11_learning_curve.json`

This directly tests whether configuration coverage is the limiting factor for generalization
to unseen configurations — rather than merely asserting that 42 training configurations is
sparse, as the earlier version of this report did. No new nonlinear solves: training-set size
is varied using **nested subsets** of the existing, already-generated 42 train-split
configurations (5, 10, 20, 30, 42 configs), with the **evaluation set held completely fixed**
(the existing 9-configuration, 72-pair test split) and the architecture, loss, normalization,
and seeds (3) identical at every point on the curve.

## Results

| Training configs | Training pairs | Test vector displacement error (mm) | Test direction cosine |
|---|---|---|---|
| 5 | 30 | 1.115 ± 0.009 | 0.14 |
| 10 | 60 | 1.178 ± 0.031 | −0.15 |
| 20 | 120 | 1.157 ± 0.026 | 0.26 |
| 30 | 180 | 1.187 ± 0.006 | 0.35 |
| 42 (full) | 252 | 1.097 ± 0.036 | 0.46 |

**The vector displacement error is essentially flat** across an 8.4x increase in training
configurations (1.10–1.19mm throughout, no clear decreasing trend) — and stays close to the
trivial zero-displacement baseline's own 1.13mm (Section 5) at every point, including with the
full 42-config training set. **Direction cosine does show a modest, non-monotonic but broadly
improving trend** (0.14 at 5 configs to 0.46 at 42), suggesting coverage has *some* effect on
direction learning specifically, just not enough within this tested range to move the primary
vector-error metric.

## A confound checked and ruled out

Base configuration 37 (confirmed bifurcation-adjacent, `SECTION8_OUTLIER_INVESTIGATION.md`) is
present in every subset from 5 configurations upward (position 4 in the fixed random shuffle
used to build nested subsets). Re-running the same curve with config 37 excluded entirely from
the eligible training pool gives the same qualitative result (vector error 1.08–1.12mm flat
across 5–41 configs, cosine 0.15–0.50 non-monotonic but improving) — the flat vector-error
curve is not an artifact of this one known-anomalous configuration.

## Conclusion

**This does not support "more scattered configurations within the same regime will close the
generalization gap," at least not within the 5–42 config range tested.** This is a direct,
honest answer to the question actually asked — not the answer the earlier, uncorrected version
of this report assumed. Three possibilities remain open and are not distinguished by this
experiment alone: (a) a meaningfully larger increase in coverage (well beyond 42, e.g. several
hundred configurations) might still help but was not tested, since generating that much new
data was outside this bounded phase's budget; (b) the compact 7-dimensional-input MLP may need
a different input representation to generalize across magnet position in this workspace, not
just more examples of the same representation; (c) genuine non-smoothness (Section 8) in parts
of the workspace may cap the achievable accuracy for any single continuous regression function,
independent of how much data it is given. Distinguishing these is future response-learning
work, not resolved here.

## Task status

Done (#222). This completes the targeted follow-up investigation requested after Section 7's
first readiness report; the final report (`SECTION7_READINESS_AND_FINAL_REPORT.md`) is updated
accordingly (Section 12 addendum below) rather than re-answering the six directive questions
from scratch.
