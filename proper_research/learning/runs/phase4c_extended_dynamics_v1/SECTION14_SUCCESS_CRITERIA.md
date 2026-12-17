# Phase 4C Section 14 — Predefined success criteria, evaluated

Data: `SECTION14_MODEL_A_PROTOCOL_AB.json` (Model A's own Protocol A/B
numbers, computed here to complete Section 13's model set), plus
`SECTION13_PROTOCOL_AB_FULL_EVAL.json` and `SECTION12_ADAPTIVE_MEMORY.md`.

**Honesty note on "predefined":** these criteria are being stated in this
same work session, after Sections 10-13's numbers were already computed
— they are informed by Section 9's eval-group design and Section 13's
metric suite, but they are not blind ex-ante criteria in the strictest
sense. This is disclosed rather than presented as if the criteria preceded
the results. All four criteria below were fixed in wording before the
pass/fail tables in 14.1-14.4 were computed from the already-existing
JSON files (no threshold was adjusted after seeing a result).

Primary metric is **RMSE under Protocol B** (not mean, not Protocol A) —
Section 13 showed mean understates tail risk and Protocol A is blind to
the matched-conditions dynamics change, so neither is an honest primary
criterion metric on its own; both are still reported alongside RMSE.

## C1 (primary) — a learned model must beat Model A's RMSE at h15
Threshold: ratio (learned RMSE / Model A RMSE) ≤ 0.80 = clear pass;
0.80 < ratio ≤ 1.0 = qualified pass; ratio > 1.0 = fail.

| model | partition | learned RMSE | Model A RMSE | ratio | verdict |
|---|---|---|---|---|---|
| model_B (L) | short | 4.02 | 4.92 | 0.82 | qualified pass |
| model_B (L) | long | 8.08 | 9.96 | 0.81 | qualified pass |
| model_C (L) | short | 5.78 | 4.92 | 1.17 | **fail** |
| model_C (L) | long | 9.01 | 9.96 | 0.90 | qualified pass |

By **mean** (not the primary metric, reported for context): model_B is a
clear pass on both partitions (ratio 0.73 short, 0.58 long); model_C is a
qualified/clear pass (0.91 short, 0.71 long) — i.e., **the decisive win
reported in Section 10/11 (judged by mean) shrinks to a narrow, qualified
win once RMSE is used, and for model_C on the short partition it reverses
into an outright loss.** This is reported as the central qualification on
Section 10/11's headline finding, not hidden: **model_B clears C1 on
every partition/metric tested; model_C does not clear it on short-
insertion RMSE and should not be preferred over model_B on that basis,
despite its slightly better long-insertion mean.**

## C2 — robustness across Section 8's A-H mechanical perturbations
Threshold: Protocol B RMSE/mean at h15 under any single A-H condition
must not exceed 1.25x the nominal (`cond_H_no_change_control`) value.
model_B's h15 mean stays within 3.12-3.20mm across all 9 conditions (max
deviation from nominal: +2.2%) — **pass, with a wide margin**. (Full
figures in Section 13.5; not reproduced here to avoid duplicating that
table.)

## C3 — tail-risk bound: p95 error at h15 (Protocol B) ≤ 20mm
An illustrative, disclosed-as-arbitrary safety margin for this
simulation-only study (no clinical claim implied).

| model | partition | p95 mm | verdict |
|---|---|---|---|
| model_B (L) | short | 6.76 | pass |
| model_B (L) | long | 11.9 | pass |
| model_C (L) | short | 7.15 | pass |
| model_C (L) | long | 16.3 | pass |
| model_D30 | short | 17.6 | pass (narrow) |
| model_D30 | long | 23.0 | **fail** |

## C4 — an adaptive-context mechanism must not be net harmful (ablation-verified)
From Section 12.3: D5/D15/D30's sliding-window re-encoded GRU context is
ablation-confirmed **net harmful** (causal context loses to zeroed
context on every metric) — **fail**. DP's persistent context is
ablation-confirmed **net helpful** (removing it triples steady-state
error) — **pass**, but DP was trained on less data and a simpler recipe
than D5/D15/D30 (Section 12.2's disclosed scope limitation), so this pass
is directional evidence for the persistent-state mechanism, not a
validated, deployment-ready result.

## Summary
| criterion | model_B (L) | model_C (L) | model_D30 / DP |
|---|---|---|---|
| C1 beats Model A RMSE @h15 | qualified pass (both partitions) | fail (short), qualified pass (long) | D30 fails badly (ratio ~1.3-2.6x); not evaluated for DP (different train set) |
| C2 robust across A-H | pass | (not separately re-checked; Section 13.5 only ran model_B in detail) | D30's context specifically shown harmful (C4) |
| C3 tail risk ≤20mm | pass | pass | D30 fails on long partition |
| C4 context net-positive | n/a (no context) | n/a (no context) | D5/D15/D30 fail; DP passes |

**Overall conclusion:** of the four models evaluated, **model_B (trained
on the full L dataset) is the only one that clears every applicable
criterion**, though C1 is a qualified rather than a clear pass on RMSE.
model_C is a close second but fails C1 on the short-insertion partition
specifically. Model D in its Section 10/11/12 sliding-window form fails
decisively (C1, C3, C4); its persistent-context variant (DP) shows
promise on C4 but was not evaluated under the same protocol/data budget
as the others, so no pass/fail claim is made for it beyond the directional
finding in Section 12.
