# Section 12 — Corrected candidate-ranking evaluation

## 12.1 What was wrong, precisely

Phase 5A's Section 4 diagnostic
(`runs/phase5a_tdmpc2_v1/SECTION4_CORRECTED_CANDIDATE_RANKING.md`) used "the
episode's own real future continuation" as the tracking reference for
ranking 8 candidates (`mpc/hold/zero/perturb_0-2/alt_orientation_wrist3_±`).
The `mpc` candidate was literally the real action sequence that produced
that future. Scoring candidates by tracking error against a reference built
from one of the candidates itself means that candidate wins by
construction — zero tracking error against a target defined as its own
output — regardless of whether the ranking method (any model, or even a
hand-designed heuristic) has any real skill. That file's own §4.5 disclosed
this directly ("not an independently specified reference trajectory") but
did not fix it; fixing it was explicitly deferred to the curriculum work
(Section 11 there, Section 8 here).

## 12.2 The fix

1. **Independent reference**: the target is now a single Cartesian point
   pulled from `sample_target_pool` (Section 8) — a REAL, already-achieved
   `true_tip_rel_base_m` from an actual Phase 4C episode, paired with an
   EARLIER tick's start state from that SAME episode (so start and target
   are mutually reachable within a real recorded time span), with the
   target tick's own generating joint trajectory never exposed to anything
   that builds or scores candidates.
2. **No candidate is the generating trajectory for anything.** The
   `mpc`-like candidate is now a genuinely separate, imperfect local-
   Jacobian pseudo-inverse proportional-control sequence aimed at the
   independent target (same disclosed privileged local-linearization access
   `AnalyticalLinearizedMPCBaseline` already uses) — built with NO
   knowledge of how the target was actually reached in the original
   episode. `hold`/`zero`/`perturb_0-2`/`alt_orientation_wrist3_±` are
   Phase 3A's own unchanged candidate generator, built as small
   perturbations around this new, non-privileged "aim" candidate.
3. **Ground truth from the real env, not any model.** Every candidate is
   rolled through the REAL nonlinear simulator (`FreeSpaceMPCEnv.step()`,
   save/restore state between candidates), so the ranking ground truth
   carries no model bias of its own.
4. Cost = summed squared 3D tracking error (robot frame) against the fixed
   independent target over a 10-tick horizon, using the real measured tip
   position each tick.

14 scenarios (one target example was filtered by `sample_target_pool`'s own
lateral-deflection criterion, leaving 14 of the requested 15), each a
different real (start, target) pair with target displacement from the
start ranging 12.1–33.3mm.

## 12.3 Results — genuinely non-degenerate

| Candidate | Wins (of 14) |
|---|---|
| `alt_orientation_wrist3_neg` | 4 |
| `alt_orientation_wrist3_pos` | 4 |
| `perturb_2` | 3 |
| `perturb_0` | 2 |
| `mpc` (aim-toward-target) | 1 |
| `perturb_1` | 0 |
| `hold` | 0 |
| `zero` | 0 |

**No candidate wins anywhere close to 14/14 — the opposite of the "36/36
wins by construction" result being corrected.** Five different candidates
win across the 14 scenarios, and the ranking order varies scenario to
scenario (see the raw per-scenario rankings in
`section12_candidate_ranking.json`) — a genuinely contested comparison,
exactly what the directive asks for ("include cases where non-nominal
candidates can genuinely win").

`zero` and `hold` never win and are last or second-to-last in every single
scenario — expected and reassuring: with target displacements of
12–33mm (not the near-motionless segments that made `zero` deceptively
competitive in Section 11's shorter-horizon comparison), doing nothing is
clearly suboptimal here, and the ranking correctly reflects that.

0/112 total candidate rollouts (14 scenarios × 8 candidates) violated the
independent box/velocity feasibility margins — same caveat as Phase 5A's
own Section 4: this is a checked result for this specific bounded candidate
set, not evidence that infeasibility cannot occur for a wider distribution.

## 12.4 An honest, slightly surprising secondary finding

The "aim-toward-target" `mpc`-like candidate — built from a legitimate,
disclosed local-Jacobian linearization aimed directly at the target — wins
only 1/14 scenarios, usually ranking 2nd-3rd (ahead of `hold`/`zero` but
behind one or two of the `perturb`/`alt_orientation` variants built AS
small deviations around it). This is consistent with Phase 5A Section 4's
own addendum finding that a single frozen-Jacobian linearization degrades
for larger motions — plausible here given displacements of 12-33mm are not
small. It was not anticipated or engineered; it is reported as found. It
does not change this section's main conclusion (the ranking test itself is
now non-degenerate), but it is a genuine, mildly counterintuitive result
about the local-linearization candidate specifically, named rather than
smoothed over.

## 12.5 Scope

This is a bounded, 14-scenario diagnostic fixing a specific identified
degeneracy — it does not re-run Phase 5A's original model-ranking-accuracy
comparison (model_A/model_B/model_C/BP/DP) under the corrected objective,
since that would require re-deriving per-model rollout code against this
new independent-target setup, which is additional scope beyond what
Section 12 asks for (fixing the evaluation methodology itself, not
re-running every historical ranking experiment through it). The corrected
methodology (independent target + non-self-referential candidate set + real
ground-truth rollouts) is now available in
`section12_candidate_ranking.py` for any future ranking study that needs
it.
