# Phase 5D Section 8 — conditional bounded RL pilot: gate check and decision

The directive makes the RL pilot conditional: it is to be attempted **only if the structured
predictor passes the checks** established in the earlier sections of this phase. This section
evaluates that gate explicitly, against the evidence actually collected in §4, §5, §6 (and §7,
appended below once its closed-loop run completes) — not against a hoped-for outcome.

## 8.1 The gate, and the evidence against it

The implicit standard an RL pilot over this predictor would need to clear: the structured,
FK-anchored learned model should show some genuine benefit — in one-step accuracy, multi-step
accuracy, or candidate ranking/planning quality — over (a) a trivial baseline and (b) the much
simpler analytical local-Jacobian linearization already used everywhere else in this project.
If it shows no such benefit anywhere, there is no principled basis for spending a bounded RL
budget learning a policy or value function *on top of* a predictor that is not demonstrated to
help in the first place — the directive's own instruction not to assume implicit-FK-learning
was the prior failure cause cuts both ways: explicit structure must be shown to help, not
simply assumed to.

| Check | Result | Verdict |
|---|---|---|
| §4 one-step accuracy vs. trivial zero-displacement baseline | Anchored model MAE 0.276–0.279mm vs. baseline 0.267mm, indistinguishable, model slightly worse | **FAIL** |
| §4 one-step accuracy vs. no-anchor (M3-style) ablation | 0.277mm, statistically indistinguishable from the anchored variant | No input-structure advantage found |
| §4 multi-step accuracy (lead 1–15 ticks) vs. analytical Jacobian | Jacobian 9–260x more accurate at every lead time (e.g. lead=15: 0.168mm vs. 1.700mm) | **FAIL** |
| §4 multi-step accuracy vs. trivial "hold" baseline | Structured model worse than hold at every lead time | **FAIL** |
| §6 candidate-ranking regret vs. analytical Jacobian (H=5, H=15) | Structured regret ~2x Jacobian's at both horizons (0.328 vs 0.170 at H=5; 1.532 vs 0.800 at H=15) | **FAIL** |
| §6 ranking correlation with oracle vs. analytical Jacobian | Structured Spearman 0.44/0.28 vs. Jacobian 0.72/0.48 (H=5/H=15) | **FAIL** |
| §5 critic/terminal-value reliability (if an RL pilot bootstrapped from it) | Mean abs error ~5.2 reward-units under the corrected contract — large relative to typical returns | Not a usable terminal-value signal either |

**Every comparative check the structured learned predictor was put through in this phase, it
lost to the far simpler analytical Jacobian linearization already in routine use elsewhere in
this project — not narrowly, but by roughly an order of magnitude on raw tip-prediction
accuracy and by roughly 2x on downstream planning regret.** No check in §4 or §6 found an
advantage for explicit FK-based input structure over either a trivial baseline or the existing
analytical baseline.

## 8.2 Decision: the gate is not met — no RL training is run

**No bounded model-based RL pilot is trained in this phase.** This is not a default avoided for
lack of time or compute; it is the designed outcome of a conditional gate whose condition was
checked honestly and found unmet. Training a policy or value function on top of a predictor
and planner that do not yet outperform the existing analytical baseline would not test
anything the directive asked this phase to test (whether explicit structure improves
prediction and control) — it would simply add a second, more expensive, less interpretable
layer on top of an already-negative result, and risk the directive's own explicit concern
about calling something "RL" that adds nothing a correctly-wired planner did not already give.

This directly answers one of the directive's six closing questions (§10): **"Did explicit
kinematics improve the physical prediction/control pipeline?"** — no, not in this bounded
pilot, at this task scale and modest-deflection regime. The predictor's architecture is sound
(verified via smoke tests in §3) and its objective wiring is sound and fully explicit (§5),
but neither closes the gap to the analytical baseline this project already has.

## 8.3 What would need to be true before an RL pilot is justified

Per the directive's instruction to name what remains rather than stop at another proposal:

1. **The structured model would need to beat the analytical Jacobian** on at least multi-step
   accuracy or candidate-ranking regret, at the horizons this project actually plans over (5
   and 15 ticks) — not merely match a trivial baseline.
2. If it cannot, the more promising avenue (not pursued here, out of this phase's scope) is
   **combining**, not replacing: e.g. using the analytical Jacobian as the primary multi-step
   predictor and reserving a learned correction only for the regime where the Jacobian is
   known to be weakest (larger deflections, closer to where the beam's response becomes more
   nonlinear) — the current bounded dataset's coverage (§4.4) does not resolve whether that
   regime was even exercised.
3. Any future RL pilot would still need a reliable terminal-value estimate (§5.2 found the
   existing critic's is not, even under the corrected contract) or else stay strictly
   finite-horizon, as this phase's planner already does.

## Task status

Task #203 complete (gate evaluated; RL correctly not attempted). Proceeding to §9 (timing
profile) and §10 (deliverables + decision manifest).

## Correction (2026-12-22) — the gate standard itself was wrong

Per the project's append-only convention, this section's original conclusion above is kept
verbatim; it is now superseded by direct user correction, not by further analysis.

**§8.3 point 1 above stated the gate as "the structured model would need to beat the
analytical Jacobian."** The user corrected this directly: *"Start the bounded RL pilot only
if useful constrained control is demonstrated. Nominal superiority over the analytical
Jacobian is not required."* That is the real standard, and this section's gate decision was
evaluated against the wrong one.

Re-evaluated under the corrected standard, using the matched-horizon, uniformly-constrained,
reproducible closed-loop re-run in `SECTION14_MATCHED_HORIZON_CLOSED_LOOP.md`: useful
constrained control **was** demonstrated — not by the structured learned predictor, but by the
same explicit, audited, feasibility-gated planning architecture driven by the analytical
Jacobian (variant A), which outperformed the frozen TD-MPC2 checkpoint, the wrapped analytical
teacher, and zero-hold on every one of 4 matched-horizon decision points tested. Per the
corrected gate, this is sufficient to start the bounded RL pilot; see
`SECTION15_BOUNDED_RL_PILOT.md` and the final decision in `SECTION16_REVISED_DECISION_
MANIFEST.md`.
