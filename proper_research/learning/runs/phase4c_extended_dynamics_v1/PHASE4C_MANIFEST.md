# Phase 4C — Extended insertion-range predictive dynamics learning and
# mechanical adaptation for magnetic guidewire navigation: final manifest

Directive executed autonomously, simulation-only, branch `rl_train`,
2026-12-14/15. Builds on Phase 4A (`runs/phase4a_world_model_v1/`) and
Phase 4B (`runs/phase4b_adaptive_prediction_v1/`). **Nothing in this phase
touched hardware, any production controller, any shared calibration
constant, or committed anything to git.** The extended 25-90mm insertion
envelope is a **simulation-only research envelope** and must not be
propagated to any production insertion-range constant.

## Section index

| # | Title | File |
|---|---|---|
| 2 | Reconcile Model A vs B/C/D comparison inconsistency | (JSON patch to Phase 4B's SECTION9 file, documented in §3's report) |
| 3 | Held-out reference cache bug repair + rectangle A/B identities | `SECTION3_CACHE_FIX.md` |
| 4 | Envelope validation (25-90mm) | `SECTION4_ENVELOPE_VALIDATION.md` |
| 5 | Mechanical sensitivity vs insertion | `SECTION5_MECHANICAL_SENSITIVITY.md`, figures 1-5 |
| 6 | Pilot + full dataset generation | `SECTION6_PILOT_REPORT.md`, `SECTION6_FULL_REPORT.md` |
| 7 | Action/configuration diversity | `SECTION7_DIVERSITY_ANALYSIS.md` |
| 8 | Matched mechanical-response A-H conditions | `SECTION8_MATCHED_CONDITIONS.md` |
| 9 | Dataset splitting, 10 eval groups | `SECTION9_SPLITS_AND_EVAL_GROUPS.md` |
| 10/11 | S/W/L coverage experiment + training | `SECTION10_11_COVERAGE_AND_TRAINING.md` |
| 12 | Adaptive memory (D5/D15/D30/DP) + ablations | `SECTION12_ADAPTIVE_MEMORY.md` |
| 13 | Protocol A/B, full metric suite | `SECTION13_PROTOCOL_AB_FULL_EVAL.md` |
| 14 | Success criteria, evaluated | `SECTION14_SUCCESS_CRITERIA.md` |
| 15 | Computational/physical benchmarks | `SECTION15_BENCHMARKS.md` |
| 16 | Figures (12) + animation | `SECTION16_FIGURES.md`, `figures/` |

## The 11 research questions, answered

**Q1. Was Phase 4B's own Model A vs B/C/D comparison internally
consistent?** No — Section 2 found and fixed a reversed rectangle-A/B
sample-count claim in Phase 4B's own JSON (`SECTION9_...json`'s
`rectangle_b_frozen_generalization_test` block), corrected via an
additive provenance-tagged patch, original text preserved.

**Q2. Was the held-out reference cache bug real, and is it fixed and
verified?** Yes — `build_jacobian_schedule_verified()` now rejects any
cached schedule whose reference-array content hash or calibration
provenance doesn't match, rather than silently reusing a stale cache.
Verified: default plan unaffected (2.1s), rectangle B forced a correct
cold rebuild (132.7s) then reused its own fresh cache correctly (1.9s).
Rectangle A = 213 samples, rectangle B = 280 samples, insertion
35.0-56.4mm — ground-truth identities now documented, correcting Q1's bug.

**Q3. Is the 25-90mm insertion envelope physically and numerically valid
for a simulation-only study?** Yes, with a documented structural change
at ~40mm: the magnetic tip caps at 40mm (`effective_lengths`), so above
that a non-magnetic wire segment appears for the first time in this
research program (Phase 4A/4B never exceeded 40mm). Solver converges at
every tested insertion 25-90mm; mesh refinement (N10 vs N20) agrees.

**Q4. How does mechanical sensitivity vary across 25-90mm, and does this
matter before scaling data?** Yes, substantially — lateral bending
sensitivity and local nonlinearity both increase markedly past the 40mm
tip-cap boundary (wire EI is 12.5x softer than the tip's), and Section
15 shows solver cost roughly doubles there too. This is why Section 10/
11/12's short (<=40mm) vs long (>40mm) partition is used throughout,
not an arbitrary split.

**Q5. Did the extended dataset actually achieve higher configuration
diversity, specifically in the physically relevant (not just commanded)
sense?** Partially. Commanded joint-velocity diversity is high (~90°
mean pairwise angle). Physical dipole-orientation diversity is barely
different from Phase 4A/4B's old (13-40mm) dataset (10.09° vs 9.54°)
because magnet-tip separation remains far from a working standoff in
both datasets (median ~220-250mm) — an inherited property of joint-
space-random sampling, disclosed as a limitation, not fixed in this
phase. **Correction (Phase 4D Section 2A)**: "30mm" above was Section
5's own arbitrary round-number choice for a controlled sensitivity
probe, not a hardware-derived value; it should not have been called
"realistic" here. The genuine production-framework analog is
`mag_center_standoff_m` (120-140mm, magnet-to-lumen-centerline target in
`control/lab_ready_mpc.py` and siblings) — against that figure the gap
is real but roughly half as large a multiple (~1.7-2x off target, not
~7-8x). See `runs/phase4d_persistent_dynamics_v1/SECTION2_RECONCILIATION.md`.

**Q6. Are the Section 8 matched mechanical-perturbation conditions (A-H)
genuine, and does a step vs. gradual change matter?** Yes, genuine:
B-E conditions produce real tip-position differences (0.63-0.79mm) from
a true-physics (not estimation-noise) source. Step and gradual changes
converge to identical post-transition trajectories (the solver is
quasi-static/memoryless) and differ only during the transition window
itself (0.11-1.53mm mid-ramp).

**Q7. Does broader insertion-range coverage, at fixed training volume,
improve long-insertion accuracy — and at what cost?** Yes to both halves:
S->W (matched ~12.3-12.9k volume) improves model_C's long-insertion h15
error by 15.5% and model_B's by 39%, but **measurably costs short-
insertion accuracy** for both (a genuine, quantified trade-off — Section
10/11 Finding 1).

**Q8. Does increased training data volume, at fixed coverage, improve
accuracy — and for which architectures?** Yes for model_B/model_C
(W->L, ~5.7x more data: 28-36% error reduction at h15 on both
partitions). **No for Model D** (sliding-window variant) — it gets worse
with more data under the fixed-epoch-budget training recipe used, flagged
as a likely optimization-budget artifact rather than a volume-vs-
recurrent-architecture law (Section 10/11 Finding 2; investigated further
in Q10).

**Q9. Can any learned model surpass the analytical physics baseline
(Model A), and under what conditions?** Yes, but only with the full
dataset (L) — on S or W alone, no learned model clearly beats Model A on
long insertion. On L, model_B and model_C both beat Model A by mean
(28-36% better at h15) — **but by the stricter, more honest RMSE/Protocol-
B metric (Section 13/14), the win narrows to a qualified ~18-19% for
model_B and model_C actually loses to Model A on short-insertion RMSE**.
**model_B is the only model that clears every predefined success
criterion (Section 14); model_C does not, on short-insertion tail risk.**
This correction of Section 10/11's own headline framing is the single
most important honesty check in this phase.

**Q10. Does a longer or fundamentally different adaptive-memory mechanism
fix Model D's known weaknesses?** Window length is not the bottleneck
(D5->D15->D30 buys only ~15%, all three remain 4-7x worse than model_B/C).
The mechanism is: ablation-confirmed, **D30's sliding-window re-encoded
context is net harmful** — a model with its context zeroed out beats the
same model using its real, causally-updated context, at every metric
tested. A genuinely persistent recurrent context (DP, new in this phase)
is, by contrast, ablation-confirmed **net helpful** (removing it triples
steady-state error) and degrades far less with horizon, despite training
on 5.7x less data and a simpler recipe. Directional evidence, not a
finished replacement (Section 12).

**Q11. Are the learned models computationally practical, and do they
meet predefined success criteria overall?** Computationally, yes,
decisively — every learned model is 60-9000x cheaper per tick than a
full physics solve and >99% of a 100Hz control budget is left free
(Section 15). Against the four predefined success criteria (Section 14):
**model_B passes all four** (one qualified); model_C fails one (short-
insertion RMSE tail risk); Model D's deployed (sliding-window) form fails
three of four; its experimental persistent-context variant (DP) passes
the one criterion it was evaluated against (context usefulness) but was
not evaluated on the others under a matched protocol.

## What this phase did NOT establish (disclosed limitations)
- DP (persistent context) was trained on W (12.9k), not L (73.4k), and
  with a simpler non-curriculum recipe — its comparison to D5/D15/D30 is
  directional, not a fully matched ablation.
- Model D's underlying architecture (GRU-encoded sliding-window context)
  was shown harmful but not repaired within this phase — Section 12's
  finding motivates a persistent-state redesign, which was prototyped
  (DP) but not taken to full parity with D5/D15/D30's training budget.
- Magnet-tip separation (Q5) remains far (~1.7-2x) from the production
  framework's actual 120-140mm lumen-centerline standoff target
  (`mag_center_standoff_m`) — corrected from an earlier, ungrounded
  "~30mm" comparison, see Phase 4D Section 2A; no change to the sampling
  methodology that produces this was attempted.
- Protocol A (the convention Phase 4B and this phase's own Section 10/11
  used throughout) is shown in Section 13 to structurally understate risk
  relative to Protocol B — prior-phase headline numbers that relied on
  Protocol A alone should be read with that caveat.
- No hardware validation of any kind. All insertion-range, stiffness, and
  magnetic-coupling values used here are simulation-only; the 90mm upper
  bound is a research envelope, never a production constant.

## Artifacts
Datasets: `datasets/pilot/`, `datasets/full/` (1024 episodes, ~104k
transitions), `datasets/matched_conditions_AH/` (180 episodes, 9
conditions x 20). Checkpoints: `checkpoints_S_W_L/` (27 runs: B/C/D x
S/W/L x 3 seeds), `checkpoints_section12/` (D15/D30/DP x 3 seeds).
Splits: `SECTION9_SPLIT_ASSIGNMENT.json`, `normalization_stats_phase4c.json`.
Figures: `figures/` (12 PNGs + 1 GIF). All raw result JSONs named
`SECTION{N}_*.json` alongside each section's `.md` report.
