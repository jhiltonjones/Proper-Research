# Phase 4D Section 2 — Reconciling Phase 4C's reporting

## 2A — Magnet working distance: three different quantities, previously conflated

Three genuinely different distances exist in this codebase; Phase 4C's
Section 5/7 used a fourth, self-chosen one without grounding it against any
of the real three. Corrected here, nothing in the hardware/production
code changed:

| quantity | value | measured from -> to | source |
|---|---|---|---|
| **Magnet-to-beam-BASE reviewed exclusion** | 230mm (reviewed), 233mm (commanded, +3mm robust margin) | magnet center -> beam base | `rectangle_stage_a/common.py: MAGNET_BEAM_BASE_REVIEWED_BOUNDARY_MM = 230.0`, `MAGNET_EXCLUSION_ROBUST_MARGIN_MM`. A **minimum-clearance safety constraint**, not a working/target distance, and anchored at the **beam base**, not the tip or lumen. |
| **Magnet-to-lumen-centerline target standoff** | 120-140mm (`mag_center_standoff_m`: 0.14 in `lab_ready_mpc.py`, 0.12 in `lab_ready_mpc copy.py`/`mpc_class.py`, 0.13 in `no_path_plan_mpc.py`) | magnet position -> nearest lumen centerline reference point (`Cc`/`self.lumen_C`, i.e. roughly where the tip is being steered) | `control/lab_ready_mpc.py:858` and siblings — this is the production MPC's actual **soft-constraint target**, the closest real analog to a "working distance." |
| **Phase 4C Section 5's "30mm target standoff"** | 30mm | synthetic magnet position -> nominal/unbent TIP, round number | `section5_mechanical_sensitivity.py` — an **arbitrary, self-chosen round number for a controlled sensitivity probe**, explicitly labeled "target standoff" in that section, never claimed as a hardware-derived value there. |
| Robot TCP workspace | not a distance to the beam at all | UR base -> magnet TCP | unrelated quantity; not conflated with the above in Phase 4C, noted for completeness per the directive's request to distinguish it. |

**What was actually wrong**: `PHASE4C_MANIFEST.md`'s own Q5 answer and
limitations section called the 30mm figure **"realistic"** (in quotes,
but still asserted) and said magnet-tip separation "remains unrealistic
relative to a deployed system's likely working standoff" — this
overstated Section 5's own framing (an arbitrary probe value) into an
implied hardware-grounded claim, and did so **without ever checking it
against `mag_center_standoff_m`**, the actual documented production
target (120-140mm, 4-5x the 30mm figure, not 30mm). Corrected: **there is
no record of 30mm being a physically justified or production-derived
working distance anywhere in this codebase.** The only genuine
hardware-framework analog is the 120-140mm lumen-centerline standoff
target, which is itself a *target*, not a hard constraint, and is a
completely different reference point from the 230/233mm beam-base
exclusion radius. Phase 4C's own finding that the dataset's actual
sampled magnet-tip separation (median 220-250mm) is far from a
"realistic" value should be re-read against the **120-140mm** figure, not
30mm — making the gap (220-250mm actual vs. ~130mm target) real but
roughly **half** as large a multiple as Phase 4C's manifest implied
(~1.7-2x off target, not ~7-8x). No exclusion boundary, working-distance
target, or any other physical constraint was changed by this correction
— it is a reporting fix only.

## 2B — Computational budget: 10Hz / 100ms period / 70ms solver deadline, not "100Hz"

Phase 4C's own `SECTION2_RECONCILIATION.md` (written during Phase 4C
itself, addressing a *different*, Phase-4B-era inconsistency) already
correctly established: production control period is
`CONTROL_PERIOD_S = 0.1` (100ms, `phase3a_sim/delay_model.py`, 10Hz), and
the production MPC controller (`controllers/mpc_delay_aware/`) reserves a
stricter **`DEADLINE_S = 0.070`** (70ms) solver-specific deadline inside
that cadence (`sustained_worker_deadline_test.py`,
`part_e_real_schedule_comparison.py`). That correction was never
propagated into Phase 4C's own later Section 15, which separately framed
its compute-benchmark result as "leaves >99% of even a 100Hz budget
free" — **phrasing that could be misread as a production-rate claim**.
Corrected: the production system runs at **10Hz (100ms period, 70ms
solver deadline)**, not 100Hz; Section 15's 100Hz framing was only ever
meant as an extra-conservative illustrative check that the NN forward
passes (0.015-0.24ms) are negligible even at a much faster hypothetical
rate than the real one, and should be read that way, not as a claim
about the deployed system's actual control rate. The underlying
numbers (physics solve 64-141ms, Model A linearization 14.8ms, NN
forward 0.015-0.24ms) are unchanged; only the framing is corrected. At
the REAL 70ms solver deadline: the full nonlinear solve (64-141ms)
already exceeds it at every insertion past ~40mm; Model A's local
linearization (14.8ms) fits comfortably; every learned model
(0.015-0.24ms) uses under 0.4% of the deadline.

## 2C — Which analytical predictor is "Model A"?

Two *different* conventions exist across this phase's own code, and
neither is the production MPC's actual prediction equations:

1. **`build_episode_arrays(episode, lin)`** (`phase4b_adaptive_prediction/models/differentiable_rollout.py:31`) — used to build `nominal_delta` for essentially every training target and every Model A baseline number in Sections 6/8/9/10/11/12/13/14 of Phase 4C. Its own docstring: *"the FROZEN-linearization nominal_delta"*. `lin = linearize_corrected(plant, episode[0].observable)` is computed **once, at episode start (tick 0)**, and the same linear model is used to predict `nominal_delta` at **every** subsequent tick of that episode, however long. This is **a single local Jacobian frozen at episode start, never re-linearized**, not a "freshly relinearized" one.
2. **`rollout_analytical_corrected(episode, plant, t0)`** (`causal_baselines.py:81`) — re-linearizes **at `t0`** (the rollout's own starting tick, which can be mid-episode), then uses that single linearization for the whole forecast from `t0` onward. This is closer to "fresh" but is still frozen across the forecast horizon, and `t0` in Phase 4C's own usage (Section 13's Protocol A) was always a fixed early tick (10), not genuinely re-linearized at every real tick.

**Neither is**: a precomputed Jacobian *schedule* along a reference
trajectory (`phase3a_sim/analytical_predictor.py`'s
`build_jacobian_schedule_verified`, used elsewhere in this codebase for
the default/rectangle plans but never as "Model A" in Phase 4A/4B/4C),
nor the production MPC's actual prediction equations
(`controllers/mpc_delay_aware/`), which this phase has never run.

**Correction, to be applied going forward in Phase 4D**: every claim of
a learned model "beating Model A" in Phase 4C (Sections 10/11/13/14) is
specifically a claim against convention (1) above — a Jacobian frozen at
episode start and never updated, which is the *weakest*, least-adaptive
form of analytical prediction available in this codebase. **This
superiority must not be generalized to "beats analytical MPC prediction
in general"** — a periodically or continuously re-linearized analytical
predictor (closer to what a real controller would do) was never
benchmarked in Phase 4C and would be expected to degrade less over long
horizons than the frozen version, likely narrowing or reversing some of
the "learned model wins" reported in Section 10/11/13/14. This is now
tracked as an explicit open question for Phase 4D's own Section 9
evaluation (Protocol B, which at least re-grounds predictions to real
measurements every tick, is the closer of the two protocols to a
genuinely adaptive analytical baseline, but still uses the same frozen-
at-window-start `nominal_delta` internally).

## 2D — Exact coverage, and the Rectangle B question

| dataset | episodes | transitions | insertion range | role |
|---|---|---|---|---|
| Full Phase 4C dataset | 1024 | 106,047 (100,757 valid-binned); 1 solver failure | 25-90mm | source for all splits below |
| Train | 710 | 73,381 | 25-90mm (interpolation only, see below) | training |
| Val | 159 | (not separately logged by tick count; same 27-stratum draw) | 25-90mm | early stopping / model selection |
| Test | 155 | — (40 short <=40mm / 115 long >40mm) | 25-90mm | held-out evaluation |
| S (coverage experiment) | 135 | 12,330 | 25-40mm only | Section 10/11 |
| W (coverage experiment) | 142 | 12,944 | 25-90mm, stratified, volume-matched to S | Section 10/11 |
| L (coverage experiment) | 710 | 73,381 | 25-90mm (= the full train split) | Section 10/11, Section 12 |
| Matched conditions A-H | 180 (9 x 20) | ~16,992 (Section 8) | fixed ~39mm per pairing | Section 8/12/13 |
| **Rectangle B** | **0 generated** | **0** | 35-56.4mm | **RESERVED, never evaluated** |

**Rectangle B was never genuinely evaluated in Phase 4C.** Confirmed by
re-reading `SECTION9_SPLITS_AND_EVAL_GROUPS.json`'s own
`10_rectangle_B_untouched_reference` entry: `"status": "RESERVED, NOT
YET GENERATED"`. Section 3's cache-fix verification (132.7s cold
rebuild, 1.9s warm reuse) exercised only the **Jacobian schedule cache**
for Rectangle B's plan directory — it never generated Rectangle B
**episode data** or evaluated any model's predictions against it. The
directive's suspicion is correct and is now the documented, disclosed
status: Rectangle B remains a genuinely untouched, model-selection-blind
reference. Phase 4D's own Section 9 can therefore use it as intended —
a true held-out confirmation set, not "already inspected" — without
needing a separate new trajectory.

**Interpolation vs. extrapolation, disclosed again here**: every one of
train/val/test/S/W/L/matched-conditions/Rectangle-B falls inside the
same 25-90mm research envelope. All comparisons in Phase 4C, and all
comparisons in Phase 4D unless stated otherwise, are **interpolation
within this envelope**, never a test of extrapolation beyond it.
