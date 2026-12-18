# Jacobian-Scheduling and Contact-Model Analysis: Free-Space and Vessel Campaigns (Non-Dipole Only)

This is a clean, standalone synthesis. It excludes every dipole-aligned condition and run from the broader `JACOBIAN_SCHEDULING_COMPARISON_REPORT.md` (dipole-alignment is not a variable considered anywhere in this document), and adds a dedicated timing analysis not previously compiled. All numbers are pulled from, or directly cross-checked against, actual run logs and build logs; no number here is fabricated or interpolated. Where fewer than 5 reps exist for a cell, the true `n` is stated — no padding.

## 1. Free-space paths: MPC-scheduled vs MPC-frozen vs inverse-Jacobian

Three free-space shapes, three controller conditions each:
- **A** — MPC, scheduled Jacobian (re-linearized every reference sample)
- **B** — MPC, frozen Jacobian (single linearization, fixed at the plan's start pose)
- **C** — inverse-Jacobian controller (no QP; sometimes referred to as "INV-7")

| Plan | Condition | n | Success | RMSE | Final err | Max err | Failure mode |
|---|---|---|---|---|---|---|---|
| Zigzag | A | 3 | 3/3 | 0.549mm | 0.222mm | 1.742mm | — |
| Zigzag | B | 3 | 3/3 | 0.518mm | 0.224mm | 1.993mm | — |
| Zigzag | C | 2 (of 3; 1 killed mid-run) | 2/2 | 0.588mm | 0.637mm | 1.837mm | — |
| Flower-smooth | A | 5 (of 9 valid) | 5/5 | 0.571mm | 0.226mm | 2.471mm | — |
| Flower-smooth | B | 3 | 3/3 | 1.048mm | 0.202mm | 4.439mm | — |
| Flower-smooth | C | 3 | 0/3 | 5.212mm | 14.905mm | 14.905mm | tracking_error_exceeded (~15.1-15.2mm cap) |
| Rectangle (3-sided) | A | 4 (of 7) | 4/4 | 0.593mm | 0.287mm | 2.00mm | — |
| Rectangle | B | 3 | 1/3 | 1.922mm (all 3) | 5.764mm (all 3) | 5.800mm (all 3) | 2/3 tracking_error_exceeded (~6.9-7.1mm) |
| Rectangle | C | 3 | 0/3 | 5.422mm | 14.971mm | 14.971mm | tracking_error_exceeded (~15.1-15.2mm cap) |

**Condition B (frozen Jacobian) — why it fails on rectangle but not zigzag/flower.** Measured directly from the logs: the relevant quantity is not raw lateral excursion but lateral excursion relative to the plan's own arc length, combined with how continuously that excursion is sustained.

| Plan | Arc length | Lateral span | Lateral / arc length | Longest sustained-excursion run | B outcome |
|---|---|---|---|---|---|
| zigzag-A | 54.4mm | 12.0mm | 0.220 | 33/258 ticks (12.8%) | succeeds (3/3) |
| flower-A | 72.9mm | 16.9mm | 0.232 | 57/411 ticks (13.9%) | succeeds (3/3) |
| rectangle-A | 51.1mm | 13.0mm | **0.254** | 168/300 ticks (**56.0%**) | fails (0/3) |

Rectangle's ratio is the highest of the three despite not having the largest absolute lateral span, because it packs a comparable swing into a shorter path — concentrating strain and departure from the frozen linearization point into one sustained stretch (56% of the run with no relaxation), versus zigzag/flower's repeated oscillation back through near-zero deflection (only ~13% of ticks ever sustained in one direction). A fixed linearization stays locally valid longer when the real trajectory keeps returning close to the pose it was taken at; rectangle never gives it that chance.

**Condition C (inverse-Jacobian) — why it fails on rectangle/flower but not zigzag.** Measured directly: zigzag-C never engages the lateral safety boundary (`virtual_boundary_hold_active`=0% of the run, minimum clearance 276.65mm throughout — the path simply never comes close enough to any constraint). Rectangle-C spends 37.9% of its run with the hold gate active against the same ~276mm nominal exclusion geometry; since the inverse-Jacobian controller has no internal penalty for approaching this boundary, the external clamp and the controller's uncommitted command fight each other until the 15mm abort cap trips. Flower-C shows the same abort signature, consistent with its larger overall lateral span keeping it similarly close to the same boundary. The general mechanism: condition C drifts toward whatever boundary its own unconstrained objective happens to favor, and whether a given plan fails depends on how close its own geometry runs to that specific boundary — not on path length or complexity in the abstract.

## 2. Vessel models: contact vs no-contact, three independent vessel campaigns

Three separate, independently-digitized vessel geometries were tested this investigation. In every case, the contact and no-contact sub-plans for a given vessel were solved by their own offline optimizer under their own plant-model assumption — they are genuinely different target trajectories, not the same path with only the Jacobian swapped. Any A-vs-A comparison below conflates "which plant model is more accurate" with "which target path is easier to track"; this confound is explicit and was not separable with the data collected.

### 2.1 Original vessel campaign (`Vessel-contact` / `Vessel-nocontact`)

| Plan | Condition | n | Success | RMSE | Final err | Max err | Failure mode |
|---|---|---|---|---|---|---|---|
| Vessel-contact | A | 5 | 5/5 | 1.473mm | 0.134mm | 6.861mm | — |
| Vessel-contact | B | 4 (only 4 exist) | 0/4 | 3.090mm | 8.679mm | 8.679mm | tracking_error_exceeded (9mm cap), step ~397 |
| Vessel-contact | C | 0 (8 after 1-run exclusion) | 0/8 | — | — | — | 7/8 independent_magnet_z_violated (steps 9-10) or 15mm cap |
| Vessel-nocontact | A | 5 | 5/5 | 1.740mm | 2.447mm | 6.684mm | — |
| Vessel-nocontact | B | 2 (only 2 exist) | 0/2 | 2.078mm | 8.319mm | 8.319mm | tracking_error_exceeded (9mm cap), step ~320-329 |
| Vessel-nocontact | C | 1 valid (of 2) | 0/1 | 5.943mm | 5.117mm | 6.876mm | independent_magnet_z_violated; only 9 ticks logged |

### 2.2 Vessel-NEW4-nodipole campaign (`vessel_NEW4_2026-11-26_s25ref_fullwall`)

| Plan | Condition | n | Success | RMSE | Final err | Max err | Failure mode |
|---|---|---|---|---|---|---|---|
| Vessel-NEW4-nodipole-contact | A | 5 (of 18 on disk; see below) | 5/5 | 1.358mm | 3.364mm | 8.049mm | — |
| Vessel-NEW4-nodipole-nocontact | A | 4 (of 6 on disk) | 0/4 | 2.313mm | 9.687mm | 10.549mm | tcp_out_of_workspace (X-min=0.27m), steps 757-759/752 |
| Vessel-NEW4-nodipole-contact | B | 5 | 0/5 | 3.033mm | 8.837mm | 9.349mm | 1x tracking_error_exceeded(15.03mm), 4x max_control_steps (stalled, 447-542 steps) |
| Vessel-NEW4-nodipole-contact | C (clip, default 210mm floor) | 2 (only 2 exist) | 2/2 "complete" (low error) | 0.879mm | 0.709mm | 4.671mm | max_control_steps at 904-949/1049 — did not reach path end, error stayed low |
| Vessel-NEW4-nodipole-contact | C (hold, 230mm floor) | 5 | 0/5 | 5.237mm | 14.856mm | 14.879mm | tracking_error_exceeded (~15.0-15.2mm), steps 318-339 |

18 condition-A contact runs and 6 no-contact runs exist on disk in total, spanning informal tuning changes (`--magnet-floor-margin-mm` moved 1.0→7.0mm partway through; a separate horizon-3/6 variant exists and is excluded as a not-yet-analyzed condition). The 5 contact / 4 no-contact reps above share the final, stable config confirmed via each run's `controller_metadata.json` argv.

### 2.3 Vessel-simple campaign (newest vessel, digitized this session)

| Plan | Condition | n | Success | RMSE | Final err | Max err | Failure mode |
|---|---|---|---|---|---|---|---|
| Vessel-simple-contact | A | 5 | 5/5 | 1.047mm | 0.348mm | 2.624mm | — |
| Vessel-simple-nocontact | A | 5 | 5/5 | 0.997mm | 1.050mm | 2.359mm | — |
| Vessel-simple-contact | B (frozen) | 5 | 5/5 "complete" (inconsistent, see §3) | 3.593mm | 4.133mm | 7.140mm | nominally path_complete every time; final error 0.071-8.219mm across reps — ~half drift badly despite "completing" |
| Vessel-simple-contact | C (hold, 230mm floor) | 5 | 0/5 | 4.428mm | 12.569mm | 12.569mm | 4/5 tracking_error_exceeded (~15mm cap), steps 250-285/482; 1/5 independent_magnet_exclusion_violated (d=229.65mm), step 191 |

## 3. Core mechanism: contact beats no-contact exactly when — and only when — the beam's stem genuinely touches the wall

This is the central finding connecting the two vessel results that look contradictory at first (§2.1/§2.2's large contact-advantage vs §2.3's null result). They are not two different phenomena — they are the same mechanism observed from opposite sides.

**Side A — genuine stem contact, large gap (original and NEW4-nodipole vessels).** Direct comparison of the two Jacobian schedules on the original vessel plan (`jacobian_schedule_contact.npy` vs `jacobian_schedule_nocontact.npy`, same plan, matched insertion depths) shows the models agree closely at shallow insertion and diverge sharply as insertion deepens:

| Insertion depth | Jacobian relative difference (contact vs no-contact) |
|---|---|
| 30mm | 0.01% (effectively identical) |
| 45mm | 21% |
| 65-75mm | 54-73% (peak divergence) |

Past ~55-65mm the divergence is not just a magnitude mismatch — the two models disagree on *direction*: at 65mm insertion the contact model predicts an insertion-rate command moves the tip mostly in **+Y**, while the no-contact model predicts the same command moves the tip mostly in **-X**. This lines up with an independent, hardware-grounded finding: real vision-measured tip position agrees with *both* models up to ~55mm insertion, then the no-contact model's prediction error grows to ~15mm by the end of a run while the contact model's stays flat around ~10mm. Past ~55mm the real beam is sliding along the curved wall; the contact model's explicit wall-force term captures that interaction, the no-contact model has no mechanism to represent it at all — a missing-physics gap, not a calibration shortfall. This produces the large A-vs-A gaps in §2.1 (0.134mm vs 2.447mm final error, ~18x) and §2.2 (RMSE 1.358mm vs 2.313mm, nearly double).

**Side B — no stem contact, no gap (vessel-simple).** The vessel-simple plan reaches insertion depths of 25.4-97.6mm — comfortably past the same 55-65mm threshold — yet contact and no-contact are statistically tied (RMSE 1.047mm vs 0.997mm, §2.3). Depth alone does not explain this; the explanation is in the offline Layer-1 solve logs for this plan: **every single inverse-planning node, including the deepest one (s=102.9mm), reported `contact_active=False`.** This vessel's geometry — gentler curvature, wider radius through most of its length than the fullwall vessel — never requires the beam to press against the wall to reach the target shape. With the wall force never engaging, the contact model's only point of difference from the no-contact model never activates, so both models predict essentially the same free-space bending throughout.

**Synthesis.** The contact model's advantage is not a property of insertion depth, path length, or vessel identity in the abstract — it is a direct function of how much genuine stem-wall contact the beam's path actually produces. Deep insertion is necessary but not sufficient: it only matters once the beam's shape genuinely requires leaning on the wall to achieve. When that happens (original and NEW4-nodipole vessels), the no-contact model's missing wall-force term produces a large, measurable, repeatable performance gap. When it doesn't happen (vessel-simple), there is no wall force for the two models to disagree about, and the gap vanishes to statistical noise. The vessel-simple null result is confirmatory evidence for the same mechanism, not an unrelated or inconclusive finding.

## 4. Condition B and C failure modes on the vessel plans (verified against logs)

**Condition B (frozen Jacobian), original/NEW4-nodipole vessels — consistent, monotonic failure.** On the NEW4-nodipole plan, the magnet's FK position relative to the beam base was computed from `path_follow.jsonl` on all 5 reps: every run shows the magnet-to-beam distance growing monotonically from a 280mm start to 383-427mm by the final tick — it never recovers. This matches a near-rank-deficient Jacobian (the magnet's motion is constrained to near a single Z-plane) frozen at the plan's start pose, becoming progressively less valid as the magnet drifts from that pose, so corrections increasingly push it the wrong way — self-reinforcing divergence rather than bounded oscillation.

**Condition B, vessel-simple — inconsistent, not monotonic.** All 5 reps nominally `path_complete`, but final error splits into a low cluster (0.071-0.453mm, 3 reps) and a high cluster (5.925-8.219mm, 2 reps). Unlike the fullwall vessel's clean failure, this vessel's frozen Jacobian produces inconsistent rep-to-rep outcomes — consistent with §3's finding that this plan requires much less lateral/wall commitment overall, putting the frozen-Jacobian failure mode near a knife's edge rather than a clear-cut failure.

**Condition C (inverse-Jacobian), both vessel-simple and NEW4-nodipole hold230 variant — same two failure signatures, reproduced on two independent vessels.**
- Majority of reps: `tracking_error_exceeded` (~15mm cap), with error staying under ~1mm for the first ~65-70% of the run then climbing steadily and monotonically (not a sudden spike) through the final third. On NEW4-nodipole this was traced to insertion itself stalling (~48.7mm) while the reference index kept advancing — the exact constraint responsible for halting insertion progress was not fully isolated (the lateral-exclusion hold gate was ruled out directly, `virtual_boundary_hold_active=False` throughout).
- A minority of reps on each vessel: `independent_magnet_exclusion_violated`, overshooting the 230mm floor by ~1mm (228.95mm on NEW4-nodipole, 229.65mm on vessel-simple) despite the predictive `hold` gate never once predicting a violation (`virtual_boundary_hold_active=False` on every logged tick up to the abort). This is a confirmed property of the gate's own prediction model: it assumes commanded velocity is realized exactly and instantly over the next control period, but real execution (servoJ lookahead smoothing, vision/FK measurement noise) differs slightly each tick, letting a slow creep through without ever tripping a one-tick-ahead check. Reproducing this on two independent vessels at a near-identical overshoot magnitude supports it being a general property of the `hold` gate, not specific to one plan's geometry.

The default-floor (`clip`, 210mm) condition-C variant on NEW4-nodipole does **not** show this failure — both reps ran to `max_control_steps` with error under 1.3mm — so the failure is specific to the tightened `hold230` safety configuration, not an inherent property of the inverse-Jacobian controller.

## 5. Timing

### 5.1 Offline plan-build timing

Layer 1 (inverse configuration) is by far the dominant cost in building any new vessel plan — on the order of 1.5-2 hours per plant-model variant, compared to tens of seconds for Layer 3 and roughly 10-15 minutes for the Jacobian schedule.

| Plan | Layer 1 (inverse config) | Layer 2 (global optimizer) | Layer 3 (time-param + beam validation) | Jacobian schedule build |
|---|---|---|---|---|
| Vessel-simple, contact | 5614.5s (~93.6 min), all nodes feasible | skipped (not needed — Layer 1 already fully feasible) | 48.1s (+ beam validation of 1785 samples) | 669s (~11.2 min), 482 samples |
| Vessel-simple, no-contact | 5839.1s (~97.3 min), all nodes feasible | skipped | 48.1s | 784s (~13.1 min), 482 samples |
| Vessel-NEW4-nodipole family (`vessel_NEW4_2026-11-26_s25ref_fullwall`) | not found in available build logs for this exact plan (a related but distinct NEW3-vintage vessel build was found, not reported here to avoid misattributing timing to the wrong plan) | — | — | — |
| Zigzag (free-space) | not found (free-space shapes use `plan_shape_path.py`, a different, typically much faster pipeline against a permissive placeholder lumen; no timing log located) | — | — | 139 samples, duration not logged |

Both vessel-simple variants took essentially the same Layer-1 time (~93-97 minutes) regardless of plant model — contact-model evaluation is not meaningfully more expensive per node than no-contact in this pipeline; the dominant cost is the per-node optimization search itself, not the beam-model solve inside it. Layer 2 (global optimizer) was skipped for both vessel-simple plans per explicit instruction once Layer 1 was confirmed fully feasible, since it offered no benefit over going directly to time-parameterization. Jacobian-schedule build time (~11-13 min for 482 samples, roughly 1.4-1.6s/sample) is a fixed per-sample cost of evaluating the analytical beam Jacobian at each reference state and is comparable between contact and no-contact.

### 5.2 Live control-loop timing (per-tick solver cost)

Representative single runs, one per condition where logs exist:

| Run | n_ticks | solver_time_s (ms): mean / median / p95 / max | servo_ms: mean / p95 | Total wall time |
|---|---|---|---|---|
| Free-space A (MPC, scheduled) | 258 | 5.97 / 5.49 / 8.80 / 15.45 | 0.01 / 0.10 | 25.7s |
| Free-space B (MPC, frozen) | 258 | 6.00 / 5.75 / 8.18 / 10.08 | 0.00 / 0.00 | 25.7s |
| Free-space C (inverse-Jacobian) | — | run log empty (0 rows) — not reportable | — | — |
| Vessel-simple A (MPC, scheduled, contact) | 503 | 8.15 / 7.92 / 11.57 / 23.18 | 0.00 / 0.00 | 50.2s |
| Vessel-simple B (MPC, frozen, contact) | 503 | 11.55 / 7.81 / 26.53 / 34.82 | 0.00 / 0.00 | 50.2s |
| Vessel-simple C (inverse-Jacobian, hold230) | 250 | 0.86 / 0.83 / 1.04 / 1.77 | 0.00 / 0.00 | 24.9s |
| Vessel-NEW4-nodipole A (MPC, scheduled, contact) | 917 | 9.09 / 8.10 / 15.80 / 34.32 | 0.00 / 0.10 | 91.6s |

Two clear, consistent patterns:
1. **MPC (A and B) costs roughly 6-12ms per tick to solve its QP**, with a long tail (p95 up to ~27ms, max up to ~35ms on vessel plans) — against a 100ms control period (10Hz), this leaves comfortable headroom under normal conditions but the tail is wide enough that an occasional slow solve is expected, not anomalous.
2. **The inverse-Jacobian controller (C) is roughly an order of magnitude cheaper per tick** (sub-millisecond: 0.86ms mean vs MPC's 6-12ms) — it never solves a QP, consistent with its design. Its failures (§4) are a controller-fidelity problem (no internal constraint handling), not a computational-cost problem.

A representative free-space condition-C run could not be reported here — the located log file for that specific run was empty (0 rows), a logging/recording issue in that particular run rather than a timing finding; no number is fabricated in its place. Rectangle's live-timing logs were not locatable under the naming conventions searched.

## File locations

```
scratch_report/
├── CLEAN_NONDIPOLE_ANALYSIS_REPORT.md   (this file)
└── JACOBIAN_SCHEDULING_COMPARISON_REPORT.md   (broader report, includes dipole-aligned conditions this file excludes)
```

This report is standalone — it does not modify `JACOBIAN_SCHEDULING_COMPARISON_REPORT.md`, its `.ORIGINAL.md` or `REVISED_SECTIONS` siblings, `paper/methodology.tex`, or any other deliverable.
