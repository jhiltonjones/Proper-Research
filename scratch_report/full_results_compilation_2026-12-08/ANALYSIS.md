# Full Results Compilation — Flower, S-curve, Rectangle, Vessel Paths

Compiled 2026-12-08. All numbers recomputed directly from each run's own
`path_follow.jsonl` (`error_norm_mm`), not carried over from memory. Every
table states the exact `close_loop_logs/` (or `plans/`) folder each number
comes from, so any entry can be re-verified independently.

---

## Part 1 — Today's magnet-restriction studies (flower, S-curve, rectangle)

### 1.1 Flower (15mm petal amplitude, stalk 10mm, L0=50.5mm)

Plans:
- Unrestricted: `plans/flower_stalk10mm_3leaves15mm_smooth3mm_L0505mm_2026-12-06/`
- X-restricted (magnet X >= 0.36m): `plans/flower_stalk10mm_3leaves15mm_smooth3mm_L0505mm_2026-12-06_magnetX_restricted/`
- X+Y-restricted (magnet X >= 0.36m AND magnet Y <= -719.73mm): `plans/flower_stalk10mm_3leaves15mm_smooth3mm_L0505mm_2026-12-06_magnetXY_restricted/`

| Condition | Reps | Mean RMSE (mm) | Mean max error (mm) | Run folders (`close_loop_logs/`) |
|---|---|---|---|---|
| Unrestricted A | 5 (of 8 collected; latest 5 used) | 0.877 | 3.483 | `condition_A_mpc_N15_flower15mm_2026-12-07_20261207T12{0757,1024,1321,1523,1734}Z` |
| Unrestricted B | 5 | 0.722 | 2.360 | `condition_B_frozen_jacobian_flower15mm_2026-12-07_20261207T122{139,835}Z`, `_123{049,410,608}Z` |
| Unrestricted C | **1 only** — not a real average | 1.149 | 4.415 | `condition_C_inv7_flower15mm_2026-12-07_20261207T125021Z` |
| X-restricted A | 5 | 0.579 | 2.162 | `condition_A_mpc_N15_flower15mm_magnetX_2026-12-07_20261207T16{5746},171{415,611,947},172204Z` |
| X-restricted B | 5 | 0.654 | 2.397 | `condition_B_frozen_jacobian_flower15mm_magnetX_2026-12-07_20261207T172{439,646,849},173{056,259}Z` |
| X-restricted C | 5 | 0.512 | 1.531 | `condition_C_inv7_flower15mm_magnetX_2026-12-07_20261207T1758{17},180{030,226,417,612}Z` |
| X+Y-restricted A | 5 | 0.583 | 2.270 | `condition_A_mpc_N15_flower15mm_magnetXY_2026-12-07_20261207T170{010,413,624,908},171138Z` |
| X+Y-restricted B | 5 | 0.929 | 3.029 | `condition_B_frozen_jacobian_flower15mm_magnetXY_2026-12-07_20261207T173{538,800},174{051,310,542}Z` |
| X+Y-restricted C | 5 | **7.441** | **11.680** | `condition_C_inv7_flower15mm_magnetXY_2026-12-07_20261207T174832Z`, `_175{044,238,454,614}Z` |

**Known-bad entries**: flower unrestricted C (n=1, not a real mean) and
X+Y-restricted C (per-rep max errors `[14.93, 14.81, 14.81, 6.94, 6.90]` mm —
3/5 hit the 15mm abort ceiling outright, likely the INV-7 Y-hold's
`--magnet-y-hold-margin-mm 0.0` zero-tolerance bug tripping immediately at a
plan whose start sits exactly at the Y boundary). Flower Y-restricted-only
(without the X constraint) was never run for A or C — only B exists.

**Clean finding**: the X-restriction alone improves every controller
(RMSE 0.877->0.579 for A, 0.722->0.654 for B, 1.149(n=1)->0.512 for C vs.
unrestricted) — consistent with the independently-confirmed 3.4x reduction
in the schedule's condition number in the flagged weak-field region
(index 310-340, magnet_X<0.36m). Adding the Y-constraint on top costs
B noticeably more (0.654->0.929 RMSE) than A (0.579->0.583, essentially free).

### 1.2 S-curve (25mm amplitude, 41mm length, L0=50.5mm)

Plans:
- Unrestricted: `plans/scurve_v7_amp25mm_len41mm_smoothed_L0505mm_2026-12-04/`
- Y-restricted (magnet Y <= -719.73mm, production hard QP constraint):
  `plans/scurve_v7_amp25mm_len41mm_smoothed_L0505mm_2026-12-04_magnetY_restricted_fixed/`

| Condition | Reps | Mean RMSE (mm) | Mean max error (mm) | Run folders (`close_loop_logs/`) |
|---|---|---|---|---|
| Unrestricted A | 5 (from 2026-12-06; no 5-rep set exists on 12-07) | 0.631 | 1.652 | `condition_A_mpc_N15_scurve_v7_2026-12-06_20261206T142309Z`, `_145{742,945}Z`, `_150{641,912}Z` |
| Unrestricted B | 5 (from 2026-12-06) | 0.579 | 1.457 | `condition_B_frozen_jacobian_scurve_v7_2026-12-06_20261206T151{131,343,548}Z`, `_151808Z`, `_152043Z` |
| Unrestricted C | 5 (from 2026-12-07) | 0.544 | 1.476 | `condition_C_inv7_scurve_v7_2026-12-07_20261207T110{636,843},111{156,403,604}Z` |
| Y-restricted A | 5 (post-fix, production QP constraint active, `magnet_y_bound_mm=-719.73`) | 0.739 | 2.182 | `condition_A_mpc_N15_scurve_magnetY_2026-12-07_20261207T10{5959},111{957},112{201,407,626}Z` |
| Y-restricted B | 5 (post-fix) | 0.875 | 2.285 | `condition_B_frozen_jacobian_scurve_magnetY_2026-12-07_20261207T110253Z`, `_112855Z`, `_113{057,402,607}Z` |
| Y-restricted C | 5 | **7.786** | **14.941** | `condition_C_inv7_scurve_magnetY_2026-12-07_20261207T110511Z`, `_113947Z`, `_114{055,200,303}Z` |

**Known-bad entry**: Y-restricted C — all 5 reps show near-identical
`max_error_mm` in [14.90, 14.97]mm, `stop_reason=tracking_error_exceeded`.
Diagnosed directly from `path_follow.jsonl`: the INV-7 Y-hold (`virtual_boundary_hold_active`/`magnet_y_hold_active`) tripped at tick 5 and
stayed active for 101 of 106 logged ticks — the plan starts exactly at
`y_max` with zero hold margin, so the slightest measurement noise trips the
hold permanently (holding means the controller is never consulted, so it
can never generate a corrective command to escape). Not fixed as of this
writing; needs `--magnet-y-hold-margin-mm` set to a small positive value
before this cell is trustworthy.

**Clean finding**: Y-restriction costs a modest, consistent penalty on A and
B (RMSE +0.11-0.30mm, max error +0.5-0.8mm), matching the earlier simulation
validation (near-zero cost expected, small real-hardware residual found —
see Part 3). C cannot be evaluated until the hold-margin bug above is fixed.

### 1.3 Rectangle (3-sided, L0=50.5mm)

**Two separate builds exist for this shape — do not mix their numbers.**
The first attempt (25mm width x 10mm depth) hit a genuine Layer-3 numerical
breakdown in the final ~0.65mm of path (truncation to `s<=41.6mm` fixed it,
see `plans/rectangle_25x10mm_3sided_L0505mm_2026-12-07_trunc415/`), but was
then **superseded entirely** — the user found the real underlying issue was
unconstrained nullspace drift in the offline reference (see Part 2) and
asked to shorten the width to 18mm instead. All hardware data below is on
the final 18mm-width build only; the 25mm-width plans were built, analyzed,
and discarded (the Y-restricted 25mm variant was halted mid-build and never
completed).

Plans:
- Unrestricted: `plans/rectangle_18x10mm_3sided_L0505mm_2026-12-07/`
- Y-restricted: `plans/rectangle_18x10mm_3sided_L0505mm_2026-12-07_magnetY_restricted/`

| Condition | Reps | Result | Run folders (`close_loop_logs/`) |
|---|---|---|---|
| Unrestricted A | 5 | **Clean**, all `path_complete`, max error 1.79-2.08mm | `condition_A_mpc_N15_rect18x10_2026-12-08_20261208T112827Z`, `_115{530,718,900}Z`, `_120050Z` |
| Unrestricted B | 5 | **All 5 aborted**, `tracking_error_exceeded` 6.2-7.8mm at step 143-147/162 | `condition_B_frozen_jacobian_rect18x10_2026-12-08_20261208T113026Z`, `_121936Z`, `_122{209,347,526}Z` |
| Unrestricted C | 5 | Clean completions but worse than A: max error 2.82-3.43mm | `condition_C_inv7_rect18x10_2026-12-08_20261208T113{627,753}Z`, `_122909Z`, `_123{110,303}Z` |
| Y-restricted A | 5 | Clean, max error 2.28-2.78mm | `condition_A_mpc_N15_rect18x10_magnetY_2026-12-08_20261208T113209Z`, `_120{245,513,653}Z`, `_121202Z` |
| Y-restricted B | 5 | Clean completions, but large residual error 5.7-6.6mm (near the 7mm abort line) | `condition_B_frozen_jacobian_rect18x10_magnetY_2026-12-08_20261208T113437Z`, `_121{349,517,737}Z`, `_122718Z` |
| Y-restricted C | 5 | **All 5 aborted** — 1 at the 15mm ceiling (Y-hold bug), 4 at the 7mm line very early (step 45-54/217) | `condition_C_inv7_rect18x10_magnetY_2026-12-08_20261208T113924Z`, `_114{034,143,532}Z`, `_115344Z` |

**This flips the pattern seen on flower/S-curve**: there, B (frozen) was
consistently the *best* performer. Here B fails outright on the unrestricted
plan and barely survives the Y-restricted one, every single rep (5/5 each
way, not noise). User's own diagnosis, stated directly: B's Jacobian is
frozen at the start configuration, and as the beam must bend further from
that configuration over the path, the frozen linearization increasingly
mismatches the true local sensitivity — unlike A, which re-indexes the
schedule every tick and can track the sensitivity change.

**Grounded investigation — why C underperforms A on the unrestricted plan**
(requested explicitly; not an opinion, from `path_follow.jsonl` directly,
comparing `condition_A_..._20261208T115530Z` and
`condition_C_..._20261208T113753Z`):

- C's worst-error ticks all report `target_index=161` (the path's final
  index) with `terminal_hold=True` — i.e. the error is not accumulating
  during active tracking, it's the controller's own *steady-state* error
  once the reference stops advancing.
- Checking the full terminal-hold window (step 161 onward) on both
  controllers: A's error during its own terminal hold settles in the
  0.9-1.4mm band (final error 1.174mm); C's settles in the 2.7-3.3mm band
  (final error 3.312mm) — roughly 2.5-3x larger steady-state residual,
  and this is exactly where C's reported max/final error comes from.
- Mechanistic explanation consistent with the architecture: A is an MPC
  with a 15-tick receding horizon and a DARE terminal cost
  (`mpc_use_dare_terminal_cost=True` in its config) that explicitly
  optimizes the *predicted* terminal tracking error toward zero over the
  horizon. C (INV-7) is a reactive proportional-feedback law
  (`position_gain=0.6`, `damping=0.05`, no horizon, no terminal cost) that
  only reacts to the instantaneous error each tick with a fixed gain — it
  has no mechanism to anticipate or null out a persistent regulation
  offset, so it settles to a larger nonzero steady-state error than a
  receding-horizon optimizer with an explicit terminal objective.

---

## Part 2 — Mechanism found: nullspace drift in the offline reference (rectangle)

Investigated directly from `plans/rectangle_25x10mm_3sided_L0505mm_2026-12-07/time_parameterized_configuration_path/time_parameterized_configuration_path.npz`
(the OFFLINE reference, before any online controller runs) and the matching
closed-loop run `close_loop_logs/condition_A_mpc_N15_rect25x10_2026-12-07_20261207T162010Z`.

Over the stretch where tracking error blew up (step 140-170 of that run),
the **offline reference's own magnet position** drifts `X: 0.414->0.462m`
(+48mm), `Y: -0.597->-0.438m` (+159mm, strongly positive), while the
**reference tip position barely moves at all** (tip_Y frozen at -0.6941mm
the entire stretch, tip_X creeping only 0.610->0.615m). This is a textbook
nullspace drift: 6 joints controlling only 3 tip-position dimensions leaves
a 3-dimensional family of motions that move the magnet substantially while
the tip stays almost fixed. Layer 1's nonlinear solve only enforces that
each node hits its target tip pose — nothing in its objective penalizes how
the redundant joints get there between nodes, so it wandered through the
nullspace, accumulating drift in +Y here. The online controller (condition
A) is not choosing this; its command is dominated by feedforward replay of
this already-drifting reference.

SVD check at the same indices (schedule `plans/rectangle_25x10mm_3sided_L0505mm_2026-12-07_trunc415/jacobian_schedule_insertion_anchor.npy`,
indices 151/161/166/171): condition numbers 36-75 — only mildly
ill-conditioned, **not** the same severe-authority-loss mechanism found on
the flower (max condition number there: 433,205). The weakest singular
direction here is a mix of -X and +Y, meaning that combined direction is
genuinely low-leverage for the tip, consistent with why neither the
feedforward (planned through it) nor the feedback (Jacobian-accurate but
correction-budget-limited) corrects it.

**Fix applied**: shortened the rectangle's width from 25mm to 18mm (depth
unchanged at 10mm) per the user's direct request, rather than attempting a
nullspace-regularization fix to the offline solver itself (not yet built).
The 18mm plans are the ones carried into Part 1.3 above. Whether the
narrower shape actually reduces the drift magnitude (as opposed to just
changing where B's frozen-Jacobian mismatch becomes severe enough to abort)
has not been separately verified — Part 1.3's B-failure result suggests the
underlying sensitivity-mismatch problem is still present in some form on
this shape family, just manifesting differently per controller.

---

## Part 3 — Simulation validation of the magnet-Y hard QP constraint (prior to today's hardware data)

Source: fork-run simulation study,
`scratch_report/magnet_y_constraint_study_2026-12-04/` (various
`*_config_and_results.json` / `*_scurve_AB_simulation_results.json` files
under that directory).

| Plan | Condition | Violations before fix | Violations after fix | Tracking-error cost of the fix |
|---|---|---|---|---|
| S-curve | A (live) | 106/350 ticks, max 0.52mm | 0/350 | None (0.58607mm max, identical to 6 sig figs) |
| S-curve | B (frozen) | 97/350 ticks, max 0.54mm | 0/350 | None (0.47761mm max, identical) |
| Rectangle (13x19.5mm, original) | B (frozen) | — | 0/333, clean | max tracking error 0.218mm |
| Rectangle (13x19.5mm, original) | A (live) | — | 33/333 ticks, residual max **1.2 microns** | `solver_status='solved'` throughout — a linearization artifact from live re-anchoring, not numerical distress |

**Caveat stated at the time, now confirmed by Part 1's real hardware data**:
the simulation's own unconstrained violations (<=0.54mm) were far smaller
than later measured on real hardware (up to 13.9mm on the S-curve before
the fix, per earlier hardware runs) — the sim's "perfect servo tracking"
simplification meant it validated the constraint mechanism as correctly
wired and free, not stress-tested at hardware-scale disturbance. The first
real hardware test of the fix (S-curve condition A,
`close_loop_logs/condition_A_mpc_N15_scurve_magnetY_2026-12-07_20261207T112407Z`)
showed a small real residual (23/370 ticks, max violation 0.114mm) — about
120x smaller than the pre-fix 13.9mm, but not the simulation's literal zero.

---

## Part 4 — Vessel paths (Original / Extended / Simple), free-space flower/zigzag/rectangle

This reproduces the table already compiled in
`scratch_report/RESULTS_DATA_6PATHS.md` (numbers) and
`scratch_report/CURATED_RESULTS_SELECTION.md` (exact run folders), gathered
here for one-place reference. "Original"/"Extended"/"Simple" below match the
paper table's labels; the internal plan names are vessel-original,
vessel-NEW4(-nodipole), and vessel-simple respectively.

### 4.1 Vessel lumen paths (contact-model unless noted), n=4 per condition

| Lumen path | Controller | Completion | Mean RMSE (mm) | Mean final err (mm) | Run folders |
|---|---|---|---|---|---|
| Original | A (scheduled MPC, contact) | 4/4 `path_complete` | 1.473 | 0.122 | `close_loop_logs/vessel_contact_condition_A/vessel_contact_condition_A_20261124T{205833,220833,210428,205234}Z/` |
| Original | B (frozen MPC, contact) | 0/4 (all abort) | 3.090 | 8.679 | `close_loop_logs/vessel_contact_condition_B/vessel_contact_condition_B_20261124T{214717,215253,221153,221519}Z/` |
| Original | C (INV-7, contact) | 0/4 (all abort) | 11.129 | 14.957 | `close_loop_logs/vessel_contact_condition_C/vessel_contact_condition_C_20261124T{221747,212950,214533,214343}Z/` |
| Original | A, no-contact model | 5/5 `path_complete` | 1.747 (n=5, see note) | 2.447 | `close_loop_logs/vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T{205548,204924,210134,220315,220044}Z/` |
| Extended (NEW4, no dipole alignment) | A, contact | 4/4 `path_complete` | 1.343 | 3.285 | `close_loop_logs/vessel_NEW4_nodipole_contact_condition_A_original/..._20261128T{212642,213110,201630,202502}Z/` |
| Extended | B, contact | 0/4, `max_control_steps` stall (447-542/1070 steps) | 2.606 | 7.325 | `close_loop_logs/vessel_NEW4_nodipole_contact_condition_B_original/..._20261128T{214018,205423,205127,204830}Z/` |
| Extended | C (hold230), contact | 0/4, `tracking_error_exceeded` | 5.219 | 14.851 | `close_loop_logs/vessel_NEW4_nodipole_invjac_condition_C_original_hold230/..._20261128T{211408,211151,211613,211822}Z/` |
| Extended | A, no-contact model | 0/5, `tcp_out_of_workspace` (all 5, past path end) | 2.313 | 9.687 (10.043 at n=5) | `close_loop_logs/vessel_NEW4_nodipole_nocontact_condition_A_original/..._20261128T{202931,203315,203730,204132}Z/` |
| Simple (most recently digitized vessel) | A, contact | 4/4 `path_complete` | 1.041 | 0.392 | `close_loop_logs/vessel_simple_contact_condition_A/..._20261201T{164848,163304,164602,165819}Z/` |
| Simple | B, contact | 4/4 nominally complete, highly inconsistent (final errors span 0.07-8.2mm across reps) | 3.301 | 3.667 | `close_loop_logs/vessel_simple_contact_condition_B/..._20261201T{170401,162233,171728,175942}Z/` |
| Simple | C (hold230), contact | 1/5 `independent_magnet_exclusion_violated`, 4/5 `tracking_error_exceeded` | 4.428 (n=5, blended; see note) | 12.569 (n=5) | `close_loop_logs/vessel_simple_invjac_condition_C_hold230/..._20261201T{173338,173935,174141,163006}Z/` |
| Simple | A, no-contact model | 4/4 `path_complete` | 0.984 | 0.984 | `close_loop_logs/vessel_simple_nocontact_condition_A/..._20261201T{165537,165138,163551,164307}Z/` |

**Per-vessel contact-vs-no-contact gap** (A only, the only condition that
completes on all three vessels): Original 1.473 vs 1.747mm (~1.19x, tightest
wall clearance of the three, 25.7% of samples within 1mm); Extended 1.343 vs
2.313mm (~1.76x, largest gap — no-contact-A does not actually complete this
path cleanly); Simple 1.041 vs 0.984mm (~tied, most generous clearance,
only 0.6% of samples within 1mm). Contact modeling's value scales with how
tight the lumen actually is, not a fixed universal multiplier.

**Known-corrected entries** (see `CURATED_RESULTS_SELECTION.md` for full
detail): Original contact-C and Simple contact-C were both originally
mis-selected by picking low-RMSE-but-early-abort runs over the true majority
failure mode; both have been re-selected to the genuine majority outcome.
Extended contact-A/no-contact-A completion status was corrected from "4/4
path_complete" to the true `tcp_out_of_workspace` finding after direct
`stop_reason` verification.

### 4.2 Free-space shapes from the same campaign (rectangle, zigzag, flower), n=3 per condition

| Shape | Controller | Completion | Mean RMSE (mm) | Run folders |
|---|---|---|---|---|
| Rectangle (3-sided, 13x19.5mm, original L0=35mm build) | A | 3/3 `path_complete` | 0.620 | `close_loop_logs/condition_A_mpc_N15_...` (135021Z/141140Z/142853Z, see `RESULTS_DATA_6PATHS.md` section 1) |
| Rectangle | B | 0/3 genuine completions (1 timing-censored "pass" corrected to a fail — error rises monotonically through its own terminal hold) | 1.922 | same section, reps 135432Z/142334Z/142657Z |
| Rectangle | C | 0/3, `tracking_error_exceeded` ~15mm, virtual-boundary-hold irrelevant to this failure | 5.422 | same section, reps 135809Z/141931Z/142131Z |
| Zigzag | A | 3/3 | 0.549 | `close_loop_logs/condition_A_mpc_N15_flower_zigzag_2026-11-24_20261125T13{0811,0953,1145}Z/` |
| Zigzag | B | 3/3 | 0.518 | `close_loop_logs/condition_B_frozen_jacobian_flower_zigzag_2026-11-24_20261125T12{5336,5525,5712}Z/` |
| Zigzag | C | 3/3 | 0.614 (mean final; per-rep RMSE not separately pooled) | `close_loop_logs/condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T13{0016,0211,0405}Z/` |
| Flower (L0=35mm variant, earlier campaign — distinct from the 15mm-amplitude 2026-12-06/07 flower in Parts 1-2) | A | 3/3 | 0.582 (mean of 0.572/0.580/0.595) | `close_loop_logs/condition_A_mpc_N15_Flower_2026-11-24_20261123T{180728,165711,173746}Z/` |
| Flower | B | 3/3 | 1.048 | `close_loop_logs/condition_B_frozen_jacobian_flower_2026-11-24_20261123T{165315,170600,170756}Z/` |
| Flower | C | 0/3, `tracking_error_exceeded` ~14.9-15.0mm every rep | 5.212 | `close_loop_logs/condition_C_inv7_virtual_hold_flower_2026-11-24_20261123T{170031,170219,170349}Z/` |

Note this flower (L0=35mm, earlier campaign) is a **different plan** from
the 15mm-amplitude flower analyzed in Parts 1-2 (L0=50.5mm, built
2026-12-06/07) — same shape family, different build, don't merge the two
flower rows across sections.

---

## Open items / what still needs doing before treating this as final

1. **S-curve and rectangle condition-C Y-restricted runs are both broken** by
   the same INV-7 hold-margin=0.0 bug (zero tolerance at a plan that starts
   exactly on the boundary). Needs `--magnet-y-hold-margin-mm` set to a
   small positive value and a rerun before either cell is trustworthy.
2. **Flower X+Y-restricted C** shows the same signature (3/5 reps hit the
   15mm ceiling) — same fix applies.
3. **Flower Y-restricted-only (no X constraint) was never run for A or C** —
   only B exists; there is no full three-controller comparison for a
   flower under Y-restriction alone.
4. **Flower unrestricted C has only 1 rep**, not the 5 every other cell has.
5. **Rectangle's B-controller failure (both unrestricted and Y-restricted)**
   is a new, repeatable (5/5) finding not seen on flower/S-curve — user's
   working hypothesis (frozen Jacobian increasingly mismatches the
   configuration as the beam bends further from the anchor point) is
   plausible but not yet directly verified against this shape's own
   Jacobian-drift profile the way the vessel-paths' `d_J(k)` analysis did
   for the earlier campaign (Part 4.2) — worth doing the same `d_J(k)`
   computation on the 18mm rectangle's own schedule to confirm.
6. **18mm-width rectangle's own nullspace-drift magnitude was not
   separately re-measured** after shortening from 25mm — Part 2's finding
   was on the superseded 25mm build; whether narrowing actually reduced the
   drift (vs. just changing which controller fails) is still open.
