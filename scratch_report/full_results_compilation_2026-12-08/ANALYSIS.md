# Full Results Compilation — Flower, S-curve, Rectangle, Vessel Paths

Compiled 2026-12-08. All numbers recomputed directly from each run's own
`path_follow.jsonl` (`error_norm_mm`), not carried over from memory. Every
table states the exact `close_loop_logs/` (or `plans/`) folder each number
comes from, so any entry can be re-verified independently.

**Figures** live alongside this file in the same folder (`fig1`-`fig14`,
titles intentionally left off the figures themselves for the paper; use
the descriptions below as captions). Fixed color convention throughout:
A=blue, B=orange, C=green, reference=dashed gray. Any curve that crosses
7mm tracking error is truncated there (even on the two runs whose own
configured abort ceiling was 15mm), so every figure uses one consistent
abort convention.

- **fig1/fig2** (flower, X-restricted / X+Y-restricted), **fig3/fig4**
  (S-curve, unrestricted / Y-restricted), **fig5/fig6** (rectangle,
  unrestricted / Y-restricted): tracking-error-vs-time, A/B/C overlaid, one
  representative rep per controller.
- **fig7/fig8**: the diagnostic plots from the rectangle C-investigation in
  section 1.3 below (insertion-rate saturation frequency; reconstructed
  Jacobian condition number).
- **fig9-fig14**: the same six shape/condition cells as fig1-fig6, but
  showing the **average tip trajectory vs. the reference path** in the
  robot x-y plane instead of error-vs-time — A/B/C each averaged pointwise
  across their own 5 reps (truncated at 7mm first, same as above), plotted
  against the single reference path (identical across reps/controllers for
  a given plan). fig9=flower X-restricted, fig10=flower X+Y-restricted,
  fig11=S-curve unrestricted, fig12=S-curve Y-restricted, fig13=rectangle
  unrestricted, fig14=rectangle Y-restricted.

---

## Part 1 — Today's magnet-restriction studies (flower, S-curve, rectangle)

### 1.1 Flower (15mm petal amplitude, stalk 10mm, L0=50.5mm)

Only the X-restricted and X+Y-restricted builds are included here — the
unrestricted flower is excluded (its C-controller cell only ever had 1 rep,
not a usable average, and it is not one of the two variants being reported
for this shape). Six controller-conditions total: X-restricted (A/B/C) +
X+Y-restricted (A/B/C).

Plans:
- X-restricted (magnet X >= 0.36m): `plans/flower_stalk10mm_3leaves15mm_smooth3mm_L0505mm_2026-12-06_magnetX_restricted/`
- X+Y-restricted (magnet X >= 0.36m AND magnet Y <= -719.73mm): `plans/flower_stalk10mm_3leaves15mm_smooth3mm_L0505mm_2026-12-06_magnetXY_restricted/`

| Condition | Reps | Mean RMSE (mm) | Mean max error (mm) | Run folders (`close_loop_logs/`) |
|---|---|---|---|---|
| X-restricted A | 5 | 0.579 | 2.162 | `condition_A_mpc_N15_flower15mm_magnetX_2026-12-07_20261207T16{5746},171{415,611,947},172204Z` |
| X-restricted B | 5 | 0.654 | 2.397 | `condition_B_frozen_jacobian_flower15mm_magnetX_2026-12-07_20261207T172{439,646,849},173{056,259}Z` |
| X-restricted C | 5 | 0.512 | 1.531 | `condition_C_inv7_flower15mm_magnetX_2026-12-07_20261207T1758{17},180{030,226,417,612}Z` |
| X+Y-restricted A | 5 | 0.583 | 2.270 | `condition_A_mpc_N15_flower15mm_magnetXY_2026-12-07_20261207T170{010,413,624,908},171138Z` |
| X+Y-restricted B | 5 | 0.929 | 3.029 | `condition_B_frozen_jacobian_flower15mm_magnetXY_2026-12-07_20261207T173{538,800},174{051,310,542}Z` |
| X+Y-restricted C | 5 | **7.441** | **11.680** | `condition_C_inv7_flower15mm_magnetXY_2026-12-07_20261207T174832Z`, `_175{044,238,454,614}Z` |

**Known-bad entry**: X+Y-restricted C (per-rep max errors
`[14.93, 14.81, 14.81, 6.94, 6.90]` mm — 3/5 hit the 15mm abort ceiling
outright, likely the INV-7 Y-hold's `--magnet-y-hold-margin-mm 0.0`
zero-tolerance bug tripping immediately at a plan whose start sits exactly
at the Y boundary).

**One rep of B is not like the others**: per-rep lengths for X+Y-restricted
B are `[614, 105, 615, 614, 614]` ticks — 4/5 reps complete the full
~614-tick flower cleanly (max error ~2.1-2.2mm each), but rep `173800Z`
genuinely aborts early at tick 105/594
(`tracking_error_exceeded(7.01mm>7.00mm)`). The reported 0.929mm/3.029mm
mean already includes this failed rep (it is not a separate, hidden
number) — but averaging the *spatial* tip trajectory across all 5 reps
naively (taking the shortest rep's length) would make B's averaged path
look like it fails to complete the flower, which is misleading given 4/5
reps actually do. **Figure 10** (B's tip-vs-reference average) therefore
excludes that one outlier rep and is built from the 4 completing reps only
— it shows the full flower, matching what most reps actually do; the
4/5-vs-1/5 split itself is the honest finding, not papered over.

**Clean finding**: adding the Y-constraint on top of the X-restriction costs
B noticeably more (0.654->0.929 RMSE) than A (0.579->0.583, essentially
free) — A's live relinearization absorbs the extra constraint almost for
free, B's frozen anchor does not, and occasionally (1/5 reps here) fails
outright.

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
way, not noise).

**Grounded mechanism for B's failure** (confirmed directly from the schedule
`plans/rectangle_18x10mm_3sided_L0505mm_2026-12-07/jacobian_schedule_insertion_anchor.npy`
and run `condition_B_frozen_jacobian_rect18x10_2026-12-08_20261208T113026Z`):
at the frozen anchor (index 0), the Jacobian's X-column is essentially dead
— `|Jx_frozen| = 0.003` vs `|Jy_frozen| = 0.135` (a ~45x asymmetry). But at
the failure region (index 101->143, where B's own position error grows from
0.85mm to 6.57mm, almost entirely in the Y component of the error vector),
the **true** local Jacobian there has grown a real X-sensitivity
(`|Jx_true| = 0.051-0.067`) while its own Y-sensitivity has *shrunk*
(`|Jy_true|` down to 0.104-0.160). Further along the path, correcting the
error genuinely requires real X-contribution from the magnet — but B's
frozen model never has an X-column to work with, so every correction it
computes is forced through Y regardless of whether that is still effective.
It is not that B "chooses" to move in Y; it structurally cannot see that X
would help, because X carried ~0 sensitivity at its own anchor point. A,
re-indexing the schedule every tick, picks up the growing X-sensitivity and
uses it; B cannot.

**Grounded investigation — why C underperforms A on the unrestricted plan**
(requested explicitly; two earlier drafts of this explanation were both
wrong and have been removed — see the correction trail below, kept because
it matters for trusting the final answer).

*Two wrong explanations, ruled out in order:*
1. First draft claimed A's DARE terminal cost explained the gap. Checked
   `controller_metadata.json` directly: A's `terminal_cost` field is
   `False` for this run. Wrong, removed.
2. Second draft claimed C's Jacobian is frozen (`jacobian_source:
   "analytical_beam"`'s provider only computes once at construction).
   The constant `jacobian_condition=7812.93` at every tick of
   `path_follow.jsonl` seemed to confirm this — but that field turned out
   to be a **logging bug**: it always reported `jac_provider.last_condition`
   (the fallback provider's one-time snapshot) regardless of whether a
   schedule was actually driving the real control. Checked
   `frozen_jacobian.json` for this run: the `schedule_override` key *is*
   present (full `(162,3,7)` array), and `SevenDOFDelayAwareController.
   solve()` (`inverse_jacobian_7dof_delay_aware.py`) explicitly prefers
   `self.schedule[idx]`/`self.schedule[idx_r]` over `jacobian_provider(state)`
   whenever a schedule is set. So C's real control **was** using the
   schedule, time-varying, same as A. This explanation was also wrong and
   has been removed. **Fixed as a side effect**: the controller's `info`
   dict now reports `jac_k_condition` (the Jacobian actually used that
   tick), and the logger prefers it when present, so this field is now
   trustworthy going forward (additive fix, every other controller kind
   unaffected).

*The real mechanism*, found by checking insertion-rate saturation directly:
both A and C share the identical insertion rate limit (0.002 m/s /
`max_L_step_m`=0.0002m per 0.1s tick — confirmed equal in both
`controller_metadata.json`/`summary.json`'s config). A single-tick spot
check first suggested an isolated saturation event at step 120; checking
the **full** time series instead (both controllers saturate often, noisily,
throughout the whole run) showed that framing was too narrow. The real,
more robust signal is a rolling fraction of ticks at the limit (15-tick
window, see **Figure 7**): **C saturates roughly 3x more often than A
overall (42% vs 14% of all ticks)**, and the gap is largest almost exactly
where the controllers' tracking error diverges — in the steps 120-135
window, C's saturated-tick fraction peaks at 80% vs A's 27%. The rate limit
itself is identical for both; what differs is how often each controller's
own allocation law *demands* more insertion correction than the limit
allows. A's QP incorporates the rate limit as a hard constraint *during*
optimization, so it plans a trajectory that needs to exceed it far less
often. C's 7-channel normalized-DLS pseudo-inverse allocation
(`inverse_jacobian_7dof_delay_aware.py`'s `solve()`) computes its desired
correction independent of the rate limit, then clips it after the fact
(`step = np.clip(step_raw, -max_step, max_step)`) — a reactive, not
anticipated, saturation, and it hits that clip chronically more than A
does, especially right where the error diverges.

This is offered as the best-grounded explanation found so far, not a
fully closed investigation — it has not been stress-tested against other
reps or shapes, and the causal chain from "chronically saturating more
often" to "a persistent multi-mm residual for the rest of the run" has not
been proven quantitatively (e.g. by replaying the same states through a
modified allocation law that anticipates the limit).

**Figures**: `fig5_rectangle_unrestricted.png` (tracking-error overlay,
A/B/C), `fig7_rectangle_insertion_rate_saturation.png` (the saturation
analysis above), `fig8_rectangle_jacobian_condition_reconstructed.png`
(confirms both A and C's real per-tick Jacobian condition numbers track
closely, i.e. C genuinely was not frozen, post-correction).

**Clarification on "clip" vs "hold" (two unrelated mechanisms, not to be
confused):** the saturation described above is a plain per-channel
**rate limit** — `max_joint_step_rad` (6 joints) and `max_L_step_m`
(insertion), combined into one array `max_step` and applied every tick via
`step = np.clip(step_raw, -max_step, max_step)` regardless of any safety
boundary. It covers insertion exactly the same way it covers the joints —
there is no separate "joints clip, insertion holds" rule. This is a
completely different mechanism from the magnet-Y/magnet-exclusion **hold**
gate described in Part 1 (which zeroes the *entire* 7-vector command for a
tick when a safety boundary is crossed). Nothing in this rectangle
investigation involves the hold gate; C's rectangle underperformance is a
velocity-limit clip, not a constraint-violation hold.


---

## Part 4 — Vessel paths (Original / Extended / Simple), free-space flower/zigzag/rectangle

This reproduces the table already compiled in
`scratch_report/RESULTS_DATA_6PATHS.md` (numbers) and
`scratch_report/CURATED_RESULTS_SELECTION.md` (exact run folders), gathered
here for one-place reference. "Original"/"Extended"/"Simple" below match the
paper table's labels; the internal plan names are vessel-original,
vessel-NEW4(-nodipole), and vessel-simple respectively.

### 4.1 Vessel lumen paths (contact-model unless noted), n=4 per condition, uniformly

Four controller-conditions per vessel path: A (scheduled MPC, contact), B
(frozen MPC, contact), C (INV-7, contact), and A on the no-contact model.
Reported uniformly at n=4 reps for every cell, including the two cells
(Original no-contact-A, Simple contact-C) that have a verified 5th rep on
disk — that 5th rep is dropped here for consistency across the table, not
because it is invalid; see the note below if the n=5 figures are wanted
instead.

| Lumen path | Controller | Completion | Mean RMSE (mm) | Mean final err (mm) | Run folders |
|---|---|---|---|---|---|
| Original | A (scheduled MPC, contact) | 4/4 `path_complete` | 1.473 | 0.122 | `close_loop_logs/vessel_contact_condition_A/vessel_contact_condition_A_20261124T{205833,220833,210428,205234}Z/` |
| Original | B (frozen MPC, contact) | 0/4 (all abort) | 3.090 | 8.679 | `close_loop_logs/vessel_contact_condition_B/vessel_contact_condition_B_20261124T{214717,215253,221153,221519}Z/` |
| Original | C (INV-7, contact) | 0/4 (all abort) | 11.129 | 14.957 | `close_loop_logs/vessel_contact_condition_C/vessel_contact_condition_C_20261124T{221747,212950,214533,214343}Z/` |
| Original | A, no-contact model | 4/4 `path_complete` | 1.736 (n=4; n=5 figure is 1.747, barely moved) | 2.456 | `close_loop_logs/vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T{205548,204924,210134,220315}Z/` |
| Extended (NEW4, no dipole alignment) | A, contact | 4/4 `path_complete` | 1.343 | 3.285 | `close_loop_logs/vessel_NEW4_nodipole_contact_condition_A_original/..._20261128T{212642,213110,201630,202502}Z/` |
| Extended | B, contact | 0/4, `max_control_steps` stall (447-542/1070 steps) | 2.606 | 7.325 | `close_loop_logs/vessel_NEW4_nodipole_contact_condition_B_original/..._20261128T{214018,205423,205127,204830}Z/` |
| Extended | C (hold230), contact | 0/4, `tracking_error_exceeded` | 5.219 | 14.851 | `close_loop_logs/vessel_NEW4_nodipole_invjac_condition_C_original_hold230/..._20261128T{211408,211151,211613,211822}Z/` |
| Extended | A, no-contact model | 0/4, `tcp_out_of_workspace` (all 4, past path end) | 2.313 | 9.687 | `close_loop_logs/vessel_NEW4_nodipole_nocontact_condition_A_original/..._20261128T{202931,203315,203730,204132}Z/` |
| Simple (most recently digitized vessel) | A, contact | 4/4 `path_complete` | 1.041 | 0.392 | `close_loop_logs/vessel_simple_contact_condition_A/..._20261201T{164848,163304,164602,165819}Z/` |
| Simple | B, contact | 4/4 nominally complete, highly inconsistent (final errors span 0.07-8.2mm across reps) | 3.301 | 3.667 | `close_loop_logs/vessel_simple_contact_condition_B/..._20261201T{170401,162233,171728,175942}Z/` |
| Simple | C (hold230), contact | 0/4 at n=4 (all 4 `tracking_error_exceeded`; n=5 figure blends in a 5th rep that fails via a different mechanism, `independent_magnet_exclusion_violated`) | 5.305 (n=4; n=5 blended figure is 4.428, pulled down by the shorter 5th rep) | 14.856 | `close_loop_logs/vessel_simple_invjac_condition_C_hold230/..._20261201T{173338,173935,174141,163006}Z/` |
| Simple | A, no-contact model | 4/4 `path_complete` | 0.984 | 0.984 | `close_loop_logs/vessel_simple_nocontact_condition_A/..._20261201T{165537,165138,163551,164307}Z/` |

**Per-vessel contact-vs-no-contact gap** (A only, the only condition that
completes on all three vessels): Original 1.473 vs 1.736mm (~1.18x, tightest
wall clearance of the three, 25.7% of samples within 1mm); Extended 1.343 vs
2.313mm (~1.72x, largest gap — no-contact-A does not actually complete this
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

---

