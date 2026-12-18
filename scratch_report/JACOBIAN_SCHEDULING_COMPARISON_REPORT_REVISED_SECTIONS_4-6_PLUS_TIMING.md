# Revised Sections 4-6 + New Timing Section

**Status**: this document revises Sections 4-6 of `JACOBIAN_SCHEDULING_COMPARISON_REPORT.md` and adds a new timing-verification section, per a methodological audit. The original report is preserved unmodified at `JACOBIAN_SCHEDULING_COMPARISON_REPORT.ORIGINAL.md` (byte-identical copy taken before this audit). This document does not touch Sections 1-3 or the file locations list of the original report.

**Scope discipline**: this audit used only existing logs (`close_loop_logs/`) and existing source code (this worktree's `proper_research/`). No hardware was run, no controller was tuned, no threshold was changed, no new trajectory was built. All reproducible scripts are listed under "Scripts and CSVs" at the end.

---

## Section 4 (revised): MPC vs INV-7 constraint handling

### 4.1 What each check actually is

Reading `proper_research/hardware/online/controller_adapters.py` (`OfflineJointControllerAdapter.__call__`, the shared adapter used by the free-space INV-7 runner) directly:

- **`check_measured_external_safety`** (`proper_research/controllers/mpc_delay_aware/external_safety_check.py`) is a **measured-state check**, evaluated on `measured_state[:6]` *before* the controller is even called. It is not a candidate-command check and not a predicted-horizon constraint. It can trip two distinct conditions: `magnet_z_out_of_bounds` (Z floor/ceiling) and `magnet_exclusion_violated` (lumen clearance). When it trips, the command is zeroed and `infeasible=True` is set — this is a true abort path.
- **`virtual_boundary_hold_active`** is a **second, narrower, non-aborting measured-state check**, only evaluated when the real abort check above did *not* trip. It reuses the same `external_gap_m` value. When active, the command is zeroed for that tick only, `success=True`, `infeasible=False`, and — critically — **the controller's `.solve()` is never called that tick**. This is not a "clamp on a candidate command fighting the controller"; the controller is not consulted at all on a held tick.
- **`independent_magnet_z_violated`** (seen in vessel-C stop reasons) is a *separate, independently implemented* check inside `proper_research/controllers/inverse_jacobian_controller.py` (lines ~505-525), distinct from `check_measured_external_safety`'s `magnet_z_out_of_bounds` string. Confirmed by source inspection, not inferred from naming alone — it is a deliberately duplicated ("independent") gate inside the INV controller itself, not a second invocation of the shared adapter-level check.
- **Vessel-A (MPC) runs** use `run_mpc_delay_aware_vessel.py`, a different runner from the free-space `run_mpc_delay_aware_insertion_anchor.py`; MPC's own predictive constraints live in the QP built in `delay_aware_mpc.py`/`worker_process.py`. **No per-constraint-row dual values are logged** in `path_follow.jsonl` for any run in this comparison set (`primal_residual`/`dual_residual` are scalar OSQP convergence diagnostics, not per-row duals) — per the audit instruction, this reconstruction is **not attempted**; the limitation is stated here rather than approximated.

### 4.2 A structural mechanism for holds causing tracking deterioration (not inferred — demonstrated from code)

`OfflineJointControllerAdapter._progress_index` defaults to `progress_mode="counter"`, and `self._counter` is incremented **unconditionally** every call to `__call__`, regardless of whether that tick was a hold, an abort, or a normal solve. Confirmed for these exact runs: `progress_mode` is never overridden in `run_inv_7dof_delay_aware.py` (`grep` found no occurrence), so the default applies. This means: **every held tick advances the reference index by one sample while the robot does not move.** This is a structural guarantee from the code, not a statistical association — a run that holds for `k` ticks has, by construction, fallen `k` reference-samples behind where it would otherwise be, independent of whatever is separately happening to tracking error.

### 4.3 Per-plan reconstruction: does the hold mechanism actually manifest as deterioration?

All eligible condition-C runs were reprocessed directly from `path_follow.jsonl` (script: `section4_inv7_hold_audit.py`; full per-run CSV: `section4_inv7_hold_per_run.csv`).

| Family | n runs (status) | Hold-active fraction | First hold tick (t_s) | Min measured clearance gap | Mean error before 1st hold | Mean error, 20 ticks after 1st hold onset | Outcome |
|---|---|---|---|---|---|---|---|
| rectangle-C | 3 OK | 0.374-0.382 | ticks 152-154 (t≈33-37s) | 0.2756m (all 3) | 0.37-0.45mm | **1.87-2.54mm** | fails, all 3 (`tracking_error_exceeded`, ~15.0-15.2mm) |
| flower-C | 3 OK | 0.358-0.367 | ticks 114-115 (t≈31-40s) | 0.275-0.276m | 0.41-0.47mm | **1.74-1.77mm** | fails, all 3 (`tracking_error_exceeded`, ~14.9-15.2mm) |
| zigzag-C | 1 TOO_SHORT (n=0, externally interrupted — excluded, not a controller failure), 3 OK | **0.0 (all 3)** | never | 0.2766-0.2770m | n/a | n/a | succeeds, all 3 (`path_complete`) |

**Correction to the original report**: flower-C's hold mechanism is **confirmed directly from its own logs**, not merely "consistent with a similar abort error" as the original text hedged — all 3 flower-C runs show the identical hold-onset-then-error-inflation pattern as rectangle-C, at a comparable (~36%) hold fraction.

**Association, not proven causation, stated precisely**: the 4-6x jump in mean error in the 20 ticks immediately following first-hold onset, reproduced consistently across 3/3 reps in both failing families, is strong and consistent temporal evidence, combined with the structural guarantee in §4.2 (a held tick cannot reduce the reference-index gap). What is *not* established is the counterfactual — i.e., exactly how much of the eventual 15mm abort is attributable to hold-induced lag versus whatever caused the gap to shrink to the hold threshold in the first place (the original path geometry approaching the boundary). Both plausibly contribute; this dataset does not isolate their individual shares.

**Matched-MPC check**: rectangle-A's (MPC) own minimum measured clearance across both available runs is **0.2777m**, within ~2mm of rectangle-C's hold threshold (~0.2756m) and INV-7's abort geometry. MPC operates at nearly the same physical proximity to the boundary as INV-7 does, yet never holds or aborts (`hold_active_frac=0.0` in both MPC-A runs checked) and completes successfully. This is consistent with MPC's predictive constraint actively preventing the crossing that INV-7 does not avoid — but **no per-constraint dual value is available to confirm the constraint was literally binding in the QP solution at the relevant tick**; this is stated as the limitation it is, not resolved further.

### 4.4 Vessel-C: Z-boundary audit, corrected

Reprocessing **every** run in `vessel_contact_condition_C/`, `vessel_nocontact_condition_C/`, and `vessel_contact_dipole_condition_C/` (script: `section4_vessel_c_zbound_audit.py`; CSV: `section4_vessel_c_zbound_per_run.csv`) found a materially different breakdown than the original report's "7/8 ... (steps 9-10) or 15mm cap":

| Family | n runs on disk | Breakdown |
|---|---|---|
| vessel_contact_C | 9 | 1 success (`path_complete`, excluded per prior instruction — see §0), **3/8** `independent_magnet_z_violated` at **steps 9-10** (z=0.4-3.1mm, ceiling bound 0.3mm — i.e. all three overshoot the ceiling by 0.1-2.8mm), **5/8** `tracking_error_exceeded` at **steps 70-77** (a later, different failure, ~15.0-15.2mm) |
| vessel_nocontact_C | 2 | 1/2 `independent_magnet_z_violated` at step 9 (z=2.3mm, ceiling 0.3mm); 1/2 empty/corrupted log (0 ticks — kept distinct from a verified controller failure, per the instruction not to conflate corrupted logs with controller failures) |
| vessel_dipole_contact_C | 5 | **5/5** `independent_magnet_z_violated`, all at the **floor** (z=-81.8 to -86.6mm, floor bound -79.7mm — all overshoot by 2.1-6.9mm), at **steps 19-20** |

This is a real correction: vessel-contact-C does **not** have one uniform early-Z-violation failure mode — it has **two distinct failure modes within the same condition/plan** (early ceiling violation in some attempts, a later tracking-error abort in others, same controller and config), which is itself worth flagging as an open question (environment/measurement-jitter dependent branching between two different failure paths is not explained by anything in this dataset).

The dipole family violates the opposite bound (floor, not ceiling) from the non-dipole family — confirmed directly from the logged z-values, both of which are well outside their respective bound, not a marginal/ambiguous reading.

### 4.5 Mechanism-evidence table (Section 4)

| Claim | Evidence status | Basis |
|---|---|---|
| `virtual_boundary_hold_active` is a measured-state, pre-solve check, not a candidate-command clamp | **Supported** | Direct source read, `controller_adapters.py` |
| A held tick structurally advances the reference index without moving the robot | **Supported** | Direct source read (`progress_mode="counter"`, unconditional `self._counter += 1`), confirmed not overridden for these runs |
| Rectangle-C and flower-C both show hold onset followed by a 4-6x mean-error jump, reproduced across all available reps | **Supported** (strong temporal association; causal share not isolated) | `path_follow.jsonl`, all 6 runs, reproduced in this audit |
| Zigzag-C never activates the hold at all (not merely "stays far away") | **Supported** | 0.0 hold-active fraction, all 3 valid runs |
| MPC's matched run operates almost as close to the same boundary as INV-7 without holding/aborting | **Association only** | Measured-clearance comparison; no per-constraint dual value available to confirm the predictive constraint was the active cause |
| Vessel-contact-C is "7/8 ... (steps 9-10) or 15mm cap" | **Contradicted / corrected** | Actual breakdown is 3/8 Z-violation (steps 9-10) + 5/8 tracking-exceeded (steps 70-77), two distinct failure modes |
| INV-7 failures in general prove the benefit of MPC's predictive constraints | **Not claimed here; original report did not claim this outright either, but this audit makes explicit**: A-vs-C differs in more than constraint handling (also horizon, feedback structure, delay compensation) — the evidence supports constraint-handling as *a* plausible and evidence-consistent contributor, not a fully isolated, quantified one | Stated limitation, not resolved by available logs |

---

## Section 5 (revised): Contact vs no-contact vessel mechanism

### 5.1 Is this a controlled comparison?

**No — not fully.** Checked directly via `controller_metadata.json` argv for the exact runs used in the original Section 5/6 claims:

- Vessel-contact-A uses `--plan-dir plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540` (540 samples).
- Vessel-nocontact-A uses `--plan-dir plans/vessel_NEW_2026-11-24_nocontact_checkpointed_trunc_matched103` (450 samples).

These are **two independently time-parameterized offline solves**, not one shared reference re-run against two plant models. Checked directly (`time_parameterized_configuration_path.npz`):

| | n samples | insertion range | `desired_position_m[0]` | `desired_position_m[-1]` |
|---|---|---|---|---|
| contact plan | 540 | 24.5-96.1mm | `[0.64545, -0.72436, -0.03963]` | `[0.61908, -0.65920, -0.03963]` |
| no-contact plan | 450 | 24.5-85.1mm | `[0.64545, -0.72436, -0.03963]` (identical) | `[0.61907, -0.65935, -0.03963]` (within 0.15mm) |

The reference **start point is identical to 5 decimal places** and the **endpoint matches to ~0.15mm**, so the two plans target essentially the same physical trajectory — but they are not byte-identical, differ in sample count, and the contact plan's own offline solve reaches 11mm deeper maximum insertion than the no-contact plan's own offline solve. This is disclosed as a real, if small, difference between the two "matched" plans, not asserted as a perfectly controlled ablation.

Other config fields (`--insertion-max-mm 200.0`, `--controller-kind nullspace_r700`, `--magnet-workspace-robust-margin-mm 3.0`, same `--lumen-file`) are identical between the two argv strings. `--dipole-alignment-weight`/`--dipole-alignment-sign` are absent from both (non-dipole family) — confirmed not a confound for *this* comparison specifically (it is relevant to §6).

### 5.2 Jacobian-difference metric, defined and recomputed

**Definition used** (script: `section5_jacobian_diff_metric.py`; CSV: `section5_jacobian_diff_metric.csv`): for each target insertion depth, find the nearest sample in each schedule by its own logged insertion column (`state[:,6]`), take the corresponding `(3,7)` Jacobian matrix from each schedule (`jacobian_schedule_contact.npy` / `jacobian_schedule_nocontact.npy`), and report:

- **raw relative Frobenius difference**: `||J_contact - J_nocontact||_F / max(||J_contact||_F, ||J_nocontact||_F)`, no column scaling (mixed units: rad/s for 6 joint columns, m/s for the insertion column).
- **scaled relative Frobenius difference**: same, but each matrix is first column-scaled by `diag(0.05,...,0.05,0.005)` — the same physical-unit normalization INV-7's own normalized-DLS allocation uses (`inverse_jacobian_7dof_delay_aware.py`'s `_su()`), so joint and insertion contributions are commensurable.
- **insertion-column-only relative difference**: the same ratio restricted to column 6 alone (insertion sensitivity), reported separately as requested.
- At each target, the **maximum per-joint angle difference** (degrees) between the two schedules' own joint trajectories at that matched insertion is also reported, to make visible when "matched insertion" stops meaning "matched configuration."

**Recomputed results** (this audit, independent of the original report's unscripted numbers):

| Insertion (mm) | Max joint-angle diff (deg) | Raw relF | Scaled relF | Insertion-column relF |
|---|---|---|---|---|
| 30 | 0.00 | 0.000 | 0.000 | 0.000 |
| 45 | 0.00 | 0.211 | 0.082 | 0.217 |
| 55 | 0.43 | 0.198 | 0.372 | 0.166 |
| 65 | 4.71 | 0.543 | 0.443 | 0.535 |
| 75 | 15.28 | 0.727 | 0.387 | 0.742 |
| 85 | 21.35 | 0.217 | 0.347 | 0.168 |

**Correction to the original report**: at 30mm and 45mm, the two schedules sit at the *exact same* joint configuration (0.00° difference) — this part is a genuinely clean, controlled comparison, and the 21% raw-relF figure at 45mm is reproduced exactly. **From 65mm onward this is no longer true**: the two independently-solved paths have diverged in joint space by 4.7° at 65mm and 15.3° at 75mm. At that point, the "Jacobian difference" metric is confounded by comparing the Jacobian at two genuinely different poses, not purely isolating the plant-model (contact vs no-contact) effect. The 85mm raw-relF value (0.217) is markedly *lower* than 65-75mm, not higher — the metric is **non-monotonic**, not steadily growing. The original report's claim of "54-73% peak divergence at 65-75mm with no indication of plateauing" is **not supported** as stated once joint-configuration drift is accounted for; it should be downgraded.

**What remains supported**: a genuine, non-trivial, growing divergence from ~45mm (21% raw / 8% scaled) at *matched configuration* is real and directly demonstrated. Beyond ~55-65mm, where configuration drift confounds the comparison, the magnitude and monotonicity of the divergence are **unresolved** from this data, not established.

### 5.3 Reconciling the ~10mm / ~15mm / sub-mm quantities

These are three different measurements and should not be read as comparable magnitudes without the following context (this audit did not re-locate the original open-loop prediction-vs-vision script, so cannot re-verify its exact numbers from source — it is treating the quantities as reported earlier in this investigation and clarifying only their *type*, per the instruction not to describe a 10mm error as "accurate" without context):

- **~10mm (contact) / ~15mm (no-contact) figures**: these are **open-loop / offline model-prediction errors** — the gap between a plant model's predicted tip position (no feedback correction) and the independently vision-measured real tip position, accumulated error by the end of an open-loop run. 10-15mm is a *large* error relative to the closed-loop tracking tolerances used elsewhere in this campaign (9-15mm *abort* thresholds) — it is explicitly **not** being described as an accurate prediction; it is being used only to show the *relative* ordering (contact smaller than no-contact), which is a different claim than "contact predicts accurately in absolute terms."
- **Closed-loop tracking errors (0.134mm contact-A, 2.447mm no-contact-A, etc.)**: these are **closed-loop, feedback-corrected tracking errors against the reference schedule**, re-solved/re-linearized every control tick under condition A. A feedback controller can and does track far more tightly than its own open-loop model error would suggest, because the model only needs to be locally accurate enough each tick for the next correction, not globally accurate over the whole uncorrected trajectory. The ~18x contact-vs-no-contact gap in closed-loop tracking error is a *consequence* of the same underlying model mismatch shown by the open-loop numbers, but the two are not on the same footing and should not be summed, averaged, or treated as repeated measurements of one quantity.
- Coordinate frame, registration, and prediction horizon for the open-loop 10mm/15mm figures were not independently re-verified in this audit pass (the originating script was not located in this worktree) — this is listed as a data gap below, not asserted as verified.

### 5.4 Section 5 mechanism-evidence table

| Claim | Status |
|---|---|
| Contact and no-contact Jacobian schedules agree closely at 30-45mm insertion, at matched configuration | **Supported** |
| Divergence grows from ~45mm onward | **Supported** at matched configuration (45mm point); trend beyond that is confounded |
| Peak divergence of 54-73% specifically at 65-75mm, growing with no plateau | **Contradicted / downgraded to unresolved** — confounded by joint-configuration drift of 4.7-15.3° at those depths; metric is non-monotonic (drops at 85mm) |
| At 65mm the two models disagree on tip-motion direction for the same insertion command (original claim: contact→+Y, no-contact→-X) | **Unresolved in this audit** — not independently recomputed here (would require per-tick directional decomposition beyond the Frobenius-difference metric used); flagged, not asserted |
| Contact outperforms no-contact in closed-loop tracking under condition A | **Supported** (directly from Section 1's own table, unaffected by this audit) |
| No amount of no-contact re-fitting could ever close this gap | **Removed** — not supported by anything in this comparison; the data shows the *existing* no-contact model (with its existing fit) diverges from the contact model and from vision past a point, not that re-fitting is provably futile. This claim is deleted per the audit instruction. |

---

## Section 6 (revised): Dipole vs non-dipole no-contact

### 6.1 Is this a controlled comparison?

**No.** Checked directly: the dipole no-contact run uses `--plan-dir plans/vessel_NEW_2026-11-24_nocontact_dipole_checkpointed` — a **third, separate offline plan**, independent from both the contact and non-dipole no-contact plans in Section 5, additionally built with `--dipole-alignment-weight 1.0 --dipole-alignment-sign 1.0` passed **online** as well. Checked its own offline-solved `time_parameterized_configuration_path.npz`:

| | n samples | insertion range | `desired_position_m[-1]` |
|---|---|---|---|
| non-dipole no-contact plan | 450 | 24.5-85.1mm | `[0.61907, -0.65935, -0.03963]` |
| dipole no-contact plan | 557 | 24.5-**99.9mm** | `[0.62051, -0.64129, -0.03963]` |

The dipole plan's **offline-solved** maximum insertion (99.9mm) already closely matches the dipole run's **executed** maximum insertion (97.3mm, from the original report) — the deeper insertion is **baked into the offline reference trajectory** (itself a product of the dipole-alignment-weighted Layer-1 solve), not purely an emergent consequence of the online dipole-alignment feedback term acting during closed-loop control. The endpoint also differs by more than insertion depth alone (`-0.64129` vs `-0.65935` in the second coordinate, a ~18mm difference) — this is a **geometrically different reference trajectory**, not the same path extended further.

### 6.2 Verified insertion figures and envelope context

- Non-dipole no-contact-A executed: 25.2-86.0mm (470 ticks) — confirmed directly from `path_follow.jsonl`, matches the offline plan's own 85.1mm max closely.
- Dipole no-contact-A executed: 25.2-97.3mm (520 ticks) — confirmed directly, matches the offline plan's own 99.9mm max closely.
- This audit did **not** locate a documented "20-70mm execution envelope" as a formally specified constraint anywhere in the plan-building scripts or run configs checked; both executed ranges here exceed 70mm regardless of family. Whether a 20-70mm envelope was a deliberate earlier-session convention that was *knowingly* relaxed for these two plans, or whether no such formal envelope was ever enforced in code, is **not resolved** by this audit and is listed as a data gap below.

### 6.3 Was model error actually evaluated beyond 75mm?

The Section 5 Jacobian-divergence metric (§5.2 above) was evaluated out to 85mm, where it showed a **lower** raw-relF (0.217) than at 65-75mm, at a point where joint configuration had already diverged by 21.35°. **No schedule data exists past 85mm** in the no-contact plan used in Section 5 (max insertion 85.1mm). The dipole no-contact plan reaches 99.9mm, but no contact-model schedule was built on the *dipole* plan's own geometry for a matched comparison, so **the claim that model error keeps growing all the way to 97mm is not evaluated by any data found in this audit** — it was an extrapolation in the original report, now removed.

### 6.4 What is actually supported vs. removed

- **Removed**: "the dipole-alignment objective happens to drive the magnet to a configuration that permits deeper insertion" as an *online*-only effect. The deeper insertion is present in the **offline-solved reference path itself**; whether the online dipole term additionally contributes beyond what the offline solve already committed to cannot be separated with the data here, since no non-dipole run exists on the *dipole* plan's own geometry (and vice versa) to isolate the online-vs-offline contribution.
- **Removed**: the extrapolation that deeper insertion (toward 97mm) is the *established* cause of failure, since model error was never evaluated with real schedule data past 85mm.
- **What remains supported**: the dipole no-contact run fails at steps 520-521 of a 520-sample reference (i.e., at or immediately after the terminal/final reference sample, not mid-path), while the non-dipole no-contact run completes its own, shorter (470-sample), shallower (86.0mm vs 97.3mm max) path successfully. The two outcomes differ, and the two *reference paths* differ in multiple coupled ways (offline geometry, max insertion, online dipole objective) simultaneously — this audit can state that the two conditions are not comparable as a clean ablation, and that **which of the coupled differences (deeper insertion, different offline geometry, online dipole feedback) is responsible for the different outcome is unidentifiable from the existing comparisons.**
- Failure timing relative to terminal hold: step 520-521 of 520 ticks suggests failure occurred very close to, or exactly at, the reference's terminal/final-hold region (`terminal_hold` field exists in the logs: not independently re-checked tick-by-tick in this pass for this specific run; listed as an unexploited but available check, see data gaps).

### 6.5 Section 6 mechanism-evidence table

| Claim | Status |
|---|---|
| Dipole no-contact executes to 97.3mm vs non-dipole's 86.0mm | **Supported** (confirmed directly, both executed and offline-solved) |
| This insertion difference is purely an online, closed-loop consequence of the dipole objective | **Contradicted** — the deeper max insertion is present in the independently-solved offline reference path itself |
| Model error is established to keep growing up to 97mm, explaining the failure | **Removed / unresolved** — no schedule data evaluated past 85mm in this comparison |
| Dipole no-contact and non-dipole no-contact are a controlled, single-variable comparison | **Contradicted** — three separate, coupled differences exist (offline plan, max insertion, online objective) |
| Deeper insertion is *the* established cause of the dipole failure | **Downgraded to unresolved** — plausible, evidence-consistent, but not isolated from the coupled confounds above |

---

## New Section: Deadline/timing verification

### Method and limitation

Script: `section_timing_audit.py`; CSV: `section_timing_per_run.csv`. This reads **native logged fields only**: `deadline_miss` (adapter-level outcome flag), `solver_deadline_missed` (MPC-solver-level outcome flag), `solver_time_s`, `solver_call_ms`, `state_age_s`, `joint_sample_age_at_use_s`. **No raw, request-ID-keyed worker-process communication log was found alongside `path_follow.jsonl` for any run in this comparison set** — so the fine-grained breakdown requested (new worker requests / timely responses / true timeouts vs. worker-busy holds / stale-pending ticks / late-responses-drained / requests-unresolved-at-shutdown / logging-overflow / writer-errors) **cannot be reconstructed from the data available to this audit** and is not approximated. This is the single largest data gap in this deliverable.

What *is* available and is reported precisely:

- `solver_time_s` and `solver_call_ms` are **parent-side, per-tick wall-clock durations** around the solver call (their precise internal boundary — whether `solver_call_ms` includes inter-process marshalling in addition to the solve itself — was not independently re-verified against `worker_process.py`'s own instrumentation in this pass; treated as reported, not decomposed further).
- `state_age_s` / `joint_sample_age_at_use_s` are **measured sensor/state staleness at time of use**, not solver timing; kept categorically separate per the instruction not to add nested timings as independent components.
- No OSQP-internal solve-time field (as distinct from the parent-side wall-clock wrapper) was found logged per-tick in this comparison's `path_follow.jsonl` files.

### Results

Across **52 eligible runs** (all runs in the rectangle-A/C, flower-C, zigzag-C, vessel-contact-A/C, vessel-nocontact-A families checked for Sections 4-5 above) totaling **14,432 control ticks**:

- `deadline_miss` (adapter-level): **0** observed.
- `solver_deadline_missed` (MPC solver-level): **0** observed.

Per-family solver-timing summary (parent-side wall-clock, mean / max across all ticks in that family's runs — full per-run figures in the CSV):

| Family | n runs | solver_call_ms mean (range across runs) | solver_call_ms max (worst single tick) |
|---|---|---|---|
| rectangle-A (MPC) | 7 | ~7-24ms | up to ~21-35ms |
| rectangle-C / flower-C / zigzag-C (INV-7) | 9 | <1ms | <1.3ms |
| vessel-contact-A (MPC, N=15) | 15 | ~8-25ms | up to ~35ms |
| vessel-contact-A (N=3 variant) | 5 | ~2.3ms | up to ~11ms |
| vessel-nocontact-A | 10 | ~8-24ms | up to ~35ms |
| vessel-contact-C (INV-7) | 9 | ~1-1.8ms | up to ~2.9ms |

**Supported statement, stated with the correct scope**: "Zero observed deadline misses (adapter-level and MPC-solver-level) in 14,432 control ticks across the 52 runs in this free-space and vessel comparison set." This is **not** a universal claim that deadline problems are eliminated system-wide or in configurations outside this comparison set (e.g., different horizons, different hardware load, or the historical regime the "deadline fix" was originally applied to) — no before/after comparison against a pre-fix dataset was performed in this audit, since the instruction requires disclosing configuration/workload differences for any such comparison and no suitable matched pre-fix dataset was identified in the time available.

### Recorded run configuration (where available from `controller_metadata.json`)

Confirmed present per-run: `--horizon` (15 for condition A unless the N3/N6/np3 variant is named), `--controller-kind`, `--magnet-workspace-robust-margin-mm`, plan/schedule file paths, lumen file, insertion-max. **Not found in any `controller_metadata.json` reviewed**: interpreter version, dependency versions, worker-thread count/affinity, or a source/config content hash — these fields are simply absent from the metadata this project currently writes, not withheld by this audit. This is listed as a data gap.

---

## Claim-evidence table (consolidated, Sections 4-6 and timing)

| # | Claim | Status |
|---|---|---|
| 1 | Virtual-boundary hold is a pre-solve, measured-state check, not a command clamp | Supported |
| 2 | A held tick structurally advances the reference index with zero robot motion | Supported (from source) |
| 3 | Rectangle-C and flower-C both show hold onset followed by sharp error growth, reproduced across all reps | Supported (association; causal share not isolated) |
| 4 | Zigzag-C never activates the hold | Supported |
| 5 | Matched MPC run approaches the same boundary almost as closely without holding/aborting | Association only (no per-constraint dual available) |
| 6 | Vessel-contact-C is uniformly "steps 9-10 Z-violation" | Contradicted (two distinct failure modes: 3/8 early Z, 5/8 later tracking-exceeded) |
| 7 | Dipole vessel-C violates the floor, non-dipole violates the ceiling | Supported (verified z-values both ways) |
| 8 | Contact/no-contact Jacobians match closely at 30-45mm, matched configuration | Supported |
| 9 | Divergence peaks at 54-73% specifically at 65-75mm and keeps growing | Contradicted / downgraded to unresolved (confounded by 4.7-15.3° joint drift; non-monotonic, drops at 85mm) |
| 10 | 65mm direction-flip (+Y vs -X) claim | Unresolved in this audit (not recomputed with the metric used here) |
| 11 | Contact outperforms no-contact in closed-loop tracking (condition A) | Supported |
| 12 | No-contact model could never be improved by re-fitting | Removed (unsupported) |
| 13 | Dipole/non-dipole no-contact is a controlled, single-variable comparison | Contradicted (three coupled differences: offline plan, max insertion, online objective) |
| 14 | Deeper insertion alone established as the cause of dipole no-contact failure | Downgraded to unresolved |
| 15 | Model error established to grow up to 97mm | Removed (no data past 85mm) |
| 16 | Zero deadline misses in this comparison set | Supported (14,432 ticks / 52 runs, scope stated) |
| 17 | Fine-grained worker request/response/timeout breakdown | Unresolved — data gap, no per-request log found |

---

## Paper-ready paragraphs (supported findings only)

**Constraint handling.** INV-7's boundary interaction is governed by a measured-state, pre-solve safety gate rather than any constraint internal to its own command computation; when triggered, the controller is not consulted for that tick at all, and because the reference index advances unconditionally with each control tick, a sequence of held ticks mechanically opens a growing gap between the commanded reference and the robot's actual progress. Across all available repetitions, the two free-space plans whose paths bring the magnet within the hold radius (rectangle, flower; 3/3 reps each) show a 4-6x increase in mean tracking error within 20 ticks of the first hold, while the plan that never approaches the boundary (zigzag; 3/3 reps) completes without ever triggering the hold. A matched MPC run on the same rectangle geometry reaches a minimum measured clearance within 2mm of INV-7's hold threshold yet completes without holding or aborting, consistent with — though not independently confirmed via per-constraint dual values — MPC's predictive constraint actively preventing the crossing.

**Contact vs. no-contact plant model.** At matched joint configuration, the contact-aware and non-contact Jacobian schedules for the same vessel reference trajectory agree closely at 30mm insertion and diverge to a 21% relative difference by 45mm. Beyond roughly 55-65mm, the two independently time-parameterized solves diverge in joint space by several to over fifteen degrees, confounding any further magnitude comparison between the two plant models specifically; the reported divergence trend beyond 45mm should accordingly be treated as an open question rather than an established, monotonically growing effect. The closed-loop consequence at matched offline reference geometry is unambiguous regardless: the contact-aware model tracks the vessel reference roughly 18x more accurately (0.134mm vs. 2.447mm final error, both tight across 5 repetitions) under an MPC controller that re-linearizes every control tick.

**Dipole-aligned vs. non-dipole no-contact execution.** The dipole-aligned and non-dipole no-contact vessel runs differ in more than their online control objective: each was solved against its own, independently time-parameterized offline reference trajectory, with the dipole-aligned plan's own offline solve reaching a 14mm deeper maximum insertion and a measurably different trajectory endpoint. The dipole-aligned run fails at the very end of its (longer) reference, while the non-dipole run completes its own (shorter, shallower) reference successfully; because the two conditions differ simultaneously in offline reference geometry, maximum insertion depth, and online control objective, which of these is responsible for the differing outcome cannot be isolated from the present comparisons.

---

## Data gaps that block a stronger conclusion

1. No per-constraint QP dual values are logged for MPC runs — the predictive-constraint-activation claim in §4 remains an association, not a proof, for lack of this data.
2. No raw worker-process request/response log (request-ID keyed) was found for any run — the fine-grained timing breakdown requested in the new timing section could not be produced; only parent-side per-tick outcome flags and wall-clock summaries are available.
3. No interpreter/dependency/worker-thread-configuration/source-hash metadata is recorded in `controller_metadata.json` for any run reviewed.
4. No contact-model Jacobian schedule exists on the dipole plan's own geometry (and no no-contact schedule exists matched to a 97mm-reaching non-dipole path) — the dipole-vs-non-dipole and contact-vs-no-contact comparisons cannot be fully crossed with the data on disk.
5. The original "65mm direction-flip" and precise "10mm/15mm open-loop prediction error" figures originate from an earlier pass in this investigation whose generating script could not be located in this worktree; this audit could not independently re-verify their exact values, only clarify what type of quantity they represent.
6. Whether a formal "20-70mm execution envelope" was ever enforced in code, and whether its apparent relaxation for the vessel plans was deliberate, is not resolved by anything found in this pass.

## Scripts and CSVs (all under `scratch_report/audit/`)

- `scripts/section4_inv7_hold_audit.py` → `csv/section4_inv7_hold_per_run.csv`
- `scripts/section4_vessel_c_zbound_audit.py` → `csv/section4_vessel_c_zbound_per_run.csv`
- `scripts/section5_jacobian_diff_metric.py` → `csv/section5_jacobian_diff_metric.csv`
- `scripts/section_timing_audit.py` → `csv/section_timing_per_run.csv`

All four scripts are self-contained, read only from `/home/jack/Proper-Research/close_loop_logs/` and `/home/jack/Proper-Research/plans/` (read-only), and can be re-run to reproduce every number in this document.
