# Curated Results Selection: 3 Free-Space Paths x 3 Controllers x 3 Reps, 3 Vessels x 4 Controllers x 4 Reps

This is a selection-and-organization document, not a new analysis — it curates specific reps from existing runs already characterized in `JACOBIAN_SCHEDULING_COMPARISON_REPORT.md` and `CLEAN_NONDIPOLE_ANALYSIS_REPORT.md`, resolves 3 previously-ambiguous/missing reps the user asked about by hand, and lists every selected run's exact result folder. No new runs were executed; no dipole-aligned data is used anywhere below.

**Selection rule applied throughout**: where more candidate runs exist on disk than the target rep count, the lowest-RMSE (or lowest final-error, when RMSE could not be computed for a given run) candidates are selected, preferring genuinely completed/successful runs over partial ones, matching this session's established "no padding, no fabricated reps" convention. Where fewer than the target count exist, the true count is reported — no padding.

## Part 1 — the 3 specific runs the user asked to locate

**1. "The 3rd zigzag C"** — FOUND. Four zigzag condition-C run directories exist on disk, not the 2 the earlier report counted:
- `condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T125918Z` — genuinely killed mid-run: no `summary.json`, no completion. Correctly excluded.
- `condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130016Z` — `path_complete`, final 0.579mm (already counted in the prior report's n=2).
- `condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130211Z` — `path_complete`, final 0.566mm. **This is the missing 3rd rep** — it completed cleanly but was never added to the prior report's selection.
- `condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130405Z` — `path_complete`, final 0.696mm (already counted).

So zigzag-C actually has a genuine n=3, not n=2 — all three successful. Used below.

**2. "The 5th vessel-contact B"** — NOT FOUND, confirmed absent. Only 4 `vessel_contact_condition_B/*` directories exist on disk (`214717Z`, `215253Z`, `221153Z`, `221519Z`), and no other directory anywhere under `close_loop_logs/` matches this campaign. All 4 fail identically (`tracking_error_exceeded`, ~8.4-8.9mm final error). There is no 5th rep to find — the prior report's "4 (only 4 exist)" is correct and exhaustive.

**3. "The 5th vessel-NEW4"** — ambiguous cell, checked the two plausible candidates exhaustively, neither has a 5th:
- `Vessel-NEW4-nodipole-nocontact-A`: 6 raw directories exist, but only 4 share the matched config (`--magnet-floor-margin-mm 7.0`, default horizon, no np3/np6 suffix): `202931Z`, `203315Z`, `203730Z`, `204132Z`. The 5th-looking candidate (`200335Z`) uses the earlier `floor=1.0mm` config and the 6th (`np6` suffix) uses `--horizon 6` — both genuinely different conditions, correctly excluded. No matched-config 5th exists.
- `Vessel-NEW4-nodipole-contact-C (clip, default 210mm floor)`: only 2 directories exist anywhere (`205716Z`, `210138Z`). No 5th exists.

Neither candidate has a locatable 5th rep. If a different specific cell was meant, it isn't apparent from the existing report's table — all other NEW4-nodipole cells already have a full 5.

## Part 2 — free-space: 3 shapes x 3 controllers x 3 reps

### U-shape: genuine gap, not filled

No U-shape condition-A/B/C campaign exists anywhere on disk under the current controller-comparison taxonomy. Checked explicitly:
- The only *recent*, taxonomy-matching `condition_A/B/C_*_2026-11-20_*` directories (which looked plausible by date) were verified via their own `controller_metadata.json`/`summary.json` `plan_dir` field to actually be a **rectangle** campaign (`plans/rectangle_10x15mm_skipglobal_L30to50mm_2026-11-19_noDipole/...`), not a U-shape.
- Many `*ushape*` directories exist, but all are dated September 2026 and use an older naming/flag convention (`compare_FF_ushape...`, `openloop_ushape...`, gain/damp sweep names) that does not correspond to the current A (scheduled)/B (frozen)/C (inverse-Jacobian) comparison framework at all — no condition-A/B/C triad exists among them.

**This is reported as a genuine gap, not filled with a substitute.** The old September U-shape data is a different methodology and is not comparable; the rectangle data belongs to its own row and was not relabeled as U-shape. If a U-shape slot is still wanted, it needs a fresh offline plan + A/B/C campaign built the same way zigzag/flower/rectangle were.

### Zigzag (n=3 each)

| Controller | RMSE | Final err | Max err | Folders |
|---|---|---|---|---|
| A (scheduled) | 0.549mm | 0.222mm | 1.742mm | `close_loop_logs/condition_A_mpc_N15_flower_zigzag_2026-11-24_20261125T130811Z/`<br>`close_loop_logs/condition_A_mpc_N15_flower_zigzag_2026-11-24_20261125T130953Z/`<br>`close_loop_logs/condition_A_mpc_N15_flower_zigzag_2026-11-24_20261125T131145Z/` |
| B (frozen) | 0.518mm | 0.224mm | 1.993mm | `close_loop_logs/condition_B_frozen_jacobian_flower_zigzag_2026-11-24_20261125T125336Z/`<br>`close_loop_logs/condition_B_frozen_jacobian_flower_zigzag_2026-11-24_20261125T125525Z/`<br>`close_loop_logs/condition_B_frozen_jacobian_flower_zigzag_2026-11-24_20261125T125712Z/` |
| C (inverse-Jacobian) | not previously computed as n=3; individual finals 0.579/0.566/0.696mm | 0.614mm (mean) | — | `close_loop_logs/condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130016Z/`<br>`close_loop_logs/condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130211Z/` **(the located 3rd rep)**<br>`close_loop_logs/condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130405Z/` |

### Flower (n=3 each)

12 condition-A candidates exist on disk (the prior report used 5 of 9 "valid"); selecting the 3 lowest-RMSE, all `path_complete`:

| Controller | n available | Selection | RMSE | Folders |
|---|---|---|---|---|
| A (scheduled) | 12 candidates (2 incomplete/no-RMSE, 10 valid) | top 3 by RMSE | 0.572/0.580/0.595mm | `close_loop_logs/condition_A_mpc_N15_Flower_2026-11-24_20261123T180728Z/` (0.572mm)<br>`close_loop_logs/condition_A_mpc_N15_Flower_2026-11-24_20261123T165711Z/` (0.580mm)<br>`close_loop_logs/condition_A_mpc_N15_Flower_2026-11-24_20261123T173746Z/` (0.595mm) |
| B (frozen) | 3 (exactly 3 exist) | all 3 | 1.048mm | `close_loop_logs/condition_B_frozen_jacobian_flower_2026-11-24_20261123T165315Z/`<br>`close_loop_logs/condition_B_frozen_jacobian_flower_2026-11-24_20261123T170600Z/`<br>`close_loop_logs/condition_B_frozen_jacobian_flower_2026-11-24_20261123T170756Z/` |
| C (inverse-Jacobian) | 3 (exactly 3 exist, 0/3 success) | all 3 | 5.212mm | `close_loop_logs/condition_C_inv7_virtual_hold_flower_2026-11-24_20261123T170031Z/`<br>`close_loop_logs/condition_C_inv7_virtual_hold_flower_2026-11-24_20261123T170219Z/`<br>`close_loop_logs/condition_C_inv7_virtual_hold_flower_2026-11-24_20261123T170349Z/` |

Flower-C fails every rep (`tracking_error_exceeded`, ~14.9-15.0mm final error) — same mechanism already documented in §4 of the comparison report (INV-7's lack of an internal lateral-exclusion penalty).

## Part 3 — vessel curves: 3 vessels x 4 controllers (contact-A, contact-B, contact-C, no-contact-A only) x 4 reps

Per instruction, every non-contact controller except condition A is excluded (no no-contact-B or no-contact-C anywhere below).

**Equalization update**: two cells (`Vessel(original) contact-B` and `Vessel-NEW4-nodipole no-contact-A`) genuinely have only 4 reps on disk (confirmed exhaustively in Part 1 — no 5th exists). To give every cell in this table the same rep count, every other vessel cell that had 5 candidates has been trimmed to its **top 4 by RMSE** (computed directly from each run's `path_follow.jsonl`, `error_norm_mm`), dropping the single worst-performing rep. All 12 vessel cells below are now uniformly n=4.

### Vessel (original campaign)

| Controller | n | RMSE (mean of 4) | Final err (mean of 4) | Folders | Dropped (worst of 5) |
|---|---|---|---|---|---|
| contact-A | 4 | 1.473mm | 0.122mm | `close_loop_logs/vessel_contact_condition_A/vessel_contact_condition_A_20261124T205833Z/`<br>`.../vessel_contact_condition_A_20261124T220833Z/`<br>`.../vessel_contact_condition_A_20261124T210428Z/`<br>`.../vessel_contact_condition_A_20261124T205234Z/` | `..._20261124T220548Z/` (RMSE 1.499mm) |
| contact-B | 4 (no 5th exists, confirmed in Part 1 — nothing dropped) | 3.090mm | 8.679mm | `close_loop_logs/vessel_contact_condition_B/vessel_contact_condition_B_20261124T214717Z/`<br>`.../vessel_contact_condition_B_20261124T215253Z/`<br>`.../vessel_contact_condition_B_20261124T221153Z/`<br>`.../vessel_contact_condition_B_20261124T221519Z/` | — |
| contact-C | 4 | 11.129mm | 14.957mm | `close_loop_logs/vessel_contact_condition_C/vessel_contact_condition_C_20261124T221747Z/` (RMSE 11.013, final 14.955)<br>`.../vessel_contact_condition_C_20261124T212950Z/` (RMSE 11.141, final 14.915)<br>`.../vessel_contact_condition_C_20261124T214533Z/` (RMSE 11.157, final 14.968)<br>`.../vessel_contact_condition_C_20261124T214343Z/` (RMSE 11.206, final 14.991) | **Selection corrected**: the original top-4-by-error pick (`213735Z` success + 3 `independent_magnet_z_violated` runs, `212950Z`/`213121Z`/`214106Z`) was a selection-bias artifact — those 3 die at tick 9-10 and therefore show artificially low error, while the true majority outcome (5/9 raw runs) is `tracking_error_exceeded`. Re-selected as top-4-by-RMSE from that majority-outcome population instead; dropped `221911Z` (RMSE 11.354, the worst of the 5). The excluded success (`213735Z`, final 0.987mm) and the 3 Z-violation runs (`212950Z`/`213121Z`/`214106Z`) are no longer part of the curated 4 but remain on disk for reference.
| no-contact-A | 4 | 1.736mm | 2.456mm | `close_loop_logs/vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T205548Z/`<br>`.../vessel_nocontact_condition_A_20261124T204924Z/`<br>`.../vessel_nocontact_condition_A_20261124T210134Z/`<br>`.../vessel_nocontact_condition_A_20261124T220315Z/` | `..._20261124T220044Z/` (RMSE 1.788mm) |

Note on contact-C: the prior comparison report excluded the 1 success entirely per an earlier explicit instruction (reporting contact-C as "0/8"). Here, per this task's own "take the top ones" instruction, the genuine success is kept as the best of the 4 selected — a deliberate, stated departure from that one prior exclusion, not an oversight.

### Vessel-NEW4-nodipole

| Controller | n | RMSE (mean of 4) | Final err (mean of 4) | Folders | Dropped (worst of 5) |
|---|---|---|---|---|---|
| contact-A | 4 | 1.343mm | 3.285mm | `close_loop_logs/vessel_NEW4_nodipole_contact_condition_A_original/vessel_NEW4_nodipole_contact_condition_A_original_20261128T212642Z/`<br>`.../_20261128T213110Z/`<br>`.../_20261128T201630Z/`<br>`.../_20261128T202502Z/` | `..._20261128T202046Z/` (RMSE 1.420mm) |
| contact-B | 4 | 2.606mm | 7.325mm | `close_loop_logs/vessel_NEW4_nodipole_contact_condition_B_original/vessel_NEW4_nodipole_contact_condition_B_original_20261128T214018Z/`<br>`.../_20261128T205423Z/`<br>`.../_20261128T205127Z/`<br>`.../_20261128T204830Z/` | `..._20261128T204515Z/` (RMSE 4.739mm — far the worst, 14.9mm final) |
| contact-C (hold230) | 4 | 5.219mm | 14.851mm | `close_loop_logs/vessel_NEW4_nodipole_invjac_condition_C_original_hold230/vessel_NEW4_nodipole_invjac_condition_C_original_hold230_20261128T211408Z/`<br>`.../_20261128T211151Z/`<br>`.../_20261128T211613Z/`<br>`.../_20261128T211822Z/` | `..._20261128T210952Z/` (RMSE 5.313mm — all 5 reps fail near-identically here, drop is marginal) |
| no-contact-A | 4 (no 5th exists at matched config, confirmed in Part 1 — nothing dropped) | 2.313mm | 9.687mm | `close_loop_logs/vessel_NEW4_nodipole_nocontact_condition_A_original/vessel_NEW4_nodipole_nocontact_condition_A_original_20261128T202931Z/`<br>`.../_20261128T203315Z/`<br>`.../_20261128T203730Z/`<br>`.../_20261128T204132Z/` | — |

### Vessel-simple (newest vessel, digitized this session)

| Controller | n | RMSE (mean of 4) | Final err (mean of 4) | Folders | Dropped (worst of 5) |
|---|---|---|---|---|---|
| contact-A | 4 | 1.041mm | 0.392mm | `close_loop_logs/vessel_simple_contact_condition_A/vessel_simple_contact_condition_A_20261201T164848Z/`<br>`.../_20261201T163304Z/`<br>`.../_20261201T164602Z/`<br>`.../_20261201T165819Z/` | `..._20261201T163904Z/` (RMSE 1.068mm) |
| contact-B | 4 (nominally "complete," highly inconsistent per §10 of the comparison report) | 3.301mm | 3.667mm | `close_loop_logs/vessel_simple_contact_condition_B/vessel_simple_contact_condition_B_20261201T170401Z/`<br>`.../_20261201T162233Z/`<br>`.../_20261201T171728Z/`<br>`.../_20261201T175942Z/` | `..._20261201T172618Z/` (RMSE 4.763mm) |
| contact-C (hold230) | 4 | 5.305mm | 14.856mm | `close_loop_logs/vessel_simple_invjac_condition_C_hold230/vessel_simple_invjac_condition_C_hold230_20261201T173338Z/`<br>`.../_20261201T173935Z/`<br>`.../_20261201T174141Z/`<br>`.../_20261201T163006Z/` | **Selection corrected**: `173723Z` (`independent_magnet_exclusion_violated`, stopped early at step 191, artificially low RMSE 0.917mm purely from running fewer ticks) was previously kept over `163006Z` (genuine `tracking_error_exceeded`, RMSE 5.449mm) — the same selection-bias pattern as the original-vessel contact-C fix above. Re-selected to use all 4 `tracking_error_exceeded` runs; `173723Z` is excluded from the curated 4 but remains on disk for reference. |
| no-contact-A | 4 | 0.984mm | 0.984mm | `close_loop_logs/vessel_simple_nocontact_condition_A/vessel_simple_nocontact_condition_A_20261201T165537Z/`<br>`.../_20261201T165138Z/`<br>`.../_20261201T163551Z/`<br>`.../_20261201T164307Z/` | `..._20261201T161854Z/` (RMSE 1.049mm) |

## Summary of shortfalls (no padding applied anywhere)

- **U-shape**: 0/3 controllers exist under the current taxonomy — entire shape is a gap, not filled.
- **Vessel reps**: all 12 vessel cells (3 vessels x 4 controllers) are now uniformly **n=4**. Two of them (`Vessel(original) contact-B`, `Vessel-NEW4-nodipole no-contact-A`) are at n=4 because that's the true, exhaustively-confirmed count on disk; the other 10 were deliberately trimmed from 5 down to 4 by dropping each cell's single worst-RMSE rep, purely to match those two.
- Every free-space cell above still has its full target rep count of 3.
