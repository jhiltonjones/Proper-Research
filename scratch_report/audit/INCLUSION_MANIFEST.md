# Inclusion / configuration manifest (Sections 4-6 + timing audit)

All runs found on disk in the relevant `close_loop_logs/` directories were included in the per-run CSVs; none were dropped for performance reasons. Exclusions below are for genuinely non-comparable data (corrupted/empty logs, externally interrupted runs), each documented individually, not for "poor" results.

## Included run groups (52 total, 14,432 ticks — see `csv/section_timing_per_run.csv` for the full per-run list)
- `condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_*` (rectangle-A, MPC)
- `condition_C_inv7_virtual_hold_rect13x19p5_L035mm_2026-11-24_*` (rectangle-C, INV-7) — all 3 on disk, all OK
- `condition_C_inv7_virtual_hold_flower_2026-11-24_*` (flower-C) — all 3 on disk, all OK
- `condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_*` (zigzag-C) — 4 on disk
- `vessel_contact_condition_A/*`, `vessel_nocontact_condition_A/*`
- `vessel_contact_condition_C/*` (9 on disk), `vessel_nocontact_condition_C/*` (2 on disk), `vessel_contact_dipole_condition_C/*` (5 on disk)

## Documented exclusions
| Run | Reason | Disposition |
|---|---|---|
| `condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T125918Z` | `path_follow.jsonl` has 0 rows — externally interrupted before any tick logged | Excluded from zigzag-C stats; kept listed, not deleted, and explicitly distinguished from a verified controller failure |
| `vessel_nocontact_condition_C_20261124T212841Z` | Empty/corrupted `path_follow.jsonl` | Excluded from vessel-nocontact-C stats; distinguished from the one genuine `independent_magnet_z_violated` failure in the same family |
| `vessel_contact_condition_C_20261124T213735Z` | The sole success (1 of 9) in vessel-contact-C. Per the user's standing instruction from the prior report (not re-litigated here), excluded from vessel-contact-C aggregate statistics. A fresh `summary.json` field-by-field diff against its 8 siblings in this audit found **no differing configuration field** (confirmed again in this pass); the originally-stated "different TCP workspace bound" reason remains **not independently verifiable** from logged data (INV-7 never writes `controller_metadata.json`). Excluded per standing instruction, limitation restated. | Excluded, with limitation stated |

## Plan/schedule identity used for the Section 5/6 comparisons (verified by direct inspection of `controller_metadata.json` argv and `time_parameterized_configuration_path.npz`, not assumed)

| Comparison | Plan A | Plan B | Identical? |
|---|---|---|---|
| vessel-contact-A vs vessel-nocontact-A | `vessel_NEW_2026-11-24_contact_checkpointed_trunc540` (540 samples, 24.5-96.1mm) | `vessel_NEW_2026-11-24_nocontact_checkpointed_trunc_matched103` (450 samples, 24.5-85.1mm) | **No** — same reference start point (identical to 5dp) and near-identical endpoint (~0.15mm), but independently solved, different sample count and max insertion |
| vessel-nocontact-A vs vessel-nocontact-dipole-A | `vessel_NEW_2026-11-24_nocontact_checkpointed_trunc_matched103` (450 samples, max 85.1mm) | `vessel_NEW_2026-11-24_nocontact_dipole_checkpointed` (557 samples, max 99.9mm, `--dipole-alignment-weight 1.0` online also) | **No** — different offline plan entirely, different max insertion, different online objective, different trajectory endpoint (~18mm apart) |

This manifest should be read alongside `JACOBIAN_SCHEDULING_COMPARISON_REPORT_REVISED_SECTIONS_4-6_PLUS_TIMING.md`, which is the primary deliverable.
