# Phase 5D revision — repeatable snapshot and uniform comparator constraints

Script: `phase5d_structured_prediction/scripts/section_repeatable_snapshot.py`
Module: `phase5d_structured_prediction/models/feasibility_wrapper.py`
Data: `runs/phase5d_structured_prediction/fixed_target_case_verified_snapshot.pkl`

## Why this was needed

Section 7 found that replaying an episode id under a declared RNG seed did not reliably
reproduce the same physical starting condition across separate process runs — something in the
plant/env/solver pipeline is not fully determined by the declared RNG alone. Relying on
"seed + override recipe" to *reconstruct* a verified case was therefore unsound. The fix is not
to debug that nondeterminism (out of scope here) but to stop depending on reconstruction
entirely: save the actual, complete, already-verified state once, and restore it directly.

## What is saved

`GuidewireTrackingEnv.save_state()` on the previously-verified `fixed_target_regulation` case
(seed=0, no override — the same base case Phase 5C's Section 3 controller comparison and this
project's benchmark tasks use), pickled to disk. This is not merely an RNG seed: it includes
the full env state (`_env.get_state()`: the delay queue `c_hist`/`L`, `previous_input`,
`step_count`), the reward history (`tracking_err_sum`, `tracking_err_count`,
`prev_insertion_m`, `prev_action`), and the task (`last_task`, `prev_task`, `last_obs`,
`last_priv`).

## Repeatability verification

Restoring the saved snapshot and running the same fixed, nontrivial (non-zero) 20-action
sequence twice gives **bit-identical** results (`max_reward_diff=0.0`, `max_tip_diff_mm=0.0`,
`n_ticks` identical). Verified **across two entirely separate process invocations** (not just
twice within one run) — directly testing the exact failure mode Section 7 found, this time
passing exactly.

## Uniform constraints for every comparator

`feasibility_gated_action()` wraps any raw controller's proposed action in the same
independent-checker re-verification and zero-hold fallback every planner in this project
already applies internally. Verified directly against the known case: the un-wrapped
analytical teacher's tick-0 proposal (`[0.040, 0.023, 0.008, -0.009, 0.044, 0.059, -0.0003]`)
is correctly caught (`rejection_reason: acceleration`) and replaced with a verified zero
action. Every comparator in the re-run matched-horizon experiments (#209) uses this wrapper,
so no controller is permitted to act unchecked while others are held to feasibility.

## Task status

Done. Used as the common foundation for the matched-horizon re-run (#209).
