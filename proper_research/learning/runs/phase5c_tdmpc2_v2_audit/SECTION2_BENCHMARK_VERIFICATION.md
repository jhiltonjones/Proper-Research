# Phase 5C audit, Section 2 — A trustworthy `fixed_target_regulation` benchmark

Script: `phase5c_tdmpc2_v2_audit/scripts/section2_benchmark_verification.py`.
Results: `runs/phase5c_tdmpc2_v2_audit/section2_benchmark_verification.json`
(full per-tick log included). Reuses `build_benchmark_tasks()` and
`AnalyticalLinearizedMPCBaseline` unmodified.

## 2.1 Independent reproduction of the original 1.55mm result

Re-run from scratch (not re-read from the original Phase 5C JSON), with
a fresh environment, fresh teacher instance, and full per-tick logging:

- **Final tracking error: 1.5512995387597643mm** — matches the original
  Section 3.3 number bit-for-bit (`matches_original_section3_1p55mm_final_error: true`).
- **Mean tracking error: 5.743454743800395mm** — also matches bit-for-bit.
- 29 ticks run, `truncated=True`, `terminated=False`.

This is an exact reproduction, not an approximate one — the teacher's
own candidate perturbations use a seeded RNG (`seed=0`, default), so
determinism was expected; getting the identical float is nonetheless a
genuine independent confirmation that nothing about the original
number depended on some since-changed code path.

## 2.2 Explicit verification of every input, logged before interpreting the result

| Quantity | Value |
|---|---|
| Outer control period | 0.1s (10Hz) |
| Delay samples (joint command lag) | 2 |
| Episode length | 30 ticks = 3.0s simulated; 29 reward-bearing ticks |
| Frame convention | All positions are `*_rel_base_m` — Cartesian position relative to the beam base, in the robot base frame, confirmed consistent end-to-end from `observation_types.py`'s own field naming |
| Initial joint/insertion state (`q_phys`, `L`) | `[-0.8533, -1.8744, -1.7319, -1.1345, 1.5626, -2.0535]` rad, `L=0.0475m` |
| Initial tip position (base frame) | `(-47.49, -0.59, 0.27)mm` |
| Target (`desired_tip_rel_base_m`, base frame) | `(-46.58, -1.93, -14.47)mm` — matches Section 3's advertised `≈(-46.6, -1.9, -14.5)mm` |
| Reference preview | Present (flat — this is the fixed-target task, not a moving one) |
| Action space (6 joint vel. + insertion rate) | `±0.1 rad/s` (joints), `±0.002 m/s` (insertion) |
| Initial command-queue / delay-accumulator history length | 1 (freshly reset) |

Nothing here was previously logged this explicitly in the original
Phase 5C Section 3 write-up or script — it reported the outcome but not
these inputs. All match what the rest of Phase 5A/5B/5C assumed
throughout (no surprise found).

## 2.3 Teacher implementation, identified precisely

**The "teacher" (`AnalyticalLinearizedMPCBaseline`) is a separate,
privileged analytical baseline built for this research codebase — it
is NOT the deployed delay-aware constrained QP controller**
(`proper_research/controllers/mpc_delay_aware/delay_aware_mpc.py`).
Confirmed two ways: (1) an executable check that
`phase5a_tdmpc2/models/baselines.py` never imports anything from
`proper_research.controllers.mpc_delay_aware` (`imports_deployed_qp_controller: false`);
(2) direct reading of both implementations.

What it actually is, documented precisely (not assumed from its name):

- **Candidate population**: exactly **8 discrete candidate action
  sequences** per decision (`build_candidate_set` in
  `phase3a_sim/candidates.py`): `hold` (repeat last action), `mpc`
  (identical to `hold` in this baseline's usage — `act()` passes
  `mpc_sequence=hold_seq`, so this is not a separate optimized
  trajectory), `zero`, three small random perturbations around `hold`
  (`perturb_0/1/2`), and two fixed single-wrist-joint reorientation
  alternatives. This is a **small, enumerated candidate search**, not a
  continuous quadratic program and not a receding-horizon trajectory
  optimizer.
- **Horizon**: 5 (as actually configured in Section 5's and this
  section's usage; the class default is 8).
- **Reference handling**: scores each candidate's predicted tip
  trajectory against `task.reference_preview_rel_base_m` (falling back
  to the single `desired_tip_rel_base_m` repeated if no preview exists)
  via sum-of-squared-error (`_tracking_cost`).
- **Prediction model**: a **fresh local-Jacobian linearization**
  (`linearize()`, the same one Phase 4's Model A used) computed once
  per decision about the CURRENT real state — re-derived from the real
  plant every tick, not a fixed offline schedule, and not a learned
  model.
- **Constraint handling**: each candidate's resulting trajectory is
  checked for feasibility via `_candidate_tip_rollout`'s margin check
  (joint/insertion box + TCP workspace margins via real forward
  kinematics); infeasible candidates are dropped from consideration; if
  every candidate is infeasible, it falls back to zero action. This is
  a simpler, candidate-level feasibility screen — not the same
  multi-stage, delay-aware `FullHorizonConstraintChecker` machinery the
  RL planner uses, and not the deployed controller's OSQP-based
  box/rate-constrained QP.
- **Model access**: privileged — it reaches directly into the
  environment's real `plant` and `accumulator` objects (legitimate for
  an evaluation baseline, explicitly disclosed as such in the source's
  own docstrings; never available to the RL agent).

**Contrast with the actually-deployed controller**
(`delay_aware_mpc.py`, confirmed by direct reading): a `BeamOutputTrackingMPC`
subclass with an OSQP interior-point QP solve, explicit disturbance
estimation (`d_k`) separating measured state from the condensed
delay-aware prediction, box and rate (Δu) constraints handled in the
QP itself, and a documented 2-sample command delay model distinguishing
`q_phys` (lags by `delay_samples=2`) from `q_cmd` (`delay_samples=0`).
This is a materially different, more complete controller than the
8-candidate discrete search above. Phase 5C's "teacher" results should
be read as **a privileged analytical-baseline result**, not as a
demonstration of what the actually-deployed hardware controller would
achieve on this task — the deployed controller was never run on any
Phase 5C benchmark task in this phase or the original.

## 2.4 Explicit success criteria, defined before evaluating any learned controller

No tolerance, dwell, or pass/fail criterion existed anywhere in the
original Phase 5C for `fixed_target_regulation`. Three are defined here,
each reported separately, with their basis stated:

1. **Constraint survival**: episode truncates (reaches the 30-tick
   limit) rather than terminating early from a violation. *(Binary,
   already meaningfully measured throughout Phase 5C — not new.)*
2. **Task success, Stage-A precedent**: mean tracking error over the
   full episode ≤ **10.0mm** — reusing, not inventing, Phase 5B's own
   already-established curriculum threshold for its Stage A
   (`phase5b_constrained_tdmpc2/models/curriculum.py`,
   `tracking_threshold_mm=10.0`).
3. **Dwell/settling, newly defined for this audit**: mean tracking
   error over the **final 5 ticks** ≤ **5.0mm** — half of criterion 2's
   threshold, a stated, round-number choice meant to capture "did the
   controller actually arrive near the target and stay there," which a
   whole-episode mean alone cannot distinguish from "it was near the
   target throughout but drifted away at the end" or vice versa. No
   prior dwell criterion existed in this codebase; this one is
   disclosed as newly introduced, not retroactively applied to earlier
   sections' numbers.

**Result for the teacher on `fixed_target_regulation`: passes all
three** (survival: yes; mean error 5.74mm ≤ 10.0mm; dwell mean error
1.58mm ≤ 5.0mm). This is the first point in Phase 5C where
"`fixed_target_regulation` is successfully executed," not merely
"survived," is established against a stated, non-arbitrary criterion.

## 2.5 The 3 moving tasks remain unverified under this criterion (per §1's correction)

Per the audit correction already appended to the original
`SECTION3_COMPETENCY_BENCHMARK.md` (§3.5), `straight_insertion_tracking`,
`single_direction_lateral_bending`, and `smooth_combined_insertion_and_bending`
are **not** re-evaluated or re-targeted here — their existing numbers
and definitions are retained unchanged, per the audit directive. Their
reachability under an explicit tolerance/dwell criterion analogous to
§2.4 remains unverified: applying criterion 2 (≤10mm mean) to their
existing teacher numbers from Section 3.3 would FAIL all three
(8.23mm passes 2 but their final-tick/dwell behavior was never checked
against criterion 3, and two of the three show final error exceeding
the task's own commanded displacement — see §3.5). No new targets or
timings were introduced for these tasks in this audit.

## 2.6 Reproduction command

```
PYTHONPATH=. python3 proper_research/learning/phase5c_tdmpc2_v2_audit/scripts/section2_benchmark_verification.py
```
