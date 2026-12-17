# Phase 5B Section 8 -- Physically Meaningful Skill-Based Curriculum

## 8.1 What was replaced

Phase 5A's curriculum (`phase5a_tdmpc2/models/curriculum.py`) advanced
through 4 stages primarily by rolling **episode survival against a time
limit** -- a policy that simply stayed alive long enough would advance,
regardless of whether it was tracking anything. This directly
contradicts the directive: *"Do not promote solely because an episode
survives its time limit."*

Phase 5B's curriculum (`phase5b_constrained_tdmpc2/models/curriculum.py`)
replaces this with 7 stages (A-G), each a genuinely different **task**
(different reference geometry, insertion range, or dynamics family --
never just a longer clock), with promotion requiring **both**:
1. A rolling constraint-compliant completion rate >= a fixed per-stage
   threshold, and
2. A mean tracking error (mm), computed only over the completed
   episodes in that rolling window, <= a fixed per-stage threshold.

Both thresholds are fixed in `STAGES` before any training runs, per the
directive's "Keep stage thresholds fixed before evaluating the trained
policy."

## 8.2 The 7 stages

| Stage | Task | Completion threshold | Tracking threshold (mm) | Budget |
|---|---|---|---|---|
| A: point reaching | Fixed insertion, single frozen lateral target (+/- bending) | 0.70 | 10.0 | 600 |
| B: sequential targets | 3 chained real targets, switching every 40 ticks | 0.60 | 14.0 | 800 |
| C: insertion + steering | Full rectangle reference from its own start | 0.55 | 14.0 | 1000 |
| D: smooth moving reference | Rectangle reference's early smooth segment only | 0.65 | 8.0 | 800 |
| E: corners/reversals/curvature | Full rectangle reference (corners, reversals) | 0.50 | 15.0 | 1200 |
| F: extended insertion range | Rectangle reference, randomized start insertion (sim-only, 25-90mm regime) | 0.50 | 15.0 | 1200 |
| G: mechanical variability | Rectangle reference + episode/within-episode dynamics randomization | 0.40 | 18.0 | 1500 |

Thresholds loosen for harder stages (more motion, more variability) --
this is a disclosed design choice, not evidence of achieved performance;
no training has been run against this curriculum yet (training is
Section 9, still pending).

## 8.3 Reference-geometry sourcing (disclosed scope decision)

The directive asks for "independently verified reachable Cartesian
targets" without the policy ever seeing the generating joint
trajectory. Two mechanisms are used, both avoiding any fabricated or
merely-assumed-feasible trajectory:

- **Stages A/B** (`envs/synthetic_reference.py`): targets are REAL,
  already-solved `true_tip_rel_base_m` values pulled directly from the
  existing Phase 4C dataset (`sample_target_pool`), filtered for
  genuine lateral deflection (>= 5mm by default) in both directions.
  Verified: scanning the full 106,047-transition dataset finds lateral
  deflections up to 72.9mm (p99 = 44.8mm), confirming both strongly
  positive- and negative-signed examples exist in quantity. A small,
  in-memory `ConfigurationReference` is constructed directly
  (`build_point_target_reference`, `build_sequential_target_reference`)
  holding `desired_position_m` at the real target the whole episode (or
  switching between several, for Stage B); the episode's starting joint
  state is a separate, also-real, early tick from the SAME source
  episode (not the target tick's own configuration -- that is never
  exposed to the policy, only the resulting Cartesian position is).
- **Stages C-G**: reuse the ONE existing, already-validated rectangle
  reference plan (`DEFAULT_PLAN_DIR`), which already contains genuine
  axial insertion, lateral steering, corners and reversals -- varied by
  `start_index` (a different starting row of the SAME validated
  reference, giving a different, already-reachable starting insertion
  depth, confirmed working below) and by dynamics-randomization family
  (`ENVIRONMENT_B_EPISODE_LEVEL` / `ENVIRONMENT_C_WITHIN_EPISODE`,
  confirmed pre-existing from Phase 5A, reused unmodified for Stage G).

Building 6 entirely new nonlinear-solver-produced plan files (the
file-backed `plan_dir`/Jacobian-schedule pipeline the analytical-MPC
baseline needs) was considered and explicitly NOT done -- that is a
substantial separate undertaking disclosed here as out of this
section's bounded scope. No stage's reference geometry is fabricated or
unverified; every Cartesian target used anywhere in the curriculum
traces back to either a real nonlinear-solver-validated plan or a real
dataset-recorded solve.

## 8.4 Varied starting insertion depth -- a required environment change

The directive requires: *"Initialize episodes at different feasible
insertion lengths, including short, intermediate and long insertion
conditions."* Confirmed by direct inspection that `FreeSpaceMPCEnv.reset()`
previously had **no such parameter** -- it always set
`q0, L0 = self.reference.state[0, :6], self.reference.state[0, 6]`,
i.e. always the reference's own fixed first row.

Fixed (an authorized, learning-specific environment modification) by
adding `start_index: int = 0` to `FreeSpaceMPCEnv.__init__`, threaded
through `Phase4AWorldModelEnv` and `GuidewireTrackingEnv`. `reset()`
and `_measure_and_observe()`'s `control_index` computation were updated
to offset by `start_index` consistently, so preview/desired-position
lookups and the truncation condition (`control_index >= sample_count-1`)
remain internally consistent. Default behavior (`start_index=0`) is
byte-for-byte unchanged -- confirmed by all 31 pre-existing Phase 5A
tests still passing after this change.

Verified directly:
```
start_index=0:  max_steps=212, starting insertion = 0.025 m
start_index=50: max_steps=162, starting insertion = 0.0328 m
```
confirming genuinely different, already-reference-verified starting
insertion depths are obtained for free from the one validated plan,
with no new plan files required. Stage F uses this mechanism with a
randomized `start_index in [0, 150)` per episode.

## 8.5 `reference_override` -- a required environment change

To support Stages A/B's in-memory references, `FreeSpaceMPCEnv.__init__`
gained a `reference_override` parameter (bypassing on-disk `plan_dir`
loading entirely). When set, `self.schedule`/`self.analytical` are left
`None` -- confirmed by reading `env.py` that `self.analytical` is used
only by the analytical-MPC baseline's own prediction methods
(`analytical_default_action`, `predict_for_candidate`) and by
`reset()`/`restore_state()`'s warm-start reset call, never by
`GuidewireTrackingEnv`'s own step/reward/observation path. Both
`self.analytical.reset()` call sites were guarded with
`if self.analytical is not None:` accordingly; the analytical-baseline
methods themselves are simply not callable on a `reference_override`
env (not needed by the curriculum, which trains the RL policy only).

## 8.6 Promotion logic -- tests

`tests/test_curriculum.py` (6 tests, all passing):
- All 7 stages defined with both a completion-rate and a tracking
  threshold.
- Good completion rate + bad tracking does **not** promote (isolates
  that tracking accuracy is actually enforced, not just nominally
  present).
- Good tracking + bad completion rate does **not** promote (isolates
  the converse).
- Both criteria met **does** promote, advances `stage_idx`, and
  records `highest_stage_mastered`.
- Exhausting the episode budget without meeting both criteria sets
  `stalled=True` and leaves `stage_idx` at 0 -- confirming the
  directive's "do not automatically advance a failed policy when a
  stage budget is exhausted" -- and further `record_episode` calls
  after stalling are inert (don't silently keep incrementing).
- `make_env_for_episode` successfully constructs and steps a real env
  for every one of the 7 stages.
- Stage A's target pool genuinely contains both `positive` and
  `negative` lateral-sign examples (not just one side).

## 8.7 Scope note

This section delivers the curriculum **infrastructure**: 7 stage
definitions with real task differences, dual promotion criteria,
varied starting insertion, and a tested no-silent-auto-advance
guarantee. It does **not** itself run any training -- "highest stage
genuinely mastered" is a property that will only have a real value
after Section 9's training campaign is executed against this
curriculum. No claim of mastery is made here.
