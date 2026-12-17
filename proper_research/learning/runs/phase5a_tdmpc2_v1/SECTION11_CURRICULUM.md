# Phase 5A Section 11 — Progressive Training Curriculum

Code: `phase5a_tdmpc2/models/curriculum.py` (`STAGES`, `CurriculumState`).
Tests: `tests/test_curriculum.py`, 4/4 pass. Verified end-to-end against
the real environment (all 4 stages reset/step without error, Stage A's
truncation and B/C/D's dynamics families all confirmed to take effect).

## 11.1 A small, disclosed plumbing addition — not a simulator change

Running a short-horizon Stage A required an episode-length override that
did not exist yet: `FreeSpaceMPCEnv` already accepted `max_steps`, but
neither `Phase4AWorldModelEnv` nor `GuidewireTrackingEnv` forwarded it.
Added a `max_steps: int | None = None` passthrough parameter to both
(`world_model_env.py`, `guidewire_env.py`) — default `None` preserves
every existing caller's behavior exactly (confirmed: full 14/14 existing
tests still pass after the change). This is wiring an existing,
already-present constructor argument through two wrapper layers, not new
simulator physics or a reimplementation of anything.

## 11.2 The four stages

| Stage | Dynamics family | Episode length | Advance threshold | Window | Hard cap |
|---|---|---|---|---|---|
| A — nominal, short | `ENVIRONMENT_A_NOMINAL` (zero randomization) | 40 steps | 70% completion | 20 ep | 800 ep |
| B — nominal, full | `ENVIRONMENT_A_NOMINAL` | full (212 steps, this reference) | 60% | 20 ep | 1500 ep |
| C — episode-level randomization | `ENVIRONMENT_B_EPISODE_LEVEL` (±30% stiffness/coupling, etc.) | full | 50% | 25 ep | 2000 ep |
| D — within-episode shift | `ENVIRONMENT_C_WITHIN_EPISODE` (step change mid-episode) | full | 40% | 25 ep | 2500 ep |

All three dynamics families are reused unchanged from Phase 4A
(`dynamics_randomization.py`) — no new randomization ranges were
invented for this curriculum; Stage D reuses exactly the "mechanical
adaptation" scenario Phase 4D studied (Section 8: no model there showed
genuine adaptation), so it is also, deliberately, a direct test of
whether an RL agent does any better than the supervised approaches did.

## 11.3 Advancement rule

A stage advances when its *own* rolling window of the last `window`
episodes' completion rate (truncated without a geometric violation)
clears `advance_threshold`, **or** when `max_episodes_per_stage` is hit
regardless of performance — the hard cap exists specifically so a stuck
stage cannot silently consume the whole bounded training budget
(Section 12's explicit ≤50k-step ceiling). Thresholds decrease stage to
stage (70%→40%) since later stages are strictly harder by construction
(more randomization, same or looser length) — demanding the same 70%
bar in Stage D would likely never be met and isn't a meaningful standard
there.

## 11.4 Disclosed limitations

- Thresholds/windows/caps are first-pass, reasoned choices, not tuned
  against an actual training run — Section 12's pilot may show they
  need adjusting (e.g. if Stage A's 70% bar is trivially met in a
  handful of episodes, or never met in the cap and the agent is always
  pushed on by the hard cap instead of the performance criterion).
- "Completion" here means *survived to truncation without a geometric
  violation*, not *tracked accurately* — a deliberate, simple first
  criterion; Section 12/15 will also report tracking-accuracy metrics
  directly, not only this coarse pass/fail signal.
