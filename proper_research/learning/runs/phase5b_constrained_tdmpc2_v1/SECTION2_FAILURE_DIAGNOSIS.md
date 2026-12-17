# Phase 5B Section 2 — Diagnosis of Every Phase 5A Failure

Code: `phase5b_constrained_tdmpc2/scripts/section2_diagnose_phase5a_failures.py`
(reuses Phase 5A's own, unmodified `FullTDMPC2Baseline`/`MPPIPlanner`/
`world_model_pilot.pt` checkpoint — nothing about Phase 5A's behavior
was changed for this diagnosis). Full per-tick log:
`section2_full_diagnostic_log.json`. Plot: `section2_final20ticks_diagnosis.png`.

## 2.1 A methodological gap found before the root-cause analysis even started

Ran 5 episodes with different `seed` values (2000-2004). **All five
produced bit-identical results**: 45 ticks, `geometric_violation_tcp_workspace`,
final `path_fraction_complete=0.208`, every single logged quantity
identical tick-for-tick. Investigated rather than assumed: `GuidewireTrackingEnv`'s
default dynamics family is `ENVIRONMENT_A_NOMINAL`, whose every
randomization range and noise std is exactly zero (Phase 4A's own
`dynamics_randomization.py`), and the reference plan (`plan_dir=None`)
is the same fixed rectangle every time — so the environment itself is
fully deterministic regardless of `seed`. The planner's own stochastic
sampling (`torch.randn` calls inside `MPPIPlanner.plan`) is never
reseeded per-episode or tied to the env's seed, so with a fully
deterministic environment the exact same sequence of "random" draws
from the one shared, never-reset `torch` RNG produces the exact same
actions every time. **Conclusion: Phase 5A's "3-episode" and this
diagnosis's "5-episode" evaluations were, in fact, the same single
episode repeated — not independent evaluations at all.** This directly
explains and validates the directive's Section 11 instruction to use
"genuinely distinct initial conditions... rather than repeated
deterministic copies of a single episode," and is addressed by Section 8
(curriculum with genuinely varied initial insertion depths/targets) and
Section 11 (expanded comparison) below, not by re-running more "seeds"
of the same deterministic setup.

## 2.2 Root cause of the termination — established by direct evidence, not assumed

Every episode ends with `termination_reason=geometric_violation_tcp_workspace`
at tick 45. The per-tick log and the figure show:

- **The TCP-workspace margin declines steadily and predictably for the
  last ~30 ticks** (peaking at +0.255m around tick 12, down to +0.002m
  at the final tick) — not a sudden event, a slow, trackable drift.
- **The planner's own "independent feasibility check" reports
  `independent_feasibility_passed=True, feasibility_reason='ok'` on
  every single one of these ticks, including the very last one right
  before the violation.** It had zero chance of catching this: Phase 5A's
  own Section 13.2 explicitly, honestly disclosed that this check omits
  `tcp_workspace_margin_m` entirely (it needs the magnet position in the
  robot frame, which the check's only inputs — the flat observation's
  `q`/`L` — don't carry; wiring that up was scoped out of Phase 5A).
  **This diagnosis confirms that disclosed gap is not a cosmetic
  omission — it is the exact mechanism of every evaluated failure.**
- **The joint/insertion-box margin and the (pre-clip) velocity margin
  both stay comfortably positive throughout** (joint margin ~0.077-0.079m
  the whole time, velocity margin always >0) — neither is close to
  binding. **Requested and accepted actions are identical at every
  tick** (`all(requested == accepted) == True`) — the velocity clip never
  once engaged, so actuator-integration/clipping is not implicated.
- **The pending delayed-command queue (`len(acc.c_hist)`) simply grows
  by one per tick, as designed** (it is a running history buffer, not a
  fixed-size delay queue — the actual 2-sample delay is applied by
  `q_phys()` looking back a fixed 2 entries, confirmed by code read) —
  no anomaly in the delay pipeline itself.
- The policy's joint-velocity commands are consistently near the
  ±0.1 rad/s actuator limit in magnitude from the very first tick,
  varying mostly in sign/direction — consistent with Phase 5A's own
  finding (Section 12) of an undertrained, somewhat erratic policy, but
  this alone is not what crosses the constraint: it is the *sustained,
  one-directional component* of that motion (visible in the magnet's
  steadily drifting XY path, right panel of the figure) that walks the
  magnet out of its workspace box over ~30 ticks.

**Verdict, against the directive's candidate list**: this is squarely
**"missing planner-level geometric constraints,"** not a delay-pipeline
bug, not a coordinate-frame bug, not an actuator-integration bug, not an
incompatible constraint definition, not a learned-model prediction
error, and not an already-unrecoverable state (the drift was slow and,
in principle, correctable far earlier had anything been watching for
it). This is addressed directly in Section 4 (full-horizon,
multi-constraint planner feasibility checking).

## 2.3 Honest scope note

Because all 5 "episodes" are the same deterministic trajectory, this
diagnosis establishes the failure mode for **this one scenario**
precisely, but does not by itself establish that every possible
scenario fails the same way or at the same tick — that broader claim is
addressed by Section 11's expanded comparison using genuinely distinct
conditions, built after Section 8's curriculum work provides a
principled way to vary initial insertion depth and target.
