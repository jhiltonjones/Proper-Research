# Phase 4C Section 6 — Pilot extended-insertion dataset

Data: `datasets/pilot/{episodes.pkl,episode_metadata.jsonl,PILOT_PROFILE.json}`.
Reproduce: `python -m proper_research.learning.phase4c_extended_dynamics.scripts.section6_pilot_dataset`.

64 episodes (12 wide insertion-ramps for boundary-crossing coverage, 26
orientation-sweeps, 13 smooth multi-joint curves, 13 random-init-explore —
2/1/1 per 5mm band for the latter three families), all using
`Phase4AWorldModelEnv`/`Phase4ATransition` unchanged, `ENVIRONMENT_A_NOMINAL`
dynamics, insertion set directly via `env._env.accumulator.L` (bypassing the
rectangle-A reference's own ~13–40mm schedule, since no existing reference
spans 25–90mm). Every transition binned by **pre-action** `privileged.
true_insertion_m` (never by an episode's nominal target).

## Results

| metric | value |
|---|---|
| transitions generated | 6,694 |
| transitions landing in-envelope (25–90mm) | 6,377 |
| solver failures | **0 (0.00%)** |
| wall time | 349.0s (52.1ms/transition) |
| pickle storage | 12.0 MB |
| **projected full campaign (104k transitions)** | **~187 MB, ~90 minutes** |

**Band coverage** (target ≥400/band for the pilot): `[448, 534, 557, 548,
552, 449, 402, 525, 466, 467, 511, 463, 455]` — **every one of the 13 bands
met the ≥400 target**, tightest at 55–60mm (402).

**Lateral tip deformation by band** (mean mm, from the full randomized
action mix, not the controlled Section 5 sweep): grows from ~3.3mm (25–30mm)
to ~7.3mm (40–50mm) to ~15–17.5mm (75–90mm) — consistent with Section 5's
controlled finding that bending grows with insertion, now also confirmed
under genuinely diverse/randomized actions, not just the matched-standoff
design.

**4 of 64 episodes terminated early** on `geometric_violation_tcp_workspace`
(the existing production robot-workspace box constraint, unchanged) — all 4
at mid-to-long insertion (52.5–72.5mm) combined with `smooth_curve` or
`random_init_explore` actions. This is the real, existing safety constraint
correctly firing, not a bug; it is a genuine signal that **larger joint
perturbations become more likely to be geometrically infeasible at longer
insertion** (the magnet's reachable envelope and the beam's longer reach
interact). Flagged for the full campaign: no amplitude change is made here
(no retuning of real workspace limits), but this is useful context for
Section 7's diversity work.

## Decision: proceed to full campaign

All of this phase's own pre-registered pilot gates pass: zero solver
failures, every band met its coverage target, projected storage/wall-time
for the full ~104k-transition campaign are modest (~187MB, ~90min) and
affordable within this session. **Proceeding to the full campaign per
Section 6's instruction.**
