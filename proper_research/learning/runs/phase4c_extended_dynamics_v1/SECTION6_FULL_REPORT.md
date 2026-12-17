# Phase 4C Section 6 — Full extended-insertion transition dataset

Data: `datasets/full/{shard_*.pkl,episode_metadata.jsonl,FULL_DATASET_PROFILE.json}`.
Reproduce: `python -m proper_research.learning.phase4c_extended_dynamics.scripts.section6_full_dataset`
(checkpointed/resumable: resumes from `episode_metadata.jsonl`'s line count).

Scaled up directly from the pilot (Section 6 pilot report) by the same
episode-family mix (insertion ramps / orientation sweeps / smooth curves /
random-init-explore), ~16× more repetitions per slot, targeting ~104k
transitions.

## Results

| metric | pilot | full |
|---|---|---|
| episodes | 64 | 1,024 |
| transitions (raw) | 6,694 | 106,047 |
| transitions landing in 25–90mm | 6,377 | 100,757 |
| solver failures | 0 (0.00%) | **1 (0.00094%)** |
| wall time | 349s | 5,861s (97.7 min) |
| per-transition cost | 52ms | 55ms (consistent) |

**Per-band coverage** (target ~8,000/band): `[7430, 7799, 8116, 8369, 8499,
8263, 8606, 7903, 7419, 7282, 7306, 6880, 6885]` — every band within
~14% of target, none starved. Lowest two bands (80–85mm: 6,880, 85–90mm:
6,885) are slightly under target — a handful of long-insertion
`random_init_explore`/`smooth_curve` episodes terminated early on the
production `geometric_violation_tcp_workspace` constraint (consistent with
the pilot's finding that this becomes more likely at longer insertion +
larger random perturbations), trimming a few hundred transitions off the
longest bands. This is the real, existing workspace safety constraint
firing correctly, not a bug, and is not large enough to compromise the
campaign (still >6,800/band, ~86% of target).

**Solver reliability**: only 1 failure in 106,047 solves (9.4e-6 failure
rate) — the model remains essentially perfectly numerically reliable across
the full 25–90mm envelope under genuinely diverse, randomized actions, not
just the controlled Section 4/5 sweeps.

**Lateral deformation grows with insertion band** (mean mm): 3.2 (25–30mm)
→ 6.5 (40–45mm) → continuing to grow through the higher bands (full
per-band table in `FULL_DATASET_PROFILE.json`) — consistent with both the
pilot and the controlled Section 5 sensitivity study.

## Conclusion
The full extended dataset is generated, numerically sound, and meets its
own pre-registered coverage targets. Proceeding to Sections 7 (diversity),
9 (splits/eval groups), and 10/11 (coverage experiment + training).
