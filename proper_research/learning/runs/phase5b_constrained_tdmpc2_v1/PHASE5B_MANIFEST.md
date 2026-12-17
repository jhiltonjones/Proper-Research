# PHASE5B_MANIFEST.md

Phase 5B — Constrained TD-MPC2 predictive control, reward correction and
extended reinforcement learning training. Simulation only, free-space
magnetic guidewire, contact disabled, no hardware execution, no changes to
production controllers/calibration. Repository: `/home/jack/Proper-Research`
(this machine: `/Users/jackhilton-jones/Proper-Research`), branch `rl_train`,
base commit `c3f85e9b02bfe550f5751df8604f15a396041e82` (2026-12-08). No
changes were committed during this work, per the directive's explicit
instruction ("Do not commit changes") — all 80 modified/untracked paths
shown by `git status --short` at the time of writing remain uncommitted in
the working tree.

## Implementation: `proper_research/learning/phase5b_constrained_tdmpc2/`

| File | Purpose | SHA-256 |
|---|---|---|
| `models/constrained_planner.py` | Section 4 constrained MPPI planner + §4.7's two post-hoc bug fixes (acceleration-aware candidate clipping, NaN-safe elite std) | `189a2e74a1defb4bee6c16d67c5dd1c8d7bae33f093cf1c46817142f127832e7` |
| `models/constraint_checker.py` | Section 4 full-horizon multi-constraint feasibility checker | `92830315a213a7f007050b395c9472007db52643c1f5357d8531d7e9daf8f3d8` |
| `models/curriculum.py` | Section 8 skill-based curriculum (Stages A–G) | `c7efc75cc7b34858c452230662e4faea7673e9f4b7c28ad2cd09deb75f29cab7` |
| `models/controllers.py` | Section 10/11/13 episode-level controller wrappers (`ConstrainedTDMPC2Controller`, `ScheduledAnalyticalMPCController`) | `2ea4cd494a38e6f10a19fa76f6a433d848d90de42a75c99a033465cdf3f3cd4b` |
| `envs/reward.py` | Section 5 corrected reward (`RewardConfigV2`) — disclosed NOT wired into the live Section 9 training env | `6c23513659f32cc0d702c81cf06cc529f8f0d14eaabd7cd49645a90bd063e76d` |
| `envs/synthetic_reference.py` | Section 8 in-memory reference construction from real Phase 4C targets, with the §8/§Section-9-bug-#2 base→robot frame fix | `60603de4df065b87822b19895b1e7fd2f2dab0de6bbe4cdf236d5e5f8b265b87` |
| `scripts/section9_train_campaign.py` | Section 9 training campaign driver (smoke/bounded/pilot/extend), with the §9.2 acceleration-clip fix | `7ae5086d25b1f8a7196a4fc6ea2c542773dac3a0fcbfc14ec451fdc0a14cf319` |
| `scripts/section{2,3,5,7,10,11,12,13,14}_*.py` | Per-section diagnostic/comparison/visualization drivers | see each script |
| `tests/test_*.py` | 42 regression tests across constrained planner, constraint checker, curriculum, pretrain sampling, reward, predictive reference tracking, synthetic reference, training action selection | all passing at time of writing |

### Shared files modified (outside `phase5b_constrained_tdmpc2/`, within the directive's authorized scope: "learning-specific environment, reward, planner, training and evaluation implementations")

| File | Change | SHA-256 |
|---|---|---|
| `phase3a_sim/env.py` | `reference_override`/`start_index` params on `FreeSpaceMPCEnv` (enables Section 8 synthetic references and Section 11 genuinely-distinct starting conditions) | `9f4d1813f646f4aa9991163090a8f15d513fcdd9b357ee34d209b9ced635dd8d` |
| `phase4a_world_model/envs/world_model_env.py` | Same params threaded through `Phase4AWorldModelEnv` | `09c22650f8253f2116f621f159944bed2c9b455854d093e62fb6921faf073c32` |
| `phase5a_tdmpc2/envs/guidewire_env.py` | Same params threaded through `GuidewireTrackingEnv` | `d88b5f3e3894beb2ac55883b29c04206f5e85cf9f1f25fd1f25715944fe29314` |

`phase5a_tdmpc2/models/planner.py` (the original, unconstrained `MPPIPlanner`) was deliberately left UNMODIFIED (SHA-256
`22892eb0824764f6733c3ed18abd939e4473244ae2648f612e521fc8d9a1077e`) — Section 2/3's reproduction of Phase 5A's original
behavior depends on it staying frozen; the two bugs found while building Section 10 were fixed only in the NEW
`ConstrainedMPPIPlanner` subclass, which does not touch the base class's own `plan()` method.

## Results and write-ups: `runs/phase5b_constrained_tdmpc2_v1/`

| Section | Write-up | Key artifacts |
|---|---|---|
| 2 | `SECTION2_FAILURE_DIAGNOSIS.md` | `section2_summary.json`, `section2_full_diagnostic_log.json`, `section2_final20ticks_diagnosis.png` |
| 3 | `SECTION3_CORRECTED_COMPARISON.md` (+ §3.9 addendum) | `section3_corrected_comparison.json` |
| 4 | `SECTION4_CONSTRAINED_PLANNER.md` (+ §4.7 addendum) | — |
| 5 | `SECTION5_REWARD_AUDIT.md` | `section5_reward_audit_output.txt` |
| 6 | `SECTION6_PREDICTIVE_REFERENCE_TRACKING.md` | — |
| 7 | `SECTION7_PRETRAINING_RECONCILIATION.md` | `section7_pretrain_log.json`, `world_model_pretrained.pt` |
| 8 | `SECTION8_CURRICULUM.md` | — |
| 9 | `SECTION9_TRAINING_CAMPAIGN.md` | 9 training logs, 9 checkpoints (`world_model_{smoke,bounded,pilot}_seed{0,1,2}_{scratch,pretrained}.pt`) |
| 10 | `SECTION10_HORIZON_COMPARISON.md` | `section10_horizon_comparison.json` |
| 11 | `SECTION11_CONTROLLER_COMPARISON.md` | `section11_controller_comparison.json` |
| 12 | `SECTION12_CANDIDATE_RANKING.md` | `section12_candidate_ranking.json` |
| 13 | `SECTION13_REALTIME_PERFORMANCE.md` | `section13_realtime_performance.json` |
| 14 | this file + `figures/` | 7 PNGs (learning curves, horizon comparison, prediction-error accumulation, controller comparison, candidate-ranking wins, timing breakdown, before/after termination rate) |
| 15 | `SECTION15_FINAL_RESEARCH_QUESTIONS.md` | — |

All raw per-run logs preserved under `logs/` (unbuffered, one file per run). All 16 checkpoints from Sections 7 and 9
preserved (none overwritten or deleted). All historical Phase 5A artifacts under `runs/phase5a_tdmpc2_v1/` left
untouched.

## Reproduction commands

```
# Section 2 — diagnosis of original Phase 5A failures
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section2_diagnose_phase5a_failures

# Section 3 — corrected performance comparison
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section3_corrected_comparison

# Section 5 — reward audit
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section5_reward_audit

# Section 7 — supervised world-model pretraining
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section7_pretrain_world_model

# Section 9 — training campaign (mode in {smoke, bounded, pilot, extend})
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section9_train_campaign \
    --mode pilot --seed 1 --pretrained-ckpt runs/phase5b_constrained_tdmpc2_v1/world_model_pretrained.pt \
    --out-dir runs/phase5b_constrained_tdmpc2_v1 --tag pilot_seed1_pretrained

# Section 10 — prediction horizon comparison
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section10_horizon_comparison

# Section 11 — 7-controller comparison
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section11_controller_comparison

# Section 12 — corrected candidate-ranking evaluation
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section12_candidate_ranking

# Section 13 — real-time performance (>=1000 decisions, separated timing)
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section13_realtime_performance

# Section 14 — regenerate all figures from existing JSON artifacts
python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section14_visualizations

# Full regression test suite
PYTHONPATH=. python -m pytest proper_research/learning/phase5b_constrained_tdmpc2/tests/ -q
```

All commands assume `PYTHONPATH` includes the repository root and are run from the repository root.

## Checkpoint used for Sections 10–13

`world_model_pilot_seed1_pretrained.pt` — selected per Section 9.10's own criterion (lowest last-20-episode tracking
error among the 6 pilot runs), with that section's explicit caveat preserved throughout this manifest and every
downstream section: this is a selection among noisy, not clearly superior, runs, not a claim of a fundamentally better
seed or initialization condition. Section 9.8's own finding — no consistent, seed-robust pretraining advantage — and
Section 11's finding — this checkpoint's constrained-planner controller does not reliably outperform random action
selection on held-out conditions — both qualify how this checkpoint should be read.

## Known, disclosed limitations carried into this manifest

- Section 3's and Section 10's early evaluations used `env.reset(seed=...)` under the mistaken assumption it varied
  starting conditions; it does not for this deterministic environment (see Section 3 §3.9 and Section 10 §10.1).
  Section 11 fixed this using genuine `start_index` variation; Section 12 fixed it with independently-sourced targets.
  Any reader comparing numbers across sections should note which evaluation design was in effect.
- Section 5's corrected reward (`RewardConfigV2`) was designed and unit-tested but never wired into the live Section 9
  training loop (disclosed limitation, `SECTION9_TRAINING_CAMPAIGN.md` §9.1) — Section 9's campaign trained under
  Phase 5A's original V1 reward.
- Section 9 did not extend to the full 50,000-transition budget (disclosed, reasoned decision given inconclusive 10k
  learning curves, `SECTION9_TRAINING_CAMPAIGN.md` §9.9).
- Section 13 did not further decompose the ~93.5ms gap between neural-inference-alone and the full planner into its
  own sub-components (candidate generation vs. per-iteration feasibility checking vs. final TCP re-verification).
- No contact modeling, catheter interaction, hardware execution, or further architecture search was performed, per the
  directive's explicit instruction to stop after this bounded campaign.
