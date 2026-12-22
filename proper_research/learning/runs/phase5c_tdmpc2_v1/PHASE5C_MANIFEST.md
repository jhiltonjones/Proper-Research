# Phase 5C Manifest — Establishing RL competency and identifying the hybrid MPC architecture

Simulation-only. No production-controller, catheter, hardware,
calibration, or constraint changes were made. No commits were created.
All Phase 5A/5B data, checkpoints, and write-ups were preserved
unmodified; Phase 5C added new files only (plus one additive,
default-preserving change to `GuidewireTrackingEnv`, see Section 2).

## File hashes (SHA256)

### Code

| File | SHA256 |
|---|---|
| `phase5c_tdmpc2/envs/benchmark_tasks.py` | `d00ec6e7fd27be772c30c7f25c6a9cc31fbb2ff434fd7a41650bf23edac10f7c` |
| `phase5c_tdmpc2/scripts/section2_reward_v2_wiring.py` | `49f0d6eebcc8ac0ea75b4e1d12a4e47948c46d906cf4417bf40dc15bad5bd25c` |
| `phase5c_tdmpc2/scripts/section3_verify_benchmark_feasibility.py` | `0eb26ff80f7fe3b535c48f756ff5da5a5eb340090f88e5fb15d8af915cc98c50` |
| `phase5c_tdmpc2/scripts/section4_single_task_training.py` | `a66dd8811fb22c935720335810da614e7e45db42e1498bfdac4b6a72b7dece40` |
| `phase5c_tdmpc2/scripts/section5_teacher_bc_comparison.py` | `36e5df47bf5ad80568235267180e53406118c990eab5fc6074258fb26cc1cc3a` |
| `phase5c_tdmpc2/scripts/section6_oracle_ranking.py` | `9f0f52e5520cbe2337c17320a73faae8987b4d32072d1458e434d37d56eaae92` |
| `phase5c_tdmpc2/scripts/section7_timing_decomposition.py` | `d632e725ef103dd3a3a4d383418ec326efaf3b6d863198e1ac7dfb34b62226a8` |
| `phase5c_tdmpc2/scripts/section8_generalization.py` | `0d3cabaf8b54c9b2fcc63a674b702c20609e0cd3c8eec47bbb008891c2938c30` |
| `phase5c_tdmpc2/tests/test_benchmark_tasks.py` | `10b5f4ab12fe74d0fba74751158a325645ee8f4ebdccbc477e14919fa59ccb6c` |
| `phase5c_tdmpc2/tests/test_section2_reward_v2_wiring.py` | `a1d237a6268b44e537ac7aabe0c41e0334173306ed775b0aab3003e96aea34d3` |
| `phase5b_constrained_tdmpc2/tests/test_phase5c_section1_reconciliation.py` | (created; see Section 1 write-up — 6/6 tests pass) |
| `phase5a_tdmpc2/envs/guidewire_env.py` | modified additively (`reward_version` kwarg, default `"v1"` preserves all prior behavior bit-for-bit — 68/68 tests pass, see Section 2) |

### Write-ups

| File | SHA256 |
|---|---|
| `SECTION1_RECONCILIATION.md` | `052cd444fb9a6e4c1b94731dfc483c5465675abd93c6c2634cb126a8dec93b38` |
| `SECTION2_REWARD_V2.md` | `5f8c8c3ce69e6ab9be1f436b7d843d812371d466203927acb763b0e64cdab7de` |
| `SECTION3_COMPETENCY_BENCHMARK.md` | `ef3c743433956df037be39c315dfa12470f1fcda765217d3365339d36c363aba` |
| `SECTION4_SINGLE_TASK_LEARNING.md` | `63dcbdded089391b3fab289003a77a9b9f6549c3eda154eae8f8200094fd4a63` |
| `SECTION5_TEACHER_BC_COMPARISON.md` | `7654e8106f7025caf8215214554ca0efc6f1cafc16ece3d215448c40b0bb3dc9` |
| `SECTION6_FAILURE_ISOLATION.md` | `43364d9b174e9a6b572e84886de3e63c5e157fad97f7cdc993ed261de36d6048` |
| `SECTION7_TIMING_DECOMPOSITION.md` | `001a66d699be9010e4028827e4421efcab11224f3dce8d345661c63a3d82011b` |
| `SECTION8_GENERALIZATION.md` | `9cb2101a8f0f3370b71f1aa6a3e6df507efe7c3832b46a2b4213b4ce2ac1a39b` |
| `SECTION9_HYBRID_ARCHITECTURE.md` | `6802fcc06f751810f6399643e9917b3f4c74eea9d31d80c717ba97aa1e52de27` |

### Result data and checkpoints

| File | SHA256 |
|---|---|
| `section2_reward_v2_wiring.json` | `8ecba1e71791f9d85a7a70030e43502b2a1dcd3c33452f872630a193e9301cd7` |
| `section3_feasibility_verification.json` | `358ff7b9c4497436c284fc55adaddace3501adcc94e50c953093a6d8634867f3` |
| `section4_training_log_budget2000_seed0.json` | `538a37da03bcdf3003be1b57505b6ebe7c0e42ec372681f9bfad612caac11320` |
| `section4_training_log_budget10000_seed0.json` | `e6c069a78c26f0afbd2aaea7284039041d449cdd3d9dd9a76b641d8f9ed4e742` |
| `section4_training_log_budget50000_seed0.json` | `94e95420151087d30c1e01d82499afbab6f48d7245279fcb0f5bd51baa26b290` |
| `world_model_section4_budget2000_seed0.pt` | `a5404c208f5b6a41da49b33ad06fd9fa3bc1b7f211360b3341bb438ea8bdf2ff` |
| `world_model_section4_budget10000_seed0.pt` | `c045555322c0f2dffec489dd02d1969db6972a3238342db7612ba466bb769e0c` |
| `world_model_section4_budget50000_seed0.pt` | `257eb53a8734a8c401caccff8a5615afeb9d85a5be820c9e3165fc703ce2fb5a` |
| `section5_teacher_bc_comparison.json` | `67d0a245db570cbddbb7adcc70d69f8f2ed8bb6170983970482eea40be962d70` |
| `section6_oracle_ranking.json` | `10011113f0aaa79da3bc7f64270b322f752c168f95c15599154c16d4f956ef7f` |
| `section7_timing_decomposition.json` | `f66ea4a2d23ff617496ebda744f10a0623d421125647cd6971fb98717f58f803` |
| `section8_generalization.json` | `898882a387343e87c38136b122524a927014992695b27c4af96a7a6db2d96627` |

## Answers to the 8 final research questions

**1. Can TD-MPC2 learn a simple task?**
Not reliably. Single-task training on one easy, feasibility-verified
task (`fixed_target_regulation`) at 2,000/10,000/50,000-transition
budgets showed only a small, early (transitions ~3,500–8,500), non-
durable improvement that regressed with more data — the 50,000-
transition run's best point (10.43mm, step ~7,540) was never recovered
after a long regression back to 18–27mm, ending no better than the
10,000-transition checkpoint (Section 4). The best available checkpoint
still lost to zero-action and random-feasible baselines in closed-loop
evaluation (Section 5).

**2. Does the corrected reward improve learning?**
Not demonstrated. `RewardConfigV2` was correctly wired into the
training env, confirmed reaching the replay buffer and trainer losses
unaltered (Section 2), but Section 4's training used V2 throughout and
still showed the instability above — the reward correction alone did
not produce reliable single-task competency. V1 vs. V2 differed
consistently on 6 identical recorded trajectories (V2 more negative in
every case), confirming the two rewards are substantively different,
not that V2 training succeeds where V1 would not have.

**3. Can a supervised policy reproduce analytical MPC behaviour?**
Yes, on the demonstrated task — but it does not generalize. The BC
student closely reproduced the teacher on its training task (2.57mm vs.
the teacher's 1.55mm final error, Section 5). On 3 held-out tasks never
demonstrated on, the same BC student (3 independent seeds) was the
worst or near-worst of 6 controllers every time (24.8mm, 17.2mm, 46.9mm
final error), losing to zero-action on 2 of 3 (Section 8) — a textbook
overfitting signature from training on only 208 demonstration pairs
from a single task.

**4. Is failure primarily dynamics / exploration / constraint-handling
/ trajectory-scoring?**
Primarily reward/value-pipeline miscalibration (trajectory-scoring),
not candidate generation or constraint-handling. The offline oracle
experiment (Section 6) found all 40 sampled candidates oracle-feasible
at every one of 5 tested decision points (favorable actions are present
in the population and nothing is wrongly filtered out), yet the
learned-vs-oracle ranking correlation averaged 0.014 (indistinguishable
from random), and even single-step reward prediction was uncorrelated
with reality (-0.016 mean). Optimization/training instability (Section
4's non-monotonic error, upward-trending `pi_loss`) and a policy-
prior/exploration concern (Section 5's raw-actor constraint violation)
are implicated as contributing, related evidence, but the most directly
demonstrated bottleneck is the reward/value prediction itself.

**5. Does learned predictive planning improve on policy alone?**
No evidence that it does, on this evidence. The full constrained
planner (which adds learned multi-step rollout and value estimation on
top of a policy prior) did not outperform trivial zero/random baselines
in Section 5's 7-controller comparison, and Section 6 showed its
underlying ranking mechanism is statistically no better than chance —
there is no basis in this phase's results to conclude the extra
predictive-planning machinery is earning its computational cost over a
simpler policy-only approach.

**6. Can 10Hz be achieved?**
Not currently, but the gap is closable. The full constrained planner
missed the 70ms deadline on 100% and the 100ms deadline on 95% of 1,000
measured decisions (Section 7). The dominant cost (~66% of the ~103ms
median) is forward-kinematics/constraint-checking executed in an
unbatched, per-candidate, per-horizon-stage Python loop — not neural
inference (~14%). This is a concrete, identified vectorization target
(Section 7.4), not an inherent property of combining a learned planner
with independent geometric verification.

**7. Which hybrid architecture is best supported?**
Residual RL around analytical MPC (Architecture B, Section 9). It is
the only one of the three assessed architectures that does not depend
on first fixing the demonstrated reward/value-ranking failure (Question
4), it builds directly on the one component family shown to work
reasonably across conditions in this phase (the analytical teacher,
Sections 5 and 8), and it keeps the learning problem small and bounded.
Hierarchical RL feeding constrained MPC (Architecture C) is the most
promising longer-term path specifically toward catheter/contact work,
recommended as a follow-on after B, not instead of it. Full TD-MPC2
control (Architecture A) is not recommended to pursue further without
first directly addressing Section 6's demonstrated failure.

**8. What evidence is still needed before vascular contact?**
(a) A reward/value pipeline shown to track real cost at better than
chance correlation — not demonstrated anywhere in this phase (Question
4/Section 6). (b) A stable training procedure for whichever learned
component is retained — Section 4's instability and upward-trending
actor loss remain unexplained. (c) The forward-kinematics vectorization
fix (Section 7) actually implemented and re-measured against the 10Hz
deadline, not just identified. (d) A contact/compliance-aware analytical
base model, since Architecture B's recommended path depends on the
analytical controller's own validity, which this phase confirmed only
for free-space navigation (Sections 3, 5, 8). (e) A genuine held-out
generalization campaign for whichever method is eventually retained,
run honestly (Section 8's scoping decision here deliberately limited
TD-MPC2 to a single-seed bounded check given its unresolved competency
problem — a full campaign should wait until that problem is addressed).
(f) An anatomical/vascular observation representation, entirely out of
this phase's free-space-only scope, required for any hierarchical or
contact-aware extension (Section 9.3).

## AUDIT CORRECTION (appended 2026-12-21, from `phase5c_tdmpc2_v2_audit`)

A reconciliation pass over Sections 3, 4, 5, 6, 8, and 9 found several
conclusions in this manifest and the underlying section write-ups that
exceeded what their own evidence supported. Each affected section now
carries an appended, dated correction (SECTION3 §3.5, SECTION4 §4.7,
SECTION5 §5.6, SECTION6 §6.6, SECTION8 §8.7, SECTION9 §9.5) — read those
for full detail. The two corrections most relevant to this manifest's
own Q&A:

- **Question 5's answer is corrected.** It read "The full constrained
  planner ... did not outperform trivial zero/random baselines in
  Section 5's 7-controller comparison." Section 5 evaluated the **raw
  TD-MPC2 actor alone** (`TDMPC2ActorAloneController`), never the full
  `ConstrainedMPPIPlanner` — see SECTION5 §5.6. The full planner's
  standing on this task was not established anywhere in the original
  Phase 5C. It is evaluated for the first time in
  `phase5c_tdmpc2_v2_audit`'s §3 controller comparison; see that
  phase's decision report for the corrected answer to this question.
- **Question 7's answer is corrected.** It recommended residual RL
  partly on the claim that it "avoids Section 6's demonstrated
  reward/value-ranking failure entirely." Per SECTION9 §9.5, this
  overstates the case: a residual actor-critic still depends on a
  learned critic fit to the same reward signal, so the claimed
  independence from Section 6's finding is not established. See the
  audit's decision report for the corrected recommendation and its
  basis.

This manifest's other answers (Q1–Q4, Q6, Q8) are not retracted, but
Q1 in particular should now be read together with SECTION3 §3.5's
separation of constraint-survival from task-success — "can TD-MPC2
learn a simple task" was answered against a task
(`fixed_target_regulation`) whose own success criterion was never made
explicit before this audit. See `phase5c_tdmpc2_v2_audit/` for the full
reconciliation and its own, superseding decision report.
