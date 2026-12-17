# Phase 5B Section 7 — Pretraining Claim Reconciliation and Real Pretraining

## 7.1 Ground truth, established by direct evidence (not assumed)

Phase 5A's own documentation **contradicted itself**:
- `SECTION9_WORLD_MODEL.md` §9.4: *"encoder + dynamics + physical decoder
  are supervised-pretrained on Phase 4C's dataset (next-tip prediction,
  matching Model B's own training objective) before any RL training
  begins"* — phrased as an executed, decided design.
- `PHASE5A_MANIFEST.md`: *"No dataset-based pretraining of the world
  model (Section 9.4's documented, disclosed scope decision — Phase 4C's
  dataset schema does not line up with this phase's
  ObservableState/TaskInfo split without nontrivial alignment work that
  was out of scope here)."*

Resolved by checking the actual artifacts, exactly as the directive
instructs (training script, checkpoint provenance, logs, optimizer
state, dataset access):
- `section12_train_pilot.py`'s own `main()`: `model = WorldModel()` with
  **no** `load_state_dict` call anywhere before RL training starts.
- The script's own module docstring (already present, written honestly):
  *"Dataset-pretraining (Section 9.4's documented initialization
  strategy) is explicitly NOT run in this script... This world model
  trains from scratch, purely from the RL loop's own collected
  experience."*
- No pretraining script exists anywhere under `phase5a_tdmpc2/`
  (confirmed by a directory search).

**Verdict: no pretraining was ever executed.** The manifest's bottom-line
claim ("No dataset-based pretraining... was done") is the one that
matches reality; §9.4's phrasing is corrected below. `SECTION9_WORLD_MODEL.md`
§9.4 should be read as describing an **intended, undelivered** design
decision, not a completed one — this is now stated explicitly in that
document's own historical record (not rewritten/erased — the original
Phase 5A section stays as a record of what was planned; this note
clarifies what actually happened).

## 7.2 The STATED REASON for not pretraining was also factually wrong

The manifest claimed Phase 4C's dataset uses "a different flat feature
schema (`obs_action[30]`...)" requiring "nontrivial alignment work."
Checked directly: `proper_research/learning/runs/phase4c_extended_dynamics_v1/
datasets/full/shard_*.pkl` (6 shards, 1024 episodes, 106,047 transitions,
confirmed via `FULL_DATASET_PROFILE.json`) store Python lists of
`Phase4ATransition` objects — **the exact same `ObservableState` /
`PrivilegedState` / `TaskInfo` dataclasses** (from
`phase4a_world_model/envs/observation_types.py`) that this phase's
environment, reward, and world model already use. Confirmed by direct
field-level inspection of `shard_00000.pkl`'s first two transitions:
`next_observable.action_history` exactly equals the following
transition's `observable.action_history` (same zero-padded, 3-sample
delay-window convention as the live environment/replay buffer).
**No schema alignment work was ever actually needed** — a ready-to-use,
schema-compatible dataset was sitting in the repository the whole time.

## 7.3 Pretraining, now actually executed

`phase5b_constrained_tdmpc2/scripts/section7_pretrain_world_model.py`:
- Loads all 6 shards (106,047 real transitions, 1024 episodes).
- Samples batches of (obs_phys_t, 5-step horizon of real logged action
  windows, real logged next-tip positions, real logged next
  observations), never crossing an episode boundary (checked against
  `tr.terminated` and episode length), consistent with
  `SequenceReplayBuffer`'s own convention.
- Trains **only** `encoder` + `dynamics` + `decoder` (never
  `reward_head`/`qs`/`pi` — per the directive's explicit instruction not
  to pretrain reward/value heads with fabricated rewards; this dataset's
  `TaskInfo` was never scored under any of this phase's reward
  conventions, so doing so would be exactly that).
- Two losses: a physical-tip decoder MSE against the REAL logged
  `next_privileged.true_tip_rel_base_m` (reported in mm RMSE, the
  project's established convention), and a latent self-consistency loss
  against the real next observation's own (stop-gradient) encoding —
  the same style of loss the main RL trainer already uses, here
  supervised by real logged transitions instead of RL rollouts.
- Never exposes `TaskInfo`/future reference information to the physical
  dynamics network (only `obs_phys`/`ObservableState.as_flat_vector()`
  and the real action history are used as inputs to encoder/dynamics).

Results: 3,000 gradient steps, batch size 64, horizon 5, over the full
106,047-transition dataset. Decoder physical-tip RMSE fell from 340mm
(random init, step 0) to a plateau around **13-16mm** by step ~100,
staying in that band for the rest of training (some batch-to-batch
variance, e.g. step 2999's batch happened to read 19.6mm — reported
honestly rather than cherry-picking the best logged step). This is a
real, substantive improvement over random initialization, though it
plateaus well above sub-millimeter accuracy — consistent with this
being a small, disclosed-scale architecture (Phase 5A Section 9.1:
latent_dim=64 vs official TD-MPC2's 512, far below the capacity Model B
itself used for its own ~mm-level accuracy on the same task). Full loss
curve: `section7_pretrain_log.json`. Checkpoint:
`world_model_pretrained.pt`. Regression tests for the batch sampler
(episode-boundary respect, termination handling, real action-history
reuse): `tests/test_pretrain_sampling.py`, 3/3 pass.

## 7.4 Comparison: random init vs. pretrained init at matched RL budgets

Carried out in Section 9 (the extended training campaign), using this
checkpoint as one of the two matched-budget initialization conditions —
see `SECTION9_TRAINING_CAMPAIGN.md` for the result, not duplicated here.
