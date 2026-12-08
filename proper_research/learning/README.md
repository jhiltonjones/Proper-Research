# Physics-informed Jacobian learning for the real vessel MPC (+ superseded simulation-only RL)

This package is additive on top of the live `proper_research/` codebase. It
does not modify any paper/controller code, any hardware entry point, or any
shared default configuration (the one pre-existing bug fixed as part of this
work — a syntax-breaking typo already sitting uncommitted in
`controllers/inverse_jacobian_7dof_delay_aware.py`, unrelated to this task —
is called out separately below).

**Nothing here touches hardware.** Dataset generation, training, and the RL
environment all run against the same in-process nonlinear model
(`MagneticBeamForwardModelOptimized`) that `build_planning_context()` builds
offline.

**§1–9 below describe the ORIGINAL task** (a synthetic XY workspace +
simulation-only REINFORCE policy). **That task was superseded by a second,
current refocus — see §10 — which pauses REINFORCE training entirely and
targets a supervised Jacobian surrogate for the actual deployed vessel MPC
(`hardware/online/vessel_stage_a/run_mpc_delay_aware_vessel.py`), evaluated
all the way through a closed-loop offline comparison inside the real
controller class.** §1–9 are kept for the record (the frame/coordinate bugs
they found are real and still apply); read §10 first for the live state of
the project.

**The §1–9 task (superseded)**: no magnetic contact, insertion 25–80mm,
magnet confined to a documented, physically-sensible region relative to the
beam base — 210–350mm radius, always on the same side the beam/tip extends
toward, at a fixed height (XY-only for this first pass), with the magnet
additionally free to spin about its own mounting axis (sweeping the dipole
heading through a full turn, so the dataset covers both strong/aligned and
weak/misaligned magnetic attraction). A live coverage map of exactly what
this samples is published at
**https://claude.ai/artifact/4HUbfre1QGrTg4JhpQUMwM**.

## 1. Model/geometry resolution (step 1)

See `experiment_provenance.py`'s module docstring for the full writeup on
`CURRENT_LUMEN_FILE` (irrelevant to this task — only used by the online
vessel-navigation scripts, never read by anything this package calls) and
the lumen config used only to select the experiment grid entry, not the
beam model's own geometry.

The live task additionally needed a **different** robot/insertion
configuration than `planning_context.build_planning_context()` provides
(that function hardcodes `insertion_min_m=0.0`/`insertion_max_m=0.05` and
defaults to contact-aware). Rather than edit that shared file,
`experiment_variants.build_xy_planar_context()` replicates its body with
those values parameterized — a new, separately named entry point, not a
silent change to any shared default.

## 2. Learning target (step 2)

`J_tip` = `JointSpaceBeamMPCAdapter.continuous_output_jacobian(state)`,
shape `(3, 7)`, columns `[q1..q6, insertion_length]`, rows re-expressed in
the beam-base frame (see §5). This reuses the existing, already-validated
implicit-function-theorem sensitivity
(`MagneticBeamForwardModelOptimized.jacobian_tip_actuation_tangent`) composed
with the UR robot's geometric Jacobian — not a new implementation. The
supervised model (`jacobian_model.py`) learns a fast surrogate for it; the
RL policy (`rl_policy.py`) is an architecturally separate module that
selects actions, never a Jacobian.

## 3. Feature schema (step 3)

Fully documented in `feature_schema.py`. Highlights:

- All vector features are in the **beam-base frame**, not the robot-base
  ("R") frame the solver itself reports in.
- Tiered by hardware-deployability: Tier A (exact robot kinematics, zero
  beam solves), Tier B (needs one cheap ~0.07s forward solve, not the
  ~0.23s Jacobian solve this model replaces), Tier C (simulator/optimizer
  diagnostics, QA-only, mechanically excluded from model inputs).
- Distributed quantities (per-node strain, contact gap/weight, force,
  field) are fixed-size arrays, not collapsed to a single net value.
- Magnet orientation is a **canonicalized quaternion**, not a rotation
  vector (see the bug writeup in §5 for why).
- **No-contact correctness**: `model.contact_cfg.enabled` is the real
  contact switch; `info["result_detail"]` looked like one but is actually
  just a diagnostic-verbosity knob (always `"contact"` by default
  regardless of physical state), and `gap_min` comes back as a bare `NaN`
  when contact is disabled. Both were initially mishandled and are now
  fixed: `diag_contact_mode` is derived correctly from
  `contact_cfg.enabled` (+ `gap_min` when enabled), and every
  contact-derived feature is explicitly zeroed (not NaN-poisoned) when
  contact is off.

## 4. Sampling the live task's workspace (step 4)

`sampling_xy.py` + `scripts/generate_xy_jacobian_dataset.py`, replacing the
raw joint-delta sampler (`sampling.py`) for this task. The raw sampler was
tried first and found to put the magnet anywhere from 19mm to 910mm from
the beam base — unconstrained redundant-joint swings, not a feasible
region. The XY sampler instead:

1. Samples a target `(x, y)` in the beam-base frame, uniform-by-area in a
   **half-annulus**: radius in `[210mm, 350mm]`, angle restricted to the
   half-plane the beam/tip already extends into (never "behind" the
   mount).
2. Optionally spins the magnet about its own mounting axis (`spin_rad`,
   full `±180°` range) — right-multiplying the target orientation by a
   local-Z rotation, which sweeps the dipole heading without moving the
   magnet (the source dipole moment sits almost entirely in the magnet's
   body XY plane, not along this axis).
3. Solves inverse kinematics (`ur_magnet_ik_jacobian_validation.inverse_kinematics_dls`,
   the same solver the live seed pose uses) for the six joint angles,
   chaining consecutive samples within one trajectory as warm-starts.
4. Samples insertion length independently, uniform in `[25mm, 80mm]`.

Two sample families, as before: 10 warm-started "near" trajectories (500
points) and 1,644 independent "expanded" points (of 2,000 attempted — IK
convergence is 100% for warm-started steps and ~82% for independent far
jumps; every failure is logged in `ik_failures.json`, not silently
dropped).

## 5. Coordinate independence (step 5) — real bugs found and fixed

`coordinate_tests.py` runs two different checks: a pure rigid relabeling of
the ambient world frame (must leave every beam-base feature and the
Jacobian label unchanged), and a genuinely different beam-base placement
(explicitly NOT claimed to be covered by the first check). Writing the
first check caught three real bugs before any dataset was trusted:

- The Jacobian label and `robot_jacobian_flat` were reported in the raw
  robot-base frame, not rotated into the beam-base frame like every other
  vector feature. Fixed (`feature_schema.jacobian_rows_to_base_frame`).
- `BeamBaseFrame.rotation_to_base` used **conjugation** (correct for a
  tensor/endomorphism) where the magnet orientation needed plain
  **left-multiplication** (correct for a frame orientation/basis change) —
  caused spurious O(1) rad feature jumps under a pure relabeling. Fixed.
- The orientation feature was a rotation **vector**, numerically singular
  near a 180° rotation angle — exactly this experiment's nominal geometry.
  Switched to a sign-canonicalized **quaternion**.

All three were caught by the test failing on real solved data. After the
fixes: `coordinate_independence_test.all_passed = true`, max diff ~1e-15.

**Distinct-placement result (honest, not polished)**: on the final XY
dataset, the trained model's RMSE at a genuinely different beam-base
placement (+30mm robot-base Y) is **7.1x** its in-distribution RMSE —
over the (loose, 3x) sanity threshold. This is reported as a real
deployment-gap finding: the model does not transfer to a new placement,
despite using frame-relative features. See §8.

## 6. Jacobian model training and evaluation (step 6)

`jacobian_model.py` + `scripts/train_jacobian_model.py` +
`scripts/evaluate_jacobian_model.py`.

**Backend history, relevant to how to read these numbers.** This started
as a plain-numpy MLP (torch/sklearn/jax were all absent from the
environment). On the first no-contact/XY dataset, that numpy model's
held-out accuracy was *worse* than a trivial frozen-Jacobian baseline, and
a larger-capacity/longer-training experiment (hidden_dim=256, 1500
epochs) meant to check whether that was fixable with more budget had to
be abandoned: plain-numpy's per-call Adam bookkeeping made it
impractically slow (>15 minutes, no sign of finishing) rather than
usefully compute-bound. The user then installed PyTorch specifically to
get past this, and `jacobian_model.py` was rewritten on top of it with
the exact same public API (`MLPJacobianModel`, `train()`) so the three
scripts above needed no changes beyond a checkpoint extension
(`.json` -> `.pt`). The same 300-epoch/hidden_dim=256 config that
wouldn't finish in numpy took **0.69 seconds** in torch on CPU — over
1000x. (Apple Silicon MPS is available and reports working
(`torch.backends.mps.is_available() == True`) but reproducibly **crashes
the whole process** on this torch build — `nn.Linear` on an
MPS tensor throws an uncaught Objective-C exception, both in training and
in a bare forward pass at load time. `resolve_device("auto")` therefore
resolves to CPU, not MPS, despite MPS reporting available; see that
function's docstring.)

**What the extra speed actually found**, in order:

1. **It was never a capacity problem.** Re-running the SAME config that
   had stalled in numpy (hidden_dim=256, 3000 epochs) in under a second
   in torch showed train loss collapsing to near-zero
   (`train_mse_standardized=0.0017`) while held-out val loss barely
   moved (`val_mse_standardized=0.44`, versus `0.54` at the original
   128-hidden/300-epoch budget) — i.e. training longer/bigger was not
   closing the gap at all.
2. **The learning curve showed textbook overfitting**: val loss bottoms
   out around **epoch 10** (`0.15`) then rises steadily for thousands
   more epochs while train loss keeps falling. The best-generalizing
   checkpoint was nowhere near the end of any of the runs this package
   had been reporting.
3. **Fix: early stopping**, added to `train()` — track the epoch with the
   lowest validation loss and restore THAT state into the model at the
   end (the full curve is still recorded, so the overfitting shape stays
   visible for inspection). Not a workaround; it is the correct response
   to a confirmed overfitting diagnosis.
4. **A quick hidden-dim sweep** (now ~1-2s per config, so an actual sweep
   was finally possible) found `hidden_dim=64` outperforming 16, 24, 32,
   48, 96, and 256 on held-out Frobenius error, and weight decay
   (1e-4/1e-3/1e-2) did not beat plain early stopping at hidden_dim=256.
   `train_jacobian_model.py`'s defaults were updated to
   `hidden_dim=64`/`n_epochs=800` (early stopping picks the real stopping
   point regardless of this cap) to reflect this.

**Result, honestly reported**: with early stopping + the tuned
hidden_dim, the deployed checkpoint (`runs/jacobian_model_xy_v4/`,
early-stopped at epoch 16 of 800) **now beats the frozen-Jacobian
baseline for the first time** — held-out median relative Frobenius error
**0.375** vs. the frozen baseline's **0.607** (mean 0.458 vs. 0.666). It
still trails the reference-indexed scheduled-Jacobian baseline evaluated
along its own held-out trajectory (median 0.040) — expected, since that
baseline is effectively a lookup table for one specific path, not a
general function of configuration.

- **Split by trajectory/region, not randomly**: 2 of 10 "near" clusters
  held out entirely, plus a contiguous tail block of "expanded" — 428 of
  2,144 samples held out.
- **Normalization, documented, not data-fit**: every input feature and
  every Jacobian actuator column/output row has a fixed, physically
  motivated characteristic scale (`FEATURE_CHARACTERISTIC_SCALES`,
  `JACOBIAN_INPUT_COLUMN_SCALES`). On top of that, train-split-only
  mean/std whitening is applied to inputs AND to the 21 flattened target
  columns — the insertion column is `O(1)` while the six joint columns
  are `O(1e-3)`; an unweighted loss across them lets the small columns go
  under-fit if this whitening is skipped.
- **Inference speed**: ~2.1e-6 s/sample vs. the nonlinear solver's ~0.23s
  Jacobian solve — roughly a 110,000x speedup, the core value
  proposition.
- **Stratified reporting**: by region, by contact mode (constant
  `"disabled"` for this task), and by FD-chain-rule trust level, all in
  the evaluation report. FD-check coverage on the held-out eval slice is
  thin (5 of 428 samples) — raise `--fd-check-cap` and target it at eval
  specifically in a follow-up run.
- **Coordinate-independence test**: passes to machine precision.
- **Distinct-placement test still fails** (ratio 7.1x, up from 3.1x on
  the earlier, MORE-overfit checkpoint before early stopping) — the
  model is objectively more accurate in-distribution now (in-distribution
  RMSE dropped from 0.50 to 0.19), which makes the ratio look worse even
  though nothing regressed;
  see §9 for why this is not a contradiction.

## 7. RL environment and smoke test (step 7)

`rl_env.py` (`JointSpaceReachEnv`) + `rl_policy.py` + `scripts/rl_train_smoke.py`,
now built on `build_xy_planar_context()` so the RL task matches the
no-contact/25–80mm task, not the original contact-mode one.

**The policy** (`GaussianMLPPolicy` in `rl_policy.py`): a 2-layer tanh MLP
(obs(20) -> hidden(32) -> action-mean(7)) with a fixed diagonal Gaussian
action std, trained with plain **REINFORCE** (episode-level return,
subtract a moving-average baseline, one score-function gradient step per
episode) — the simplest correct policy-gradient method, not PPO/SAC and
no value-function critic. Still plain-numpy, deliberately: unlike the
supervised Jacobian model, this is not CPU-bound on anything the REINFORCE
update itself does (the nonlinear beam solver inside every env step
dominates wall-clock either way), so there was no analogous case for
moving it to torch. Architecturally separate from the supervised Jacobian
model (`jacobian_model.py`) per the task's explicit instruction to keep
the two distinct.

- Transitions use the **nonlinear model directly**, never the learned
  Jacobian, per the task's explicit instruction.
- Insertion has an explicit first-order lag toward a commanded setpoint
  (not integrated instantaneously like the joints) — the time constant
  (0.3s) is a documented placeholder, not a calibrated hardware value.
- Every step logs `requested_action` and `accepted_action` (post
  saturation) separately.
- Baselines compared on the same fixed set of sampled targets: random,
  the trained REINFORCE policy, a minimal `PinvJacobianController` (a
  simplified analogue of this repo's real inverse-Jacobian controllers,
  documented as such, not a reproduction of their delay-awareness/
  null-space damping) driven by the ground-truth Jacobian, and the same
  controller driven by the learned Jacobian.
- A ground-truth pinv-Jacobian sanity check did not monotonically
  converge in a short run (distance plateaued then drifted back out) —
  matches this repository's own documented inverse-Jacobian
  redundancy-drift findings, not a bug introduced here.
- **Final comparison** (`runs/rl_smoke_xy_v1/rl_eval_results.json`, 20
  fixed eval targets, 25-step budget, 0.3s/step): none of the four
  policies reach the 2mm success tolerance in this short a budget
  (0% success rate across all four) — random, REINFORCE (150 training
  episodes), ground-truth-Jacobian pinv control, and learned-Jacobian
  pinv control all land in the same ballpark. The one real signal: mean
  final distance with the (now-improved, §6) **learned** Jacobian is
  **13.2mm**, the best of the four (random 15.3mm, REINFORCE 15.4mm,
  ground-truth pinv 15.7mm) — consistent with, but not strong evidence
  for, the Jacobian-model fix translating into slightly better control.
  This smoke budget is too short to draw a real conclusion either way;
  see the learning curve in `runs/rl_smoke_xy_v1/rl_learning_curve.json`
  for exactly how little training happened.

## 8. Dataset coverage, visualized

The published map (https://claude.ai/artifact/4HUbfre1QGrTg4JhpQUMwM) plots
every sampled magnet position in the beam-base XY plane, colored by
dipole-to-beam-base alignment (`-1` = pointed away, `+1` = pointed at the
base — the physical mechanism behind "aligned dipole ⇒ strongest
attraction ⇒ easiest steering"). Use it to sanity-check the radius band,
the half-plane restriction, and the spread of alignment values before
trusting downstream numbers.

## 9. Reproducing this

```bash
# 1. Generate the live (no-contact, XY) dataset (~15 min, 2144/2144 solved)
python -m proper_research.learning.scripts.generate_xy_jacobian_dataset \
  --output-dir proper_research/learning/runs/dataset_xy_v1

# 2. Generate the distinct-placement dataset (~1 min)
python -m proper_research.learning.scripts.generate_xy_shifted_placement_dataset \
  --output-dir proper_research/learning/runs/shifted_placement_xy_v1

# 3. Train (~seconds)
python -m proper_research.learning.scripts.train_jacobian_model \
  --dataset proper_research/learning/runs/dataset_xy_v1/dataset.npz \
  --output-dir proper_research/learning/runs/jacobian_model_xy_v4 \
  --held-out-near-clusters near_08 near_09

# 4. Evaluate
python -m proper_research.learning.scripts.evaluate_jacobian_model \
  --checkpoint proper_research/learning/runs/jacobian_model_xy_v4/jacobian_model.pt \
  --eval-split proper_research/learning/runs/jacobian_model_xy_v4/eval_split.npz \
  --shifted-placement-dataset proper_research/learning/runs/shifted_placement_xy_v1/dataset.npz \
  --context xy \
  --output proper_research/learning/runs/jacobian_model_xy_v4/evaluation_report.json

# 5. RL smoke test
python -m proper_research.learning.scripts.rl_train_smoke \
  --output-dir proper_research/learning/runs/rl_smoke_xy_v1 \
  --jacobian-checkpoint proper_research/learning/runs/jacobian_model_xy_v4/jacobian_model.pt
```

An earlier, contact-mode first pass (insertion 15–35mm, unconstrained
magnet position, no XY/radius restrictions) found and fixed the same
frame bugs documented in §5, then was superseded entirely once the task's
real geometric constraints were specified — its artifacts were removed
rather than kept alongside the live ones, to avoid anyone reproducing the
wrong dataset by mistake. The original joint-delta sampler (`sampling.py`,
`scripts/generate_jacobian_dataset.py`) and the original
`experiment_provenance.resolve_experiment()` context are still present and
still work, for anyone who wants the unconstrained/contact-aware variant.

## 10. Refocus: supervised Jacobian surrogate for the REAL deployed MPC

**Supersedes §1–9 for this phase.** Per explicit instruction: pause
REINFORCE training; audit the real deployed controller's exact runtime
inputs; train a cheap-input alternative on the existing labels against a
full-feature comparator; evaluate with a new untouched test set, expanded
FD verification, and realistic actuator-to-tip displacement error (not
just Frobenius norm); benchmark complete runtime cost (feature
construction + horizon, not network-only inference); and finish with an
offline closed-loop comparison inside the real MPC. All nine steps below
are done.

### 10.1 Feature audit (what the real controller actually needs)

Audited every one of the existing 224 input dims against which require a
nonlinear beam solve vs. which are free (robot kinematics / constants).
Two features were found mistagged in the original tiering —
`magnet_to_base_origin_vector_base_m` (a pure negation of a Tier-A
quantity) and `magnet_moment_body_A_m2` (a constant material property) —
both incorrectly marked as needing a beam solve; fixed in
`feature_schema.py`. **Corrected result: 163/224 dims (73%) require a
beam solve (Tier B/C); 61/224 (27%) are free** — these 61 became
`CHEAP_INPUT_FEATURE_NAMES`, the zero-beam-solve candidate input set, vs.
`DEFAULT_INPUT_FEATURE_NAMES` (all 224, the "full"/comparator set).

Separately audited the REAL deployed script
(`run_mpc_delay_aware_vessel.py`) and confirmed it builds its planning
context via `build_vessel_planning_context()` (the real digitized lumen),
**not** `planning_context.build_planning_context()` (§1–9's placeholder
geometry) — a real discrepancy between what §1–9 trained against and what
is actually deployed, which is why this phase retrains from scratch
against the real context.

### 10.2 MPC-envelope dataset (`sampling_mpc.py`, `runs/mpc_envelope_v1/`)

Built from the real script's own logged closed-loop runs (not a fresh
guess): insertion 0–130mm (real logged usage), magnet height sampled
within the real QP's own `magnet_z_bounds_m` window (not fixed, unlike
§1–9's XY-only task), 205mm magnet-exclusion radius enforced by rejection.
Two sample families: real-trajectory anchors (sub-sampled logged ticks,
jittered) + independent "expanded" random-joint samples, matching the
task's "training coverage around the actual MPC trajectories" instruction.

Contact mode was attempted and then **paused, documented, not silently
dropped**: solving against the real 6–10mm digitized lumen is ~2.4x more
expensive than an earlier synthetic placeholder and borderline
pathological for some perturbed configs — a background dry-run and the
real run were found competing for CPU and both were stopped and
restructured to **no-contact only** before the real run launched clean.

Result: **train.npz** = 988 samples (238 real-trajectory + 750 expanded,
68 rejected by the magnet-exclusion check), **test.npz** (untouched until
final eval) = 353 samples (111 + 242, 15 rejected). 100% solve success,
no NaNs, `contact_mode` constant `"disabled"` throughout.

### 10.3 Training (`scripts/train_mpc_surrogate.py`, `runs/mpc_surrogate_v1/`)

Two models, same architecture (`MLPJacobianModel`, hidden_dim=64, early
stopping), same train/val split (held out **by real trajectory**, 25% of
them, plus a held-out tail of the "expanded" samples — never random),
differing ONLY in input feature set:

- **`full_model.pt`** — all 224 inputs (`DEFAULT_INPUT_FEATURE_NAMES`),
  the accuracy comparator.
- **`cheap_model.pt`** — the 61 Tier-A-only inputs
  (`CHEAP_INPUT_FEATURE_NAMES`), the zero-beam-solve deployment candidate.

### 10.4 Evaluation on the untouched test set (`evaluation_report.json`)

**Frobenius relative error** (353 test samples):

| | full | cheap | frozen baseline | scheduled baseline* |
|---|---|---|---|---|
| median | 0.187 | 0.210 | 0.297 | 0.067 |
| p90 | 0.622 | 0.634 | 1.044 | 0.146 |
| real-trajectory-only median | 0.109 | 0.100 | — | — |

\*scheduled baseline is a stride-5 lookup along ONE real trajectory — a
lookup table for that one path, not a general function; expected to win
there and does, same conclusion as §6.

Both learned models beat the frozen baseline and are quite accurate
specifically along real MPC trajectories. Both the overall mean and max
are dominated by a handful of pathological "expanded"-region outliers
(max relative error >40,000 for both models) — the median/p90 are the
honest numbers to read.

**Actuator-to-tip displacement error — the metric that actually
matters, per explicit instruction not to rely on Frobenius norm alone**
(353 samples × 3 trials, real MPC per-step actuator limits):

| | 1-step median error | 1-step true motion | 15-step median error | 15-step true motion |
|---|---|---|---|---|
| full | 0.58mm | 0.32mm | **8.80mm** | **4.38mm** |
| cheap | 0.61mm | 0.32mm | **9.06mm** | **4.38mm** |

**This is a real, concerning finding, reported honestly rather than
glossed over**: at the real MPC's own 15-step horizon (one Jacobian
tiled across N=15 — see §10.5), the median open-loop linearization error
is roughly **double** the true displacement, for BOTH models — i.e.
good Frobenius accuracy did not translate into trustworthy open-loop
displacement prediction at the horizon length the MPC actually uses. Error
scales roughly linearly with horizon (not worse-than-linear), consistent
with a persistent Jacobian bias rather than a breakdown unique to long
horizons — but it is still large relative to the signal. §10.6 tests
whether this open-loop finding actually degrades closed-loop tracking.

### 10.5 Runtime benchmark (`scripts/benchmark_runtime.py`, `runtime_benchmark.json`)

Full per-control-step cost, not network-only inference time (the real
controller computes ONE Jacobian per step and tiles it across the whole
N-step horizon — confirmed by reading `delay_aware_mpc.py` — so horizon
cost is NOT N× the per-step cost; this benchmark times the per-step cost
itself, each figure averaged over 8 trials):

| path | time/control-step |
|---|---|
| live nonlinear solve (forward + Jacobian) | 75.5ms |
| **full-feature model pipeline** | **81.1ms — slower than solving directly** |
| **cheap-feature model pipeline** | **0.42ms — 179x faster than live solve** |
| production default: precomputed schedule lookup | 0.37µs |

**The full model has no runtime case at all.** Most of its 224 inputs are
Tier B/C, so it still needs the same expensive forward solve its Jacobian
labels came from, plus feature-extraction and inference overhead on top —
it is strictly slower than just solving for the real Jacobian directly.
It only ever existed as an accuracy comparator, never a deployment
candidate. The **cheap model is the only one with a genuine speed story**
(zero beam solve, robot FK only) — but the production default is already
a near-free precomputed lookup that neither model beats on raw speed;
the cheap model's value would be replacing a LIVE re-linearization step
cheaply, not beating the schedule-lookup default.

### 10.6 Offline closed-loop comparison inside the REAL MPC (`scripts/offline_mpc_comparison.py`)

**CORRECTED 2026-12-04 — the numbers originally reported here were
invalid; see the bug note immediately below before reading the table.**

Drives the EXACT deployed controller class
(`ExactQNZeroTaskNullspaceDelayAwareMPC`) against the genuine nonlinear
beam plant — no hardware, no mocked plant. **Preserved**: horizon N=15,
delay_samples=2, beta_d=1.0, gamma=0.0 (exact Q_N=0), all state/input
error scales and tracking/increment weights, dt=0.1s (CONTROL_HZ=10),
velocity/acceleration limits, and the REAL reference trajectory
(`plans/vessel_NEW_2026-11-24_nocontact_checkpointed_trunc_matched103`,
450 samples / 44.9s). **Not preserved (explicit scope narrowing, not an
oversight)**: the `magnet_exclusion`/`tcp_workspace` QP safety
constraints, disabled to isolate the one variable this comparison is
about (the Jacobian source) — re-adding and re-validating them is a
required follow-up before any deployment decision.

**Harness bug (found 2026-12-04, while building the contact-phase
equivalent of this script — full forensic account in
`runs/contact_provenance_v1/PROVENANCE_MANIFEST.md` §8.1)**: the
original version of this script drove the controller through
`simulate_time_parameterized_beam_output_mpc`, which calls the generic
`controller.solve(...)`. `ExactQNZeroTaskNullspaceDelayAwareMPC` and its
parents never override that generic method — only `solve_delay_aware()`
— so every run of this script silently executed an unrelated base-class
control law with no delay compensation and no Q_N=0 task-nullspace term.
It did not crash (unlike the contact-phase script, which also enables
QP row-adding constraints and hit OSQP validation errors from the same
cause) only because this script's constraints are disabled, so there was
no row-count mismatch to surface it. **The table below replaces the
originally reported numbers**, now produced via
`DelayAwareOfflineControllerAdapter` (`controllers/mpc_delay_aware/
online_adapter.py`) calling `solve_delay_aware` directly — the real
control law, not the accidental fallback. No shared production file was
changed; `--max-control-steps` / checkpoint paths are unchanged from the
original invocation this replaces.

Three Jacobian sources compared (60-step/6s snippet,
`offline_mpc_FIXED_final_60steps.json`; full 450-step/44.9s run,
`offline_mpc_FIXED_full_450steps.json`):

| (60 steps) | ground_truth | learned_full | learned_cheap |
|---|---|---|---|
| infeasible ticks | 0/60 | 0/60 | 0/60 |
| mean beam position error | 0.733mm | 0.844mm | 0.748mm |
| final beam position error (step 60) | 0.116mm | 0.140mm | 0.140mm |
| mean joint error | 0.604° | 0.981° | 0.970° |

| (full 450 steps / 44.9s) | ground_truth | learned_full | learned_cheap |
|---|---|---|---|
| infeasible ticks | 0/450 | 0/450 | 0/450 |
| mean beam position error | 0.313mm | 0.352mm | 0.284mm |
| final beam position error (step 450) | 0.662mm | 0.233mm | 0.240mm |
| mean joint error | 0.289° | 0.626° | 0.475° |

**What this shows**: all three Jacobian sources drive the closed loop to
similarly small tracking error. The cheap and full learned models are
each within roughly 0.1mm of the ground-truth Jacobian's own closed-loop
error on this trajectory. **Per this task's standing instruction, this
closeness is reported as an observation only** — it is NOT concluded
that the delay-aware controller's feedback "absorbs" the learned models'
larger open-loop Jacobian error (§10.4); demonstrating that mechanism
would need a deliberately harder reference or an ablation this phase did
not run. It is evidence consistent with the surrogate's viability on
this one trajectory, not a deployment green light.

### 10.7 What this does and does not show (explicit, not implied)

- **Evidence, not a deployment decision.** This is "the learned model
  tracks about as well as the real Jacobian, in simulation, on one real
  trajectory, in no-contact mode, with two QP safety constraints turned
  off." That is the evidence the original task asked for — it is not
  itself a case for hardware deployment.
- **Only ONE real reference trajectory was tested** in the closed-loop
  comparison (`real_5_vessel_nocontact_condition_A`). No claim that this
  generalizes to other real trajectories, or to the "expanded"-region
  corners of the envelope where §10.4's Frobenius error was worst.
- **Only no-contact mode exists in this phase** — contact-mode data
  generation and models are paused (§10.2), not built, not evaluated.
- **`magnet_exclusion`/`tcp_workspace` were disabled** for the
  closed-loop comparison — these are real safety constraints in the
  deployed controller; re-adding them and re-validating is required
  before this goes anywhere near a deployment conversation.
- **The full (224-dim) model should not be deployed under any
  circumstance** — it has no runtime benefit over solving the real
  Jacobian directly (§10.5). Its only role is as this phase's accuracy
  comparator.
- **The cheap (61-dim) model is the only candidate with a real runtime
  case** (179x faster than a live solve), and it carries the mediocre
  open-loop displacement accuracy from §10.4. §10.6's closed-loop result
  suggests this doesn't hurt tracking on the one trajectory tested — but
  that is one data point, not a general guarantee across the envelope.
- **Nothing here was run on hardware, and network-only inference time is
  explicitly NOT reported as the controller's runtime cost** — §10.5
  reports the full per-step pipeline cost precisely because the task
  required that distinction.

### 10.8 Reproducing this

```bash
# 1. Generate the MPC-envelope (no-contact) dataset (~10 min, 1341/1341 solved)
python -m proper_research.learning.scripts.generate_mpc_envelope_dataset \
  --output-dir proper_research/learning/runs/mpc_envelope_v1

# 2. Train both models (~seconds)
python -m proper_research.learning.scripts.train_mpc_surrogate \
  --train-dataset proper_research/learning/runs/mpc_envelope_v1/train.npz \
  --output-dir proper_research/learning/runs/mpc_surrogate_v1

# 3. Evaluate on the untouched test set (~15 min — actuator-to-tip
#    displacement error re-solves the nonlinear beam ~5,600 times)
python -m proper_research.learning.scripts.evaluate_mpc_surrogate \
  --test-dataset proper_research/learning/runs/mpc_envelope_v1/test.npz \
  --full-checkpoint proper_research/learning/runs/mpc_surrogate_v1/full_model.pt \
  --cheap-checkpoint proper_research/learning/runs/mpc_surrogate_v1/cheap_model.pt \
  --output proper_research/learning/runs/mpc_surrogate_v1/evaluation_report.json

# 4. Full per-control-step runtime benchmark (~seconds)
python -m proper_research.learning.scripts.benchmark_runtime \
  --full-checkpoint proper_research/learning/runs/mpc_surrogate_v1/full_model.pt \
  --cheap-checkpoint proper_research/learning/runs/mpc_surrogate_v1/cheap_model.pt \
  --output proper_research/learning/runs/mpc_surrogate_v1/runtime_benchmark.json

# 5. Offline closed-loop comparison inside the real deployed MPC class
#    (~3 min for the default 60-step snippet; pass --max-control-steps 450
#    for the full 44.9s reference trajectory, ~8 min)
python -m proper_research.learning.scripts.offline_mpc_comparison \
  --full-checkpoint proper_research/learning/runs/mpc_surrogate_v1/full_model.pt \
  --cheap-checkpoint proper_research/learning/runs/mpc_surrogate_v1/cheap_model.pt \
  --max-control-steps 450 \
  --output proper_research/learning/runs/mpc_surrogate_v1/offline_mpc_comparison_full.json
```

## 11. Contact-aware extension (vessel-wall contact, `runs/contact_surrogate_v1/`)

Extends §10's no-contact Jacobian surrogate to the vessel-CONTACT model
(`plant_contact=True` throughout). Full forensic/provenance trail —
geometry resolution, equilibrium-branching check, FD-verification bugs
found and fixed — lives in
`runs/contact_provenance_v1/PROVENANCE_MANIFEST.md` (§1–§8 there); this
section summarizes the parts of that work that extend §10's structure.

### 11.1 Dataset and two bugs found during FD verification

Contact dataset built from the same `MPCEnvelopeSamplingConfig`
machinery as §10.2, with `plant_contact=True`. FD-verification against
fully re-solved equilibria (not assumed-converged labels) found and
fixed two bugs before the dataset could be trusted:

1. `optimizer_ftol` default (1e-8) too loose near contact — 77-95mm
   insertion nodes showed 93-111% FD-relative error at `ftol=1e-8`,
   falling to 0.5-2.5% at `ftol=1e-16`.
2. `MPCEnvelopeSamplingConfig.insertion_max_m` conflation — the dataset
   generator reused the QP's hard safety bound (0.2m) for the sampler's
   own envelope config too, generating "expanded" samples up to 194mm
   deep, including one actually penetrating the wall (`gap_min=-1654µm`).
   Fixed by letting the sampler's own 0.13m default apply, plus a
   defense-in-depth `gap_min<0` filter.

**Final FD numbers** (corrected dataset, n=345 train / 150 test): median
relative error 3.4% (train) / 4.3% (test); a genuine, NOT fully resolved
residual remains concentrated right at the `pen_switch=50µm`
contact-activation transition (10-70% error on ~1/3 of near-wall
checks) — flagged, not blended into training. See manifest §5 for the
full table.

### 11.2 Training: scratch vs. initialized from the no-contact checkpoint

Selected on validation data only: **initializing `cheap_model` from the
no-contact checkpoint (`mpc_surrogate_v1/cheap_model.pt`) wins**
(val MSE 0.343 vs. 0.368 from scratch). Checkpoint:
`runs/contact_surrogate_v1/cheap_model.pt`. See manifest §6.

### 11.3 Independent evaluation (train/val/untouched-test by trajectory)

5-way comparison, n=143 after excluding 7 samples with a near-singular
ground-truth Jacobian (a sampling artifact unrelated to contact, found
and excluded during this evaluation — see manifest §7):

| model | mean rel. error | median | wrong-direction frac. |
|---|---|---|---|
| `full_model` (224-dim) | 0.2605 | 0.1868 | 0.1349 |
| `cheap_contact_model` (61-dim) | 0.4774 | 0.2383 | 0.1069 |
| `no_contact_model_on_contact_data` | 0.6567 | 0.3319 | 0.0899 |
| `frozen_baseline` | 0.9140 | 0.7980 | — |
| `scheduled_baseline` (this trajectory only) | 0.1366 | 0.0856 | — |

The cheap contact model clearly beats the frozen and no-contact
baselines; it loses to a trajectory-specific lookup (expected). Error
rises monotonically with contact proximity (`free_far` median 0.155 →
`soft_contact_active` median 0.359). A real, unresolved weakness: one-
step displacement-error medians (~0.75mm) exceed the true one-step
displacement signal itself (~0.465mm) for both learned models — reported
as-is, not downplayed. See manifest §7.

### 11.4 Closed-loop test inside the real contact MPC (constraints ON)

**A harness bug was found and fixed here that also invalidated §10.6's
originally-reported numbers** — full account in manifest §8.1 and in
§10.6 above. Summary: the generic offline harness
(`simulate_time_parameterized_beam_output_mpc`) calls `controller.
solve(...)`, which `ExactQNZeroTaskNullspaceDelayAwareMPC` never
overrides (only `solve_delay_aware()` is overridden) — so every prior
run silently executed the wrong, non-delay-aware control law. With
`magnet_exclusion`/`tcp_workspace` enabled here, the resulting QP
row-count mismatch triggered OSQP "Problem data validation" errors on
nearly every tick and non-reproducible, bimodal results across runs.
Root-caused via direct instrumentation (confirmed `solve_delay_aware`
was never called), then fixed by driving the loop through
`DelayAwareOfflineControllerAdapter` instead — no shared production file
changed.

**Corrected result** (60 control steps, constraints ON, zero OSQP
errors): `runs/contact_surrogate_v1/offline_mpc_FIXED_final_60steps.json`:

| | ground_truth | learned_full | learned_cheap |
|---|---|---|---|
| infeasible ticks | 0/60 | 0/60 | 0/60 |
| mean beam position error | 0.734mm | 0.732mm | 0.884mm |
| final beam position error | 0.116mm | 0.144mm | 0.179mm |
| mean joint error | 0.604° | 0.694° | 0.813° |

As in §10.6, all three Jacobian sources track closely in closed loop;
the cheap model is modestly worse but by a smaller margin than §11.3's
open-loop Jacobian-accuracy gap would suggest. **Reported as an
observation only, per the standing instruction** — not evidence that
feedback "absorbs" the model's error without a separately demonstrated
mechanism.

### 11.5 Runtime benchmark (`runtime_benchmark_contact.json`)

Same harness as §10.5, run with `--plant-contact` and the contact
checkpoints:

| path | mean time/step | vs. live solve | vs. schedule lookup (production default) |
|---|---|---|---|
| live nonlinear solve | 64.9ms | 1x | — |
| schedule lookup (production default) | 0.00000021ms | 310,000x faster | 1x |
| frozen Jacobian | 0.000000075ms | 865,000x faster | — |
| `full_model` pipeline | 94.6ms | 0.69x (SLOWER) | 449,628x slower |
| `cheap_model` pipeline | 0.44ms | **147x faster** | 2,095x slower |

Same conclusion as §10.5: the production default (precomputed schedule
lookup) is already near-free and neither learned model beats it on raw
per-step speed. The `cheap_model`'s value is not needing a precomputed
schedule built offline in the first place — it would let the controller
relinearize online, cheaply, at contact transitions the schedule can't
anticipate; the `full_model` has no such case (slower than just solving
the real Jacobian) and remains an accuracy comparator only.

### 11.6 What this does and does not show

- **Contact mode is now covered by this phase's own dataset, training,
  evaluation, and closed-loop test** — §1-10 above remain NO-CONTACT
  only; this section (§11) is the contact-mode counterpart.
- **Only ONE contact-mode reference trajectory was tested** in closed
  loop (`vessel_NEW_2026-11-24_contact_checkpointed_trunc540`). No claim
  of generalization to other contact trajectories or geometries.
- **The near-wall FD-residual (§11.1) and the displacement-error
  weakness (§11.3) are both real and unresolved** — not claimed fixed by
  the closed-loop result in §11.4, which tests tracking accuracy on one
  trajectory, not label trustworthiness in general.
- **The `cheap_contact_model` is the only candidate with a runtime
  case** (147x faster than live solve); the `full_model` has none, same
  as §10.7's no-contact finding.
- **Nothing here was run on hardware.** RL remains paused throughout
  this phase; no RL policy was trained or touched.

### 11.7 Reproducing this

```bash
# 1. Generate the contact-mode dataset (plant_contact=True)
python -m proper_research.learning.scripts.generate_contact_jacobian_dataset \
  --output-dir proper_research/learning/runs/contact_envelope_v1

# 2. Train (scratch vs. initialized-from-no-contact, selects via val loss)
python -m proper_research.learning.scripts.train_contact_surrogate \
  --train-dataset proper_research/learning/runs/contact_envelope_v1/train.npz \
  --no-contact-checkpoint proper_research/learning/runs/mpc_surrogate_v1/cheap_model.pt \
  --output-dir proper_research/learning/runs/contact_surrogate_v1

# 3. Independent evaluation on the untouched test split
python -m proper_research.learning.scripts.evaluate_contact_surrogate \
  --test-dataset proper_research/learning/runs/contact_envelope_v1/test.npz \
  --full-checkpoint proper_research/learning/runs/contact_surrogate_v1/full_model.pt \
  --cheap-checkpoint proper_research/learning/runs/contact_surrogate_v1/cheap_model.pt \
  --output proper_research/learning/runs/contact_surrogate_v1/evaluation_report.json

# 4. Runtime benchmark
python -m proper_research.learning.scripts.benchmark_runtime \
  --full-checkpoint proper_research/learning/runs/contact_surrogate_v1/full_model.pt \
  --cheap-checkpoint proper_research/learning/runs/contact_surrogate_v1/cheap_model.pt \
  --plant-contact \
  --output proper_research/learning/runs/contact_surrogate_v1/runtime_benchmark_contact.json

# 5. Closed-loop comparison inside the real contact MPC (constraints ON)
python -m proper_research.learning.scripts.offline_mpc_comparison_contact \
  --full-checkpoint proper_research/learning/runs/contact_surrogate_v1/full_model.pt \
  --cheap-checkpoint proper_research/learning/runs/contact_surrogate_v1/cheap_model.pt \
  --max-control-steps 60 \
  --output proper_research/learning/runs/contact_surrogate_v1/offline_mpc_FIXED_final_60steps.json
```

## 12. Full-vessel-geometry-conditioned Jacobian model (`runs/geom_full_v1/`)

Replaces §11's two-feature `geom_nominal_clearance_m`/`geom_local_radius_m`
extension (explicitly judged insufficient as a general representation)
with the vessel's COMPLETE centreline/radius geometry. Full
forensic/provenance trail in `runs/contact_provenance_v1/
PROVENANCE_MANIFEST.md` §12; this section summarizes the result.

### 12.1 Geometry audit and representation

Confirmed by reading `contact.py` directly (not assumed): the contact
model's ONLY geometric input is a centreline polyline plus one radius
per point — a circular-cross-section lumen. This cannot represent an
arbitrary non-circular cross-section; stated explicitly, not glossed
over. A second limitation, caught empirically while building the
geometry sweep: this pipeline assumes a PLANAR vessel at a fixed
beam-base Z height (an existing safety guard refused an out-of-plane
test geometry) — "bend direction" in this pipeline's valid domain is
therefore left/right in-plane, not an arbitrary 3D direction.

Representation (`vessel_geometry.py`): up to 128 padded points per
vessel, each `[x, y, z, radius, arclength]` in the beam-base frame, with
a validity mask — physical scale, placement, bend direction, and radius
variation all preserved, nothing normalized away.

### 12.2 Architecture

A small per-point shared-weight MLP ("PointNet-lite") + masked mean/max
pooling + a small embedding head produces a 16-dim vessel embedding,
concatenated with the existing solve-free configuration features and
fed through the same 2-hidden-layer tanh MLP shape as the existing
cheap model (`geometry_jacobian_model.py`). Embedding is cached per
vessel; verified numerically EXACT against the uncached full forward
pass (two real normalization bugs caught and fixed first — see
manifest §12.2).

### 12.3 Dataset: 26-geometry bounded campaign

A small pilot (4 geometries) confirmed genuine geometry differentiation
and convergence before a bounded full campaign: 26 geometries (24
spanning bend angle/direction/location/radius/multi-bend + 2 held-out
extrapolation geometries), 28-30 MATCHED `(q, insertion)` configurations
solved against every geometry (one shared sample set, reused), **0
solve failures, 0 penetrating samples** across all 728 pooled samples.
Nothing silently discarded.

### 12.4 Result: does full geometry conditioning help?

**No — not with this architecture/dataset size/training budget.**
Leakage-resistant split (14 train / 5 val / 5 test geometries, by whole
geometry, frozen before any model selection; 2 extrapolation geometries
evaluated only), 3 seeds:

| variant | joint-col. rel. error (test, frozen) | insertion-col. rel. error (test) | wrong-direction frac. (test) |
|---|---|---|---|
| geometry-blind | **0.531 ± 0.028** | 0.425 ± 0.013 | **0.048** |
| 2-feature conditioned | 0.662 ± 0.030 | 0.362 ± 0.025 | 0.083 |
| full-geometry conditioned | 0.751 ± 0.057 | **0.310 ± 0.014** | 0.070 |
| frozen Jacobian (baseline) | 1.281 | 0.422 | 0.367 |
| zero Jacobian (baseline) | 1.000 | 1.000 | — |

All three learned models clearly beat both baselines, but MORE geometry
information monotonically WORSENS joint-column accuracy and
wrong-direction rate — consistent across held-out val, held-out test,
AND extrapolation geometries. The full-geometry model is not inert: a
matched-configuration probe confirms its prediction genuinely varies
across geometries (unlike the blind model's bit-identical output) with
a real, modest positive correlation (0.26–0.40) to true geometry-
dependence — but with only ~392 pooled training samples across 14
geometries, the added capacity's estimation variance outweighs the
partial true signal it captures. Per-geometry models (trained on only
their own ~20 samples) are worse still than every pooled variant. The
insertion column alone partially favors full-geometry conditioning —
a real, smaller, partially positive result not erased by the headline.

Cached per-query inference is ~16,000–27,000x faster than a live solve
(geometry encoding is a one-time, amortized cost per vessel) — latency
is not the obstacle here; accuracy is.

**Honest verdict**: this establishes that the model does NOT yet learn
a useful vessel-dependent Jacobian at this data scale — a genuine
negative result for the "bigger model must help" hypothesis, not a
failure to try. The most likely fixable cause is dataset size (14
geometries × ~28 samples is small for this architecture); independent
derivative validation at real-vessel hard contact samples remains the
least certain part of the whole pipeline (errors up to 157% at a
realistic step on some hard samples, near-perfect on others). See
manifest §12 for full tables, the matched-configuration/coordinate-
frame-consistency checks, and reproduction commands.

**Follow-up (§12.10)**: an external review correctly pointed out that a
near-zero minimum gap doesn't say whether contact is tip-only or extends
along the beam's STEM, and that "dataset size" was a stated hypothesis,
not a demonstrated cause. A bounded, read-only re-analysis (no new
solves) using the campaign's own saved per-node force/weight arrays,
correctly converted from force DENSITY to actual per-node force, found:
real, substantial, stem-contact-correlated Jacobian variation genuinely
exists in this dataset (128/728 samples are stem-contact by an explicit
threshold; a matched-radius check, varying ONLY lumen radius at fixed
centreline/configuration using geometries already in the campaign,
found Spearman r=0.52, p<1e-12, between stem-contact severity and how
much the true Jacobian changes across vessels) — but geometry-blind
still wins even restricted to the stem-contact-only test/val subset,
across all 3 seeds (0.76 vs. 1.11-1.15 joint-column error). So "the
vessels are too wide to ever matter" is refuted, while the dataset-size/
training-coverage/representation/optimization explanation remains live
and still open.

**Second follow-up (§12.11)**: corrected §12.10's statistics (the
matched-radius correlation is really 6 independent, consistent
within-group estimates, rho≈0.49–0.58, not one inflated pooled
p-value), then ran a capacity check (the architecture CAN fit a small
fixed set to 3.3% error in 3000 epochs — not an implementation bug) and
a new residual design: freeze an existing geometry-blind checkpoint,
train a geometry-conditioned head on `J_label − J_blind`, zero-
initialized so its prediction at epoch 0 is exactly the frozen baseline
(verified: 0.0 exactly, 3/3 seeds). The residual model matches or
marginally beats blind in every group and every contact-location
stratum (multi-seed) — a real improvement over the direct full-geometry
model, which stays worse than blind everywhere. But a matched-
configuration check shows why: its predicted cross-vessel variation is
~1000x smaller than the direct model's, and anti-correlated with the
true variation at all 4 configurations tested (−0.13 to −0.65) — it
wins mostly by shrinking toward the baseline, not by learning accurate
geometry-dependent corrections, and a bounded displacement-mm probe
actually ranks it worst of the three. This refines §12.9's finding
rather than reversing it: on this one bounded experiment, the residual
design did not score worse than blind — an empirical observation, not a
safety guarantee — but "not worse" is not "accurate," and whether the
model learns real vessel-dependent Jacobians is still answered no. (A
follow-up review also flagged that the capacity check only rules out a
broken forward/backward pass, not subtler generalization issues — see
manifest §12.11's correction note.)

**Third follow-up (§12.12)**: tests whether more TRAINING-CONFIG
coverage (not more geometries) fixes anything, in 3 predefined stages
(28 → 52 → 76 configs/geometry), fixed architectures. Generated 2072 new
contact solves across 74 new configs (26 existing geometries) and 2
brand-new, never-before-touched geometries (actual wall time 4h46m,
7–14x the proposed 20–40min estimate — stated plainly, not smoothed
over). Found and ran down an evaluation-set artifact first: the new
held-out configs happen to have ~2x larger true-Jacobian norms than the
original pool, for reasons unrelated to contact or kinematic
conditioning (checked both) — a real consequence of finite-sample
variance in wide-envelope uniform sampling, not a bug, but it means
absolute errors on the new held-out-config groups aren't comparable in
magnitude to earlier sections (the cross-model ranking still is). The
one clean, uninflated comparison (2 fresh geometries × the *original*
configs) shows blind and residual flat across all 3 stages (~0.47–0.56
joint error) while direct gets **monotonically worse** (0.65 → 0.81 →
0.95) as more training configs are added. A new full actuator-scaled
cross-vessel Jacobian-DIFFERENCE check (replacing §12.11's norm-only
proxy, as promised) confirms this from a second angle: direct is worse
than the "zero geometry-change" baseline at every stage and gets worse
with more coverage (1.34 → 1.40 → 1.75); residual stays statistically
indistinguishable from that same zero-change baseline throughout
(confirming the shrinkage finding, not reversing it), and its directional
(cosine-similarity) accuracy is weak-to-negative, turning actively
anti-correlated with the true cross-vessel displacement direction at the
final stage (−0.16). Bottom line, stated as directed even though it
isn't encouraging: more configuration coverage does not help — it leaves
blind/residual flat and makes direct conditioning measurably worse. The
study stops here, at the predefined stage 2, per the directive.

## Unsupported regions / deployment gaps (§1–9, superseded task)

- **Accuracy is not yet production-grade.** Early stopping + a quick
  hidden-dim sweep got the model past the frozen-Jacobian baseline
  (§6), but it is still a bounded first pass (~1,700 training samples,
  hidden_dim=64) and still trails the scheduled-Jacobian baseline by a
  wide margin on the one trajectory where that comparison is meaningful.
- **No placement generalization claim** — and on this task's final check,
  the model explicitly FAILS the (loose) distinct-placement sanity ratio
  (7.1x in-distribution RMSE, see §6). Do not deploy this checkpoint at a
  different beam-base mounting without regenerating data there.
- **FD-check coverage on held-out eval is thin** (5/428 samples) — the
  "trusted label" stratification is not yet statistically meaningful.
- **IK-failure rate on independent far samples is ~18%** — logged, not
  silently dropped, but means roughly a fifth of the "expanded" budget is
  spent on points that don't make it into the dataset.
- **Insertion dynamics time constant (RL env) is a placeholder**, not
  calibrated against real hardware.
- **The RL smoke test is a REINFORCE policy over ~150 bounded episodes**,
  not a converged controller.
- **Radius-max (350mm, "not too far") and the Z-fixed height are this
  session's own documented choices**, not independently specified —
  revisit if the real task needs a different envelope.
- Nothing here was used to tune, validate, or claim improved **hardware**
  control — all results are simulation-only.
