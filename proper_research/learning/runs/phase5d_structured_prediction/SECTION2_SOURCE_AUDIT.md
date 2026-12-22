# Phase 5D Section 2 — Source audit of the computational boundary

Repository: `/Users/jackhilton-jones/Proper-Research` (the only path this session has; the
directive's `/home/jack/Proper-Research` is not reachable here — same repo/branch
`rl_train`, HEAD `a2f872da...`). All paths below are repo-relative.

## 2.1 The corrected plant: p7, not state7, confirmed live

`proper_research/learning/phase3a_sim/plant.py`, `NonlinearFreeSpacePlant.solve()` (lines
81-112): `p7 = self.p7_from_state7(state7)` then `result = self.model.solve(p7, commit=...)`
— the nonlinear Cosserat beam solver receives the FK-derived magnet **pose** (`p7` =
`[magnet_pos_r(3), magnet_rotvec_r(3), insertion_m]`), never the raw joint vector `state7` =
`[q1..q6, insertion_m]`. This is the fix applied in Phase 3F
(`runs/phase3f_corrected_baseline/PHASE3F_MANIFEST.md`), confirmed still live by direct
reading of the current file (not assumed from the manifest). `p7_from_state7` calls
`self.adapter.magnet_transform(state7)` — the same production forward-kinematics adapter
used everywhere else, never reimplemented.

Separately, `generate_free_space_direct_dataset.py` (M3's Phase 2 training-data generator)
calls `model.solve(p7, ...)` **directly on the raw nonlinear model**, bypassing `plant.py`'s
wrapper entirely — so M3's training labels were never affected by the state7/p7 bug in the
first place (confirmed by reading the generator, not assumed). This matters for §2.6 below.

## 2.2 Action interface and units (unchanged, reused verbatim)

`phase3a_sim/state.py`: the 7-dim action is a **velocity**,
`u = [qdot_1..qdot_6 (rad/s), Ldot (m/s)]`, integrated at `CONTROL_PERIOD_S=0.1s` (10Hz).
`ActuatorLimits` (all real, deployed values, not invented): joint velocity ±0.10 rad/s, joint
acceleration ±0.40 rad/s² (rate-limited between ticks), insertion rate ±2.0e-3 m/s, insertion
range [-0.05, 0.20] m, TCP/magnet workspace box in **robot frame R**: x∈[0.2,1.1],
y∈[-1.2,-0.2], z∈[-0.3,0.7] m.

## 2.3 Commanded vs. realized joint configuration, and the delay queue

`phase3a_sim/delay_model.py`, `DelayAccumulator` — reused verbatim, not reimplemented:
- `c_hist[i]` = the **execution-C accumulator**, advanced every tick by that tick's chosen
  joint-velocity command: `c_{k+1} = c_k + dt * u_{q,0,k}`.
- **Six UR joints carry a 2-sample delay** (`DELAY_SAMPLES_JOINTS=2`): the command chosen at
  tick `k` only becomes the **physical** configuration realized by the plant at tick `k+2`
  (`q_phys_k = c_{k-2}`). `q_cmd`/`q_cmd_prev` fed to the delay-aware solve are `(c_k,
  c_{k-1})`.
- **Insertion is undelayed**: `L_phys_k = L_{k-1} + dt*u_{L,0,k-1}` — updated every tick, no
  accumulator/physical split.

This is the SAME bookkeeping the deployed delay-aware MPC and every Phase 5A-5C
component use; Phase 5D keeps it unchanged, per the directive's explicit instruction not to
replace it with instantaneous motion.

## 2.4 Frames (two, not one — confirmed from direct code reading, not assumed identical)

- **Robot frame R**: native frame of `ActuatorLimits`'s TCP/workspace box and of the real
  delay-aware MPC's `measured_beam_position`/`reference.desired_position_m`
  (`plant.py`'s own `point_base_to_r` docstring, citing `frame_transform_equivalence_test.py`).
- **Beam-base frame ("base")**: native frame of every Phase 1/2 learned model (M2/M3/M4),
  `BeamBaseFrame` (`feature_schema.py`): a fixed rigid transform
  `v_base = R_r_to_base^T @ (v_r - p0_ur_m)` for points, `R_r_to_base^T @ v_r` for
  (direction) vectors — confirmed as the exact transform Phase 5D's predictor must use for
  tip/magnet-position inputs, and its inverse (`point_base_to_r`) for any constraint check
  expressed in R.
- `PlantSolveResult` carries **both**: `tip_r_m`/`magnet_pos_r_m` (native solver output, frame
  R) and `tip_base_m`/`magnet_pos_base_m`/`magnet_moment_base` (frame "base", for the learned
  predictor only) — never silently converted, per the dataclass's own field comments.

## 2.5 Privileged vs. deployable: already separated by Phase 4A, reused directly

`phase4a_world_model/envs/observation_types.py` already implements exactly the 3-way split
the directive asks for, and this audit reuses it rather than re-deriving it:

| Category | Class | Fields (relevant subset) | Deployable? |
|---|---|---|---|
| A — observable | `ObservableState` | `q_meas_rad` (delayed, measured), `insertion_obs_m` (**commanded/integrated estimate, "never the true physical L"** — its own docstring), `magnet_pos_rel_base_m`, `dipole_dir_rel_base` (unit vector), `measured_tip_rel_base_m`, `previous_action`, `action_history` | **Yes** — "no field here depends on simulator-only ground truth... or any hidden domain-randomization parameter" |
| B — privileged | `PrivilegedState` | `node_positions_rel_base_m` (full shape), `true_insertion_m`, `true_tip_rel_base_m` (noiseless), `approx_curvature_per_m` (derived, not a literal solver-internal readout), `true_dynamics_params` (the episode's real stiffness/coupling scale) | **No** — training target / evaluation-only, by the class's own docstring |
| C — task | `TaskInfo` | `desired_tip_rel_base_m`, `reference_preview_rel_base_m`, `path_fraction_complete`, `tracking_error_mm` | Depends on a reference trajectory; kept out of the physical predictor's own input by design |

**`insertion_obs_m` is, confirmed, an open-loop commanded/integrated estimate, not a sensed
position** — consistent with Phase 3F Part 2's finding for the real hardware interface
(`AdvancerSink`, a pure command-integrator). This is the only "observable" field that could
silently carry a systematic real-world bias; Phase 5D (simulation-only) does not need to
correct for it, but the structured predictor's input contract is written to accept it as the
deployable insertion signal, not `true_insertion_m`.

**Decision for Phase 5D's predictor input**: use `ObservableState` fields only
(`magnet_pos_rel_base_m`, `dipole_dir_rel_base`, `insertion_obs_m`, `measured_tip_rel_base_m`)
plus the action/delay-propagated *next* magnet pose/insertion (computed from the SAME FK the
planner already uses, never a privileged shortcut). `PrivilegedState.true_tip_rel_base_m` is
used only as the **training target** (supervised regression label) and for **evaluation**,
never as a model input — matching the directive's explicit requirement.

## 2.6 Existing learned predictor (M3): already close to "structured," already measured, must be engaged with directly

`phase3a_sim/learned_predictor.py` — **M3 is not a naive black-box model**: its input
(`build_phys_input`) is already exactly FK-derived (`magnet_pos_base_mm(3)`,
`magnet_moment_base(3)`, `insertion_mm(1)`, zero nonlinear solves), and it predicts a
**residual correction added to the nominal straight-beam shape**, i.e. it already has
physical structure resembling what this directive asks for.

Phase 3F Part 5/6 (against the CORRECTED plant as ground truth, in-distribution for M3)
found M3 dramatically **worse** than the simple analytical Jacobian predictor at every tested
horizon (mean error ~5.7-7.0mm vs. the Jacobian's ~0.001-0.02mm) and unable to rank
candidates reliably (0% top-1 agreement vs. the Jacobian's 100%). **This is directly relevant
prior evidence that must be engaged with, not ignored**, per the directive's own instruction
not to assume "implicit FK learning" was the previous failure mode (M3 already used explicit
FK — and still failed badly).

**The decisive difference identified here, from Phase 3F's own numbers**: M3's absolute-shape
prediction (a stateless function of the *current* magnet config only) degrades badly, but
Phase 3F's own "measurement-anchored" variant of the *same frozen model*
(`p_hat = p_meas_k + f_theta(x_{k+h}) - f_theta(x_k)`, i.e. predicting a **difference** and
anchoring it to the current measurement) dropped H1 error from 0.3-10.6mm to 0.0-0.3mm —
roughly 30x better — using the identical network weights, only a different use of its output.
This is strong, already-measured evidence that the right **output structure** (predicting a
change relative to the current measured tip, not an absolute shape) is what was missing, not
that FK-based structure itself doesn't help. **Phase 5D's predictor is designed to train this
difference structure end-to-end** (direct target = next tip / tip displacement, given the
current measured tip as an input), rather than relying on post-hoc anchoring of a model
trained for a different (absolute) objective — directly testing the hypothesis Phase 3F's own
data raises, rather than repeating M3's setup unchanged.

(M3's anchored error still degrades with horizon — H15 0.1-3.3mm, H30 0.1-8.1mm — so this is
not assumed to fully solve multi-step rollout; it is the motivated starting point, re-tested
properly in §6/§7 below.)

## 2.7 Hardware observability classification (explicit answer to the directive's question)

| Signal | Observable on the intended hardware system? |
|---|---|
| `q_meas_rad` (joint encoders) | Yes |
| `insertion_obs_m` | Yes, but is a commanded/integrated estimate, not a direct position sensor reading (§2.5) |
| `magnet_pos_rel_base_m`, `dipole_dir_rel_base` | Yes — computed from `q_meas_rad`/`insertion_obs_m` via FK, same as the real controller already does |
| `measured_tip_rel_base_m` | Yes, via the existing camera/vision pipeline (same source the real delay-aware MPC and Phase 3F's `camera_vision_age_s` field already model) |
| `previous_action`/`action_history` | Yes (software-logged) |
| `node_positions_rel_base_m` (full shape), `true_insertion_m`, `true_tip_rel_base_m`, `approx_curvature_per_m`, `true_dynamics_params` | **No** — simulator-only; `PrivilegedState`'s own docstring |
| `desired_tip_rel_base_m`/reference preview | Yes in the sense that the reference is a user-specified target, not a measurement — but it is never a *physical* measurement and is kept in Category C, separate from the physical predictor |

## 2.8 Reward-relevant history (reused from Phase 5C's audited V2 reward, unchanged)

Confirmed from `phase5b_constrained_tdmpc2/envs/reward.py` / `guidewire_env.py` (both read
during the Phase 5C audit, re-confirmed live, unchanged here): V2's reward needs
`prev_action` (smoothness term), `prev_insertion_m` (progress term), and
`episode_mean_tracking_error_mm` (an accumulating running mean, `tracking_err_sum` /
`tracking_err_count`, both part of `GuidewireTrackingEnv.save_state()`/`restore_state()`,
confirmed bit-exact-restorable for 3 of these 4 history fields in the Phase 5C audit's
Section 4). Phase 5D's planner/objective reuses these same three history quantities
explicitly (§5), never reconstructing them differently.

## 2.9 Mechanical-property adaptation infrastructure (exists, unused in Phase 5A–5C)

`phase4a_world_model/envs/dynamics_randomization.py` already defines three environment
configs: `ENVIRONMENT_A_NOMINAL` (fixed `stiffness_scale=1.0`, `magnetic_coupling_scale=1.0`
— the ONLY one used anywhere in Phase 5A/5B/5C), `ENVIRONMENT_B_EPISODE_LEVEL` (both scales
randomized ±30% per episode), `ENVIRONMENT_C_WITHIN_EPISODE` (a mid-episode step-change,
`within_episode_change_tick=60`, to a deliberately lower post-change stiffness). Neither B nor
C has been exercised by any Phase 5 component to date. `true_dynamics_params` is already
logged in `PrivilegedState` whenever randomization is active, giving a ready-made ground truth
for a future adaptation study — this is the concrete, already-built starting point for the
directive's eventual mechanical-adaptation goal (answered fully in the Section 10 manifest's
question 6).

## 2.10 Insertion coverage — reported, not assumed

Phase 5D is simulation-only per the directive; the 25-90mm range named in the directive is
reported as a target coverage window to check against generated data (§4), not assumed to be
what any existing task or dataset already exercises. `ActuatorLimits.insertion_max_m=0.20m`
permits up to 200mm; the `fixed_target_regulation` benchmark task used throughout Phase 5C
starts near a specific insertion value documented in `SECTION2_BENCHMARK_VERIFICATION.md`
(phase5c_tdmpc2_v1) — actual coverage of the 25-90mm band by any dataset used here is measured
and reported explicitly in §4, not asserted here.

## 2.11 The documented teacher — identity, restated precisely (no mislabeling)

Per the Phase 5C audit (`SECTION2_BENCHMARK_VERIFICATION.md`): the "teacher" used throughout
Phase 5B/5C/5D is `AnalyticalLinearizedMPCBaseline` — an 8-candidate discrete search
(hold/mpc≡hold/zero/3 random perturbations/2 fixed wrist-reorientation alternatives), scored
by a **fresh per-tick local-Jacobian linearization** re-derived from the real plant each
decision, with simple per-candidate feasibility filtering and a zero-action fallback. It is
**not** the deployed, OSQP-based, disturbance-estimating `delay_aware_mpc.py` QP controller —
confirmed by that module never importing `controllers.mpc_delay_aware`. Phase 5D continues to
call this component "the analytical teacher" / "the documented teacher," never "the production
QP controller."

## 2.12 No existing transition dataset qualifies for direct reuse

Searched `proper_research/learning/runs/` for a persisted *action-conditioned transition*
dataset (observation, action, next-observation, reward) compatible with the corrected plant
and the free-space-only, V2-reward task used by Phase 5B/5C: none exists. `free_space_v1`
(M3's own training set) is a **static** pose→shape dataset with no actions/dynamics/episodes.
`contact_envelope_*` datasets are contact-regime (explicitly out of scope here). Phase 5B/5C's
TD-MPC2 training used an in-memory `SequenceReplayBuffer` that was never persisted to disk.
**Conclusion**: a small, explicitly bounded set of fresh transitions must be generated against
the corrected simulator for supervised training (§4) — not a large new campaign (Phase 2's
scale), and the directive's "small verification rollouts are permitted" is read, given no
alternative data source exists, as covering this bounded generation step; its size and
justification are stated explicitly in §4, not left implicit.

## Task status

Task #197 complete. Proceeding to §3 (structured predictor implementation).
