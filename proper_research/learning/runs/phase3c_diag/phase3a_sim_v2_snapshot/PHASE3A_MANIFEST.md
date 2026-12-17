# Phase 3A manifest — free-space hybrid analytical-MPC + model-based-RL simulation platform

Directive: 2026-12-13, "Phase 3A — Develop a free-space hybrid MPC and
model-based reinforcement learning simulation platform." Contact
disabled throughout. No vessel-conditioned learning, hardware execution,
production-controller modification, or RL policy/value training (the
directive stops after this phase). All Phase 1/2 datasets, checkpoints,
and production settings are unmodified; everything here is additive.

## 1–2. Architecture (`phase3a_sim/`)

Three independently-selectable components, exactly as specified:

- **A — nonlinear reference plant** (`plant.py`): `NonlinearFreeSpacePlant`,
  built from the real `resolve_experiment(plant_contact=False)` model.
  Returns tip/node positions in BOTH robot frame R (native solver output,
  `tip_r_m`) and beam-base frame (`tip_base_m`, via the Phase 1/2
  convention) — see the frame-bug note below for why both are needed.
- **B — existing analytical predictive model** (`analytical_predictor.py`):
  the REAL `StagewiseTaskNullspaceDelayAwareMPC.solve_delay_aware()`
  path (never the generic undelayed `.solve()`), with the frozen
  production config: `dt=0.1s`, `N=15`, `gamma=0.0`, `R=700×R0`,
  `delay_samples=2`, `beta_d=1.0`, and the REAL deployed
  `joint_acceleration_limit_rad_s2=0.4` (confirmed from a real logged
  run's `summary.json`; deliberately NOT
  `replay_common.build_mpc_config`'s own convenience default of `0.5`).
  The existing analytical Jacobian is preserved as-is and never replaced
  by M3's autodiff Jacobian.
- **C — learned nonlinear predictive model** (`learned_predictor.py`):
  the Phase 2 M3 free-space deformation-residual checkpoint
  (`runs/free_space_v1/M3_phys_seed0.pt`) as primary; M4 loadable for
  comparison but not exercised in this phase's scripts. Never generates
  its own reference evaluation labels — every comparison in this phase
  scores the learned predictor against the plant, never against itself.

## 3–4. Environment interface and state (`env.py`, `state.py`, `constraints.py`)

`FreeSpaceMPCEnv`: `reset(seed)`, `step(action)`, `get_state()` /
`restore_state()`, `predict_sequence(seq, predictor, anchor)` (read-only;
verified non-mutating in `test_env_regression.py`'s test 4),
`evaluate_candidate_sequence(seq, reference_positions_base_m)` (identical
cost under all four evaluators), deterministic seeding, episode
termination (`solver infeasible`, never hit in any run here) and
truncation (end of reference path).

State distinguishes: simulator-only ground truth (`GroundTruthState` —
full node positions, magnet moment direction, warm-start-adjacent
internals); controller-visible (`ControllerObservation` — exactly the 7
arguments `solve_delay_aware` takes); learned-predictor input
(`LearnedPredictorInput` — the 7-dim physical state, beam-base frame);
RL observation (`RLObservation` — both tip frames, reference preview,
constraint margins, path fraction). Unmeasurable simulator-only state
(full node positions, raw magnet moment) is never silently exposed to
the controller or learned-predictor inputs.

**Critical frame-convention bug caught before any run**: the real
controller's `measured_beam_position` and the reference's
`desired_position_m` are natively ROBOT FRAME R, not beam-base frame
(the convention used throughout Phase 1/2's learned-model work).
Confirmed from `frame_transform_equivalence_test.py`'s own docstring.
Fixed by carrying both frames end-to-end (`tip_r_m` for the controller
and reference comparisons, `tip_base_m` for the learned predictor) with
an explicit `point_base_to_r`/`point_to_base` conversion rather than
silently picking one.

## 5–6. Action space and delay model (`delay_model.py`, `state.py`)

Action: `u_k=[q̇_1..q̇_6, L̇]ᵀ`, a VELOCITY (rad/s / m/s), confirmed from
the delay-prediction matrices' own role (`c_{j+1}=c_j+dt·u_q`), not a
per-tick position increment. Hard limits reused verbatim from the real
deployed run (not helper defaults): `joint_velocity_limit_rad_s=0.1`,
`joint_acceleration_limit_rad_s2=0.4`, `insertion_rate_limit_m_s=0.002`,
workspace box `[0.2,-1.2,-0.3]`–`[1.1,-0.2,0.7]` m (robot frame).

Delay model reused directly from `prediction.py` (standalone,
independently unit-tested), NOT reimplemented: 2-sample delay for the 6
UR joints, insertion undelayed. The original `rl_env.py`'s instantaneous-
joint-dynamics + uncalibrated insertion-lag placeholder were explicitly
NOT carried forward (confirmed obsolete per directive step 6).

Deterministic tests (`test_delay_model.py`, all pass): a joint command's
first physical effect is exactly at tick 3 (`q_phys` unchanged at ticks
1–2, equals `q0 + dt·u` — one tick's worth, not three — at tick 3);
insertion moves on the SAME tick its rate is commanded (undelayed); the
accumulator's `q_cmd`/`q_cmd_prev` pair matches the real system's own
`reconstruct_solve_inputs` convention exactly.

## 7. Trajectory selection and provenance

Selected: `rectangle_10x15mm_skipglobal_basecorrected_2026-11-03`
(213 samples, `dt≈0.1s`, purely kinematic / no vessel file / zero
wall-avoidance gain — confirmed free-space). **Not** the originally-named
`..._2026-09-12` plan CONTROLLER_JUSTIFICATION.md's live evidence cites —
see the provenance catch above: that plan is 145mm/-50mm/-23mm
inconsistent with this repository's CURRENT model calibration even
though it matched perfectly (0.0mm) at its own planning time, while the
`_basecorrected_` variant matches the current model to ~0.2mm. The
Jacobian schedule for the `_basecorrected_` plan was rebuilt from
scratch (95.5s, cached at
`runs/phase3a_v1/rectangle_basecorrected_schedule_nocontact.npy`,
shape (213,3,7)) — the one built against the stale Sept-12 plan was
deleted, not reused. Flower/straight/magnet-reorientation trajectories
were NOT attempted this phase, per the directive's "start with one
verified trajectory."

## 8. Analytical MPC baseline (`scripts/run_mpc_baseline.py`, `runs/phase3a_v1/mpc_baseline_report.json`)

Full 212-tick closed-loop run through the real `solve_delay_aware()` path:

| metric | value |
|---|---|
| path completion | 100% (212/212) |
| tracking RMSE | 9.08 mm |
| tracking mean | 6.52 mm |
| tracking max | 17.66 mm |
| tracking final | 17.31 mm |
| tracking p95 | 16.55 mm |
| solver infeasible | 0 / 212 (0%) |
| MPC solve time | mean 3.3ms, p95 5.6ms, max 39.0ms (all ≪100ms budget) |
| command smoothness (RMS Δu) | 0.0108 |
| min TCP workspace margin | −0.333 m (violated late in the run) |
| min joint/insertion box margin | 0.075 (never violated) |
| wall time, 212 ticks | 6.1 s |

**Posture-drift finding.** Tracking is near-perfect (<0.3mm) and the
max joint deviation from the reference posture stays <1° for roughly
the first 90 ticks — consistent with the live hardware's own ~1mm-scale
final accuracy on a similar plan. From tick ~90 onward, tracking error
and joint-posture deviation both grow roughly monotonically: by tick 160
the max joint deviation is >30° and the TCP margin has gone negative;
by the end, tip error has reached ~17mm. The controller's OWN internal
`first_predicted_beam_error_m` diagnostic tracks this growth almost
exactly (e.g. 11.3mm internal vs 12.5mm realized at tick 160),
confirming the controller is not being fed bad/inconsistent state — it
is faithfully optimizing its own (2D in-plane) task cost while posture
drifts through the redundant/out-of-plane directions that `gamma=0`'s
pure-nullspace cost does not strongly constrain over many ticks.

**Isolation check**: rebuilding the SAME rollout with `gamma=1`
(isotropic, M0-equivalent full-state cost) bounds the drift instead of
letting it grow unboundedly — max joint deviation plateaus around
10–15° (vs >30° and still climbing for `gamma=0`) and tip error
plateaus around 10–11mm (vs 17mm and still climbing). This rules out a
simulation bug: the effect responds to the `gamma` knob in exactly the
expected direction, and it was never visible in the existing evidence
base because that evidence is single-tick counterfactual replay against
real (never-diverging) historical states — this is the first test of
the real controller as a genuine, un-anchored, multi-tick rollout.

This is reported as found, including the plan-provenance fix and the
drift finding, per standing instruction to report results honestly even
when negative.

## 9. Learned (M3) prediction interface (`learned_predictor.py`, `scripts/run_learned_prediction_horizons.py`, `runs/phase3a_v1/learned_prediction_horizons_report.json`)

Both absolute (`p̂=f_θ(x)`) and measurement-anchored
(`p̂=p_meas+f_θ(x_{k+h})-f_θ(x_k)`) prediction implemented, batched
across the horizon, at 7 representative ticks (spanning the well-tracked
and drifted regimes above) × horizons {1,3,5,10,15,30}:

| horizon | mean abs error (mm) | mean anchored error (mm) | anchoring helps |
|---|---|---|---|
| 1 | 4.31 | 0.46 | 100% |
| 3 | 4.59 | 1.51 | 100% |
| 5 | 4.97 | 2.43 | 100% |
| 10 | 5.25 | 3.96 | 86% |
| 15 | 4.86 | 3.82 | 71% |
| 30 | 4.73 | 3.72 | 71% |

Anchoring helps at every horizon tested, most dramatically short-horizon
(~10× at H1), still meaningfully at H30 (~20% reduction). Absolute error
is dominated by HOW FAR the queried state is from the reference/Phase-2-
validated region (ticks in the drifted regime show 5–15mm absolute
error vs <1mm in the well-tracked regime) — a property of the state
being queried, not of the horizon itself.

## 10. Candidate-action ranking (`candidates.py`, `scripts/run_candidate_ranking.py`, `runs/phase3a_v1/candidate_ranking_report.json`)

8 candidates per tick (MPC's own solution, hold, zero, 3 bounded
perturbations of the MPC solution, 2 alternative wrist-orientation
sequences) × 7 representative ticks × horizon 10, evaluated under all
four predictors with an IDENTICAL cost (summed squared beam-base tip
error against the same reference window, zero control-effort weight in
this pilot):

| evaluator | top-1 agreement w/ plant | mean Spearman ρ vs plant | mean cost regret (m²) | mean inference time |
|---|---|---|---|---|
| analytical | 14.3% | 0.221 | 2.80×10⁻⁵ | 1.2 ms |
| learned (absolute) | 42.9% | 0.207 | 2.56×10⁻⁵ | 2.2 ms |
| learned (anchored) | 28.6% | 0.296 | 2.45×10⁻⁵ | 2.1 ms |
| plant (ground truth) | — | — | — | 280.6 ms |

No evaluator — including the existing, previously-trusted analytical
predictor — reliably identifies the plant's own best candidate on this
bounded pilot; the analytical predictor's top-1 agreement is in fact the
lowest of the three. Rank correlation is weak-to-moderate and similar
across all three. Cost regret (the real penalty for trusting the wrong
evaluator's choice) is small and similar across all three, because
candidate costs cluster closely at this horizon/actuator-limit scale —
so the low agreement numbers mostly reflect near-ties among similarly-
good candidates here, not large practical mistakes, in this specific
pilot (short horizon, modest-authority candidates, only 7 states). This
should NOT be read as "any predictor is fine" — it means the ranking
question needs a harsher pilot (longer horizons, larger/more diverse
candidate perturbations, more states including some the baseline run
never visits) before a conclusion either way. The plant is ~230× slower
than either fast predictor, confirming it is unusable as an in-the-loop
evaluator at RL-training scale.

## 11–12. Reward interface and transition pilot (`reward.py`, `transitions.py`, `scripts/run_transition_pilot.py`)

`ConfigurableReward` implements
`r_k=-w_e·e_k²-w_u‖u_k‖²-w_du‖Δu_k‖²+w_p·ds_k` with documented physical
scales (0.5mm position-error scale matching the real MPC's own `Q_p`;
control/rate terms normalized by the real actuator limits). Progress
`ds_k` is credited only up to the reference's own monotonic arc-length
coordinate reached so far (`ConfigurableReward._progress_m`), so it
cannot be farmed by `control_index` advancing without real path
progress — verified in `test_env_regression.py`'s test 5 (calling the
reward twice at the same index credits no additional progress).
Constraints (`constraints.py`) are enforced independently of reward
penalties (hard clipping in `ActuatorLimits.clip_velocity`, margin
reporting in `RLObservation`), not as soft reward terms. No reward
tuning or policy/value-function training was performed, per the
directive.

Transition pilot: 2 episodes × 40 ticks under the production MPC as the
acting policy, `Transition` dataclass carrying
`(s_k,u_k,r_k,s_{k+1},terminated,truncated)` plus
`reference_preview_positions_m`, `control_index`, `path_fraction_complete`,
and `trajectory_id`/`episode_id` for future leakage-resistant splitting.
80 transitions written and read back byte-for-byte verified
(`runs/phase3a_v1/transition_pilot.jsonl`).

## 13. Verification

All of the following pass (`scripts/test_delay_model.py`,
`scripts/test_env_regression.py`): reset reproducibility; command-history
initialization; delay propagation (first-effect-at-tick-3); action/
observation dimensions; constraint enforcement (oversized actions
clipped before use); prediction without environment mutation (learned,
analytical, and plant predictors all checked); reward calculation
(finite, decomposed, progress not double-counted at a fixed index);
episode completion (clean truncation at exactly 212 ticks, never a
false `terminated=True` — the solver stayed feasible for the entire
run); transition persistence/read-back. Learned-network inference
without a nonlinear beam solve is implicit in every `predictor="learned"`
call (no plant solve occurs on that path — confirmed by code inspection
of `learned_predictor.py` and by the measured inference-time gap, 2ms
vs 280ms, in §10's table).

## 14. Deliverables

All produced and listed above: reproducible scripts under
`phase3a_sim/scripts/`; this manifest + the `learning/README.md` §15
summary; exact state/action definitions (`state.py`); analytical MPC
baseline results (§8); learned-prediction comparisons (§9); candidate-
ranking results (§10); runtime/computational-cost measurements
(embedded throughout §8–10); a small verified RL transition dataset
(§12); the recommended next-phase design (§15, Q6 below). The bounded
pilot → measured cost → extend pattern was followed throughout (schedule
build timed before use; baseline run timed before the candidate-ranking
study was sized; candidate-ranking study deliberately kept to 7 states ×
8 candidates given the plant's measured 280ms/evaluation cost).

## 15. Final research questions

**(1) Can the existing MPC be reproduced faithfully in the new free-space
simulation environment?** Structurally yes — the real `solve_delay_aware()`
path, frozen production config, and real hard limits reproduce near-
perfect tracking (<0.3mm) for the first ~90 ticks, matching the live
hardware's own accuracy scale. But running it as a genuine, un-anchored,
multi-tick rollout (impossible with the existing single-tick-replay
evidence base) reveals a real posture-drift limitation: tracking error
and joint-posture deviation grow from tick ~90 onward to ~17mm / >30°
by the end of a 212-tick run, with the TCP workspace margin eventually
violated. A `gamma=1` comparison confirms this is a genuine property of
the `gamma=0` nullspace-cost design under long rollouts, not a bug.

**(2) Can M3 predict future beam-tip movements usefully over an MPC
horizon?** Its ABSOLUTE accuracy is state-dependent: <1mm in states close
to the reference/Phase-2-validated region, degrading to 5–15mm once the
queried state has drifted (per Q1) far from that region. It does not
degrade sharply with HORIZON LENGTH itself (H1 vs H30 absolute error is
similar, ~4.3–5.3mm averaged across all 7 states) — the dominant factor
is how far the state is from the training distribution, not how many
ticks ahead the prediction reaches.

**(3) Does measurement anchoring improve future prediction accuracy?**
Yes, clearly and consistently: 100% of trials improve at horizons 1–5,
71–86% at horizons 10–30; the improvement is largest at short horizons
(~10× at H1) and still meaningful at H30 (~20%).

**(4) Can the learned model distinguish good actuator sequences from
poor ones?** Not yet demonstrated reliably on this bounded pilot: top-1
agreement with the nonlinear plant is 43% (absolute) / 29% (anchored),
and rank correlation is weak-to-moderate (0.21/0.30). Notably, the
EXISTING analytical predictor does no better (14% agreement, 0.22 ρ) —
this is not a learned-model-specific weakness. The practical cost of the
disagreement (regret) is small in this pilot because candidates' true
costs are close together at the tested horizon/actuator scale, so this
should be read as "not yet validated," not "fails."

**(5) Can the learned model provide useful nonlinear lookahead despite
its unreliable local derivative?** Not yet conclusively shown either way
by the ranking numbers in (4) — both the learned and analytical
predictors are similarly weak rankers in this pilot. What IS clearly
demonstrated is a large, consistent computational advantage (~130×
faster than the plant) that would matter for any future training loop
if ranking fidelity can be improved with a harsher pilot (longer
horizons, more diverse/larger candidate sets, states covering more of
the rollout's later/drifted regime).

**(6) Is the environment ready for reinforcement-learning value-function
training?** The PLUMBING is ready and verified (§13): the interface,
delay model, reward, constraint enforcement, and transition pipeline all
pass their regression tests. The MODEL VALIDITY is not yet ready: (a)
the Q1 posture-drift finding means naive rollouts under the production
policy visit states increasingly far from where M3 was validated in
Phase 2, so a value function trained on such rollouts would be learning
over a shifted distribution; (b) the Q4 ranking-agreement numbers are
not yet strong enough to trust the learned model's cost landscape as a
value-function surrogate without a harsher validation pass. Recommended
next step before any training: re-run the candidate-ranking study (§10)
with longer horizons and a larger/more adversarial candidate set,
specifically including states drawn from the drifted (tick >90) regime,
to determine whether ranking fidelity is recoverable there or is itself
degraded by the same distribution-shift mechanism as (2).

**(7) What is the remaining computational bottleneck?** The nonlinear
plant solve — ~230× slower than either fast predictor per 10-step-
horizon evaluation (280ms vs 1–2ms), and the one-time Jacobian-schedule
build took 95.5s for a 213-sample plan. The plant is unaffordable as an
in-the-loop ground-truth evaluator at RL-training scale; both the
analytical and learned predictors are fast enough, pending the Q4/Q6
ranking-fidelity validation before either is trusted as a reward/value
surrogate.
