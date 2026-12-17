# Phase 4B Section 2 — Audit of the Phase 4A implementation

Read in full: `recursive_rollout.py`, `analytical_jacobian_baseline.py`, `transition_models.py`, `train_models.py`, `section16_adaptation_experiment.py`, `world_model_env.py`, `dynamics_randomization.py`. Exact line numbers cited below are from the files as they stood when Phase 4A finished (unmodified by Phase 4B; Phase 4B adds new files rather than editing these in place, so this audit remains reproducible against the original code).

## 2.1 Per-model information access

| Question | Model A (analytical) | Model B (learned) | Model C (residual) | Model D (adaptive residual) | recursive_gain_bias |
|---|---|---|---|---|---|
| Measured joints (`q_meas_rad`) | via nominal-term `state7` | input feature | input feature | input feature + history | via nominal-term `state7` |
| Insertion used for nominal physics | **`tr.privileged.true_insertion_m`** (see 2.2 — CONFIRMED BUG) | n/a (no nominal term) | **`true_insertion_m`** | **`true_insertion_m`** | **`true_insertion_m`** |
| Insertion used as model input feature | n/a | `insertion_obs_m` (observable, correct) | `insertion_obs_m` | `insertion_obs_m` + history | n/a |
| Measured vs. predicted tip, one-step training | n/a | `tr.observable.measured_tip_rel_base_m` (ground truth at tick k — correct for one-step) | same | same | n/a |
| Measured vs. predicted tip, Section-15 open-loop rollout | n/a (frozen Jacobian, no tip input) | **own recursive prediction** (`tip_pred`, correct for open-loop) | same | same | n/a (frozen Jacobian) |
| Measured vs. predicted tip, Section-16 "adaptation" rollout | n/a | **own recursive prediction**, same as open-loop — **not corrected with real measurements, see 2.3** | same | same | **real measured tip every tick** (`true_delta`) |
| True hidden stiffness/magnetic-coupling | never (nominal Jacobian always computed on an unrandomized plant copy — verified correct) | never (not an input) | never | never | never |
| GRU history content, Section 15 (open-loop) | n/a | n/a | n/a | model's own `pred_delta - nominal_delta` (correct — no future measurement exists in Protocol A) | n/a |
| GRU history content, Section 16 ("adaptation") | n/a | n/a | n/a | **model's own `pred_delta - nominal_delta`, NOT `true_delta - nominal_delta`** — see 2.3 | n/a (not a GRU; uses its own online gain/bias state, updated with real `true_delta` every tick) |

## 2.2 CONFIRMED BUG #1 — the analytical nominal term uses privileged (true) insertion, not the observable estimate

`recursive_rollout.py:43-44,71-72`, `train_models.py:54,60-61`, `section16_adaptation_experiment.py:59,94-95,120-121` — every single site that builds `state7` for the Jacobian-based nominal-physics prediction uses `tr.privileged.true_insertion_m` (or `priv.true_insertion_m`), never `tr.observable.insertion_obs_m` (or `obs.insertion_obs_m`). `true_insertion_m` is the exact physical insertion the beam solver used; `insertion_obs_m` is `true_L * insertion_transmission_gain + insertion_estimation_bias_m + noise` (`world_model_env.py`'s `_build_observation`) — the quantity a real deployed controller would actually have.

In dynamics family A (nominal), `insertion_transmission_gain=1.0`, `insertion_estimation_bias_m=0.0`, noise=0, so `true_insertion_m == insertion_obs_m` exactly and this bug has **zero effect** on any dyn=A result. In dynamics families B and C, the configured ranges (`insertion_transmission_gain` 0.9-1.1x, `insertion_estimation_bias_m` ±3mm, `insertion_estimation_noise_std_m` 0.3-0.5mm) mean the two can differ by several mm, which plausibly contributes a non-negligible, previously unquantified amount to Model A/C/D's reported errors on domain-randomized episodes specifically — in the WRONG direction for honest comparison (it gives the "nominal physics" term information a real deployment would not have). **This contradicts Phase 4A's own manifest claim** ("Model C/D's analytical nominal term is deliberately computed on an unrandomized plant... mirrors what a real deployed analytical controller would compute") for the insertion channel specifically, even though it is correct for the stiffness/coupling channels (verified separately, see 2.4).

**Fix implemented in Phase 4B** (`models/causal_baselines.py`, `scripts/*`): all new Phase 4B code builds the nominal-term `state7` from `insertion_obs_m`, never `true_insertion_m`. The original Phase 4A files are left unmodified (historical reproducibility preserved); this note plus the magnitude-of-effect measurement (Section 3 below) is the additive correction.

## 2.3 CONFIRMED BUG #2 — Section 16's "adaptation" experiment never gave Models B/C/D a real post-change measurement (the single most important finding of this audit)

`section16_adaptation_experiment.py`'s `rollout_and_score` (used for Models A/B/C/D) builds the GRU/history entry as:
```python
resid = pred_delta - nominal_delta   # the MODEL'S OWN prediction residual
hist_buf.append(np.concatenate([obs_action, resid]).astype(np.float32))
```
This is **exactly the same open-loop mechanism used in Section 15** (`recursive_rollout.py`'s `rollout_torch_model`, where it is correct and intentional — Protocol A must never see future ground truth). But Section 16 is supposed to test **online adaptation**: a real deployment would receive a genuine new tip measurement every ~100ms and could compare it against its own prior prediction to detect that something changed. `rollout_and_score` never does this — `tip_pred` only ever accumulates the model's **own** predicted deltas, the same way it would in pure open-loop, for the model's **entire 100-tick rollout**, change or no change.

Compare `rollout_gain_bias` (same file): `corrector.update(nominal_delta, true_delta)` where `true_delta = r["next_observable"].measured_tip_rel_base_m - r["observable"].measured_tip_rel_base_m"` — the **actual simulated ground truth** at every tick. The recursive gain/bias baseline is therefore the *only* model in Phase 4A's Section 16 experiment that ever received a real measurement after tick 0.

**This is sufficient by itself to explain Phase 4A's finding that "no neural model shows a change-locked adaptation signal distinguishable from the no-change control."** Models B, C, and D were run in pure open-loop for the full episode in *every* condition (stiffen/soften/no-change) — there is no causal mechanism by which they *could* detect the hidden change, because they never see the real tip position after tick 0. The earlier interpretation ("the physics-residual models' own compounding-error problem swamps the adaptation signal") is not wrong about the compounding-error problem (independently confirmed via Section 15 and the no-change control, which remains valid evidence that B/C/D compound badly even in pure open-loop), but it is an incomplete explanation for the *adaptation* question specifically: the experiment never gave the adaptive model any evidence to adapt to. Section 16's conclusions #4 and #5 in `PHASE4A_MANIFEST.md` are corrected to reflect this in `PHASE4A_MANIFEST.md`'s new "Phase 4B corrections" appendix.

**Fix implemented in Phase 4B**: `scripts/protocol_b_online_adaptation.py` implements a genuine Protocol B where, every tick, every model (B, C, D) receives the actual simulated tip measurement, computes its own prediction error against it, and — for Model D — appends the **true** residual (`true_delta - nominal_delta`) to its history buffer before the next prediction, exactly matching what `recursive_gain_bias` already does. Protocol A (pure open-loop, Section 15 only) is kept, corrected only for the insertion-leak bug (2.2) and the constant-displacement bug (2.5 / Section 3 below), as the honest "no future information at all" baseline it was always meant to be.

## 2.4 Verified correct: stiffness/magnetic-coupling direction and blindness

- `DynamicsOverrideContext` wraps `model.Kinv_fun` (compliance) and scales `model.m_body` — both act only on the live plant used to generate data/evaluate ground truth; the SEPARATE plant instance used for the analytical nominal term (`build_episode_linearizations` in `train_models.py`, `linearize()` calls in all eval scripts) is always constructed fresh with no override applied. Grepped every call site: confirmed no nominal-term computation ever touches a randomized plant.
- Direction check (new, this phase): tip lateral (Y,Z) deflection magnitude at a moderately-bent test state7, varying `stiffness_scale` alone: 0.4x -> 11.79mm, 0.7x -> 9.07mm, 1.0x -> 7.34mm, 1.5x -> 5.55mm, 2.5x -> 3.72mm. Monotonically decreasing with increasing stiffness — the **physically correct direction** (stiffer = less deflection). `stiffness_scale` is confirmed correctly named and correctly signed.
- `insertion_transmission_gain` / `insertion_estimation_bias_m`: confirmed (via `world_model_env.py:_build_observation`, re-read this phase) to modify **only** the `insertion_obs_m` observable field; `true_L` (which becomes `priv.true_insertion_m` and drives the actual beam solve) is never touched by these parameters. This **is** correctly described as an observation bias in Phase 4A's own manifest (Section 8 table) — not a bug, confirmed, not corrected.

## 2.5 Constant-displacement baseline — see Section 3 below (its own dedicated investigation).

## 2.6 GRU/context mechanics

`ContextEncoderGRU.forward` (`transition_models.py`) calls `self.gru(history)` with no explicit initial hidden state — PyTorch defaults this to all-zeros for every call. Because every tick's forward pass re-encodes the **entire current 5-step window** from a zero-initialized GRU (rather than carrying a persistent hidden state forward tick-to-tick), Model D's context has a hard **0.5-second (5 x 100ms) memory horizon** by construction, not an unbounded recurrent memory. This is a design limitation independent of bugs 2.2/2.3: even after fixing 2.3 (so the history window contains real post-change residuals), Model D could only "see" a hidden change for 5 ticks before it scrolls out of the window. Flagged for Phase 4B's context-ablation experiments (Section 7) and considered in the final recommendation (Section 13, Q4).
