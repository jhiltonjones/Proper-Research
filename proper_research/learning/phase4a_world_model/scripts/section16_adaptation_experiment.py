"""Phase 4A Section 16: "the most important experiment of Phase 4A".

Generates FRESH episodes (never seen during main_v1 training) with a
hidden, mid-episode mechanical-behavior change (stiffness_scale step),
and a no-change control group, then compares Models A/B/C/D plus the
recursive gain/bias estimator: accuracy before the change, immediately
after, recovery time, steady-state accuracy, and whether the adaptive
model (D) degrades nominal (no-change) performance relative to C.

The recovery-criterion threshold is PREDEFINED here, before running
any test episode (per the directive's explicit requirement), as:
"tip-prediction error returns to within 1.5x its own pre-change
mean error, and stays there for >= 5 consecutive ticks."

Run: python -m proper_research.learning.phase4a_world_model.scripts.section16_adaptation_experiment
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import DynamicsOverrideContext
from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase4a_world_model.models.transition_models import (
    ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual, RecursiveGainBiasCorrector,
)
from proper_research.learning.phase4a_world_model.scripts.generate_transition_dataset import make_smooth_curve_params, smooth_curve_action

OUT_DIR = Path("proper_research/learning/runs/phase4a_world_model_v1")
_buf = io.StringIO()
RECOVERY_THRESHOLD_FACTOR = 1.5
RECOVERY_SUSTAIN_TICKS = 5
PRE_CHANGE_TICKS = 40
POST_CHANGE_TICKS = 60
CHANGE_TICK = PRE_CHANGE_TICKS
HISTORY_LEN = 5


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def run_episode(env: Phase4AWorldModelEnv, *, seed: int, change_direction: float | None, stiffness_before: float = 1.0):
    """change_direction: +1 (stiffen), -1 (soften), None (no-change control)."""
    rng = np.random.default_rng(seed)
    obs, priv, task = env.reset(seed=seed)
    env._dynamics_ctx.revert()
    env._dynamics_ctx = DynamicsOverrideContext(env._env.plant, stiffness_scale=stiffness_before, magnetic_coupling_scale=1.0)
    env._dynamics_ctx.__enter__()
    curve_params = make_smooth_curve_params(rng)

    state7_0 = np.concatenate([obs.q_meas_rad, [priv.true_insertion_m]])
    lin = linearize(env._env.plant, state7_0)

    records = []
    t_elapsed = 0.0
    for k in range(PRE_CHANGE_TICKS + POST_CHANGE_TICKS):
        if k == CHANGE_TICK and change_direction is not None:
            new_scale = stiffness_before * (1.4 if change_direction > 0 else 0.6)
            env._dynamics_ctx.revert()
            env._dynamics_ctx = DynamicsOverrideContext(env._env.plant, stiffness_scale=new_scale, magnetic_coupling_scale=1.0)
            env._dynamics_ctx.__enter__()
        action = smooth_curve_action(t_elapsed, rng, **curve_params)
        prev_obs, prev_priv = obs, priv
        result = _quiet(env.step, action)
        obs, priv = result.observable, result.privileged
        records.append({
            "tick": k, "observable": prev_obs, "action": np.asarray(env._env.previous_input, dtype=float).copy(),
            "next_observable": obs, "next_privileged": priv, "privileged": prev_priv,
        })
        t_elapsed += 0.1
        if result.terminated:
            break
    env._dynamics_ctx.revert()
    return records, lin


def rollout_and_score(records, lin, model, x_mean, x_std, hist_mean, hist_std):
    tip_pred = records[0]["observable"].measured_tip_rel_base_m.copy()
    hist_buf = []
    errs = []
    with torch.no_grad():
        for r in records:
            from dataclasses import replace
            obs_override = replace(r["observable"], measured_tip_rel_base_m=tip_pred)
            obs_action = np.concatenate([obs_override.as_flat_vector(), r["action"]]).astype(np.float32)
            state7_k = np.concatenate([r["observable"].q_meas_rad, [r["privileged"].true_insertion_m]])
            state7_k1 = np.concatenate([r["next_observable"].q_meas_rad, [r["next_privileged"].true_insertion_m]])
            nominal_delta = (lin.predict(state7_k1) - lin.predict(state7_k)).astype(np.float32)

            if model is None:  # Model A
                pred_delta = nominal_delta
            else:
                x_in = torch.from_numpy(((obs_action - x_mean) / x_std).astype(np.float32)).unsqueeze(0)
                window = hist_buf[-HISTORY_LEN:]
                pad = [np.zeros(obs_action.shape[0] + 3, dtype=np.float32)] * max(0, HISTORY_LEN - len(window))
                hist_n = torch.from_numpy(((np.array(pad + window) - hist_mean) / hist_std).astype(np.float32)).unsqueeze(0)
                pred_delta = model(x_in, nominal_delta=torch.from_numpy(nominal_delta).unsqueeze(0), history=hist_n)[0].numpy()
                resid = pred_delta - nominal_delta
                hist_buf.append(np.concatenate([obs_action, resid]).astype(np.float32))

            tip_pred = tip_pred + pred_delta
            true_tip = r["next_observable"].measured_tip_rel_base_m
            errs.append(float(np.linalg.norm(tip_pred - true_tip) * 1000))
    return errs


def rollout_gain_bias(records, lin):
    corrector = RecursiveGainBiasCorrector()
    tip_pred = records[0]["observable"].measured_tip_rel_base_m.copy()
    errs = []
    for r in records:
        state7_k = np.concatenate([r["observable"].q_meas_rad, [r["privileged"].true_insertion_m]])
        state7_k1 = np.concatenate([r["next_observable"].q_meas_rad, [r["next_privileged"].true_insertion_m]])
        nominal_delta = lin.predict(state7_k1) - lin.predict(state7_k)
        pred_delta = corrector.predict(nominal_delta)
        tip_pred = tip_pred + pred_delta
        true_tip = r["next_observable"].measured_tip_rel_base_m
        true_delta = true_tip - r["observable"].measured_tip_rel_base_m
        errs.append(float(np.linalg.norm(tip_pred - true_tip) * 1000))
        corrector.update(nominal_delta, true_delta)
    return errs


def recovery_tick(errs: list[float], pre_change_mean: float) -> int | None:
    threshold = pre_change_mean * RECOVERY_THRESHOLD_FACTOR
    post = errs[CHANGE_TICK:]
    run = 0
    for i, e in enumerate(post):
        if e <= threshold:
            run += 1
            if run >= RECOVERY_SUSTAIN_TICKS:
                return i - RECOVERY_SUSTAIN_TICKS + 1
        else:
            run = 0
    return None


def main() -> None:
    norm = json.loads((OUT_DIR / "normalization_stats.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    models = {"model_A": None}
    for name, cls in [("model_B", ModelB_LearnedTransition), ("model_C", ModelC_PhysicsResidual), ("model_D", ModelD_AdaptivePhysicsResidual)]:
        m = cls()
        m.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"{name}_seed0.pt"))
        m.eval()
        models[name] = m

    with contextlib.redirect_stdout(_buf):
        env = Phase4AWorldModelEnv()

    conditions = [("stiffen", 1.0), ("soften", -1.0), ("no_change_control", None)]
    seeds = [100, 101, 102]
    report = {}
    for cond_name, direction in conditions:
        report[cond_name] = {}
        for model_name, model in models.items():
            per_seed = []
            for seed in seeds:
                records, lin = run_episode(env, seed=seed, change_direction=direction)
                if model_name == "model_A":
                    errs = rollout_and_score(records, lin, None, x_mean, x_std, hist_mean, hist_std)
                else:
                    errs = rollout_and_score(records, lin, model, x_mean, x_std, hist_mean, hist_std)
                pre_mean = float(np.mean(errs[:CHANGE_TICK]))
                post_immediate = float(np.mean(errs[CHANGE_TICK:CHANGE_TICK + 3])) if direction is not None else None
                steady_state = float(np.mean(errs[-10:]))
                rec_tick = recovery_tick(errs, pre_mean) if direction is not None else None
                per_seed.append({
                    "seed": seed, "pre_change_mean_err_mm": pre_mean, "post_change_immediate_err_mm": post_immediate,
                    "steady_state_err_mm": steady_state, "recovery_ticks": rec_tick,
                })
            report[cond_name][model_name] = per_seed
        gb_per_seed = []
        for seed in seeds:
            records, lin = run_episode(env, seed=seed, change_direction=direction)
            errs = rollout_gain_bias(records, lin)
            pre_mean = float(np.mean(errs[:CHANGE_TICK]))
            gb_per_seed.append({
                "seed": seed, "pre_change_mean_err_mm": pre_mean,
                "post_change_immediate_err_mm": float(np.mean(errs[CHANGE_TICK:CHANGE_TICK + 3])) if direction is not None else None,
                "steady_state_err_mm": float(np.mean(errs[-10:])), "recovery_ticks": recovery_tick(errs, pre_mean) if direction is not None else None,
            })
        report[cond_name]["baseline_recursive_gain_bias"] = gb_per_seed
        print(f"[section16] condition={cond_name} done")

    out_path = OUT_DIR / "SECTION16_ADAPTATION_EXPERIMENT.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"[section16] DONE -> {out_path}")


if __name__ == "__main__":
    main()
