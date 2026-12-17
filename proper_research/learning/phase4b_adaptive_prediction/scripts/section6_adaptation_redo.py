"""Phase 4B Section 6: re-run the primary hidden-stiffness-change
experiment using genuine Protocol B (online adaptation, Section 5) --
fixes Confirmed Bug #2 (Section 2 audit): Phase 4A's Section 16 never
gave Models B/C/D a real post-change measurement. This script gives
every model, including the non-neural baselines, equivalent per-tick
measurement access.

Conditions: stiffen, soften, no-change control (kept from Phase 4A) +
a NEW independent set of episodes with different transition times/
magnitudes (Section 6's explicit ask). Matched action sequences and
initial conditions across models within a condition (same seed ->
same action sequence/initial pose, generated once and reused for every
model). Recovery criterion predefined BEFORE any evaluation below.

PREDEFINED RECOVERY CRITERION (fixed before running any episode here):
  one-step error returns to within 1.5x the mean PRE-CHANGE one-step
  error AND stays at or below that threshold for >= 5 consecutive
  ticks. To avoid rewarding a model whose pre-change error is already
  large (directive's explicit caution), recovery is reported ALONGSIDE
  (never instead of) the absolute post-change and steady-state errors,
  and a model whose pre-change error is already at or above the
  post-change spike trivially satisfies the threshold at tick 0 -- this
  degenerate case is flagged explicitly per episode, not silently
  counted as "fast recovery".

Run: python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section6_adaptation_redo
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
from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4a_world_model.scripts.generate_transition_dataset import make_smooth_curve_params, smooth_curve_action
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.models.protocol_ab import online_adaptation_rollout, online_adaptation_rollout_gain_bias

OUT_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
CKPT_DIR = OUT_DIR / "checkpoints_multistep"
CKPT_DIR_ORIG = Path("proper_research/learning/runs/phase4a_world_model_v1/checkpoints")
_buf = io.StringIO()
RECOVERY_THRESHOLD_FACTOR = 1.5
RECOVERY_SUSTAIN_TICKS = 5
HORIZONS = (1, 3, 5, 10, 15)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def run_episode_to_arrays(env, *, seed, change_tick, change_direction, stiffness_before, n_ticks):
    rng = np.random.default_rng(seed)
    obs, priv, task = env.reset(seed=seed)
    env._dynamics_ctx.revert()
    env._dynamics_ctx = DynamicsOverrideContext(env._env.plant, stiffness_scale=stiffness_before, magnetic_coupling_scale=1.0)
    env._dynamics_ctx.__enter__()
    curve_params = make_smooth_curve_params(rng)

    class _Obs:
        pass
    records = []

    class _Tr:
        pass
    t_elapsed = 0.0
    for k in range(n_ticks):
        if change_direction is not None and k == change_tick:
            new_scale = stiffness_before * (1.4 if change_direction > 0 else 0.6)
            env._dynamics_ctx.revert()
            env._dynamics_ctx = DynamicsOverrideContext(env._env.plant, stiffness_scale=new_scale, magnetic_coupling_scale=1.0)
            env._dynamics_ctx.__enter__()
        action = smooth_curve_action(t_elapsed, rng, **curve_params)
        prev_obs, prev_priv = obs, priv
        result = env.step(action)
        obs, priv = result.observable, result.privileged
        tr = _Tr()
        tr.observable, tr.next_observable = prev_obs, obs
        tr.privileged, tr.next_privileged = prev_priv, priv
        tr.action = np.asarray(env._env.previous_input, dtype=float).copy()
        tr.tick = k
        records.append(tr)
        t_elapsed += 0.1
        if result.terminated:
            break
    env._dynamics_ctx.revert()
    plant = env._env.plant
    lin = linearize_corrected(plant, records[0].observable)
    arrs = build_episode_arrays(records, lin)
    return arrs


def recovery_tick(one_step_err: list[float], pre_change_mean: float, change_tick: int) -> dict:
    threshold = pre_change_mean * RECOVERY_THRESHOLD_FACTOR
    post = one_step_err[change_tick:]
    run = 0
    for i, e in enumerate(post):
        if e <= threshold:
            run += 1
            if run >= RECOVERY_SUSTAIN_TICKS:
                return {"recovery_ticks": i - RECOVERY_SUSTAIN_TICKS + 1, "degenerate_already_satisfied_at_change": post[0] <= threshold}
        else:
            run = 0
    return {"recovery_ticks": None, "degenerate_already_satisfied_at_change": post[0] <= threshold if post else None}


def score_condition(arrs, model, x_mean, x_std, hist_mean, hist_std, change_tick, is_gain_bias=False):
    with contextlib.redirect_stdout(_buf):
        if is_gain_bias:
            res = online_adaptation_rollout_gain_bias(arrs)
        else:
            res = online_adaptation_rollout(model, arrs, x_mean, x_std, hist_mean, hist_std, horizons=HORIZONS, context_mode="causal")
    one_step = res["one_step_err_mm"]
    pre = one_step[:change_tick] if change_tick is not None else one_step
    pre_mean = float(np.mean(pre)) if pre else float("nan")
    out = {
        "one_step_err_mm": one_step,
        "pre_change_mean_one_step_err_mm": pre_mean,
        "post_change_immediate_one_step_err_mm": float(np.mean(one_step[change_tick:change_tick + 3])) if change_tick is not None and change_tick < len(one_step) else None,
    }
    if change_tick is not None:
        out["recovery"] = recovery_tick(one_step, pre_mean, change_tick)
        for n_obs in (5, 10, 20, 30):
            idx = change_tick + n_obs
            out[f"err_after_{n_obs}_obs_mm"] = float(one_step[idx]) if idx < len(one_step) else None
    out["steady_state_last10_mm"] = float(np.mean(one_step[-10:]))
    # horizon-specific errors for predictions issued well before vs after the change
    horizon_summary = {}
    for h, preds in res["horizon_preds"].items():
        pre_h = [float(np.linalg.norm(p["pred_tip"] - p["true_tip"]) * 1000) for p in preds if change_tick is None or p["tick"] + h <= change_tick]
        post_h = [float(np.linalg.norm(p["pred_tip"] - p["true_tip"]) * 1000) for p in preds if change_tick is not None and p["tick"] >= change_tick]
        crosses_h = [float(np.linalg.norm(p["pred_tip"] - p["true_tip"]) * 1000) for p in preds if change_tick is not None and p["tick"] < change_tick < p["tick"] + h]
        horizon_summary[str(h)] = {
            "pre_change_mean_mm": float(np.mean(pre_h)) if pre_h else None,
            "post_change_mean_mm": float(np.mean(post_h)) if post_h else None,
            "crosses_unseen_change_mean_mm": float(np.mean(crosses_h)) if crosses_h else None,
        }
    out["horizon_mm"] = horizon_summary
    return out


EPISODE_SPECS = [
    {"name": "stiffen_orig", "seed": 300, "change_tick": 40, "direction": 1.0, "stiffness_before": 1.0, "n_ticks": 100},
    {"name": "soften_orig", "seed": 301, "change_tick": 40, "direction": -1.0, "stiffness_before": 1.0, "n_ticks": 100},
    {"name": "no_change_orig", "seed": 302, "change_tick": None, "direction": None, "stiffness_before": 1.0, "n_ticks": 100},
    {"name": "stiffen_new_early_small", "seed": 400, "change_tick": 20, "direction": 1.0, "stiffness_before": 0.9, "n_ticks": 80},
    {"name": "soften_new_late_large", "seed": 401, "change_tick": 60, "direction": -1.0, "stiffness_before": 1.1, "n_ticks": 110},
    {"name": "no_change_new", "seed": 402, "change_tick": None, "direction": None, "stiffness_before": 1.05, "n_ticks": 90},
]


def main() -> None:
    norm = json.loads((OUT_DIR / "normalization_stats_multistep.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    model_defs = {
        "model_B_onestep": (ModelB_LearnedTransition, CKPT_DIR_ORIG / "model_B_seed0.pt"),
        "model_C_onestep": (ModelC_PhysicsResidual, CKPT_DIR_ORIG / "model_C_seed0.pt"),
        "model_D_onestep": (ModelD_AdaptivePhysicsResidual, CKPT_DIR_ORIG / "model_D_seed0.pt"),
        "model_B_multistep": (ModelB_LearnedTransition, CKPT_DIR / "model_B_seed0_multistep.pt"),
        "model_C_multistep": (ModelC_PhysicsResidual, CKPT_DIR / "model_C_seed0_multistep.pt"),
        "model_D_multistep": (ModelD_AdaptivePhysicsResidual, CKPT_DIR / "model_D_seed0_multistep.pt"),
    }
    models = {}
    for name, (cls, path) in model_defs.items():
        if not path.exists():
            print(f"[sec6] SKIP {name}: checkpoint not found yet ({path})")
            continue
        m = cls()
        m.load_state_dict(torch.load(path))
        m.eval()
        models[name] = m

    with contextlib.redirect_stdout(_buf):
        env = Phase4AWorldModelEnv()

    report = {}
    for spec in EPISODE_SPECS:
        print(f"[sec6] episode {spec['name']}...", flush=True)
        arrs = run_episode_to_arrays(env, seed=spec["seed"], change_tick=spec["change_tick"], change_direction=spec["direction"],
                                      stiffness_before=spec["stiffness_before"], n_ticks=spec["n_ticks"])
        cond_report = {}
        for name, model in models.items():
            cond_report[name] = score_condition(arrs, model, x_mean, x_std, hist_mean, hist_std, spec["change_tick"])
        cond_report["baseline_recursive_gain_bias"] = score_condition(arrs, None, x_mean, x_std, hist_mean, hist_std, spec["change_tick"], is_gain_bias=True)
        report[spec["name"]] = cond_report
        print(f"[sec6] episode {spec['name']} done", flush=True)

    out_path = OUT_DIR / "SECTION6_ADAPTATION_EXPERIMENT_REDO.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(f"[sec6] DONE -> {out_path}")


if __name__ == "__main__":
    main()
