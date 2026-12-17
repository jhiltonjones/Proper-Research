"""Phase 4B Section 8: full comparison against simple adaptation
baselines, matched conditions with and without mechanical changes.
Reuses Section 6's episodes (regenerated identically from the same
seeds) and adds the two simple analytical baselines the directive
names that Section 6 did not yet include: fixed (never re-anchored)
and measurement-anchored (re-anchored, no gain/bias correction)
analytical prediction. No model here is given access to the live
ground-truth mechanical parameters that others must estimate -- every
method in this table sees only the same per-tick real tip measurement
and the same analytical nominal term.

Run: python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section8_baseline_comparison
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4b_adaptive_prediction.models.protocol_ab import (
    online_adaptation_fixed_analytical, online_adaptation_measurement_anchored_analytical,
    online_adaptation_rollout, online_adaptation_rollout_gain_bias,
)
from proper_research.learning.phase4b_adaptive_prediction.scripts.section6_adaptation_redo import EPISODE_SPECS, run_episode_to_arrays

OUT_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
CKPT_DIR = OUT_DIR / "checkpoints_multistep"
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def summarize(res: dict, change_tick: int | None) -> dict:
    one_step = res["one_step_err_mm"]
    out = {
        "pre_change_mean_one_step_mm": float(np.mean(one_step[:change_tick])) if change_tick else float(np.mean(one_step)),
        "steady_state_last10_mm": float(np.mean(one_step[-10:])),
    }
    if change_tick is not None:
        out["post_change_immediate_mean_one_step_mm"] = float(np.mean(one_step[change_tick:change_tick + 3])) if change_tick < len(one_step) else None
    for h in (1, 5, 15):
        preds = res["horizon_preds"].get(h, [])
        if preds:
            out[f"horizon_{h}_mean_mm"] = float(np.mean([np.linalg.norm(p["pred_tip"] - p["true_tip"]) * 1000 for p in preds]))
    return out


def main() -> None:
    norm = json.loads((OUT_DIR / "normalization_stats_multistep.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    model_defs = {
        "model_B_multistep": (ModelB_LearnedTransition, CKPT_DIR / "model_B_seed0_multistep.pt"),
        "model_C_multistep": (ModelC_PhysicsResidual, CKPT_DIR / "model_C_seed0_multistep.pt"),
        "model_D_multistep": (ModelD_AdaptivePhysicsResidual, CKPT_DIR / "model_D_seed0_multistep.pt"),
    }
    models = {}
    for name, (cls, path) in model_defs.items():
        m = cls()
        m.load_state_dict(torch.load(path))
        m.eval()
        models[name] = m

    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
        env = Phase4AWorldModelEnv()

    report = {}
    for spec in EPISODE_SPECS:
        print(f"[sec8] episode {spec['name']}...", flush=True)
        arrs = _quiet(run_episode_to_arrays, env, seed=spec["seed"], change_tick=spec["change_tick"], change_direction=spec["direction"],
                      stiffness_before=spec["stiffness_before"], n_ticks=spec["n_ticks"])
        ct = spec["change_tick"]
        cond = {}
        cond["fixed_analytical"] = summarize(_quiet(online_adaptation_fixed_analytical, arrs), ct)
        cond["measurement_anchored_analytical"] = summarize(_quiet(online_adaptation_measurement_anchored_analytical, arrs), ct)
        cond["recursive_gain_bias"] = summarize(_quiet(online_adaptation_rollout_gain_bias, arrs), ct)
        for name, model in models.items():
            cond[name] = summarize(_quiet(online_adaptation_rollout, model, arrs, x_mean, x_std, hist_mean, hist_std,
                                           horizons=(1, 5, 15), context_mode="causal"), ct)
        report[spec["name"]] = cond
        print(f"[sec8] episode {spec['name']} done", flush=True)

    out_path = OUT_DIR / "SECTION8_BASELINE_COMPARISON.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(f"[sec8] DONE -> {out_path}")


if __name__ == "__main__":
    main()
