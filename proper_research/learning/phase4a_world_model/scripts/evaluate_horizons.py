"""Phase 4A Section 15: open-loop (definition A) recursive prediction
accuracy at 1,3,5,10,15,30-step horizons, on the held-out TEST split
of main_v1, for Models A/B/C/D and the constant-displacement baseline.
recursive_gain_bias is intentionally excluded here (Section 16 only --
it needs per-tick measurement feedback by construction, which breaks
the open-loop "no future measurements" definition used in this file).

Run: python -m proper_research.learning.phase4a_world_model.scripts.evaluate_horizons
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase4a_world_model.models.recursive_rollout import HORIZONS, horizon_errors_mm, rollout_nonlearned, rollout_torch_model
from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices

OUT_DIR = Path("proper_research/learning/runs/phase4a_world_model_v1")
_buf = io.StringIO()


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)
    norm = json.loads((OUT_DIR / "normalization_stats.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    model_classes = {"model_B": ModelB_LearnedTransition, "model_C": ModelC_PhysicsResidual, "model_D": ModelD_AdaptivePhysicsResidual}
    models = {}
    for name, cls in model_classes.items():
        m = cls()
        m.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"{name}_seed0.pt"))
        m.eval()
        models[name] = m

    per_model_horizon_errs = {name: {h: [] for h in HORIZONS} for name in list(model_classes) + ["model_A_analytical", "baseline_constant_displacement"]}
    n_eval_episodes = min(len(test_i), 40)  # bounded: enough episodes for a stable estimate, not every one
    for ep_i in test_i[:n_eval_episodes]:
        ep = episodes[ep_i]
        if len(ep) < 2:
            continue
        tr0 = ep[0]
        state7_0 = np.concatenate([tr0.observable.q_meas_rad, [tr0.privileged.true_insertion_m]])
        with contextlib.redirect_stdout(_buf):
            lin = linearize(plant, state7_0)

        trace_A = rollout_nonlearned("analytical_A", ep, lin)
        trace_const = rollout_nonlearned("constant_displacement", ep, lin)
        for h, e in horizon_errors_mm(trace_A).items():
            per_model_horizon_errs["model_A_analytical"][h].append(e)
        for h, e in horizon_errors_mm(trace_const).items():
            per_model_horizon_errs["baseline_constant_displacement"][h].append(e)

        for name, model in models.items():
            trace = rollout_torch_model(model, ep, lin, x_mean, x_std, hist_mean, hist_std)
            for h, e in horizon_errors_mm(trace).items():
                per_model_horizon_errs[name][h].append(e)

    report = {}
    for name, by_h in per_model_horizon_errs.items():
        report[name] = {
            str(h): {"mean_mm": float(np.mean(v)), "median_mm": float(np.median(v)), "p95_mm": float(np.percentile(v, 95)), "n": len(v)}
            for h, v in by_h.items() if len(v) > 0
        }
    out_path = OUT_DIR / "SECTION15_HORIZON_EVALUATION.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"[horizons] DONE -> {out_path} (n_episodes={n_eval_episodes})")


if __name__ == "__main__":
    main()
