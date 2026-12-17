"""Phase 5A Section 2B -- recompute genuine 15-step LATERAL (Y,Z) RMSE
for Model A, model_B, BP and DP under an identical Protocol-A-style
evaluation (t0=10, frozen/no-adaptation-for-A, true logged action
sequence, 3-band insertion split), to replace Phase 4D's mislabeled
"15-step lateral RMSE" table (SECTION6_TRAINING_RESULTS.md 6.3 /
PHASE4D_MANIFEST.md Section 12), which actually reported MEAN 3D
displacement error, not lateral RMSE.

Run: python -m proper_research.learning.phase4d_persistent_dynamics.scripts.section2_reconciliation_lateral_rmse
"""
from __future__ import annotations

import contextlib
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4d_persistent_dynamics.models.persistent_dynamics import (
    PersistentDynamicsModel, _ground_step, _obs_action,
)
from proper_research.learning.phase4d_persistent_dynamics.scripts.section9_future_prediction_eval import (
    episode_mean_insertion_mm, insertion_band, ground_persistent, forecast_persistent, per_axis_rmse,
)

PHASE4C_RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
MAIN_DATA_DIR = PHASE4C_RUN_DIR / "datasets/full"
OUT_DIR = Path("proper_research/learning/runs/phase4d_persistent_dynamics_v1")
CKPT_DIR = OUT_DIR / "checkpoints"
MODEL_B_CKPT = PHASE4C_RUN_DIR / "checkpoints_S_W_L" / "L_model_B_seed0.pt"
_buf = io.StringIO()
T0 = 10
H = 15


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def model_a_lateral(lin, arrs) -> np.ndarray | None:
    if arrs["n_ticks"] < T0 + H + 1:
        return None
    tip0 = lin.predict(arrs["_state7_cache"][T0])
    tip_h = lin.predict(arrs["_state7_cache"][T0 + H])
    true_disp = arrs["true_tip"][T0 + H] - arrs["true_tip"][T0]
    pred_disp = tip_h - tip0
    return pred_disp - true_disp


def model_b_lateral_err(model, arrs, x_mean, x_std) -> np.ndarray | None:
    if arrs["n_ticks"] < T0 + H + 1:
        return None
    tip = arrs["true_tip"][T0].copy()
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    with torch.no_grad():
        for step in range(H):
            tick = T0 + step
            obs_raw = torch.from_numpy(_obs_action(arrs, tick, tip_override=tip)).unsqueeze(0)
            x_in = (obs_raw - x_mean_t) / x_std_t
            delta = model(x_in).squeeze(0).numpy()
            tip = tip + delta
    true_disp = arrs["true_tip"][T0 + H] - arrs["true_tip"][T0]
    pred_disp = tip - arrs["true_tip"][T0]
    return pred_disp - true_disp


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import state7_from_observable
        plant = NonlinearFreeSpacePlant()

    split_assign = json.loads((PHASE4C_RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    test_ids = set(eid for eid, s in split_of.items() if s == "test")
    print(f"[section2b] total test episodes from split JSON: {len(test_ids)} (expected 155)")

    episodes = {}
    for shard_file in sorted(MAIN_DATA_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep and ep[0].episode_id in test_ids:
                episodes[ep[0].episode_id] = ep

    band_of = {eid: insertion_band(episode_mean_insertion_mm(ep)) for eid, ep in episodes.items()}
    bands = {"short_25_40mm": [], "intermediate_40_65mm": [], "long_65_90mm": []}
    short_long = {"test_short_le40mm": [], "test_long_gt40mm": []}
    for eid, ep in episodes.items():
        mm = episode_mean_insertion_mm(ep)
        if band_of[eid] is not None:
            bands[band_of[eid]].append(eid)
        (short_long["test_short_le40mm"] if mm <= 40.0 else short_long["test_long_gt40mm"]).append(eid)
    print("[section2b] 3-band sizes:", {k: len(v) for k, v in bands.items()})
    print("[section2b] 2-band sizes (Section 6.3 convention):", {k: len(v) for k, v in short_long.items()})

    stats = np.load(OUT_DIR / "section6_norm_stats.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]

    model_b = ModelB_LearnedTransition()
    model_b.load_state_dict(torch.load(MODEL_B_CKPT))
    model_b.eval()
    models = {}
    for name, use_nominal in [("BP", False), ("DP", True)]:
        m = PersistentDynamicsModel(use_nominal=use_nominal)
        m.load_state_dict(torch.load(CKPT_DIR / f"{name}_seed0.pt"))
        m.eval()
        models[name] = m

    results = {band: {"model_A": [], "model_B": [], "BP": [], "DP": []} for band in short_long}
    for i, eid in enumerate(episodes):
        ep = episodes[eid]
        band_key = "test_short_le40mm" if episode_mean_insertion_mm(ep) <= 40.0 else "test_long_gt40mm"
        lin = _quiet(linearize_corrected, plant, ep[0].observable)
        arrs = _quiet(build_episode_arrays, ep, lin)
        if arrs["n_ticks"] < T0 + H + 1:
            continue
        from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import state7_from_observable
        arrs["_state7_cache"] = {t: state7_from_observable(ep[t].observable) for t in (T0, T0 + H)}

        err_a = model_a_lateral(lin, arrs)
        err_b = model_b_lateral_err(model_b, arrs, x_mean, x_std)
        if err_a is not None:
            results[band_key]["model_A"].append(err_a)
        if err_b is not None:
            results[band_key]["model_B"].append(err_b)
        for name, m in models.items():
            h0 = ground_persistent(m, arrs, x_mean, x_std, T0)
            pred_disp = forecast_persistent(m, arrs, x_mean, x_std, h0, T0, H)
            true_disp = arrs["true_tip"][T0 + H] - arrs["true_tip"][T0]
            results[band_key][name].append(pred_disp - true_disp)
        if (i + 1) % 40 == 0:
            print(f"[section2b] {i+1}/{len(episodes)} episodes done. wall={time.time()-t_start:.0f}s", flush=True)

    summary = {}
    for band_key, by_model in results.items():
        summary[band_key] = {}
        for model_name, err_vecs in by_model.items():
            if not err_vecs:
                continue
            a = np.array(err_vecs) * 1000.0
            mean3d_mm = float(np.linalg.norm(a, axis=1).mean())
            rmse3d_mm = float(np.sqrt((a ** 2).sum(axis=1).mean()))
            lateral = a[:, 1:]
            lateral_rmse_mm = float(np.sqrt((lateral ** 2).sum(axis=1).mean()))
            summary[band_key][model_name] = {
                "n": int(len(a)), "mean_3d_displacement_error_mm": round(mean3d_mm, 3),
                "rmse_3d_mm": round(rmse3d_mm, 3), "lateral_rmse_mm": round(lateral_rmse_mm, 3),
            }

    (OUT_DIR / "SECTION2B_LATERAL_RMSE_RECONCILIATION.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"[section2b] DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
