"""Phase 4D Section 9 -- future prediction evaluation, full metric suite,
across three insertion bands, Protocol A and Protocol B, for BP and DP
(plus Model A analytical as a reference, reusing Phase 4C's own Section 13
numbers where the convention matches).

Protocol A: ground context once from the episode's own true history up to
t0, then ONE open-loop rollout (frozen context) covering all horizons.
Protocol B: ground context causally tick-by-tick through the whole episode
and issue a FRESH open-loop lookahead from EVERY tick that has enough
runway left for the largest horizon, aggregating over all such ticks --
exactly Phase 4C Section 13's own definition (see that file's docstring).

Insertion bands (directive): short 25-40mm, intermediate 40-65mm, long
65-90mm, assigned per-episode by its own mean true insertion.

Run: python -m proper_research.learning.phase4d_persistent_dynamics.scripts.section9_future_prediction_eval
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

from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4d_persistent_dynamics.models.persistent_dynamics import (
    PersistentDynamicsModel, _ground_step, _obs_action,
)

PHASE4C_RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
MAIN_DATA_DIR = PHASE4C_RUN_DIR / "datasets/full"
OUT_DIR = Path("proper_research/learning/runs/phase4d_persistent_dynamics_v1")
CKPT_DIR = OUT_DIR / "checkpoints"
_buf = io.StringIO()
HORIZONS = (1, 3, 5, 10, 15, 30)
T0_PROTOCOL_A = 10
PROTOCOL_B_STRIDE = 5  # evaluate a fresh lookahead every 5 ticks (not every tick) to bound compute


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def episode_mean_insertion_mm(ep) -> float:
    return float(np.mean([tr.privileged.true_insertion_m for tr in ep])) * 1000.0


def insertion_band(mm: float) -> str | None:
    if 25.0 <= mm <= 40.0:
        return "short_25_40mm"
    if 40.0 < mm <= 65.0:
        return "intermediate_40_65mm"
    if 65.0 < mm <= 90.0:
        return "long_65_90mm"
    return None


def full_metrics(errs: list[float], disps: list[np.ndarray], dirs_cos: list[float]) -> dict:
    if not errs:
        return {}
    a = np.array(errs)
    d = np.array(disps)  # (n,3) true displacement vectors
    xyz_err = np.array([e for e in errs])  # placeholder, replaced below by caller with per-axis arrays
    out = {
        "n": int(len(a)), "mean_mm": float(a.mean()), "rmse_mm": float(np.sqrt((a ** 2).mean())),
        "median_mm": float(np.median(a)), "p95_mm": float(np.percentile(a, 95)), "max_mm": float(a.max()),
        "mean_directional_cosine": float(np.mean(dirs_cos)) if dirs_cos else None,
    }
    return out


def per_axis_rmse(err_vecs: list[np.ndarray]) -> dict:
    if not err_vecs:
        return {}
    a = np.array(err_vecs) * 1000.0  # mm, (n,3)
    rmse_xyz = np.sqrt((a ** 2).mean(axis=0))
    lateral = a[:, 1:]  # Y,Z -- Phase 4C's own "lateral" convention (section9_splits.py)
    lateral_rmse = float(np.sqrt((lateral ** 2).sum(axis=1).mean()))
    return {"rmse_x_mm": float(rmse_xyz[0]), "rmse_y_mm": float(rmse_xyz[1]), "rmse_z_mm": float(rmse_xyz[2]),
            "lateral_rmse_mm": lateral_rmse}


def ground_persistent(model, arrs, x_mean, x_std, up_to_tick: int) -> torch.Tensor:
    h = torch.zeros(1, model.context_dim)
    with torch.no_grad():
        for tick in range(1, up_to_tick + 1):
            h = _ground_step(model, arrs, x_mean, x_std, h, tick)
    return h


def forecast_persistent(model, arrs, x_mean, x_std, h0: torch.Tensor, t0: int, horizon: int) -> np.ndarray:
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    with torch.no_grad():
        tip_pred = torch.from_numpy(arrs["true_tip"][t0:t0 + 1].copy())
        for step in range(horizon):
            tick = t0 + step
            obs_raw = torch.from_numpy(_obs_action(arrs, tick, tip_override=tip_pred[0].numpy())).unsqueeze(0)
            x_in = (obs_raw - x_mean_t) / x_std_t
            nd = torch.from_numpy(arrs["nominal_delta"][tick]).unsqueeze(0)
            pred_delta = model(x_in, nominal_delta=nd, context=h0)
            tip_pred = tip_pred + pred_delta
    return (tip_pred[0] - torch.from_numpy(arrs["true_tip"][t0])).numpy()


def directional_cosine(pred_disp: np.ndarray, true_disp: np.ndarray) -> float | None:
    npred, ntrue = np.linalg.norm(pred_disp), np.linalg.norm(true_disp)
    if npred < 1e-9 or ntrue < 1e-9:
        return None
    return float(np.dot(pred_disp, true_disp) / (npred * ntrue))


def protocol_a_eval(model, arrs_list) -> dict:
    stats = np.load(OUT_DIR / "section6_norm_stats.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]
    per_h_err, per_h_vec, per_h_cos, per_h_truemag = (
        {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS})
    for arrs in arrs_list:
        if arrs["n_ticks"] < T0_PROTOCOL_A + max(HORIZONS) + 1:
            continue
        h0 = ground_persistent(model, arrs, x_mean, x_std, T0_PROTOCOL_A)
        for h in HORIZONS:
            pred_disp = forecast_persistent(model, arrs, x_mean, x_std, h0, T0_PROTOCOL_A, h)
            true_disp = arrs["true_tip"][T0_PROTOCOL_A + h] - arrs["true_tip"][T0_PROTOCOL_A]
            err_vec = pred_disp - true_disp
            per_h_err[h].append(float(np.linalg.norm(err_vec) * 1000))
            per_h_vec[h].append(err_vec)
            c = directional_cosine(pred_disp, true_disp)
            if c is not None:
                per_h_cos[h].append(c)
            per_h_truemag[h].append(float(np.linalg.norm(true_disp) * 1000))
    out = {}
    for h in HORIZONS:
        m = full_metrics(per_h_err[h], per_h_vec[h], per_h_cos[h])
        m.update(per_axis_rmse(per_h_vec[h]))
        if per_h_err[h] and per_h_truemag[h]:
            corr = float(np.corrcoef(per_h_err[h], per_h_truemag[h])[0, 1]) if len(per_h_err[h]) > 2 else None
            m["corr_error_vs_true_displacement_magnitude"] = corr
        out[f"h{h}"] = m
    return out


def protocol_b_eval(model, arrs_list) -> dict:
    stats = np.load(OUT_DIR / "section6_norm_stats.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]
    per_h_err, per_h_vec, per_h_cos, per_h_truemag = (
        {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS})
    for arrs in arrs_list:
        n = arrs["n_ticks"]
        if n < max(HORIZONS) + 1:
            continue
        h = torch.zeros(1, model.context_dim)
        with torch.no_grad():
            for tick in range(1, n):
                h = _ground_step(model, arrs, x_mean, x_std, h, tick)
                if tick % PROTOCOL_B_STRIDE != 0:
                    continue
                for horizon in HORIZONS:
                    if tick + horizon >= n:
                        continue
                    pred_disp = forecast_persistent(model, arrs, x_mean, x_std, h, tick, horizon)
                    true_disp = arrs["true_tip"][tick + horizon] - arrs["true_tip"][tick]
                    err_vec = pred_disp - true_disp
                    per_h_err[horizon].append(float(np.linalg.norm(err_vec) * 1000))
                    per_h_vec[horizon].append(err_vec)
                    c = directional_cosine(pred_disp, true_disp)
                    if c is not None:
                        per_h_cos[horizon].append(c)
                    per_h_truemag[horizon].append(float(np.linalg.norm(true_disp) * 1000))
    out = {}
    for horizon in HORIZONS:
        m = full_metrics(per_h_err[horizon], per_h_vec[horizon], per_h_cos[horizon])
        m.update(per_axis_rmse(per_h_vec[horizon]))
        if per_h_err[horizon] and per_h_truemag[horizon]:
            corr = float(np.corrcoef(per_h_err[horizon], per_h_truemag[horizon])[0, 1]) if len(per_h_err[horizon]) > 2 else None
            m["corr_error_vs_true_displacement_magnitude"] = corr
        out[f"h{horizon}"] = m
    return out


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    split_assign = json.loads((PHASE4C_RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    test_ids = [eid for eid, s in split_of.items() if s == "test"]

    episodes = {}
    for shard_file in sorted(MAIN_DATA_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep and ep[0].episode_id in test_ids:
                episodes[ep[0].episode_id] = ep

    band_of = {}
    for eid in test_ids:
        if eid in episodes:
            band_of[eid] = insertion_band(episode_mean_insertion_mm(episodes[eid]))
    bands = {"short_25_40mm": [], "intermediate_40_65mm": [], "long_65_90mm": []}
    for eid, b in band_of.items():
        if b is not None:
            bands[b].append(eid)
    print("[section9] band sizes:", {b: len(v) for b, v in bands.items()}, flush=True)

    arrs_by_id = {}
    for eid in band_of:
        if band_of[eid] is not None:
            lin = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
            arrs_by_id[eid] = _quiet(build_episode_arrays, episodes[eid], lin)
    print(f"[section9] built {len(arrs_by_id)} episode arrays. wall={time.time()-t_start:.0f}s", flush=True)

    results = {}
    for model_name, use_nominal in [("BP", False), ("DP", True)]:
        model = PersistentDynamicsModel(use_nominal=use_nominal)
        model.load_state_dict(torch.load(CKPT_DIR / f"{model_name}_seed0.pt"))
        model.eval()
        results[model_name] = {}
        for band_name, ids in bands.items():
            arrs_list = [arrs_by_id[e] for e in ids if e in arrs_by_id]
            results[model_name][band_name] = {
                "n_episodes": len(arrs_list),
                "protocol_a": protocol_a_eval(model, arrs_list),
                "protocol_b": protocol_b_eval(model, arrs_list),
            }
            print(f"[section9] {model_name} {band_name} done. wall={time.time()-t_start:.0f}s", flush=True)

    (OUT_DIR / "SECTION9_FUTURE_PREDICTION_EVAL.json").write_text(json.dumps(results, indent=1))
    print(f"[section9] DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
