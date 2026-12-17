"""Phase 4C Section 13 -- Protocol A (open-loop, single rollout from one
real measurement, no further real data consumed) vs Protocol B (online
adaptation: a fresh open-loop lookahead issued from EVERY real tick,
context/state updated from genuine measurements only) on the extended
data, full metric suite (mean/RMSE/median/p90/p95/max), across the
test_short/test_long partitions AND Section 8's 9 matched A-H conditions
(20 episodes each) plus the two dynamic G_step/G_gradual conditions.

Protocol A for test_short/test_long is ALREADY computed (Section 10/11,
SECTION10_11_SWL_RESULTS.json, model_B/model_C/model_D trained on L,
t0=10 single rollout) -- re-used here, not recomputed. Protocol A is
newly computed here for the 9 matched-condition groups. Protocol B is
newly computed everywhere via protocol_ab.online_adaptation_rollout,
which is architecture-general: model_B/model_C ignore the `history`
kwarg via their forward signature's **_ (confirmed in
transition_models.py), so the SAME function call is valid for all three
without modification; HISTORY_LEN is only semantically meaningful for
Model D, where it is patched to 30 (D30, Section 12's best sliding-window
variant) to match that checkpoint's training.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section13_protocol_ab_full_eval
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

from proper_research.learning.phase4a_world_model.models.transition_models import (
    ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual,
)
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.models.eval_rollout import rollout_torch_model_corrected
from proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training import compute_norm_stats
import proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout as dr
import proper_research.learning.phase4b_adaptive_prediction.models.protocol_ab as pab

RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
SWL_CKPT_DIR = RUN_DIR / "checkpoints_S_W_L"
SEC12_CKPT_DIR = RUN_DIR / "checkpoints_section12"
MAIN_DATA_DIR = RUN_DIR / "datasets/full"
MATCHED_DIR = RUN_DIR / "datasets/matched_conditions_AH"
HORIZONS = (1, 5, 15, 30)
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def full_metrics(vals: list[float]) -> dict:
    if not vals:
        return {}
    a = np.array(vals)
    return {
        "n": int(len(a)), "mean_mm": float(a.mean()), "rmse_mm": float(np.sqrt((a ** 2).mean())),
        "median_mm": float(np.median(a)), "p90_mm": float(np.percentile(a, 90)),
        "p95_mm": float(np.percentile(a, 95)), "max_mm": float(a.max()),
    }


def protocol_b_metrics(model, arrs_list, x_mean, x_std, hist_mean, hist_std) -> dict:
    per_h = {h: [] for h in HORIZONS}
    one_step = []
    for arrs in arrs_list:
        res = _quiet(pab.online_adaptation_rollout, model, arrs, x_mean, x_std, hist_mean, hist_std, horizons=HORIZONS, context_mode="causal")
        one_step.extend(res["one_step_err_mm"])
        for h in HORIZONS:
            per_h[h].extend(float(np.linalg.norm(p["pred_tip"] - p["true_tip"]) * 1000) for p in res["horizon_preds"][h])
    out = {"one_step": full_metrics(one_step)}
    for h in HORIZONS:
        out[f"h{h}"] = full_metrics(per_h[h])
    return out


def protocol_a_metrics(model, arrs_list, x_mean, x_std, hist_mean, hist_std, t0: int = 10) -> dict:
    per_h = {h: [] for h in HORIZONS}
    for arrs in arrs_list:
        if arrs["n_ticks"] < t0 + max(HORIZONS) + 1:
            continue
        res = _quiet(rollout_torch_model_corrected, model, arrs, t0, max(HORIZONS), x_mean, x_std, hist_mean, hist_std)
        true_, pred_ = res["true"], res["pred"]
        for h in HORIZONS:
            per_h[h].append(float(np.linalg.norm(pred_[h] - true_[h]) * 1000))
    return {f"h{h}": full_metrics(v) for h, v in per_h.items()}


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    # ---- episodes: test_short/test_long (main dataset) + 9 matched A-H conditions ----
    split_assign = json.loads((RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    train_ids = [eid for eid, s in split_of.items() if s == "train"]
    test_ids = [eid for eid, s in split_of.items() if s == "test"]

    episodes = {}
    for shard_file in sorted(MAIN_DATA_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep:
                episodes[ep[0].episode_id] = ep

    def mean_ins_mm(ep):
        return float(np.mean([tr.privileged.true_insertion_m for tr in ep])) * 1000.0

    test_short = [eid for eid in test_ids if mean_ins_mm(episodes[eid]) <= 40.0]
    test_long = [eid for eid in test_ids if mean_ins_mm(episodes[eid]) > 40.0]

    with open(MATCHED_DIR / "episodes_by_condition.pkl", "rb") as f:
        by_cond = pickle.load(f)

    print(f"[section13] building arrays... wall={time.time()-t_start:.0f}s")
    needed_main = sorted(set(test_short) | set(test_long))
    arrs = {}
    for eid in needed_main:
        lin = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
        arrs[eid] = _quiet(build_episode_arrays, episodes[eid], lin)
    group_arrs = {
        "test_short": [arrs[e] for e in test_short],
        "test_long": [arrs[e] for e in test_long],
    }
    for cond, eps in by_cond.items():
        group_arrs[f"cond_{cond}"] = []
        for ep in eps:
            lin = _quiet(linearize_corrected, plant, ep[0].observable)
            group_arrs[f"cond_{cond}"].append(_quiet(build_episode_arrays, ep, lin))
    print(f"[section13] arrays built for {sum(len(v) for v in group_arrs.values())} episodes, wall={time.time()-t_start:.0f}s")

    # ---- norm stats: recompute from L's train split (same as Section 10/11/12a) ----
    train_arrs = {}
    for eid in train_ids:
        lin = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
        train_arrs[eid] = _quiet(build_episode_arrays, episodes[eid], lin)
    x_mean, x_std, hist_mean, hist_std = compute_norm_stats(train_arrs, train_ids)
    del train_arrs
    print(f"[section13] norm stats ready, wall={time.time()-t_start:.0f}s")

    results = {}
    for model_name, ModelCls, ckpt_path, hist_len in [
        ("model_B_L_seed0", ModelB_LearnedTransition, SWL_CKPT_DIR / "L_model_B_seed0.pt", 5),
        ("model_C_L_seed0", ModelC_PhysicsResidual, SWL_CKPT_DIR / "L_model_C_seed0.pt", 5),
        ("model_D30_seed1", ModelD_AdaptivePhysicsResidual, SEC12_CKPT_DIR / "D30_seed1.pt", 30),
    ]:
        dr.HISTORY_LEN = hist_len
        pab.HISTORY_LEN = hist_len
        model = ModelCls()
        model.load_state_dict(torch.load(ckpt_path))
        model.eval()
        results[model_name] = {}
        for group_name, arrs_list in group_arrs.items():
            pa = protocol_a_metrics(model, arrs_list, x_mean, x_std, hist_mean, hist_std)
            pb = protocol_b_metrics(model, arrs_list, x_mean, x_std, hist_mean, hist_std)
            results[model_name][group_name] = {"protocol_A": pa, "protocol_B": pb}
            print(f"[section13] {model_name} / {group_name}: A.h15={pa.get('h15',{}).get('mean_mm')} B.h15={pb.get('h15',{}).get('mean_mm')} wall={time.time()-t_start:.0f}s", flush=True)

    (RUN_DIR / "SECTION13_PROTOCOL_AB_FULL_EVAL.json").write_text(json.dumps(results, indent=1))
    print(f"[section13] ALL DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
