"""Phase 4C Section 12a -- train D15/D30 (longer sliding-window context,
same ContextEncoderGRU architecture, same multi-step curriculum/budget as
Section 10/11's D5) on dataset L (73.4k transitions, 25-90mm, where B/C
showed genuine value in Section 10/11). D5 itself is NOT retrained here --
its Section 10/11 checkpoints (checkpoints_S_W_L/L_model_D_seed*.pt) are
reused directly as the D5 condition, for a fair, already-computed baseline.

HISTORY_LEN (window length fed to ContextEncoderGRU) is overridden via a
runtime module-attribute patch on differentiable_rollout/protocol_ab --
no file on disk is edited, and the patch is reverted at the end of this
process's own run (irrelevant to any other process since each Python
process has its own module state).

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section12a_D15_D30_training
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
import torch.nn as nn

from proper_research.learning.phase4a_world_model.models.transition_models import ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
import proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout as dr
from proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training import (
    compute_norm_stats, make_windows, train_stage, evaluate_test_horizon, CURRICULUM,
)

MAIN_DATA_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full")
RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
CKPT_DIR = RUN_DIR / "checkpoints_section12"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
_buf = io.StringIO()
SEEDS = (0, 1, 2)
HORIZONS = (1, 3, 5, 10, 15, 30)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def load_episodes_and_meta():
    metas = [json.loads(l) for l in open(MAIN_DATA_DIR / "episode_metadata.jsonl")]
    meta_by_id = {m["episode_id"]: m for m in metas}
    episodes = {}
    for shard_file in sorted(MAIN_DATA_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep:
                episodes[ep[0].episode_id] = ep
    return episodes, meta_by_id


def episode_mean_insertion_mm(ep) -> float:
    return float(np.mean([tr.privileged.true_insertion_m for tr in ep])) * 1000.0


def train_one_history_len(hist_len: int, arrs_by_id, train_ids, val_ids, test_short, test_long, x_mean, x_std):
    dr.HISTORY_LEN = hist_len  # runtime-only patch; reverted by caller
    import proper_research.learning.phase4b_adaptive_prediction.models.protocol_ab as pab
    pab.HISTORY_LEN = hist_len

    # history-conditioned normalization stats need the SAME hist_len for the
    # proxy residual concat width to stay consistent with compute_norm_stats'
    # own formula (obs_action + 3-dim residual proxy) -- unaffected by
    # hist_len itself (it is a per-tick feature stat, not per-window), so
    # x_mean/x_std/hist_mean/hist_std from compute_norm_stats are reused as-is.
    _, _, hist_mean, hist_std = compute_norm_stats(arrs_by_id, train_ids)

    seed_results = []
    for seed in SEEDS:
        model = ModelD_AdaptivePhysicsResidual()
        t0 = time.time()
        for K in CURRICULUM:
            windows_train = make_windows(arrs_by_id, train_ids, K)
            windows_val = make_windows(arrs_by_id, val_ids, K)
            stage_lr = 1e-3 / max(1, K)
            model, curve, best_val = train_stage(
                model, windows_train, windows_val, x_mean, x_std, hist_mean, hist_std, K,
                seed=seed, n_epochs=25, patience=6, batch_size=64, lr=stage_lr,
            )
        print(f"[section12a] D{hist_len} seed={seed} best_val_mse={best_val:.3e} wall={time.time()-t0:.0f}s", flush=True)
        h_short = evaluate_test_horizon(model, [arrs_by_id[i] for i in test_short], t0=10, horizons=HORIZONS, x_mean=x_mean, x_std=x_std, hist_mean=hist_mean, hist_std=hist_std)
        h_long = evaluate_test_horizon(model, [arrs_by_id[i] for i in test_long], t0=10, horizons=HORIZONS, x_mean=x_mean, x_std=x_std, hist_mean=hist_mean, hist_std=hist_std)
        seed_results.append({"seed": seed, "horizon_mm_short_le40mm": h_short, "horizon_mm_long_gt40mm": h_long})
        torch.save(model.state_dict(), CKPT_DIR / f"D{hist_len}_seed{seed}.pt")
    return seed_results


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    episodes, meta_by_id = load_episodes_and_meta()
    split_assign = json.loads((RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    train_ids = [eid for eid, s in split_of.items() if s == "train"]
    val_ids = [eid for eid, s in split_of.items() if s == "val"]
    test_ids = [eid for eid, s in split_of.items() if s == "test"]
    test_short = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) <= 40.0]
    test_long = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) > 40.0]

    print("[section12a] building per-episode arrays for train+val+test...")
    needed_ids = sorted(set(train_ids) | set(val_ids) | set(test_ids))
    arrs_by_id = {}
    for count, eid in enumerate(needed_ids):
        lin = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
        arrs_by_id[eid] = _quiet(dr.build_episode_arrays, episodes[eid], lin)
        if count % 200 == 0:
            print(f"[section12a]   {count+1}/{len(needed_ids)} wall={time.time()-t_start:.0f}s", flush=True)
    print(f"[section12a] arrays built. wall={time.time()-t_start:.0f}s")

    x_mean, x_std, _, _ = compute_norm_stats(arrs_by_id, train_ids)

    results = {}
    for hist_len in (15, 30):
        print(f"\n[section12a] === training D{hist_len} ===", flush=True)
        results[f"D{hist_len}"] = train_one_history_len(hist_len, arrs_by_id, train_ids, val_ids, test_short, test_long, x_mean, x_std)

    (RUN_DIR / "SECTION12A_D15_D30_RESULTS.json").write_text(json.dumps(results, indent=1))
    print(f"\n[section12a] ALL DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
