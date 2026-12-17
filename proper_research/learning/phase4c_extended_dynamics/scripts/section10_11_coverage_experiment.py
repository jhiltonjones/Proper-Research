"""Phase 4C Section 10/11 -- controlled data-coverage experiment. Builds
three training datasets from the Section 9 TRAIN split only (val/test
untouched):
  S: ~12.3k transitions, insertion 25-40mm only (fixed-midpoint episodes,
     start_mm<=37.5 -- the natural volume available at this coverage from
     Section 6's episode design; see SECTION10 writeup for why this,
     not the nominal "~20k", is the matched-volume target actually used).
  W: SAME total volume as S, stratified evenly across all 13 bands, 25-90mm.
  L: the full train split (710 episodes, ~74.5k transitions), 25-90mm.

Trains Models B/C/D (Phase 4A/4B architectures, unmodified) on each of
S/W/L with the SAME multi-step curriculum Phase 4B validated (K=1,3,5,10,15),
3 seeds each (9 dataset/model combos x 3 seeds = 27 runs), evaluated on the
SAME held-out Section-9 test split, reported separately for test episodes
whose mean true insertion is <=40mm ("short") vs >40mm ("long"). Model A
(analytical, no training) is evaluated once on the same test partitions for
reference.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section10_11_coverage_experiment
"""
from __future__ import annotations

import contextlib
import io
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase4a_world_model.models.transition_models import (
    ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual,
)
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.models.eval_rollout import rollout_torch_model_corrected
from proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training import (
    compute_norm_stats, make_windows, train_stage, evaluate_test_horizon, CURRICULUM,
)

MAIN_DATA_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full")
RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
CKPT_DIR = RUN_DIR / "checkpoints_S_W_L"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
_buf = io.StringIO()
SEEDS = (0, 1, 2)
MODEL_CLASSES = {"model_B": ModelB_LearnedTransition, "model_C": ModelC_PhysicsResidual, "model_D": ModelD_AdaptivePhysicsResidual}
N_EPOCHS, PATIENCE, BATCH_SIZE = 25, 6, 64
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


def build_S_W_L(episodes, meta_by_id, split_of):
    train_ids = [eid for eid, s in split_of.items() if s == "train"]

    s_ids = [eid for eid in train_ids if meta_by_id[eid]["trajectory_family"] != "insertion_ramp" and meta_by_id[eid]["start_mm"] <= 37.5]
    n_target = sum(meta_by_id[eid]["n_ticks_generated"] for eid in s_ids)

    band_eps = defaultdict(list)
    for eid in train_ids:
        m = meta_by_id[eid]
        if m["trajectory_family"] == "insertion_ramp":
            continue
        band_eps[m["start_mm"]].append(eid)
    per_band_target = n_target / len(band_eps)
    rng = np.random.default_rng(1)
    w_ids = []
    for band, eids in band_eps.items():
        eids = list(eids)
        rng.shuffle(eids)
        acc = 0
        for eid in eids:
            if acc >= per_band_target:
                break
            w_ids.append(eid)
            acc += meta_by_id[eid]["n_ticks_generated"]

    l_ids = train_ids

    def total_ticks(ids):
        return sum(meta_by_id[e]["n_ticks_generated"] for e in ids)

    print(f"[section10] S: {len(s_ids)} episodes, {total_ticks(s_ids)} ticks")
    print(f"[section10] W: {len(w_ids)} episodes, {total_ticks(w_ids)} ticks")
    print(f"[section10] L: {len(l_ids)} episodes, {total_ticks(l_ids)} ticks")
    return {"S": s_ids, "W": w_ids, "L": l_ids}


def episode_mean_insertion_mm(ep) -> float:
    return float(np.mean([tr.privileged.true_insertion_m for tr in ep])) * 1000.0


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    print("[section10] loading dataset + split assignment...")
    episodes, meta_by_id = load_episodes_and_meta()
    split_assign = json.loads((RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}

    datasets = build_S_W_L(episodes, meta_by_id, split_of)
    val_ids = [eid for eid, s in split_of.items() if s == "val"]
    test_ids = [eid for eid, s in split_of.items() if s == "test"]
    test_short = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) <= 40.0]
    test_long = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) > 40.0]
    print(f"[section10] test split: {len(test_ids)} episodes ({len(test_short)} short<=40mm, {len(test_long)} long>40mm)")

    print("[section10] building per-episode arrays (linearization) for all needed episodes...")
    needed_ids = sorted(set(datasets["L"]) | set(val_ids) | set(test_ids))
    arrs_by_id = {}
    for count, eid in enumerate(needed_ids):
        lin = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
        arrs_by_id[eid] = _quiet(build_episode_arrays, episodes[eid], lin)
        if count % 100 == 0:
            print(f"[section10]   arrays {count+1}/{len(needed_ids)} wall={time.time()-t_start:.0f}s", flush=True)
    print(f"[section10] arrays built for {len(arrs_by_id)} episodes. wall={time.time()-t_start:.0f}s")

    results = {}
    for ds_name, train_ids_ds in datasets.items():
        print(f"\n[section10] === dataset {ds_name}: {len(train_ids_ds)} episodes ===", flush=True)
        x_mean, x_std, hist_mean, hist_std = compute_norm_stats(arrs_by_id, train_ids_ds)
        results[ds_name] = {}
        for model_name, cls in MODEL_CLASSES.items():
            seed_results = []
            for seed in SEEDS:
                model = cls()
                if model_name == "model_B":
                    nn.init.zeros_(model.net[-1].weight)
                    nn.init.zeros_(model.net[-1].bias)
                for K in CURRICULUM:
                    windows_train = make_windows(arrs_by_id, train_ids_ds, K)
                    windows_val = make_windows(arrs_by_id, val_ids, K)
                    stage_lr = 1e-3 / max(1, K)
                    model, curve, best_val = train_stage(
                        model, windows_train, windows_val, x_mean, x_std, hist_mean, hist_std, K,
                        seed=seed, n_epochs=N_EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE, lr=stage_lr,
                    )
                print(f"[section10] {ds_name}/{model_name} seed={seed} K={CURRICULUM[-1]} best_val_mse={best_val:.3e} wall={time.time()-t_start:.0f}s", flush=True)

                test_arrs_short = [arrs_by_id[i] for i in test_short]
                test_arrs_long = [arrs_by_id[i] for i in test_long]
                h_short = evaluate_test_horizon(model, test_arrs_short, t0=10, horizons=HORIZONS, x_mean=x_mean, x_std=x_std, hist_mean=hist_mean, hist_std=hist_std)
                h_long = evaluate_test_horizon(model, test_arrs_long, t0=10, horizons=HORIZONS, x_mean=x_mean, x_std=x_std, hist_mean=hist_mean, hist_std=hist_std)
                seed_results.append({"seed": seed, "horizon_mm_short_le40mm": h_short, "horizon_mm_long_gt40mm": h_long})
                torch.save(model.state_dict(), CKPT_DIR / f"{ds_name}_{model_name}_seed{seed}.pt")
            results[ds_name][model_name] = seed_results

    # ---- Model A (analytical), no training, evaluated once on the same test partitions ----
    def eval_model_a(test_eids):
        errs = {h: [] for h in HORIZONS}
        for eid in test_eids:
            arrs = arrs_by_id[eid]
            n = arrs["n_ticks"]
            t0 = 10
            if n < t0 + max(HORIZONS):
                continue
            cum = np.zeros(3)
            for h in range(1, max(HORIZONS) + 1):
                cum = cum + arrs["nominal_delta"][t0 + h - 1]
                if h in HORIZONS:
                    true_disp = arrs["true_tip"][t0 + h] - arrs["true_tip"][t0]
                    e = float(np.linalg.norm(cum - true_disp) * 1000)
                    errs[h].append(e)
        return {str(h): {"mean_mm": float(np.mean(v)), "n": len(v)} for h, v in errs.items() if v}

    results["model_A_analytical"] = {"short_le40mm": eval_model_a(test_short), "long_gt40mm": eval_model_a(test_long)}

    (RUN_DIR / "SECTION10_11_SWL_RESULTS.json").write_text(json.dumps(results, indent=1))
    print(f"\n[section10] ALL DONE wall={time.time()-t_start:.0f}s -> SECTION10_11_SWL_RESULTS.json")


if __name__ == "__main__":
    main()
