"""Phase 4C Section 12b -- train DP (persistent recurrent context,
proper_research/learning/phase4c_extended_dynamics/models/persistent_context.py)
on dataset W (142 episodes, 25-90mm, matched coverage to D5/D15/D30's
comparison set) and evaluate on the same held-out test split, short/long
insertion partitions, horizons matching Section 10/11/12a. Single K=15
window (not the full curriculum D5/D15/D30 used) -- a disclosed scoping
simplification given DP's per-episode (unbatched) truncated-BPTT loop is
slower per-step than the batched sliding-window approach; W's smaller size
keeps total wall time reasonable at this K.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section12b_DP_training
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

from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training import compute_norm_stats
from proper_research.learning.phase4c_extended_dynamics.models.persistent_context import (
    ModelDP_PersistentContext, rollout_persistent_episode, verify_persistent_matches_gru,
)

MAIN_DATA_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full")
RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
CKPT_DIR = RUN_DIR / "checkpoints_section12"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
_buf = io.StringIO()
SEEDS = (0, 1, 2)
K = 15
N_EPOCHS, PATIENCE = 25, 6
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


def build_W(episodes, meta_by_id, split_of, target_ticks: int) -> list[int]:
    train_ids = [eid for eid, s in split_of.items() if s == "train"]
    band_eps = defaultdict(list)
    for eid in train_ids:
        m = meta_by_id[eid]
        if m["trajectory_family"] == "insertion_ramp":
            continue
        band_eps[m["start_mm"]].append(eid)
    per_band_target = target_ticks / len(band_eps)
    rng = np.random.default_rng(1)  # same seed as section10_11's build_S_W_L -> same W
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
    return w_ids


def eval_horizon_dp(model, arrs, x_mean, x_std, horizons):
    """Open-loop: run the persistent context causally from t=0 to t0=10,
    then continue the SAME persistent rollout (no reset) and read off
    errors at t0+h -- consistent with 'only real observations update
    persistent state' and 'no future measurement enters a horizon'."""
    n = arrs["n_ticks"]
    t0 = 10
    if n < t0 + max(horizons):
        return None
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    h = torch.zeros(1, model.context_dim)
    tip_pred = torch.from_numpy(arrs["true_tip"][0:1].copy())
    errs = {hh: None for hh in horizons}
    with torch.no_grad():
        for tick in range(t0 + max(horizons)):
            obs_raw = torch.from_numpy(np.concatenate([arrs["obs_flat"][tick], arrs["action"][tick]]).astype(np.float32)).unsqueeze(0)
            obs_raw = obs_raw.clone()
            from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import TIP_SLICE
            obs_raw[:, TIP_SLICE] = tip_pred
            x_in = (obs_raw - x_mean_t) / x_std_t
            nd_step = torch.from_numpy(arrs["nominal_delta"][tick]).unsqueeze(0)
            pred_delta = model(x_in, nominal_delta=nd_step, context=h)
            resid = pred_delta - nd_step
            entry = torch.cat([obs_raw, resid], dim=-1)
            h = model.step_context(entry, h)
            tip_pred = tip_pred + pred_delta
            step = tick + 1 - t0
            if step in horizons:
                true_disp = arrs["true_tip"][t0 + step] - arrs["true_tip"][t0]
                pred_disp = (tip_pred[0] - torch.from_numpy(arrs["true_tip"][t0])).numpy()
                errs[step] = float(np.linalg.norm(pred_disp - true_disp) * 1000)
    return errs


def main() -> None:
    diff = verify_persistent_matches_gru()
    print(f"[section12b] persistent-vs-GRU sanity check: max abs diff = {diff:.2e}")
    assert diff < 1e-4, "persistent context implementation does not match reference GRU semantics"

    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    episodes, meta_by_id = load_episodes_and_meta()
    split_assign = json.loads((RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    val_ids = [eid for eid, s in split_of.items() if s == "val"]
    test_ids = [eid for eid, s in split_of.items() if s == "test"]
    test_short = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) <= 40.0]
    test_long = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) > 40.0]

    w_ids = build_W(episodes, meta_by_id, split_of, target_ticks=12330)
    print(f"[section12b] W (DP train set): {len(w_ids)} episodes, {sum(meta_by_id[e]['n_ticks_generated'] for e in w_ids)} ticks")

    needed_ids = sorted(set(w_ids) | set(val_ids) | set(test_ids))
    arrs_by_id = {}
    for count, eid in enumerate(needed_ids):
        lin = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
        arrs_by_id[eid] = _quiet(build_episode_arrays, episodes[eid], lin)
        if count % 100 == 0:
            print(f"[section12b]   arrays {count+1}/{len(needed_ids)} wall={time.time()-t_start:.0f}s", flush=True)
    x_mean, x_std, _, _ = compute_norm_stats(arrs_by_id, w_ids)

    seed_results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ModelDP_PersistentContext()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3 / K)
        rng = np.random.default_rng(seed)
        best_val, best_state, no_improve = float("inf"), None, 0
        for epoch in range(N_EPOCHS):
            order = rng.permutation(len(w_ids))
            for idx in order:
                rollout_persistent_episode(model, arrs_by_id[w_ids[idx]], x_mean, x_std, K=K, lr=1e-3 / K, opt=opt)
            val_losses, val_n = 0.0, 0
            for eid in val_ids:
                l, n_w = rollout_persistent_episode(model, arrs_by_id[eid], x_mean, x_std, K=K, lr=0.0, opt=None)
                val_losses += l * n_w
                val_n += n_w
            val_mse = val_losses / max(1, val_n)
            if val_mse < best_val - 1e-9:
                best_val, best_state, no_improve = val_mse, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        print(f"[section12b] DP seed={seed} best_val_mse={best_val:.3e} wall={time.time()-t_start:.0f}s", flush=True)

        def eval_group(eids):
            errs = {h: [] for h in HORIZONS}
            for eid in eids:
                r = eval_horizon_dp(model, arrs_by_id[eid], x_mean, x_std, HORIZONS)
                if r is None:
                    continue
                for h in HORIZONS:
                    if r[h] is not None:
                        errs[h].append(r[h])
            return {str(h): {"mean_mm": float(np.mean(v)), "n": len(v)} for h, v in errs.items() if v}

        h_short, h_long = eval_group(test_short), eval_group(test_long)
        seed_results.append({"seed": seed, "horizon_mm_short_le40mm": h_short, "horizon_mm_long_gt40mm": h_long})
        torch.save(model.state_dict(), CKPT_DIR / f"DP_seed{seed}.pt")

    (RUN_DIR / "SECTION12B_DP_RESULTS.json").write_text(json.dumps({"DP": seed_results, "sanity_check_max_abs_diff": diff}, indent=1))
    print(f"[section12b] ALL DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
