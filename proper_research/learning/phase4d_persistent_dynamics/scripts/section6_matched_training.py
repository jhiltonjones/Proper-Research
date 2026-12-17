"""Phase 4D Section 6 -- matched training of Model BP (new) and Model DP
(retrained, full L dataset) on the SAME train/val/test split Phase 4C
used (SECTION9_SPLIT_ASSIGNMENT.json), >=3 seeds, methodology selected
via validation only (Section 6's own methodology-selection run --
SECTION6_METHODOLOGY_SELECTION.json -- picked one_step_only training
(K=1) with a causally-hypothetical imagined context over the full
curriculum, which scored WORSE on held-out validation MSE here; this is
reported as a finding, not assumed).

Model B's existing Phase 4C L-trained checkpoints
(runs/phase4c_extended_dynamics_v1/checkpoints_S_W_L/L_model_B_seed*.pt)
are reused as the parameter-matched memoryless control (same L split,
same seeds 0/1/2) rather than retrained, since retraining would exactly
duplicate already-existing, provenance-tracked work.

Run: python -m proper_research.learning.phase4d_persistent_dynamics.scripts.section6_matched_training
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
from proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training import compute_norm_stats
from proper_research.learning.phase4d_persistent_dynamics.models.persistent_dynamics import PersistentDynamicsModel, rollout_episode, _obs_action, _ground_step

PHASE4C_RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
MAIN_DATA_DIR = PHASE4C_RUN_DIR / "datasets/full"
OUT_DIR = Path("proper_research/learning/runs/phase4d_persistent_dynamics_v1")
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
_buf = io.StringIO()
SEEDS = (0, 1, 2)
# Selected methodology (SECTION6_METHODOLOGY_SELECTION_V3_BATCHED.json, run
# AFTER fixing both the dense-grounding bug and the dying-ReLU/batching bug
# -- the two earlier selection passes, run before those fixes, wrongly
# favoured one-step-only training; see SECTION6_TRAINING_RESULTS.md 6.1 for
# the full account): full multi-step curriculum, matching Phase 4B/4C's own
# CURRICULUM=(1,3,5,10,15) convention, with each model's own best imagined
# context mode (frozen for BP, causal_hypothetical for DP).
CURRICULUM = (1, 3, 5, 10, 15)
IMAGINED_MODE_BY_MODEL = {"BP": "frozen", "DP": "causal_hypothetical"}
N_EPOCHS_PER_STAGE, PATIENCE = 25, 6
EPISODES_PER_BATCH = 32  # matches Phase 4B/4C's own train_stage batch_size; one opt.step() per this many episodes' windows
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


def evaluate_horizons(model, arrs_list, x_mean, x_std, t0: int = 10) -> dict:
    """Simple open-loop Protocol-A-style evaluation: context grounded
    causally from episode start up to t0 (using the SAME true-residual
    grounding rollout_episode uses internally for K=1 windows), then one
    K=max(HORIZONS) imagined (frozen-context, matching Protocol A) window
    issued from t0."""
    per_h = {h: [] for h in HORIZONS}
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    with torch.no_grad():
        for arrs in arrs_list:
            n = arrs["n_ticks"]
            if n < t0 + max(HORIZONS) + 1:
                continue
            h = torch.zeros(1, model.context_dim)
            for t in range(1, t0):
                h = _ground_step(model, arrs, x_mean, x_std, h, t)
            tip_pred = torch.from_numpy(arrs["true_tip"][t0:t0 + 1].copy())
            for step in range(max(HORIZONS)):
                tick = t0 + step
                obs_raw = torch.from_numpy(_obs_action(arrs, tick, tip_override=tip_pred[0].numpy())).unsqueeze(0)
                x_in = (obs_raw - x_mean_t) / x_std_t
                nd_step = torch.from_numpy(arrs["nominal_delta"][tick]).unsqueeze(0)
                pred_delta = model(x_in, nominal_delta=nd_step, context=h)  # context FROZEN (Protocol A)
                tip_pred = tip_pred + pred_delta
                h_step = step + 1
                if h_step in HORIZONS:
                    true_disp = arrs["true_tip"][t0 + h_step] - arrs["true_tip"][t0]
                    pred_disp = (tip_pred[0] - torch.from_numpy(arrs["true_tip"][t0])).numpy()
                    per_h[h_step].append(float(np.linalg.norm(pred_disp - true_disp) * 1000))
    return {str(h): {"mean_mm": float(np.mean(v)), "n": len(v)} for h, v in per_h.items() if v}


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    episodes, meta_by_id = load_episodes_and_meta()
    split_assign = json.loads((PHASE4C_RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    train_ids = [eid for eid, s in split_of.items() if s == "train"]
    val_ids = [eid for eid, s in split_of.items() if s == "val"]
    test_ids = [eid for eid, s in split_of.items() if s == "test"]
    test_short = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) <= 40.0]
    test_long = [eid for eid in test_ids if episode_mean_insertion_mm(episodes[eid]) > 40.0]

    print(f"[section6] train={len(train_ids)} val={len(val_ids)} test_short={len(test_short)} test_long={len(test_long)}")
    print("[section6] building per-episode arrays...")
    needed_ids = sorted(set(train_ids) | set(val_ids) | set(test_short) | set(test_long))
    arrs_by_id = {}
    for count, eid in enumerate(needed_ids):
        lin = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
        arrs_by_id[eid] = _quiet(build_episode_arrays, episodes[eid], lin)
        if count % 200 == 0:
            print(f"[section6]   {count+1}/{len(needed_ids)} wall={time.time()-t_start:.0f}s", flush=True)
    print(f"[section6] arrays built. wall={time.time()-t_start:.0f}s")

    x_mean, x_std, _, _ = compute_norm_stats(arrs_by_id, train_ids)
    n_train_transitions = sum(arrs_by_id[e]["n_ticks"] for e in train_ids)

    results = {}
    for model_name, use_nominal in [("BP", False), ("DP", True)]:
        imagined_mode = IMAGINED_MODE_BY_MODEL[model_name]
        results[model_name] = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = PersistentDynamicsModel(use_nominal=use_nominal)
            rng = np.random.default_rng(seed)
            curve = []
            n_grad_updates = 0
            t_model_start = time.time()
            epochs_run = 0
            for K in CURRICULUM:
                stage_lr = 1e-3 / max(1, K)  # Phase 4B precedent: BPTT over longer K needs a smaller LR to stay stable
                opt = torch.optim.Adam(model.parameters(), lr=stage_lr)
                best_val, best_state, no_improve = float("inf"), None, 0
                for epoch in range(N_EPOCHS_PER_STAGE):
                    order = rng.permutation(train_ids)
                    train_loss, train_n = 0.0, 0
                    for batch_start in range(0, len(order), EPISODES_PER_BATCH):
                        batch_ids = order[batch_start:batch_start + EPISODES_PER_BATCH]
                        opt.zero_grad()
                        for eid in batch_ids:
                            l, nw = rollout_episode(model, arrs_by_id[eid], x_mean, x_std, K=K, opt=opt,
                                                     imagined_context_mode=imagined_mode, backward_only=True, loss_scale=len(batch_ids))
                            train_loss += l * nw
                            train_n += nw
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        opt.step()
                        n_grad_updates += 1
                    val_loss, val_n = 0.0, 0
                    for eid in val_ids:
                        l, nw = rollout_episode(model, arrs_by_id[eid], x_mean, x_std, K=K, opt=None, imagined_context_mode=imagined_mode)
                        val_loss += l * nw
                        val_n += nw
                    train_mse, val_mse = train_loss / train_n, val_loss / val_n
                    curve.append({"K": K, "epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
                    epochs_run += 1
                    if val_mse < best_val - 1e-9:
                        best_val, best_state, no_improve = val_mse, {k: v.clone() for k, v in model.state_dict().items()}, 0
                    else:
                        no_improve += 1
                    print(f"[section6] {model_name} seed={seed} K={K} epoch={epoch} train_mse={train_mse:.3e} val_mse={val_mse:.3e} wall={time.time()-t_model_start:.0f}s", flush=True)
                    if no_improve >= PATIENCE:
                        break
                if best_state is not None:
                    model.load_state_dict(best_state)
                print(f"[section6] {model_name} seed={seed} K={K} STAGE DONE best_val={best_val:.3e} wall={time.time()-t_model_start:.0f}s", flush=True)
            wall_s = time.time() - t_model_start
            h_short = evaluate_horizons(model, [arrs_by_id[e] for e in test_short], x_mean, x_std)
            h_long = evaluate_horizons(model, [arrs_by_id[e] for e in test_long], x_mean, x_std)
            torch.save(model.state_dict(), CKPT_DIR / f"{model_name}_seed{seed}.pt")
            results[model_name].append({
                "seed": seed, "param_count": model.param_count(), "epochs_run": epochs_run,
                "n_gradient_updates": n_grad_updates, "n_train_transitions_per_epoch": n_train_transitions,
                "best_val_mse": best_val, "wall_s": wall_s, "curve": curve,
                "horizon_mm_short_le40mm": h_short, "horizon_mm_long_gt40mm": h_long,
            })
            print(f"[section6] {model_name} seed={seed} DONE best_val={best_val:.3e} epochs={epochs_run} wall={wall_s:.0f}s", flush=True)

    (OUT_DIR / "SECTION6_TRAINING_RESULTS.json").write_text(json.dumps(results, indent=1))
    print(f"[section6] ALL DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
