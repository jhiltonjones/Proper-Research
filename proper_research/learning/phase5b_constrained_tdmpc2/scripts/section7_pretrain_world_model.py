"""Phase 5B Section 7 -- supervised world-model pretraining on the
REAL, existing Phase 4C dataset, actually executed (Phase 5A's own
Section 9.4 described this as the decided strategy but never ran it --
see SECTION7_PRETRAINING_RECONCILIATION.md for the reconciliation of
that contradiction).

Dataset: proper_research/learning/runs/phase4c_extended_dynamics_v1/
datasets/full/shard_*.pkl -- confirmed by direct inspection to already
store `Phase4ATransition` objects (the SAME `ObservableState`/
`PrivilegedState`/`TaskInfo` dataclasses this phase's environment and
world model use), contradicting the "different flat schema, nontrivial
alignment work" claim Phase 5A's training script made. No alignment
work was actually needed.

Trains ONLY the encoder + dynamics + physical decoder (never the reward
head, Q-ensemble, or policy prior -- the directive's explicit
instruction: "Do not pretrain reward or value heads using fabricated
rewards"; this dataset's `TaskInfo`/rewards were never computed under
ANY of this phase's reward conventions, so using them here would be
exactly that). Supervision is against the real, logged next-tip
position (`next_privileged.true_tip_rel_base_m`) via the physical
decoder, plus a self-consistency loss against the real NEXT
observation's own encoding (stop-gradient target) -- the same style of
loss the main RL trainer uses, just supervised by real logged
transitions instead of RL-collected ones. The REAL logged
`action_history` (already exactly matching `DELAY_WINDOW=3`, confirmed
by direct inspection) is used for every dynamics step -- never a
freshly reconstructed one -- and episode boundaries are respected
(sequences never cross from one episode's transitions into another's).
"""
from __future__ import annotations

import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, OBS_PHYS_DIM, DELAY_WINDOW

DATASET_GLOB = "proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full/shard_*.pkl"
OUT_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
HORIZON = 5
BATCH_SIZE = 64
N_STEPS = 3000
LR = 3e-4


def load_episodes(max_shards: int | None = None) -> list[list]:
    shard_paths = sorted(glob.glob(DATASET_GLOB))
    if max_shards is not None:
        shard_paths = shard_paths[:max_shards]
    episodes = []
    for path in shard_paths:
        with open(path, "rb") as f:
            episodes.extend(pickle.load(f))
    return episodes


def obs_phys_vec(observable) -> np.ndarray:
    return observable.as_flat_vector().astype(np.float32)


def sample_batch(episodes: list[list], batch_size: int, horizon: int, rng: np.random.Generator):
    obs0 = np.zeros((batch_size, OBS_PHYS_DIM), dtype=np.float32)
    action_windows = np.zeros((batch_size, horizon, DELAY_WINDOW * 7), dtype=np.float32)
    true_tips = np.zeros((batch_size, horizon, 3), dtype=np.float32)
    next_obs_phys = np.zeros((batch_size, horizon, OBS_PHYS_DIM), dtype=np.float32)
    mask = np.zeros((batch_size, horizon), dtype=np.float32)

    for b in range(batch_size):
        while True:
            ep = episodes[rng.integers(0, len(episodes))]
            if len(ep) >= 2:
                break
        start = int(rng.integers(0, len(ep)))
        obs0[b] = obs_phys_vec(ep[start].observable)
        for h in range(horizon):
            idx = start + h
            if idx >= len(ep):
                break
            tr = ep[idx]
            action_windows[b, h] = tr.next_observable.action_history.reshape(-1)
            true_tips[b, h] = tr.next_privileged.true_tip_rel_base_m
            next_obs_phys[b, h] = obs_phys_vec(tr.next_observable)
            mask[b, h] = 1.0
            if tr.terminated:
                break
    return (torch.as_tensor(obs0), torch.as_tensor(action_windows), torch.as_tensor(true_tips),
            torch.as_tensor(next_obs_phys), torch.as_tensor(mask))


def main():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    print("Loading Phase 4C dataset shards...", flush=True)
    episodes = load_episodes()
    n_transitions = sum(len(ep) for ep in episodes)
    print(f"Loaded {len(episodes)} episodes, {n_transitions} transitions.", flush=True)

    model = WorldModel()
    params = list(model.encoder.parameters()) + list(model.dynamics.parameters()) + list(model.decoder.parameters())
    opt = torch.optim.Adam(params, lr=LR)

    log = []
    t_start = time.time()
    for step in range(N_STEPS):
        obs0, action_windows, true_tips, next_obs_phys, mask = sample_batch(episodes, BATCH_SIZE, HORIZON, rng)
        z = model.encode(obs0)
        decoder_loss_total = 0.0
        consistency_loss_total = 0.0
        valid_count = 0.0
        for h in range(HORIZON):
            z = model.dynamics(z, action_windows[:, h])
            m = mask[:, h]
            pred_tip = model.predicted_tip(z)
            decoder_err = ((pred_tip - true_tips[:, h]) ** 2).sum(dim=-1) * m
            decoder_loss_total = decoder_loss_total + decoder_err.sum()

            with torch.no_grad():
                z_target = model.encode(next_obs_phys[:, h])
            consistency_err = ((z - z_target) ** 2).sum(dim=-1) * m
            consistency_loss_total = consistency_loss_total + consistency_err.sum()
            valid_count = valid_count + m.sum()

        valid_count = valid_count.clamp_min(1.0)
        decoder_loss = decoder_loss_total / valid_count
        consistency_loss = consistency_loss_total / valid_count
        loss = decoder_loss + consistency_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 20.0)
        opt.step()

        if step % 100 == 0 or step == N_STEPS - 1:
            decoder_rmse_mm = float(torch.sqrt(decoder_loss.detach() / 3.0)) * 1000.0  # per-axis-ish RMSE in mm
            entry = {"step": step, "decoder_loss": float(decoder_loss.item()),
                     "consistency_loss": float(consistency_loss.item()),
                     "decoder_rmse_mm": decoder_rmse_mm, "elapsed_s": time.time() - t_start}
            log.append(entry)
            print(f"step={step} decoder_loss={decoder_loss.item():.6f} "
                  f"consistency_loss={consistency_loss.item():.6f} decoder_rmse_mm={decoder_rmse_mm:.3f}", flush=True)

    ckpt_path = OUT_DIR / "world_model_pretrained.pt"
    torch.save(model.state_dict(), ckpt_path)
    with open(OUT_DIR / "section7_pretrain_log.json", "w") as f:
        json.dump({"n_episodes_used": len(episodes), "n_transitions_available": n_transitions,
                    "n_steps": N_STEPS, "batch_size": BATCH_SIZE, "horizon": HORIZON, "log": log}, f, indent=2)
    print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
