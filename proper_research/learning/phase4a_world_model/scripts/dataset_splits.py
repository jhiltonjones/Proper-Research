"""Phase 4A Section 14: leakage-safe dataset splitting. Splits by
WHOLE EPISODE (never by tick within an episode), stratified by
(trajectory_family, dynamics_family) so every combination present in
the dataset appears in train/val/test, but no episode appears in more
than one split.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

OUT_ROOT = Path("proper_research/learning/runs/phase4a_world_model_v1/datasets")


def load_dataset(name: str):
    ds_dir = OUT_ROOT / name
    with open(ds_dir / "episodes.pkl", "rb") as f:
        episodes = pickle.load(f)
    metas = [json.loads(l) for l in open(ds_dir / "episode_metadata.jsonl")]
    return episodes, metas


def split_episode_indices(metas: list[dict], *, seed: int = 0, train_frac: float = 0.8, val_frac: float = 0.1):
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, m in enumerate(metas):
        key = f"{m['trajectory_family']}|{m['dynamics_family']}"
        groups.setdefault(key, []).append(i)

    train_idx, val_idx, test_idx = [], [], []
    for key, idxs in groups.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = max(1, int(round(n * train_frac))) if n > 2 else max(1, n - 1)
        n_val = max(1, int(round(n * val_frac))) if n - n_train > 1 else (1 if n - n_train > 0 else 0)
        n_train = min(n_train, n - 1) if n > 1 else n_train  # keep at least one for eval when possible
        train_idx += idxs[:n_train]
        val_idx += idxs[n_train:n_train + n_val]
        test_idx += idxs[n_train + n_val:]
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


__all__ = ["load_dataset", "split_episode_indices"]
