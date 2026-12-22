"""Phase 6, Section 3b -- grouped train/val/test split.

Grouping rule: every perturbation from one base configuration stays in
the same split (no neighbor leakage across splits). Additionally, one of
the 4 canonical perturbation directions is held out of TRAINING entirely
(across every base config, including train-split ones), so generalization
to an unseen base configuration and generalization to an unseen movement
direction can be assessed separately, as directed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
HELD_OUT_DIRECTION_ID = 3
SPLIT_SEED = 0


def main():
    base_configs = json.load(open(OUT_DIR / "section3_base_configs.json"))
    pairs = json.load(open(OUT_DIR / "section3_pairs.json"))

    rng = np.random.default_rng(SPLIT_SEED)
    ids = np.array([b["base_config_id"] for b in base_configs])
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    train_ids = set(ids[:n_train].tolist())
    val_ids = set(ids[n_train:n_train + n_val].tolist())
    test_ids = set(ids[n_train + n_val:].tolist())
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)

    def split_of(cfg_id):
        if cfg_id in train_ids:
            return "train"
        if cfg_id in val_ids:
            return "val"
        return "test"

    # Training pairs: train-split base configs, held-in directions only.
    # Held-out-direction eval pairs: ANY base config (train or not), the held-out direction only.
    # Val/test pairs: val/test-split base configs, all directions (both held-in and held-out).
    train_pairs, val_pairs, test_pairs, heldout_direction_pairs = [], [], [], []
    for p in pairs:
        s = split_of(p["base_config_id"])
        if p["direction_id"] == HELD_OUT_DIRECTION_ID:
            heldout_direction_pairs.append(p)
            if s != "train":
                (val_pairs if s == "val" else test_pairs).append(p)
            continue
        if s == "train":
            train_pairs.append(p)
        elif s == "val":
            val_pairs.append(p)
        else:
            test_pairs.append(p)

    splits = {
        "held_out_direction_id": HELD_OUT_DIRECTION_ID,
        "base_config_split": {"train": sorted(train_ids), "val": sorted(val_ids), "test": sorted(test_ids)},
        "n_train_pairs": len(train_pairs), "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs),
        "n_heldout_direction_pairs_total": len(heldout_direction_pairs),
        "n_heldout_direction_pairs_from_train_configs":
            sum(1 for p in heldout_direction_pairs if split_of(p["base_config_id"]) == "train"),
    }
    print(json.dumps(splits, indent=2))

    with open(OUT_DIR / "section3_splits.json", "w") as f:
        json.dump({
            "meta": splits,
            "train_pairs": train_pairs, "val_pairs": val_pairs, "test_pairs": test_pairs,
            "heldout_direction_pairs": heldout_direction_pairs,
        }, f)
    print(f"Saved {OUT_DIR / 'section3_splits.json'}")


if __name__ == "__main__":
    main()
