"""Phase 6, Section 7 -- short-sequence testing, AFTER the local-response
check (Section 5/6), using PRESCRIBED feasible action sequences only --
no planner, no policy. Propagates the real actuator-delay model
(`DelayAccumulator`, the same one every other phase uses) and analytical
FK to obtain future magnet configurations; the model itself only ever
sees those FK-derived configurations, never the nonlinear solver, and
never a future MEASURED tip position (open-loop: the anchored forecast
uses only the model's own current-vs-future difference).

Anchoring itself is not a new discovery here -- Phase 5D already
established and used this convention; it is reused, not re-derived.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.delay_model import DelayAccumulator, DELAY_SAMPLES_JOINTS
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase6_response_learning.scripts.section3_generate_paired_dataset import magnet_pose_base
from proper_research.learning.phase6_response_learning.scripts.section5_evaluate import load_model

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
L_FIXED = 0.0475
HORIZONS = [1, 3, 5, 15]
MAX_H = max(HORIZONS)
VELOCITY_FRACTION = 0.6  # of the 0.10 rad/s joint-velocity limit -- a clearly feasible, not edge-of-limit, prescribed rate
JOINT_VEL_LIMIT = 0.10


def featurize_from_parts(magnet_pos_base_m, dipole_dir_base, insertion_m) -> np.ndarray:
    return np.concatenate([np.asarray(magnet_pos_base_m) * 1000.0, np.asarray(dipole_dir_base), [insertion_m * 1000.0]])


def run_one_sequence(plant, predict_fn, q0, direction, seq_id):
    acc = DelayAccumulator()
    acc.reset(q0=q0, L0=L_FIXED)
    u_joint_rate = VELOCITY_FRACTION * JOINT_VEL_LIMIT * direction  # feasible, prescribed, fixed for the whole sequence

    true_tips_mm = []
    magnet_feats = []
    for h in range(MAX_H + 1):
        q_phys = acc.q_phys()
        state7 = np.concatenate([q_phys, [L_FIXED]])
        res = plant.solve(state7, commit=False)  # ground truth ONLY, never fed to the model
        true_tips_mm.append(res.tip_base_m * 1000.0)
        magnet_pos_base, dipole_base, _ = magnet_pose_base(plant, state7)
        magnet_feats.append(featurize_from_parts(magnet_pos_base, dipole_base, L_FIXED))
        if h < MAX_H:
            acc.advance(u_joint_rate, 0.0)

    X_seq = np.array(magnet_feats)  # (MAX_H+1, 7) -- current magnet config at every tick, FK-derived only
    pred_abs_mm = predict_fn(X_seq)  # model's own absolute prediction at every tick, independent per-tick
    pred_anchor_mm = true_tips_mm[0] + (pred_abs_mm - pred_abs_mm[0])  # anchored to tick-0's TRUE tip; never uses true_tips_mm[h>0]

    out = {"seq_id": seq_id, "by_horizon": {}}
    for h in HORIZONS:
        err_abs = float(np.linalg.norm(pred_abs_mm[h] - true_tips_mm[h]))
        err_anchor = float(np.linalg.norm(pred_anchor_mm[h] - true_tips_mm[h]))
        out["by_horizon"][h] = {"abs_forecast_err_mm": err_abs, "anchored_forecast_err_mm": err_anchor}
    return out


def main():
    plant = NonlinearFreeSpacePlant()
    base_configs = json.load(open(OUT_DIR / "section3_base_configs.json"))
    splits = json.load(open(OUT_DIR / "section3_splits.json"))
    base_by_id = {b["base_config_id"]: b for b in base_configs}
    test_ids = splits["meta"]["base_config_split"]["test"]

    rng = np.random.default_rng(11)
    directions = [rng.normal(size=6) for _ in range(2)]
    directions = [d / np.linalg.norm(d) for d in directions]

    results = {"A": [], "B": []}
    for variant in ["A", "B"]:
        predict_fn = load_model(variant, seed=0)  # seed 0 representative; full per-seed table not needed for a go/no-go sequence check
        seq_results = []
        for cfg_id in test_ids:
            q0 = np.asarray(base_by_id[cfg_id]["q_rad"])
            for d_idx, direction in enumerate(directions):
                seq_results.append(run_one_sequence(plant, predict_fn, q0, direction, f"cfg{cfg_id}_dir{d_idx}"))
        results[variant] = seq_results

    summary = {"A": {}, "B": {}}
    for variant in ["A", "B"]:
        for h in HORIZONS:
            abs_errs = [r["by_horizon"][h]["abs_forecast_err_mm"] for r in results[variant]]
            anchor_errs = [r["by_horizon"][h]["anchored_forecast_err_mm"] for r in results[variant]]
            summary[variant][h] = {
                "abs_forecast_mean_mm": float(np.mean(abs_errs)), "abs_forecast_p95_mm": float(np.percentile(abs_errs, 95)),
                "anchored_forecast_mean_mm": float(np.mean(anchor_errs)), "anchored_forecast_p95_mm": float(np.percentile(anchor_errs, 95)),
            }
    print(json.dumps(summary, indent=2))
    with open(OUT_DIR / "section6_sequence_test.json", "w") as f:
        json.dump({"summary": summary, "per_sequence": results}, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section6_sequence_test.json'}")


if __name__ == "__main__":
    main()
