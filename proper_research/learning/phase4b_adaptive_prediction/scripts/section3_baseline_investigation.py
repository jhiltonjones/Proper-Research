"""Phase 4B Section 3: investigate the constant-displacement anomaly,
implement corrected causal baselines, and characterize how much actual
future motion the dataset contains at each horizon.

Run: python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section3_baseline_investigation
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase4a_world_model.models.recursive_rollout import HORIZONS, horizon_errors_mm, rollout_nonlearned
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import (
    actual_displacement_magnitude_mm, rollout_analytical_corrected, rollout_causal_constant_velocity, rollout_zero_motion,
)

OUT_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
_buf = io.StringIO()
T0 = 10  # prediction start tick -- leaves >=30 future ticks in every family (shortest episodes are 40 ticks)


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
        plant = NonlinearFreeSpacePlant()

    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)
    eligible = [i for i in test_i if metas[i]["n_ticks_generated"] >= T0 + 30]
    n_eval = min(len(eligible), 40)
    print(f"[sec3] {len(eligible)} eligible test episodes (len>=T0+30), evaluating {n_eval}")

    displacement_mags = {h: [] for h in HORIZONS}
    per_model_errs = {
        "zero_motion": {h: [] for h in HORIZONS},
        "causal_constant_velocity": {h: [] for h in HORIZONS},
        "analytical_corrected_relinearized_at_t0": {h: [] for h in HORIZONS},
        "ORIGINAL_BUGGY_constant_displacement": {h: [] for h in HORIZONS},
        "ORIGINAL_Model_A_true_insertion": {h: [] for h in HORIZONS},
    }

    for ep_i in eligible[:n_eval]:
        ep = episodes[ep_i]
        for h, v in actual_displacement_magnitude_mm(ep, T0).items():
            displacement_mags[h].append(v)

        for h, e in horizon_errors_mm(rollout_zero_motion(ep, T0)).items():
            per_model_errs["zero_motion"][h].append(e)
        for h, e in horizon_errors_mm(rollout_causal_constant_velocity(ep, T0)).items():
            per_model_errs["causal_constant_velocity"][h].append(e)
        with contextlib.redirect_stdout(_buf):
            r = rollout_analytical_corrected(ep, plant, T0)
        for h, e in horizon_errors_mm(r).items():
            per_model_errs["analytical_corrected_relinearized_at_t0"][h].append(e)

        # ORIGINAL (buggy) comparators, episode-start (t0=0), matching Phase 4A's own protocol exactly, for direct comparison
        tr0 = ep[0]
        state7_0_true = np.concatenate([tr0.observable.q_meas_rad, [tr0.privileged.true_insertion_m]])
        with contextlib.redirect_stdout(_buf):
            lin_orig = linearize(plant, state7_0_true)
        for h, e in horizon_errors_mm(rollout_nonlearned("constant_displacement", ep, lin_orig)).items():
            per_model_errs["ORIGINAL_BUGGY_constant_displacement"][h].append(e)
        for h, e in horizon_errors_mm(rollout_nonlearned("analytical_A", ep, lin_orig)).items():
            per_model_errs["ORIGINAL_Model_A_true_insertion"][h].append(e)

    report = {
        "t0": T0, "n_episodes": n_eval,
        "actual_future_displacement_mm": {str(h): {"mean": float(np.mean(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))} for h, v in displacement_mags.items() if v},
        "models": {},
    }
    for name, by_h in per_model_errs.items():
        report["models"][name] = {str(h): {"mean_mm": float(np.mean(v)), "median_mm": float(np.median(v))} for h, v in by_h.items() if v}

    out_path = OUT_DIR / "SECTION3_BASELINE_INVESTIGATION.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"[sec3] DONE -> {out_path}")


if __name__ == "__main__":
    main()
