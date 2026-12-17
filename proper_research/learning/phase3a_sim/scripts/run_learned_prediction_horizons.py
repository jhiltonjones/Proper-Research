"""Learned (M3) prediction interface validation across horizons
(2026-12-13 Phase 3A directive, step 9): at representative states,
roll the MPC's own chosen input forward and compare the learned
predictor's absolute and measurement-anchored predictions against the
nonlinear reference plant at horizons 1, 3, 5, 10, 15, 30.

Run: python -m proper_research.learning.phase3a_sim.scripts.run_learned_prediction_horizons
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv

OUT_DIR = Path("proper_research/learning/runs/phase3a_v1")
REPRESENTATIVE_TICKS = [10, 50, 90, 120, 150, 180, 205]
HORIZONS = [1, 3, 5, 10, 15, 30]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)

    max_h = max(HORIZONS)
    saved_states = {}
    with contextlib.redirect_stdout(buf):
        for k in range(max(REPRESENTATIVE_TICKS) + 1):
            if k in REPRESENTATIVE_TICKS:
                saved_states[k] = env.get_state()
            pred = env.analytical_default_action()
            step = env.step(pred.command)
            if step.terminated or step.truncated:
                break

    per_tick = []
    for tick, state in saved_states.items():
        with contextlib.redirect_stdout(buf):
            env.restore_state(state)
            _, ctrl_obs = env._measure_and_observe()
            mpc_pred = env.analytical_default_action(ctrl_obs)
        full_seq = np.asarray(mpc_pred.raw_step.predicted_inputs, dtype=float)
        if full_seq.shape[0] < max_h:
            # MPC horizon (N=15) is shorter than the largest requested
            # horizon (30) -- pad with a HOLD of the last planned
            # command, a disclosed extrapolation beyond the controller's
            # own prediction window, not a new assumption about future
            # actuation.
            pad = np.tile(full_seq[-1:], (max_h - full_seq.shape[0], 1))
            full_seq = np.concatenate([full_seq, pad], axis=0)

        with contextlib.redirect_stdout(buf):
            env.restore_state(state)
            plant_pred = env.predict_sequence(full_seq[:max_h], predictor="plant")
            env.restore_state(state)
            abs_pred = env.predict_sequence(full_seq[:max_h], predictor="learned", anchor=False)
            env.restore_state(state)
            anchor_pred = env.predict_sequence(full_seq[:max_h], predictor="learned", anchor=True)

        by_horizon = {}
        for H in HORIZONS:
            if H > plant_pred["tip_base_m"].shape[0]:
                continue
            true_tip = plant_pred["tip_base_m"][H - 1]
            err_abs_mm = float(np.linalg.norm(abs_pred["tip_base_m"][H - 1] - true_tip) * 1000)
            err_anchor_mm = float(np.linalg.norm(anchor_pred["tip_base_m"][H - 1] - true_tip) * 1000)
            by_horizon[H] = {"abs_error_mm": err_abs_mm, "anchored_error_mm": err_anchor_mm}
        per_tick.append({"tick": tick, "control_index": ctrl_obs.control_index, "by_horizon": by_horizon,
                          "learned_inference_time_s": abs_pred["inference_time_s"],
                          "plant_inference_time_s": plant_pred["inference_time_s"]})
        print(f"[learned_horizons] tick {tick}: " + "  ".join(
            f"H{H}: abs={v['abs_error_mm']:.2f}mm anch={v['anchored_error_mm']:.2f}mm" for H, v in by_horizon.items()))

    summary = {"horizons": HORIZONS, "per_tick": per_tick}
    for H in HORIZONS:
        abs_errs = [t["by_horizon"][H]["abs_error_mm"] for t in per_tick if H in t["by_horizon"]]
        anch_errs = [t["by_horizon"][H]["anchored_error_mm"] for t in per_tick if H in t["by_horizon"]]
        summary[f"H{H}_aggregate"] = {
            "mean_abs_error_mm": float(np.mean(abs_errs)), "mean_anchored_error_mm": float(np.mean(anch_errs)),
            "anchoring_helps_frac": float(np.mean([a < b for a, b in zip(anch_errs, abs_errs)])),
        }
    print("[learned_horizons] SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "per_tick"}, indent=1))
    (OUT_DIR / "learned_prediction_horizons_report.json").write_text(json.dumps(summary, indent=1))
    print(f"[learned_horizons] DONE -> {OUT_DIR / 'learned_prediction_horizons_report.json'}")


if __name__ == "__main__":
    main()
