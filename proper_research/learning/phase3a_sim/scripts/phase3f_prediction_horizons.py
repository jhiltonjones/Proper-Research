"""Phase 3F Part 5: re-evaluate the EXISTING Phase 2 M3 learned model
(NOT retrained) against the CORRECTED simulator (plant.py's state7/p7
fix applied 2026-12-14). Repeats Phase 3A's prediction-horizon
comparison (run_learned_prediction_horizons.py), now with all four
predictors Part 5 asks for -- (1) corrected nonlinear beam model [ground
truth], (2) existing analytical Jacobian predictor, (3) existing M3
learned model (absolute), (4) measurement-anchored M3 -- plus
directional-cosine accuracy, near-zero-true-displacement cases reported
separately, and an in-distribution/out-of-distribution split by
magnet-to-beam-base distance against the Phase 2 free_space_v1 sampling
bands (main/in-distribution vs extrap_close 90-120mm / extrap_far
550-850mm, per runs/free_space_v1/DATASET_AND_FEATURE_INVENTORY.md).

Does NOT retrain or fine-tune M3 in any way.

Run: python -m proper_research.learning.phase3a_sim.scripts.phase3f_prediction_horizons
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3f_corrected_baseline")
REPRESENTATIVE_TICKS = [10, 50, 90, 120, 150, 180, 205]
HORIZONS = [1, 3, 5, 10, 15, 30]
NEAR_ZERO_THRESHOLD_MM = 0.5  # true displacement below this: cosine is ill-defined, report separately
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def distribution_band(dist_mm: float) -> str:
    if 90.0 <= dist_mm <= 120.0:
        return "extrap_close"
    if 550.0 <= dist_mm <= 850.0:
        return "extrap_far"
    if 120.0 < dist_mm < 550.0:
        return "in_distribution_main"
    return "outside_documented_bands"


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
        from proper_research.hardware.online.rectangle_stage_a.common import (
            _calibrated_default_initial_poses_for_guard,
        )
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)
        beam_base_xyz_r = _calibrated_default_initial_poses_for_guard()

    max_h = max(HORIZONS)
    saved_states = {}
    with contextlib.redirect_stdout(_buf):
        for k in range(max(REPRESENTATIVE_TICKS) + 1):
            if k in REPRESENTATIVE_TICKS:
                saved_states[k] = env.get_state()
            pred = env.analytical_default_action()
            step = env.step(pred.command)
            if step.terminated or step.truncated:
                break

    per_tick = []
    for tick, state in saved_states.items():
        with contextlib.redirect_stdout(_buf):
            env.restore_state(state)
            _, ctrl_obs = env._measure_and_observe()
            mpc_pred = env.analytical_default_action(ctrl_obs)
            p7_now = env.plant.p7_from_state7(np.concatenate([ctrl_obs.z_meas[:6], [ctrl_obs.z_meas[6]]]))
            dist_to_beam_base_mm = float(np.linalg.norm(p7_now[0:3] - beam_base_xyz_r)) * 1000
            band = distribution_band(dist_to_beam_base_mm)

        full_seq = np.asarray(mpc_pred.raw_step.predicted_inputs, dtype=float)
        if full_seq.shape[0] < max_h:
            pad = np.tile(full_seq[-1:], (max_h - full_seq.shape[0], 1))
            full_seq = np.concatenate([full_seq, pad], axis=0)

        with contextlib.redirect_stdout(_buf):
            env.restore_state(state)
            plant_pred = env.predict_sequence(full_seq[:max_h], predictor="plant")
            env.restore_state(state)
            analytical_pred = env.predict_sequence(full_seq[:max_h], predictor="analytical")
            env.restore_state(state)
            abs_pred = env.predict_sequence(full_seq[:max_h], predictor="learned", anchor=False)
            env.restore_state(state)
            anchor_pred = env.predict_sequence(full_seq[:max_h], predictor="learned", anchor=True)

        current_tip = ctrl_obs.measured_tip_r_m.copy()
        by_horizon = {}
        for H in HORIZONS:
            if H > plant_pred["tip_base_m"].shape[0]:
                continue
            true_tip = plant_pred["tip_base_m"][H - 1]
            true_disp = true_tip - current_tip
            true_disp_mm = float(np.linalg.norm(true_disp) * 1000)
            near_zero = true_disp_mm < NEAR_ZERO_THRESHOLD_MM

            def err_and_cos(pred_tip_base_m: np.ndarray) -> dict | None:
                if H > pred_tip_base_m.shape[0]:
                    return None  # predictor's own horizon is shorter than H (e.g. analytical is bound to the MPC's N)
                pred_disp = pred_tip_base_m[H - 1] - current_tip
                err_mm = float(np.linalg.norm(pred_tip_base_m[H - 1] - true_tip) * 1000)
                rel_to_true_disp = (err_mm / true_disp_mm) if true_disp_mm > 1e-6 else float("nan")
                return {"error_mm": err_mm, "directional_cosine": cosine(pred_disp, true_disp),
                        "error_relative_to_true_displacement": rel_to_true_disp}

            analytical_tip = analytical_pred["tip_base_m"] if "tip_base_m" in analytical_pred else analytical_pred["tip_r_m"]
            by_horizon[H] = {
                "true_displacement_mm": true_disp_mm, "near_zero_displacement": near_zero,
                "analytical": err_and_cos(analytical_tip),
                "learned_absolute": err_and_cos(abs_pred["tip_base_m"]),
                "learned_anchored": err_and_cos(anchor_pred["tip_base_m"]),
            }
        per_tick.append({
            "tick": tick, "control_index": ctrl_obs.control_index,
            "magnet_to_beam_base_distance_mm": dist_to_beam_base_mm, "distribution_band": band,
            "by_horizon": by_horizon,
            "inference_time_s": {
                "plant": plant_pred["inference_time_s"], "analytical": analytical_pred["inference_time_s"],
                "learned_absolute": abs_pred["inference_time_s"], "learned_anchored": anchor_pred["inference_time_s"],
            },
        })
        def _fmt(v):
            ana = f"{v['analytical']['error_mm']:.2f}mm" if v["analytical"] else "N/A"
            return f"ana={ana} abs={v['learned_absolute']['error_mm']:.2f}mm anch={v['learned_anchored']['error_mm']:.2f}mm"
        print(f"[phase3f_horizons] tick {tick} ({band}, dist={dist_to_beam_base_mm:.0f}mm): " + "  ".join(
            f"H{H}: {_fmt(v)}" for H, v in by_horizon.items()
        ))

    # Aggregate, split by near-zero vs genuine displacement and by distribution band.
    aggregate = {}
    for H in HORIZONS:
        rows = [t["by_horizon"][H] for t in per_tick if H in t["by_horizon"]]
        for subset_name, subset in [
            ("all", rows),
            ("genuine_displacement_only", [r for r in rows if not r["near_zero_displacement"]]),
            ("near_zero_displacement_only", [r for r in rows if r["near_zero_displacement"]]),
        ]:
            if not subset:
                continue
            key = f"H{H}_{subset_name}"
            ana_rows = [r["analytical"] for r in subset if r["analytical"] is not None]
            entry = {
                "n": len(subset), "n_analytical_available": len(ana_rows),
                "mean_learned_absolute_error_mm": float(np.mean([r["learned_absolute"]["error_mm"] for r in subset])),
                "mean_learned_anchored_error_mm": float(np.mean([r["learned_anchored"]["error_mm"] for r in subset])),
                "mean_learned_absolute_cosine": float(np.nanmean([r["learned_absolute"]["directional_cosine"] for r in subset])),
                "mean_learned_anchored_cosine": float(np.nanmean([r["learned_anchored"]["directional_cosine"] for r in subset])),
            }
            if ana_rows:
                entry["mean_analytical_error_mm"] = float(np.mean([r["error_mm"] for r in ana_rows]))
                entry["mean_analytical_cosine"] = float(np.nanmean([r["directional_cosine"] for r in ana_rows]))
            else:
                entry["mean_analytical_error_mm"] = None
                entry["mean_analytical_cosine"] = None
                entry["analytical_note"] = "analytical predictor is bound to the MPC's own horizon (N=15); not available beyond H15"
            aggregate[key] = entry

    bands_seen = sorted({t["distribution_band"] for t in per_tick})
    report = {
        "horizons": HORIZONS, "near_zero_threshold_mm": NEAR_ZERO_THRESHOLD_MM,
        "distribution_bands_seen_in_this_trajectory": bands_seen,
        "aggregate": aggregate, "per_tick": per_tick,
    }
    out_path = OUT_DIR / "part5_prediction_horizons_corrected.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(f"[phase3f_horizons] bands seen: {bands_seen}")
    print(f"[phase3f_horizons] DONE -> {out_path}")


if __name__ == "__main__":
    main()
