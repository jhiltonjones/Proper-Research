"""Candidate-action ranking study (2026-12-13 Phase 3A directive, step
10 -- "a central objective of Phase 3A"). At representative saved
states, generates admissible candidate sequences (MPC's own solution,
hold, perturbations, alternative magnet-orientation trajectories),
evaluates every candidate under the analytical, learned-absolute,
learned-anchored and nonlinear-plant predictors with an IDENTICAL
tracking-cost definition, and reports: top-1 agreement with the plant,
Spearman rank correlation, cost regret, and computation time.

Representative states are drawn from BOTH the well-tracked early
segment and the later segment where the baseline run (see
``run_mpc_baseline.py``'s own report) develops substantial nullspace
posture drift -- deliberately, so the ranking study covers both
regimes, not just the easy one.

Run: python -m proper_research.learning.phase3a_sim.scripts.run_candidate_ranking
"""
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from proper_research.learning.phase3a_sim.candidates import build_candidate_set
from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv

OUT_DIR = Path("proper_research/learning/runs/phase3a_v1")
REPRESENTATIVE_TICKS = [10, 50, 90, 120, 150, 180, 205]
HORIZON = 10


def reference_window_base(env: FreeSpaceMPCEnv, control_index: int, horizon: int) -> np.ndarray:
    idx = np.clip(control_index + 1 + np.arange(horizon), 0, env.reference.sample_count - 1)
    r_pts = env.reference.desired_position_m[idx]
    return np.array([env.plant.base_frame.point_to_base(p) for p in r_pts])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)

    saved_states = {}
    with contextlib.redirect_stdout(buf):
        for k in range(max(REPRESENTATIVE_TICKS) + 1):
            if k in REPRESENTATIVE_TICKS:
                saved_states[k] = env.get_state()
            pred = env.analytical_default_action()
            step = env.step(pred.command)
            if step.terminated or step.truncated:
                break

    results = []
    for tick, state in saved_states.items():
        with contextlib.redirect_stdout(buf):
            env.restore_state(state)
            _, ctrl_obs = env._measure_and_observe()
            mpc_pred = env.analytical_default_action(ctrl_obs)
        mpc_seq = np.asarray(mpc_pred.raw_step.predicted_inputs, dtype=float)[:HORIZON]
        cand_set = build_candidate_set(
            mpc_sequence=mpc_seq, last_action=env.previous_input, horizon=HORIZON, seed=tick, limits=env.limits,
        )
        ref_base = reference_window_base(env, ctrl_obs.control_index, HORIZON)

        per_candidate = {}
        timing = {"analytical": [], "learned_absolute": [], "learned_anchored": [], "plant": []}
        for cand_name, seq in cand_set.items():
            with contextlib.redirect_stdout(buf):
                env.restore_state(state)
                evaluation = env.evaluate_candidate_sequence(seq, reference_positions_base_m=ref_base)
            per_candidate[cand_name] = {k: v["cost"] for k, v in evaluation.items()}
            for k in timing:
                timing[k].append(evaluation[k]["inference_time_s"])

        cand_names = list(per_candidate.keys())
        costs = {ev: np.array([per_candidate[c][ev] for c in cand_names]) for ev in ("analytical", "learned_absolute", "learned_anchored", "plant")}
        plant_best_idx = int(np.argmin(costs["plant"]))
        plant_best_name = cand_names[plant_best_idx]
        plant_best_cost = float(costs["plant"][plant_best_idx])

        tick_report = {"tick": tick, "control_index": ctrl_obs.control_index, "candidates": cand_names, "costs": {k: v.tolist() for k, v in costs.items()}}
        for ev in ("analytical", "learned_absolute", "learned_anchored"):
            ev_best_idx = int(np.argmin(costs[ev]))
            rho, _ = spearmanr(costs[ev], costs["plant"])
            regret = float(costs["plant"][ev_best_idx] - plant_best_cost)
            tick_report[ev] = {
                "top1_agrees_with_plant": bool(ev_best_idx == plant_best_idx),
                "chosen_candidate": cand_names[ev_best_idx],
                "spearman_rho_vs_plant": float(rho) if rho is not None else None,
                "cost_regret_vs_plant_best": regret,
                "mean_inference_time_s": float(np.mean(timing[ev])),
            }
        tick_report["plant_best_candidate"] = plant_best_name
        tick_report["plant_mean_inference_time_s"] = float(np.mean(timing["plant"]))
        results.append(tick_report)
        print(f"[candidate_ranking] tick {tick}: plant_best={plant_best_name}  "
              + "  ".join(f"{ev}:agree={tick_report[ev]['top1_agrees_with_plant']},rho={tick_report[ev]['spearman_rho_vs_plant']:.2f}"
                          for ev in ("analytical", "learned_absolute", "learned_anchored")))

    summary = {
        "horizon": HORIZON,
        "representative_ticks": REPRESENTATIVE_TICKS,
        "n_candidates_per_tick": len(cand_names),
        "per_tick": results,
    }
    for ev in ("analytical", "learned_absolute", "learned_anchored"):
        agree_frac = float(np.mean([r[ev]["top1_agrees_with_plant"] for r in results]))
        mean_rho = float(np.nanmean([r[ev]["spearman_rho_vs_plant"] for r in results]))
        mean_regret = float(np.mean([r[ev]["cost_regret_vs_plant_best"] for r in results]))
        mean_time = float(np.mean([r[ev]["mean_inference_time_s"] for r in results]))
        summary[f"{ev}_aggregate"] = {
            "top1_agreement_frac": agree_frac, "mean_spearman_rho": mean_rho,
            "mean_cost_regret": mean_regret, "mean_inference_time_s": mean_time,
        }
    summary["plant_aggregate"] = {"mean_inference_time_s": float(np.mean([r["plant_mean_inference_time_s"] for r in results]))}

    print("[candidate_ranking] SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "per_tick"}, indent=1))
    (OUT_DIR / "candidate_ranking_report.json").write_text(json.dumps(summary, indent=1))
    print(f"[candidate_ranking] DONE -> {OUT_DIR / 'candidate_ranking_report.json'}")


if __name__ == "__main__":
    main()
