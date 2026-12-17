"""Phase 3F Part 6: repeat the candidate-ranking evaluation
(run_candidate_ranking.py) with the CORRECTED simulator (plant.py's
state7/p7 fix, 2026-12-14) as the evaluation reference. Identical
candidate-generation procedure, costs, and feasibility criteria as the
original Phase 3A study; adds top-3 agreement, near-tied-candidate-set
reporting, improvement over random candidate selection, and improvement
over the nominal MPC candidate, as Part 6 of the 2026-12-14 directive
asks for.

Run: python -m proper_research.learning.phase3a_sim.scripts.phase3f_candidate_ranking
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

OUT_DIR = Path("proper_research/learning/runs/phase3f_corrected_baseline")
REPRESENTATIVE_TICKS = [10, 50, 90, 120, 150, 180, 205]
HORIZON = 10
NEAR_TIE_FRAC = 0.05  # candidates within 5% of the best plant cost are "near-tied"
_buf = io.StringIO()


def reference_window_base(env, control_index: int, horizon: int) -> np.ndarray:
    idx = np.clip(control_index + 1 + np.arange(horizon), 0, env.reference.sample_count - 1)
    r_pts = env.reference.desired_position_m[idx]
    return np.array([env.plant.base_frame.point_to_base(p) for p in r_pts])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.candidates import build_candidate_set
        from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)

    saved_states = {}
    with contextlib.redirect_stdout(_buf):
        for k in range(max(REPRESENTATIVE_TICKS) + 1):
            if k in REPRESENTATIVE_TICKS:
                saved_states[k] = env.get_state()
            pred = env.analytical_default_action()
            step = env.step(pred.command)
            if step.terminated or step.truncated:
                break

    rng_random_choice = np.random.default_rng(12345)
    results = []
    for tick, state in saved_states.items():
        with contextlib.redirect_stdout(_buf):
            env.restore_state(state)
            _, ctrl_obs = env._measure_and_observe()
            mpc_pred = env.analytical_default_action(ctrl_obs)
        mpc_seq = np.asarray(mpc_pred.raw_step.predicted_inputs, dtype=float)[:HORIZON]
        with contextlib.redirect_stdout(_buf):
            cand_set = build_candidate_set(
                mpc_sequence=mpc_seq, last_action=env.previous_input, horizon=HORIZON, seed=tick, limits=env.limits,
            )
            ref_base = reference_window_base(env, ctrl_obs.control_index, HORIZON)

        per_candidate = {}
        timing = {"analytical": [], "learned_absolute": [], "learned_anchored": [], "plant": []}
        for cand_name, seq in cand_set.items():
            with contextlib.redirect_stdout(_buf):
                env.restore_state(state)
                evaluation = env.evaluate_candidate_sequence(seq, reference_positions_base_m=ref_base)
            per_candidate[cand_name] = {k: v["cost"] for k, v in evaluation.items()}
            for k in timing:
                timing[k].append(evaluation[k]["inference_time_s"])

        cand_names = list(per_candidate.keys())
        costs = {ev: np.array([per_candidate[c][ev] for c in cand_names]) for ev in ("analytical", "learned_absolute", "learned_anchored", "plant")}
        plant_costs = costs["plant"]
        order_by_plant = np.argsort(plant_costs)
        plant_best_idx = int(order_by_plant[0])
        plant_best_cost = float(plant_costs[plant_best_idx])
        plant_top3_idx = set(int(i) for i in order_by_plant[:3])

        near_tied = [cand_names[i] for i in range(len(cand_names))
                     if plant_costs[i] <= plant_best_cost * (1 + NEAR_TIE_FRAC) + 1e-12]
        is_near_tied_set = len(near_tied) > 1

        mpc_idx = cand_names.index("mpc")
        mpc_plant_cost = float(plant_costs[mpc_idx])
        random_idx = int(rng_random_choice.integers(0, len(cand_names)))
        random_plant_cost = float(plant_costs[random_idx])

        tick_report = {
            "tick": tick, "control_index": ctrl_obs.control_index, "candidates": cand_names,
            "costs": {k: v.tolist() for k, v in costs.items()},
            "plant_best_candidate": cand_names[plant_best_idx], "plant_best_cost": plant_best_cost,
            "near_tied_candidate_set": near_tied, "is_near_tied": is_near_tied_set,
            "mpc_candidate_plant_cost": mpc_plant_cost, "random_candidate_plant_cost": random_plant_cost,
        }
        for ev in ("analytical", "learned_absolute", "learned_anchored"):
            ev_order = np.argsort(costs[ev])
            ev_best_idx = int(ev_order[0])
            ev_top3_idx = set(int(i) for i in ev_order[:3])
            rho, _ = spearmanr(costs[ev], plant_costs)
            regret = float(plant_costs[ev_best_idx] - plant_best_cost)
            chosen_plant_cost = float(plant_costs[ev_best_idx])
            tick_report[ev] = {
                "top1_agrees_with_plant": bool(ev_best_idx == plant_best_idx),
                "top3_overlap_with_plant_top3": len(ev_top3_idx & plant_top3_idx),
                "chosen_candidate": cand_names[ev_best_idx],
                "chosen_candidate_true_plant_cost": chosen_plant_cost,
                "spearman_rho_vs_plant": float(rho) if rho is not None else None,
                "cost_regret_vs_plant_best": regret,
                "improvement_over_random_frac": (
                    float((random_plant_cost - chosen_plant_cost) / random_plant_cost) if random_plant_cost > 1e-15 else float("nan")
                ),
                "improvement_over_mpc_nominal_frac": (
                    float((mpc_plant_cost - chosen_plant_cost) / mpc_plant_cost) if mpc_plant_cost > 1e-15 else float("nan")
                ),
                "mean_inference_time_s": float(np.mean(timing[ev])),
            }
        tick_report["plant_mean_inference_time_s"] = float(np.mean(timing["plant"]))
        results.append(tick_report)
        print(f"[phase3f_ranking] tick {tick}: plant_best={cand_names[plant_best_idx]} near_tied={is_near_tied_set} "
              + "  ".join(f"{ev}:agree={tick_report[ev]['top1_agrees_with_plant']},top3={tick_report[ev]['top3_overlap_with_plant_top3']}/3,rho={tick_report[ev]['spearman_rho_vs_plant']:.2f}"
                          for ev in ("analytical", "learned_absolute", "learned_anchored")))

    tied_results = [r for r in results if r["is_near_tied"]]
    untied_results = [r for r in results if not r["is_near_tied"]]
    summary = {
        "horizon": HORIZON, "representative_ticks": REPRESENTATIVE_TICKS,
        "n_candidates_per_tick": len(cand_names), "near_tie_frac_threshold": NEAR_TIE_FRAC,
        "n_ticks_near_tied": len(tied_results), "n_ticks_not_tied": len(untied_results),
        "per_tick": results,
    }
    for ev in ("analytical", "learned_absolute", "learned_anchored"):
        def agg(rows, label):
            if not rows:
                return None
            return {
                "n": len(rows),
                "top1_agreement_frac": float(np.mean([r[ev]["top1_agrees_with_plant"] for r in rows])),
                "top3_mean_overlap_of_3": float(np.mean([r[ev]["top3_overlap_with_plant_top3"] for r in rows])),
                "mean_spearman_rho": float(np.nanmean([r[ev]["spearman_rho_vs_plant"] for r in rows])),
                "mean_cost_regret": float(np.mean([r[ev]["cost_regret_vs_plant_best"] for r in rows])),
                "mean_improvement_over_random_frac": float(np.nanmean([r[ev]["improvement_over_random_frac"] for r in rows])),
                "mean_improvement_over_mpc_nominal_frac": float(np.nanmean([r[ev]["improvement_over_mpc_nominal_frac"] for r in rows])),
                "mean_inference_time_s": float(np.mean([r[ev]["mean_inference_time_s"] for r in rows])),
            }
        summary[f"{ev}_aggregate_all"] = agg(results, "all")
        summary[f"{ev}_aggregate_near_tied_only"] = agg(tied_results, "near_tied")
        summary[f"{ev}_aggregate_not_tied_only"] = agg(untied_results, "not_tied")
    summary["plant_aggregate"] = {"mean_inference_time_s": float(np.mean([r["plant_mean_inference_time_s"] for r in results]))}

    print("[phase3f_ranking] SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "per_tick"}, indent=1))
    out_path = OUT_DIR / "part6_candidate_ranking_corrected.json"
    out_path.write_text(json.dumps(summary, indent=1))
    print(f"[phase3f_ranking] DONE -> {out_path}")


if __name__ == "__main__":
    main()
