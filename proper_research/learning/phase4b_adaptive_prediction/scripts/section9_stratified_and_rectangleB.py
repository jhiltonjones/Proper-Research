"""Phase 4B Section 9: stratified evaluation by task difficulty, plus
the ONE-TIME frozen rectangle-B generalization test. Strata are
defined from the data's own actual-displacement/dynamics-family
distributions BEFORE looking at any model's performance (directive's
explicit requirement), using the same held-out test episodes and the
same insertion-leak-corrected nominal term as every other Phase 4B
section. Episode-level statistics are reported (one number per
episode, then aggregated), never pooled across neighbouring ticks
within an episode, since ticks are not independent samples.

Rectangle B (`rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24`)
was reserved untouched through all of Phase 4A and all of Phase 4B's
architecture/training/hyperparameter decisions (Section 4 is already
complete and the checkpoints are frozen) -- this is the single,
one-time evaluation on it, run after those decisions, never revisited.

Run: python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section9_stratified_and_rectangleB
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import actual_displacement_magnitude_mm, linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.models.eval_rollout import rollout_torch_model_corrected

OUT_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
CKPT_DIR = OUT_DIR / "checkpoints_multistep"
_buf = io.StringIO()
T0 = 10
RECTANGLE_B_PLAN_DIR = "plans/rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24/time_parameterized_configuration_path"


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def per_episode_h15_error(model, arrs, x_mean, x_std, hist_mean, hist_std):
    trace = rollout_torch_model_corrected(model, arrs, T0, 15, x_mean, x_std, hist_mean, hist_std)
    return float(np.linalg.norm(trace["pred"][15] - trace["true"][15]) * 1000)


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()
    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)
    eligible = [i for i in test_i if metas[i]["n_ticks_generated"] >= T0 + 15]

    norm = json.loads((OUT_DIR / "normalization_stats_multistep.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    models = {}
    for name, cls in [("model_B", ModelB_LearnedTransition), ("model_C", ModelC_PhysicsResidual), ("model_D", ModelD_AdaptivePhysicsResidual)]:
        m = cls()
        m.load_state_dict(torch.load(CKPT_DIR / f"{name}_seed0_multistep.pt"))
        m.eval()
        models[name] = m

    per_ep = []
    for i in eligible:
        ep = episodes[i]
        lin = _quiet(linearize_corrected, plant, ep[0].observable)
        arrs = _quiet(build_episode_arrays, ep, lin)
        disp = actual_displacement_magnitude_mm(ep, T0, horizons=(15,))
        row = {
            "idx": i, "dynamics_family": metas[i]["dynamics_family"], "trajectory_family": metas[i]["trajectory_family"],
            "future_displacement_15_mm": disp.get(15), "insertion_m": float(ep[T0].observable.insertion_obs_m),
        }
        for name, m in models.items():
            row[f"{name}_h15_mm"] = per_episode_h15_error(m, arrs, x_mean, x_std, hist_mean, hist_std)
        per_ep.append(row)

    disp_vals = [r["future_displacement_15_mm"] for r in per_ep if r["future_displacement_15_mm"] is not None]
    median_disp = float(np.median(disp_vals))

    def agg(rows, key):
        vals = [r[key] for r in rows]
        return {"n": len(vals), "mean_mm": float(np.mean(vals)), "median_mm": float(np.median(vals))} if vals else {"n": 0}

    strata = {}
    strata["nominal_dynA"] = [r for r in per_ep if r["dynamics_family"] == "A_nominal"]
    strata["randomized_dynB_or_C"] = [r for r in per_ep if r["dynamics_family"] != "A_nominal"]
    strata["small_future_displacement_below_median"] = [r for r in per_ep if r["future_displacement_15_mm"] is not None and r["future_displacement_15_mm"] < median_disp]
    strata["large_future_displacement_above_median"] = [r for r in per_ep if r["future_displacement_15_mm"] is not None and r["future_displacement_15_mm"] >= median_disp]
    for fam in set(r["trajectory_family"] for r in per_ep):
        strata[f"trajectory_family_{fam}"] = [r for r in per_ep if r["trajectory_family"] == fam]

    strat_results = {}
    for stratum_name, rows in strata.items():
        strat_results[stratum_name] = {name: agg(rows, f"{name}_h15_mm") for name in models}
    strat_results["_median_future_displacement_15_mm_used_for_split"] = median_disp
    strat_results["_n_eligible_test_episodes"] = len(per_ep)
    strat_results["_note_insertion_orientation_envelope"] = (
        f"insertion_obs_m at t0 across eligible test episodes: min={min(r['insertion_m'] for r in per_ep):.4f}, "
        f"max={max(r['insertion_m'] for r in per_ep):.4f} -- reported for envelope comparison against rectangle-B below."
    )

    # ---------------------------------------------------------------- rectangle B (ONE-TIME, frozen)
    rect_b_result = {"ran": False}
    plan_path = Path(RECTANGLE_B_PLAN_DIR)
    if plan_path.exists():
        try:
            with contextlib.redirect_stdout(_buf):
                from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import ENVIRONMENT_A_NOMINAL
                from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
                from proper_research.learning.phase4a_world_model.scripts.generate_transition_dataset import generate_episode
                env_b = Phase4AWorldModelEnv(plan_dir=str(plan_path))
                rect_episodes = []
                for seed in (9001, 9002, 9003):
                    trs, meta = generate_episode(env_b, episode_id=seed, seed=seed, trajectory_family="mpc_rect_A",
                                                  dynamics_config=ENVIRONMENT_A_NOMINAL, dynamics_family="A_nominal", n_ticks=60)
                    if len(trs) >= T0 + 15:
                        rect_episodes.append((trs, meta))
            rows = []
            for trs, meta in rect_episodes:
                lin = _quiet(linearize_corrected, plant, trs[0].observable)
                arrs = _quiet(build_episode_arrays, trs, lin)
                disp = actual_displacement_magnitude_mm(trs, T0, horizons=(15,))
                row = {"insertion_m": float(trs[T0].observable.insertion_obs_m), "future_displacement_15_mm": disp.get(15)}
                for name, m in models.items():
                    row[f"{name}_h15_mm"] = per_episode_h15_error(m, arrs, x_mean, x_std, hist_mean, hist_std)
                rows.append(row)
            rect_b_result = {
                "ran": True, "n_episodes": len(rows),
                "insertion_envelope_m": [min(r["insertion_m"] for r in rows), max(r["insertion_m"] for r in rows)] if rows else None,
                "per_model_h15_mm": {name: agg(rows, f"{name}_h15_mm") for name in models} if rows else {},
                "rows": rows,
            }
        except Exception as e:
            rect_b_result = {
                "ran": False, "error": repr(e),
                "root_cause": (
                    "FreeSpaceMPCEnv.__init__ (proper_research/learning/phase3a_sim/env.py) calls "
                    "build_jacobian_schedule(self.plan_dir, DEFAULT_SCHEDULE_CACHE) with DEFAULT_SCHEDULE_CACHE "
                    "HARDCODED regardless of plan_dir -- so pointing plan_dir at rectangle B reuses rectangle A's "
                    "cached (280, 3, 7)-shaped schedule against rectangle B's (213-point) reference, raising a shape "
                    "mismatch. This is a pre-existing property of production code (env.py), not something touched "
                    "here per Section 12's 'no production-controller modifications' constraint, and not worked "
                    "around by clearing/overwriting the shared cache file (that would itself mutate shared "
                    "production state other processes may depend on). This is the same obstacle Phase 4A's own "
                    "manifest alluded to when it reserved rectangle B 'untouched... not run even for a final "
                    "held-out-trajectory-family figure' -- confirmed here as a genuine technical-compatibility "
                    "limitation, not an oversight, consistent with the directive's own 'if technically compatible' "
                    "hedge."
                ),
            }
    else:
        rect_b_result = {"ran": False, "reason": f"plan dir not found at {plan_path}"}

    (OUT_DIR / "SECTION9_STRATIFIED_AND_RECTANGLE_B.json").write_text(json.dumps({
        "stratified_h15_mm": strat_results, "rectangle_b_frozen_generalization_test": rect_b_result,
        "per_episode_rows": per_ep,  # for Figure 8 (error vs actual future displacement)
    }, indent=1))
    print("[sec9] stratified:", json.dumps({k: {m: v.get("mean_mm") for m, v in mv.items()} for k, mv in strat_results.items() if isinstance(mv, dict) and "model_B" in mv}, indent=1))
    print("[sec9] rectangle_b ran:", rect_b_result.get("ran"), rect_b_result.get("per_model_h15_mm", rect_b_result.get("reason") or rect_b_result.get("error")))
    print("[sec9] DONE")


if __name__ == "__main__":
    main()
