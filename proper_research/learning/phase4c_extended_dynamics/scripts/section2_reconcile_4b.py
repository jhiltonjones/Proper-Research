"""Phase 4C Section 2: reconcile the apparent Phase 4B inconsistency.

PHASE4B_MANIFEST.md's Section 4 table reported one-step "control"
numbers (e.g. Model B one-step h=30 = 1.23mm) that were computed
on-the-fly inside section11_visualizations.py's fig01 plotting
function and NEVER SAVED to a reproducible JSON file -- a genuine
audit gap. This script re-runs that exact evaluation (same 33 held-out
test episodes, same t0=10, same corrected nominal term, same
normalization) for every model/strategy and SAVES the result, so the
claim "Model A outperforms every learned model at h>=3" can be checked
directly against one consolidated table instead of two separately-
computed manifest tables.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section2_reconcile_4b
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
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.models.eval_rollout import rollout_torch_model_corrected

B4B_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
OUT_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
CKPT_MULTISTEP = B4B_DIR / "checkpoints_multistep"
CKPT_ONESTEP = Path("proper_research/learning/runs/phase4a_world_model_v1/checkpoints")
_buf = io.StringIO()
T0 = 10
HORIZONS = (1, 3, 5, 10, 15, 30)
SEEDS = (0, 1, 2)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def load_model(name, seed, multistep):
    cls = {"model_B": ModelB_LearnedTransition, "model_C": ModelC_PhysicsResidual, "model_D": ModelD_AdaptivePhysicsResidual}[name]
    path = (CKPT_MULTISTEP / f"{name}_seed{seed}_multistep.pt") if multistep else (CKPT_ONESTEP / f"{name}_seed{seed}.pt")
    m = cls()
    m.load_state_dict(torch.load(path))
    m.eval()
    return m


def eval_model_all_seeds(name, multistep, test_arrs, x_mean, x_std, hist_mean, hist_std):
    per_seed = {}
    for seed in SEEDS:
        m = load_model(name, seed, multistep)
        errs = {h: [] for h in HORIZONS}
        for arrs in test_arrs:
            tr = rollout_torch_model_corrected(m, arrs, T0, max(HORIZONS), x_mean, x_std, hist_mean, hist_std)
            for h in HORIZONS:
                errs[h].append(float(np.linalg.norm(tr["pred"][h] - tr["true"][h]) * 1000))
        per_seed[seed] = {str(h): {"mean_mm": float(np.mean(errs[h])), "n": len(errs[h])} for h in HORIZONS}
    # aggregate across seeds: mean of per-seed means, plus seed-to-seed std (NOT episode-level std -- reported separately)
    agg = {}
    for h in HORIZONS:
        vals = [per_seed[s][str(h)]["mean_mm"] for s in SEEDS]
        agg[str(h)] = {"mean_across_seeds_mm": float(np.mean(vals)), "std_across_seeds_mm": float(np.std(vals)), "per_seed_mm": vals}
    return {"per_seed": per_seed, "aggregate": agg}


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()
    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)
    eligible = [i for i in test_i if metas[i]["n_ticks_generated"] >= T0 + max(HORIZONS)]
    print(f"[sec2] n eligible test episodes: {len(eligible)}")

    test_arrs = []
    for i in eligible:
        ep = episodes[i]
        lin = _quiet(linearize_corrected, plant, ep[0].observable)
        test_arrs.append(_quiet(build_episode_arrays, ep, lin))

    norm = json.loads((B4B_DIR / "normalization_stats_multistep.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    sec3 = json.loads((B4B_DIR / "SECTION3_BASELINE_INVESTIGATION.json").read_text())
    assert sec3["n_episodes"] == len(eligible), f"test-set mismatch: Section 3 used {sec3['n_episodes']} episodes, this re-run uses {len(eligible)}"
    assert sec3["t0"] == T0

    consolidated = {
        "n_test_episodes": len(eligible), "t0": T0, "horizons": list(HORIZONS),
        "model_A_corrected_relinearized_at_t0": {h: sec3["models"]["analytical_corrected_relinearized_at_t0"][str(h)] for h in HORIZONS},
        "zero_motion": {h: sec3["models"]["zero_motion"][str(h)] for h in HORIZONS},
        "causal_constant_velocity": {h: sec3["models"]["causal_constant_velocity"][str(h)] for h in HORIZONS},
    }
    for name in ("model_B", "model_C", "model_D"):
        for multistep, key in ((False, f"{name}_onestep_PhaseA_control"), (True, f"{name}_multistep_Phase4B")):
            print(f"[sec2] evaluating {key}...", flush=True)
            consolidated[key] = eval_model_all_seeds(name, multistep, test_arrs, x_mean, x_std, hist_mean, hist_std)

    # ---- build the single human-readable table (best single number per model/strategy at each horizon = mean across seeds)
    table_rows = []
    for key in ["model_A_corrected_relinearized_at_t0", "zero_motion", "causal_constant_velocity",
                "model_B_onestep_PhaseA_control", "model_B_multistep_Phase4B",
                "model_C_onestep_PhaseA_control", "model_C_multistep_Phase4B",
                "model_D_onestep_PhaseA_control", "model_D_multistep_Phase4B"]:
        row = {"model": key}
        for h in HORIZONS:
            entry = consolidated[key]
            if "aggregate" in entry:
                row[f"h{h}"] = round(entry["aggregate"][str(h)]["mean_across_seeds_mm"], 3)
            else:
                row[f"h{h}"] = round(entry[h]["mean_mm"], 3)
        table_rows.append(row)

    # which model is best at each horizon?
    best_at_horizon = {}
    for h in HORIZONS:
        best = min(table_rows, key=lambda r: r[f"h{h}"])
        best_at_horizon[f"h{h}"] = {"model": best["model"], "mean_mm": best[f"h{h}"]}

    consolidated["_table_rows"] = table_rows
    consolidated["_best_model_per_horizon"] = best_at_horizon

    out_path = OUT_DIR / "SECTION2_CONSOLIDATED_COMPARISON.json"
    out_path.write_text(json.dumps(consolidated, indent=1))

    print("\n[sec2] CONSOLIDATED TABLE (mean mm, mean-across-3-seeds for learned models):")
    header = "model".ljust(32) + "".join(f"h={h}".rjust(9) for h in HORIZONS)
    print(header)
    for row in table_rows:
        print(row["model"].ljust(32) + "".join(f"{row[f'h{h}']:9.3f}" for h in HORIZONS))
    print("\n[sec2] best model per horizon:", json.dumps(best_at_horizon, indent=1))
    print(f"[sec2] DONE -> {out_path}")


if __name__ == "__main__":
    main()
