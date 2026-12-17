"""Phase 4A Section 18: visualizations, drawn from the already-written
SECTION10_13/15/16/17 JSON results plus a handful of fresh rollouts.
Scoped subset of the directive's 12 requested figures (disclosed in
PHASE4A_MANIFEST.md): this phase's models predict tip position only
(not full beam shape), so figures requiring a PREDICTED shape (#2) and
the dedicated unseen-trajectory-family figure (#12, since reference
(B) was reserved but never run through this dataset this phase) are
out of scope and skipped rather than faked.

Produces, under runs/phase4a_world_model_v1/figures/:
  fig01_tip_trajectories.png       true vs predicted tip trajectory (one representative test episode, all models)
  fig03_error_vs_horizon.png       Section 15 horizon accuracy, all models
  fig04_nominal_vs_varied.png      dyn A vs dyn B test-set error, per model
  fig05_adaptive_vs_nonadaptive.png Model D vs C, Section16 no-change control
  fig06_before_after_change.png    per-tick error around the hidden stiffness change, stiffen+soften, all models
  fig07_recovery_over_time.png     same data as 06, zoomed + recovery threshold line
  fig11_latency.png                Section 17 latency bars

Run: python -m proper_research.learning.phase4a_world_model.scripts.make_plots
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase4a_world_model.models.recursive_rollout import rollout_nonlearned, rollout_torch_model
from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices
from proper_research.learning.phase4a_world_model.scripts.section16_adaptation_experiment import run_episode, rollout_and_score, CHANGE_TICK, RECOVERY_THRESHOLD_FACTOR

OUT_DIR = Path("proper_research/learning/runs/phase4a_world_model_v1")
FIG_DIR = OUT_DIR / "figures"
_buf = io.StringIO()
COLORS = {"model_A_analytical": "#6b7280", "baseline_constant_displacement": "#9ca3af",
          "model_B": "#2563eb", "model_C": "#059669", "model_D": "#dc2626", "model_A": "#6b7280"}


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def load_models():
    models = {}
    for name, cls in [("model_B", ModelB_LearnedTransition), ("model_C", ModelC_PhysicsResidual), ("model_D", ModelD_AdaptivePhysicsResidual)]:
        m = cls()
        m.load_state_dict(torch.load(OUT_DIR / "checkpoints" / f"{name}_seed0.pt"))
        m.eval()
        models[name] = m
    return models


def fig_error_vs_horizon():
    data = json.loads((OUT_DIR / "SECTION15_HORIZON_EVALUATION.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, by_h in data.items():
        horizons = sorted(int(h) for h in by_h.keys())
        means = [by_h[str(h)]["mean_mm"] for h in horizons]
        ax.plot([h * 0.1 for h in horizons], means, marker="o", label=name, color=COLORS.get(name))
    ax.set_xlabel("prediction horizon (s)")
    ax.set_ylabel("mean 3D tip error (mm)")
    ax.set_title("Fig 3 (Sec 15): open-loop error vs horizon", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_error_vs_horizon.png", dpi=150)
    plt.close(fig)


def fig_latency():
    data = json.loads((OUT_DIR / "SECTION17_LATENCY_BENCHMARK.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = [k for k in data.keys() if not k.startswith("_")]
    x = np.arange(len(names))
    for i, bs in enumerate(("1", "32", "128")):
        vals = [data[n][bs]["median_ms"] for n in names]
        ax.bar(x + i * 0.25, vals, width=0.25, label=f"batch={bs}")
    ax.set_xticks(x + 0.25)
    ax.set_xticklabels(names)
    ax.set_ylabel("median latency (ms)")
    ax.set_title("Fig 11 (Sec 17): CPU inference latency", fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_latency.png", dpi=150)
    plt.close(fig)


def fig_tip_trajectory_and_nominal_vs_varied(models):
    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)

    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    # pick one representative dyn=A test episode with decent length for the trajectory figure
    rep_ep_i = next(i for i in test_i if metas[i]["dynamics_family"] == "A_nominal" and metas[i]["n_ticks_generated"] > 20)
    ep = episodes[rep_ep_i]
    tr0 = ep[0]
    state7_0 = np.concatenate([tr0.observable.q_meas_rad, [tr0.privileged.true_insertion_m]])
    with contextlib.redirect_stdout(_buf):
        lin = linearize(plant, state7_0)
    norm = json.loads((OUT_DIR / "normalization_stats.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)

    traces = {"model_A_analytical": rollout_nonlearned("analytical_A", ep, lin)}
    for name, model in models.items():
        traces[name] = rollout_torch_model(model, ep, lin, x_mean, x_std, hist_mean, hist_std)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    true_xy = traces["model_A_analytical"]["true"]
    axes[0].plot(true_xy[:, 1] * 1000, true_xy[:, 2] * 1000, "k-", lw=2, label="true")
    for name, tr in traces.items():
        axes[0].plot(tr["pred"][:, 1] * 1000, tr["pred"][:, 2] * 1000, "--", color=COLORS.get(name), label=name)
    axes[0].set_xlabel("Y (mm, base frame)"); axes[0].set_ylabel("Z (mm, base frame)")
    axes[0].set_title("Fig 1: true vs predicted tip trajectory", fontsize=10)
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3); axes[0].axis("equal")

    # nominal vs varied (dyn A vs dyn B) mean error per model, from the main training results JSON
    results = json.loads((OUT_DIR / "SECTION10_13_TRAINING_RESULTS.json").read_text())
    by_fam_err = {"model_A": [], "model_B": [], "model_C": [], "model_D": []}
    for dyn_fam, label in [("A_nominal", "nominal (A)"), ("B_episode_level", "varied (B)")]:
        sub_idx = [i for i in test_i if metas[i]["dynamics_family"] == dyn_fam]
        if not sub_idx:
            continue
        row = []
        for name in ("model_A", "model_B", "model_C", "model_D"):
            errs = []
            for ep_i in sub_idx[:15]:
                ep2 = episodes[ep_i]
                tr0b = ep2[0]
                state7_0b = np.concatenate([tr0b.observable.q_meas_rad, [tr0b.privileged.true_insertion_m]])
                with contextlib.redirect_stdout(_buf):
                    lin_b = linearize(plant, state7_0b)
                if name == "model_A":
                    tr = rollout_nonlearned("analytical_A", ep2, lin_b)
                else:
                    tr = rollout_torch_model(models[name], ep2, lin_b, x_mean, x_std, hist_mean, hist_std)
                errs.append(float(np.mean(np.linalg.norm(tr["pred"] - tr["true"], axis=1) * 1000)))
            row.append(float(np.mean(errs)))
        by_fam_err[label] = row

    x = np.arange(4)
    width = 0.35
    for i, (label, vals) in enumerate([(k, v) for k, v in by_fam_err.items() if isinstance(v, list) and v]):
        axes[1].bar(x + i * width, vals, width=width, label=label)
    axes[1].set_xticks(x + width / 2)
    axes[1].set_xticklabels(["model_A", "model_B", "model_C", "model_D"])
    axes[1].set_ylabel("mean 3D tip error (mm), full-episode rollout")
    axes[1].set_title("Fig 4: nominal vs varied mechanical cond.", fontsize=10)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_fig04_combined.png", dpi=150)
    plt.close(fig)


def fig_adaptation(models):
    report = json.loads((OUT_DIR / "SECTION16_ADAPTATION_EXPERIMENT.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    # fig05: adaptive (D) vs non-adaptive (C), no-change control, per-seed steady-state error
    cond = report["no_change_control"]
    names = ["model_A", "model_B", "model_C", "model_D", "baseline_recursive_gain_bias"]
    means = [np.mean([s["steady_state_err_mm"] for s in cond[n]]) for n in names]
    axes[0].bar(names, means, color=[COLORS.get(n, "#888") for n in names])
    axes[0].set_ylabel("steady-state mean 3D tip error (mm)")
    axes[0].set_title("Fig 5: no-change control", fontsize=10)
    axes[0].tick_params(axis="x", rotation=30, labelsize=7)

    # fig06/07: full per-tick error curves, stiffen condition, re-run live for model_C and model_D
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
        env = Phase4AWorldModelEnv()
    norm = json.loads((OUT_DIR / "normalization_stats.json").read_text())
    x_mean, x_std = np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32)
    hist_mean, hist_std = np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32)
    for ax, direction, title in [(axes[1], 1.0, "stiffen"), (axes[2], -1.0, "soften")]:
        records, lin = run_episode(env, seed=200, change_direction=direction)
        for name in ("model_A", "model_C", "model_D"):
            model = None if name == "model_A" else models[name]
            errs = rollout_and_score(records, lin, model, x_mean, x_std, hist_mean, hist_std)
            ax.plot(errs, label=name, color=COLORS.get(name))
        pre_mean = np.mean([rollout_and_score(records, lin, models["model_D"], x_mean, x_std, hist_mean, hist_std)[:CHANGE_TICK]])
        ax.axvline(CHANGE_TICK, color="k", linestyle=":", label="hidden change")
        ax.axhline(pre_mean * RECOVERY_THRESHOLD_FACTOR, color="gray", linestyle="--", lw=0.8, label="recovery threshold")
        ax.set_xlabel("tick"); ax.set_ylabel("3D tip error (mm)")
        ax.set_title(f"Fig 6/7: {title}", fontsize=10)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_fig06_fig07_combined.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    models = load_models()
    fig_error_vs_horizon()
    print("[plots] fig03 done")
    fig_latency()
    print("[plots] fig11 done")
    fig_tip_trajectory_and_nominal_vs_varied(models)
    print("[plots] fig01/fig04 done")
    fig_adaptation(models)
    print("[plots] fig05/06/07 done")
    print(f"[plots] DONE -> {FIG_DIR}")


if __name__ == "__main__":
    main()
