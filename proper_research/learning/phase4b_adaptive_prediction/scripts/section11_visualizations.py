"""Phase 4B Section 11: visualizations, drawn from the already-written
Section 3/4/6/7/8/9/10 JSON results plus a handful of fresh rollouts
(re-evaluating the ORIGINAL Phase 4A one-step checkpoints under the
SAME corrected protocol as the new multi-step checkpoints, for
Figure 1's fair comparison -- not previously saved anywhere).

Produces, under runs/phase4b_adaptive_prediction_v1/figures/:
  fig01_onestep_vs_multistep.png     Model B/C/D: original one-step vs Phase 4B multi-step checkpoints, error vs horizon
  fig02_mean_error_vs_horizon.png    all causal baselines + multistep models, mean error vs horizon
  fig03_lateral_error_vs_horizon.png lateral (XY, approx) component of error vs horizon
  fig04_trajectories.png             one representative test episode, true vs predicted tip trajectory (XY)
  fig05_adaptation_stiffen_soften.png per-tick one-step error around the hidden stiffness change, all models
  fig06_nochange_control.png         matched no-change control, same models/axes
  fig07_context_ablation.png         Model D context-ablation comparison (Section 7)
  fig08_error_vs_future_displacement.png  per-episode h15 error vs actual future displacement (Section 9)
  fig09_analytical_vs_neural_adaptation.png  recursive_gain_bias vs model_D vs measurement-anchored analytical (Section 8)
  fig10_computational_cost.png       full pipeline timing breakdown (Section 10), log scale
  fig11_intuitive_15step_evolution.png  how a 15-step prediction issued at successive ticks around the change evolves

Run: python -m proper_research.learning.phase4b_adaptive_prediction.scripts.section11_visualizations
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

from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4a_world_model.scripts.dataset_splits import load_dataset, split_episode_indices
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4b_adaptive_prediction.models.eval_rollout import rollout_torch_model_corrected
from proper_research.learning.phase4b_adaptive_prediction.scripts.section6_adaptation_redo import EPISODE_SPECS, run_episode_to_arrays

OUT_DIR = Path("proper_research/learning/runs/phase4b_adaptive_prediction_v1")
FIG_DIR = OUT_DIR / "figures"
CKPT_DIR = OUT_DIR / "checkpoints_multistep"
CKPT_DIR_ORIG = Path("proper_research/learning/runs/phase4a_world_model_v1/checkpoints")
_buf = io.StringIO()
T0 = 10
HORIZONS = (1, 3, 5, 10, 15, 30)
COLORS = {"model_B": "#4C72B0", "model_C": "#DD8452", "model_D": "#55A868", "model_A": "#555555",
          "zero_motion": "#999999", "causal_constant_velocity": "#C44E52", "analytical_corrected": "#555555"}


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def load_norm():
    norm = json.loads((OUT_DIR / "normalization_stats_multistep.json").read_text())
    return (np.array(norm["x_mean"], dtype=np.float32), np.array(norm["x_std"], dtype=np.float32),
            np.array(norm["hist_mean"], dtype=np.float32), np.array(norm["hist_std"], dtype=np.float32))


def load_model(name, seed=0, multistep=True):
    cls = {"model_B": ModelB_LearnedTransition, "model_C": ModelC_PhysicsResidual, "model_D": ModelD_AdaptivePhysicsResidual}[name]
    path = (CKPT_DIR / f"{name}_seed{seed}_multistep.pt") if multistep else (CKPT_DIR_ORIG / f"{name}_seed{seed}.pt")
    m = cls()
    m.load_state_dict(torch.load(path))
    m.eval()
    return m


def fig01_onestep_vs_multistep(x_mean, x_std, hist_mean, hist_std, test_arrs):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, name in zip(axes, ("model_B", "model_C", "model_D")):
        for multistep, style in ((False, "--o"), (True, "-s")):
            m = load_model(name, seed=0, multistep=multistep)
            errs = {h: [] for h in HORIZONS}
            for arrs in test_arrs:
                if arrs["n_ticks"] < T0 + max(HORIZONS):
                    continue
                tr = rollout_torch_model_corrected(m, arrs, T0, max(HORIZONS), x_mean, x_std, hist_mean, hist_std)
                for h in HORIZONS:
                    errs[h].append(float(np.linalg.norm(tr["pred"][h] - tr["true"][h]) * 1000))
            means = [np.mean(errs[h]) for h in HORIZONS]
            label = "multi-step trained (Phase 4B)" if multistep else "one-step trained (Phase 4A, control)"
            ax.plot(HORIZONS, means, style, color=COLORS[name], alpha=1.0 if multistep else 0.55, label=label)
        ax.set_title(name.replace("model_", "Model "))
        ax.set_xlabel("horizon (ticks)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean tip position error (mm)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Figure 1: one-step-trained vs multi-step-trained predictors (same architecture/capacity, corrected nominal term)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_onestep_vs_multistep.png", dpi=130)
    plt.close(fig)


def fig02_03_mean_and_lateral_error(x_mean, x_std, hist_mean, hist_std, test_arrs, sec3):
    fig_mean, ax_mean = plt.subplots(figsize=(6.5, 4.5))
    fig_lat, ax_lat = plt.subplots(figsize=(6.5, 4.5))
    for key, label in [("zero_motion", "zero-motion baseline"), ("causal_constant_velocity", "causal constant-velocity"),
                        ("analytical_corrected_relinearized_at_t0", "Model A (corrected, re-linearized @t0)")]:
        means = [sec3["models"][key][str(h)]["mean_mm"] for h in HORIZONS if str(h) in sec3["models"][key]]
        hs = [h for h in HORIZONS if str(h) in sec3["models"][key]]
        ax_mean.plot(hs, means, "-o", label=label, color=COLORS.get(key.split("_relin")[0], None))
    for name in ("model_B", "model_C", "model_D"):
        m = load_model(name, seed=0, multistep=True)
        errs = {h: [] for h in HORIZONS}
        lat_errs = {h: [] for h in HORIZONS}
        for arrs in test_arrs:
            if arrs["n_ticks"] < T0 + max(HORIZONS):
                continue
            tr = rollout_torch_model_corrected(m, arrs, T0, max(HORIZONS), x_mean, x_std, hist_mean, hist_std)
            for h in HORIZONS:
                diff = tr["pred"][h] - tr["true"][h]
                errs[h].append(float(np.linalg.norm(diff) * 1000))
                lat_errs[h].append(float(np.linalg.norm(diff[:2]) * 1000))  # XY approx. of "lateral" (perpendicular to base-frame Z/insertion axis)
        ax_mean.plot(HORIZONS, [np.mean(errs[h]) for h in HORIZONS], "-s", label=f"{name} (multi-step)", color=COLORS[name])
        ax_lat.plot(HORIZONS, [np.mean(lat_errs[h]) for h in HORIZONS], "-s", label=f"{name} (multi-step)", color=COLORS[name])
    for ax, fig, title, fname in [(ax_mean, fig_mean, "Figure 2: mean prediction error vs horizon", "fig02_mean_error_vs_horizon.png"),
                                    (ax_lat, fig_lat, "Figure 3: lateral (XY-plane, approx.) error vs horizon", "fig03_lateral_error_vs_horizon.png")]:
        ax.set_xlabel("horizon (ticks)")
        ax.set_ylabel("error (mm)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=130)
        plt.close(fig)


def fig04_trajectories(x_mean, x_std, hist_mean, hist_std, test_arrs):
    arrs = next(a for a in test_arrs if a["n_ticks"] >= T0 + 30)
    fig, ax = plt.subplots(figsize=(6, 6))
    true_tip = arrs["true_tip"][T0:T0 + 31]
    ax.plot(true_tip[:, 0] * 1000, true_tip[:, 1] * 1000, "k-", lw=2.5, label="true")
    for name in ("model_B", "model_C", "model_D"):
        m = load_model(name, seed=0, multistep=True)
        tr = rollout_torch_model_corrected(m, arrs, T0, 30, x_mean, x_std, hist_mean, hist_std)
        ax.plot(tr["pred"][:, 0] * 1000, tr["pred"][:, 1] * 1000, "--", label=f"{name} (multi-step)", color=COLORS[name])
    ax.set_xlabel("tip X (mm, base frame)")
    ax.set_ylabel("tip Y (mm, base frame)")
    ax.set_title("Figure 4: true vs predicted tip trajectory (one representative test episode, 30-step open-loop)")
    ax.legend(fontsize=8)
    ax.axis("equal")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_trajectories.png", dpi=130)
    plt.close(fig)


def fig05_06_adaptation(sec6):
    for ep_name, fname, title in [("stiffen_orig", "fig05_adaptation_stiffen_soften.png", "Figure 5: online adaptation after a hidden stiffness INCREASE (Protocol B)"),
                                    ("no_change_orig", "fig06_nochange_control.png", "Figure 6: matched no-change control (same models/axes)")]:
        cond = sec6[ep_name]
        spec = next(s for s in EPISODE_SPECS if s["name"] == ep_name)
        change_tick = spec["change_tick"]
        fig, (ax, ax_param) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        for name in ("model_B_multistep", "model_C_multistep", "model_D_multistep", "baseline_recursive_gain_bias"):
            one_step = cond[name]["one_step_err_mm"]
            color = COLORS.get(name.replace("_multistep", ""), "#888888")
            ax.plot(one_step, label=name.replace("_multistep", " (multi-step)").replace("baseline_", ""), color=color, alpha=0.85)
        if change_tick is not None:
            ax.axvline(change_tick, color="red", ls=":", label="hidden stiffness change")
        ax.set_ylabel("one-step error (mm)")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        # diagnostic panel: TRUE stiffness_scale (unavailable to any model) -- reconstructed from the known episode spec, not re-measured
        n = len(cond["model_B_multistep"]["one_step_err_mm"])
        true_stiffness = np.full(n, spec["stiffness_before"])
        if change_tick is not None:
            true_stiffness[change_tick:] = spec["stiffness_before"] * (1.4 if spec["direction"] > 0 else 0.6)
        ax_param.step(range(n), true_stiffness, color="purple", where="post")
        ax_param.set_ylabel("true stiffness_scale\n(NEVER given to any model)")
        ax_param.set_xlabel("control tick")
        ax_param.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=130)
        plt.close(fig)


def fig07_context_ablation(sec7):
    abl = sec7["ablations"]
    modes = list(abl.keys())
    metrics = ["pre_change_mean_one_step_mm", "post_change_immediate_mean_one_step_mm", "steady_state_last10_mm"]
    x = np.arange(len(modes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, metric in enumerate(metrics):
        vals = [abl[m][metric] for m in modes]
        ax.bar(x + i * width, vals, width, label=metric.replace("_mm", "").replace("_", " "))
    ax.set_xticks(x + width)
    ax.set_xticklabels(modes, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("one-step error (mm)")
    ax.set_title("Figure 7: Model D context-ablation comparison (Section 7)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_context_ablation.png", dpi=130)
    plt.close(fig)


def fig08_error_vs_displacement(sec9):
    rows = sec9["per_episode_rows"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name in ("model_B", "model_C", "model_D"):
        disp = [r["future_displacement_15_mm"] for r in rows]
        err = [r[f"{name}_h15_mm"] for r in rows]
        ax.scatter(disp, err, label=name, color=COLORS[name], alpha=0.6, s=25)
    ax.set_xlabel("actual future displacement at h=15 (mm)")
    ax.set_ylabel("prediction error at h=15 (mm)")
    ax.set_title("Figure 8: prediction error vs actual future displacement (per test episode)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_error_vs_future_displacement.png", dpi=130)
    plt.close(fig)


def fig09_analytical_vs_neural(sec8):
    episodes = list(sec8.keys())
    methods = ["measurement_anchored_analytical", "recursive_gain_bias", "model_D_multistep"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(episodes))
    width = 0.25
    for i, method in enumerate(methods):
        vals = [sec8[ep][method]["steady_state_last10_mm"] for ep in episodes]
        ax.bar(x + i * width, vals, width, label=method)
    ax.set_xticks(x + width)
    ax.set_xticklabels(episodes, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("steady-state one-step error (mm)")
    ax.set_title("Figure 9: analytical+gain/bias vs adaptive-neural (Model D) steady-state error, all 6 episodes")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_analytical_vs_neural_adaptation.png", dpi=130)
    plt.close(fig)


def fig10_computational_cost(sec10):
    timings = sec10["timings_s"]
    labels = list(timings.keys())
    vals_ms = [timings[k] * 1000 for k in labels]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(labels, vals_ms, color="#4C72B0")
    ax.set_xscale("log")
    ax.set_xlabel("time (ms, log scale)")
    ax.set_title("Figure 10: full prediction-pipeline computational cost breakdown (Section 10)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_computational_cost.png", dpi=130)
    plt.close(fig)


def fig11_intuitive_evolution(x_mean, x_std, hist_mean, hist_std):
    """How a 15-step-ahead prediction, issued at successive ticks
    around the hidden stiffness change, evolves as more real
    post-change measurements become available (Section 11's explicit
    'at least one intuitive example')."""
    from proper_research.learning.phase4b_adaptive_prediction.models.protocol_ab import online_adaptation_rollout
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
        env = Phase4AWorldModelEnv()
    arrs = _quiet(run_episode_to_arrays, env, seed=300, change_tick=40, change_direction=1.0, stiffness_before=1.0, n_ticks=100)
    m = load_model("model_D", seed=0, multistep=True)
    res = _quiet(online_adaptation_rollout, m, arrs, x_mean, x_std, hist_mean, hist_std, horizons=(15,), context_mode="causal")
    preds_15 = res["horizon_preds"][15]

    fig, ax = plt.subplots(figsize=(7, 6))
    true_tip_full = arrs["true_tip"]
    ax.plot(true_tip_full[30:70, 0] * 1000, true_tip_full[30:70, 1] * 1000, "k-", lw=2, label="true trajectory (ticks 30-70)")
    issue_ticks = [35, 39, 41, 45, 55]
    for it in issue_ticks:
        entry = next((p for p in preds_15 if p["tick"] == it), None)
        if entry is None:
            continue
        start = true_tip_full[it] * 1000
        end = entry["pred_tip"] * 1000
        ax.plot([start[0], end[0]], [start[1], end[1]], "o--", alpha=0.7,
                label=f"15-step pred. issued at tick {it}" + (" (pre-change)" if it < 40 else " (post-change)"))
    ax.axvline(0, color="none")  # no-op, keep axes scale consistent
    ax.set_xlabel("tip X (mm, base frame)")
    ax.set_ylabel("tip Y (mm, base frame)")
    ax.set_title("Figure 11: Model D's 15-step-ahead prediction, issued before vs after the hidden change\n(change occurs at tick 40)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_intuitive_15step_evolution.png", dpi=130)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x_mean, x_std, hist_mean, hist_std = load_norm()

    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()
    episodes, metas = load_dataset("main_v1")
    train_i, val_i, test_i = split_episode_indices(metas, seed=0)
    test_arrs = []
    for i in test_i:
        ep = episodes[i]
        lin = _quiet(linearize_corrected, plant, ep[0].observable)
        test_arrs.append(_quiet(build_episode_arrays, ep, lin))

    sec3 = json.loads((OUT_DIR / "SECTION3_BASELINE_INVESTIGATION.json").read_text())
    sec6 = json.loads((OUT_DIR / "SECTION6_ADAPTATION_EXPERIMENT_REDO.json").read_text())
    sec7 = json.loads((OUT_DIR / "SECTION7_CONTEXT_ABLATION.json").read_text())
    sec8 = json.loads((OUT_DIR / "SECTION8_BASELINE_COMPARISON.json").read_text())
    sec9 = json.loads((OUT_DIR / "SECTION9_STRATIFIED_AND_RECTANGLE_B.json").read_text())
    sec10 = json.loads((OUT_DIR / "SECTION10_COMPUTATIONAL_BENCHMARK.json").read_text())

    print("[sec11] fig01..."); fig01_onestep_vs_multistep(x_mean, x_std, hist_mean, hist_std, test_arrs)
    print("[sec11] fig02/03..."); fig02_03_mean_and_lateral_error(x_mean, x_std, hist_mean, hist_std, test_arrs, sec3)
    print("[sec11] fig04..."); fig04_trajectories(x_mean, x_std, hist_mean, hist_std, test_arrs)
    print("[sec11] fig05/06..."); fig05_06_adaptation(sec6)
    print("[sec11] fig07..."); fig07_context_ablation(sec7)
    print("[sec11] fig08..."); fig08_error_vs_displacement(sec9)
    print("[sec11] fig09..."); fig09_analytical_vs_neural(sec8)
    print("[sec11] fig10..."); fig10_computational_cost(sec10)
    print("[sec11] fig11..."); fig11_intuitive_evolution(x_mean, x_std, hist_mean, hist_std)
    print("[sec11] DONE ->", FIG_DIR)


if __name__ == "__main__":
    main()
