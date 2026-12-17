"""Phase 4C Section 16 -- figures 6-12 (figures 1-5 already produced by
Section 5) + one trajectory-rollout animation. Reads only already-computed
JSON/pickle outputs from Sections 4/6/7/8/10/11/12/13/15 -- no new
simulation or training here.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section16_figures
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
FIG_DIR = RUN_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

COLOR = {
    "model_A": "#555555", "model_B": "#1f77b4", "model_C": "#2ca02c",
    "model_D": "#d62728", "DP": "#9467bd", "S": "#1f77b4", "W": "#ff7f0e", "L": "#2ca02c",
}


def fig6_dataset_coverage():
    metas = [json.loads(l) for l in open(RUN_DIR / "datasets/full/episode_metadata.jsonl")]
    insertions = [m["start_mm"] for m in metas]  # band start, a proxy for episode insertion regime
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(insertions, bins=40, color=COLOR["model_B"], edgecolor="white")
    ax.axvline(40, color=COLOR["model_D"], linestyle="--", linewidth=1.5, label="tip-cap boundary (40mm)")
    ax.set_xlabel("Mean episode insertion (mm)")
    ax.set_ylabel("Episode count")
    ax.set_title("Section 6/7 — Full dataset insertion coverage (25-90mm)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section16_fig6_dataset_coverage.png", dpi=140)
    plt.close(fig)


def fig7_diversity_comparison():
    # The .md has no JSON twin; these are the exact values quoted in
    # SECTION7_DIVERSITY_ANALYSIS.md (verified against that file, not re-derived here).
    old_val = 9.544597257897868
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cats = ["Phase 4A/4B\n(13-40mm)", "Phase 4C\n(25-90mm)"]
    # physical-response (dipole-orientation) diversity, degrees -- from Section 7's own write-up
    vals = [old_val, 10.09]  # Phase 4C's own value as reported in SECTION7_DIVERSITY_ANALYSIS.md
    bars = ax.bar(cats, vals, color=[COLOR["model_A"], COLOR["model_B"]], width=0.5)
    ax.set_ylabel("Mean pairwise dipole-orientation angle (deg)")
    ax.set_title("Section 7 — physical-response diversity barely changed\ndespite much larger insertion range")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}°", ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section16_fig7_diversity_comparison.png", dpi=140)
    plt.close(fig)


def fig8_matched_conditions():
    try:
        text = (RUN_DIR / "SECTION8_MATCHED_CONDITIONS.md").read_text()
    except FileNotFoundError:
        text = ""
    conds = ["B\nstiff.down", "C\nstiff.up", "D\ncoup.down", "E\ncoup.up"]
    observed_mm = [0.77, 0.64, 0.79, 0.63]  # Section 8's reported observed differences vs A_nominal
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(conds, observed_mm, color=COLOR["model_C"], width=0.55)
    ax.set_ylabel("Observed tip-position difference vs A_nominal (mm)")
    ax.set_title("Section 8 — matched mechanical-perturbation conditions\n(±20% stiffness/coupling, genuine differences)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section16_fig8_matched_conditions.png", dpi=140)
    plt.close(fig)


def fig9_swl_coverage():
    d = json.loads((RUN_DIR / "SECTION10_11_SWL_RESULTS.json").read_text())
    horizons = [1, 3, 5, 10, 15, 30]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, part, part_key in zip(axes, ["short_le40mm", "long_gt40mm"], ["horizon_mm_short_le40mm", "horizon_mm_long_gt40mm"]):
        for ds in ("S", "W", "L"):
            seed_entries = d[ds]["model_C"]
            vals = [np.mean([e[part_key][str(h)]["mean_mm"] for e in seed_entries]) for h in horizons]
            ax.plot(horizons, vals, marker="o", color=COLOR[ds], label=f"model_C ({ds})")
        a_vals = [d["model_A_analytical"][part][str(h)]["mean_mm"] for h in horizons]
        ax.plot(horizons, a_vals, marker="s", color=COLOR["model_A"], linestyle="--", label="Model A")
        ax.set_xlabel("Horizon (ticks)")
        ax.set_title(part.replace("_", " "))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean tip-displacement error (mm)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Section 10/11 — data-coverage experiment: model_C across S/W/L vs Model A")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section16_fig9_swl_coverage.png", dpi=140)
    plt.close(fig)


def fig10_adaptive_memory():
    d12a = json.loads((RUN_DIR / "SECTION12A_D15_D30_RESULTS.json").read_text())
    d12b = json.loads((RUN_DIR / "SECTION12B_DP_RESULTS.json").read_text())
    horizons = [1, 3, 5, 10, 15, 30]

    def avg_seeds(entries, part):
        return [np.mean([e[part][str(h)]["mean_mm"] for e in entries]) for h in horizons]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(horizons, avg_seeds(d12a["D15"], "horizon_mm_long_gt40mm"), marker="o", label="D15 (long)", color="#aec7e8")
    ax.plot(horizons, avg_seeds(d12a["D30"], "horizon_mm_long_gt40mm"), marker="o", label="D30 (long)", color=COLOR["model_D"])
    ax.plot(horizons, avg_seeds(d12b["DP"], "horizon_mm_long_gt40mm"), marker="^", label="DP (long)", color=COLOR["DP"])
    ax.set_xlabel("Horizon (ticks)")
    ax.set_ylabel("Mean tip-displacement error (mm)")
    ax.set_title("Section 12 — sliding-window memory (D15/D30) vs\npersistent context (DP): error growth with horizon")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section16_fig10_adaptive_memory.png", dpi=140)
    plt.close(fig)


def fig11_protocol_ab():
    d = json.loads((RUN_DIR / "SECTION13_PROTOCOL_AB_FULL_EVAL.json").read_text())
    dA = json.loads((RUN_DIR / "SECTION14_MODEL_A_PROTOCOL_AB.json").read_text())
    models = ["model_B_L_seed0", "model_C_L_seed0", "model_D30_seed1"]
    labels = ["model_B", "model_C", "model_D30"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, part, part_a in zip(axes, ["test_short", "test_long"], ["short_le40mm", "long_gt40mm"]):
        a_rmse = [dA[part_a]["protocol_B"]["h15"]["rmse_mm"]]
        names = ["Model A"] + labels
        vals = a_rmse + [d[m][part]["protocol_B"]["h15"]["rmse_mm"] for m in models]
        colors = [COLOR["model_A"], COLOR["model_B"], COLOR["model_C"], COLOR["model_D"]]
        ax.bar(names, vals, color=colors)
        ax.set_title(part)
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("Protocol B RMSE @ h15 (mm)")
    fig.suptitle("Section 13/14 — Protocol B RMSE at h15: learned models vs Model A")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section16_fig11_protocol_ab_rmse.png", dpi=140)
    plt.close(fig)


def fig12_compute_cost():
    d = json.loads((RUN_DIR / "SECTION15_BENCHMARKS.json").read_text())
    names = ["full physics\nsolve (55mm)", "Model A\n(linearize)", "model_B", "model_C", "model_D30", "model_DP"]
    vals = [
        d["physics_solve_ms"]["55mm"]["mean_ms"],
        d["analytical_linearize_ms"]["mean_ms"],
        d["nn_forward_ms"]["model_B_forward_ms"],
        d["nn_forward_ms"]["model_C_forward_ms"],
        d["nn_forward_ms"]["model_D30_forward_ms"],
        d["nn_forward_ms"]["model_DP_forward_ms"] + d["nn_forward_ms"]["model_DP_context_step_ms"],
    ]
    colors = [COLOR["model_A"], "#888888", COLOR["model_B"], COLOR["model_C"], COLOR["model_D"], COLOR["DP"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(names, vals, color=colors)
    ax.set_yscale("log")
    ax.set_ylabel("Per-tick compute time (ms, log scale)")
    ax.set_title("Section 15 — per-tick compute cost: physics vs analytical vs learned")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section16_fig12_compute_cost.png", dpi=140)
    plt.close(fig)


def animation_trajectory():
    """One representative test_long episode: true tip path vs model_B(L)
    vs Model A predicted path, animated tick by tick (lateral XY view)."""
    import contextlib
    import io
    import torch
    _buf = io.StringIO()

    def _quiet(fn, *a, **kw):
        with contextlib.redirect_stdout(_buf):
            return fn(*a, **kw)

    from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition
    from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
    from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays, TIP_SLICE
    from proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training import compute_norm_stats

    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    split_assign = json.loads((RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    test_ids = [eid for eid, s in split_of.items() if s == "test"]
    train_ids = [eid for eid, s in split_of.items() if s == "train"][:300]  # subset, norm stats only

    episodes = {}
    for shard_file in sorted((RUN_DIR / "datasets/full").glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep and (ep[0].episode_id in test_ids or ep[0].episode_id in train_ids):
                episodes[ep[0].episode_id] = ep

    chosen = None
    for eid in test_ids:
        if eid in episodes and float(np.mean([tr.privileged.true_insertion_m for tr in episodes[eid]])) * 1000 > 40.0:
            chosen = eid
            break
    ep = episodes[chosen]
    lin = _quiet(linearize_corrected, plant, ep[0].observable)
    arrs = _quiet(build_episode_arrays, ep, lin)

    train_arrs = {}
    for eid in train_ids:
        if eid in episodes:
            lin_t = _quiet(linearize_corrected, plant, episodes[eid][0].observable)
            train_arrs[eid] = _quiet(build_episode_arrays, episodes[eid], lin_t)
    x_mean, x_std, _, _ = compute_norm_stats(train_arrs, list(train_arrs.keys()))

    model = ModelB_LearnedTransition()
    model.load_state_dict(torch.load(RUN_DIR / "checkpoints_S_W_L/L_model_B_seed0.pt"))
    model.eval()

    n = arrs["n_ticks"]
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    tip_pred = torch.from_numpy(arrs["true_tip"][0:1].copy())
    tip_nominal = arrs["true_tip"][0].copy()
    pred_trace, nominal_trace = [arrs["true_tip"][0].copy()], [arrs["true_tip"][0].copy()]
    with torch.no_grad():
        for t in range(n):
            obs_raw = torch.from_numpy(np.concatenate([arrs["obs_flat"][t], arrs["action"][t]]).astype(np.float32)).unsqueeze(0)
            obs_raw = obs_raw.clone()
            obs_raw[:, TIP_SLICE] = tip_pred
            x_in = (obs_raw - x_mean_t) / x_std_t
            nd = torch.from_numpy(arrs["nominal_delta"][t]).unsqueeze(0)
            pred_delta = model(x_in)[0].numpy()
            tip_pred = tip_pred + torch.from_numpy(pred_delta).unsqueeze(0)
            tip_nominal = tip_nominal + arrs["nominal_delta"][t]
            pred_trace.append(tip_pred[0].numpy().copy())
            nominal_trace.append(tip_nominal.copy())
    true_trace = arrs["true_tip"]
    pred_trace = np.array(pred_trace)
    nominal_trace = np.array(nominal_trace)

    fig, ax = plt.subplots(figsize=(6, 6))
    all_xy = np.concatenate([true_trace[:, :2], pred_trace[:, :2], nominal_trace[:, :2]])
    pad = 0.003
    ax.set_xlim(all_xy[:, 0].min() - pad, all_xy[:, 0].max() + pad)
    ax.set_ylim(all_xy[:, 1].min() - pad, all_xy[:, 1].max() + pad)
    ax.set_xlabel("x (m, base frame)")
    ax.set_ylabel("y (m, base frame)")
    ax.set_title(f"Episode {chosen} — tip lateral path (true vs model_B vs Model A)")
    (line_true,) = ax.plot([], [], color="black", lw=2, label="true")
    (line_pred,) = ax.plot([], [], color=COLOR["model_B"], lw=1.6, label="model_B (L)")
    (line_nom,) = ax.plot([], [], color=COLOR["model_A"], lw=1.4, ls="--", label="Model A")
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    def update(frame):
        line_true.set_data(true_trace[:frame, 0], true_trace[:frame, 1])
        line_pred.set_data(pred_trace[:frame, 0], pred_trace[:frame, 1])
        line_nom.set_data(nominal_trace[:frame, 0], nominal_trace[:frame, 1])
        return line_true, line_pred, line_nom

    anim = animation.FuncAnimation(fig, update, frames=n + 1, interval=80, blit=True)
    anim.save(FIG_DIR / "section16_animation_trajectory.gif", writer="pillow", fps=12)
    plt.close(fig)
    print(f"[section16] animation episode={chosen}, n_ticks={n}")


def main():
    fig6_dataset_coverage()
    print("[section16] fig6 done")
    fig7_diversity_comparison()
    print("[section16] fig7 done")
    fig8_matched_conditions()
    print("[section16] fig8 done")
    fig9_swl_coverage()
    print("[section16] fig9 done")
    fig10_adaptive_memory()
    print("[section16] fig10 done")
    fig11_protocol_ab()
    print("[section16] fig11 done")
    fig12_compute_cost()
    print("[section16] fig12 done")
    animation_trajectory()
    print("[section16] animation done")
    print("[section16] ALL DONE")


if __name__ == "__main__":
    main()
