"""Phase 5B Section 14 -- visualizations, generated from the JSON/log
artifacts already produced by Sections 2-3, 9-13. Saved as PNGs under
runs/phase5b_constrained_tdmpc2_v1/figures/.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section14_visualizations
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
FIG_DIR = RUN_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

SEEDS = [0, 1, 2]
CONDITIONS = ["scratch", "pretrained"]
COLORS = {"scratch": "#888888", "pretrained": "#1f77b4"}


def fig_section9_learning_curves():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for cond in CONDITIONS:
        for seed in SEEDS:
            path = RUN_DIR / f"section9_training_log_pilot_seed{seed}_{cond}.json"
            if not path.exists():
                continue
            d = json.load(open(path))
            updates = d["updates"]
            steps = [u["step"] for u in updates]
            axes[0, 0].plot(steps, [u["total_loss"] for u in updates], color=COLORS[cond], alpha=0.6,
                             label=f"{cond}" if seed == SEEDS[0] else None)
            axes[0, 1].plot(steps, [u["pi_loss"] for u in updates], color=COLORS[cond], alpha=0.6)
            episodes = d["episodes"]
            ep_idx = list(range(len(episodes)))
            axes[1, 0].plot(ep_idx, [e["mean_tracking_error_mm"] for e in episodes], color=COLORS[cond], alpha=0.6)
            axes[1, 1].plot(ep_idx, [e["total_reward"] for e in episodes], color=COLORS[cond], alpha=0.6)
    axes[0, 0].set_title("Section 9: World-model total loss vs. training step\n(6 runs: 3 seeds x {scratch, pretrained})")
    axes[0, 0].set_xlabel("environment transitions"); axes[0, 0].set_ylabel("total_loss"); axes[0, 0].legend()
    axes[0, 1].set_title("Policy loss vs. training step")
    axes[0, 1].set_xlabel("environment transitions"); axes[0, 1].set_ylabel("pi_loss")
    axes[1, 0].set_title("Mean tracking error per episode (Stage A)")
    axes[1, 0].set_xlabel("episode index"); axes[1, 0].set_ylabel("mean_tracking_error_mm")
    axes[1, 1].set_title("Episode total reward")
    axes[1, 1].set_xlabel("episode index"); axes[1, 1].set_ylabel("total_reward")
    fig.suptitle("Section 9 -- Extended training campaign: 10k pilot, 3 seeds x {scratch, pretrained}\n"
                 "(gray=scratch, blue=pretrained -- no consistent, seed-robust pretraining advantage found, see SECTION9_TRAINING_CAMPAIGN.md 9.8)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section9_learning_curves.png", dpi=120)
    plt.close(fig)


def fig_section10_horizon():
    d = json.load(open(RUN_DIR / "section10_horizon_comparison.json"))
    horizons = [int(h) for h in d["by_horizon"].keys()]
    track_err = [d["by_horizon"][str(h)]["mean_tracking_error_mm"] for h in horizons]
    feas_frac = [d["by_horizon"][str(h)]["mean_candidate_feasible_fraction"] * 100 for h in horizons]
    latency_med = [d["by_horizon"][str(h)]["latency_s"]["median"] * 1000 for h in horizons]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar([str(h) for h in horizons], track_err, color="#d62728")
    axes[0].set_title("Mean tracking error vs. horizon"); axes[0].set_xlabel("horizon"); axes[0].set_ylabel("mm")
    axes[1].bar([str(h) for h in horizons], feas_frac, color="#2ca02c")
    axes[1].set_title("Mean feasible-candidate fraction vs. horizon"); axes[1].set_xlabel("horizon"); axes[1].set_ylabel("%")
    axes[2].bar([str(h) for h in horizons], latency_med, color="#9467bd")
    axes[2].axhline(100, color="black", linestyle="--", label="100ms deadline")
    axes[2].set_title("Median decision latency vs. horizon"); axes[2].set_xlabel("horizon"); axes[2].set_ylabel("ms"); axes[2].legend()
    fig.suptitle("Section 10 -- horizon comparison (fixed checkpoint, trained horizon=5): "
                 "no metric favors longer horizons")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section10_horizon_comparison.png", dpi=120)
    plt.close(fig)

    accum = d["prediction_error_accumulation"]["rmse_mm_by_depth"]
    depths = sorted(int(k) for k in accum.keys())
    rmse = [accum[str(k)] for k in depths]
    fig2, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(depths, rmse, marker="o", color="#17becf")
    ax.set_title("Section 10 -- world model's own multi-step prediction error\nvs. rollout depth (flat, not exploding)")
    ax.set_xlabel("rollout depth (steps)"); ax.set_ylabel("RMSE vs. real tip (mm)")
    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "section10_prediction_error_accumulation.png", dpi=120)
    plt.close(fig2)


def fig_section11_controllers():
    d = json.load(open(RUN_DIR / "section11_controller_comparison.json"))
    names = list(d["summaries"].keys())
    scores = [d["summaries"][n]["failure_inclusive_score_mm"] for n in names]
    success = [d["summaries"][n]["tracking_success_rate"] * 100 for n in names]
    privileged = [n in ("analytical_linearized_mpc", "scheduled_analytical_mpc") for n in names]
    colors = ["#d62728" if p else "#1f77b4" for p in privileged]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(names, scores, color=colors)
    axes[0].set_xlabel("failure-inclusive score (mm, lower is better)")
    axes[0].set_title("Section 11 -- 7-controller comparison (red = privileged/analytical access)")
    axes[1].barh(names, success, color=colors)
    axes[1].set_xlabel("tracking success rate (%)")
    axes[1].set_title("Section 11 -- tracking success rate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section11_controller_comparison.png", dpi=120)
    plt.close(fig)


def fig_section12_ranking():
    d = json.load(open(RUN_DIR / "section12_candidate_ranking.json"))
    wins = d["win_counts"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(list(wins.keys()), list(wins.values()), color="#ff7f0e")
    ax.set_ylabel(f"wins (of {d['n_scenarios']} scenarios)")
    ax.set_title("Section 12 -- corrected candidate-ranking: wins by candidate\n(non-degenerate: 5 different winners, none wins by construction)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section12_candidate_ranking_wins.png", dpi=120)
    plt.close(fig)


def fig_section13_timing():
    d = json.load(open(RUN_DIR / "section13_realtime_performance.json"))
    cats = ["neural_inference", "full_constrained_planner", "nonlinear_env_propagation", "combined_loop"]
    medians = [d[c]["median_ms"] for c in cats]
    p95s = [d[c]["p95_ms"] for c in cats]
    p99s = [d[c]["p99_ms"] for c in cats]

    x = np.arange(len(cats))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, medians, width, label="median")
    ax.bar(x, p95s, width, label="p95")
    ax.bar(x + width, p99s, width, label="p99")
    ax.axhline(70, color="green", linestyle="--", label="70ms deadline")
    ax.axhline(100, color="red", linestyle="--", label="100ms deadline")
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("ms")
    ax.set_title(f"Section 13 -- real-time timing breakdown ({d['n_decisions']} decisions, horizon={d['horizon']})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section13_timing_breakdown.png", dpi=120)
    plt.close(fig)


def fig_termination_before_after():
    before = json.load(open(RUN_DIR / "section2_summary.json"))
    before_violation_rate = 100.0 * sum(1 for e in before if e["terminated"]) / len(before)

    after_sources = {
        "Sec3 (frozen ckpt, full task)": RUN_DIR / "section3_corrected_comparison.json",
        "Sec11 (corrected ckpt, 7 ctrl x 10 ep)": RUN_DIR / "section11_controller_comparison.json",
    }
    after_rates = {}
    d3 = json.load(open(after_sources["Sec3 (frozen ckpt, full task)"]))
    tdmpc2_eps = d3["raw"]["full_tdmpc2"]["episodes"] if "raw" in d3 else d3.get("full_tdmpc2", {}).get("episodes")
    d11 = json.load(open(after_sources["Sec11 (corrected ckpt, 7 ctrl x 10 ep)"]))
    ctdmpc2_eps = d11["results"]["constrained_tdmpc2"]["episodes"]
    after_rates["Sec11 constrained_tdmpc2\n(10 varied episodes)"] = 100.0 * sum(
        1 for e in ctdmpc2_eps if e["terminated"]) / len(ctdmpc2_eps)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ["Phase 5A original\n(Sec 2 diagnosis, 5 episodes)", "Phase 5B\nSec11 constrained_tdmpc2\n(10 varied episodes)"]
    values = [before_violation_rate, after_rates["Sec11 constrained_tdmpc2\n(10 varied episodes)"]]
    ax.bar(labels, values, color=["#d62728", "#2ca02c"])
    ax.set_ylabel("% episodes terminated by constraint violation")
    ax.set_title("Constraint-violation rate: Phase 5A (original) vs. Phase 5B (corrected planner)")
    for i, v in enumerate(values):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "termination_before_after.png", dpi=120)
    plt.close(fig)


def main():
    fig_section9_learning_curves()
    fig_section10_horizon()
    fig_section11_controllers()
    fig_section12_ranking()
    fig_section13_timing()
    try:
        fig_termination_before_after()
    except Exception as exc:
        print(f"termination_before_after skipped: {exc}")
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
