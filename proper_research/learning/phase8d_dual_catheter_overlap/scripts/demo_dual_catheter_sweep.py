"""Phase 8D demo: solve and plot the shape of the mechanically coupled
inner/outer catheter pair at a handful of representative configurations,
and report the robot joint states the shared external magnet (EPM)
requires at each one.

Run: python3 demo_dual_catheter_sweep.py
Outputs land in runs/phase8d_dual_catheter_overlap/.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ORIGINAL_REPO_ROOT = Path("/Users/jackhilton-jones/Proper-Research")
if str(_ORIGINAL_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ORIGINAL_REPO_ROOT))
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from proper_research.learning.phase8_freespace_surrogate.scripts.common import build_plant, planar_frame
from dual_catheter_model import DualConfig, solve_dual, epm_m0_fixed
from instrument_spec_dual import EPM_R_MIN_M, EPM_R_MAX_M

OUT_DIR = _ORIGINAL_REPO_ROOT / "proper_research/learning/runs/phase8d_dual_catheter_overlap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Representative configurations, within the PAPER's own EPM effective
# range (20-100mm, Table III) -- replacing the earlier version's
# borrowed 180-250mm domain. Exposed tube lengths are a few cm, the
# scale at which this much smaller EPM (30mm/30mm/1.45T) and much
# thinner tubes (Table I) actually operate. L_outer < L_inner always
# (Tube #1 extends past Tube #2 -- see the guide's physical picture).
DEMO_CONFIGS = {
    "both_short":       DualConfig(0.060, 0.0, np.deg2rad(30.0), L_inner=0.020, L_outer=0.010),
    "both_long":        DualConfig(0.060, 0.0, np.deg2rad(30.0), L_inner=0.040, L_outer=0.025),
    "inner_far_past":   DualConfig(0.060, 0.0, np.deg2rad(45.0), L_inner=0.045, L_outer=0.012),
    "near_equal":       DualConfig(0.060, 0.0, np.deg2rad(60.0), L_inner=0.028, L_outer=0.024),
    "alpha_edge":       DualConfig(0.060, 0.0, np.deg2rad(100.0), L_inner=0.030, L_outer=0.018),
    "far_r":            DualConfig(0.090, 0.0, np.deg2rad(45.0), L_inner=0.030, L_outer=0.018),
    # r<0.035 makes the LBFGS equilibrium solve diverge (energy -> -inf,
    # a snap-through-type instability under an extremely strong close-
    # range field at this alpha/length combination) -- 0.035 is within
    # the paper's 20-100mm EPM range and stays in the solver's well-
    # behaved regime while still representing "near" relative to far_r.
    "near_r":           DualConfig(0.035, 0.0, np.deg2rad(45.0), L_inner=0.030, L_outer=0.018),
}


def run_sweep():
    plant = build_plant()
    frame = planar_frame(plant)
    p0 = frame.base_r
    q0 = np.asarray(plant.model.base.q0_ur, dtype=float)
    m0_fixed = epm_m0_fixed(frame)

    results = {}
    q_seed = np.array([0.0, -1.2, 1.4, -1.7, -1.57, 0.0])
    for name, cfg in DEMO_CONFIGS.items():
        res = solve_dual(cfg, frame=frame, p0=p0, q0=q0, m0_fixed=m0_fixed, q_seed=q_seed)
        if res.ik_converged:
            q_seed = res.q_joints_rad
        results[name] = (cfg, res)
        print(f"[{name}] coupled conv={res.coupled.converged} grad_norm={res.coupled.grad_norm:.2e} "
              f"ik conv={res.ik_converged} q(deg)={np.round(np.rad2deg(res.q_joints_rad), 2)}")
    return results


def plot_overlap(results, out_path: Path) -> None:
    """Zoomed into the catheter region; the EPM's direction is shown as
    a short arrow (it sits 20-100mm away, still far past the few-mm/cm
    catheter deflections at THIS smaller scale -- see the single-
    catheter SVD tool's own plot for why true-scale plotting squashes
    the shape unreadably)."""
    n = len(results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, (cfg, res)) in zip(axes, results.items()):
        c = res.coupled
        p_all = np.array(c.p_nodes) * 1000
        p_overlap = p_all[:c.n_seg_overlap + 1]
        p_inner_only = p_all[c.n_seg_overlap:]

        ax.plot(p_overlap[:, 0], p_overlap[:, 1], "-", color="tab:orange", linewidth=6, alpha=0.55,
                label="bonded (Tube#1+Tube#2)", solid_capstyle="round")
        ax.plot(p_all[:, 0], p_all[:, 1], "-", color="tab:blue", linewidth=2, label="combined centreline")
        ax.plot(p_inner_only[:, 0], p_inner_only[:, 1], "-", color="tab:blue", linewidth=2)

        outer_node = np.array(c.outer_node) * 1000
        outer_tip = np.array(c.outer_measured_tip) * 1000
        inner_node = np.array(c.inner_node) * 1000
        inner_tip = np.array(c.inner_measured_tip) * 1000
        ax.plot([outer_node[0], outer_tip[0]], [outer_node[1], outer_tip[1]], "--", color="tab:orange", linewidth=3)
        ax.plot([inner_node[0], inner_tip[0]], [inner_node[1], inner_tip[1]], "--", color="tab:blue", linewidth=3)
        ax.scatter([outer_tip[0]], [outer_tip[1]], color="tab:orange", marker="D", s=60, label="outer ITM tip", zorder=5)
        ax.scatter([inner_tip[0]], [inner_tip[1]], color="tab:blue", marker="D", s=60, label="inner ITM tip", zorder=5)

        base = p_all[0]
        src = np.array(res.r_src) * 1000
        direction = src - base
        dist_mm = float(np.linalg.norm(direction))
        all_pts = np.concatenate([p_all, outer_tip[None, :], inner_tip[None, :]], axis=0)
        arrow_len = 0.35 * max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1]), 2.0)
        unit_dir = direction / (dist_mm + 1e-12)
        ax.annotate("", xy=(base[0] + arrow_len * unit_dir[0], base[1] + arrow_len * unit_dir[1]),
                    xytext=(base[0], base[1]), arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
        ax.text(base[0] + arrow_len * unit_dir[0], base[1] + arrow_len * unit_dir[1],
                f"  to EPM\n  ({dist_mm:.0f}mm)", fontsize=6, va="center")

        ax.set_title(f"{name}\nL_in={cfg.L_inner*1000:.0f}mm L_out={cfg.L_outer*1000:.0f}mm "
                     f"alpha={np.rad2deg(cfg.alpha_rad):.0f}deg", fontsize=9)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_aspect("equal")
        margin = 0.25 * max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1]), 2.0)
        ax.set_xlim(all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
        ax.set_ylim(all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)
        ax.legend(fontsize=6, loc="lower right")

    for ax in axes[len(results):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print(f"EPM effective range: {EPM_R_MIN_M*1000:.0f}-{EPM_R_MAX_M*1000:.0f}mm (Table III)")
    results = run_sweep()

    serializable = {}
    for name, (cfg, res) in results.items():
        c = res.coupled
        serializable[name] = {
            "config": {"p_forward": cfg.p_forward, "p_lateral": cfg.p_lateral,
                       "alpha_deg": float(np.rad2deg(cfg.alpha_rad)),
                       "L_inner_mm": cfg.L_inner * 1000, "L_outer_mm": cfg.L_outer * 1000},
            "converged": c.converged, "grad_norm": c.grad_norm, "energy": c.energy,
            "outer_measured_tip_mm": (np.array(c.outer_measured_tip) * 1000).tolist(),
            "inner_measured_tip_mm": (np.array(c.inner_measured_tip) * 1000).tolist(),
            "robot_joint_states_deg": np.rad2deg(res.q_joints_rad).tolist(),
            "ik_converged": res.ik_converged,
        }
    with open(OUT_DIR / "dual_catheter_sweep.json", "w") as f:
        json.dump(serializable, f, indent=2)

    plot_overlap(results, OUT_DIR / "dual_catheter_overlap.png")
    print(f"\nWrote results + plot to {OUT_DIR}")


if __name__ == "__main__":
    main()
