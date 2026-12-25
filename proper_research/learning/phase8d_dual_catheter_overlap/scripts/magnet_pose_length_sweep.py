"""Phase 8D: a 3x3x3 = 27-configuration sweep requested directly --

  * 3 lateral (y-axis) EPM positions: negative, on-axis (y=0, "same y
    plane as the base"), and positive, relative to the base's own
    forward axis;
  * at each of those 3 positions, 3 rotations of the EPM's dipole
    about its own z axis (alpha, same parameter as everywhere else in
    this model -- alpha already IS "rotate the dipole about e_normal =
    +Z", see dual_catheter_model.py's epm_m0_fixed/a_to_rsrc_msrc_torch);
  * at each of those 9 magnet poses, 3 increasing inner-catheter
    lengths (L_outer held fixed) -- 9 x 3 = 27 total.

**The straight-line distance from the EPM to the catheter base is held
EXACTLY FIXED for all 27** (default 180mm; pass a different value in mm
as the one CLI argument, e.g. ``python3 magnet_pose_length_sweep.py
110`` for 110mm, per the explicit instruction to re-run it at 110mm).
180mm is ABOVE the HVS-MRC paper's own stated EPM effective range
(20-100mm, Table III); 110mm is just above it too (by 10mm) -- so field
strength at either is at or beyond what that paper's own hardware was
characterised for; flagged, not silently exceeded, at whichever distance
is run. Deflections are consequently small (sanity-checked: a few mm of
lateral tip deflection on a 45mm free length at alpha=45deg, not
literally zero).

Run: python3 magnet_pose_length_sweep.py [distance_mm]
Outputs land in runs/phase8d_dual_catheter_overlap/pose_length_sweep_<N>mm/
(one such directory per distance run, so re-running at a different
distance never overwrites an earlier one) -- one PNG per lateral
position (9 panels: alpha rows x L_inner columns), so 3 files x 9 panels
= 27 plotted configurations, plus one combined JSON of all 27 results.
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
import itertools

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from proper_research.learning.phase8_freespace_surrogate.scripts.common import build_plant, planar_frame
from dual_catheter_model import DualConfig, solve_dual, epm_m0_fixed
from instrument_spec_dual import RESULTS

TOTAL_DISTANCE_MM = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
TOTAL_DISTANCE_M = TOTAL_DISTANCE_MM / 1000.0   # exact EPM-to-base-insertion-point distance for every config

OUT_DIR = _ORIGINAL_REPO_ROOT / "proper_research/learning/runs" / RESULTS / f"pose_length_sweep_{TOTAL_DISTANCE_MM:.0f}mm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
Y_LATERAL_MM = [-40.0, 0.0, 40.0]       # negative / same-y-plane / positive
ALPHA_DEG = [0.0, 45.0, 90.0]            # dipole rotation about its own z axis (= e_normal)
L_INNER_MM = [25.0, 35.0, 45.0]          # increasing inner-catheter length
L_OUTER_MM = 18.0                         # held fixed while L_inner increases


def p_forward_for(p_lateral_m: float) -> float:
    """p_forward such that sqrt(p_forward^2 + p_lateral^2) == TOTAL_DISTANCE_M exactly."""
    remainder = TOTAL_DISTANCE_M ** 2 - p_lateral_m ** 2
    if remainder < 0:
        raise ValueError(f"lateral offset {p_lateral_m*1000:.1f}mm exceeds the fixed {TOTAL_DISTANCE_M*1000:.0f}mm distance")
    return float(np.sqrt(remainder))


def build_all_configs() -> dict:
    configs = {}
    for y_lat_mm, alpha_deg, l_inner_mm in itertools.product(Y_LATERAL_MM, ALPHA_DEG, L_INNER_MM):
        p_lateral = y_lat_mm / 1000.0
        p_forward = p_forward_for(p_lateral)
        name = f"ylat{y_lat_mm:+.0f}mm_alpha{alpha_deg:.0f}deg_Lin{l_inner_mm:.0f}mm"
        configs[name] = DualConfig(p_forward=p_forward, p_lateral=p_lateral, alpha_rad=np.deg2rad(alpha_deg),
                                    L_inner=l_inner_mm / 1000.0, L_outer=L_OUTER_MM / 1000.0)
    assert len(configs) == 27, f"expected 27 configs, got {len(configs)}"
    return configs


def run_all(configs: dict) -> dict:
    plant = build_plant()
    frame = planar_frame(plant)
    p0 = frame.base_r
    q0 = np.asarray(plant.model.base.q0_ur, dtype=float)
    m0_fixed = epm_m0_fixed(frame)

    results = {}
    q_seed = np.array([0.0, -1.2, 1.4, -1.7, -1.57, 0.0])
    for name, cfg in configs.items():
        res = solve_dual(cfg, frame=frame, p0=p0, q0=q0, m0_fixed=m0_fixed, q_seed=q_seed)
        if res.ik_converged:
            q_seed = res.q_joints_rad
        results[name] = (cfg, res)
        dist_mm = float(np.linalg.norm(np.array(res.r_src)[:2] - p0[:2]) * 1000.0)
        print(f"[{name}] dist={dist_mm:.1f}mm coupled conv={res.coupled.converged} "
              f"grad_norm={res.coupled.grad_norm:.2e} ik conv={res.ik_converged}")
    return results


def plot_one_y_lateral(y_lat_mm: float, results: dict, out_path: Path) -> None:
    """3x3 grid: rows = alpha (dipole z-rotation), cols = L_inner, for one
    fixed lateral EPM position -- zoomed to the catheter region, EPM shown
    as a direction arrow + labelled true distance (same convention as
    plot_overlap in demo_dual_catheter_sweep.py; the EPM is always 180mm
    away here, far past the catheter's own few-cm scale)."""
    fig, axes = plt.subplots(len(ALPHA_DEG), len(L_INNER_MM), figsize=(5.2 * len(L_INNER_MM), 4.8 * len(ALPHA_DEG)))

    for i, alpha_deg in enumerate(ALPHA_DEG):
        for j, l_inner_mm in enumerate(L_INNER_MM):
            ax = axes[i, j]
            name = f"ylat{y_lat_mm:+.0f}mm_alpha{alpha_deg:.0f}deg_Lin{l_inner_mm:.0f}mm"
            cfg, res = results[name]
            c = res.coupled
            p_all = np.array(c.p_nodes) * 1000.0
            p_overlap = p_all[:c.n_seg_overlap + 1]
            p_inner_only = p_all[c.n_seg_overlap:]

            ax.plot(p_overlap[:, 0], p_overlap[:, 1], "-", color="tab:orange", linewidth=6, alpha=0.55,
                    solid_capstyle="round")
            ax.plot(p_all[:, 0], p_all[:, 1], "-", color="tab:blue", linewidth=2)
            ax.plot(p_inner_only[:, 0], p_inner_only[:, 1], "-", color="tab:blue", linewidth=2)

            outer_tip = np.array(c.outer_measured_tip) * 1000.0
            inner_tip = np.array(c.inner_measured_tip) * 1000.0
            ax.scatter([outer_tip[0]], [outer_tip[1]], color="tab:orange", marker="D", s=50, zorder=5)
            ax.scatter([inner_tip[0]], [inner_tip[1]], color="tab:blue", marker="D", s=50, zorder=5)

            base = p_all[0]
            src = np.array(res.r_src) * 1000.0
            direction = src - base
            dist_mm = float(np.linalg.norm(direction))
            all_pts = np.concatenate([p_all, outer_tip[None, :], inner_tip[None, :]], axis=0)
            arrow_len = 0.3 * max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1]), 2.0)
            unit_dir = direction / (dist_mm + 1e-12)
            ax.annotate("", xy=(base[0] + arrow_len * unit_dir[0], base[1] + arrow_len * unit_dir[1]),
                        xytext=(base[0], base[1]), arrowprops=dict(arrowstyle="->", color="black", lw=1.4))
            ax.text(base[0] + arrow_len * unit_dir[0], base[1] + arrow_len * unit_dir[1],
                    f"  EPM\n  ({dist_mm:.0f}mm)", fontsize=6, va="center")

            ax.set_title(f"alpha={alpha_deg:.0f}deg  L_in={l_inner_mm:.0f}mm", fontsize=9)
            if i == len(ALPHA_DEG) - 1:
                ax.set_xlabel("x (mm)")
            if j == 0:
                ax.set_ylabel("y (mm)")
            ax.set_aspect("equal")
            margin = 0.3 * max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1]), 2.0)
            ax.set_xlim(all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
            ax.set_ylim(all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)

    fig.suptitle(f"EPM lateral position y={y_lat_mm:+.0f}mm  (distance to base held at "
                 f"{TOTAL_DISTANCE_M*1000:.0f}mm for every panel)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print(f"Fixed EPM-to-base distance: {TOTAL_DISTANCE_M*1000:.0f}mm "
          f"(NOTE: above the HVS-MRC paper's own stated 20-100mm EPM effective range, Table III)")
    configs = build_all_configs()
    results = run_all(configs)

    serializable = {}
    for name, (cfg, res) in results.items():
        c = res.coupled
        serializable[name] = {
            "config": {"p_forward_mm": cfg.p_forward * 1000, "p_lateral_mm": cfg.p_lateral * 1000,
                       "alpha_deg": float(np.rad2deg(cfg.alpha_rad)),
                       "L_inner_mm": cfg.L_inner * 1000, "L_outer_mm": cfg.L_outer * 1000},
            "distance_to_base_mm": float(np.linalg.norm(np.array(res.r_src)[:2]
                                                         - np.array(c.p_nodes)[0][:2]) * 1000.0),
            "converged": c.converged, "grad_norm": c.grad_norm, "energy": c.energy,
            "outer_measured_tip_mm": (np.array(c.outer_measured_tip) * 1000).tolist(),
            "inner_measured_tip_mm": (np.array(c.inner_measured_tip) * 1000).tolist(),
            "robot_joint_states_deg": np.rad2deg(res.q_joints_rad).tolist(),
            "ik_converged": res.ik_converged,
        }
    with open(OUT_DIR / "pose_length_sweep.json", "w") as f:
        json.dump(serializable, f, indent=2)

    for y_lat_mm in Y_LATERAL_MM:
        out_path = OUT_DIR / f"pose_sweep_ylat_{y_lat_mm:+.0f}mm.png".replace("+", "pos").replace("-", "neg")
        plot_one_y_lateral(y_lat_mm, results, out_path)
        print(f"wrote {out_path}")

    n_converged = sum(1 for _, res in results.values() if res.coupled.converged and res.ik_converged)
    print(f"\n{n_converged}/27 configurations converged (both equilibrium solve and IK). "
          f"Wrote results + 3 plots (9 panels each = 27 total) to {OUT_DIR}")


if __name__ == "__main__":
    main()
