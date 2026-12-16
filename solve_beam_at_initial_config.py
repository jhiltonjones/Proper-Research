"""Solve the no-contact beam model at a given magnet configuration + a
fixed insertion length, and plot it against a digitized vessel -- showing
the beam's relation to a chosen "start node" (e.g. the vessel node closest
to the current live insertion length).

This is a standalone, directly-runnable version of the same solve used
earlier in this conversation (originally built by a background agent) --
reuses the project's own no-contact forward model via
proper_research.planning.vessel_context.build_vessel_planning_context,
exactly the way vessel offline planning itself calls it. Nothing here is
hand-rolled physics.

Usage: edit the CONFIG block below (TCP pose6 + joints, insertion length,
vessel lumen file, target arclength for the "start node" marker), then run
from /home/jack/Proper-Research:
    python3 solve_beam_at_initial_config.py
"""
import sys
sys.path.insert(0, "/home/jack/Proper-Research")

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from proper_research.hardware import ur_magnet_ik_jacobian_validation as urik
from proper_research.rig_calibration import beam_base_pose6, TCP_TO_MAGNET_POSE6
from proper_research.planning.vessel_context import build_vessel_planning_context

# ----------------------------- CONFIG ------------------------------------
# TCP pose6 given just for cross-check (not used directly -- magnet pose is
# re-derived from JOINTS via forward kinematics, which is what matters).
GIVEN_TCP_POSE6 = [0.4612010860273795, -0.7481028486769359, 0.49756504798997564,
                   3.0867509145821517, 0.04438490853595384, 0.11087434424697591]
JOINTS = [-0.8216541449176233, -1.8753735027708949, -1.555614709854126,
          -1.193738119011261, 1.5911853313446045, -2.420220915471212]

INSERTION_M = 0.050  # matches the live vessel-rig insertion ground truth
LUMEN_FILE = "/home/jack/Proper-Research/vessel_lumen_robot_frame_extended2_2026-12-16.json"
START_NODE_TARGET_ARCLENGTH_MM = 50.0  # which vessel node to mark as "start"
CONTACT_ENABLED = True  # False -> no_contact (free-space) model, True -> contact-aware (vessel wall)

OUT_PNG = f"/home/jack/Proper-Research/beam_solve_initial_config_{'contact' if CONTACT_ENABLED else 'nocontact'}.png"
OUT_JSON = f"/home/jack/Proper-Research/beam_solve_initial_config_{'contact' if CONTACT_ENABLED else 'nocontact'}.json"
# ---------------------------------------------------------------------------

dh = urik.corrected_dh_from_config(urik.CONFIG)
T_TCP_M = urik.pose6_to_T(TCP_TO_MAGNET_POSE6)

fk = urik.forward_kinematics(np.asarray(JOINTS), dh)
tcp_fk_xyz = fk.T_R_F[:3, 3]
tcp_diff_mm = np.linalg.norm(tcp_fk_xyz - np.asarray(GIVEN_TCP_POSE6[:3])) * 1000.0
print(f"[check] given TCP vs FK-from-joints diff: {tcp_diff_mm:.3f}mm "
      f"({'OK, consistent' if tcp_diff_mm < 2.0 else 'WARNING: mismatch, check JOINTS/GIVEN_TCP_POSE6'})")

T_A_M = urik.magnet_pose_from_tcp(fk.T_R_F, T_TCP_M)
magnet_xyz = T_A_M[:3, 3]
magnet_rotvec = urik.T_to_pose6(T_A_M)[3:]
print(f"[magnet] position (m): {magnet_xyz}")

pivot_point = beam_base_pose6()
p7 = np.concatenate([magnet_xyz, magnet_rotvec, [INSERTION_M]])

exp_cfg, bundle, controller_pack, out_root, lumen_C, lumen_R, provenance = build_vessel_planning_context(
    lumen_file=LUMEN_FILE,
    insertion_max_m=0.12,
    initial_poses=(pivot_point, np.concatenate([magnet_xyz, magnet_rotvec]), INSERTION_M, 0.01),
    plant_contact=CONTACT_ENABLED,
)

model_key = "contact" if CONTACT_ENABLED else "no_contact"
result = bundle.models[model_key].solve(p7, commit=False, reuse_cache=False)
centerline_m = np.asarray(result.p).T  # result.p is (3, N) -> (N, 3)
tip_m = np.asarray(result.tip).reshape(3)
# straight-insertion reference: base + INSERTION_M along the beam's own -x axis convention
straight_dir = np.array([-1.0, 0.0, 0.0])  # beam grows world -X (per this session's frame convention)
straight_tip_m = pivot_point[:3] + straight_dir * INSERTION_M
deviation_mm = float(np.linalg.norm(tip_m - straight_tip_m) * 1000.0)

print(f"[solve] success={getattr(result, 'success', True)}")
print(f"[solve] tip (mm): {tip_m * 1000.0}")
print(f"[solve] straight-insertion reference tip (mm): {straight_tip_m * 1000.0}")
print(f"[solve] deviation from straight (mm): {deviation_mm:.2f}")

# vessel + start node
d = json.load(open(LUMEN_FILE))
C = np.asarray(d["lumen_C_m"])
R = np.asarray(d["lumen_R_m"])
seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
s_mm = np.concatenate([[0.0], np.cumsum(seg)]) * 1000.0
start_idx = int(np.argmin(np.abs(s_mm - START_NODE_TARGET_ARCLENGTH_MM)))
print(f"[vessel] start node idx={start_idx}, s={s_mm[start_idx]:.2f}mm, pos(mm)={C[start_idx] * 1000.0}")

dist_tip_to_start_node_mm = float(np.linalg.norm(tip_m - C[start_idx]) * 1000.0)
print(f"[compare] solved beam tip to vessel start node: {dist_tip_to_start_node_mm:.2f}mm")

json.dump({
    "insertion_m": INSERTION_M,
    "magnet_xyz_m": magnet_xyz.tolist(),
    "magnet_rotvec": magnet_rotvec.tolist(),
    "pivot_point_pose6": pivot_point.tolist(),
    "tip_m": tip_m.tolist(),
    "straight_tip_m": straight_tip_m.tolist(),
    "deviation_from_straight_mm": deviation_mm,
    "centerline_m": centerline_m.tolist(),
    "start_node_idx": start_idx,
    "start_node_arclength_mm": float(s_mm[start_idx]),
    "start_node_pos_m": C[start_idx].tolist(),
    "dist_tip_to_start_node_mm": dist_tip_to_start_node_mm,
}, open(OUT_JSON, "w"), indent=2)

# ----------------------------- plot ---------------------------------------
C_mm = C * 1000.0
R_mm = R * 1000.0
centerline_mm = centerline_m * 1000.0
pivot_mm = pivot_point[:3] * 1000.0
magnet_mm = magnet_xyz * 1000.0

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

ax = axes[0]
tangent = np.gradient(C_mm[:, :2], axis=0)
norm = np.linalg.norm(tangent, axis=1, keepdims=True)
norm[norm == 0] = 1.0
tangent /= norm
normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
left = C_mm[:, :2] + normal * R_mm[:, None]
right = C_mm[:, :2] - normal * R_mm[:, None]
wall_poly = np.vstack([left, right[::-1]])
ax.fill(wall_poly[:, 0], wall_poly[:, 1], color="#DDD6C8", zorder=1, label="vessel lumen wall")
ax.plot(C_mm[:, 0], C_mm[:, 1], color="#999999", lw=1.0, ls=":", zorder=2, label="vessel centreline")
ax.plot(centerline_mm[:, 0], centerline_mm[:, 1], color="#2E5EAA", lw=2.0, marker="o", ms=3,
        zorder=4, label="solved beam centerline")
ax.scatter([pivot_mm[0]], [pivot_mm[1]], color="black", marker="s", s=70, zorder=5, label="beam base")
ax.scatter([magnet_mm[0]], [magnet_mm[1]], color="#C2452C", s=70, zorder=5, label="magnet position")
ax.scatter([C_mm[start_idx, 0]], [C_mm[start_idx, 1]], color="#E2711D", s=90, zorder=6,
           label=f"vessel start node ({s_mm[start_idx]:.0f}mm)")
ax.set_xlabel("x (mm), robot frame")
ax.set_ylabel("y (mm), robot frame")
ax.set_title("Top-down (X-Y)")
ax.set_aspect("equal")
ax.legend(fontsize=7.5, loc="best")
ax.grid(alpha=0.3)

ax2 = axes[1]
ax2.plot(C_mm[:, 0], C_mm[:, 2], color="#999999", lw=1.0, ls=":", zorder=2, label="vessel centreline (Z)")
ax2.fill_between(C_mm[:, 0], C_mm[:, 2] - R_mm, C_mm[:, 2] + R_mm, color="#DDD6C8", alpha=0.6,
                 zorder=1, label="vessel wall band")
ax2.plot(centerline_mm[:, 0], centerline_mm[:, 2], color="#2E5EAA", lw=2.0, marker="o", ms=3,
         zorder=4, label="solved beam centerline")
ax2.scatter([pivot_mm[0]], [pivot_mm[2]], color="black", marker="s", s=70, zorder=5, label="beam base")
ax2.scatter([magnet_mm[0]], [magnet_mm[2]], color="#C2452C", s=70, zorder=5, label="magnet position")
ax2.scatter([C_mm[start_idx, 0]], [C_mm[start_idx, 2]], color="#E2711D", s=90, zorder=6,
            label=f"vessel start node ({s_mm[start_idx]:.0f}mm)")
ax2.set_xlabel("x (mm), robot frame")
ax2.set_ylabel("z (mm), robot frame")
ax2.set_title("Side view (X-Z)")
ax2.legend(fontsize=7.5, loc="best")
ax2.grid(alpha=0.3)

fig.suptitle(f"Beam solve ({model_key}, insertion={INSERTION_M*1000:.0f}mm) vs vessel start node", fontsize=12)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print(f"[saved] {OUT_PNG}")
print(f"[saved] {OUT_JSON}")
