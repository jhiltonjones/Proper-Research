import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant

OUT_DIR = "proper_research/learning/runs/phase6_response_learning"

base = json.load(open(f"{OUT_DIR}/section3_base_configs.json"))
pairs = json.load(open(f"{OUT_DIR}/section3_pairs.json"))
b37 = next(b for b in base if b["base_config_id"] == 37)
q_base = np.array(b37["q_rad"])
q_pert = np.array(pairs[298]["q_rad"])  # the 52mm outlier, dir=1 sign=+1


def solve_at(t, plant, commit):
    q_t = q_base + t * (q_pert - q_base)
    res = plant.solve(np.concatenate([q_t, [0.0475]]), commit=commit)
    return res


# Branch 1 (low bend): forward sweep at t=0 (also = the plain base config)
plant_a = NonlinearFreeSpacePlant()
res_branch1 = solve_at(0.0, plant_a, commit=False)

# Branch 2 (high bend) AT THE SAME t=0 input: reached via reverse continuation
# (warm-started down from t=1, never cold-started at t=0) -- this is the
# genuine hysteresis pair: identical magnet pose, two different beam shapes.
plant_b = NonlinearFreeSpacePlant()
for t in np.linspace(1, 0, 21):
    res_branch2_t0 = solve_at(t, plant_b, commit=True)

nodes1 = res_branch1.node_positions_base_m * 1000.0  # mm
nodes2 = res_branch2_t0.node_positions_base_m * 1000.0
magnet_pos = res_branch1.magnet_pos_base_m * 1000.0  # same input pose for both
moment1 = res_branch1.magnet_moment_base
moment1_dir = moment1 / np.linalg.norm(moment1)

fig = plt.figure(figsize=(14, 6.5))

ax3d = fig.add_subplot(1, 2, 1, projection="3d")
ax3d.plot(nodes1[:, 0], nodes1[:, 1], nodes1[:, 2], "o-", color="#2166ac", linewidth=2.5,
          markersize=4, label="branch 1 (low bend, 76°)")
ax3d.plot(nodes2[:, 0], nodes2[:, 1], nodes2[:, 2], "s-", color="#b2182b", linewidth=2.5,
          markersize=4, label="branch 2 (high bend, 105°)")
ax3d.scatter(*magnet_pos, color="black", marker="*", s=220, label="magnet position", zorder=5)
arrow_len = 20.0
ax3d.quiver(*magnet_pos, *(moment1_dir * arrow_len), color="darkorange", linewidth=2.5,
            label="dipole direction")
ax3d.scatter([0], [0], [0], color="green", marker="o", s=80, label="beam base")
ax3d.set_xlabel("x (mm)")
ax3d.set_ylabel("y (mm)")
ax3d.set_zlabel("z (mm)")
ax3d.set_title("Beam centerline + magnet pose\n(same input, two equilibrium branches)", fontsize=11)
ax3d.legend(loc="upper left", fontsize=8)

ax2d = fig.add_subplot(1, 2, 2)
ax2d.plot(nodes1[:, 0], nodes1[:, 1], "o-", color="#2166ac", linewidth=2.5, markersize=6,
          label="branch 1 (low bend)")
ax2d.plot(nodes2[:, 0], nodes2[:, 1], "s-", color="#b2182b", linewidth=2.5, markersize=6,
          label="branch 2 (high bend)")
ax2d.scatter(0, 0, color="green", marker="o", s=90, label="beam base", zorder=5)
ax2d.scatter(nodes1[-1, 0], nodes1[-1, 1], color="#2166ac", marker="D", s=70, zorder=5)
ax2d.scatter(nodes2[-1, 0], nodes2[-1, 1], color="#b2182b", marker="D", s=70, zorder=5)
mag_dir_xy = (magnet_pos[:2] - 0) / np.linalg.norm(magnet_pos[:2])
ax2d.annotate("", xy=(mag_dir_xy[0] * 10, mag_dir_xy[1] * 10), xytext=(0, 0),
              arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
ax2d.text(mag_dir_xy[0] * 11, mag_dir_xy[1] * 11,
          f"magnet @ ({magnet_pos[0]:.0f}, {magnet_pos[1]:.0f}, {magnet_pos[2]:.0f})mm,\noff-screen, {np.linalg.norm(magnet_pos):.0f}mm standoff",
          fontsize=8, color="black")
ax2d.set_xlabel("x (mm)")
ax2d.set_ylabel("y (mm)")
ax2d.set_title("Beam centerline, zoomed (x-y plane)\ndiamonds = tip positions", fontsize=11)
ax2d.legend(loc="lower left", fontsize=8)
ax2d.grid(alpha=0.3)
ax2d.set_aspect("equal", adjustable="datalim")

fig.subplots_adjust(left=0.03, right=0.98, top=0.88, bottom=0.08, wspace=0.25)
fig.savefig(f"{OUT_DIR}/figures/section8_beam_shapes.png", dpi=140)
print("saved")
print("tip1 mm:", nodes1[-1], "tip2 mm:", nodes2[-1], "magnet_pos mm:", magnet_pos)
