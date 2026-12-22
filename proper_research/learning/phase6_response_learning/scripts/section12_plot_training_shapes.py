import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

OUT_DIR = "proper_research/learning/runs/phase6_response_learning"

d = json.load(open(f"{OUT_DIR}/section12b_continuation_sequences.json"))
b1_states = d["sequences"]["config37_branch1_train"]["states"]
b2_states = d["sequences"]["config37_branch2_train"]["states"]

cmap1 = plt.get_cmap("Blues")
cmap2 = plt.get_cmap("Reds")
n = len(b1_states)  # 9 states = steps 0..8 (8 training transitions)

fig = plt.figure(figsize=(14, 6.5))

# --- 3D view: full geometry including magnet ---
ax3d = fig.add_subplot(1, 2, 1, projection="3d")
for i, s in enumerate(b1_states):
    nodes = np.asarray(s["node_positions_base_m"]) * 1000.0
    c = cmap1(0.35 + 0.55 * i / (n - 1))
    ax3d.plot(nodes[:, 0], nodes[:, 1], nodes[:, 2], "-", color=c, linewidth=2.0)
for i, s in enumerate(b2_states):
    nodes = np.asarray(s["node_positions_base_m"]) * 1000.0
    c = cmap2(0.35 + 0.55 * i / (n - 1))
    ax3d.plot(nodes[:, 0], nodes[:, 1], nodes[:, 2], "-", color=c, linewidth=2.0)

mag_start = np.asarray(b1_states[0]["magnet_position_base_m"]) * 1000.0
mag_end = np.asarray(b1_states[-1]["magnet_position_base_m"]) * 1000.0
ax3d.scatter(*mag_start, color="black", marker="*", s=200, label="magnet, step 0", zorder=5)
ax3d.scatter(*mag_end, color="dimgray", marker="*", s=200, label="magnet, step 8", zorder=5)
ax3d.scatter([0], [0], [0], color="green", marker="o", s=70, label="beam base")
ax3d.set_xlabel("x (mm)")
ax3d.set_ylabel("y (mm)")
ax3d.set_zlabel("z (mm)")
ax3d.set_title("Full geometry: beam + magnet\n(blue=branch 1, red=branch 2, dark=later step)", fontsize=10)
ax3d.legend(loc="upper left", fontsize=7)

# --- zoomed 2D top-down view: beam shapes only ---
ax2d = fig.add_subplot(1, 2, 2)
for i, s in enumerate(b1_states):
    nodes = np.asarray(s["node_positions_base_m"]) * 1000.0
    c = cmap1(0.35 + 0.55 * i / (n - 1))
    ax2d.plot(nodes[:, 0], nodes[:, 1], "o-", color=c, linewidth=1.8, markersize=3)
for i, s in enumerate(b2_states):
    nodes = np.asarray(s["node_positions_base_m"]) * 1000.0
    c = cmap2(0.35 + 0.55 * i / (n - 1))
    ax2d.plot(nodes[:, 0], nodes[:, 1], "s-", color=c, linewidth=1.8, markersize=3)
ax2d.scatter(0, 0, color="green", marker="o", s=80, label="beam base", zorder=5)

# directional annotation to the (off-screen) magnet
mag_dir_xy = mag_start[:2] / np.linalg.norm(mag_start[:2])
ax2d.annotate("", xy=(mag_dir_xy[0] * 12, mag_dir_xy[1] * 12), xytext=(0, 0),
              arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
ax2d.text(mag_dir_xy[0] * 13, mag_dir_xy[1] * 13,
          f"magnet @ ~{np.linalg.norm(mag_start):.0f}mm,\noff-screen", fontsize=8)

from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], color=cmap1(0.35), lw=2, label="branch 1, step 0"),
    Line2D([0], [0], color=cmap1(0.9), lw=2, label="branch 1, step 8"),
    Line2D([0], [0], color=cmap2(0.35), lw=2, label="branch 2, step 0"),
    Line2D([0], [0], color=cmap2(0.9), lw=2, label="branch 2, step 8"),
    Line2D([0], [0], marker="o", color="green", lw=0, label="beam base"),
]
ax2d.legend(handles=legend_elems, loc="lower left", fontsize=7.5)
ax2d.set_xlabel("x (mm)")
ax2d.set_ylabel("y (mm)")
ax2d.set_title("Beam shapes, all 16 training steps\n(8 steps x 2 branches), zoomed", fontsize=10)
ax2d.grid(alpha=0.3)
ax2d.set_aspect("equal", adjustable="datalim")

fig.subplots_adjust(left=0.03, right=0.98, top=0.88, bottom=0.08, wspace=0.25)
fig.savefig(f"{OUT_DIR}/figures/section12_training_shapes.png", dpi=140)
print("saved")
