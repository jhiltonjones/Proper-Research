import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant

OUT_DIR = "proper_research/learning/runs/phase6_response_learning"

base = json.load(open(f"{OUT_DIR}/section3_base_configs.json"))
pairs = json.load(open(f"{OUT_DIR}/section3_pairs.json"))
b37 = next(b for b in base if b["base_config_id"] == 37)
q_base = np.array(b37["q_rad"])
q_pert = np.array(pairs[298]["q_rad"])  # the 52mm outlier, dir=1 sign=+1

ts = np.linspace(0, 1, 21)

def sweep(ts_order, plant):
    out = []
    for t in ts_order:
        q_t = q_base + t * (q_pert - q_base)
        res = plant.solve(np.concatenate([q_t, [0.0475]]), commit=True)
        out.append((t, res.tip_base_m.copy() * 1000.0, res.raw_info["max_bend"]))
    return out

plant_fwd = NonlinearFreeSpacePlant()
fwd = sweep(ts, plant_fwd)
plant_rev = NonlinearFreeSpacePlant()
rev = sweep(ts[::-1], plant_rev)
rev = rev[::-1]  # back to increasing-t order for plotting

tip0 = fwd[0][1]
fwd_disp = np.array([np.linalg.norm(t[1] - tip0) for t in fwd])
rev_disp = np.array([np.linalg.norm(t[1] - tip0) for t in rev])
fwd_bend = np.array([t[2] for t in fwd])
rev_bend = np.array([t[2] for t in rev])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(ts, fwd_disp, "o-", color="#2166ac", label="forward continuation (t: 0→1)", linewidth=2, markersize=5)
ax.plot(ts, rev_disp, "s-", color="#b2182b", label="reverse continuation (t: 1→0)", linewidth=2, markersize=5)
ax.axvspan(0.15, 0.20, color="gray", alpha=0.2, label="jump zone")
ax.set_xlabel("t (fraction of the 0.008 rad/joint perturbation)")
ax.set_ylabel("tip displacement from t=0, forward sweep (mm)")
ax.set_title("Hysteresis at config 37", fontsize=11)
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)

ax2 = axes[1]
ax2.plot(ts, fwd_bend, "o-", color="#2166ac", label="forward", linewidth=2, markersize=5)
ax2.plot(ts, rev_bend, "s-", color="#b2182b", label="reverse", linewidth=2, markersize=5)
ax2.axvspan(0.15, 0.20, color="gray", alpha=0.2)
ax2.set_xlabel("t (fraction of the perturbation)")
ax2.set_ylabel("max bend angle (deg)")
ax2.set_title("Max bend angle along the same sweep", fontsize=11)
ax2.legend(loc="lower right", fontsize=9)
ax2.grid(alpha=0.3)

fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.12, wspace=0.28)
fig.savefig(f"{OUT_DIR}/figures/section8_bifurcation.png", dpi=140)
print("saved")
print("t=0 forward tip:", fwd[0][1], " t=0 reverse tip:", rev[0][1], " gap mm:", np.linalg.norm(fwd[0][1]-rev[0][1]))
