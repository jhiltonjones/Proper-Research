import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/jack/Proper-Research/close_loop_logs"
OUT = "/home/jack/Proper-Research/.claude/worktrees/contact-mechanism-analysis/scratch_report/audit/figs"
import os
os.makedirs(OUT, exist_ok=True)

# --- Figure 1: hold-active vs error, rectangle-C and flower-C (representative reps) ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, run, title in [
    (axes[0], "condition_C_inv7_virtual_hold_rect13x19p5_L035mm_2026-11-24_20261123T135809Z", "rectangle-C (rep 1)"),
    (axes[1], "condition_C_inv7_virtual_hold_flower_2026-11-24_20261123T170031Z", "flower-C (rep 1)"),
]:
    rows = [json.loads(l) for l in open(f"{ROOT}/{run}/path_follow.jsonl")]
    t = np.array([r["t_s"] for r in rows])
    err = np.array([r["error_norm_mm"] for r in rows])
    hold = np.array([bool(r.get("virtual_boundary_hold_active", False)) for r in rows])
    ax.plot(t, err, '-', color='black', lw=1.2, label='tracking error |e|')
    ax.fill_between(t, 0, err.max() * 1.05, where=hold, color='red', alpha=0.15, label='virtual_boundary_hold_active')
    ax.axhline(15.0, color='darkred', ls='--', lw=1, label='abort threshold (15mm)')
    ax.set_xlabel("t (s)"); ax.set_ylabel("tracking error |e| (mm)")
    ax.set_title(f"{title}: hold onset precedes error growth, pre-abort trajectory shown")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_hold_vs_error_rectangle_flower.png", dpi=130)
plt.close(fig)
print("saved fig_hold_vs_error_rectangle_flower.png")

# --- Figure 2: Jacobian relF vs insertion depth, with joint-angle drift overlaid ---
import csv
rows = list(csv.DictReader(open(
    "/home/jack/Proper-Research/.claude/worktrees/contact-mechanism-analysis/scratch_report/audit/csv/section5_jacobian_diff_metric.csv")))
ins = [float(r["target_mm"]) for r in rows]
raw = [float(r["raw_relF"]) for r in rows]
scaled = [float(r["scaled_relF"]) for r in rows]
qdiff = [float(r["max_joint_angle_diff_deg"]) for r in rows]

fig, ax1 = plt.subplots(figsize=(8, 5.5))
ax1.plot(ins, raw, 'o-', color='tab:blue', label='raw relF (unscaled)')
ax1.plot(ins, scaled, 's-', color='tab:green', label='scaled relF (physical-unit normalized)')
ax1.set_xlabel("insertion depth (mm)")
ax1.set_ylabel("Jacobian relative Frobenius difference")
ax1.legend(loc='upper left', fontsize=8)
ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(ins, qdiff, '^--', color='tab:red', label='max joint-angle drift between the two solves (deg)')
ax2.set_ylabel("joint-angle drift at matched insertion (deg)", color='tab:red')
ax2.tick_params(axis='y', labelcolor='tab:red')
ax2.legend(loc='upper right', fontsize=8)

plt.title("Contact vs no-contact Jacobian difference is confounded by\njoint-configuration drift beyond ~55-65mm insertion")
plt.tight_layout()
plt.savefig(f"{OUT}/fig_jacobian_diff_vs_joint_drift.png", dpi=130)
plt.close(fig)
print("saved fig_jacobian_diff_vs_joint_drift.png")
