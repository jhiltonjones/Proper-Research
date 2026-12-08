import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/jack/Proper-Research/close_loop_logs"
OUT = "/home/jack/Proper-Research/.claude/worktrees/contact-mechanism-analysis/scratch_report/figs"
os.makedirs(OUT, exist_ok=True)

def load(run):
    p = os.path.join(ROOT, run, "path_follow.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    if len(rows) < 3:
        return None
    tip = np.array([r["tip_mm"][:2] for r in rows])
    des = np.array([r["desired_mm"][:2] for r in rows])
    err = np.array([r["error_norm_mm"] for r in rows])
    t = np.array([r["t_s"] for r in rows])
    return dict(tip=tip, des=des, err=err, t=t, n=len(rows))

VESSEL_LUMEN_FILE = "/home/jack/Proper-Research/vessel_lumen_robot_frame_NEW_2026-11-24.json"
VESSEL_CASE_NAMES = {
    "vessel_contact_A", "vessel_nocontact_A", "vessel_contact_C_success",
    "vessel_dipole_contact_A", "vessel_dipole_nocontact_A",
}


def smoothed_tangents(C, window=5):
    n = len(C)
    Cs = C.copy()
    if n > window:
        k = window // 2
        kernel = np.ones(window) / window
        for d in range(C.shape[1]):
            padded = np.concatenate([np.full(k, C[0, d]), C[:, d], np.full(k, C[-1, d])])
            Cs[:, d] = np.convolve(padded, kernel, mode="valid")[:n]
    t = np.gradient(Cs, axis=0)
    norms = np.linalg.norm(t, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return t / norms


def draw_vessel_walls(ax):
    lumen = json.load(open(VESSEL_LUMEN_FILE))
    C = np.asarray(lumen["lumen_C_m"], dtype=float) * 1000.0  # mm, robot frame
    R = np.asarray(lumen["lumen_R_m"], dtype=float) * 1000.0
    t = smoothed_tangents(C)[:, :2]
    normals = np.column_stack([-t[:, 1], t[:, 0]])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    normals = normals / norms
    c2 = C[:, :2]
    left = c2 + normals * R[:, None]
    right = c2 - normals * R[:, None]
    ax.plot(left[:, 0], left[:, 1], '-', color='darkblue', lw=1.6, label='vessel wall', zorder=5)
    ax.plot(right[:, 0], right[:, 1], '-', color='darkblue', lw=1.6, zorder=5)
    ax.fill(np.concatenate([left[:, 0], right[::-1, 0]]),
            np.concatenate([left[:, 1], right[::-1, 1]]),
            color='lightsteelblue', alpha=0.3, zorder=0)


def make_plot(title, runs, outfile, max_reps=5):
    runs = runs[:max_reps]
    datas = [d for d in (load(r) for r in runs) if d is not None]
    if not datas:
        print(f"[SKIP] {title}: no data")
        return None
    n_min = min(d["n"] for d in datas)
    tip_stack = np.stack([d["tip"][:n_min] for d in datas])   # (reps, n, 2)
    err_stack = np.stack([d["err"][:n_min] for d in datas])
    t0 = datas[0]["t"][:n_min] - datas[0]["t"][0]
    des0 = datas[0]["des"][:n_min]

    tip_mean = tip_stack.mean(axis=0)
    tip_std = tip_stack.std(axis=0)
    err_mean = err_stack.mean(axis=0)
    err_std = err_stack.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    ax = axes[0]
    if title in VESSEL_CASE_NAMES:
        draw_vessel_walls(ax)
    for d in datas:
        ax.plot(d["tip"][:n_min, 0], d["tip"][:n_min, 1], '-', color='red', lw=0.5, alpha=0.25)
    ax.plot(des0[:, 0], des0[:, 1], '-', color='blue', lw=2, label='reference', zorder=10)
    ax.plot(tip_mean[:, 0], tip_mean[:, 1], '-', color='darkred', lw=1.8, label=f'tip (mean, n={len(datas)})', zorder=11)
    ax.scatter(des0[0, 0], des0[0, 1], marker='o', s=70, color='black', zorder=12, label='start')
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_title("reference vs measured tip (mean across reps)")
    ax.legend(fontsize=8); ax.axis('equal'); ax.grid(alpha=0.3)

    ax = axes[1]
    for d in datas:
        ax.plot(d["t"][:n_min] - d["t"][0], d["err"][:n_min], '-', color='red', lw=0.4, alpha=0.25)
    ax.plot(t0, err_mean, '-', color='darkred', lw=1.6, label='mean |e|')
    ax.fill_between(t0, np.clip(err_mean - err_std, 0, None), err_mean + err_std, color='red', alpha=0.2, label='+-1 std')
    ax.set_xlabel("t (s)"); ax.set_ylabel("tracking error |e| (mm)")
    ax.set_title("tip tracking error (mean +- std across reps)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.suptitle(f"{title}  (n={len(datas)} reps, RMSE_mean={np.sqrt(np.mean(err_mean**2)):.3f}mm)")
    plt.tight_layout()
    plt.savefig(outfile, dpi=130)
    plt.close(fig)
    print(f"[OK] {title}: n={len(datas)} saved {outfile}")
    return dict(n=len(datas), rmse_mean=float(np.sqrt(np.mean(err_mean**2))),
                final_err_mean=float(np.mean([d['err'][-1] for d in datas])),
                max_err_mean=float(np.mean([d['err'].max() for d in datas])))

CASES = {
    "zigzag_A": [
        "condition_A_mpc_N15_flower_zigzag_2026-11-24_20261125T130811Z",
        "condition_A_mpc_N15_flower_zigzag_2026-11-24_20261125T130953Z",
        "condition_A_mpc_N15_flower_zigzag_2026-11-24_20261125T131145Z",
    ],
    "zigzag_B": [
        "condition_B_frozen_jacobian_flower_zigzag_2026-11-24_20261125T125336Z",
        "condition_B_frozen_jacobian_flower_zigzag_2026-11-24_20261125T125525Z",
        "condition_B_frozen_jacobian_flower_zigzag_2026-11-24_20261125T125712Z",
    ],
    "zigzag_C": [
        "condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130016Z",
        "condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_20261125T130405Z",
    ],
    "flower_A": [
        "condition_A_mpc_N15_Flower_2026-11-24_20261123T165711Z",
        "condition_A_mpc_N15_Flower_2026-11-24_20261123T170949Z",
        "condition_A_mpc_N15_Flower_2026-11-24_20261123T171400Z",
        "condition_A_mpc_N15_Flower_2026-11-24_20261123T173746Z",
        "condition_A_mpc_N15_Flower_2026-11-24_20261123T174216Z",
    ],
    "flower_B": [
        "condition_B_frozen_jacobian_flower_2026-11-24_20261123T165315Z",
        "condition_B_frozen_jacobian_flower_2026-11-24_20261123T170600Z",
        "condition_B_frozen_jacobian_flower_2026-11-24_20261123T170756Z",
    ],
    "rectangle_A": [
        "condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T135021Z",
        "condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T141140Z",
        "condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T142853Z",
        "condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T143027Z",
    ],
    "vessel_contact_A": [
        "vessel_contact_condition_A/vessel_contact_condition_A_20261124T205234Z",
        "vessel_contact_condition_A/vessel_contact_condition_A_20261124T205833Z",
        "vessel_contact_condition_A/vessel_contact_condition_A_20261124T210428Z",
        "vessel_contact_condition_A/vessel_contact_condition_A_20261124T220548Z",
        "vessel_contact_condition_A/vessel_contact_condition_A_20261124T220833Z",
    ],
    "vessel_nocontact_A": [
        "vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T204924Z",
        "vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T205548Z",
        "vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T210134Z",
        "vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T220044Z",
        "vessel_nocontact_condition_A/vessel_nocontact_condition_A_20261124T220315Z",
    ],
    "rectangle_B_success": [
        "condition_B_frozen_jacobian_rect13x19p5_L035mm_2026-11-24_20261123T142334Z",
    ],
    "vessel_contact_C_success": [
        "vessel_contact_condition_C/vessel_contact_condition_C_20261124T213735Z",
    ],
    "vessel_dipole_contact_A": [
        "vessel_contact_dipole_condition_A/vessel_contact_dipole_condition_A_20261125T095229Z",
        "vessel_contact_dipole_condition_A/vessel_contact_dipole_condition_A_20261125T103331Z",
        "vessel_contact_dipole_condition_A/vessel_contact_dipole_condition_A_20261125T104118Z",
        "vessel_contact_dipole_condition_A/vessel_contact_dipole_condition_A_20261125T105206Z",
    ],
    "vessel_dipole_nocontact_A": [
        # all 5 FAILED (tracking_error_exceeded at the very end) -- still plot as "failed run" trajectory
        "vessel_nocontact_dipole_condition_A/vessel_nocontact_dipole_condition_A_20261125T094631Z",
        "vessel_nocontact_dipole_condition_A/vessel_nocontact_dipole_condition_A_20261125T095707Z",
        "vessel_nocontact_dipole_condition_A/vessel_nocontact_dipole_condition_A_20261125T102903Z",
        "vessel_nocontact_dipole_condition_A/vessel_nocontact_dipole_condition_A_20261125T103738Z",
        "vessel_nocontact_dipole_condition_A/vessel_nocontact_dipole_condition_A_20261125T104829Z",
    ],
}

results = {}
for name, runs in CASES.items():
    outfile = os.path.join(OUT, f"{name}.png")
    r = make_plot(name, runs, outfile)
    results[name] = r

print(json.dumps(results, indent=2))
