"""Section 4 audit: does virtual_boundary_hold_active precede/contribute to
tracking deterioration for condition-C (INV-7) runs? Reconstructs, per run:
hold-active fraction and onset, external_measured_clearance_gap_m trajectory,
error_norm_mm trajectory, and tests whether error visibly inflects after
hold onset (not merely correlated by coincidence of both being late-run).

All quantities are read DIRECTLY from path_follow.jsonl (native logged
fields) -- no FK reconstruction attempted for this part, since the native
fields already answer the specific question asked.
"""
import json, os, glob
import numpy as np
import csv

ROOT = "/home/jack/Proper-Research/close_loop_logs"
OUT_CSV = "/home/jack/Proper-Research/.claude/worktrees/contact-mechanism-analysis/scratch_report/audit/csv/section4_inv7_hold_per_run.csv"

FAMILIES = {
    "rectangle_C": sorted(glob.glob(f"{ROOT}/condition_C_inv7_virtual_hold_rect13x19p5_L035mm_2026-11-24_*")),
    "flower_C": sorted(glob.glob(f"{ROOT}/condition_C_inv7_virtual_hold_flower_2026-11-24_*")),
    "zigzag_C": sorted(glob.glob(f"{ROOT}/condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_*")),
}

rows_out = []

for family, dirs in FAMILIES.items():
    for d in dirs:
        run = os.path.basename(d)
        pf = os.path.join(d, "path_follow.jsonl")
        summ_path = os.path.join(d, "summary.json")
        if not os.path.exists(pf):
            rows_out.append(dict(family=family, run=run, status="NO_PATH_FOLLOW_LOG"))
            continue
        try:
            rows = [json.loads(l) for l in open(pf)]
        except Exception as e:
            rows_out.append(dict(family=family, run=run, status=f"CORRUPT_LOG:{e}"))
            continue
        n = len(rows)
        if n < 3:
            rows_out.append(dict(family=family, run=run, status=f"TOO_SHORT n={n} (likely killed mid-run)"))
            continue

        summary = {}
        if os.path.exists(summ_path):
            summary = json.load(open(summ_path))

        hold = np.array([bool(r.get("virtual_boundary_hold_active", False)) for r in rows])
        gap = np.array([r.get("external_measured_clearance_gap_m", np.nan) for r in rows], dtype=float)
        err = np.array([r.get("error_norm_mm", np.nan) for r in rows], dtype=float)
        abort_reason = np.array([r.get("adapter_abort_reason") for r in rows], dtype=object)
        t = np.array([r.get("t_s", np.nan) for r in rows], dtype=float)

        hold_frac = float(hold.mean())
        first_hold_idx = int(np.argmax(hold)) if hold.any() else -1
        n_gap_valid = int(np.isfinite(gap).sum())
        gap_min = float(np.nanmin(gap)) if n_gap_valid else float("nan")

        # Does error trend upward strictly AFTER hold onset, vs. before?
        # Compare mean error in the window before first hold vs the window
        # in the 20 ticks immediately following first hold onset (if long
        # enough); report both, do not assert causation beyond association.
        if first_hold_idx > 0:
            pre = err[:first_hold_idx]
            post_window = err[first_hold_idx:min(first_hold_idx + 20, n)]
            err_pre_mean = float(np.nanmean(pre)) if len(pre) else float("nan")
            err_post20_mean = float(np.nanmean(post_window)) if len(post_window) else float("nan")
        else:
            err_pre_mean = float("nan")
            err_post20_mean = float("nan")

        last_abort = None
        for a in abort_reason[::-1]:
            if a is not None:
                last_abort = a
                break

        stop_reason = summary.get("stop_reason", None)
        final_err = summary.get("final_error_mm", float(err[-1]) if n else None)

        rows_out.append(dict(
            family=family, run=run, status="OK", n_ticks=n,
            hold_active_frac=round(hold_frac, 4),
            n_hold_ticks=int(hold.sum()),
            first_hold_tick_idx=first_hold_idx,
            first_hold_t_s=round(float(t[first_hold_idx]), 2) if first_hold_idx >= 0 else None,
            min_external_clearance_gap_m=round(gap_min, 4) if n_gap_valid else None,
            n_gap_valid_ticks=n_gap_valid,
            err_mean_before_first_hold_mm=round(err_pre_mean, 3) if np.isfinite(err_pre_mean) else None,
            err_mean_20ticks_after_first_hold_mm=round(err_post20_mean, 3) if np.isfinite(err_post20_mean) else None,
            final_error_mm=final_err,
            stop_reason=stop_reason,
            last_adapter_abort_reason=last_abort,
        ))

fieldnames = sorted({k for r in rows_out for k in r.keys()})
with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in rows_out:
        w.writerow(r)

print(f"wrote {OUT_CSV}")
for r in rows_out:
    print(r)
