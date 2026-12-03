"""Timing/deadline audit using NATIVE logged fields only (deadline_miss,
solver_deadline_missed, solver_time_s, solver_call_ms, state_age_s,
joint_sample_age_at_use_s). Does not reconstruct worker-side request/response
pairing beyond what these fields already represent, since no raw
request-ID-keyed worker log was found alongside path_follow.jsonl for these
runs -- stated explicitly as a limitation below, not approximated.
"""
import json, os, glob
import numpy as np
import csv

ROOT = "/home/jack/Proper-Research/close_loop_logs"

RUN_GROUPS = {
    "rectangle_A": glob.glob(f"{ROOT}/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_*"),
    "rectangle_C": glob.glob(f"{ROOT}/condition_C_inv7_virtual_hold_rect13x19p5_L035mm_2026-11-24_*"),
    "flower_C": glob.glob(f"{ROOT}/condition_C_inv7_virtual_hold_flower_2026-11-24_*"),
    "zigzag_C": glob.glob(f"{ROOT}/condition_C_inv7_virtual_hold_flower_zigzag_2026-11-24_*"),
    "vessel_contact_A": glob.glob(f"{ROOT}/vessel_contact_condition_A/*"),
    "vessel_nocontact_A": glob.glob(f"{ROOT}/vessel_nocontact_condition_A/*"),
    "vessel_contact_C": glob.glob(f"{ROOT}/vessel_contact_condition_C/*"),
}

rows_out = []
total_ticks = 0
total_deadline_miss = 0
total_solver_deadline_miss = 0

for group, dirs in RUN_GROUPS.items():
    for d in sorted(dirs):
        if not os.path.isdir(d):
            continue
        pf = os.path.join(d, "path_follow.jsonl")
        if not os.path.exists(pf):
            continue
        try:
            rows = [json.loads(l) for l in open(pf)]
        except Exception as e:
            rows_out.append(dict(group=group, run=os.path.basename(d), status=f"CORRUPT:{e}"))
            continue
        if not rows:
            continue
        n = len(rows)
        dm = sum(1 for r in rows if r.get("deadline_miss"))
        sdm = sum(1 for r in rows if r.get("solver_deadline_missed"))
        solver_time = np.array([r.get("solver_time_s", np.nan) for r in rows], dtype=float)
        solver_call_ms = np.array([r.get("solver_call_ms", np.nan) for r in rows], dtype=float)
        state_age = np.array([r.get("state_age_s", np.nan) for r in rows], dtype=float)
        joint_age_use = np.array([r.get("joint_sample_age_at_use_s", np.nan) for r in rows], dtype=float)
        total_ticks += n
        total_deadline_miss += dm
        total_solver_deadline_miss += sdm
        rows_out.append(dict(
            group=group, run=os.path.basename(d), status="OK", n_ticks=n,
            deadline_miss_count=dm, solver_deadline_missed_count=sdm,
            solver_time_s_mean=round(float(np.nanmean(solver_time)), 5) if np.isfinite(solver_time).any() else None,
            solver_time_s_max=round(float(np.nanmax(solver_time)), 5) if np.isfinite(solver_time).any() else None,
            solver_call_ms_mean=round(float(np.nanmean(solver_call_ms)), 3) if np.isfinite(solver_call_ms).any() else None,
            solver_call_ms_max=round(float(np.nanmax(solver_call_ms)), 3) if np.isfinite(solver_call_ms).any() else None,
            state_age_s_mean=round(float(np.nanmean(state_age)), 5) if np.isfinite(state_age).any() else None,
            joint_sample_age_at_use_s_mean=round(float(np.nanmean(joint_age_use)), 5) if np.isfinite(joint_age_use).any() else None,
        ))

OUT = "/home/jack/Proper-Research/.claude/worktrees/contact-mechanism-analysis/scratch_report/audit/csv/section_timing_per_run.csv"
fieldnames = sorted({k for r in rows_out for k in r.keys()})
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in rows_out:
        w.writerow(r)

print(f"wrote {OUT}")
print(f"\nTOTALS across {len([r for r in rows_out if r.get('status')=='OK'])} eligible runs, {total_ticks} control ticks:")
print(f"  deadline_miss (adapter-level): {total_deadline_miss}")
print(f"  solver_deadline_missed (MPC solver-level): {total_solver_deadline_miss}")
for r in rows_out:
    print(r)
