import json, os, glob
import numpy as np
import csv

ROOT = "/home/jack/Proper-Research/close_loop_logs"
OUT_CSV = "/home/jack/Proper-Research/.claude/worktrees/contact-mechanism-analysis/scratch_report/audit/csv/section4_vessel_c_zbound_per_run.csv"

FAMILIES = {
    "vessel_contact_C": sorted(glob.glob(f"{ROOT}/vessel_contact_condition_C/*")),
    "vessel_nocontact_C": sorted(glob.glob(f"{ROOT}/vessel_nocontact_condition_C/*")),
    "vessel_dipole_contact_C": sorted(glob.glob(f"{ROOT}/vessel_contact_dipole_condition_C/*")),
}

rows_out = []
for family, dirs in FAMILIES.items():
    for d in dirs:
        if not os.path.isdir(d):
            continue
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
        if len(rows) < 1:
            rows_out.append(dict(family=family, run=run, status="EMPTY_LOG"))
            continue
        summary = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
        # search every row for an abort_reason / adapter_abort_reason field mentioning magnet_z
        z_abort_row = None
        z_abort_tick = None
        for i, r in enumerate(rows):
            reason = r.get("adapter_abort_reason") or r.get("abort_reason")
            if reason and "magnet_z" in str(reason):
                z_abort_row = reason
                z_abort_tick = i
                break
        last_row = rows[-1]
        rows_out.append(dict(
            family=family, run=run, status="OK", n_ticks=len(rows),
            stop_reason=summary.get("stop_reason"),
            z_abort_reason_text=z_abort_row,
            z_abort_tick_idx=z_abort_tick,
            last_row_abort_reason=last_row.get("adapter_abort_reason") or last_row.get("abort_reason"),
            final_error_mm=summary.get("final_error_mm"),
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
