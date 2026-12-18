"""Reproducible definition and computation of the contact-vs-no-contact
Jacobian difference metric, at MATCHED insertion depths (not matched sample
index, since the two offline-solved paths have different sample counts: 540
vs 450) and at MATCHED joint configuration where available.

Important limitation stated up front: these two schedules come from
INDEPENDENTLY time-parameterized offline solves (contact plan: 540 samples,
max insertion 96.1mm; no-contact plan: 450 samples, max insertion 85.1mm) of
a reference path that is nearly but not exactly identical (des[0] identical,
des[-1] differs by ~0.15mm, and each model's own inverse-configuration solve
produces its own joint trajectory to track that reference under its own
plant model). So "matched insertion depth" below means matched on the
INSERTION column value, not matched on the full 7D joint configuration --
the six joint angles at a given insertion depth are NOT guaranteed identical
between the two schedules, because each was solved independently against a
different plant model. This is disclosed, not silently assumed away.
"""
import numpy as np

CONTACT_PATH = "/home/jack/Proper-Research/plans/vessel_NEW_2026-11-24_contact_checkpointed_trunc540"
NOCONTACT_PATH = "/home/jack/Proper-Research/plans/vessel_NEW_2026-11-24_nocontact_checkpointed_trunc_matched103"

jc = np.load(f"{CONTACT_PATH}/jacobian_schedule_contact.npy")       # (540,3,7)
jnc = np.load(f"{NOCONTACT_PATH}/jacobian_schedule_nocontact.npy")  # (450,3,7)
sc = np.load(f"{CONTACT_PATH}/time_parameterized_configuration_path/time_parameterized_configuration_path.npz")["state"]
snc = np.load(f"{NOCONTACT_PATH}/time_parameterized_configuration_path/time_parameterized_configuration_path.npz")["state"]
ins_c = sc[:, 6] * 1000.0   # mm
ins_nc = snc[:, 6] * 1000.0

qc = sc[:, :6]
qnc = snc[:, :6]

# column scaling, same convention as INV-7's normalized DLS (su_joint=0.05
# rad/s per unit, su_insertion=0.005 m/s per unit -- see
# inverse_jacobian_7dof_delay_aware.py's _su()/_lambda_u() derivation).
SU = np.array([0.05] * 6 + [0.005])

def nearest_idx(ins_array, target_mm):
    return int(np.argmin(np.abs(ins_array - target_mm)))

TARGETS_MM = [30, 45, 55, 65, 75, 85]
print(f"{'ins_mm':>8} {'idx_c':>6} {'idx_nc':>7} {'|q_c-q_nc| (deg, max joint)':>28} "
      f"{'raw_relF':>10} {'scaled_relF':>12} {'ins_col_relF':>13}")
rows = []
for target in TARGETS_MM:
    ic = nearest_idx(ins_c, target)
    inc = nearest_idx(ins_nc, target)
    actual_ins_c = ins_c[ic]
    actual_ins_nc = ins_nc[inc]
    if abs(actual_ins_c - target) > 3 or abs(actual_ins_nc - target) > 3:
        continue  # skip targets not actually reached closely by both paths
    Jc = jc[ic]
    Jnc = jnc[inc]
    q_diff_deg = np.degrees(np.max(np.abs(qc[ic] - qnc[inc])))

    raw_diff = np.linalg.norm(Jc - Jnc)
    raw_norm = max(np.linalg.norm(Jc), np.linalg.norm(Jnc), 1e-12)
    raw_relF = raw_diff / raw_norm

    Jc_s = Jc * SU[None, :]
    Jnc_s = Jnc * SU[None, :]
    scaled_diff = np.linalg.norm(Jc_s - Jnc_s)
    scaled_norm = max(np.linalg.norm(Jc_s), np.linalg.norm(Jnc_s), 1e-12)
    scaled_relF = scaled_diff / scaled_norm

    # insertion column only (column index 6), raw units (m/s)
    col_c = Jc[:, 6]
    col_nc = Jnc[:, 6]
    ins_col_diff = np.linalg.norm(col_c - col_nc)
    ins_col_norm = max(np.linalg.norm(col_c), np.linalg.norm(col_nc), 1e-12)
    ins_col_relF = ins_col_diff / ins_col_norm

    print(f"{target:>8} {ic:>6} {inc:>7} {q_diff_deg:>28.2f} {raw_relF:>10.3f} {scaled_relF:>12.3f} {ins_col_relF:>13.3f}")
    rows.append(dict(target_mm=target, idx_contact=ic, idx_nocontact=inc,
                      actual_ins_contact_mm=round(float(actual_ins_c), 2),
                      actual_ins_nocontact_mm=round(float(actual_ins_nc), 2),
                      max_joint_angle_diff_deg=round(float(q_diff_deg), 3),
                      raw_relF=round(float(raw_relF), 4),
                      scaled_relF=round(float(scaled_relF), 4),
                      insertion_column_relF=round(float(ins_col_relF), 4)))

import csv
with open("/home/jack/Proper-Research/.claude/worktrees/contact-mechanism-analysis/scratch_report/audit/csv/section5_jacobian_diff_metric.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
print("\nwrote section5_jacobian_diff_metric.csv")
