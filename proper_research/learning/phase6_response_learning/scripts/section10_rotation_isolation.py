"""Phase 6, Section 10 -- rotation-isolation experiment (preferred next
experiment per direct correction, in place of immediately widening every
dimension of the dataset).

Hold insertion fixed (47.5mm, same regime as the rest of Phase 6). At
several FIXED magnet positions (reused from existing Section 3 base
configs, so position itself is drawn from an already-justified, in-band
sample -- not invented here), vary the dipole orientation ONLY through
controlled, valid rotations (scipy Rotation composition, preserving the
fixed 500 A.m^2 dipole magnitude, never touching unit-vector components
directly) and measure the tip response.

Same compact architecture as the rest of Phase 6 (_MLP/Normalizer,
7-dim input, 3-dim absolute tip output), trained on orientation variation
at 5 "familiar" positions, with three held-out evaluation groups kept
strictly separate so each of the three distinct failure modes listed in
the correction can be read off independently:
  (a) training-set fit itself       -> failure to fit rotational response locally
  (b) held-out orientation, familiar position (interpolation)
  (c) held-out position entirely (transfer)

All predictions are compared as full displacement VECTORS against the
nonlinear plant's own true displacement, relative to each position's own
reference (unrotated) orientation -- never as raw cross-unit sensitivities.

Budget: 6 positions x (1 reference + 20 rotated orientations) = 126 new
nonlinear solves. Counted into the project's running total (now 741 + 126
= 867) per the corrected accounting in SECTION3_PAIRED_DATASET.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as ScipyRot

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import _MLP, Normalizer
from proper_research.learning.phase6_response_learning.scripts.section3_generate_paired_dataset import (
    magnet_pose_base, solve_custom_magnet_pose_base,
)

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
L_FIXED_M = 0.0475
N_POSITIONS = 6
N_ORIENTATIONS_PER_POSITION = 20
ROT_MAG_DEG_MIN, ROT_MAG_DEG_MAX = 2.0, 20.0
N_TRAIN_ORIENT, N_VAL_ORIENT, N_INTERP_TEST_ORIENT = 14, 3, 3
HIDDEN_DIM = 64
SEEDS = [0, 1, 2]
RNG_SEED = 0


def featurize(magnet_pos_mm, dipole_dir, insertion_mm):
    return np.concatenate([magnet_pos_mm, dipole_dir, [insertion_mm]])


def generate_dataset(plant, base_configs, position_ids):
    rng = np.random.default_rng(RNG_SEED)
    records = []  # each: position_id, orientation_idx (0 = reference), magnet_pos_mm, dipole_dir, tip_mm
    base_by_id = {b["base_config_id"]: b for b in base_configs}
    n_solves = 0
    for pos_id in position_ids:
        b = base_by_id[pos_id]
        q = np.asarray(b["q_rad"])
        state7 = np.concatenate([q, [L_FIXED_M]])
        magnet_pos_base, dipole_dir_base, p7 = magnet_pose_base(plant, state7)
        rotvec_ref = p7[3:6]

        # reference (unrotated) solve
        ref_out = solve_custom_magnet_pose_base(plant, magnet_pos_base, rotvec_ref, L_FIXED_M)
        n_solves += 1
        records.append({
            "position_id": int(pos_id), "orientation_idx": 0,
            "magnet_position_base_m": magnet_pos_base.tolist(),
            "dipole_direction_base": ref_out["dipole_dir_base"].tolist(),
            "tip_position_base_m": ref_out["tip_base_m"].tolist(),
            "is_reference": True,
        })

        R_ref = ScipyRot.from_rotvec(rotvec_ref)
        for k in range(1, N_ORIENTATIONS_PER_POSITION + 1):
            axis = rng.normal(size=3)
            axis = axis / np.linalg.norm(axis)
            mag_deg = rng.uniform(ROT_MAG_DEG_MIN, ROT_MAG_DEG_MAX)
            small_rot = ScipyRot.from_rotvec(np.deg2rad(mag_deg) * axis)
            new_rotvec = (small_rot * R_ref).as_rotvec()
            out = solve_custom_magnet_pose_base(plant, magnet_pos_base, new_rotvec, L_FIXED_M)
            n_solves += 1
            records.append({
                "position_id": int(pos_id), "orientation_idx": k,
                "magnet_position_base_m": magnet_pos_base.tolist(),
                "dipole_direction_base": out["dipole_dir_base"].tolist(),
                "tip_position_base_m": out["tip_base_m"].tolist(),
                "is_reference": False,
                "rotation_mag_deg": float(mag_deg),
            })
    return records, n_solves


def build_splits(records, train_positions, transfer_position):
    by_pos = {}
    for r in records:
        by_pos.setdefault(r["position_id"], []).append(r)

    train, val, interp_test, transfer_test = [], [], [], []
    rng = np.random.default_rng(RNG_SEED + 1)
    for pos_id in train_positions:
        recs = by_pos[pos_id]
        ref = [r for r in recs if r["is_reference"]][0]
        rotated = [r for r in recs if not r["is_reference"]]
        idx = rng.permutation(len(rotated))
        train += [ref] + [rotated[i] for i in idx[:N_TRAIN_ORIENT]]
        val += [rotated[i] for i in idx[N_TRAIN_ORIENT:N_TRAIN_ORIENT + N_VAL_ORIENT]]
        interp_test += [rotated[i] for i in idx[N_TRAIN_ORIENT + N_VAL_ORIENT:
                                                 N_TRAIN_ORIENT + N_VAL_ORIENT + N_INTERP_TEST_ORIENT]]
    transfer_test = by_pos[transfer_position]
    return train, val, interp_test, transfer_test


def to_xy(recs):
    X = np.array([featurize(np.asarray(r["magnet_position_base_m"]) * 1000.0,
                             np.asarray(r["dipole_direction_base"]),
                             L_FIXED_M * 1000.0) for r in recs])
    Y = np.array([np.asarray(r["tip_position_base_m"]) * 1000.0 for r in recs])
    return X, Y


def train_one(seed, X_train, Y_train, X_val, Y_val):
    torch.manual_seed(seed)
    in_norm = Normalizer.fit(X_train)
    out_norm = Normalizer.fit(Y_train)
    net = _MLP(X_train.shape[1], HIDDEN_DIM, Y_train.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.as_tensor(in_norm.transform(X_train), dtype=torch.float32)
    Yt = torch.as_tensor(out_norm.transform(Y_train), dtype=torch.float32)
    Xv = torch.as_tensor(in_norm.transform(X_val), dtype=torch.float32)
    Yv_raw = Y_val

    best_val, best_state, patience, max_epochs = float("inf"), None, 300, 3000
    bad = 0
    for epoch in range(max_epochs):
        net.train()
        opt.zero_grad()
        pred = net(Xt)
        loss = torch.mean((pred - Yt) ** 2)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            pred_v = net(Xv).numpy() * out_norm.std + out_norm.mean
        val_mae = float(np.linalg.norm(pred_v - Yv_raw, axis=1).mean())
        if val_mae < best_val - 1e-9:
            best_val, best_state, bad = val_mae, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad > patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X_raw):
        with torch.no_grad():
            Xn = torch.as_tensor(in_norm.transform(X_raw), dtype=torch.float32)
            pred_n = net(Xn).numpy()
        return pred_n * out_norm.std + out_norm.mean
    return predict, best_val, epoch


def eval_group(predict_fn, recs, ref_tip_mm):
    X, Y_true = to_xy(recs)
    pred = predict_fn(X)
    true_disp = Y_true - ref_tip_mm
    pred_disp = pred - ref_tip_mm  # anchored at the SAME true reference tip for both (fair: isolates orientation-response error, not absolute-position error)
    vec_err = np.linalg.norm(pred_disp - true_disp, axis=1)
    true_mag = np.linalg.norm(true_disp, axis=1)
    pred_mag = np.linalg.norm(pred_disp, axis=1)
    meaningful = true_mag > 0.05
    cos = np.full(len(recs), np.nan)
    nz = meaningful & (pred_mag > 1e-9)
    cos[nz] = np.sum(pred_disp[nz] * true_disp[nz], axis=1) / (pred_mag[nz] * true_mag[nz])
    return {
        "n": len(recs),
        "vector_disp_err_mm_mean": float(vec_err.mean()),
        "vector_disp_err_mm_median": float(np.median(vec_err)),
        "direction_cosine_mean": float(np.nanmean(cos[meaningful])) if meaningful.sum() else None,
        "wrong_direction_frequency": float(np.mean(cos[meaningful] < 0)) if meaningful.sum() else None,
    }


def main():
    t0 = time.time()
    plant = NonlinearFreeSpacePlant()
    base_configs = json.load(open(OUT_DIR / "section3_base_configs.json"))

    # 6 positions spanning the standoff band, reused from existing justified Section 3 base configs.
    # Base config 37 is deliberately excluded: SECTION8_OUTLIER_INVESTIGATION.md confirmed it sits
    # adjacent to a genuine equilibrium bifurcation (also visible here under pure rotation alone --
    # a first pass including it showed displacement up to 58.7mm at this position vs. 1.6-6.9mm
    # mean at every other position, a different phenomenon from ordinary fitting difficulty, so it
    # would confound this experiment's three-way failure-mode read rather than inform it).
    base_configs_sorted = sorted(base_configs, key=lambda b: b["standoff_mm"])
    ids_sorted = [b["base_config_id"] for b in base_configs_sorted]
    idx = np.clip(np.linspace(0, len(ids_sorted) - 1, N_POSITIONS).astype(int) + 2, 0, len(ids_sorted) - 1)
    chosen_ids = [ids_sorted[i] for i in idx]
    assert 37 not in chosen_ids, "position 37 (known bifurcation-adjacent) must stay excluded"
    train_positions = chosen_ids[:5]
    transfer_position = chosen_ids[5]
    print(f"positions (standoff-sorted ids): train={train_positions} transfer={transfer_position}")

    records, n_solves = generate_dataset(plant, base_configs, chosen_ids)
    wall_s = time.time() - t0
    print(f"generated {len(records)} records, {n_solves} solves, {wall_s:.1f}s")

    train, val, interp_test, transfer_test = build_splits(records, train_positions, transfer_position)
    print(f"train={len(train)} val={len(val)} interp_test={len(interp_test)} transfer_test={len(transfer_test)}")

    X_train, Y_train = to_xy(train)
    X_val, Y_val = to_xy(val)

    ref_tip_by_pos = {}
    for pos_id in chosen_ids:
        ref = [r for r in records if r["position_id"] == pos_id and r["is_reference"]][0]
        ref_tip_by_pos[pos_id] = np.asarray(ref["tip_position_base_m"]) * 1000.0

    def ref_tips_for(recs):
        return np.array([ref_tip_by_pos[r["position_id"]] for r in recs])

    results = {"meta": {"n_solves": n_solves, "wall_s": wall_s,
                        "train_positions": train_positions, "transfer_position": int(transfer_position)},
               "per_seed": []}

    for seed in SEEDS:
        predict_fn, best_val, epochs = train_one(seed, X_train, Y_train, X_val, Y_val)
        train_eval = eval_group(predict_fn, train, ref_tips_for(train))
        interp_eval = eval_group(predict_fn, interp_test, ref_tips_for(interp_test))
        transfer_eval = eval_group(predict_fn, transfer_test, ref_tips_for(transfer_test))
        results["per_seed"].append({
            "seed": seed, "epochs": epochs, "best_val_mae_mm": best_val,
            "train_fit": train_eval, "interpolation_test": interp_eval, "transfer_test": transfer_eval,
        })
        print(f"seed={seed} epochs={epochs} train_fit_vec_err={train_eval['vector_disp_err_mm_mean']:.4f} "
              f"interp_vec_err={interp_eval['vector_disp_err_mm_mean']:.4f} cos={interp_eval['direction_cosine_mean']} "
              f"transfer_vec_err={transfer_eval['vector_disp_err_mm_mean']:.4f} cos={transfer_eval['direction_cosine_mean']}")

    with open(OUT_DIR / "section10_rotation_isolation.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved section10_rotation_isolation.json")


if __name__ == "__main__":
    main()
