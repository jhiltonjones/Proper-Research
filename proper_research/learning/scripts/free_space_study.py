"""Free-space magnetic beam equilibrium learning study (2026-12-13 Phase-2
directive). Learns ``(r_src_base, m_src_base, insertion) -> P_beam`` with
contact genuinely disabled throughout (confirmed per-sample via
``diag_contact_mode`` / ``contact_mode`` == "disabled" everywhere this
script reads).

Four architectures (``free_space_model.py``/``beam_shape_model.py``):
  M1  X_minimal -> tip only (3)
  M2  X_minimal -> all 10 nodes (30)
  M3  X_minimal -> RESIDUAL on the straight-beam baseline, all 10 nodes
  M4  X_minimal -> predicted segment strain -> differentiable analytic
      reconstruction (``integrate_pq_from_u_torch``) -> all 10 nodes

Each is trained on TWO input variants:
  "phys"        the 7-dim minimal physical input (works for every sample,
                robot-reachable or direct-sampled -- this is the input
                that makes the whole pool poolable)
  "robot_cheap" the existing 61-dim geometry-blind Tier-A robot-config
                representation (only defined for robot-reachable samples)

Data: the existing robot-IK-derived no-contact pool (mpc_envelope_v1 +
mpc_envelope_NEW4_v1 + dataset_xy_v1, merged, zero new solves) UNIONED
with this phase's new direct-magnet-pose campaign
(``free_space_direct_v1``, see that generator's own docstring for why a
new, bounded, profiled campaign was needed: deliberate attractive/
repulsive and lateral +/- coverage the robot-IK-derived sampling could
not reliably provide). Explicit held-out extrapolation bands (closer
magnet, farther magnet, deeper insertion than any training sample) are
never trained on.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.beam_shape_model import BeamShapeModel, train_beam_shape, zero_init_last_layer
from proper_research.learning.free_space_model import M4StrainModel, train_m4, N_SEGMENTS
from proper_research.learning.free_space_features import (
    load_robot_reachable_pool, build_minimal_input_mm, build_robot_cheap_input,
    build_target_mm, build_true_u_seg, load_direct_records, build_minimal_input_from_direct_records,
    build_true_u_seg_from_direct_records, straight_baseline_mm, build_physics_ablation_features_mm,
)
from proper_research.learning.beam_shape_features import N_NODES
from proper_research.learning.scripts.beam_shape_study import (
    node_errors_mm, tip_errors_mm, segment_lengths_mm, summarize,
    shape_error_relative_to_deformation,
)

ROBOT_REACHABLE_PATHS = [
    "proper_research/learning/runs/mpc_envelope_v1/train.npz",
    "proper_research/learning/runs/mpc_envelope_v1/test.npz",
    "proper_research/learning/runs/mpc_envelope_NEW4_v1/train.npz",
    "proper_research/learning/runs/mpc_envelope_NEW4_v1/test.npz",
    "proper_research/learning/runs/dataset_xy_v1/dataset.npz",
]
DIRECT_MAIN_PATH = "proper_research/learning/runs/free_space_direct_v1/main/pilot_records.json"
DIRECT_EXTRAP_PATHS = {
    "extrap_close": "proper_research/learning/runs/free_space_direct_v1/extrap_close/pilot_records.json",
    "extrap_far": "proper_research/learning/runs/free_space_direct_v1/extrap_far/pilot_records.json",
    "extrap_insertion": "proper_research/learning/runs/free_space_direct_v1/extrap_insertion/pilot_records.json",
}
AXIAL_DIR_BASE = np.array([-1.0, 0.0, 0.0])  # confirmed fixed, see module docstring in free_space_features.py
N_SEEDS = 3
N_EPOCHS = 600


def tangent_angle_errors_deg(P_pred: np.ndarray, P_true: np.ndarray) -> np.ndarray:
    t_pred = P_pred[:, -1, :] - P_pred[:, -2, :]
    t_true = P_true[:, -1, :] - P_true[:, -2, :]
    t_pred = t_pred / (np.linalg.norm(t_pred, axis=1, keepdims=True) + 1e-9)
    t_true = t_true / (np.linalg.norm(t_true, axis=1, keepdims=True) + 1e-9)
    cos = np.clip(np.sum(t_pred * t_true, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def segment_length_errors_mm(P_pred: np.ndarray, P_true: np.ndarray) -> np.ndarray:
    return np.abs(segment_lengths_mm(P_pred) - segment_lengths_mm(P_true))


def split_by_trajectory(trajectory_id: np.ndarray, *, seed: int, fracs=(0.7, 0.15, 0.15)) -> dict:
    uniq = np.unique(trajectory_id)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_train = int(fracs[0] * len(uniq))
    n_val = int(fracs[1] * len(uniq))
    train_ids = set(uniq[perm[:n_train]].tolist())
    val_ids = set(uniq[perm[n_train:n_train + n_val]].tolist())
    test_ids = set(uniq[perm[n_train + n_val:]].tolist())
    mask_train = np.isin(trajectory_id, list(train_ids))
    mask_val = np.isin(trajectory_id, list(val_ids))
    mask_test = np.isin(trajectory_id, list(test_ids))
    return {"train": mask_train, "val": mask_val, "test": mask_test}


def split_by_index(n: int, *, seed: int, fracs=(0.7, 0.15, 0.15)) -> dict:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(fracs[0] * n)
    n_val = int(fracs[1] * n)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    mask_train = np.zeros(n, dtype=bool); mask_train[train_idx] = True
    mask_val = np.zeros(n, dtype=bool); mask_val[val_idx] = True
    mask_test = np.zeros(n, dtype=bool); mask_test[test_idx] = True
    return {"train": mask_train, "val": mask_val, "test": mask_test}


def load_all_data() -> dict:
    robot_pool = load_robot_reachable_pool([Path(p) for p in ROBOT_REACHABLE_PATHS])
    X_phys_robot, ins_robot_mm = build_minimal_input_mm(robot_pool)
    X_robot_cheap = build_robot_cheap_input(robot_pool)
    P_robot_mm = build_target_mm(robot_pool)
    u_seg_robot = build_true_u_seg(robot_pool)
    P_straight_robot_mm = straight_baseline_mm(ins_robot_mm, AXIAL_DIR_BASE)
    traj_robot = robot_pool["trajectory_id"]
    split_robot = split_by_trajectory(traj_robot, seed=0)

    direct_main = load_direct_records([Path(DIRECT_MAIN_PATH)])
    X_phys_direct, ins_direct_mm, P_direct_mm = build_minimal_input_from_direct_records(direct_main)
    P_straight_direct_mm = straight_baseline_mm(ins_direct_mm, AXIAL_DIR_BASE)
    regime_direct = np.array([r["magnetic_regime"] for r in direct_main])
    split_direct = split_by_index(len(direct_main), seed=0)

    extrap = {}
    for name, path in DIRECT_EXTRAP_PATHS.items():
        recs = load_direct_records([Path(path)])
        X_e, ins_e_mm, P_e_mm = build_minimal_input_from_direct_records(recs)
        P_straight_e_mm = straight_baseline_mm(ins_e_mm, AXIAL_DIR_BASE)
        regime_e = np.array([r["magnetic_regime"] for r in recs])
        extrap[name] = {
            "X_phys": X_e, "P_true_mm": P_e_mm, "P_straight_mm": P_straight_e_mm, "regime": regime_e,
            "insertion_mm": ins_e_mm,
        }

    u_seg_scale = float(np.std(u_seg_robot))

    return {
        "u_seg_scale": u_seg_scale,
        "robot": {
            "X_phys": X_phys_robot, "X_robot_cheap": X_robot_cheap, "P_true_mm": P_robot_mm,
            "P_straight_mm": P_straight_robot_mm, "insertion_mm": ins_robot_mm, "split": split_robot,
            "chain_rule_relative_error": robot_pool["chain_rule_relative_error"],
        },
        "direct": {
            "X_phys": X_phys_direct, "P_true_mm": P_direct_mm, "P_straight_mm": P_straight_direct_mm,
            "insertion_mm": ins_direct_mm, "split": split_direct, "regime": regime_direct,
        },
        "extrap": extrap,
    }


# ----------------------------------------------------------------- training

def train_arch(name: str, X_train, y_train_mm, X_val, y_val_mm, *, seed: int, straight_train_mm=None,
                straight_val_mm=None, ins_train_mm=None, ins_val_mm=None, u_seg_scale: float = 0.013) -> tuple:
    if name == "M1":
        model = BeamShapeModel(input_dim=X_train.shape[1], output_dim=3, seed=seed)
        y_t = y_train_mm[:, -1:, :]
        y_v = y_val_mm[:, -1:, :] if y_val_mm is not None else None
        model.fit_normalization(X_train, y_t)
        curve = train_beam_shape(model, X_train, y_t, n_epochs=N_EPOCHS, seed=seed, X_val=X_val,
                                  y_val_mm=y_v, early_stopping=(y_v is not None))
        return model, curve
    if name == "M2":
        model = BeamShapeModel(input_dim=X_train.shape[1], output_dim=N_NODES * 3, seed=seed)
        model.fit_normalization(X_train, y_train_mm)
        curve = train_beam_shape(model, X_train, y_train_mm, n_epochs=N_EPOCHS, seed=seed, X_val=X_val,
                                  y_val_mm=y_val_mm, early_stopping=(y_val_mm is not None))
        return model, curve
    if name == "M3":
        model = BeamShapeModel(input_dim=X_train.shape[1], output_dim=N_NODES * 3, seed=seed)
        target_train = (y_train_mm - straight_train_mm).reshape(len(y_train_mm), -1)
        model.fit_normalization(X_train, target_train, fit_y_mean=False)
        zero_init_last_layer(model)
        target_val = (y_val_mm - straight_val_mm).reshape(len(y_val_mm), -1) if y_val_mm is not None else None
        curve = train_beam_shape(model, X_train, target_train, n_epochs=N_EPOCHS, seed=seed, X_val=X_val,
                                  y_val_mm=target_val, early_stopping=(target_val is not None))
        return model, curve
    if name == "M4":
        model = M4StrainModel(input_dim=X_train.shape[1], seed=seed)
        # Calibrated against the TRUE segment_strain_u_seg's own observed
        # std across the training pool (build_true_u_seg) -- NOT used as a
        # training target or model input, only to scale the network's raw
        # output into the right O(1) regime before the differentiable
        # reconstruction integrates it. An earlier hardcoded guess
        # (u_scale=10.0, confusing this with BeamModelConfig's unrelated
        # *optimizer*-internal u_scale=30.0 constant) was ~770x too large
        # against the true ~0.013 std and produced 24-44mm tip errors;
        # caught via the capacity check before being reported as a finding
        # about the architecture itself.
        model.u_scale = u_seg_scale
        model.x_mean = X_train.mean(axis=0)
        model.x_std = X_train.std(axis=0) + 1e-8
        curve = train_m4(
            model, X_train, y_train_mm, ins_train_mm, n_epochs=N_EPOCHS, seed=seed,
            X_val=X_val, y_shape_val_mm=y_val_mm, L_model_val_mm=ins_val_mm,
            early_stopping=(y_val_mm is not None),
        )
        return model, curve
    raise ValueError(name)


def predict_arch(name: str, model, X, *, straight_mm=None, insertion_mm=None) -> np.ndarray:
    if name == "M1":
        tip = model.predict_correction_mm(X).reshape(-1, 3)
        # M1 has no intermediate nodes -- report as straight baseline + tip-only correction at node 9,
        # nodes 0-8 fall back to the straight baseline (not claimed accurate; only the tip column is evaluated
        # for M1 in the tip-error metric, node-error metrics for M1 are therefore skipped by the caller).
        out = straight_mm.copy()
        out[:, -1, :] = tip
        return out
    if name == "M2":
        return model.predict_correction_mm(X).reshape(-1, N_NODES, 3)
    if name == "M3":
        return model.predict_correction_mm(X).reshape(-1, N_NODES, 3) + straight_mm
    if name == "M4":
        return model.predict_shape_mm(X, insertion_mm)
    raise ValueError(name)


# --------------------------------------------------------------------- main

def evaluate_group(name: str, model, X, P_true_mm, P_straight_mm, insertion_mm, *, regime=None) -> dict:
    P_pred_mm = predict_arch(name, model, X, straight_mm=P_straight_mm, insertion_mm=insertion_mm)
    out = {
        "n": int(len(P_true_mm)),
        "tip_error_mm": summarize(tip_errors_mm(P_pred_mm, P_true_mm)),
        "tangent_angle_deg": summarize(tangent_angle_errors_deg(P_pred_mm, P_true_mm)),
        "segment_length_error_mm": summarize(segment_length_errors_mm(P_pred_mm, P_true_mm)),
        "shape_error_rel_to_deformation": shape_error_relative_to_deformation(P_pred_mm, P_true_mm, P_straight_mm)["summary"],
    }
    if not name == "M1":
        out["node_error_mm"] = summarize(node_errors_mm(P_pred_mm, P_true_mm))
    if regime is not None:
        for r in ("attractive", "repulsive"):
            mask = regime == r
            if mask.sum() > 0:
                out[f"tip_error_mm_{r}"] = summarize(tip_errors_mm(P_pred_mm[mask], P_true_mm[mask]))
    return out


def main() -> None:
    out_dir = Path("proper_research/learning/runs/free_space_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[free_space_study] loading data...")
    data = load_all_data()
    robot, direct, extrap = data["robot"], data["direct"], data["extrap"]

    u_seg_scale = data["u_seg_scale"]
    print(f"[free_space_study] M4 u_scale calibrated from true segment_strain_u_seg std: {u_seg_scale:.5f}")

    sm_r, sm_d = robot["split"], direct["split"]
    X_phys_train = np.concatenate([robot["X_phys"][sm_r["train"]], direct["X_phys"][sm_d["train"]]], axis=0)
    y_train = np.concatenate([robot["P_true_mm"][sm_r["train"]], direct["P_true_mm"][sm_d["train"]]], axis=0)
    straight_train = np.concatenate([robot["P_straight_mm"][sm_r["train"]], direct["P_straight_mm"][sm_d["train"]]], axis=0)
    ins_train = np.concatenate([robot["insertion_mm"][sm_r["train"]], direct["insertion_mm"][sm_d["train"]]], axis=0)

    X_phys_val = np.concatenate([robot["X_phys"][sm_r["val"]], direct["X_phys"][sm_d["val"]]], axis=0)
    y_val = np.concatenate([robot["P_true_mm"][sm_r["val"]], direct["P_true_mm"][sm_d["val"]]], axis=0)
    straight_val = np.concatenate([robot["P_straight_mm"][sm_r["val"]], direct["P_straight_mm"][sm_d["val"]]], axis=0)
    ins_val = np.concatenate([robot["insertion_mm"][sm_r["val"]], direct["insertion_mm"][sm_d["val"]]], axis=0)

    print(f"[free_space_study] pooled phys train={len(X_phys_train)} val={len(X_phys_val)} "
          f"(robot_train={sm_r['train'].sum()} direct_train={sm_d['train'].sum()})")

    X_robot_train = robot["X_robot_cheap"][sm_r["train"]]
    y_robot_train = robot["P_true_mm"][sm_r["train"]]
    straight_robot_train = robot["P_straight_mm"][sm_r["train"]]
    ins_robot_train = robot["insertion_mm"][sm_r["train"]]
    X_robot_val = robot["X_robot_cheap"][sm_r["val"]]
    y_robot_val = robot["P_true_mm"][sm_r["val"]]
    straight_robot_val = robot["P_straight_mm"][sm_r["val"]]
    ins_robot_val = robot["insertion_mm"][sm_r["val"]]

    archs = ["M1", "M2", "M3", "M4"]
    report = {"per_model_seed_groups": {}, "capacity_check": {}}

    # ---- capacity check: small fixed subset, both input variants, arch M2 (representative) ----
    print("[free_space_study] capacity check...")
    cap_idx = np.random.default_rng(0).choice(len(X_phys_train), size=min(100, len(X_phys_train)), replace=False)
    for variant, Xc, yc, sc, ic in [
        ("phys", X_phys_train[cap_idx], y_train[cap_idx], straight_train[cap_idx], ins_train[cap_idx]),
    ]:
        for arch in archs:
            model, curve = train_arch(arch, Xc, yc, None, None, seed=0, straight_train_mm=sc, ins_train_mm=ic,
                                        u_seg_scale=u_seg_scale)
            pred = predict_arch(arch, model, Xc, straight_mm=sc, insertion_mm=ic)
            err = tip_errors_mm(pred, yc)
            report["capacity_check"][f"{arch}_{variant}"] = summarize(err)
            print(f"  {arch}_{variant}: tip_error_median={np.median(err):.3f}mm")

    # ---- main comparison ----
    for variant in ("phys", "robot_cheap"):
        if variant == "phys":
            Xtr, ytr, str_tr, ins_tr = X_phys_train, y_train, straight_train, ins_train
            Xv, yv, str_v, ins_v = X_phys_val, y_val, straight_val, ins_val
        else:
            Xtr, ytr, str_tr, ins_tr = X_robot_train, y_robot_train, straight_robot_train, ins_robot_train
            Xv, yv, str_v, ins_v = X_robot_val, y_robot_val, straight_robot_val, ins_robot_val

        for arch in archs:
            key = f"{arch}_{variant}"
            report["per_model_seed_groups"][key] = []
            for seed in range(N_SEEDS):
                t0 = time.time()
                model, curve = train_arch(
                    arch, Xtr, ytr, Xv, yv, seed=seed,
                    straight_train_mm=str_tr, straight_val_mm=str_v, ins_train_mm=ins_tr, ins_val_mm=ins_v,
                    u_seg_scale=u_seg_scale,
                )
                train_time = time.time() - t0
                groups = {}
                if variant == "phys":
                    groups["robot_reachable_test"] = evaluate_group(
                        arch, model, robot["X_phys"][sm_r["test"]], robot["P_true_mm"][sm_r["test"]],
                        robot["P_straight_mm"][sm_r["test"]], robot["insertion_mm"][sm_r["test"]],
                    )
                    groups["direct_main_test"] = evaluate_group(
                        arch, model, direct["X_phys"][sm_d["test"]], direct["P_true_mm"][sm_d["test"]],
                        direct["P_straight_mm"][sm_d["test"]], direct["insertion_mm"][sm_d["test"]],
                        regime=direct["regime"][sm_d["test"]],
                    )
                    for ename, edata in extrap.items():
                        groups[ename] = evaluate_group(
                            arch, model, edata["X_phys"], edata["P_true_mm"], edata["P_straight_mm"],
                            edata["insertion_mm"], regime=edata["regime"],
                        )
                else:
                    groups["robot_reachable_test"] = evaluate_group(
                        arch, model, robot["X_robot_cheap"][sm_r["test"]], robot["P_true_mm"][sm_r["test"]],
                        robot["P_straight_mm"][sm_r["test"]], robot["insertion_mm"][sm_r["test"]],
                    )
                report["per_model_seed_groups"][key].append({"seed": seed, "train_time_s": train_time, "groups": groups})
                print(f"[free_space_study] {key} seed={seed} done in {train_time:.1f}s "
                      f"robot_test_tip_median={groups['robot_reachable_test']['tip_error_mm']['median']:.3f}mm")
                if arch in ("M2", "M3") and variant == "phys" and seed == 0:
                    ckpt_path = out_dir / f"{key}_seed{seed}.pt"
                    model.save(ckpt_path)
                if arch == "M4" and variant == "phys" and seed == 0:
                    model.save(out_dir / f"{key}_seed{seed}.pt")

    # ---- latency benchmark ----
    print("[free_space_study] latency benchmark...")
    latency = {}
    Xb = X_phys_train[:100]
    strb = straight_train[:100]
    insb = ins_train[:100]
    for arch in archs:
        model, _ = train_arch(arch, X_phys_train[:50], y_train[:50], None, None, seed=0,
                                straight_train_mm=straight_train[:50], ins_train_mm=ins_train[:50],
                                u_seg_scale=u_seg_scale)
        t0 = time.time()
        for _ in range(10):
            predict_arch(arch, model, Xb, straight_mm=strb, insertion_mm=insb)
        dt = (time.time() - t0) / 10 / len(Xb)
        latency[arch] = dt * 1000.0

    report["latency_ms_per_sample"] = latency
    print("[free_space_study] latency (ms/sample):", latency)

    # ---- step 6: physics-derived feature ablation, M2 only (bounded, controlled) ----
    print("[free_space_study] physics-feature ablation (M2 only)...")
    X_ext_train = np.concatenate(
        [X_phys_train, build_physics_ablation_features_mm(X_phys_train, AXIAL_DIR_BASE)], axis=1
    )
    X_ext_val = np.concatenate(
        [X_phys_val, build_physics_ablation_features_mm(X_phys_val, AXIAL_DIR_BASE)], axis=1
    )
    report["physics_ablation"] = {"M2_phys_ext": []}
    for seed in range(N_SEEDS):
        model, curve = train_arch("M2", X_ext_train, y_train, X_ext_val, y_val, seed=seed,
                                   straight_train_mm=straight_train, straight_val_mm=straight_val,
                                   ins_train_mm=ins_train, ins_val_mm=ins_val)
        X_ext_robot_test = np.concatenate(
            [robot["X_phys"][sm_r["test"]], build_physics_ablation_features_mm(robot["X_phys"][sm_r["test"]], AXIAL_DIR_BASE)], axis=1
        )
        X_ext_direct_test = np.concatenate(
            [direct["X_phys"][sm_d["test"]], build_physics_ablation_features_mm(direct["X_phys"][sm_d["test"]], AXIAL_DIR_BASE)], axis=1
        )
        groups = {
            "robot_reachable_test": evaluate_group(
                "M2", model, X_ext_robot_test, robot["P_true_mm"][sm_r["test"]],
                robot["P_straight_mm"][sm_r["test"]], robot["insertion_mm"][sm_r["test"]],
            ),
            "direct_main_test": evaluate_group(
                "M2", model, X_ext_direct_test, direct["P_true_mm"][sm_d["test"]],
                direct["P_straight_mm"][sm_d["test"]], direct["insertion_mm"][sm_d["test"]],
                regime=direct["regime"][sm_d["test"]],
            ),
        }
        for ename, edata in extrap.items():
            X_ext_e = np.concatenate([edata["X_phys"], build_physics_ablation_features_mm(edata["X_phys"], AXIAL_DIR_BASE)], axis=1)
            groups[ename] = evaluate_group("M2", model, X_ext_e, edata["P_true_mm"], edata["P_straight_mm"],
                                            edata["insertion_mm"], regime=edata["regime"])
        report["physics_ablation"]["M2_phys_ext"].append({"seed": seed, "groups": groups})
        print(f"  M2_phys_ext seed={seed}: robot_test_tip_median="
              f"{groups['robot_reachable_test']['tip_error_mm']['median']:.3f}mm "
              f"(vs M2_phys's own number in per_model_seed_groups for comparison)")

    (out_dir / "free_space_study_report.json").write_text(json.dumps(report, indent=2))
    print(f"[free_space_study] DONE -> {out_dir / 'free_space_study_report.json'}")


if __name__ == "__main__":
    main()
