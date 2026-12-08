"""Staged configuration-coverage study (2026-12-07, fifth directive).
Fixed architectures (geometry-blind, direct full-geometry, residual) --
NO architecture changes here. Tests whether adding more DISTINCT (q,L)
TRAINING CONFIGURATIONS (not more geometries) improves accuracy, with
leakage-resistant, axis-separated evaluation:

  - configuration generalization: TRAIN geometries (seen) x HELDOUT
    configs (never trained on, any stage)
  - geometry generalization:      TEST geometries (unseen, EXPLORATORY
    per item 6 -- already inspected in aggregate in prior phases) x
    whatever configs that stage trained on
  - combination:                  2 FRESH geometries (never touched by
    anything before this study) x HELDOUT configs -- the one
    genuinely-fresh confirmatory check in this whole project
  - fresh-geometry-alone:         2 FRESH geometries x the ORIGINAL
    28-config pool (isolates geometry generalization alone on a
    genuinely fresh geometry, for comparison against "test geometries,"
    which were touched by earlier model-selection decisions)

Metrics, per stage/architecture/seed: aggregate Jacobian error (as
before), actuator-scaled displacement accuracy (IDENTICAL perturbations
across every model, drawn once), and full actuator-scaled cross-vessel
JACOBIAN-DIFFERENCE accuracy (replacing the earlier norm-only check) --
plus a directional (cosine-similarity) comparison of the DISPLACEMENT a
Jacobian difference implies under a shared actuator step. Geometry-
blind's cross-vessel difference prediction is EXACTLY zero by
construction (its prediction depends only on (q, L), which are IDENTICAL
across vessels at a matched config) -- so it is reported as, and IS, the
"zero geometry-change" baseline for this specific metric, not a separate
model.

Predefined stages: 0 (28 configs/geometry, reuses EXISTING checkpoints,
no retraining), 1 (52 configs/geometry), 2 (100 configs/geometry). Both
new stages are executed and reported regardless of whether they help --
this script does not stop early on a discouraging trend, nor continue
past stage 2 chasing a better number.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.baselines import frobenius_errors_by_column_group, wrong_direction_fraction
from proper_research.learning.feature_schema import scale_jacobian
from proper_research.learning.geometry_jacobian_model import GeometryJacobianModel
from proper_research.learning.jacobian_model import MLPJacobianModel, train
from proper_research.learning.sampling_mpc import MPCEnvelopeSamplingConfig, sample_expanded_envelope
from proper_research.learning.scripts.generate_full_geometry_contact_dataset import _write_lumen_and_build_context
from proper_research.learning.scripts.geometry_campaign_configs import build_interpolation_domain_configs
from proper_research.learning.scripts.residual_geometry_jacobian_study import (
    train_residual, zero_init_last_layer,
)
from proper_research.learning.scripts.train_and_compare_full_geometry_study import GeometryResources, build_feature_matrices
from proper_research.rig_calibration import BEAM_BASE_XYZ_M

REAL_LUMEN_FILE = "vessel_lumen_robot_frame_NEW_2026-11-24.json"
NEW_CONFIG_SEED = 100
N_NEW_CONFIG_DRAWS = 80
N_HELDOUT = 24
N_STAGE1 = 24
N_STAGE2 = 24
ORIGINAL_CONFIG_SEED = 0
ORIGINAL_N_SHARED_CONFIGS = 30
N_PAIR_SAMPLES_PER_CONFIG = 10
N_CROSS_VESSEL_DELTA_U = 5


def _tags_of(trajectory_id) -> np.ndarray:
    return np.array([str(t).split("__", 1)[0] for t in trajectory_id])


def _suffix_of(trajectory_id) -> np.ndarray:
    return np.array([str(t).split("__", 1)[1] for t in trajectory_id])


def recover_config_split(insertion_max_m: float) -> dict:
    """Deterministically reproduces the exact (q, L) split used at
    generation time (verified: identical accepted counts both times),
    returning the trajectory_id SUFFIXES for heldout/stage1/stage2."""
    geoms = build_interpolation_domain_configs()
    ref_cfg, ref_tag = geoms[0]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pack, _ = _write_lumen_and_build_context(ref_cfg, f"{ref_tag}__ref", Path(td), insertion_max_m)
        exclusion_point_r = BEAM_BASE_XYZ_M.copy()
        new_cfg = MPCEnvelopeSamplingConfig(seed=NEW_CONFIG_SEED, n_expanded_samples=N_NEW_CONFIG_DRAWS, insertion_max_m=insertion_max_m)
        new_samples, _ = sample_expanded_envelope(controller_pack=pack, cfg=new_cfg, exclusion_point_r=exclusion_point_r, seed_offset=NEW_CONFIG_SEED)
    n_heldout = min(N_HELDOUT, len(new_samples))
    n_stage1 = min(N_STAGE1, max(0, len(new_samples) - n_heldout))
    n_stage2 = min(N_STAGE2, max(0, len(new_samples) - n_heldout - n_stage1))
    heldout = [s.trajectory_id for s in new_samples[:n_heldout]]
    stage1 = [s.trajectory_id for s in new_samples[n_heldout:n_heldout + n_stage1]]
    stage2 = [s.trajectory_id for s in new_samples[n_heldout + n_stage1:n_heldout + n_stage1 + n_stage2]]
    return {"heldout": heldout, "stage1": stage1, "stage2": stage2}


def load_and_merge_existing_geometry_data(original_npz: Path, new_configs_npz: Path) -> dict:
    """Original 28-config pool + new 72-config pool, same 26 geometries,
    concatenated sample-wise (same layout, confirmed by construction)."""
    d0 = np.load(original_npz, allow_pickle=True)
    d1 = np.load(new_configs_npz, allow_pickle=True)
    assert list(d0["layout_names"]) == list(d1["layout_names"]), "layout mismatch between original and new-config pools"
    merged = {
        "X": np.concatenate([d0["X"], d1["X"]], axis=0),
        "J": np.concatenate([d0["J"], d1["J"]], axis=0),
        "trajectory_id": np.concatenate([d0["trajectory_id"], d1["trajectory_id"]], axis=0),
        "layout_names": d0["layout_names"], "layout_start": d0["layout_start"], "layout_end": d0["layout_end"],
    }
    return merged


def build_stage_feature_matrices(merged_existing: dict, fresh_pooled_path: Path, resources: GeometryResources) -> dict:
    """Builds feature matrices for existing geoms (merged) + fresh geoms, sharing one GeometryResources cache."""
    feats_existing = build_feature_matrices(merged_existing, resources, REAL_LUMEN_FILE)
    d_fresh = np.load(fresh_pooled_path, allow_pickle=True)
    feats_fresh = build_feature_matrices(d_fresh, resources, REAL_LUMEN_FILE)
    return {"existing": feats_existing, "fresh": feats_fresh,
            "existing_suffix": _suffix_of(merged_existing["trajectory_id"]),
            "fresh_suffix": _suffix_of(d_fresh["trajectory_id"])}


def eval_group(J_pred, J_true) -> dict:
    if len(J_true) == 0:
        return {"n": 0, "joint_rel_frobenius_median": None, "insertion_rel_frobenius_median": None, "wrong_direction_fraction": None}
    joint_err, ins_err = frobenius_errors_by_column_group(J_pred, J_true)
    return {"n": int(J_pred.shape[0]), "joint_rel_frobenius_median": float(np.median(joint_err)),
            "insertion_rel_frobenius_median": float(np.median(ins_err)), "wrong_direction_fraction": wrong_direction_fraction(J_pred, J_true)}


def predict_all(models: dict, X_blind, X_full_geom) -> dict:
    """``models`` = {'geometry_blind': MLPJacobianModel, 'geometry_full_direct': GeometryJacobianModel,
    'geometry_residual': (residual_model, blind_model)}."""
    blind = models["geometry_blind"]
    direct = models["geometry_full_direct"]
    residual_model, residual_blind = models["geometry_residual"]
    return {
        "geometry_blind": blind.predict_jacobian(X_blind),
        "geometry_full_direct": direct.predict_jacobian(X_full_geom),
        "geometry_residual": residual_blind.predict_jacobian(X_blind) + residual_model.predict_jacobian(X_full_geom),
    }


def cross_vessel_difference_check(feats_existing, feats_fresh, suffix_existing, suffix_fresh,
                                   config_suffixes: list[str], models: dict, rng: np.random.Generator) -> dict:
    """For each given config suffix, gather every geometry (existing+fresh)
    that has it solved, sample random geometry PAIRS, and compare TRUE vs.
    PREDICTED actuator-scaled Jacobian DIFFERENCES (full matrix, not just
    norms) plus the directional effect of that difference under shared
    random actuator steps (identical steps across every model/pair)."""
    delta_u_dirs = rng.normal(size=(N_CROSS_VESSEL_DELTA_U, 7))
    delta_u_dirs /= np.linalg.norm(delta_u_dirs, axis=1, keepdims=True) + 1e-12
    step_scale = np.array([0.010] * 6 + [0.0002])  # realistic MPC per-step actuator limits
    delta_u_set = delta_u_dirs * step_scale[None, :]

    model_names = list(models.keys())
    per_model_diff_errs = {m: [] for m in model_names}
    per_model_cos = {m: [] for m in model_names}
    n_pairs_used = 0

    for suf in config_suffixes:
        idx_e = np.where(suffix_existing == suf)[0]
        idx_f = np.where(suffix_fresh == suf)[0]
        all_idx = [("existing", i) for i in idx_e] + [("fresh", i) for i in idx_f]
        if len(all_idx) < 2:
            continue
        n_pairs = min(N_PAIR_SAMPLES_PER_CONFIG, len(all_idx) * (len(all_idx) - 1) // 2)
        chosen_pairs = set()
        attempts = 0
        while len(chosen_pairs) < n_pairs and attempts < n_pairs * 10:
            attempts += 1
            a, b = rng.choice(len(all_idx), size=2, replace=False)
            key = tuple(sorted((a, b)))
            chosen_pairs.add(key)
        for a, b in chosen_pairs:
            src_a, ia = all_idx[a]
            src_b, ib = all_idx[b]
            feats_a = feats_existing if src_a == "existing" else feats_fresh
            feats_b = feats_existing if src_b == "existing" else feats_fresh
            J_true_a, J_true_b = feats_a["J"][ia], feats_b["J"][ib]
            dJ_true_scaled = scale_jacobian(J_true_b) - scale_jacobian(J_true_a)
            for m in model_names:
                blind = models["geometry_blind"]
                direct = models["geometry_full_direct"]
                residual_model, residual_blind = models["geometry_residual"]
                if m == "geometry_blind":
                    J_pred_a = blind.predict_jacobian(feats_a["X_blind"][ia:ia + 1])[0]
                    J_pred_b = blind.predict_jacobian(feats_b["X_blind"][ib:ib + 1])[0]
                elif m == "geometry_full_direct":
                    J_pred_a = direct.predict_jacobian(feats_a["X_full_geom"][ia:ia + 1])[0]
                    J_pred_b = direct.predict_jacobian(feats_b["X_full_geom"][ib:ib + 1])[0]
                else:
                    J_pred_a = residual_blind.predict_jacobian(feats_a["X_blind"][ia:ia + 1])[0] + \
                        residual_model.predict_jacobian(feats_a["X_full_geom"][ia:ia + 1])[0]
                    J_pred_b = residual_blind.predict_jacobian(feats_b["X_blind"][ib:ib + 1])[0] + \
                        residual_model.predict_jacobian(feats_b["X_full_geom"][ib:ib + 1])[0]
                dJ_pred_scaled = scale_jacobian(J_pred_b) - scale_jacobian(J_pred_a)
                diff_err = np.linalg.norm((dJ_pred_scaled - dJ_true_scaled)[:, :6]) / max(np.linalg.norm(dJ_true_scaled[:, :6]), 1e-9)
                per_model_diff_errs[m].append(float(diff_err))
                for delta_u in delta_u_set:
                    # Physical units (m), raw (not actuator-scaled) J -- this
                    # is the actual mm-displacement effect of the Jacobian
                    # difference under a real actuator step, deliberately
                    # NOT the non-dimensional scale_jacobian space used for
                    # the Frobenius-ratio metric above.
                    dx_true = (J_true_b - J_true_a) @ delta_u * 1000.0
                    dx_pred = (J_pred_b - J_pred_a) @ delta_u * 1000.0
                    n_true, n_pred = np.linalg.norm(dx_true), np.linalg.norm(dx_pred)
                    if n_true > 1e-9 and n_pred > 1e-9:
                        per_model_cos[m].append(float(np.dot(dx_true, dx_pred) / (n_true * n_pred)))
            n_pairs_used += 1

    report = {"n_configs_used": len(config_suffixes), "n_pairs_used": n_pairs_used}
    for m in model_names:
        errs, coss = per_model_diff_errs[m], per_model_cos[m]
        report[m] = {
            "n_pair_evals": len(errs),
            "jacobian_diff_rel_frobenius_median": float(np.median(errs)) if errs else None,
            "n_directional_evals": len(coss),
            "displacement_direction_cosine_median": float(np.median(coss)) if coss else None,
            "displacement_direction_cosine_mean": float(np.mean(coss)) if coss else None,
        }
    return report


def train_stage(feats, train_mask, val_mask, *, seed: int, n_epochs: int, weight_decay_residual: float):
    X_blind_tr, X_full_tr, J_tr = feats["X_blind"][train_mask], feats["X_full_geom"][train_mask], feats["J"][train_mask]
    X_blind_val, X_full_val, J_val = feats["X_blind"][val_mask], feats["X_full_geom"][val_mask], feats["J"][val_mask]

    blind = MLPJacobianModel(input_dim=X_blind_tr.shape[1], seed=seed)
    J_scaled_tr, J_scaled_val = scale_jacobian(J_tr), scale_jacobian(J_val)
    blind.fit_normalization(X_blind_tr, J_scaled_tr)
    train(blind, X_blind_tr, J_scaled_tr, n_epochs=n_epochs, seed=seed, X_val=X_blind_val, J_scaled_val=J_scaled_val)

    direct = GeometryJacobianModel(cheap_dim=X_blind_tr.shape[1], seed=seed)
    direct.fit_normalization(X_full_tr, J_scaled_tr)
    train(direct, X_full_tr, J_scaled_tr, n_epochs=n_epochs, seed=seed, X_val=X_full_val, J_scaled_val=J_scaled_val)

    residual, _ = train_residual(feats, blind, train_mask, val_mask, weight_decay=weight_decay_residual, n_epochs=n_epochs, seed=seed)
    return {"geometry_blind": blind, "geometry_full_direct": direct, "geometry_residual": (residual, blind)}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-campaign-pooled", type=Path, required=True)
    parser.add_argument("--full-campaign-lumen-dir", type=Path, required=True)
    parser.add_argument("--config-coverage-root", type=Path, required=True)
    parser.add_argument("--split-assignment", type=Path, required=True)
    parser.add_argument("--existing-training-dir", type=Path, required=True)
    parser.add_argument("--existing-residual-dir", type=Path, required=True,
                         help="dir with geometry_residual_seed*.pt from the prior residual study (stage 0 reuse)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--residual-weight-decay", type=float, default=0.01)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(args.split_assignment.read_text())
    config_split = recover_config_split(args.insertion_max_m)
    (args.output_dir / "config_split_recovered.json").write_text(json.dumps(
        {k: len(v) for k, v in config_split.items()}, indent=2))

    resources = GeometryResources(args.config_coverage_root / "lumen_files", args.insertion_max_m)
    merged_existing = load_and_merge_existing_geometry_data(
        args.full_campaign_pooled, args.config_coverage_root / "pooled_existing_geoms_new_configs.npz",
    )
    feats = build_stage_feature_matrices(merged_existing, args.config_coverage_root / "pooled_fresh_geoms.npz", resources)
    feats_e, feats_f = feats["existing"], feats["fresh"]
    suf_e, suf_f = feats["existing_suffix"], feats["fresh_suffix"]

    orig_suffixes = set(s for s in suf_e if s.startswith("expanded_0_"))
    heldout_set, stage1_set, stage2_set = set(config_split["heldout"]), set(config_split["stage1"]), set(config_split["stage2"])
    print(f"[staged_study] configs: orig={len(orig_suffixes)} heldout={len(heldout_set)} stage1={len(stage1_set)} stage2={len(stage2_set)}")

    tags_e = feats_e["tags"]
    train_mask_base = np.isin(tags_e, split["train"])
    val_mask_base = np.isin(tags_e, split["val"])
    test_mask_base = np.isin(tags_e, split["test"])
    extrap_mask_base = np.isin(tags_e, split["extrapolation"])

    stage_configs = {
        0: orig_suffixes,
        1: orig_suffixes | stage1_set,
        2: orig_suffixes | stage1_set | stage2_set,
    }

    report: dict = {"stages": {}}
    rng_pairs = np.random.default_rng(999)  # SHARED across every stage/model -- identical pairs/perturbations throughout

    for stage, cfg_set in stage_configs.items():
        print(f"[staged_study] === stage {stage}: {len(cfg_set)} trainable configs/geometry ===")
        stage_train_mask = train_mask_base & np.isin(suf_e, list(cfg_set))
        stage_val_mask = val_mask_base & np.isin(suf_e, list(cfg_set))
        stage_report = {"n_train_configs": len(cfg_set), "n_train_samples": int(stage_train_mask.sum()), "seeds": []}

        for seed in args.seeds:
            if stage == 0:
                blind = MLPJacobianModel.load(args.existing_training_dir / f"geometry_blind_seed{seed}.pt")
                direct = GeometryJacobianModel.load(args.existing_training_dir / f"geometry_full_seed{seed}.pt")
                residual_model = GeometryJacobianModel.load(args.existing_residual_dir / f"geometry_residual_seed{seed}.pt")
                models = {"geometry_blind": blind, "geometry_full_direct": direct, "geometry_residual": (residual_model, blind)}
            else:
                models = train_stage(feats_e, stage_train_mask, stage_val_mask, seed=seed,
                                      n_epochs=args.n_epochs, weight_decay_residual=args.residual_weight_decay)

            seed_report = {"seed": seed, "groups": {}}
            preds_e = predict_all(models, feats_e["X_blind"], feats_e["X_full_geom"])
            preds_f = predict_all(models, feats_f["X_blind"], feats_f["X_full_geom"])

            group_defs = {
                "geometry_generalization_test_exploratory": test_mask_base & np.isin(suf_e, list(cfg_set)),
                "extrapolation_exploratory": extrap_mask_base & np.isin(suf_e, list(cfg_set)),
                "configuration_generalization_heldout": train_mask_base & np.isin(suf_e, list(heldout_set)),
                "val_selection": val_mask_base & np.isin(suf_e, list(cfg_set)),
            }
            for gname, gmask in group_defs.items():
                seed_report["groups"][gname] = {m: eval_group(preds_e[m][gmask], feats_e["J"][gmask]) for m in preds_e}

            fresh_heldout_mask = np.isin(suf_f, list(heldout_set))
            fresh_orig_mask = np.isin(suf_f, list(orig_suffixes))
            seed_report["groups"]["combination_fresh_x_heldout"] = {
                m: eval_group(preds_f[m][fresh_heldout_mask], feats_f["J"][fresh_heldout_mask]) for m in preds_f
            }
            seed_report["groups"]["fresh_geometry_alone_x_orig_configs"] = {
                m: eval_group(preds_f[m][fresh_orig_mask], feats_f["J"][fresh_orig_mask]) for m in preds_f
            }

            print(f"[staged_study] stage={stage} seed={seed}: "
                  f"config_gen(heldout) joint blind={seed_report['groups']['configuration_generalization_heldout']['geometry_blind']['joint_rel_frobenius_median']} "
                  f"direct={seed_report['groups']['configuration_generalization_heldout']['geometry_full_direct']['joint_rel_frobenius_median']} "
                  f"residual={seed_report['groups']['configuration_generalization_heldout']['geometry_residual']['joint_rel_frobenius_median']}")
            print(f"[staged_study] stage={stage} seed={seed}: "
                  f"combination joint blind={seed_report['groups']['combination_fresh_x_heldout']['geometry_blind']['joint_rel_frobenius_median']} "
                  f"direct={seed_report['groups']['combination_fresh_x_heldout']['geometry_full_direct']['joint_rel_frobenius_median']} "
                  f"residual={seed_report['groups']['combination_fresh_x_heldout']['geometry_residual']['joint_rel_frobenius_median']}")

            if seed == args.seeds[0]:
                cross_vessel = cross_vessel_difference_check(
                    feats_e, feats_f, suf_e, suf_f, sorted(heldout_set), models, rng=np.random.default_rng(999),
                )
                seed_report["cross_vessel_difference_check"] = cross_vessel
                print(f"[staged_study] stage={stage} seed={seed} cross-vessel-diff: {cross_vessel}")

            stage_report["seeds"].append(seed_report)

        report["stages"][str(stage)] = stage_report

    out_path = args.output_dir / "staged_config_coverage_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"[staged_study] DONE -> {out_path}")


if __name__ == "__main__":
    main()
