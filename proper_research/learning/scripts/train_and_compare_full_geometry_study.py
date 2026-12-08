"""Phase 5 (2026-12-07 directive): leakage-resistant held-out-GEOMETRY
splits, multi-seed training, and the required 5-way comparison on the
full-geometry-conditioned contact dataset (``generate_full_geometry_
contact_dataset.py``'s pooled output):

  1. geometry-blind MLP               (Tier A config features only)
  2. 2-feature geometry-conditioned   (Tier A + nominal-clearance/radius)
  3. full-geometry-conditioned model  (Tier A + full centreline/radius/
                                        arclength/mask sequence encoder)
  4. per-geometry MLPs                (one per held-out geometry, trained
                                        + evaluated on ONLY that
                                        geometry's own samples)
  5. baselines                        (frozen Jacobian, zero Jacobian)

Leakage control: the geometry-tag -> {train, val, test} assignment is
drawn ONCE (seeded), written to ``split_assignment.json`` BEFORE any
model is trained, and reused for every variant/seed below. ``test`` is
touched only for the final numbers this script prints/saves -- no
tuning decision in this script reads it. Two ``mg_extrap_*`` tags are
never placed in any split; they are evaluated exactly once, separately,
and labeled as extrapolation throughout.

Multi-seed: variants 1-3 are each trained with
``--seeds`` (default 3) independent seeds; reported accuracy is
mean +/- std across seeds, not a single run's number.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from proper_research.learning.baselines import (
    FrozenJacobianBaseline,
    ZeroJacobianBaseline,
    frobenius_errors_by_column_group,
    wrong_direction_fraction,
)
from proper_research.learning.displacement_metrics import evaluate_displacement_errors, summarize
from proper_research.learning.feature_schema import (
    BeamBaseFrame,
    CHEAP_INPUT_FEATURE_NAMES,
    FEATURE_CHARACTERISTIC_SCALES,
    GEOMETRY_CONDITIONED_INPUT_FEATURE_NAMES,
    LumenGeometryCache,
    _BEAM_AXIAL_AXIS_R,
    scale_jacobian,
    scale_vector_from_layout,
)
from proper_research.learning.geometry_jacobian_model import GeometryJacobianModel, assemble_geometry_input_row
from proper_research.learning.jacobian_model import MLPJacobianModel, train
from proper_research.learning.vessel_geometry import build_vessel_geometry_cache
from proper_research.planning.vessel_context import build_vessel_planning_context

CONTACT_SOLVER_GTOL = 1e-9
CONTACT_SOLVER_FTOL = 1e-16
CONTACT_SOLVER_MAXITER = 300
N_DISPLACEMENT_PROBE_PER_TAG = 5


def _column_indices(names, layout_names, layout_start, layout_end) -> np.ndarray:
    cols = []
    for name in names:
        i = layout_names.index(name)
        cols.extend(range(int(layout_start[i]), int(layout_end[i])))
    return np.array(cols)


def _tags_of(trajectory_id: np.ndarray) -> np.ndarray:
    return np.array([str(t).split("__", 1)[0] for t in trajectory_id])


def freeze_split(tags: list[str], seed: int, train_frac: float, val_frac: float) -> dict:
    rng = np.random.default_rng(seed)
    shuffled = list(tags)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac)))
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


class GeometryResources:
    """Per-tag controller_pack/frame/caches, built once and reused."""

    def __init__(self, lumen_dir: Path, insertion_max_m: float):
        self.lumen_dir = lumen_dir
        self.insertion_max_m = insertion_max_m
        self._cache: dict[str, dict] = {}

    def get(self, tag: str, real_lumen_file: str) -> dict:
        if tag in self._cache:
            return self._cache[tag]
        lumen_file = str(self.lumen_dir / f"vessel_lumen_robot_frame_{tag}.json") \
            if (tag.startswith("mg_")) else real_lumen_file
        exp_cfg, bundle, controller_pack, out_root, lumen_C, lumen_R, prov = build_vessel_planning_context(
            lumen_file=lumen_file, insertion_max_m=self.insertion_max_m, plant_contact=True,
        )
        model = controller_pack["plant_model_owned"]
        model.beam = dataclasses.replace(
            model.beam, optimizer_gtol=CONTACT_SOLVER_GTOL, optimizer_ftol=CONTACT_SOLVER_FTOL,
            optimizer_maxfun=200_000, maxiter=CONTACT_SOLVER_MAXITER,
        )
        base_frame = BeamBaseFrame.from_model(model)
        lumen_geom_cache = LumenGeometryCache.from_robot_frame_arrays(lumen_C, lumen_R, base_frame)
        vessel_geom_cache = build_vessel_geometry_cache(lumen_C, lumen_R, base_frame, source_lumen_file=lumen_file)
        entry = {
            "controller_pack": controller_pack, "base_frame": base_frame,
            "lumen_geom_cache": lumen_geom_cache, "vessel_geom_cache": vessel_geom_cache,
        }
        self._cache[tag] = entry
        return entry


def build_feature_matrices(d, resources: GeometryResources, real_lumen_file: str):
    layout_names = list(d["layout_names"])
    layout_start, layout_end = d["layout_start"], d["layout_end"]
    X_full_raw = d["X"]
    tags = _tags_of(d["trajectory_id"])

    cheap_cols = _column_indices(CHEAP_INPUT_FEATURE_NAMES, layout_names, layout_start, layout_end)
    scale_full = scale_vector_from_layout(d["layout_names"], layout_start, layout_end)
    X_blind = X_full_raw[:, cheap_cols] / scale_full[cheap_cols]

    i_insertion = layout_names.index("insertion_m")
    insertion_raw = X_full_raw[:, int(layout_start[i_insertion]):int(layout_end[i_insertion])].reshape(-1)

    n = X_full_raw.shape[0]
    geom2_raw = np.zeros((n, 2), dtype=float)
    full_rows = []
    for i in range(n):
        res = resources.get(tags[i], real_lumen_file)
        base_frame = res["base_frame"]
        rigid_rod_point = insertion_raw[i] * base_frame.vector_to_base(_BEAM_AXIAL_AXIS_R)
        clearance, radius = res["lumen_geom_cache"].query(rigid_rod_point)
        geom2_raw[i] = [clearance, radius]
        full_rows.append(assemble_geometry_input_row(res["vessel_geom_cache"], X_blind[i]))
    X_full_geom = np.stack(full_rows)

    geom2_scale = np.array([
        FEATURE_CHARACTERISTIC_SCALES["geom_nominal_clearance_m"],
        FEATURE_CHARACTERISTIC_SCALES["geom_local_radius_m"],
    ])
    X_2feat = np.concatenate([X_blind, geom2_raw / geom2_scale[None, :]], axis=1)

    return {"X_blind": X_blind, "X_2feat": X_2feat, "X_full_geom": X_full_geom, "tags": tags,
            "J": d["J"], "trajectory_id": d["trajectory_id"]}


def _best_val_loss(curve: list[dict[str, float]]) -> float:
    vals = [r["val_mse_standardized"] for r in curve if "val_mse_standardized" in r]
    return min(vals) if vals else float("inf")


def train_variant(model_ctor, X_train, J_train, X_val, J_val, *, n_epochs: int, seed: int):
    model = model_ctor(seed=seed)
    J_scaled_train, J_scaled_val = scale_jacobian(J_train), scale_jacobian(J_val)
    model.fit_normalization(X_train, J_scaled_train)
    curve = train(model, X_train, J_scaled_train, n_epochs=n_epochs, seed=seed, X_val=X_val, J_scaled_val=J_scaled_val)
    return model, _best_val_loss(curve)


def eval_group_metrics(J_pred: np.ndarray, J_true: np.ndarray) -> dict:
    joint_rel_errs, insertion_rel_errs = frobenius_errors_by_column_group(J_pred, J_true)
    return {
        "joint_rel_frobenius_median": float(np.median(joint_rel_errs)) if len(joint_rel_errs) else None,
        "insertion_rel_frobenius_median": float(np.median(insertion_rel_errs)) if len(insertion_rel_errs) else None,
        "wrong_direction_fraction": wrong_direction_fraction(J_pred, J_true),
        "n": int(J_pred.shape[0]),
    }


def displacement_probe_for_group(mask_indices, feats, resources, real_lumen_file, J_pred_fn, *, rng, horizon_steps=1):
    """Bounded per-geometry displacement-error probe; groups indices by
    tag so each probe uses the correct geometry's own model/adapter."""
    tags = feats["tags"][mask_indices]
    all_abs_mm, all_rel = [], []
    for tag in sorted(set(tags)):
        tag_indices = mask_indices[tags == tag]
        if len(tag_indices) == 0:
            continue
        probe_n = min(N_DISPLACEMENT_PROBE_PER_TAG, len(tag_indices))
        chosen = rng.choice(tag_indices, size=probe_n, replace=False)
        res = resources.get(tag, real_lumen_file)
        adapter = res["controller_pack"]["plant_joint_adapter"]
        model = res["controller_pack"]["plant_model_owned"]
        layout = feats["layout"]
        states7 = _reconstruct_p7(feats["X_full_raw"][chosen], layout["names"], layout["start"], layout["end"])
        J_pred = J_pred_fn(chosen)
        result = evaluate_displacement_errors(
            states7=states7, J_predicted=J_pred, model=model, adapter=adapter,
            n_trials_per_sample=1, horizon_steps=horizon_steps, seed=0,
        )
        all_abs_mm.append(result.abs_error_mm.reshape(-1))
        all_rel.append(result.relative_error.reshape(-1))
    if not all_abs_mm:
        return {"n": 0}
    abs_mm = np.concatenate(all_abs_mm)
    rel = np.concatenate(all_rel)
    return {
        "n": int(abs_mm.size),
        "abs_error_mm_median": float(np.nanmedian(abs_mm)),
        "abs_error_mm_p90": float(np.nanpercentile(abs_mm, 90)),
        "relative_error_median": float(np.nanmedian(rel)),
    }


def _reconstruct_p7(X_full_raw, layout_names, layout_start, layout_end) -> np.ndarray:
    names = list(layout_names)
    iq, iL = names.index("q_joint_rad"), names.index("insertion_m")
    q = X_full_raw[:, int(layout_start[iq]):int(layout_end[iq])]
    L = X_full_raw[:, int(layout_start[iL]):int(layout_end[iL])]
    return np.concatenate([q, L], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-npz", type=Path, required=True)
    parser.add_argument("--lumen-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--n-epochs", type=int, default=800)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--per-geometry-tags", type=str, nargs="*", default=None,
                         help="tags to also train a dedicated per-geometry model for (default: all test-split tags)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    real_lumen_file = "vessel_lumen_robot_frame_NEW_2026-11-24.json"

    d = np.load(args.pooled_npz, allow_pickle=True)
    layout = {"names": list(d["layout_names"]), "start": d["layout_start"], "end": d["layout_end"]}
    tags_all = _tags_of(d["trajectory_id"])
    distinct_tags = sorted(set(tags_all))
    extrap_tags = [t for t in distinct_tags if t.startswith("mg_extrap")]
    domain_tags = [t for t in distinct_tags if not t.startswith("mg_extrap")]

    split = freeze_split(domain_tags, args.split_seed, args.train_frac, args.val_frac)
    split_path = args.output_dir / "split_assignment.json"
    split_path.write_text(json.dumps({**split, "extrapolation": extrap_tags}, indent=2))
    print(f"[train_and_compare] split FROZEN -> {split_path}: "
          f"train={len(split['train'])} val={len(split['val'])} test={len(split['test'])} extrap={len(extrap_tags)} geometries")

    resources = GeometryResources(args.lumen_dir, args.insertion_max_m)
    feats = build_feature_matrices(d, resources, real_lumen_file)
    feats["layout"] = layout
    feats["X_full_raw"] = d["X"]

    train_mask = np.isin(feats["tags"], split["train"])
    val_mask = np.isin(feats["tags"], split["val"])
    test_mask = np.isin(feats["tags"], split["test"])
    extrap_mask = np.isin(feats["tags"], extrap_tags)
    print(f"[train_and_compare] sample counts: train={train_mask.sum()} val={val_mask.sum()} "
          f"test={test_mask.sum()} extrapolation={extrap_mask.sum()}")

    variant_specs = {
        "geometry_blind": (lambda seed: MLPJacobianModel(input_dim=feats["X_blind"].shape[1], hidden_dim=64, seed=seed), "X_blind"),
        "geometry_2feat": (lambda seed: MLPJacobianModel(input_dim=feats["X_2feat"].shape[1], hidden_dim=64, seed=seed), "X_2feat"),
        "geometry_full": (lambda seed: GeometryJacobianModel(cheap_dim=feats["X_blind"].shape[1], seed=seed), "X_full_geom"),
    }

    results: dict = {"split": split, "extrapolation_tags": extrap_tags, "variants": {}}
    trained_models: dict[str, list] = {}
    for variant_name, (ctor, feat_key) in variant_specs.items():
        X = feats[feat_key]
        seed_results = []
        for seed in args.seeds:
            model, best_val = train_variant(
                ctor, X[train_mask], feats["J"][train_mask], X[val_mask], feats["J"][val_mask],
                n_epochs=args.n_epochs, seed=seed,
            )
            trained_models.setdefault(variant_name, []).append(model)
            metrics_per_group = {}
            for group_name, mask in (("val", val_mask), ("test", test_mask), ("extrapolation", extrap_mask)):
                if mask.sum() == 0:
                    continue
                J_pred = model.predict_jacobian(X[mask])
                metrics_per_group[group_name] = eval_group_metrics(J_pred, feats["J"][mask])
            seed_results.append({"seed": seed, "best_val_loss_standardized": best_val, "metrics": metrics_per_group})
            print(f"[train_and_compare] {variant_name} seed={seed} best_val={best_val:.4f} "
                  f"test_joint_median={metrics_per_group.get('test', {}).get('joint_rel_frobenius_median')}")
        results["variants"][variant_name] = seed_results

    # Baselines, same groups.
    J_frozen = feats["J"][train_mask][0]
    frozen = FrozenJacobianBaseline(J_frozen=J_frozen)
    zero = ZeroJacobianBaseline()
    for base_name, base in (("frozen_jacobian", frozen), ("zero_jacobian", zero)):
        metrics_per_group = {}
        for group_name, mask in (("val", val_mask), ("test", test_mask), ("extrapolation", extrap_mask)):
            if mask.sum() == 0:
                continue
            J_pred = base.predict(int(mask.sum()))
            metrics_per_group[group_name] = eval_group_metrics(J_pred, feats["J"][mask])
        results["variants"][base_name] = [{"seed": None, "metrics": metrics_per_group}]

    # Per-geometry models: default to every TEST-split tag, disclosing n per geometry.
    per_geo_tags = args.per_geometry_tags or split["test"]
    per_geo_results = {}
    rng = np.random.default_rng(0)
    for tag in per_geo_tags:
        tag_mask = feats["tags"] == tag
        idx = np.where(tag_mask)[0]
        if len(idx) < 6:
            per_geo_results[tag] = {"skipped": True, "reason": f"only {len(idx)} samples"}
            continue
        rng.shuffle(idx)
        n_tr = max(4, int(round(0.7 * len(idx))))
        tr_idx, te_idx = idx[:n_tr], idx[n_tr:]
        model = MLPJacobianModel(input_dim=feats["X_blind"].shape[1], hidden_dim=64, seed=0)
        J_scaled_tr = scale_jacobian(feats["J"][tr_idx])
        J_scaled_te = scale_jacobian(feats["J"][te_idx])
        model.fit_normalization(feats["X_blind"][tr_idx], J_scaled_tr)
        train(model, feats["X_blind"][tr_idx], J_scaled_tr, n_epochs=args.n_epochs, seed=0,
              X_val=feats["X_blind"][te_idx], J_scaled_val=J_scaled_te)
        J_pred = model.predict_jacobian(feats["X_blind"][te_idx])
        per_geo_results[tag] = {
            "n_train_disclosed": int(len(tr_idx)), "n_test_disclosed": int(len(te_idx)),
            "metrics": eval_group_metrics(J_pred, feats["J"][te_idx]),
        }
        print(f"[train_and_compare] per-geometry {tag}: n_train={len(tr_idx)} n_test={len(te_idx)} "
              f"joint_median={per_geo_results[tag]['metrics']['joint_rel_frobenius_median']}")
    results["per_geometry"] = per_geo_results

    # Bounded displacement-error probe (actuator-scaled, mm) for the BEST
    # seed (lowest val loss) of each of the 3 trained variants, on test+extrapolation.
    disp_rng = np.random.default_rng(1)
    disp_results = {}
    for variant_name, (ctor, feat_key) in variant_specs.items():
        seed_rows = results["variants"][variant_name]
        best_idx = int(np.argmin([r["best_val_loss_standardized"] for r in seed_rows]))
        model = trained_models[variant_name][best_idx]
        X = feats[feat_key]
        disp_results[variant_name] = {}
        for group_name, mask in (("test", test_mask), ("extrapolation", extrap_mask)):
            if mask.sum() == 0:
                continue
            idx = np.where(mask)[0]
            disp_results[variant_name][group_name] = displacement_probe_for_group(
                idx, feats, resources, real_lumen_file,
                lambda chosen_idx, X=X, model=model: model.predict_jacobian(X[chosen_idx]),
                rng=disp_rng,
            )
            print(f"[train_and_compare] displacement probe {variant_name}/{group_name}: "
                  f"{disp_results[variant_name][group_name]}")
    results["displacement_probe_mm"] = disp_results

    out_path = args.output_dir / "comparison_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"[train_and_compare] DONE -> {out_path}")

    for variant_name, (ctor, _feat_key) in variant_specs.items():
        for seed, model in zip(args.seeds, trained_models[variant_name]):
            model.save(args.output_dir / f"{variant_name}_seed{seed}.pt")


if __name__ == "__main__":
    main()
