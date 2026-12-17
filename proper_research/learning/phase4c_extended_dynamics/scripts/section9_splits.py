"""Phase 4C Section 9 -- episode-level train/val/test split of the full
extended dataset (no transition-level leakage: every transition from one
episode goes to exactly one split), plus 10 predefined evaluation groups
and train-only normalization stats.

Rectangle B (plans/rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24,
280 samples, insertion 35-56.4mm) is NOT generated or touched anywhere in
this script, per the standing "preserve a genuinely untouched reference
trajectory family for final generalization testing" instruction -- it is
reserved as evaluation group #10 and will only be generated/used once
model selection (Section 11/12) is frozen.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section9_splits
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

MAIN_DATA_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full")
MATCHED_DATA_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/matched_conditions_AH")
RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
RNG = np.random.default_rng(42)

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # remaining 0.15 = test


def load_main_episodes_with_meta():
    metas = [json.loads(l) for l in open(MAIN_DATA_DIR / "episode_metadata.jsonl")]
    episodes = {}
    for shard_file in sorted(MAIN_DATA_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep:
                episodes[ep[0].episode_id] = ep
    return episodes, metas


def stratum_key(meta: dict) -> tuple:
    """(family, insertion-band-midpoint-rounded-to-5mm) -- the grouping
    unit for a leakage-safe per-stratum split. insertion_ramp episodes
    are keyed by (family, start_band, sign) since each (start,sign) pair
    is itself a repeated "slot" across many seeds."""
    fam = meta["trajectory_family"]
    if fam == "insertion_ramp":
        return (fam, meta["start_mm"])  # +/- direction not stored in metadata; pooled per start point
    return (fam, round(meta["start_mm"] / 5.0) * 5.0)


def main() -> None:
    print("[section9] loading main dataset...")
    episodes, metas = load_main_episodes_with_meta()
    meta_by_id = {m["episode_id"]: m for m in metas}
    print(f"[section9] {len(episodes)} episodes loaded")

    strata: dict[tuple, list[int]] = {}
    for eid, meta in meta_by_id.items():
        strata.setdefault(stratum_key(meta), []).append(eid)

    split_of: dict[int, str] = {}
    for key, eids in strata.items():
        eids = sorted(eids)
        RNG.shuffle(eids)
        n = len(eids)
        n_train = max(1, round(TRAIN_FRAC * n)) if n >= 3 else n
        n_val = max(1 if n - n_train >= 2 else 0, round(VAL_FRAC * n)) if n >= 3 else 0
        n_train = min(n_train, n) if n < 3 else n_train
        if n < 3:
            # too few reps in this stratum to split 3 ways -- all go to train,
            # explicitly logged (no silent loss of a stratum from val/test).
            for e in eids:
                split_of[e] = "train"
            continue
        train_ids, val_ids, test_ids = eids[:n_train], eids[n_train:n_train + n_val], eids[n_train + n_val:]
        for e in train_ids:
            split_of[e] = "train"
        for e in val_ids:
            split_of[e] = "val"
        for e in test_ids:
            split_of[e] = "test"

    split_counts = {"train": 0, "val": 0, "test": 0}
    for s in split_of.values():
        split_counts[s] += 1
    print(f"[section9] episode split counts: {split_counts}")

    # ---- transition-level materialization per split ----
    def transitions_for(split_name: str):
        for eid, s in split_of.items():
            if s == split_name:
                yield from episodes[eid]

    def true_insertion_range(split_name: str):
        vals = [tr.privileged.true_insertion_m for tr in transitions_for(split_name)]
        return (float(np.min(vals)), float(np.max(vals))) if vals else (None, None)

    split_insertion_ranges = {s: true_insertion_range(s) for s in ("train", "val", "test")}
    print(f"[section9] insertion ranges by split (m): {split_insertion_ranges}")

    # ---- normalization stats, TRAIN ONLY ----
    flat = np.array([tr.observable.as_flat_vector() for tr in transitions_for("train")])
    norm_stats = {"mean": flat.mean(axis=0).tolist(), "std": (flat.std(axis=0) + 1e-6).tolist(), "n": int(flat.shape[0])}
    (RUN_DIR / "normalization_stats_phase4c.json").write_text(json.dumps(norm_stats, indent=1))

    # ---- 10 evaluation groups (defined as selection criteria over TEST + matched_AH) ----
    short_ins = [tr for tr in transitions_for("test") if 0.025 <= tr.privileged.true_insertion_m <= 0.040]
    long_ins = [tr for tr in transitions_for("test") if 0.070 <= tr.privileged.true_insertion_m <= 0.090]
    lateral = {id(tr): float(np.linalg.norm(np.asarray(tr.privileged.true_tip_rel_base_m)[1:])) for tr in transitions_for("test")}
    lat_thresh = np.percentile(list(lateral.values()), 90) if lateral else None
    large_bending = [tr for tr in transitions_for("test") if lateral[id(tr)] >= lat_thresh] if lat_thresh else []
    unseen_init = [tr for eid, s in split_of.items() if s == "test" and meta_by_id[eid]["trajectory_family"] == "random_init_explore" for tr in episodes[eid]]

    with open(MATCHED_DATA_DIR / "episodes_by_condition.pkl", "rb") as f:
        matched = pickle.load(f)
    unseen_mech = sum((matched[c] for c in ("B_stiffness_down", "C_stiffness_up", "D_coupling_down", "E_coupling_up")), [])
    hidden_change = matched["G_step"] + matched["G_gradual"]
    measurement_only = matched["F_insertion_estimation_uncertainty"]
    no_change_control = matched["H_no_change_control"]

    eval_groups = {
        "1_in_distribution_nominal": {"n_transitions": sum(1 for _ in transitions_for("test"))},
        "2_unseen_actions": {"note": "every test episode uses an action-sequence seed never used in train/val (per-stratum split)", "n_transitions": sum(1 for _ in transitions_for("test"))},
        "3_unseen_initial_configs": {"n_transitions": len(unseen_init)},
        "4_unseen_mechanical_parameter_combos": {"source": "Section 8 B/C/D/E (stiffness/coupling perturbed, never in main training)", "n_episodes": sum(len(v) for v in [unseen_mech])},
        "5_short_insertion_25_40mm": {"n_transitions": len(short_ins)},
        "6_long_insertion_70_90mm": {"n_transitions": len(long_ins)},
        "7_large_lateral_bending_top_decile": {"n_transitions": len(large_bending), "threshold_m": lat_thresh},
        "8_large_orientation_change": {"note": "deferred to Section 13 (needs per-tick dipole-angle delta, computed at eval time)"},
        "9_hidden_step_gradual_changes": {"source": "Section 8 G_step + G_gradual", "n_episodes": len(hidden_change)},
        "10_rectangle_B_untouched_reference": {
            "status": "RESERVED, NOT YET GENERATED",
            "plan_dir": "plans/rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24/time_parameterized_configuration_path",
            "insertion_range_mm": [35.0, 56.4],
            "note": "genuinely untouched per directive; generate only once Section 11/12 model selection is frozen",
        },
        "measurement_only_F_for_reference": {"n_episodes": len(measurement_only)},
        "no_change_control_H_for_reference": {"n_episodes": len(no_change_control)},
    }

    out = {
        "split_counts_episodes": split_counts,
        "split_insertion_ranges_m": split_insertion_ranges,
        "n_strata": len(strata),
        "strata_with_lt3_reps_all_to_train": sum(1 for v in strata.values() if len(v) < 3),
        "interpolation_vs_extrapolation": (
            "All of train/val/test (main dataset) and Section 8's matched-conditions "
            "dataset are drawn from the SAME 25-90mm envelope -> every evaluation here "
            "is INTERPOLATION within the research envelope. Rectangle B (group 10) is "
            "also within 25-90mm (35-56.4mm) so it is interpolation too, not a test of "
            "extrapolation beyond the envelope -- no extrapolation test is included in "
            "this phase; this is disclosed, not silently assumed."
        ),
        "evaluation_groups": eval_groups,
        "normalization": "fit on TRAIN split only (normalization_stats_phase4c.json); privileged fields (true_insertion_m, true_dynamics_params, etc.) are never in the flat feature vector fed to any model's forward().",
    }
    (RUN_DIR / "SECTION9_SPLITS_AND_EVAL_GROUPS.json").write_text(json.dumps(out, indent=1))

    split_assignment = {"split_of_episode_id": {str(k): v for k, v in split_of.items()}, "stratum_of_episode_id": {str(k): "|".join(str(x) for x in stratum_key(meta_by_id[k])) for k in split_of}}
    (RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").write_text(json.dumps(split_assignment, indent=1))
    print(f"[section9] wrote SECTION9_SPLITS_AND_EVAL_GROUPS.json, SECTION9_SPLIT_ASSIGNMENT.json, normalization_stats_phase4c.json")


if __name__ == "__main__":
    main()
