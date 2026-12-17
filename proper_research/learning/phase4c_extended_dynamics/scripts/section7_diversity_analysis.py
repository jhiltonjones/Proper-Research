"""Phase 4C Section 7 -- commanded-action diversity vs resulting
physical-response diversity on the full extended dataset, reported
SEPARATELY per the directive's explicit warning that randomized joints
alone do not equal increased magnetic-actuation diversity. Reuses the same
~8-9deg mean-pairwise-dipole-angle metric Phase 4B quoted, for a direct,
apples-to-apples comparison against the old (13-40mm) dataset.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section7_diversity_analysis
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

DATA_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full")
RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
RNG = np.random.default_rng(0)
PAIRWISE_SAMPLE_N = 3000


def mean_pairwise_angle_deg(unit_vecs: np.ndarray, n_sample: int = PAIRWISE_SAMPLE_N) -> float:
    n = unit_vecs.shape[0]
    idx = RNG.choice(n, size=min(n_sample, n), replace=False)
    v = unit_vecs[idx]
    cos = np.clip(v @ v.T, -1.0, 1.0)
    iu = np.triu_indices(v.shape[0], k=1)
    angles = np.rad2deg(np.arccos(cos[iu]))
    return float(np.mean(angles))


def load_all_transitions():
    shards = sorted(DATA_DIR.glob("shard_*.pkl"))
    for shard in shards:
        with open(shard, "rb") as f:
            episodes = pickle.load(f)
        for ep in episodes:
            yield from ep


def main() -> None:
    actions = []
    dipole_dirs = []
    magnet_pos = []
    tip_disp_lateral = []
    tip_bend_angle = []
    curvature = []
    magnet_tip_sep = []
    true_insertion = []
    n = 0
    for tr in load_all_transitions():
        n += 1
        actions.append(np.asarray(tr.action, dtype=float))
        obs = tr.observable
        priv = tr.privileged
        dipole_dirs.append(np.asarray(obs.dipole_dir_rel_base, dtype=float))
        magnet_pos.append(np.asarray(obs.magnet_pos_rel_base_m, dtype=float))
        tip = np.asarray(priv.true_tip_rel_base_m, dtype=float)
        tip_disp_lateral.append(float(np.linalg.norm(tip[1:])))
        sep = np.linalg.norm(np.asarray(obs.magnet_pos_rel_base_m, dtype=float) - tip)
        magnet_tip_sep.append(float(sep))
        true_insertion.append(float(priv.true_insertion_m))
        if priv.approx_curvature_per_m is not None and len(priv.approx_curvature_per_m):
            curvature.append(float(np.max(np.abs(priv.approx_curvature_per_m))))

    actions = np.asarray(actions)
    dipole_dirs = np.asarray(dipole_dirs)
    magnet_pos = np.asarray(magnet_pos)
    print(f"[section7] loaded {n} transitions")

    # ---- commanded-action diversity ----
    action_std = actions.std(axis=0)
    action_norm_unit = actions[:, :6] / (np.linalg.norm(actions[:, :6], axis=1, keepdims=True) + 1e-12)
    valid_action_rows = np.linalg.norm(actions[:, :6], axis=1) > 1e-9
    mean_pairwise_action_angle = mean_pairwise_angle_deg(action_norm_unit[valid_action_rows])

    # ---- physical-response diversity ----
    mean_pairwise_dipole_angle = mean_pairwise_angle_deg(dipole_dirs)
    magnet_pos_range = (magnet_pos.max(axis=0) - magnet_pos.min(axis=0)).tolist()
    magnet_pos_std = magnet_pos.std(axis=0).tolist()

    out = {
        "n_transitions": n,
        "commanded_action_diversity": {
            "action_std_per_channel_q1_6_then_Ldot": action_std.tolist(),
            "mean_pairwise_action_direction_angle_deg": mean_pairwise_action_angle,
        },
        "physical_response_diversity": {
            "mean_pairwise_dipole_direction_angle_deg": mean_pairwise_dipole_angle,
            # exact value from phase4a_world_model_v1/datasets/main_v1/coverage_report.json
            # -> dipole_direction_coverage.mean_pairwise_angle_deg (not a paraphrased estimate)
            "phase4a_4b_old_dataset_value_deg_for_comparison": 9.544597257897868,
            "magnet_pos_range_m_xyz": magnet_pos_range,
            "magnet_pos_std_m_xyz": magnet_pos_std,
            "magnet_tip_separation_mm": {
                "mean": float(np.mean(magnet_tip_sep) * 1000.0), "std": float(np.std(magnet_tip_sep) * 1000.0),
                "min": float(np.min(magnet_tip_sep) * 1000.0), "max": float(np.max(magnet_tip_sep) * 1000.0),
            },
            "lateral_tip_displacement_mm": {
                "mean": float(np.mean(tip_disp_lateral) * 1000.0), "std": float(np.std(tip_disp_lateral) * 1000.0),
                "min": float(np.min(tip_disp_lateral) * 1000.0), "max": float(np.max(tip_disp_lateral) * 1000.0),
            },
            "max_curvature_1_per_m": {
                "mean": float(np.mean(curvature)) if curvature else None,
                "std": float(np.std(curvature)) if curvature else None,
                "max": float(np.max(curvature)) if curvature else None,
            } if curvature else None,
            "true_insertion_mm_range": [float(np.min(true_insertion) * 1000.0), float(np.max(true_insertion) * 1000.0)],
        },
        "interpretation": (
            "Commanded-action diversity (how varied the raw joint/insertion-rate "
            "commands are) and physical-response diversity (how varied the resulting "
            "magnet pose / dipole direction / bending actually is) are reported "
            "separately per the directive -- randomizing joints does not by itself "
            "guarantee diverse magnetic actuation; compare the two angle metrics "
            "directly against each other and against Phase 4B's old ~8-9deg figure."
        ),
    }
    (RUN_DIR / "SECTION7_DIVERSITY_ANALYSIS.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "n_transitions"}, indent=1)[:3000])
    print(f"[section7] wrote SECTION7_DIVERSITY_ANALYSIS.json")


if __name__ == "__main__":
    main()
