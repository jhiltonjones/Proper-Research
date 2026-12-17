"""Phase 4A Section 9: dataset coverage / quality report, run BEFORE
deciding whether (and how far) to extend the pilot.

Run: python -m proper_research.learning.phase4a_world_model.scripts.analyze_dataset_coverage <dataset_name>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

OUT_ROOT = Path("proper_research/learning/runs/phase4a_world_model_v1/datasets")


def main(dataset_name: str) -> None:
    ds_dir = OUT_ROOT / dataset_name
    with open(ds_dir / "episodes.pkl", "rb") as f:
        episodes = pickle.load(f)
    metas = [json.loads(l) for l in open(ds_dir / "episode_metadata.jsonl")]

    all_q = []
    all_L = []
    all_magnet_pos = []
    all_dipole_dir = []
    all_tip_excursion_mm = []
    all_actions = []
    all_stiffness = []
    all_coupling = []
    n_solver_failures_total = 0
    family_counts = {}
    termination_reasons = {}

    for ep, meta in zip(episodes, metas):
        family_counts[meta["trajectory_family"]] = family_counts.get(meta["trajectory_family"], 0) + 1
        termination_reasons[meta["termination_reason"]] = termination_reasons.get(meta["termination_reason"], 0) + 1
        n_solver_failures_total += meta["n_solver_failures"]
        for tr in ep:
            all_q.append(tr.observable.q_meas_rad)
            all_L.append(tr.observable.insertion_obs_m)
            all_magnet_pos.append(tr.observable.magnet_pos_rel_base_m)
            all_dipole_dir.append(tr.observable.dipole_dir_rel_base)
            # lateral excursion proxy: distance from the FIRST tick's tip in this episode (not a true "straight" reference)
            all_actions.append(tr.action)
            all_stiffness.append(tr.privileged.true_dynamics_params.get("stiffness_scale"))
            all_coupling.append(tr.privileged.true_dynamics_params.get("magnetic_coupling_scale"))
        tip0 = ep[0].observable.measured_tip_rel_base_m
        for tr in ep:
            all_tip_excursion_mm.append(float(np.linalg.norm(tr.observable.measured_tip_rel_base_m - tip0) * 1000))

    all_q = np.array(all_q); all_L = np.array(all_L); all_magnet_pos = np.array(all_magnet_pos)
    all_dipole_dir = np.array(all_dipole_dir); all_actions = np.array(all_actions)
    all_tip_excursion_mm = np.array(all_tip_excursion_mm)

    report = {
        "n_episodes": len(episodes), "n_transitions": sum(len(e) for e in episodes),
        "family_counts": family_counts, "termination_reasons": termination_reasons,
        "n_solver_failures_total": n_solver_failures_total,
        "joint_coverage_rad": {"min": all_q.min(axis=0).tolist(), "max": all_q.max(axis=0).tolist(), "range": (all_q.max(axis=0) - all_q.min(axis=0)).tolist()},
        "insertion_coverage_mm": {"min": float(all_L.min() * 1000), "max": float(all_L.max() * 1000)},
        "magnet_position_coverage_mm": {"min": (all_magnet_pos.min(axis=0) * 1000).tolist(), "max": (all_magnet_pos.max(axis=0) * 1000).tolist()},
        "dipole_direction_coverage": {
            "mean_pairwise_angle_deg": float(np.degrees(np.arccos(np.clip(
                np.mean([all_dipole_dir[i] @ all_dipole_dir[j] for i in range(0, len(all_dipole_dir), max(1, len(all_dipole_dir)//200)) for j in range(0, len(all_dipole_dir), max(1, len(all_dipole_dir)//200)) if i != j]),
                -1, 1)))) if len(all_dipole_dir) > 1 else None,
        },
        "tip_excursion_from_episode_start_mm": {
            "mean": float(all_tip_excursion_mm.mean()), "max": float(all_tip_excursion_mm.max()),
            "p10": float(np.percentile(all_tip_excursion_mm, 10)), "p90": float(np.percentile(all_tip_excursion_mm, 90)),
            "frac_near_zero_lt_0p5mm": float(np.mean(all_tip_excursion_mm < 0.5)),
        },
        "action_excitation": {
            "joint_action_rms_rad_s": np.sqrt(np.mean(all_actions[:, :6] ** 2, axis=0)).tolist(),
            "insertion_action_rms_m_s": float(np.sqrt(np.mean(all_actions[:, 6] ** 2))),
            "frac_near_zero_action": float(np.mean(np.linalg.norm(all_actions, axis=1) < 1e-4)),
        },
        "mechanical_parameter_coverage": {
            "stiffness_scale_range": [float(np.min([s for s in all_stiffness if s is not None])), float(np.max([s for s in all_stiffness if s is not None]))],
            "magnetic_coupling_scale_range": [float(np.min([c for c in all_coupling if c is not None])), float(np.max([c for c in all_coupling if c is not None]))],
        },
    }
    out_path = ds_dir / "coverage_report.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"[coverage] DONE -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pilot_v1")
