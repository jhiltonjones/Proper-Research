"""Phase 3F Part 3: revalidate the original reference trajectories using
the CORRECTED simulator (plant.py's state7/p7 argument fix, applied
2026-12-14 -- see runs/phase3e_model_reconciliation/PHASE3E_MANIFEST.md
and runs/phase3f_corrected_baseline/PHASE3F_MANIFEST.md).

References:
  (A) plans/rectangle_10x15mm_skipglobal_basecorrected_2026-11-03
      -- the historical base-corrected 10x15mm rectangle (Phase 3A's own
      baseline reference).
  (B) plans/rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24
      -- the plan behind the four 2026-11-24 hardware runs used in
      Phase 3E/3F's cross-run validation.

For every sample: desired tip (plan's own `desired_position_m`), stored
offline achieved tip (plan's own `achieved_position_m`), corrected
simulator equilibrium (NonlinearFreeSpacePlant.solve(state), now fixed),
straight/undeformed tip (same base pose and insertion, zero magnetic
deflection), magnet position/orientation (p7[0:3], p7[3:6]), and
insertion length. Does NOT substitute the simulator's own output for the
desired trajectory anywhere -- the desired trajectory is read verbatim
from the plan file and never touched.

Run: python -m proper_research.learning.phase3a_sim.scripts.phase3f_revalidate_references
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3f_corrected_baseline")

REFERENCES = {
    "A_rect10x15_basecorrected": "plans/rectangle_10x15mm_skipglobal_basecorrected_2026-11-03/time_parameterized_configuration_path/time_parameterized_configuration_path.npz",
    "B_rect13x19p5_3sided": "plans/rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24/time_parameterized_configuration_path/time_parameterized_configuration_path.npz",
}

_buf = io.StringIO()


def straight_tip_r(model, p7: np.ndarray) -> np.ndarray:
    """Undeformed (zero-bending) tip position in the model's own 'r'
    frame: base pose + effective insertion length along the base
    tangent. Mirrors forward_model.py's own undeformed-beam check
    (lines ~840-855), not a reimplementation of the beam physics."""
    from proper_research.simulation.magnetic_beam.kinematics import effective_lengths, quat_to_R

    L_model, _, _ = effective_lengths(float(p7[6]), L_tip_full=model.beam.L_tip_full, L_tip_min=model.beam.L_tip_min)
    base_tangent = quat_to_R(model.base.q0_ur) @ np.array([-1.0, 0.0, 0.0])
    return model.base.p0_ur + L_model * base_tangent


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    report: dict = {}
    for name, path in REFERENCES.items():
        plan = np.load(path)
        n = plan["state"].shape[0]
        desired = plan["desired_position_m"]
        achieved_offline = plan["achieved_position_m"]
        states = plan["state"]

        euclid_err_vs_desired = np.zeros(n)
        euclid_err_vs_offline_achieved = np.zeros(n)
        xyz_err_vs_desired = np.zeros((n, 3))
        lateral_excursion_m = np.zeros(n)  # corrected-sim tip vs straight tip
        deformation_vs_straight_m = np.zeros(n)
        magnet_pos_m = np.zeros((n, 3))
        magnet_rotvec_rad = np.zeros((n, 3))
        insertion_m = np.zeros(n)
        corrected_tip_r = np.zeros((n, 3))
        solver_success = np.zeros(n, dtype=bool)
        buggy_euclid_err_vs_desired = np.zeros(n)

        for i in range(n):
            state7 = states[i]
            with contextlib.redirect_stdout(_buf):
                solve = plant.solve(state7, commit=False, reuse_cache=False)
                p7 = plant.p7_from_state7(state7)
                straight_r = straight_tip_r(plant.model, p7)
                # pre-fix behaviour, reproduced locally only (plant.py
                # itself stays fixed) -- the OLD model.solve(state7,...)
                # call, to quantify how much of the original discrepancy
                # this fix actually closes on these exact references.
                buggy = plant.model.solve(state7, commit=False, reuse_cache=False)
            buggy_euclid_err_vs_desired[i] = float(np.linalg.norm(np.asarray(buggy.tip, dtype=float) - desired[i]))

            # NOTE: desired_position_m/achieved_position_m in the plan
            # file are stored in the model's own 'r' (rig) frame, NOT
            # the 'base' (beam-base) frame plant.solve() also returns --
            # confirmed by solve.tip_r_m matching both to ~1e-11m at
            # sample 0. All comparisons below use tip_r_m accordingly.
            corrected_tip_r[i] = solve.tip_r_m
            solver_success[i] = solve.success
            magnet_pos_m[i] = p7[0:3]
            magnet_rotvec_rad[i] = p7[3:6]
            insertion_m[i] = p7[6]

            xyz_err_vs_desired[i] = solve.tip_r_m - desired[i]
            euclid_err_vs_desired[i] = float(np.linalg.norm(xyz_err_vs_desired[i]))
            euclid_err_vs_offline_achieved[i] = float(np.linalg.norm(solve.tip_r_m - achieved_offline[i]))
            lateral_excursion_m[i] = float(np.linalg.norm(solve.tip_r_m - straight_r))
            deformation_vs_straight_m[i] = lateral_excursion_m[i]

        summary = {
            "n_samples": int(n),
            "mean_euclid_err_vs_desired_mm": float(np.mean(euclid_err_vs_desired) * 1000),
            "rms_euclid_err_vs_desired_mm": float(np.sqrt(np.mean(euclid_err_vs_desired ** 2)) * 1000),
            "max_euclid_err_vs_desired_mm": float(np.max(euclid_err_vs_desired) * 1000),
            "final_euclid_err_vs_desired_mm": float(euclid_err_vs_desired[-1] * 1000),
            "mean_euclid_err_vs_offline_achieved_mm": float(np.mean(euclid_err_vs_offline_achieved) * 1000),
            "max_euclid_err_vs_offline_achieved_mm": float(np.max(euclid_err_vs_offline_achieved) * 1000),
            "mean_lateral_excursion_from_straight_mm": float(np.mean(lateral_excursion_m) * 1000),
            "max_lateral_excursion_from_straight_mm": float(np.max(lateral_excursion_m) * 1000),
            "min_lateral_excursion_from_straight_mm": float(np.min(lateral_excursion_m) * 1000),
            "n_solver_failures": int(np.sum(~solver_success)),
            "insertion_range_mm": [float(insertion_m.min() * 1000), float(insertion_m.max() * 1000)],
            "buggy_mean_euclid_err_vs_desired_mm": float(np.mean(buggy_euclid_err_vs_desired) * 1000),
            "buggy_max_euclid_err_vs_desired_mm": float(np.max(buggy_euclid_err_vs_desired) * 1000),
            "fixed_mean_euclid_err_vs_desired_mm": float(np.mean(euclid_err_vs_desired) * 1000),
        }
        report[name] = {
            "plan_path": path,
            "summary": summary,
            "per_sample": {
                "xyz_err_vs_desired_mm": (xyz_err_vs_desired * 1000).tolist(),
                "euclid_err_vs_desired_mm": (euclid_err_vs_desired * 1000).tolist(),
                "lateral_excursion_from_straight_mm": (lateral_excursion_m * 1000).tolist(),
                "magnet_pos_m": magnet_pos_m.tolist(),
                "magnet_rotvec_rad": magnet_rotvec_rad.tolist(),
                "insertion_m": insertion_m.tolist(),
                "corrected_tip_r_m": corrected_tip_r.tolist(),
                "desired_tip_r_m": desired.tolist(),
                "offline_achieved_tip_r_m": achieved_offline.tolist(),
            },
        }
        print(f"=== {name} ({n} samples) ===")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print()

    out_path = OUT_DIR / "part3_reference_revalidation.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
