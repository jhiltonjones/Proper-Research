"""Phase 3C step 1: for all 213 reference samples, compare desired tip XYZ,
stored planned (L1 solve) achieved tip XYZ, freshly-recomputed nonlinear
tip XYZ, the undeformed-straight-beam tip XYZ, and the Phase 3B closed-loop
achieved tip XYZ (where available, ticks 0-211). Report X/Y/Z errors
separately and identify exactly where each discrepancy begins.

Run: python -m proper_research.learning.phase3a_sim.scripts.diag_lateral_deformation_phase3c
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from proper_research.learning.phase3a_sim.analytical_predictor import load_reference
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant

OUT_DIR = Path("proper_research/learning/runs/phase3c_diag")
PLAN_NPZ = Path(
    "plans/rectangle_10x15mm_skipglobal_basecorrected_2026-11-03/"
    "time_parameterized_configuration_path/time_parameterized_configuration_path.npz"
)
# robot-frame R: fixed beam-base/pivot point and insertion axis direction
# (confirmed from PROVENANCE.txt + node_positions_base_m at tick 0, Phase 3B).
BEAM_BASE_R_M = np.array([0.670575, -0.719727, -0.039627])
INSERTION_AXIS_R = np.array([-1.0, 0.0, 0.0])  # tip moves -X as insertion grows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        plant = NonlinearFreeSpacePlant()
        ref = load_reference()

    plan = np.load(PLAN_NPZ)
    n = ref.sample_count
    desired = plan["desired_position_m"]
    stored_achieved = plan["achieved_position_m"]
    tangent_error_deg = np.degrees(plan["tangent_error_rad"])
    position_error_mm_stored = plan["position_error_m"] * 1000.0
    insertion_mm = ref.state[:, 6] * 1000.0

    fresh = np.zeros((n, 3))
    with contextlib.redirect_stdout(buf):
        for i in range(n):
            res = plant.solve(ref.state[i], commit=False, reuse_cache=False)
            fresh[i] = res.tip_r_m

    straight = BEAM_BASE_R_M[None, :] + np.outer(ref.state[:, 6], INSERTION_AXIS_R)

    # closed-loop achieved tip, where Phase 3B's detailed re-run has it (ticks 0-211)
    cl_path = Path("proper_research/learning/runs/phase3b_diag/closed_loop_detailed_all_ticks.json")
    closed_loop = np.full((n, 3), np.nan)
    if cl_path.exists():
        rows = json.loads(cl_path.read_text())
        for row in rows:
            k = row["tick"]
            if k < n:
                closed_loop[k] = row["nonlinear_tip_r_m"]

    err_fresh_vs_desired = (fresh - desired) * 1000.0      # mm, per axis
    err_stored_vs_desired = (stored_achieved - desired) * 1000.0
    err_straight_vs_desired = (straight - desired) * 1000.0
    err_fresh_vs_stored = (fresh - stored_achieved) * 1000.0

    def first_over(arr_mm_norm: np.ndarray, thresh_mm: float) -> int | None:
        idx = np.argmax(arr_mm_norm > thresh_mm)
        return int(idx) if arr_mm_norm[idx] > thresh_mm else None

    norm_fresh_vs_desired = np.linalg.norm(err_fresh_vs_desired, axis=1)
    norm_fresh_vs_stored = np.linalg.norm(err_fresh_vs_stored, axis=1)

    report = {
        "n_samples": n,
        "note": (
            "'stored planned' = the plan's own L1-solve achieved_position_m "
            "(what the offline planner itself computed). 'fresh nonlinear' = "
            "re-solving the SAME plant used by this simulation at the plan's "
            "own reference.state[i]. Both are compared against the plan's "
            "own desired_position_m[i] (the rectangle target)."
        ),
        "fresh_nonlinear_vs_desired_mm": {
            "max_norm": float(norm_fresh_vs_desired.max()),
            "argmax": int(norm_fresh_vs_desired.argmax()),
            "first_tick_over_0.5mm": first_over(norm_fresh_vs_desired, 0.5),
            "max_abs_per_axis": [float(np.max(np.abs(err_fresh_vs_desired[:, a]))) for a in range(3)],
        },
        "stored_planned_vs_desired_mm": {
            "max_norm": float(np.linalg.norm(err_stored_vs_desired, axis=1).max()),
            "max_abs_per_axis": [float(np.max(np.abs(err_stored_vs_desired[:, a]))) for a in range(3)],
            "comment": "tiny throughout (<0.05mm) -- this IS the plan's own validated quantity; position-only.",
        },
        "fresh_nonlinear_vs_stored_planned_mm": {
            "max_norm": float(norm_fresh_vs_stored.max()),
            "argmax": int(norm_fresh_vs_stored.argmax()),
            "first_tick_over_0.5mm": first_over(norm_fresh_vs_stored, 0.5),
            "comment": (
                "the SAME joint/insertion state solved by two independent code "
                "paths (offline planner's own L1 solve vs this simulator's "
                "plant.solve) disagrees once this grows -- NOT a planner-vs-"
                "sim calibration difference (same current model/calibration "
                "used by both; see production_vs_sim_equivalence.md), but a "
                "SENSITIVITY difference, explained below via tangent error."
            ),
        },
        "tangent_error_deg": {
            "max": float(tangent_error_deg.max()),
            "first_tick_over_30deg": int(np.argmax(tangent_error_deg > 30)),
            "first_tick_over_80deg": int(np.argmax(tangent_error_deg > 80)) if np.any(tangent_error_deg > 80) else None,
            "n_samples_over_80deg": int(np.sum(tangent_error_deg > 80)),
            "n_total": n,
            "representative_ticks": {
                str(t): {
                    "tangent_error_deg": float(tangent_error_deg[t]),
                    "position_error_mm_stored": float(position_error_mm_stored[t]),
                    "insertion_mm": float(insertion_mm[t]),
                    "fresh_vs_desired_mm": float(norm_fresh_vs_desired[t]),
                }
                for t in [0, 60, 79, 92, 120, 150, 188, 212] if t < n
            },
        },
        "beam_remains_approximately_straight": {
            "comment": (
                "straight-vs-desired error measures how far the UNDEFORMED "
                "(zero-bending) tip would be from the rectangle target; if "
                "fresh-nonlinear tracks desired but straight does not, the "
                "beam IS bending correctly. If fresh-nonlinear error grows "
                "while tangent error also grows past 90 deg, the magnetic "
                "bending is occurring in the WRONG direction, not absent."
            ),
            "straight_vs_desired_max_norm_mm": float(np.linalg.norm(err_straight_vs_desired, axis=1).max()),
            "straight_vs_desired_min_norm_mm": float(np.linalg.norm(err_straight_vs_desired, axis=1).min()),
        },
        "root_cause_from_planning_pipeline": (
            "plan_shape_path.py's own --tangent-tolerance-deg CLI argument "
            "defaults to 179.9 deg (near-total disablement of beam-tangent/"
            "orientation validation); this plan was built without overriding "
            "it. The plan's OWN stored tangent_error_rad array (not "
            "recomputed here, read directly from "
            "time_parameterized_configuration_path.npz) confirms 100/213 "
            "samples exceed even an ordinarily-loose 80 deg tolerance, "
            "reaching 156 deg, while position_error_m stays <0.05mm "
            "throughout (because 1mm position tolerance WAS enforced). The "
            "first tick with tangent_error>30deg is tick 92 -- matching "
            "Phase 3B's independently-found forward-model-inconsistency "
            "onset tick almost exactly. This is the mechanism: the planner "
            "found configurations that hit the right tip XYZ by whatever "
            "numerical path its L1 solver took, without the beam actually "
            "bending in the intended direction, making that configuration's "
            "equilibrium position sensitive to exactly which code path "
            "re-solves it."
        ),
    }
    (OUT_DIR / "lateral_deformation_report.json").write_text(json.dumps(report, indent=1))
    np.savez(
        OUT_DIR / "lateral_deformation_arrays.npz",
        desired=desired, stored_achieved=stored_achieved, fresh=fresh,
        straight=straight, closed_loop=closed_loop, tangent_error_deg=tangent_error_deg,
        position_error_mm_stored=position_error_mm_stored, insertion_mm=insertion_mm,
    )

    # ---- plot: X/Y/Z separately, all five series ----
    fig, axes = plt.subplots(4, 1, figsize=(13, 16), sharex=True)
    axis_names = ["X", "Y", "Z"]
    t = np.arange(n)
    for a in range(3):
        ax = axes[a]
        ax.plot(t, desired[:, a] * 1000, color="black", lw=2, label="desired (target)")
        ax.plot(t, stored_achieved[:, a] * 1000, color="tab:blue", lw=1.5, ls="--", label="stored planned (L1 solve)")
        ax.plot(t, fresh[:, a] * 1000, color="tab:red", lw=1.5, label="fresh nonlinear re-solve")
        ax.plot(t, straight[:, a] * 1000, color="tab:gray", lw=1, ls=":", label="undeformed straight beam")
        ax.plot(t, closed_loop[:, a] * 1000, color="tab:green", lw=1.2, label="closed-loop (Phase 3B)")
        ax.axvline(92, color="orange", ls="--", lw=1, alpha=0.7)
        ax.set_ylabel(f"{axis_names[a]} (mm)")
        ax.set_title(f"Beam-tip {axis_names[a]} (robot frame R)", fontsize=10)
        if a == 0:
            ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax = axes[3]
    ax.plot(t, tangent_error_deg, color="purple", lw=1.5, label="plan's own tangent_error (deg)")
    ax.axhline(80, color="red", ls="--", lw=1, label="80 deg (ordinary tolerance)")
    ax.axvline(92, color="orange", ls="--", lw=1, alpha=0.7, label="tick 92 (onset)")
    ax.set_ylabel("tangent error (deg)")
    ax.set_xlabel("reference sample index (tick)")
    ax.set_title("Plan's own achieved-vs-desired beam TANGENT error (orientation) -- the root-cause signal", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(
        "Phase 3C step 1: beam-tip position tracks almost perfectly (<0.05mm) while beam ORIENTATION\n"
        "(tangent) diverges starting at tick 92 -- the plan hits the target point without bending the right way",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "lateral_deformation_xyz.png", dpi=140)

    print("[lateral_deformation] DONE ->", OUT_DIR / "lateral_deformation_report.json")
    print(json.dumps(report["tangent_error_deg"], indent=1))


if __name__ == "__main__":
    main()
