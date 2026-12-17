"""Phase 3B step 2: forward-model consistency across the FULL reference
path (not just sample 0). For every one of the 213 samples of
rectangle_10x15mm_skipglobal_basecorrected_2026-11-03, solve the
nonlinear no-contact plant at reference.state[i] and compare against:
the plan's own desired_position_m[i]; the Jacobian schedule's nominal
linearization point (nominal_reference_positions_m[i], which defaults
to desired_position_m[i] -- confirmed in code, see report); reference
insertion; magnet/TCP position; and the physical workspace box.

Run: python -m proper_research.learning.phase3a_sim.scripts.diag_forward_model_consistency
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.analytical_predictor import (
    build_controller, build_jacobian_schedule, load_reference,
)
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS

OUT_DIR = Path("proper_research/learning/runs/phase3b_diag")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        plant = NonlinearFreeSpacePlant()
        ref = load_reference()
        schedule = build_jacobian_schedule()
        ctrl = build_controller(ref, schedule)

    nominal_positions = np.asarray(ctrl.nominal_reference_positions_m, dtype=float)
    assert np.allclose(nominal_positions, ref.desired_position_m), (
        "nominal_reference_positions_m (the Jacobian schedule's own linearization anchor) "
        "is expected to default to desired_position_m -- verified equal in code; if this "
        "assertion ever fires, that default has changed and this report's framing is wrong."
    )

    n = ref.sample_count
    tip_err_mm = np.zeros(n)
    magnet_r = np.zeros((n, 3))
    tcp_margin = np.zeros(n)
    insertion_err_mm = np.zeros(n)
    solve_success = np.zeros(n, dtype=bool)

    for i in range(n):
        state7 = ref.state[i]
        with contextlib.redirect_stdout(buf):
            res = plant.solve(state7, commit=False, reuse_cache=False)
        tip_err_mm[i] = float(np.linalg.norm(res.tip_r_m - ref.desired_position_m[i]) * 1000)
        magnet_r[i] = res.magnet_pos_r_m
        insertion_err_mm[i] = 0.0  # state7[6] IS ref.state[i,6] by construction; reported for completeness
        solve_success[i] = res.success
        lo, hi = np.asarray(DEFAULT_LIMITS.workspace_xyz_min_m), np.asarray(DEFAULT_LIMITS.workspace_xyz_max_m)
        tcp_margin[i] = float(min(np.min(res.magnet_pos_r_m - lo), np.min(hi - res.magnet_pos_r_m)))

    first_bad_idx = next((i for i in range(n) if tip_err_mm[i] > 0.5), None)
    report = {
        "n_samples": n,
        "all_solver_success": bool(np.all(solve_success)),
        "tip_vs_desired_position_error_mm": {
            "max": float(np.max(tip_err_mm)), "mean": float(np.mean(tip_err_mm)),
            "first_tick_over_0.5mm": first_bad_idx,
            "argmax": int(np.argmax(tip_err_mm)),
        },
        "nominal_position_equals_desired_position": True,  # asserted above
        "tcp_margin_m": {
            "min": float(np.min(tcp_margin)), "argmin": int(np.argmin(tcp_margin)),
            "first_negative_tick": next((i for i in range(n) if tcp_margin[i] < 0), None),
        },
        "magnet_position_r_range_m": {
            "x": [float(magnet_r[:, 0].min()), float(magnet_r[:, 0].max())],
            "y": [float(magnet_r[:, 1].min()), float(magnet_r[:, 1].max())],
            "z": [float(magnet_r[:, 2].min()), float(magnet_r[:, 2].max())],
        },
        "workspace_box_m": {
            "min": np.asarray(DEFAULT_LIMITS.workspace_xyz_min_m).tolist(),
            "max": np.asarray(DEFAULT_LIMITS.workspace_xyz_max_m).tolist(),
        },
    }
    print("[forward_model_consistency]", json.dumps(report, indent=1))
    (OUT_DIR / "forward_model_consistency_report.json").write_text(json.dumps(report, indent=1))
    np.savez(OUT_DIR / "forward_model_consistency_arrays.npz",
              tip_err_mm=tip_err_mm, magnet_r=magnet_r, tcp_margin=tcp_margin, solve_success=solve_success)
    print(f"[forward_model_consistency] DONE -> {OUT_DIR / 'forward_model_consistency_report.json'}")


if __name__ == "__main__":
    main()
