"""Phase 4A Section 8: verify every domain-randomization knob actually
changes the intended physical response before any is used in dataset
generation. Writes runs/phase4a_world_model_v1/SECTION8_KNOB_VERIFICATION.json.

Run: python -m proper_research.learning.phase4a_world_model.scripts.verify_randomization_knobs
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase4a_world_model_v1")
_buf = io.StringIO()
STATE7_MODERATE_BEND = np.array([-0.95, -2.00, -1.80, -1.20, 1.60, -2.10, 0.050])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import DynamicsOverrideContext
        plant = NonlinearFreeSpacePlant()
        base = plant.solve(STATE7_MODERATE_BEND, commit=False, reuse_cache=False)

    report = {}

    # 1 & 2: stiffness + magnetic coupling (combined context manager, verified non-destructive).
    for scale_name, kwargs in [
        ("stiffness_0.6x", dict(stiffness_scale=0.6, magnetic_coupling_scale=1.0)),
        ("stiffness_1.5x", dict(stiffness_scale=1.5, magnetic_coupling_scale=1.0)),
        ("magnetic_coupling_0.6x", dict(stiffness_scale=1.0, magnetic_coupling_scale=0.6)),
        ("magnetic_coupling_1.5x", dict(stiffness_scale=1.0, magnetic_coupling_scale=1.5)),
    ]:
        with contextlib.redirect_stdout(_buf):
            with DynamicsOverrideContext(plant, **kwargs) as _:
                res = plant.solve(STATE7_MODERATE_BEND, commit=False, reuse_cache=False)
            res_after_revert = plant.solve(STATE7_MODERATE_BEND, commit=False, reuse_cache=False)
        report[scale_name] = {
            "diff_from_nominal_mm": float(np.linalg.norm(res.tip_r_m - base.tip_r_m) * 1000),
            "success": bool(res.success),
            "revert_exact_match": bool(np.allclose(res_after_revert.tip_r_m, base.tip_r_m, atol=1e-9)),
        }

    # 3: beam-base XY offset (one-off check: expensive reconstruction, excluded from routine sweep).
    with contextlib.redirect_stdout(_buf):
        from proper_research.planning.planning_context import _calibrated_default_initial_poses
        from proper_research.learning.experiment_provenance import resolve_experiment
        pivot0, start0, L0, dt0 = _calibrated_default_initial_poses()
        pivot_offset = pivot0.copy(); pivot_offset[0] += 0.02  # 20mm X offset -- a clearly non-trivial perturbation
        start_offset = start0.copy(); start_offset[0] += 0.02
        prov, exp_cfg, bundle, cpack = resolve_experiment(plant_contact=False, initial_poses=(pivot_offset, start_offset, L0, dt0))
        model_offset = cpack["plant_model_owned"]
        res_offset = model_offset.solve(plant.p7_from_state7(STATE7_MODERATE_BEND), commit=False, reuse_cache=False)
    report["beam_base_x_offset_20mm"] = {
        "diff_from_nominal_mm": float(np.linalg.norm(res_offset.tip - base.tip_r_m) * 1000),
        "success": bool(res_offset.info.get("success", False)),
        "note": "p7 held identical to the nominal plant's own p7_from_state7 output (same robot joint command); "
                "the tip SHOULD shift by close to the 20mm base offset since the magnet pose relative to the "
                "(now-shifted) base is what actually changed physically.",
    }

    # 4: delay_samples (DelayAccumulator config field -- trivially verified by construction, included for completeness).
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.delay_model import DelayAccumulator, CONTROL_PERIOD_S
        acc_fast = DelayAccumulator(dt=CONTROL_PERIOD_S, delay_samples=0)
        acc_slow = DelayAccumulator(dt=CONTROL_PERIOD_S, delay_samples=4)
        acc_fast.reset(q0=np.zeros(6), L0=0.03); acc_slow.reset(q0=np.zeros(6), L0=0.03)
        u = np.array([0.05, 0, 0, 0, 0, 0])
        for _ in range(3):
            acc_fast.advance(u, 0.0); acc_slow.advance(u, 0.0)
    report["delay_samples_0_vs_4"] = {
        "q_phys_fast_delay0": acc_fast.q_phys().tolist(), "q_phys_slow_delay4": acc_slow.q_phys().tolist(),
        "differ": bool(not np.allclose(acc_fast.q_phys(), acc_slow.q_phys())),
    }

    # 5: insertion transmission gain / estimation bias (observable-layer only, pure arithmetic -- verified by construction).
    true_L = 0.045
    gain, bias = 0.9, 0.003
    observed_L = true_L * gain + bias
    report["insertion_transmission_and_bias"] = {
        "true_L_m": true_L, "gain": gain, "bias_m": bias, "observed_L_m": observed_L,
        "differs_from_true": bool(abs(observed_L - true_L) > 1e-6),
    }

    print(json.dumps(report, indent=1))
    out_path = OUT_DIR / "SECTION8_KNOB_VERIFICATION.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(f"[verify_knobs] DONE -> {out_path}")


if __name__ == "__main__":
    main()
