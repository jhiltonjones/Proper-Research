"""Phase 3E Parts 1-3: three-way comparison (offline-planner model-call,
RL-simulator model-call, hardware camera) at representative ticks of the
2026-11-24 rect13x19p5 hardware run, plus the plan's own stored
achieved_position_m self-check.

Confirms/refutes: are the offline planner's and RL simulator's
model-construction paths numerically identical (via their shared
planning_context.build_planning_context() entry point, plant_contact=True
vs False), and where (if anywhere) do they diverge from the camera.

Run: python -m proper_research.learning.phase3a_sim.scripts.diag_phase3e_three_way
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3e_model_reconciliation")
RUN_DIR = "close_loop_logs/condition_A_mpc_N15_rect13x19p5_L035mm_2026-11-24_20261123T141140Z"
PLAN_DIR = "plans/rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24/time_parameterized_configuration_path"
TICKS = {"initial": 0, "early_bend": 60, "moderate_bend": 120, "max_bend_tick172": 172,
         "return": 230, "final": 300}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        from proper_research.learning.experiment_provenance import resolve_experiment

    models = {}
    for pc in [True, False]:
        with contextlib.redirect_stdout(buf):
            prov, exp_cfg, bundle, cpack = resolve_experiment(plant_contact=pc)
        models[pc] = {"model": cpack["plant_model_owned"], "adapter": cpack["plant_joint_adapter"]}

    rows = list(csv.DictReader(open(f"{RUN_DIR}/tip_trajectory.csv")))
    plan = np.load(f"{PLAN_DIR}/time_parameterized_configuration_path.npz")

    def solve(pc: bool, state7: np.ndarray) -> np.ndarray:
        with contextlib.redirect_stdout(buf):
            res = models[pc]["model"].solve(state7, commit=False, reuse_cache=False)
        return np.asarray(res.tip, dtype=float), bool(res.info.get("success", False)), int(res.info.get("nit", -1))

    report = {"construction_identity_check": {}, "ticks": {}, "plan_self_check": {}}

    # --- construction identity: A (plant_contact=True, "offline planner's
    # own model") vs B (plant_contact=False, "RL simulator") at the max-bend
    # tick, which is enough to establish/refute numerical identity given
    # both share identical m_body/E/base already confirmed via attribute dump.
    r172 = rows[172]
    q172 = [float(r172[f"q{j}"]) for j in range(1, 7)]
    L172 = float(r172["insertion_m"])
    state7_172 = np.array(q172 + [L172])
    tipA, okA, nA = solve(True, state7_172)
    tipB, okB, nB = solve(False, state7_172)
    report["construction_identity_check"] = {
        "tip_A_plant_contact_true": tipA.tolist(),
        "tip_B_plant_contact_false": tipB.tolist(),
        "max_abs_diff_m": float(np.abs(tipA - tipB).max()),
        "identical_to_1e-6m": bool(np.abs(tipA - tipB).max() < 1e-6),
    }

    for name, i in TICKS.items():
        r = rows[i]
        q = [float(r[f"q{j}"]) for j in range(1, 7)]
        L = float(r["insertion_m"])
        state7 = np.array(q + [L])
        measured = np.array([float(r["tip_x_m"]), float(r["tip_y_m"]), float(r["tip_z_m"])])
        tipA, okA, nA = solve(True, state7)
        tipB, okB, nB = solve(False, state7)
        report["ticks"][name] = {
            "tick": i, "ref_index": int(r["ref_index"]), "insertion_mm": L * 1000,
            "A_offline_planner_model_tip_m": tipA.tolist(),
            "A_success": okA, "A_nit": nA,
            "B_rl_simulator_model_tip_m": tipB.tolist(),
            "B_success": okB, "B_nit": nB,
            "C_camera_measured_tip_m": measured.tolist(),
            "err_A_vs_C_mm": ((tipA - measured) * 1000).tolist(),
            "err_B_vs_C_mm": ((tipB - measured) * 1000).tolist(),
            "err_A_vs_B_mm": ((tipA - tipB) * 1000).tolist(),
        }

    # --- plan's own stored achieved_position_m vs A/B at the same state
    sample_idx = [0, 60, 120, 172, 230, 279]
    plan_check = []
    for si in sample_idx:
        state7 = plan["state"][si]
        tipA, _, _ = solve(True, state7)
        tipB, _, _ = solve(False, state7)
        plan_check.append({
            "plan_sample_index": si,
            "plan_desired_position_m": plan["desired_position_m"][si].tolist(),
            "plan_stored_achieved_position_m": plan["achieved_position_m"][si].tolist(),
            "plan_stored_position_error_m": float(plan["position_error_m"][si]),
            "A_fresh_resolve_tip_m": tipA.tolist(),
            "B_fresh_resolve_tip_m": tipB.tolist(),
            "A_vs_plan_stored_achieved_mm": float(np.linalg.norm(tipA - plan["achieved_position_m"][si]) * 1000),
            "B_vs_plan_stored_achieved_mm": float(np.linalg.norm(tipB - plan["achieved_position_m"][si]) * 1000),
        })
    report["plan_self_check"] = plan_check

    # --- is insertion genuinely measured or reconstructed from the command
    # accumulator? inspect path_follow.jsonl for independent fields.
    import itertools
    with open(f"{RUN_DIR}/path_follow.jsonl") as f:
        pf_rows = [json.loads(l) for l in itertools.islice(f, 0, 400)]
    ins_fields = sorted({k for r in pf_rows for k in r if "insert" in k.lower()})
    report["insertion_measurement_fields_in_path_follow_jsonl"] = ins_fields
    r0 = pf_rows[0]
    report["insertion_field_values_tick0"] = {k: r0.get(k) for k in ins_fields}

    (OUT_DIR / "phase3e_three_way_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
