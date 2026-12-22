"""Phase 5C audit, Section 2 -- establish one trustworthy competency
benchmark for `fixed_target_regulation`, independently re-derived (not
re-read from the original Phase 5C JSON), with every input made
explicit, and an explicit success criterion defined BEFORE any learned
controller is evaluated against it.

Does not modify `phase5c_tdmpc2/envs/benchmark_tasks.py`, the teacher
baseline, or any production controller. Reuses them unmodified and reads
their outputs with additional, more granular logging than the original
Phase 5C scripts recorded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.delay_model import CONTROL_PERIOD_S, DELAY_SAMPLES_JOINTS
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.baselines import AnalyticalLinearizedMPCBaseline
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 30

# Reused, not invented: Phase 5B's own curriculum (`models/curriculum.py`,
# Stage A) already established a mean-tracking-error success threshold of
# 10.0mm among completed (non-violating) episodes. No prior "dwell"
# criterion existed anywhere in this codebase; this audit defines one
# explicitly, as half of the existing episode-wide threshold, rather than
# leaving "success" undefined as the original Phase 5C did.
STAGE_A_MEAN_TRACKING_THRESHOLD_MM = 10.0
DWELL_WINDOW_TICKS = 5
DWELL_THRESHOLD_MM = 5.0


def check_no_production_controller_import():
    """Executable check that the Phase 5C 'teacher' baseline module does
    not import the deployed `proper_research.controllers.mpc_delay_aware`
    package -- confirms the teacher is a separate analytical baseline,
    not an accidental alias for the deployed delay-aware QP controller."""
    import proper_research.learning.phase5a_tdmpc2.models.baselines as baselines_mod
    src_path = Path(baselines_mod.__file__)
    src = src_path.read_text()
    uses_production_controller = "controllers.mpc_delay_aware" in src or "controllers import mpc_delay_aware" in src
    return {"module": str(src_path), "imports_deployed_qp_controller": uses_production_controller}


def main():
    report = {}

    # --- 1. Teacher identity check ---
    report["teacher_identity_check"] = check_no_production_controller_import()

    # --- 2. Explicit task/environment parameters, logged before any run ---
    tasks = build_benchmark_tasks(segment_len=SEGMENT_LEN)
    task = tasks["fixed_target_regulation"]
    ref = task["reference"]

    env = GuidewireTrackingEnv(reference_override=ref, max_steps=SEGMENT_LEN, reward_version="v2")
    obs, _ = env.reset(seed=0)
    raw_env = env._env._env  # FreeSpaceMPCEnv
    acc = raw_env.accumulator
    plant = raw_env.plant

    state7_0 = np.concatenate([acc.q_phys(), [acc.L]])
    task_info = env.get_task_info()
    sol0 = plant.solve(state7_0, commit=False, reuse_cache=True)

    report["environment_parameters"] = {
        "control_period_s_outer_tick": CONTROL_PERIOD_S,
        "delay_samples_joints": DELAY_SAMPLES_JOINTS,
        "episode_length_ticks": SEGMENT_LEN,
        "episode_length_s": SEGMENT_LEN * CONTROL_PERIOD_S,
        "reward_bearing_ticks": SEGMENT_LEN - 1,
        "frame_convention": "all positions are *_rel_base_m: Cartesian position relative to the beam base, expressed in the robot base frame (confirmed from observation_types.py field naming, consistently reused end-to-end)",
        "initial_state7_q_phys_rad_and_L_m": state7_0.tolist(),
        "initial_tip_position_base_frame_m": sol0.tip_base_m.tolist(),
        "initial_command_queue_action_window_history_shape": list(env._env._env.__dict__.get("action_history", np.zeros((0,))).shape) if hasattr(raw_env, "action_history") else "see delay_accumulator c_hist below",
        "initial_delay_accumulator_c_hist_len": len(acc.c_hist),
        "target_desired_tip_base_frame_m": None if task_info.desired_tip_rel_base_m is None else task_info.desired_tip_rel_base_m.tolist(),
        "target_reference_preview_present": task_info.reference_preview_rel_base_m is not None,
        "action_space_low": env.action_space.low.tolist(),
        "action_space_high": env.action_space.high.tolist(),
        "actuator_limits_joint_velocity_rad_s": DEFAULT_LIMITS.joint_velocity_limit_rad_s,
        "actuator_limits_insertion_rate_m_s": DEFAULT_LIMITS.insertion_rate_limit_m_s,
    }

    # --- 3. Independent re-derivation of the teacher's closed-loop run, full per-tick log ---
    teacher = AnalyticalLinearizedMPCBaseline(horizon=5, seed=0)
    teacher.reset()
    per_tick = []
    terminated = truncated = False
    tick = 0
    while not (terminated or truncated):
        action = teacher.act(env)
        obs, r, terminated, truncated, info = env.step(action)
        acc_now = raw_env.accumulator
        state7_now = np.concatenate([acc_now.q_phys(), [acc_now.L]])
        sol_now = plant.solve(state7_now, commit=False, reuse_cache=True)
        tracking_err_mm = info.get("tracking_error_mm")
        per_tick.append({
            "tick": tick,
            "action": action.tolist(),
            "state7": state7_now.tolist(),
            "tip_base_frame_m": sol_now.tip_base_m.tolist(),
            "tracking_error_mm": tracking_err_mm,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        })
        tick += 1

    tracking_errs = [p["tracking_error_mm"] for p in per_tick if p["tracking_error_mm"] is not None]
    final_err = tracking_errs[-1] if tracking_errs else None
    mean_err = float(np.mean(tracking_errs)) if tracking_errs else None
    dwell_errs = tracking_errs[-DWELL_WINDOW_TICKS:] if len(tracking_errs) >= DWELL_WINDOW_TICKS else tracking_errs
    dwell_mean_err = float(np.mean(dwell_errs)) if dwell_errs else None

    reproduced = {
        "n_ticks_run": tick,
        "terminated": terminated,
        "truncated": truncated,
        "mean_tracking_error_mm": mean_err,
        "final_tracking_error_mm": final_err,
        "dwell_window_ticks": DWELL_WINDOW_TICKS,
        "dwell_mean_tracking_error_mm": dwell_mean_err,
        "matches_original_section3_1p55mm_final_error": (final_err is not None and abs(final_err - 1.5512995387597643) < 1e-6),
        "matches_original_section3_5p74mm_mean_error": (mean_err is not None and abs(mean_err - 5.743454743800395) < 1e-6),
    }

    # --- 4. Explicit, pre-declared success criteria, applied and reported separately ---
    criteria = {
        "constraint_survival": {
            "definition": "episode truncated (reached episode_length_ticks) rather than terminated early from a constraint violation",
            "pass": bool(truncated and not terminated),
        },
        "task_success_stage_a_precedent": {
            "definition": f"mean tracking error over the full episode <= {STAGE_A_MEAN_TRACKING_THRESHOLD_MM}mm (Phase 5B Stage A's own already-established curriculum threshold, models/curriculum.py)",
            "mean_tracking_error_mm": mean_err,
            "pass": bool(mean_err is not None and mean_err <= STAGE_A_MEAN_TRACKING_THRESHOLD_MM),
        },
        "dwell_settling_newly_defined": {
            "definition": f"mean tracking error over the final {DWELL_WINDOW_TICKS} ticks <= {DWELL_THRESHOLD_MM}mm (newly defined for this audit; no prior dwell criterion existed anywhere in this codebase)",
            "dwell_mean_tracking_error_mm": dwell_mean_err,
            "pass": bool(dwell_mean_err is not None and dwell_mean_err <= DWELL_THRESHOLD_MM),
        },
    }

    report["reproduction"] = reproduced
    report["success_criteria"] = criteria
    report["per_tick_log"] = per_tick

    with open(OUT_DIR / "section2_benchmark_verification.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(json.dumps({k: v for k, v in report.items() if k != "per_tick_log"}, indent=2, default=str))
    print(f"\nSaved {OUT_DIR / 'section2_benchmark_verification.json'}")


if __name__ == "__main__":
    main()
