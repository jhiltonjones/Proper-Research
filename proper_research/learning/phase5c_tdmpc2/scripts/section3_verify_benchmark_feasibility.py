"""Phase 5C Section 3 -- verify each of the 4 frozen benchmark tasks is
genuinely feasible: run an INDEPENDENT (non-learned) analytical
controller, `AnalyticalLinearizedMPCBaseline`, closed-loop on the real,
corrected nonlinear simulator for each task and check it tracks with no
constraint violation. This is the directive's explicit verification
method ("verify feasibility using an independent analytical controller
and the corrected nonlinear simulator"), not a theoretical argument.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.baselines import AnalyticalLinearizedMPCBaseline
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def verify_one(name: str, reference, segment_len: int) -> dict:
    env = GuidewireTrackingEnv(reference_override=reference, max_steps=segment_len)
    ctrl = AnalyticalLinearizedMPCBaseline(horizon=5)
    obs, info = env.reset(seed=0)
    ctrl.reset()
    terminated = truncated = False
    tracking_errs = []
    while not (terminated or truncated):
        a = ctrl.act(env)
        obs, r, terminated, truncated, info = env.step(a)
        if info.get("tracking_error_mm") is not None:
            tracking_errs.append(float(info["tracking_error_mm"]))
    return {
        "name": name, "n_ticks": len(tracking_errs), "terminated": bool(terminated), "truncated": bool(truncated),
        "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
        "final_tracking_error_mm": float(tracking_errs[-1]) if tracking_errs else None,
        "max_tracking_error_mm": float(np.max(tracking_errs)) if tracking_errs else None,
        "feasible": bool(truncated and not terminated),
    }


def main():
    tasks = build_benchmark_tasks(segment_len=30)
    results = {}
    for name, t in tasks.items():
        print(f"Verifying {name}...", flush=True)
        results[name] = verify_one(name, t["reference"], t["reference"].desired_position_m.shape[0])
        print(json.dumps(results[name], indent=2), flush=True)

    with open(OUT_DIR / "section3_feasibility_verification.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'section3_feasibility_verification.json'}")


if __name__ == "__main__":
    main()
