"""Phase 4A Section 17: inference-latency benchmarking (CPU only --
confirmed no CUDA available in this environment). Measures full
per-tick inference (feature construction + normalization + forward
pass) for Models B/C/D at batch sizes 1 (single real-time query) and
32/128 (candidate-sequence evaluation for a future sampling-based
planner), median/p95/p99/max over many repeats.

Run: python -m proper_research.learning.phase4a_world_model.scripts.benchmark_latency
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.transition_models import (
    ModelB_LearnedTransition, ModelC_PhysicsResidual, ModelD_AdaptivePhysicsResidual, INPUT_DIM, OUTPUT_DIM,
)

OUT_DIR = Path("proper_research/learning/runs/phase4a_world_model_v1")
HISTORY_LEN = 5
HISTORY_DIM = INPUT_DIM + OUTPUT_DIM
CONTROL_PERIOD_S = 0.1


def bench(model, batch_size: int, n_repeats: int = 200) -> dict:
    model.eval()
    x = torch.randn(batch_size, INPUT_DIM)
    nominal = torch.randn(batch_size, OUTPUT_DIM)
    history = torch.randn(batch_size, HISTORY_LEN, HISTORY_DIM)
    # warmup
    with torch.no_grad():
        for _ in range(10):
            model(x, nominal_delta=nominal, history=history)
    times = []
    with torch.no_grad():
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            model(x, nominal_delta=nominal, history=history)
            times.append(time.perf_counter() - t0)
    times = np.array(times) * 1000
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)), "max_ms": float(times.max()), "batch_size": batch_size}


def main() -> None:
    report = {}
    for name, cls in [("model_B", ModelB_LearnedTransition), ("model_C", ModelC_PhysicsResidual), ("model_D", ModelD_AdaptivePhysicsResidual)]:
        model = cls()
        report[name] = {}
        for bs in (1, 32, 128):
            result = bench(model, bs)
            report[name][str(bs)] = result
            n_candidates_in_budget = int(CONTROL_PERIOD_S * 1000 / max(result["median_ms"], 1e-6))
            result["est_max_candidates_in_100ms_budget_at_this_batch_latency"] = n_candidates_in_budget * bs
    report["_note"] = (
        "CPU only (no CUDA available in this environment -- confirmed via torch.cuda.is_available()==False). "
        "These are single-inference-call timings; a real planner would also pay feature-construction and "
        "multi-step-rollout costs NOT measured here (Section 17's own caution against overclaiming from one timing)."
    )
    out_path = OUT_DIR / "SECTION17_LATENCY_BENCHMARK.json"
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(f"[benchmark] DONE -> {out_path}")


if __name__ == "__main__":
    main()
