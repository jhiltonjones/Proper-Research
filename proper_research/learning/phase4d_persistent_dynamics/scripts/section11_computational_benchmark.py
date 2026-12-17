"""Phase 4D Section 11 -- computational readiness benchmarks for BP/DP.
CPU timing (this machine, single-threaded PyTorch inference, no GPU) --
absolute numbers are machine-dependent; relative ratios and budget-margin
conclusions are the load-bearing result, exactly as Phase 4C Section 15
framed its own numbers (reused here for the analytical/Model B/nonlinear-
solve reference rows, since those architectures and this machine are
unchanged).

Control-rate context (corrected convention, Phase 4D Section 2B): the real
production control period is 100ms (10Hz), with a stricter 70ms solver-
specific deadline inside that cadence (`controllers/mpc_delay_aware/`).
10/25/50/70/100ms are reported as the directive's explicit budget set.

Run: python -m proper_research.learning.phase4d_persistent_dynamics.scripts.section11_computational_benchmark
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4d_persistent_dynamics.models.persistent_dynamics import (
    PersistentDynamicsModel, HISTORY_INPUT_DIM,
)
from proper_research.learning.phase4a_world_model.models.transition_models import CONTEXT_DIM, INPUT_DIM

OUT_DIR = Path("proper_research/learning/runs/phase4d_persistent_dynamics_v1")
CKPT_DIR = OUT_DIR / "checkpoints"
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
N_REPEATS = 200
BUDGETS_MS = (10, 25, 50, 70, 100)
HORIZONS_FOR_ROLLOUT = (1, 15, 30)


def time_fn(fn, n_repeats: int = N_REPEATS) -> dict:
    # warmup
    for _ in range(10):
        fn()
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    a = np.array(times)
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}


def main() -> None:
    torch.set_num_threads(1)
    results = {"forward_by_batch": {}, "context_update_by_batch": {}, "rollout": {}}

    for model_name, use_nominal in [("BP", False), ("DP", True)]:
        model = PersistentDynamicsModel(use_nominal=use_nominal)
        model.load_state_dict(torch.load(CKPT_DIR / f"{model_name}_seed0.pt"))
        model.eval()
        results["forward_by_batch"][model_name] = {}
        results["context_update_by_batch"][model_name] = {}

        for B in BATCH_SIZES:
            x_in = torch.randn(B, INPUT_DIM)
            ctx = torch.randn(B, CONTEXT_DIM)
            nd = torch.randn(B, 3)

            def _fwd():
                with torch.no_grad():
                    model(x_in, nominal_delta=nd, context=ctx)
            results["forward_by_batch"][model_name][str(B)] = time_fn(_fwd)

            hist_in = torch.randn(B, HISTORY_INPUT_DIM)

            def _ctx():
                with torch.no_grad():
                    model.step_context(hist_in, ctx)
            results["context_update_by_batch"][model_name][str(B)] = time_fn(_ctx)

        results["rollout"][model_name] = {}
        for B in (1, 32):
            for H in HORIZONS_FOR_ROLLOUT:
                x_step = torch.randn(B, INPUT_DIM)
                ctx = torch.randn(B, CONTEXT_DIM)
                nd = torch.randn(B, 3)
                hist_step = torch.randn(B, HISTORY_INPUT_DIM)

                def _rollout():
                    h = ctx
                    with torch.no_grad():
                        for _ in range(H):
                            model(x_step, nominal_delta=nd, context=h)
                            h = model.step_context(hist_step, h)
                results["rollout"][model_name][f"B{B}_H{H}"] = time_fn(_rollout, n_repeats=50)

    # reference rows, reused unchanged from Phase 4C Section 15 (same machine, same architectures)
    phase4c = json.loads(Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/SECTION15_BENCHMARKS.json").read_text())
    results["reference_phase4c_section15"] = phase4c

    budget_table = {}
    for model_name in ("BP", "DP"):
        single = results["forward_by_batch"][model_name]["1"]["median_ms"] + results["context_update_by_batch"][model_name]["1"]["median_ms"]
        budget_table[model_name] = {f"{b}ms_budget_pct_used": round(single / b * 100, 4) for b in BUDGETS_MS}
    results["budget_analysis_single_tick"] = budget_table

    (OUT_DIR / "SECTION11_COMPUTATIONAL_BENCHMARK.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(budget_table, indent=1))
    print("[section11] DONE")


if __name__ == "__main__":
    main()
