"""Latency benchmark (2026-12-07 directive, Phase 2/6/7): measures the
full-geometry-conditioned model's geometry-ENCODING time separately from
its per-query feature+inference time, and compares both against the
existing geometry-blind model's inference time and a live nonlinear
beam solve -- directly answering "is the cached-embedding deployment
path actually cheap enough," not just "does the cached path match the
full forward numerically" (already checked in-code when the model was
built).

Three numbers, deliberately kept separate (never summed into one
misleading "total"), per the first (6-point) directive's explicit
correction about schedule-build vs. live per-tick timing:

1. ``geometry_encoding_s``: ONE-TIME cost per vessel (run once when a
   geometry is loaded, reused for every subsequent query against it).
2. ``per_query_inference_s``: repeated cost per (q, insertion) query,
   GIVEN an already-cached embedding -- this is what a live controller
   actually pays on every tick.
3. ``live_nonlinear_solve_s``: the authoritative nonlinear solve this
   whole surrogate exists to avoid, for scale.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.feature_schema import BeamBaseFrame
from proper_research.learning.geometry_jacobian_model import GeometryJacobianModel, assemble_geometry_input_row
from proper_research.learning.jacobian_model import MLPJacobianModel
from proper_research.learning.vessel_geometry import build_vessel_geometry_cache
from proper_research.planning.vessel_context import build_vessel_planning_context


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-geometry-checkpoint", type=Path, required=True)
    parser.add_argument("--geometry-blind-checkpoint", type=Path, required=True)
    parser.add_argument("--lumen-file", type=str, default="vessel_lumen_robot_frame_NEW_2026-11-24.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    exp_cfg, bundle, controller_pack, out_root, lumen_C, lumen_R, prov = build_vessel_planning_context(
        lumen_file=args.lumen_file, insertion_max_m=args.insertion_max_m, plant_contact=True,
    )
    model_sim = controller_pack["plant_model_owned"]
    adapter = controller_pack["plant_joint_adapter"]
    base_frame = BeamBaseFrame.from_model(model_sim)

    full_model = GeometryJacobianModel.load(args.full_geometry_checkpoint)
    blind_model = MLPJacobianModel.load(args.geometry_blind_checkpoint)

    # 1. Geometry encoding -- one-time per vessel.
    t_encode = []
    for _ in range(10):
        t0 = time.perf_counter()
        cache = build_vessel_geometry_cache(lumen_C, lumen_R, base_frame)
        embedding = full_model.encode_geometry_only(cache)
        t_encode.append(time.perf_counter() - t0)

    rng = np.random.default_rng(0)
    # NOTE: len(CHEAP_INPUT_FEATURE_NAMES) is the number of NAMED feature
    # blocks (10), not the flattened dimension count (61, since e.g.
    # q_joint_rad alone is 6-dim) -- using the model's own recorded
    # cheap_dim avoids repeating that exact bug (already caught once in
    # compare_geometry_jacobian_schedules.py).
    cheap_dim = full_model.cheap_dim
    fake_cheap_rows = rng.normal(size=(args.n_queries, cheap_dim))

    # 2a. Per-query inference, full-geometry model, CACHED embedding path.
    t0 = time.perf_counter()
    for row in fake_cheap_rows:
        full_model.predict_jacobian_from_embedding(row, embedding)
    t_full_cached_total = time.perf_counter() - t0

    # 2b. Per-query inference, geometry-blind model (no geometry cost at all).
    t0 = time.perf_counter()
    for row in fake_cheap_rows:
        blind_model.predict_jacobian(row[None, :])
    t_blind_total = time.perf_counter() - t0

    # 2c. For contrast: the full-forward (NOT cached) path, repeating the
    # geometry-encoder forward pass on EVERY query -- what you would pay
    # if you (incorrectly) treated this like a stateless per-sample model.
    t0 = time.perf_counter()
    for row in fake_cheap_rows[:20]:  # bounded: this path is known to be much slower
        full_row = assemble_geometry_input_row(cache, row)
        full_model.predict_jacobian(full_row[None, :])
    t_full_uncached_total = time.perf_counter() - t0

    # 3. Live nonlinear solve, for scale (bounded to a handful of fresh
    # solves -- each is expensive by construction).
    t_live = []
    for i in range(5):
        p7 = np.zeros(7)
        p7[6] = 0.05 + 0.01 * i
        t0 = time.perf_counter()
        adapter.forward_output(p7, commit=True)
        t_live.append(time.perf_counter() - t0)

    result = {
        "geometry_encoding_s": {"mean": float(np.mean(t_encode)), "all": t_encode},
        "per_query_inference_s_cached_embedding": {
            "mean": t_full_cached_total / args.n_queries, "n_queries": args.n_queries,
        },
        "per_query_inference_s_geometry_blind": {
            "mean": t_blind_total / args.n_queries, "n_queries": args.n_queries,
        },
        "per_query_inference_s_full_UNCACHED_path": {
            "mean": t_full_uncached_total / 20, "n_queries": 20,
            "note": "re-runs the geometry encoder on every query -- NOT the deployable path, shown only for contrast",
        },
        "live_nonlinear_solve_s": {"mean": float(np.mean(t_live)), "all": t_live},
        "speedup_cached_vs_live": float(np.mean(t_live)) / (t_full_cached_total / args.n_queries),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
