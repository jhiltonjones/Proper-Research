"""Phase 6, Section 12a -- bounded search for more nearby bistable configurations.

Looks for 1-2 more configurations near base config 37 (the confirmed
bifurcation case, Section 8) that also show genuine branch hysteresis, to
support held-out continuation sequences "from nearby configurations" in
Section 12's branch-aware evaluation. Bounded: a handful of candidate
configs, each checked with a coarse (11-point) forward/reverse
warm-started continuation sweep -- the same detector used in Section 8,
just coarser to keep this search cheap.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant, point_base_to_r

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
L_FIXED_M = 0.0475
STANDOFF_MIN_MM, STANDOFF_MAX_MM = 180.0, 280.0
N_CANDIDATES = 5
N_DIRECTIONS_PER_CANDIDATE = 2
SWEEP_POINTS = 11
RNG_SEED = 7


def in_band_fk(plant, q):
    state7 = np.concatenate([q, [L_FIXED_M]])
    p7 = plant.p7_from_state7(state7)
    magnet_pos_base = plant.base_frame.point_to_base(p7[0:3])
    standoff_mm = float(np.linalg.norm(magnet_pos_base) * 1000.0)
    return STANDOFF_MIN_MM <= standoff_mm <= STANDOFF_MAX_MM, standoff_mm


def continuation_sweep(plant, q_a, q_b, n_points):
    ts = np.linspace(0, 1, n_points)
    out = []
    for t in ts:
        q_t = q_a + t * (q_b - q_a)
        res = plant.solve(np.concatenate([q_t, [L_FIXED_M]]), commit=True)
        out.append((float(t), res.tip_base_m.copy() * 1000.0))
    return out


def detect_hysteresis(plant_fwd_class, q_a, q_b, n_points):
    plant_f = plant_fwd_class()
    fwd = continuation_sweep(plant_f, q_a, q_b, n_points)
    plant_r = plant_fwd_class()
    rev = continuation_sweep(plant_r, q_b, q_a, n_points)[::-1]  # re-order to increasing t
    gap_at_0 = float(np.linalg.norm(fwd[0][1] - rev[0][1]))
    gap_at_1 = float(np.linalg.norm(fwd[-1][1] - rev[-1][1]))
    max_jump_fwd = float(np.max(np.linalg.norm(np.diff([p[1] for p in fwd], axis=0), axis=1)))
    return {"gap_at_0_mm": gap_at_0, "gap_at_1_mm": gap_at_1, "max_single_step_jump_mm": max_jump_fwd}


def main():
    t0 = time.time()
    base = json.load(open(OUT_DIR / "section3_base_configs.json"))
    b37 = next(b for b in base if b["base_config_id"] == 37)
    q37 = np.array(b37["q_rad"])

    plant_probe = NonlinearFreeSpacePlant()
    rng = np.random.default_rng(RNG_SEED)
    candidates = []
    n_solves = 1  # q37 itself, already known/reused (no new solve needed for it, but count the band check)
    attempts = 0
    while len(candidates) < N_CANDIDATES and attempts < 60:
        attempts += 1
        dq = rng.uniform(-0.05, 0.05, size=6)
        q_cand = q37 + dq
        ok, standoff = in_band_fk(plant_probe, q_cand)
        if ok:
            candidates.append({"q_rad": q_cand.tolist(), "standoff_mm": standoff, "dq_norm": float(np.linalg.norm(dq))})
    print(f"found {len(candidates)} in-band candidates after {attempts} FK-only attempts (0 solves)")

    results = {"base_config_37_q": q37.tolist(), "candidates": []}
    for i, cand in enumerate(candidates):
        q_cand = np.array(cand["q_rad"])
        cand_result = {"candidate_idx": i, "q_rad": cand["q_rad"], "standoff_mm": cand["standoff_mm"],
                       "dq_norm": cand["dq_norm"], "directions": []}
        for d in range(N_DIRECTIONS_PER_CANDIDATE):
            direction = rng.normal(size=6)
            direction = direction / np.linalg.norm(direction) * 0.008  # same per-tick scale as Section 3 pairs
            q_other = q_cand + direction
            hyst = detect_hysteresis(NonlinearFreeSpacePlant, q_cand, q_other, SWEEP_POINTS)
            n_solves += 2 * SWEEP_POINTS
            cand_result["directions"].append({
                "direction_idx": d, "q_other_rad": q_other.tolist(), **hyst,
            })
            is_bistable = hyst["gap_at_0_mm"] > 2.0 or hyst["gap_at_1_mm"] > 2.0
            print(f"candidate {i} direction {d}: gap@0={hyst['gap_at_0_mm']:.2f}mm "
                  f"gap@1={hyst['gap_at_1_mm']:.2f}mm max_jump={hyst['max_single_step_jump_mm']:.2f}mm "
                  f"{'BISTABLE' if is_bistable else 'smooth'}")
        results["candidates"].append(cand_result)

    wall_s = time.time() - t0
    results["meta"] = {"n_solves": n_solves, "wall_s": wall_s}
    print(f"total new solves: {n_solves}, wall time: {wall_s:.1f}s")

    with open(OUT_DIR / "section12a_bistability_search.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved section12a_bistability_search.json")


if __name__ == "__main__":
    main()
