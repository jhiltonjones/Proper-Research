"""Phase 6, Section 12b -- warm-started continuation sequences near the
confirmed bifurcation region (base config 37) and at a second nearby
bistable neighbor found in Section 12a.

Unlike the Section 3 dataset (explicitly a COLD-START equilibrium
dataset, retained as-is per Section 8's addendum), every step here is
warm-started from the previous converged shape (commit=True) -- the
beam's physical state persists between ticks, as it would on real
hardware, rather than being re-initialized from scratch. Each sequence
applies a CONSTANT small joint-velocity-like step every tick (not
re-randomized tick to tick), so the commanded motion is physically
coherent rather than jittery.

Generates:
  - 2 training sequences near config 37, one seeded from each of the two
    known branches there.
  - 1 step-size-robustness replay of the branch-1 sequence's own path at
    half the per-step magnitude (2x the steps), to check branch identity
    is unaffected by the discretization choice.
  - 2 held-out sequences (one per branch) at the second bistable
    neighbor found in Section 12a -- genuinely a different configuration,
    never touched during training.
  - 2 ordinary smooth-response sequences at a benign, non-bifurcating
    base configuration (reused from Section 3), for the routine-motion
    check.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase6_response_learning.scripts.section3_generate_paired_dataset import (
    magnet_pose_base,
)

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
L_FIXED_M = 0.0475
N_STEPS = 8
STEP_RAD = 0.008  # same per-tick joint-step scale as Section 3's pairs
RNG_SEED = 11


def record_state(plant, res, q):
    magnet_pos_base, dipole_dir_base, _ = magnet_pose_base(plant, np.concatenate([q, [L_FIXED_M]]))
    return {
        "q_rad": q.tolist(),
        "tip_position_base_m": res.tip_base_m.tolist(),
        "node_positions_base_m": res.node_positions_base_m.tolist(),  # diagnostic/full-shape only
        "magnet_position_base_m": magnet_pos_base.tolist(),
        "magnet_dipole_direction_base": dipole_dir_base.tolist(),
        "max_bend_deg": float(res.raw_info["max_bend"]),
    }


def run_sequence(plant, q_start, step_vec, n_steps, label):
    q = q_start.copy()
    res0 = plant.solve(np.concatenate([q, [L_FIXED_M]]), commit=True)
    states = [record_state(plant, res0, q)]
    steps = []
    for k in range(n_steps):
        q_next = q + step_vec
        res = plant.solve(np.concatenate([q_next, [L_FIXED_M]]), commit=True)
        states.append(record_state(plant, res, q_next))
        steps.append({"step_idx": k, "delta_q_rad": step_vec.tolist()})
        q = q_next
    return {"label": label, "n_steps": n_steps, "states": states, "steps": steps}


def main():
    t0 = time.time()
    base = json.load(open(OUT_DIR / "section3_base_configs.json"))
    b37 = next(b for b in base if b["base_config_id"] == 37)
    pairs = json.load(open(OUT_DIR / "section3_pairs.json"))
    q37 = np.array(b37["q_rad"])
    q37_pert = np.array(pairs[298]["q_rad"])  # the confirmed branch-2 entry point near config 37

    rng = np.random.default_rng(RNG_SEED)
    n_solves = 0
    sequences = {}

    # --- branch 1 (low bend) and branch 2 (high bend) seeds near config 37 ---
    # Branch 2's seed is reached via the SAME reverse-continuation trick as Section 8
    # (warm-started down from t=1 to t=0, never touching branch 1) so it is a genuine,
    # independently-reached equilibrium, not an invented starting shape.
    plant_b2seed = NonlinearFreeSpacePlant()
    for t in np.linspace(1, 0, 21):
        q_t = q37 + t * (q37_pert - q37)
        res = plant_b2seed.solve(np.concatenate([q_t, [L_FIXED_M]]), commit=True)
        n_solves += 1
    branch2_seed_q = q37.copy()  # same joint config as branch 1, different equilibrium (the point)
    # plant_b2seed's cache now holds the branch-2 shape AT q37; continue the sequence from here.

    step_dir = rng.normal(size=6)
    step_dir = step_dir / np.linalg.norm(step_dir) * STEP_RAD

    plant_branch1 = NonlinearFreeSpacePlant()
    seq_branch1 = run_sequence(plant_branch1, q37, step_dir, N_STEPS, "config37_branch1_train")
    n_solves += N_STEPS + 1

    seq_branch2 = run_sequence(plant_b2seed, branch2_seed_q, step_dir, N_STEPS, "config37_branch2_train")
    n_solves += N_STEPS + 1
    sequences["config37_branch1_train"] = seq_branch1
    sequences["config37_branch2_train"] = seq_branch2

    # --- step-size-robustness check: replay branch-1's path at half step, 2x steps ---
    plant_half = NonlinearFreeSpacePlant()
    seq_branch1_halfstep = run_sequence(plant_half, q37, step_dir / 2.0, N_STEPS * 2, "config37_branch1_halfstep_check")
    n_solves += N_STEPS * 2 + 1
    sequences["config37_branch1_halfstep_check"] = seq_branch1_halfstep

    # --- held-out: second bistable neighbor from Section 12a ---
    search = json.load(open(OUT_DIR / "section12a_bistability_search.json"))
    cand0 = search["candidates"][0]
    q_cand = np.array(cand0["q_rad"])
    q_cand_other = np.array(cand0["directions"][0]["q_other_rad"])  # the bistable direction

    # Section 12a found THIS candidate's hysteresis gap at t=1 (q_cand_other), not t=0 --
    # the mirror image of config 37's case. Branch A = forward warm continuation from q_cand
    # arriving at q_cand_other; branch B = an independent cold solve directly at q_cand_other
    # (a fresh plant instance, matching exactly what Section 12a's detector itself compared).
    plant_cand_fwd = NonlinearFreeSpacePlant()
    res_fwd_end = None
    for t in np.linspace(0, 1, 21):
        q_t = q_cand + t * (q_cand_other - q_cand)
        res_fwd_end = plant_cand_fwd.solve(np.concatenate([q_t, [L_FIXED_M]]), commit=True)
        n_solves += 1

    plant_cand_b2 = NonlinearFreeSpacePlant()
    res_cold = plant_cand_b2.solve(np.concatenate([q_cand_other, [L_FIXED_M]]), commit=True)
    n_solves += 1
    gap_check = float(np.linalg.norm(res_fwd_end.tip_base_m - res_cold.tip_base_m) * 1000.0)
    print(f"held-out neighbor branch gap check (should be large, matches Section 12a's "
          f"{search['candidates'][0]['directions'][0]['gap_at_1_mm']:.1f}mm): {gap_check:.1f}mm")

    cand_branch1_seed_q = q_cand_other.copy()
    cand_branch2_seed_q = q_cand_other.copy()  # same q, different equilibrium (plant_cand_fwd vs plant_cand_b2 caches)

    step_dir2 = rng.normal(size=6)
    step_dir2 = step_dir2 / np.linalg.norm(step_dir2) * STEP_RAD
    seq_cand_branch1 = run_sequence(plant_cand_fwd, cand_branch1_seed_q, step_dir2, N_STEPS, "neighbor_branch1_heldout")
    n_solves += N_STEPS
    seq_cand_branch2 = run_sequence(plant_cand_b2, cand_branch2_seed_q, step_dir2, N_STEPS, "neighbor_branch2_heldout")
    n_solves += N_STEPS
    sequences["neighbor_branch1_heldout"] = seq_cand_branch1
    sequences["neighbor_branch2_heldout"] = seq_cand_branch2

    # --- ordinary smooth-response sequences (routine-motion check, item 5) ---
    benign_ids = [0, 10]
    for bid in benign_ids:
        b = next(x for x in base if x["base_config_id"] == bid)
        q_benign = np.array(b["q_rad"])
        step_dir_b = rng.normal(size=6)
        step_dir_b = step_dir_b / np.linalg.norm(step_dir_b) * STEP_RAD
        plant_benign = NonlinearFreeSpacePlant()
        seq = run_sequence(plant_benign, q_benign, step_dir_b, N_STEPS, f"ordinary_config{bid}")
        n_solves += N_STEPS + 1
        sequences[f"ordinary_config{bid}"] = seq

    wall_s = time.time() - t0
    out = {"sequences": sequences, "meta": {"n_solves": n_solves, "wall_s": wall_s, "n_steps_per_sequence": N_STEPS, "step_rad": STEP_RAD}}
    with open(OUT_DIR / "section12b_continuation_sequences.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"n_solves={n_solves} wall_s={wall_s:.1f}")
    for name, seq in sequences.items():
        tips = np.array([s["tip_position_base_m"] for s in seq["states"]]) * 1000.0
        bends = [s["max_bend_deg"] for s in seq["states"]]
        print(f"{name}: n_states={len(seq['states'])} tip_start_mm={np.round(tips[0],1)} "
              f"tip_end_mm={np.round(tips[-1],1)} bend_start={bends[0]:.1f} bend_end={bends[-1]:.1f}")
    print("saved section12b_continuation_sequences.json")


if __name__ == "__main__":
    main()
