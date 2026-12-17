"""Phase 4C Section 6 -- PILOT extended-insertion transition dataset
(~5,200 target, ~400/band across 13 5mm bands spanning 25-90mm), generated
BEFORE any commitment to the full ~104k campaign. Reuses Phase 4A's
Phase4AWorldModelEnv/Phase4ATransition machinery unchanged; only the
initial/target insertion and trajectory-family mix are new. Bins every
transition by its PRE-ACTION TRUE SIMULATED insertion (privileged.
true_insertion_m), never by an episode's nominal/target label, so
boundary-crossing transitions land in whichever band they actually occurred.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section6_pilot_dataset
"""
from __future__ import annotations

import contextlib
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np

from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import (
    ENVIRONMENT_A_NOMINAL,
)
from proper_research.learning.phase4a_world_model.envs.observation_types import Phase4ATransition
from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
from proper_research.learning.phase4a_world_model.scripts.generate_transition_dataset import (
    smooth_curve_action, make_smooth_curve_params, orientation_sweep_action,
)

OUT_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/pilot")
OUT_DIR.mkdir(parents=True, exist_ok=True)
_buf = io.StringIO()

BAND_EDGES_MM = list(range(25, 91, 5))  # 25,30,...,90 -> 13 bands
BANDS = list(zip(BAND_EDGES_MM[:-1], BAND_EDGES_MM[1:]))
INSERTION_RATE_LIMIT = 2.0e-3
DT = 0.1


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def insertion_ramp_action(sign: float, scale: float = 0.8) -> np.ndarray:
    u = np.zeros(7)
    u[6] = sign * INSERTION_RATE_LIMIT * scale
    return u


def build_episode_plan() -> list[dict]:
    """Returns a list of episode specs: family, target_initial_insertion_m,
    n_ticks, and any family-specific params placeholder (filled per-episode
    with a seeded RNG)."""
    plan = []
    eid = 0
    # 1. insertion ramps: wide sweeps for boundary-crossing coverage, start
    #    points spread across the whole range, EACH WAY (extend/retract).
    ramp_starts_mm = [25, 35, 45, 55, 65, 75]
    for start_mm in ramp_starts_mm:
        for sign, n_ticks in ((+1.0, 150), (-1.0, 150)):
            plan.append({"id": eid, "family": "insertion_ramp", "start_mm": start_mm, "sign": sign, "n_ticks": n_ticks})
            eid += 1
    # 2. orientation sweeps, fixed-ish insertion within each band (2/band)
    for lo, hi in BANDS:
        for rep in range(2):
            plan.append({"id": eid, "family": "orientation_sweep", "start_mm": (lo + hi) / 2.0, "n_ticks": 100})
            eid += 1
    # 3. smooth multi-joint curves, within each band (1/band)
    for lo, hi in BANDS:
        plan.append({"id": eid, "family": "smooth_curve", "start_mm": (lo + hi) / 2.0, "n_ticks": 100})
        eid += 1
    # 4. random-init explore, within each band (1/band)
    for lo, hi in BANDS:
        plan.append({"id": eid, "family": "random_init_explore", "start_mm": (lo + hi) / 2.0, "n_ticks": 100})
        eid += 1
    return plan


def generate_episode(env: Phase4AWorldModelEnv, spec: dict, seed: int) -> tuple[list[Phase4ATransition], dict]:
    rng = np.random.default_rng(seed)
    obs, priv, task = _quiet(env.reset, seed=seed, dynamics_config=ENVIRONMENT_A_NOMINAL, dynamics_family="A_nominal")
    env._env.accumulator.L = float(spec["start_mm"] / 1000.0)
    obs, priv, task = _quiet(env._build_observation)

    if spec["family"] == "random_init_explore":
        perturb = rng.normal(scale=0.15, size=6)
        env._env.accumulator.c_hist[0] = env._env.accumulator.c_hist[0] + perturb
        obs, priv, task = _quiet(env._build_observation)

    curve_params = make_smooth_curve_params(rng) if spec["family"] in ("smooth_curve", "random_init_explore") else None
    sweep_params = {"phase5": rng.uniform(0, 2 * np.pi), "phase6": rng.uniform(0, 2 * np.pi)} if spec["family"] == "orientation_sweep" else None

    transitions = []
    n_solver_failures = 0
    termination_reason = "none"
    t_elapsed = 0.0
    for k in range(spec["n_ticks"]):
        if spec["family"] == "insertion_ramp":
            action = insertion_ramp_action(spec["sign"])
        elif spec["family"] == "orientation_sweep":
            action = orientation_sweep_action(t_elapsed, sweep_params)
        else:
            action = smooth_curve_action(t_elapsed, rng, **curve_params)

        prev_obs, prev_priv, prev_task = obs, priv, task
        result = _quiet(env.step, action)
        obs, priv, task = result.observable, result.privileged, result.task
        if not priv.solver_success:
            n_solver_failures += 1
        transitions.append(Phase4ATransition(
            episode_id=spec["id"], tick=k, observable=prev_obs, privileged=prev_priv, task=prev_task,
            action=np.asarray(env._env.previous_input, dtype=float).copy(), next_observable=obs, next_privileged=priv,
            terminated=result.terminated, truncated=result.truncated, dynamics_family="A_nominal",
        ))
        t_elapsed += DT
        if result.terminated:
            termination_reason = result.info.get("termination_reason", "unknown")
            break
        if result.truncated:
            termination_reason = "truncated_max_steps"
            break

    meta = {
        "episode_id": spec["id"], "seed": seed, "trajectory_family": spec["family"],
        "start_mm": spec["start_mm"], "n_ticks_generated": len(transitions),
        "n_solver_failures": n_solver_failures, "termination_reason": termination_reason,
    }
    return transitions, meta


def band_index(true_insertion_m: float) -> int | None:
    mm = true_insertion_m * 1000.0
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= mm < hi or (i == len(BANDS) - 1 and abs(mm - hi) < 1e-6):
            return i
    return None


def main() -> None:
    plan = build_episode_plan()
    print(f"[section6 pilot] {len(plan)} episodes planned")

    with contextlib.redirect_stdout(_buf):
        env = Phase4AWorldModelEnv()

    t0 = time.time()
    all_episodes = []
    all_metas = []
    for spec in plan:
        ep_t0 = time.time()
        transitions, meta = generate_episode(env, spec, seed=1000 + spec["id"])
        meta["wall_s"] = time.time() - ep_t0
        all_episodes.append(transitions)
        all_metas.append(meta)
        print(f"  ep {spec['id']:3d} family={spec['family']:20s} start={spec['start_mm']:5.1f}mm "
              f"n={meta['n_ticks_generated']:4d} fail={meta['n_solver_failures']} "
              f"reason={meta['termination_reason']:20s} t={meta['wall_s']:.1f}s")

    wall_total = time.time() - t0
    with open(OUT_DIR / "episodes.pkl", "wb") as f:
        pickle.dump(all_episodes, f)
    with open(OUT_DIR / "episode_metadata.jsonl", "w") as f:
        for m in all_metas:
            f.write(json.dumps(m) + "\n")

    # ---- profiling: coverage, failure rate, lateral-deformation distribution ----
    band_counts = [0] * len(BANDS)
    band_lateral = [[] for _ in BANDS]
    n_total = 0
    n_fail = 0
    for ep in all_episodes:
        for tr in ep:
            n_total += 1
            if not tr.privileged.solver_success:
                n_fail += 1
                continue
            bi = band_index(tr.privileged.true_insertion_m)
            if bi is not None:
                band_counts[bi] += 1
                tip = np.asarray(tr.privileged.true_tip_rel_base_m, dtype=float)
                # lateral: component of tip displacement perpendicular to the
                # dominant (x) axial direction established in Section 4/5.
                lateral = float(np.linalg.norm(tip[1:]))
                band_lateral[bi].append(lateral * 1000.0)

    storage_bytes = (OUT_DIR / "episodes.pkl").stat().st_size
    profile = {
        "n_episodes": len(all_episodes),
        "n_transitions_total": n_total,
        "n_transitions_valid_binned": sum(band_counts),
        "n_solver_failures": n_fail,
        "failure_rate": n_fail / n_total if n_total else None,
        "wall_time_s_total": wall_total,
        "wall_time_s_per_transition": wall_total / n_total if n_total else None,
        "storage_bytes_pickle": storage_bytes,
        "projected_full_campaign_storage_bytes": storage_bytes * (104000 / max(1, n_total)),
        "projected_full_campaign_wall_time_s": wall_total * (104000 / max(1, n_total)),
        "band_edges_mm": BAND_EDGES_MM,
        "band_counts": band_counts,
        "band_lateral_deformation_mm_stats": [
            {
                "band": f"{BANDS[i][0]}-{BANDS[i][1]}mm",
                "n": len(band_lateral[i]),
                "mean": float(np.mean(band_lateral[i])) if band_lateral[i] else None,
                "std": float(np.std(band_lateral[i])) if band_lateral[i] else None,
                "min": float(np.min(band_lateral[i])) if band_lateral[i] else None,
                "max": float(np.max(band_lateral[i])) if band_lateral[i] else None,
            }
            for i in range(len(BANDS))
        ],
    }
    (OUT_DIR / "PILOT_PROFILE.json").write_text(json.dumps(profile, indent=1))
    print(f"\n[section6 pilot] DONE: {n_total} transitions, {n_fail} solver failures "
          f"({profile['failure_rate']*100:.2f}%), wall={wall_total:.1f}s")
    print(f"[section6 pilot] band counts: {band_counts}")
    print(f"[section6 pilot] wrote {OUT_DIR / 'PILOT_PROFILE.json'}")


if __name__ == "__main__":
    main()
