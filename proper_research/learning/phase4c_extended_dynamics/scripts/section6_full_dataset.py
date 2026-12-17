"""Phase 4C Section 6 -- FULL extended-insertion transition dataset
(~104k target, ~8k/band across 13 5mm bands spanning 25-90mm). Same
machinery as the pilot (section6_pilot_dataset.py), scaled up, with
checkpoint/resume: writes episode_metadata.jsonl incrementally and a
shard every CHECKPOINT_EVERY episodes so an interruption loses at most
that many episodes of work. Every solver failure/termination is preserved
with its reason code, never silently dropped.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section6_full_dataset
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

OUT_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/full")
OUT_DIR.mkdir(parents=True, exist_ok=True)
_buf = io.StringIO()

BAND_EDGES_MM = list(range(25, 91, 5))
BANDS = list(zip(BAND_EDGES_MM[:-1], BAND_EDGES_MM[1:]))
INSERTION_RATE_LIMIT = 2.0e-3
DT = 0.1
CHECKPOINT_EVERY = 25
SHARD_SIZE = 200  # episodes per shard file, keeps any single pickle small/robust


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def insertion_ramp_action(sign: float, scale: float = 0.8) -> np.ndarray:
    u = np.zeros(7)
    u[6] = sign * INSERTION_RATE_LIMIT * scale
    return u


def build_episode_plan() -> list[dict]:
    plan = []
    eid = 0
    ramp_starts_mm = [25, 35, 45, 55, 65, 75]
    ramp_reps = 16  # 6 starts x 2 directions x 16 = 192 episodes
    for _ in range(ramp_reps):
        for start_mm in ramp_starts_mm:
            for sign, n_ticks in ((+1.0, 150), (-1.0, 150)):
                plan.append({"id": eid, "family": "insertion_ramp", "start_mm": start_mm, "sign": sign, "n_ticks": n_ticks})
                eid += 1
    orientation_reps = 32
    for _ in range(orientation_reps):
        for lo, hi in BANDS:
            plan.append({"id": eid, "family": "orientation_sweep", "start_mm": (lo + hi) / 2.0, "n_ticks": 100})
            eid += 1
    smooth_reps = 16
    for _ in range(smooth_reps):
        for lo, hi in BANDS:
            plan.append({"id": eid, "family": "smooth_curve", "start_mm": (lo + hi) / 2.0, "n_ticks": 100})
            eid += 1
    random_reps = 16
    for _ in range(random_reps):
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
    print(f"[section6 full] {len(plan)} episodes planned", flush=True)

    meta_path = OUT_DIR / "episode_metadata.jsonl"
    progress_path = OUT_DIR / "PROGRESS.json"
    start_idx = 0
    if meta_path.exists():
        with open(meta_path) as f:
            start_idx = sum(1 for _ in f)
        print(f"[section6 full] resuming: {start_idx} episodes already recorded", flush=True)

    with contextlib.redirect_stdout(_buf):
        env = Phase4AWorldModelEnv()

    t0 = time.time()
    meta_file = open(meta_path, "a")
    shard_episodes: list[list[Phase4ATransition]] = []
    shard_start = (start_idx // SHARD_SIZE) * SHARD_SIZE
    shard_path = OUT_DIR / f"shard_{shard_start:05d}.pkl"
    if shard_path.exists() and start_idx > shard_start:
        with open(shard_path, "rb") as f:
            shard_episodes = pickle.load(f)

    n_total = 0
    n_fail = 0
    for idx in range(start_idx, len(plan)):
        spec = plan[idx]
        ep_t0 = time.time()
        transitions, meta = generate_episode(env, spec, seed=10000 + spec["id"])
        meta["wall_s"] = time.time() - ep_t0
        meta_file.write(json.dumps(meta) + "\n")
        meta_file.flush()
        shard_episodes.append(transitions)
        n_total += len(transitions)
        n_fail += meta["n_solver_failures"]

        if (idx + 1) % SHARD_SIZE == 0 or idx == len(plan) - 1:
            with open(OUT_DIR / f"shard_{(idx // SHARD_SIZE) * SHARD_SIZE:05d}.pkl", "wb") as f:
                pickle.dump(shard_episodes, f)
            shard_episodes = []

        if (idx + 1) % CHECKPOINT_EVERY == 0 or idx == len(plan) - 1:
            elapsed = time.time() - t0
            progress = {
                "episodes_done": idx + 1, "episodes_total": len(plan),
                "wall_s_elapsed": elapsed, "wall_s_per_episode": elapsed / (idx + 1 - start_idx),
                "eta_s_remaining": (elapsed / (idx + 1 - start_idx)) * (len(plan) - idx - 1),
            }
            progress_path.write_text(json.dumps(progress, indent=1))
            print(f"[section6 full] ep {idx+1}/{len(plan)} family={spec['family']:18s} "
                  f"start={spec['start_mm']:5.1f}mm n_ticks={meta['n_ticks_generated']:4d} "
                  f"reason={meta['termination_reason']:28s} elapsed={elapsed:.0f}s "
                  f"eta={progress['eta_s_remaining']:.0f}s", flush=True)
    meta_file.close()
    print(f"[section6 full] DONE: {len(plan)} episodes, wall={time.time()-t0:.0f}s", flush=True)

    # ---- final profile across all shards ----
    band_counts = [0] * len(BANDS)
    band_lateral = [[] for _ in BANDS]
    n_total = 0
    n_fail = 0
    n_episodes = 0
    for shard_file in sorted(OUT_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            episodes = pickle.load(f)
        n_episodes += len(episodes)
        for ep in episodes:
            for tr in ep:
                n_total += 1
                if not tr.privileged.solver_success:
                    n_fail += 1
                    continue
                bi = band_index(tr.privileged.true_insertion_m)
                if bi is not None:
                    band_counts[bi] += 1
                    tip = np.asarray(tr.privileged.true_tip_rel_base_m, dtype=float)
                    band_lateral[bi].append(float(np.linalg.norm(tip[1:])) * 1000.0)

    profile = {
        "n_episodes": n_episodes, "n_transitions_total": n_total,
        "n_transitions_valid_binned": sum(band_counts), "n_solver_failures": n_fail,
        "failure_rate": n_fail / n_total if n_total else None,
        "band_edges_mm": BAND_EDGES_MM, "band_counts": band_counts,
        "band_lateral_deformation_mm_stats": [
            {
                "band": f"{BANDS[i][0]}-{BANDS[i][1]}mm", "n": len(band_lateral[i]),
                "mean": float(np.mean(band_lateral[i])) if band_lateral[i] else None,
                "std": float(np.std(band_lateral[i])) if band_lateral[i] else None,
            }
            for i in range(len(BANDS))
        ],
    }
    (OUT_DIR / "FULL_DATASET_PROFILE.json").write_text(json.dumps(profile, indent=1))
    print(f"[section6 full] profile: n_total={n_total} n_fail={n_fail} band_counts={band_counts}")


if __name__ == "__main__":
    main()
