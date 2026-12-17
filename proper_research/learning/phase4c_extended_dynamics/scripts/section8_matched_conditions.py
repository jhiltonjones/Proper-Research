"""Phase 4C Section 8 -- matched mechanical-response subset, conditions
A-H, on the extended 25-90mm envelope. For each of 20 "pairings" (a fixed
insertion + a fixed smooth-curve action-sequence seed), all 9 condition
variants below use the IDENTICAL action sequence and starting insertion --
only the hidden dynamics differ -- so a model cannot infer the hidden
condition from action identity or timing. Change ticks (for G_step/
G_gradual) are drawn from a SEPARATE RNG stream, independent of the action
sequence's own phase/frequency. Reuses Phase 4A's
DynamicsRandomizationConfig/DynamicsOverrideContext unchanged; the gradual
ramp is a new, locally-scoped loop in THIS script (never touches
phase4a_world_model files), re-entering the same, already-verified context
at finer time granularity than its built-in binary step.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section8_matched_conditions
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
    DynamicsRandomizationConfig, KnobRange, DynamicsOverrideContext, ENVIRONMENT_A_NOMINAL,
)
from proper_research.learning.phase4a_world_model.envs.observation_types import Phase4ATransition
from proper_research.learning.phase4a_world_model.envs.world_model_env import Phase4AWorldModelEnv
from proper_research.learning.phase4a_world_model.scripts.generate_transition_dataset import (
    smooth_curve_action, make_smooth_curve_params,
)

OUT_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1/datasets/matched_conditions_AH")
OUT_DIR.mkdir(parents=True, exist_ok=True)
_buf = io.StringIO()
N_PAIRINGS = 20
N_TICKS = 100
RAMP_TICKS = 15
DT = 0.1


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def cfg_fixed(stiffness: float = 1.0, coupling: float = 1.0, ins_gain: float = 1.0,
              ins_bias: float = 0.0, ins_noise: float = 0.0) -> DynamicsRandomizationConfig:
    return DynamicsRandomizationConfig(
        stiffness_scale=KnobRange(stiffness, stiffness, True),
        magnetic_coupling_scale=KnobRange(coupling, coupling, True),
        insertion_transmission_gain=KnobRange(ins_gain, ins_gain, True),
        insertion_estimation_bias_m=KnobRange(ins_bias, ins_bias, True),
        insertion_estimation_noise_std_m=ins_noise,
    )


CONDITIONS = {
    "A_nominal": cfg_fixed(),
    "B_stiffness_down": cfg_fixed(stiffness=0.8),
    "C_stiffness_up": cfg_fixed(stiffness=1.2),
    "D_coupling_down": cfg_fixed(coupling=0.8),
    "E_coupling_up": cfg_fixed(coupling=1.2),
    "F_insertion_estimation_uncertainty": cfg_fixed(ins_gain=0.9, ins_bias=0.003, ins_noise=0.001),
    "H_no_change_control": cfg_fixed(),
}
# G_step / G_gradual handled specially below (need per-tick dynamics control).


def run_fixed_condition(env, *, insertion_m: float, seed: int, dyn_cfg: DynamicsRandomizationConfig,
                         pairing_id: int, condition: str) -> tuple[list[Phase4ATransition], dict]:
    rng = np.random.default_rng(seed)
    obs, priv, task = _quiet(env.reset, seed=seed, dynamics_config=dyn_cfg, dynamics_family=condition)
    env._env.accumulator.L = float(insertion_m)
    obs, priv, task = _quiet(env._build_observation)
    curve_params = make_smooth_curve_params(rng)

    transitions = []
    t_elapsed = 0.0
    n_fail = 0
    reason = "none"
    for k in range(N_TICKS):
        action = smooth_curve_action(t_elapsed, rng, **curve_params)
        prev_obs, prev_priv, prev_task = obs, priv, task
        result = _quiet(env.step, action)
        obs, priv, task = result.observable, result.privileged, result.task
        if not priv.solver_success:
            n_fail += 1
        transitions.append(Phase4ATransition(
            episode_id=pairing_id, tick=k, observable=prev_obs, privileged=prev_priv, task=prev_task,
            action=np.asarray(env._env.previous_input, dtype=float).copy(), next_observable=obs, next_privileged=priv,
            terminated=result.terminated, truncated=result.truncated, dynamics_family=condition,
        ))
        t_elapsed += DT
        if result.terminated:
            reason = result.info.get("termination_reason", "unknown")
            break
        if result.truncated:
            reason = "truncated_max_steps"
            break
    meta = {"pairing_id": pairing_id, "condition": condition, "insertion_mm": insertion_m * 1000.0,
            "n_ticks": len(transitions), "n_solver_failures": n_fail, "termination_reason": reason}
    return transitions, meta


def run_within_episode_condition(env, *, insertion_m: float, seed: int, pairing_id: int,
                                  condition: str, gradual: bool, change_tick: int,
                                  stiffness_before: float = 1.0, stiffness_after: float = 0.8) -> tuple[list[Phase4ATransition], dict]:
    rng = np.random.default_rng(seed)
    obs, priv, task = _quiet(env.reset, seed=seed, dynamics_config=ENVIRONMENT_A_NOMINAL, dynamics_family=condition)
    env._env.accumulator.L = float(insertion_m)
    obs, priv, task = _quiet(env._build_observation)
    curve_params = make_smooth_curve_params(rng)

    # env.reset() already entered a DynamicsOverrideContext(1.0,1.0) via its
    # own machinery -- revert it; this script drives dynamics explicitly.
    if env._dynamics_ctx is not None:
        env._dynamics_ctx.revert()
    ctx = DynamicsOverrideContext(env._env.plant, stiffness_scale=stiffness_before, magnetic_coupling_scale=1.0)
    ctx.apply_permanently_for_episode()
    env._dynamics_ctx = ctx

    transitions = []
    t_elapsed = 0.0
    n_fail = 0
    reason = "none"
    applied_values = []
    for k in range(N_TICKS):
        if gradual:
            if change_tick <= k < change_tick + RAMP_TICKS:
                frac = (k - change_tick + 1) / RAMP_TICKS
                target = stiffness_before + frac * (stiffness_after - stiffness_before)
                env._dynamics_ctx.revert()
                env._dynamics_ctx = DynamicsOverrideContext(env._env.plant, stiffness_scale=target, magnetic_coupling_scale=1.0)
                env._dynamics_ctx.apply_permanently_for_episode()
                applied_values.append(target)
        else:
            if k == change_tick:
                env._dynamics_ctx.revert()
                env._dynamics_ctx = DynamicsOverrideContext(env._env.plant, stiffness_scale=stiffness_after, magnetic_coupling_scale=1.0)
                env._dynamics_ctx.apply_permanently_for_episode()
                applied_values.append(stiffness_after)

        action = smooth_curve_action(t_elapsed, rng, **curve_params)
        prev_obs, prev_priv, prev_task = obs, priv, task
        result = _quiet(env.step, action)
        obs, priv, task = result.observable, result.privileged, result.task
        if not priv.solver_success:
            n_fail += 1
        transitions.append(Phase4ATransition(
            episode_id=pairing_id, tick=k, observable=prev_obs, privileged=prev_priv, task=prev_task,
            action=np.asarray(env._env.previous_input, dtype=float).copy(), next_observable=obs, next_privileged=priv,
            terminated=result.terminated, truncated=result.truncated, dynamics_family=condition,
        ))
        t_elapsed += DT
        if result.terminated:
            reason = result.info.get("termination_reason", "unknown")
            break
        if result.truncated:
            reason = "truncated_max_steps"
            break

    meta = {"pairing_id": pairing_id, "condition": condition, "insertion_mm": insertion_m * 1000.0,
            "n_ticks": len(transitions), "n_solver_failures": n_fail, "termination_reason": reason,
            "change_tick": change_tick, "gradual": gradual,
            "stiffness_before": stiffness_before, "stiffness_after": stiffness_after}
    return transitions, meta


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        env = Phase4AWorldModelEnv()

    change_tick_rng = np.random.default_rng(777)  # independent RNG stream for change timing
    insertion_rng = np.random.default_rng(555)

    all_episodes: dict[str, list] = {c: [] for c in list(CONDITIONS) + ["G_step", "G_gradual"]}
    all_metas = []
    t0 = time.time()

    for pid in range(N_PAIRINGS):
        insertion_m = float(insertion_rng.uniform(0.025, 0.090))
        action_seed = 20000 + pid  # IDENTICAL across all conditions in this pairing
        change_tick = int(change_tick_rng.integers(25, 65))  # independent of action-sequence phase

        for cond, dyn_cfg in CONDITIONS.items():
            tr, meta = run_fixed_condition(env, insertion_m=insertion_m, seed=action_seed, dyn_cfg=dyn_cfg,
                                            pairing_id=pid, condition=cond)
            all_episodes[cond].append(tr)
            meta["pairing_insertion_mm"] = insertion_m * 1000.0
            all_metas.append(meta)

        tr_step, meta_step = run_within_episode_condition(env, insertion_m=insertion_m, seed=action_seed,
                                                            pairing_id=pid, condition="G_step", gradual=False, change_tick=change_tick)
        all_episodes["G_step"].append(tr_step)
        all_metas.append(meta_step)

        tr_grad, meta_grad = run_within_episode_condition(env, insertion_m=insertion_m, seed=action_seed,
                                                             pairing_id=pid, condition="G_gradual", gradual=True, change_tick=change_tick)
        all_episodes["G_gradual"].append(tr_grad)
        all_metas.append(meta_grad)

        print(f"[section8] pairing {pid+1}/{N_PAIRINGS} insertion={insertion_m*1000:.1f}mm "
              f"change_tick={change_tick} elapsed={time.time()-t0:.0f}s", flush=True)

    with open(OUT_DIR / "episodes_by_condition.pkl", "wb") as f:
        pickle.dump(all_episodes, f)
    with open(OUT_DIR / "episode_metadata.jsonl", "w") as f:
        for m in all_metas:
            f.write(json.dumps(m) + "\n")

    n_total = sum(len(ep) for eps in all_episodes.values() for ep in eps)
    print(f"[section8] DONE: {N_PAIRINGS} pairings x 9 conditions, {n_total} transitions, "
          f"wall={time.time()-t0:.0f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
