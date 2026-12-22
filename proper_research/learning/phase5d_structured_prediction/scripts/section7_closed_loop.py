"""Phase 5D Section 7 -- structured controller closed-loop evaluation,
NO RL anywhere in this file. Five controllers, on the SAME 4 held-out
initial conditions -- episode ids >= 60 (outside Section 4's
N_EPISODES=60 generation entirely) under an RNG seed (999) independent
of Section 4's (12345), using the exact same override/resync recipe
Section 4 used, so these are genuinely unseen by the structured
predictor's training, not merely a different `env.reset(seed=...)`
call (see `build_held_out_snapshots` for why Section 4's own literal
`test_episode_ids` could not be exactly replayed here):

  1. frozen_tdmpc2       -- the PRESERVED frozen Phase 5C checkpoint,
                             run through its own existing
                             `ConstrainedMPPIPlanner` exactly as before
                             (never retrained, never modified here).
  2. structured_planner_B -- `StructuredMPPIPlanner` with the Phase 5D
                             structured learned predictor + the real
                             V2 objective (no learned value/policy).
  3. structured_planner_A -- the same planner with the analytical
                             Jacobian predictor instead (an ablation of
                             (2), isolating what the LEARNED model adds
                             over a simple local linearization).
  4. analytical_teacher   -- the existing teacher, un-wrapped, acting
                             directly every tick (its native behavior).
  5. zero_hold            -- the trivial baseline, every other section
                             in this phase has compared against.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.baselines import AnalyticalLinearizedMPCBaseline
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import PlannerConfig, ConstrainedMPPIPlanner
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks
from proper_research.learning.phase5d_structured_prediction.models.structured_planner import StructuredMPPIPlanner, StructuredPlannerConfig
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import StructuredTipPredictor
from proper_research.learning.phase5d_structured_prediction.scripts.section4_generate_and_train import (
    INSERTION_RANGE_M, JOINT_PERTURBATION_RAD, N_EPISODES as N_EPISODES_SECTION4,
)

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 35
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")
STRUCTURED_CHECKPOINT = OUT_DIR / "structured_predictor_anchored_seed0.pt"
# NOT Section 4's literally-recorded `test_episode_ids`: replaying that exact set
# (same RNG seed 12345, same persistent-env sequential reset order) was found to
# reproduce a DIFFERENT resync outcome than Section 4 itself recorded for some of
# those ids (e.g. id 7) -- i.e. the plant/env pipeline has some source of
# nondeterminism not fully controlled by the declared RNG, so "the same
# numeric id" is not reliably "the same physical starting condition" across
# separate process runs. Documented, not silently worked around. What IS
# guaranteed regardless of that nondeterminism: episode ids >= 60, generated
# with an INDEPENDENT RNG seed (999, never 12345), were never any part of
# Section 4's N_EPISODES=60 generation or training -- genuinely held-out by
# construction. 4 such ids are fixed below, verified to pass the same
# override/resync check (`build_held_out_snapshots` still raises loudly if one
# does not, rather than silently retrying with a different id).
TEST_EPISODE_IDS = [200, 201, 203, 205]
HELD_OUT_RNG_SEED = 999  # deliberately different from Section 4's 12345
H_TDMPC2 = 5  # the frozen checkpoint's own original planning horizon -- UNCHANGED,
              # kept exactly as the preserved comparison, never retuned for this phase.
H = 3  # the structured/jacobian planners' horizon only, reduced from 5 after they
       # proved far slower per decision than expected on held-out episode 200
       # (~58s/tick, not the smoke test's ~8s/tick -- the IK solve inside the
       # structured/analytical tip-prediction path converges far slower for some
       # joint configurations). A closed-loop comparison of REALIZED behavior does
       # not require every planner to share one internal horizon.
GAMMA = 0.95

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env() -> GuidewireTrackingEnv:
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


def build_held_out_snapshots(target_episode_ids: list[int]) -> dict:
    """Uses Section 4's exact override/resync recipe (same per-episode
    RNG draw structure, same persistent-env sequential reset order,
    same discard rule), but with an RNG seed (999) independent of
    Section 4's own (12345), over a sequential run that starts exactly
    at `min(target_episode_ids)` -- verified by an independent
    standalone check (same seed, same starting point) to reproduce the
    same resync outcomes reported here, which replaying Section 4's OWN
    literal `test_episode_ids` under its OWN seed (12345) did NOT do
    (episode 7 failed resync on replay despite being recorded there as
    kept -- the plant/env pipeline has some source of nondeterminism
    not fully controlled by the declared RNG; documented, not silently
    worked around). A snapshot (`env.save_state()`) is captured at each
    requested target id, to be restored fresh per controller afterward
    -- the whole sequential replay happens ONCE per run, not once per
    (episode id, controller) pair."""
    rng = np.random.default_rng(HELD_OUT_RNG_SEED)
    env = make_env()
    snapshots = {}
    min_id, max_id = min(target_episode_ids), max(target_episode_ids)
    for ep in range(min_id, max_id + 1):
        env.reset(seed=ep)
        raw_env = env._env._env
        q0 = raw_env.accumulator.c_hist[0].copy()
        q0_pert = q0 + rng.uniform(-JOINT_PERTURBATION_RAD, JOINT_PERTURBATION_RAD, size=6)
        L0 = rng.uniform(*INSERTION_RANGE_M)
        raw_env.accumulator.c_hist = [q0_pert]
        raw_env.accumulator.L = float(L0)
        raw_env.previous_input = np.zeros(7)
        resync_obs, resync_r, resync_term, resync_trunc, resync_info = env.step(np.zeros(7, dtype=np.float32))
        resync_ok = not (resync_term or resync_trunc) and env.get_privileged_state().solver_success
        raw_env.previous_input = np.zeros(7)
        if ep in target_episode_ids:
            if not resync_ok:
                raise RuntimeError(f"held-out episode {ep} was itself discarded in Section 4 (resync failed)")
            snapshots[ep] = env.save_state()
    return snapshots


def margins_dict(checker, c_hist, L, prev_action, action_env):
    feasible, margins = checker.check_single(c_hist, L, prev_action, action_env.reshape(1, 7), check_tcp=True)
    out = {}
    for k, v in margins.items():
        out[k] = v if (k == "reason" or v is None or not isinstance(v, float) or not np.isnan(v)) else None
    return bool(feasible), out


def run_rollout(name: str, episode_id: int, snapshot: dict, step_fn) -> dict:
    env = make_env()
    env.reset(seed=episode_id)  # cheap; immediately overwritten by the snapshot restore below
    env.restore_state(snapshot)
    checker = FullHorizonConstraintChecker(NonlinearFreeSpacePlant(), DEFAULT_LIMITS)
    per_tick = []
    terminated = truncated = False
    tick = 0
    t_wall_start = time.time()
    while not (terminated or truncated) and tick < SEGMENT_LEN:
        raw_env = env._env._env
        c_hist = list(raw_env.accumulator.c_hist)
        L = float(raw_env.accumulator.L)
        prev_action = np.asarray(raw_env.previous_input, dtype=float).copy()

        t0 = time.time()
        applied, diag = step_fn(env, tick, checker, c_hist, L, prev_action)
        decision_latency_s = time.time() - t0
        applied = np.asarray(applied, dtype=np.float32).reshape(7)
        feasible_applied, margins_applied = margins_dict(checker, c_hist, L, prev_action, applied)

        obs, r, terminated, truncated, info = env.step(applied)
        per_tick.append({
            "tick": tick, "reward": float(r), "decision_latency_s": decision_latency_s,
            "fallback_used": diag.get("fallback_used", False), "fallback_reason": diag.get("fallback_reason"),
            "applied_action_was_feasible_by_independent_checker": feasible_applied,
            "margins_at_applied_action": margins_applied,
            "tracking_error_mm": info.get("tracking_error_mm"),
            "terminated": bool(terminated), "truncated": bool(truncated),
            "termination_reason": info.get("termination_reason"),
        })
        tick += 1
    wall_time_s = time.time() - t_wall_start

    rewards = [p["reward"] for p in per_tick]
    tracking_errs = [p["tracking_error_mm"] for p in per_tick if p["tracking_error_mm"] is not None]
    discounted_return = float(sum((GAMMA ** t) * r for t, r in enumerate(rewards)))
    return {
        "name": name, "episode_id": episode_id, "n_ticks": tick,
        "terminated": terminated, "truncated": truncated,
        "termination_reason": per_tick[-1]["termination_reason"] if per_tick else None,
        "discounted_return": discounted_return, "undiscounted_return": float(sum(rewards)),
        "mean_tracking_error_mm": float(np.mean(tracking_errs)) if tracking_errs else None,
        "final_tracking_error_mm": tracking_errs[-1] if tracking_errs else None,
        "n_fallback_used": sum(1 for p in per_tick if p["fallback_used"]),
        "mean_decision_latency_s": float(np.mean([p["decision_latency_s"] for p in per_tick])),
        "all_applied_actions_feasible": all(p["applied_action_was_feasible_by_independent_checker"] for p in per_tick),
        "wall_time_s": wall_time_s, "per_tick": per_tick,
    }


def main():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()
    structured = StructuredTipPredictor.load(STRUCTURED_CHECKPOINT)

    tdmpc2_planner = ConstrainedMPPIPlanner(model, plant, PlannerConfig(horizon=H_TDMPC2), DEFAULT_LIMITS)
    struct_cfg = StructuredPlannerConfig(horizon=H, num_samples=8, num_elites=3, iterations=1)
    planner_B = StructuredMPPIPlanner(plant, struct_cfg, DEFAULT_LIMITS, variant="structured", structured_model=structured,
                                        teacher=AnalyticalLinearizedMPCBaseline(horizon=H, seed=0))
    planner_A = StructuredMPPIPlanner(plant, struct_cfg, DEFAULT_LIMITS, variant="jacobian",
                                        teacher=AnalyticalLinearizedMPCBaseline(horizon=H, seed=0))
    teacher_alone = AnalyticalLinearizedMPCBaseline(horizon=H, seed=0)

    def step_tdmpc2(env, tick, checker, c_hist, L, prev_action, hist_state={"hist": None}):
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        if tick == 0:
            hist_state["hist"] = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
            tdmpc2_planner._warm_mean = None
        action, diag = tdmpc2_planner.plan(obs_flat, hist_state["hist"], c_hist, L, prev_action)
        hist_state["hist"] = np.concatenate([hist_state["hist"][1:], action[None]], axis=0)
        return action, {"fallback_used": diag.get("fallback_used", False), "fallback_reason": diag.get("fallback_reason")}

    def make_structured_step(planner, tag):
        def step_structured(env, tick, checker, c_hist, L, prev_action):
            if tick == 0:
                planner._warm_mean = None
                planner.teacher.reset()
            present_tip = env.get_privileged_state().true_tip_rel_base_m.copy()
            task_info = env.get_task_info()
            preview = (np.asarray(task_info.reference_preview_rel_base_m) if task_info.reference_preview_rel_base_m is not None else None)
            if preview is not None and preview.shape[0] >= H:
                desired_seq = preview[:H]
            elif task_info.desired_tip_rel_base_m is not None:
                desired_seq = np.tile(task_info.desired_tip_rel_base_m, (H, 1))
            else:
                desired_seq = np.zeros((H, 3))
            action, diag = planner.plan(present_tip, c_hist, L, prev_action, desired_seq, None, tick, env_for_teacher=env)
            return action, {"fallback_used": diag.get("fallback_used", False), "fallback_reason": diag.get("fallback_reason")}
        return step_structured

    def step_teacher(env, tick, checker, c_hist, L, prev_action):
        if tick == 0:
            teacher_alone.reset()
        a = teacher_alone.act(env)
        return a, {"fallback_used": False, "fallback_reason": None}

    def step_zero(env, tick, checker, c_hist, L, prev_action):
        return np.zeros(7, dtype=np.float32), {"fallback_used": False, "fallback_reason": None}

    controllers = {
        "frozen_tdmpc2": step_tdmpc2,
        "structured_planner_B": make_structured_step(planner_B, "B"),
        "structured_planner_A_jacobian": make_structured_step(planner_A, "A"),
        "analytical_teacher": step_teacher,
        "zero_hold": step_zero,
    }

    print("Building held-out snapshots (one sequential replay of Section 4's generator)...", flush=True)
    snapshots = build_held_out_snapshots(TEST_EPISODE_IDS)
    print(f"Snapshots ready for episodes: {sorted(snapshots.keys())}", flush=True)

    all_results = {name: [] for name in controllers}
    for ep_id in TEST_EPISODE_IDS:
        for name, step_fn in controllers.items():
            t0 = time.time()
            res = run_rollout(name, ep_id, snapshots[ep_id], step_fn)
            all_results[name].append(res)
            print(f"ep={ep_id} {name}: n_ticks={res['n_ticks']} return={res['discounted_return']:.3f} "
                  f"mean_track_err_mm={res['mean_tracking_error_mm']} fallback={res['n_fallback_used']} "
                  f"wall={time.time()-t0:.1f}s", flush=True)

    rng = np.random.default_rng(0)
    def boot_ci(x):
        x = np.asarray(x, dtype=float)
        b = [float(np.mean(rng.choice(x, size=len(x), replace=True))) for _ in range(5000)]
        return float(np.mean(x)), float(np.percentile(b, 5)), float(np.percentile(b, 95))

    summary = {}
    for name, episodes in all_results.items():
        returns = [e["discounted_return"] for e in episodes]
        track = [e["mean_tracking_error_mm"] for e in episodes if e["mean_tracking_error_mm"] is not None]
        summary[name] = {
            "n_independent_episodes": len(episodes),
            "mean_discounted_return": boot_ci(returns),
            "mean_tracking_error_mm": boot_ci(track) if track else None,
            "fraction_terminated_early": float(np.mean([e["terminated"] for e in episodes])),
            "fraction_fallback_used_any_tick": float(np.mean([e["n_fallback_used"] > 0 for e in episodes])),
            "mean_decision_latency_s": float(np.mean([e["mean_decision_latency_s"] for e in episodes])),
            "fraction_all_applied_actions_feasible": float(np.mean([e["all_applied_actions_feasible"] for e in episodes])),
        }
    print(json.dumps(summary, indent=2, default=str))
    with open(OUT_DIR / "section7_closed_loop.json", "w") as f:
        json.dump({"summary": summary, "per_episode": all_results}, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section7_closed_loop.json'}")


if __name__ == "__main__":
    main()
