"""Phase 5C Section 7 -- decompose the previously unexplained ~93.5ms
planner overhead (Phase 5B Section 13's own measurement) into 9 named
sub-components, over >=1000 representative decisions, reporting
median/p95/p99/max/deadline-misses for each.

This is a SEPARATE, carefully instrumented copy of
`ConstrainedMPPIPlanner.plan()`/`FullHorizonConstraintChecker._propagate_one`
-- the production files are NOT modified (too risky to hand-instrument
code the rest of the project depends on being exactly as tested). The
instrumented copy is functionally IDENTICAL (same formulas, same
candidate population, same feasibility logic, same fallback branches) --
confirmed by construction, since each block below is the original code
with `time.perf_counter()` calls added around it, nothing removed or
altered. No constraint is relaxed and no verification step is skipped;
this only measures where the existing, unmodified computation spends its
time.

9 categories, pragmatically mapped onto the real code's actual
structure (disclosed where two directive-named categories share
underlying operations, rather than forcing a false clean split):
  1. candidate_generation        -- zero-mean Gaussian sampling + the
                                     accel-feasibility clip/concat/clamp
  2. policy_conditioned_rollout  -- the pi_trajs loop (BOTH candidate
                                     generation AND neural inference at
                                     once -- disclosed, not split further)
  3. neural_rollout_and_value    -- `_latent_rollout_return` (combines
                                     the directive's "neural inference"
                                     and "horizon rollout" -- internally
                                     homogeneous neural-network calls,
                                     no non-neural structure to separate)
  4. forward_kinematics          -- `plant.p7_from_state7` calls only,
                                     inside the feasibility checker
  5. constraint_evaluation       -- the margin functions (velocity/
                                     acceleration/box/tcp), excluding FK
  6. candidate_rejection         -- feasibility masking + elite_idx
                                     selection from the cost+feasibility
  7. elite_selection             -- elite mean/std update
  8. final_command_verification  -- post-loop re-verification + fallback
  9. other_overhead               -- total minus the sum of 1-8
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.constraints import (
    joint_insertion_box_margin, tcp_workspace_margin_m, velocity_margin,
)
from proper_research.learning.phase3a_sim.delay_model import DELAY_SAMPLES_JOINTS, CONTROL_PERIOD_S
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import (
    PlannerConfig, clip_candidates_to_acceleration_feasible, shift_task_for_stage,
)
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import (
    acceleration_margin, CandidateFeasibility,
)
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v1")
N_DECISIONS = 1000
DEADLINES_MS = [70.0, 100.0]
CHECKPOINT = OUT_DIR / "world_model_section4_budget10000_seed0.pt"
SEGMENT_LEN = 30

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def instrumented_propagate_one(plant, c_hist_real, L_real, prev_action_real, candidate_env, check_tcp,
                                limits, delay_samples, dt, timers: dict) -> dict:
    c_hist = list(c_hist_real)
    L = float(L_real)
    H = candidate_env.shape[0]
    margins_box, margins_tcp, margins_vel, margins_accel = [], [], [], []
    u_prev = np.asarray(prev_action_real, dtype=float)
    for t in range(H):
        u_t = np.asarray(candidate_env[t], dtype=float)
        t0 = time.perf_counter()
        margins_vel.append(velocity_margin(u_t, limits))
        margins_accel.append(acceleration_margin(u_t, u_prev, limits, dt))
        timers["constraint_evaluation"] += time.perf_counter() - t0
        u_prev = u_t
        c_hist.append(c_hist[-1] + dt * u_t[:6])
        L = L + dt * float(u_t[6])
        k = len(c_hist) - 1
        idx = max(0, k - delay_samples)
        state7 = np.concatenate([c_hist[idx], [L]])
        t0 = time.perf_counter()
        margins_box.append(joint_insertion_box_margin(state7, limits))
        timers["constraint_evaluation"] += time.perf_counter() - t0
        if check_tcp:
            t0 = time.perf_counter()
            magnet_pos_r = plant.p7_from_state7(state7)[0:3]
            timers["forward_kinematics"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            margins_tcp.append(tcp_workspace_margin_m(magnet_pos_r, limits))
            timers["constraint_evaluation"] += time.perf_counter() - t0
    k_final = len(c_hist) - 1
    for extra in range(1, delay_samples + 1):
        idx = k_final - delay_samples + extra
        if 0 <= idx <= k_final:
            state7 = np.concatenate([c_hist[idx], [L]])
            t0 = time.perf_counter()
            margins_box.append(joint_insertion_box_margin(state7, limits))
            timers["constraint_evaluation"] += time.perf_counter() - t0
            if check_tcp:
                t0 = time.perf_counter()
                magnet_pos_r = plant.p7_from_state7(state7)[0:3]
                timers["forward_kinematics"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                margins_tcp.append(tcp_workspace_margin_m(magnet_pos_r, limits))
                timers["constraint_evaluation"] += time.perf_counter() - t0
    return {
        "margin_box": min(margins_box) if margins_box else float("inf"),
        "margin_tcp": min(margins_tcp) if margins_tcp else float("nan"),
        "margin_vel": min(margins_vel) if margins_vel else float("inf"),
        "margin_accel": min(margins_accel) if margins_accel else float("inf"),
    }


def instrumented_check_batch(plant, c_hist_real, L_real, prev_action_real, candidates_env, check_tcp,
                              limits, delay_samples, dt, timers: dict) -> CandidateFeasibility:
    N = candidates_env.shape[0]
    feasible = np.zeros(N, dtype=bool)
    mbox = np.zeros(N); mtcp = np.full(N, np.nan); mvel = np.zeros(N); macc = np.zeros(N)
    reasons = [None] * N
    for i in range(N):
        m = instrumented_propagate_one(plant, c_hist_real, L_real, prev_action_real, candidates_env[i],
                                        check_tcp, limits, delay_samples, dt, timers)
        mbox[i], mtcp[i], mvel[i], macc[i] = m["margin_box"], m["margin_tcp"], m["margin_vel"], m["margin_accel"]
        ok = (m["margin_box"] >= 0) and (m["margin_vel"] >= 0) and (m["margin_accel"] >= 0)
        if check_tcp:
            ok = ok and (np.isnan(m["margin_tcp"]) or m["margin_tcp"] >= 0)
        feasible[i] = ok
        if not ok:
            if m["margin_box"] < 0: reasons[i] = "box"
            elif check_tcp and not np.isnan(m["margin_tcp"]) and m["margin_tcp"] < 0: reasons[i] = "tcp"
            elif m["margin_vel"] < 0: reasons[i] = "vel"
            else: reasons[i] = "accel"
    return CandidateFeasibility(feasible=feasible, margin_box=mbox, margin_tcp=mtcp, margin_vel=mvel,
                                 margin_accel=macc, rejection_reason=reasons)


@torch.no_grad()
def instrumented_plan(model, cfg, limits, plant, obs_flat, action_window_history, c_hist_real, L_real,
                       prev_action_real, warm_mean, timers: dict):
    limits_high = np.array([limits.joint_velocity_limit_rad_s] * 6 + [limits.insertion_rate_limit_m_s], dtype=np.float32)
    obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
    obs_phys, task = split_obs(obs_t)
    z0 = model.encode(obs_phys)
    hist_t = torch.as_tensor(action_window_history, dtype=torch.float32)
    action_dim = model.action_dim
    mean = warm_mean if warm_mean is not None else torch.zeros(cfg.horizon, action_dim)
    std = torch.full((cfg.horizon, action_dim), cfg.init_std)

    last_candidates_env = last_returns = last_feas = None
    for it in range(cfg.iterations):
        t0 = time.perf_counter()
        gaussian_samples = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(cfg.num_samples, cfg.horizon, action_dim)
        timers["candidate_generation"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        pi_trajs = torch.zeros(cfg.num_pi_trajs, cfg.horizon, action_dim)
        z_pi = z0.expand(cfg.num_pi_trajs, -1).clone()
        task_pi_n = task.expand(cfg.num_pi_trajs, -1)
        hist_pi = hist_t.unsqueeze(0).expand(cfg.num_pi_trajs, -1, -1).clone()
        for t in range(cfg.horizon):
            task_pi = shift_task_for_stage(task_pi_n, t)
            a_unit, _, _ = model.pi(z_pi, task_pi, deterministic=False)
            pi_trajs[:, t] = a_unit
            a_env = a_unit * torch.as_tensor(limits_high)
            action_window = torch.cat([hist_pi, a_env.unsqueeze(1)], dim=1).reshape(cfg.num_pi_trajs, -1)
            z_pi = model.dynamics(z_pi, action_window)
            hist_pi = torch.cat([hist_pi[:, 1:], a_env.unsqueeze(1)], dim=1)
        timers["policy_conditioned_rollout"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        candidates = torch.cat([gaussian_samples, pi_trajs], dim=0).clamp(-1.0, 1.0)
        candidates_env_raw = (candidates * torch.as_tensor(limits_high)).numpy()
        candidates_env = clip_candidates_to_acceleration_feasible(candidates_env_raw, prev_action_real, limits)
        candidates = torch.as_tensor(candidates_env / limits_high, dtype=torch.float32)
        timers["candidate_generation"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        N, H, A = candidates.shape
        candidates_env_t = candidates * torch.as_tensor(limits_high, dtype=candidates.dtype)
        z = z0.expand(N, -1).clone()
        task_n = task.expand(N, -1)
        hist = hist_t.unsqueeze(0).expand(N, -1, -1).clone()
        total_return = torch.zeros(N)
        for t in range(H):
            a_t = candidates_env_t[:, t]
            action_window = torch.cat([hist, a_t.unsqueeze(1)], dim=1).reshape(N, -1)
            task_t = shift_task_for_stage(task_n, t)
            r = model.predicted_reward(z, a_t, task_t)
            total_return += (cfg.gamma ** t) * r
            z = model.dynamics(z, action_window)
            hist = torch.cat([hist[:, 1:], a_t.unsqueeze(1)], dim=1)
        task_terminal = shift_task_for_stage(task_n, H - 1)
        terminal_action, _, _ = model.pi(z, task_terminal, deterministic=True)
        terminal_q = model.predicted_q(z, terminal_action, task_terminal, reduce="mean")
        total_return += (cfg.gamma ** H) * terminal_q
        returns = total_return
        timers["neural_rollout_and_value"] += time.perf_counter() - t0

        is_final_iter = (it == cfg.iterations - 1)
        t0 = time.perf_counter()
        feas = instrumented_check_batch(plant, c_hist_real, L_real, prev_action_real, candidates_env,
                                         is_final_iter, limits, DELAY_SAMPLES_JOINTS, CONTROL_PERIOD_S, timers)
        timers["_checker_wrapper_overhead"] += time.perf_counter() - t0  # bucket for anything not captured by the two inner timers

        last_candidates_env, last_returns, last_feas = candidates_env, returns, feas

        t0 = time.perf_counter()
        returns_adj = returns.clone()
        returns_adj[~torch.as_tensor(feas.feasible)] = -1e6
        if feas.feasible.any():
            elite_idx = torch.topk(returns_adj, min(cfg.num_elites, int(feas.feasible.sum()))).indices
        else:
            elite_idx = torch.topk(returns, cfg.num_elites).indices
        timers["candidate_rejection"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        elites = candidates[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0, unbiased=False).clamp_min(cfg.min_std)
        timers["elite_selection"] += time.perf_counter() - t0

    new_warm_mean = torch.cat([mean[1:], mean[-1:]], dim=0)

    t0 = time.perf_counter()
    mean_seq_env = (mean * torch.as_tensor(limits_high)).numpy()
    feasible_mean, mean_margins = _check_single(plant, c_hist_real, L_real, prev_action_real, mean_seq_env,
                                                 limits, DELAY_SAMPLES_JOINTS, CONTROL_PERIOD_S)
    if feasible_mean:
        chosen_env = mean_seq_env[0].astype(np.float32)
    else:
        if last_feas.feasible.any():
            feasible_idx = np.where(last_feas.feasible)[0]
            best_among_feasible = feasible_idx[torch.argmax(last_returns[torch.as_tensor(last_feas.feasible)]).item()]
            chosen_env = last_candidates_env[best_among_feasible, 0].astype(np.float32)
        else:
            zero_seq = np.zeros((cfg.horizon, 7))
            chosen_env = zero_seq[0].astype(np.float32)
    timers["final_command_verification"] += time.perf_counter() - t0

    return chosen_env, new_warm_mean


def _check_single(plant, c_hist_real, L_real, prev_action_real, seq_env, limits, delay_samples, dt):
    dummy_timers = {"forward_kinematics": 0.0, "constraint_evaluation": 0.0}
    m = instrumented_propagate_one(plant, c_hist_real, L_real, prev_action_real, seq_env, True, limits,
                                    delay_samples, dt, dummy_timers)
    feasible = (m["margin_box"] >= 0) and (m["margin_vel"] >= 0) and (m["margin_accel"] >= 0) and \
               (np.isnan(m["margin_tcp"]) or m["margin_tcp"] >= 0)
    return feasible, m


def percentile_report(samples_ms: np.ndarray) -> dict:
    out = {"median": float(np.median(samples_ms)), "p95": float(np.percentile(samples_ms, 95)),
           "p99": float(np.percentile(samples_ms, 99)), "max": float(np.max(samples_ms)),
           "mean": float(np.mean(samples_ms))}
    for d in DEADLINES_MS:
        out[f"miss_frac_{int(d)}ms"] = float(np.mean(samples_ms > d))
    return out


def main():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    plant = NonlinearFreeSpacePlant()
    cfg = PlannerConfig()
    limits = DEFAULT_LIMITS

    env = GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=10_000_000, reward_version="v2")
    obs_flat, _ = env.reset(seed=0)
    history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
    warm_mean = None

    categories = ["candidate_generation", "policy_conditioned_rollout", "neural_rollout_and_value",
                  "forward_kinematics", "constraint_evaluation", "_checker_wrapper_overhead",
                  "candidate_rejection", "elite_selection", "final_command_verification"]
    per_decision = {c: [] for c in categories}
    total_ms = []

    for i in range(N_DECISIONS):
        raw_env = env._env._env
        c_hist_real, L_real, prev_action_real = raw_env.accumulator.c_hist, raw_env.accumulator.L, raw_env.previous_input
        timers = {c: 0.0 for c in categories}
        t_start = time.perf_counter()
        action, warm_mean = instrumented_plan(model, cfg, limits, plant, obs_flat, history, c_hist_real, L_real,
                                               prev_action_real, warm_mean, timers)
        total = time.perf_counter() - t_start
        total_ms.append(total * 1000.0)
        for c in categories:
            per_decision[c].append(timers[c] * 1000.0)

        obs_flat, _r, terminated, truncated, _info = env.step(action)
        history = np.concatenate([history[1:], action[None]], axis=0)
        if terminated or truncated:
            obs_flat, _ = env.reset(seed=1000 + i)
            history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)
            warm_mean = None

        if (i + 1) % 100 == 0:
            print(f"{i+1}/{N_DECISIONS} decisions, last total={total*1000:.1f}ms", flush=True)

    total_arr = np.array(total_ms)
    # "_checker_wrapper_overhead" is a DIAGNOSTIC cross-check only (total time
    # inside instrumented_check_batch, which forward_kinematics +
    # constraint_evaluation already fully account for, up to a few ms of
    # Python-loop overhead) -- excluded from the 9-bucket sum below to avoid
    # double-counting the same wall-clock time twice.
    accounting_categories = [c for c in categories if c != "_checker_wrapper_overhead"]
    accounted_sum = np.sum([np.array(per_decision[c]) for c in accounting_categories], axis=0)
    other_overhead = total_arr - accounted_sum

    report = {"n_decisions": N_DECISIONS, "checkpoint": str(CHECKPOINT),
              "planner_config": {"horizon": cfg.horizon, "num_samples": cfg.num_samples,
                                  "num_pi_trajs": cfg.num_pi_trajs, "iterations": cfg.iterations},
              "total": percentile_report(total_arr),
              "other_overhead": percentile_report(other_overhead)}
    for c in categories:
        report[c] = percentile_report(np.array(per_decision[c]))

    print(json.dumps(report, indent=2))
    with open(OUT_DIR / "section7_timing_decomposition.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {OUT_DIR / 'section7_timing_decomposition.json'}")


if __name__ == "__main__":
    main()
