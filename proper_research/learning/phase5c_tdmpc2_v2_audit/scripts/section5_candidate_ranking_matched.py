"""Phase 5C audit, Section 5 -- redo the candidate-ranking (offline
oracle) experiment with matched objectives, more decision points, an
explicit uncertainty treatment, and three SEPARATED comparisons:
immediate reward, finite-horizon return (terminal value excluded), and
terminal-value contribution (under an explicitly specified, executed
common continuation policy).

Does not modify the planner, the checker, or any production code --
reuses `ConstrainedMPPIPlanner`'s own `_latent_rollout_return` logic
(copied here, not reimplemented differently, specifically so the
finite-horizon and terminal components can be separated; the per-step
arithmetic is identical to the original method) and the real env's
save_state()/restore_state() for oracle replay.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.baselines import AnalyticalLinearizedMPCBaseline
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import (
    ConstrainedMPPIPlanner, PlannerConfig, clip_candidates_to_acceleration_feasible, shift_task_for_stage,
)
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 30
HORIZON = 5
CONTINUATION_K = 10  # common continuation policy length, ticks, beyond the horizon
N_RANDOM_CANDIDATES = 40
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")
DECISION_TICKS = list(range(0, 14))  # 14 decision points; 13+HORIZON(5)+CONTINUATION_K(10)=28 < 29-tick episode

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env():
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


@torch.no_grad()
def rollout_breakdown(model, gamma, z0, task0, action_window_history, candidates_unit):
    """Exact copy of ConstrainedMPPIPlanner._latent_rollout_return's
    arithmetic, but returning the finite-horizon sum, the terminal-value
    term, and the per-step predicted rewards SEPARATELY instead of only
    their total."""
    N, H, A = candidates_unit.shape
    limits_high = torch.as_tensor([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s])
    candidates_env = candidates_unit * limits_high
    z = z0.expand(N, -1).clone()
    task_n = task0.expand(N, -1)
    hist = action_window_history.unsqueeze(0).expand(N, -1, -1).clone()
    per_step_reward = torch.zeros(N, H)
    finite_horizon_return = torch.zeros(N)
    for t in range(H):
        a_t = candidates_env[:, t]
        action_window = torch.cat([hist, a_t.unsqueeze(1)], dim=1).reshape(N, -1)
        task_t = shift_task_for_stage(task_n, t)
        r = model.predicted_reward(z, a_t, task_t)
        per_step_reward[:, t] = r
        finite_horizon_return += (gamma ** t) * r
        z = model.dynamics(z, action_window)
        hist = torch.cat([hist[:, 1:], a_t.unsqueeze(1)], dim=1)
    task_terminal = shift_task_for_stage(task_n, H - 1)
    terminal_action, _, _ = model.pi(z, task_terminal, deterministic=True)
    terminal_q_policy_continuation = model.predicted_q(z, terminal_action, task_terminal, reduce="mean")
    zero_action_batch = torch.zeros(N, 7)
    terminal_q_zero_continuation = model.predicted_q(z, zero_action_batch, task_terminal, reduce="mean")
    return {
        "per_step_reward": per_step_reward, "finite_horizon_return": finite_horizon_return,
        "terminal_q_policy_continuation": terminal_q_policy_continuation,
        "terminal_q_zero_continuation": terminal_q_zero_continuation,
    }


def build_candidate_population(planner, z0, hist_t, prev_action_real, teacher_action_seq, seed):
    cfg = planner.cfg
    rng = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(N_RANDOM_CANDIDATES, HORIZON, 7, generator=rng) * cfg.init_std
    gaussian = gaussian.clamp(-1.0, 1.0)
    zero_cand = torch.zeros(1, HORIZON, 7)
    teacher_cand_env = torch.as_tensor(teacher_action_seq, dtype=torch.float32).unsqueeze(0)
    limits_high = torch.as_tensor([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s])
    teacher_cand = (teacher_cand_env / limits_high).clamp(-1.0, 1.0)
    candidates = torch.cat([gaussian, zero_cand, teacher_cand], dim=0)
    candidates_env_raw = (candidates * limits_high).numpy()
    candidates_env = clip_candidates_to_acceleration_feasible(candidates_env_raw, prev_action_real, DEFAULT_LIMITS)
    labels = [f"random_{i}" for i in range(N_RANDOM_CANDIDATES)] + ["zero", "teacher"]
    return candidates_env, labels


def get_teacher_action_sequence(env, teacher):
    """Run the teacher closed-loop for HORIZON ticks on a snapshot-cloned
    env (never mutating the caller's real env), returning its own chosen
    H-step action sequence."""
    snap = env.save_state()
    teacher.reset()
    seq = []
    for _ in range(HORIZON):
        a = teacher.act(env)
        seq.append(a.copy())
        _, _, terminated, truncated, _ = env.step(a)
        if terminated or truncated:
            break
    env.restore_state(snap)
    while len(seq) < HORIZON:
        seq.append(seq[-1].copy() if seq else np.zeros(7, dtype=np.float32))
    return np.array(seq[:HORIZON], dtype=np.float32)


def oracle_replay(env, candidate_env_seq, gamma):
    """Replay one candidate's H-step action sequence through the REAL
    env from the CURRENT saved snapshot, then continue for
    CONTINUATION_K more ticks under the common zero-action continuation
    policy. Returns measured per-step rewards/terms for the horizon,
    the finite-horizon measured return, the continuation return, and
    whether/where a constraint violation occurred. Restores the env to
    its pre-call state before returning -- never contaminates the
    caller's persistent rollout."""
    snap = env.save_state()
    measured_rewards, reward_terms_list = [], []
    violated_at = None
    for t in range(HORIZON):
        _, r, terminated, truncated, info = env.step(candidate_env_seq[t].astype(np.float32))
        measured_rewards.append(float(r))
        reward_terms_list.append(info.get("reward_terms"))
        if terminated:
            violated_at = t
            break
        if truncated:
            break
    finite_horizon_measured = sum((gamma ** t) * r for t, r in enumerate(measured_rewards))

    continuation_rewards = []
    if violated_at is None:
        for k in range(CONTINUATION_K):
            _, r, terminated, truncated, info = env.step(np.zeros(7, dtype=np.float32))
            continuation_rewards.append(float(r))
            if terminated or truncated:
                break
    continuation_return_measured = sum((gamma ** k) * r for k, r in enumerate(continuation_rewards))

    env.restore_state(snap)
    return {
        "measured_per_step_reward": measured_rewards,
        "measured_reward_terms_first_step": reward_terms_list[0] if reward_terms_list else None,
        "measured_finite_horizon_return": finite_horizon_measured,
        "violated_at_step": violated_at,
        "n_horizon_steps_completed": len(measured_rewards),
        "continuation_return_measured": continuation_return_measured,
        "n_continuation_steps_completed": len(continuation_rewards),
    }


def spearman_with_p(x, y):
    n = len(x)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0, 1.0
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if n > 2:
        t_stat = rho * np.sqrt((n - 2) / max(1e-12, (1 - rho ** 2)))
        # Two-sided p-value via Student's t approximation (standard for Spearman at moderate n)
        from math import erf, sqrt
        z = t_stat / sqrt(2)
        p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
        p = max(0.0, min(1.0, 2 * (1 - _t_cdf_approx(abs(t_stat), n - 2))))
    else:
        p = 1.0
    return rho, p


def _t_cdf_approx(t, df):
    """Standard normal approximation to the Student-t CDF, adequate for
    df>=10 (all our n=42-candidate tests have df=40) -- avoids a SciPy
    dependency for a one-off p-value."""
    from math import erf, sqrt
    x = t * (1 - 1 / (4 * df)) / sqrt(1 + t * t / (2 * df))
    return 0.5 * (1 + erf(x / sqrt(2)))


def bootstrap_ci_over_points(values, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    boots = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [5, 95])
    return float(np.mean(values)), float(lo), float(hi)


def main():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    plant = NonlinearFreeSpacePlant()
    cfg = PlannerConfig(horizon=HORIZON)
    planner = ConstrainedMPPIPlanner(model, plant, cfg, DEFAULT_LIMITS)
    checker = FullHorizonConstraintChecker(plant, DEFAULT_LIMITS)
    teacher = AnalyticalLinearizedMPCBaseline(horizon=HORIZON, seed=0)

    env = make_env()
    obs, _ = env.reset(seed=0)
    history = np.zeros((model.delay_window - 1, 7), dtype=np.float32)

    decision_results = []
    tick = 0
    max_tick_needed = max(DECISION_TICKS)
    while tick <= max_tick_needed:
        if tick in DECISION_TICKS:
            raw_env = env._env._env
            c_hist_real = list(raw_env.accumulator.c_hist)
            L_real = float(raw_env.accumulator.L)
            prev_action_real = np.asarray(raw_env.previous_input, dtype=float).copy()

            obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
            obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
            obs_phys, task0 = split_obs(obs_t)
            z0 = model.encode(obs_phys)
            hist_t = torch.as_tensor(history, dtype=torch.float32)

            teacher_seq = get_teacher_action_sequence(env, teacher)
            candidates_env, labels = build_candidate_population(planner, z0, hist_t, prev_action_real, teacher_seq, seed=tick)
            candidates_unit = torch.as_tensor(
                candidates_env / np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s]),
                dtype=torch.float32)

            pred = rollout_breakdown(model, cfg.gamma, z0, task0, hist_t, candidates_unit)

            oracle_rows = []
            for i, label in enumerate(labels):
                feasible_i, _m = checker.check_single(c_hist_real, L_real, prev_action_real, candidates_env[i], check_tcp=True)
                replay = oracle_replay(env, candidates_env[i], cfg.gamma)
                oracle_rows.append({"label": label, "feasible": bool(feasible_i), **replay})

            n_feasible = sum(1 for o in oracle_rows if o["feasible"])
            measured_finite = np.array([o["measured_finite_horizon_return"] for o in oracle_rows])
            predicted_finite = pred["finite_horizon_return"].numpy()
            predicted_full_policy = predicted_finite + (cfg.gamma ** HORIZON) * pred["terminal_q_policy_continuation"].numpy()

            spearman_finite, p_finite = spearman_with_p(predicted_finite, measured_finite)
            spearman_full, p_full = spearman_with_p(predicted_full_policy, measured_finite)  # measured has no terminal term by construction (apples: ranking stability check)

            immediate_pred = pred["per_step_reward"][:, 0].numpy()
            immediate_measured = np.array([o["measured_per_step_reward"][0] if o["measured_per_step_reward"] else np.nan for o in oracle_rows])
            valid = ~np.isnan(immediate_measured)
            immediate_corr, immediate_p = spearman_with_p(immediate_pred[valid], immediate_measured[valid])
            immediate_abs_err = float(np.mean(np.abs(immediate_pred[valid] - immediate_measured[valid])))
            immediate_range_pred = (float(np.min(immediate_pred[valid])), float(np.max(immediate_pred[valid])))
            immediate_range_measured = (float(np.min(immediate_measured[valid])), float(np.max(immediate_measured[valid])))

            best_idx_oracle = int(np.argmax(measured_finite))
            zero_idx = labels.index("zero")
            best_improvement_over_holding = float(measured_finite[best_idx_oracle] - measured_finite[zero_idx])

            selected_idx_finite_only = int(np.argmax(predicted_finite))
            selected_idx_with_terminal = int(np.argmax(predicted_full_policy))
            selection_changed_by_terminal_value = selected_idx_finite_only != selected_idx_with_terminal

            selected_true_return = float(measured_finite[selected_idx_with_terminal])
            selection_regret = float(measured_finite[best_idx_oracle] - selected_true_return)

            # Terminal value accuracy: matched against the REAL continuation return under the
            # SAME common (zero-action) continuation policy.
            continuation_measured = np.array([o["continuation_return_measured"] for o in oracle_rows])
            terminal_q_zero = pred["terminal_q_zero_continuation"].numpy()
            valid_continuation = np.array([o["violated_at_step"] is None for o in oracle_rows])
            if valid_continuation.sum() >= 3:
                term_corr, term_p = spearman_with_p(terminal_q_zero[valid_continuation], continuation_measured[valid_continuation])
                term_abs_err = float(np.mean(np.abs(terminal_q_zero[valid_continuation] - continuation_measured[valid_continuation])))
            else:
                term_corr, term_p, term_abs_err = None, None, None

            decision_results.append({
                "tick": tick,
                "n_candidates": len(labels), "n_oracle_feasible": n_feasible,
                "oracle_finite_horizon_return_range": (float(np.min(measured_finite)), float(np.max(measured_finite))),
                "comparison_a_immediate_reward": {
                    "predicted_range": immediate_range_pred, "measured_range": immediate_range_measured,
                    "mean_abs_error": immediate_abs_err, "spearman_corr": immediate_corr, "p_value": immediate_p,
                    "first_step_reward_term_breakdown_example": oracle_rows[0]["measured_reward_terms_first_step"],
                },
                "comparison_b_finite_horizon_return_no_terminal": {
                    "spearman_corr": spearman_finite, "p_value": p_finite,
                    "selected_idx_by_finite_only": selected_idx_finite_only, "selected_label": labels[selected_idx_finite_only],
                },
                "comparison_c_terminal_value": {
                    "selection_changed_by_adding_terminal_value": selection_changed_by_terminal_value,
                    "selected_idx_with_terminal": selected_idx_with_terminal, "selected_label_with_terminal": labels[selected_idx_with_terminal],
                    "spearman_corr_full_vs_measured_finite": spearman_full, "p_value_full": p_full,
                    "terminal_value_accuracy_vs_common_zero_continuation": {
                        "common_continuation_policy": "zero action, repeated for 10 ticks beyond the horizon",
                        "spearman_corr": term_corr, "p_value": term_p, "mean_abs_error": term_abs_err,
                        "n_candidates_with_valid_continuation": int(valid_continuation.sum()),
                    },
                },
                "best_candidate_improvement_over_holding": best_improvement_over_holding,
                "selected_candidate_true_return": selected_true_return,
                "selection_regret": selection_regret,
                "selected_candidate_feasible": oracle_rows[selected_idx_with_terminal]["feasible"],
                "best_candidate_label": labels[best_idx_oracle],
                "teacher_candidate_measured_finite_return": float(measured_finite[labels.index("teacher")]),
                "zero_candidate_measured_finite_return": float(measured_finite[zero_idx]),
            })
            print(f"tick={tick}: spearman_finite={spearman_finite:.3f} (p={p_finite:.3f}) immediate_corr={immediate_corr:.3f} "
                  f"(p={immediate_p:.3f}) regret={selection_regret:.4f} best_improve_over_hold={best_improvement_over_holding:.4f} "
                  f"n_feasible={n_feasible}/{len(labels)}", flush=True)

        # advance the REAL rollout by one tick using the training-screened actor (a reasonable,
        # already-characterized real policy -- Section 3's actor_with_training_screen) so decision
        # points come from a real, representative trajectory, not an artificially static one.
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            a_unit, _z, _logp, _ent = model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=True)
        limits_high = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s])
        proposed = (a_unit.squeeze(0).numpy() * limits_high).astype(np.float64)
        raw_env = env._env._env
        prev_action = np.asarray(raw_env.previous_input, dtype=float).copy()
        max_delta = 0.99 * DEFAULT_LIMITS.joint_acceleration_limit_rad_s2 * 0.1
        screened = proposed.copy()
        screened[:6] = prev_action[:6] + np.clip(proposed[:6] - prev_action[:6], -max_delta, max_delta)
        feasible, _m = checker.check_single(list(raw_env.accumulator.c_hist), float(raw_env.accumulator.L), prev_action,
                                             screened.reshape(1, 7), check_tcp=True)
        action = screened.astype(np.float32) if feasible else np.zeros(7, dtype=np.float32)
        obs, r, terminated, truncated, info = env.step(action)
        history = np.concatenate([history[1:], action[None]], axis=0)
        tick += 1
        if terminated or truncated:
            break

    # ---- Aggregate uncertainty treatment (not just the mean) ----
    finite_corrs = [d["comparison_b_finite_horizon_return_no_terminal"]["spearman_corr"] for d in decision_results]
    immediate_corrs = [d["comparison_a_immediate_reward"]["spearman_corr"] for d in decision_results]
    mean_finite, lo_finite, hi_finite = bootstrap_ci_over_points(finite_corrs)
    mean_immediate, lo_immediate, hi_immediate = bootstrap_ci_over_points(immediate_corrs)
    n_sig_finite = sum(1 for d in decision_results if d["comparison_b_finite_horizon_return_no_terminal"]["p_value"] < 0.05)
    n_sig_immediate = sum(1 for d in decision_results if d["comparison_a_immediate_reward"]["p_value"] < 0.05)

    summary = {
        "n_decision_points": len(decision_results),
        "decision_ticks": DECISION_TICKS,
        "finite_horizon_return_correlation": {"mean": mean_finite, "90pct_bootstrap_ci_over_points": [lo_finite, hi_finite],
                                               "n_points_individually_significant_at_p<0.05": n_sig_finite, "n_points_total": len(decision_results)},
        "immediate_reward_correlation": {"mean": mean_immediate, "90pct_bootstrap_ci_over_points": [lo_immediate, hi_immediate],
                                          "n_points_individually_significant_at_p<0.05": n_sig_immediate, "n_points_total": len(decision_results)},
        "mean_selection_regret": float(np.mean([d["selection_regret"] for d in decision_results])),
        "mean_best_improvement_over_holding": float(np.mean([d["best_candidate_improvement_over_holding"] for d in decision_results])),
        "fraction_selections_changed_by_terminal_value": float(np.mean([d["comparison_c_terminal_value"]["selection_changed_by_adding_terminal_value"] for d in decision_results])),
        "fraction_selected_candidate_feasible": float(np.mean([d["selected_candidate_feasible"] for d in decision_results])),
    }

    with open(OUT_DIR / "section5_candidate_ranking_matched.json", "w") as f:
        json.dump({"summary": summary, "per_decision": decision_results}, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved {OUT_DIR / 'section5_candidate_ranking_matched.json'}")


if __name__ == "__main__":
    main()
