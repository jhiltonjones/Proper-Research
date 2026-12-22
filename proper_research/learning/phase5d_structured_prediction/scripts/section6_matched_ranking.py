"""Phase 5D Section 6 -- matched candidate-ranking experiment at horizons
H=5 and H=15, across INDEPENDENT episodes (not adjacent ticks of one
rollout -- the directive's explicit correction to this project's own
earlier practice; a note is appended to the Phase 5C audit's Section 5
pointing here). Three evaluators score the IDENTICAL candidate set with
the IDENTICAL explicit V2 objective (`score_tip_trajectory`):
  A. analytical local-Jacobian predictor
  B. the structured learned beam predictor (Phase 5D, seed-0 anchored)
  C. the real nonlinear plant (offline oracle, via save/restore replay)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.models.analytical_jacobian_baseline import linearize
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.baselines import AnalyticalLinearizedMPCBaseline
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase5b_constrained_tdmpc2.models.constrained_planner import shift_task_for_stage, clip_candidates_to_acceleration_feasible
from proper_research.learning.phase5b_constrained_tdmpc2.models.constraint_checker import FullHorizonConstraintChecker
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks
from proper_research.learning.phase5d_structured_prediction.models.explicit_objective import (
    predict_tips_jacobian, predict_tips_structured, score_tip_trajectory,
)
from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import (
    StructuredTipPredictor, propagate_state7_sequence,
)

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 30
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")
STRUCTURED_CHECKPOINT = OUT_DIR / "structured_predictor_anchored_seed0.pt"
N_EPISODES = 10
N_RANDOM_CANDIDATES = 15
H_MAX = 15
HORIZONS = [5, 15]
GAMMA = 0.95
LIMITS_HIGH = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s])

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env():
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


def policy_proposal_sequence(model: WorldModel, obs_flat: np.ndarray, H: int) -> np.ndarray:
    """The frozen actor's OWN proposed H-step env-unit action sequence,
    unrolled via its own latent dynamics (exactly the planner's pi_trajs
    mechanism, reused) -- NOT a single action repeated."""
    obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
    obs_phys, task = split_obs(obs_t)
    with torch.no_grad():
        z = model.encode(obs_phys)
        hist = torch.zeros(1, model.delay_window - 1, 7)
        seq = np.zeros((H, 7), dtype=np.float32)
        limits_high_t = torch.as_tensor(LIMITS_HIGH, dtype=torch.float32)
        for t in range(H):
            task_t = shift_task_for_stage(task, t)
            a_unit, _, _ = model.pi(z, task_t, deterministic=False)
            a_env_t = a_unit * limits_high_t
            seq[t] = a_env_t.squeeze(0).numpy().astype(np.float32)
            action_window = torch.cat([hist, a_env_t.unsqueeze(1)], dim=1).reshape(1, -1)
            z = model.dynamics(z, action_window)
            hist = torch.cat([hist[:, 1:], a_env_t.unsqueeze(1)], dim=1)
    return seq


def get_teacher_sequence(env: GuidewireTrackingEnv, teacher: AnalyticalLinearizedMPCBaseline, H: int) -> np.ndarray:
    snap = env.save_state()
    teacher.reset()
    seq = []
    for _ in range(H):
        a = teacher.act(env)
        seq.append(a.copy())
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    env.restore_state(snap)
    while len(seq) < H:
        seq.append(seq[-1].copy() if seq else np.zeros(7, dtype=np.float32))
    return np.array(seq[:H], dtype=np.float32)


def oracle_rollout(env: GuidewireTrackingEnv, action_seq_env: np.ndarray, present_tip: np.ndarray) -> dict:
    snap = env.save_state()
    tips = [present_tip.copy()]
    terminated_at = None
    for t in range(action_seq_env.shape[0]):
        _, r, term, trunc, info = env.step(action_seq_env[t].astype(np.float32))
        tips.append(env.get_privileged_state().true_tip_rel_base_m.copy())
        if term:
            terminated_at = t
            break
        if trunc:
            break
    env.restore_state(snap)
    return {"tips": np.array(tips[1:]), "n_steps": len(tips) - 1, "terminated_at": terminated_at}


def main():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    structured = StructuredTipPredictor.load(STRUCTURED_CHECKPOINT)
    plant = NonlinearFreeSpacePlant()
    checker = FullHorizonConstraintChecker(plant, DEFAULT_LIMITS)
    teacher = AnalyticalLinearizedMPCBaseline(horizon=H_MAX, seed=0)

    per_episode = []
    for ep in range(N_EPISODES):
        env = make_env()
        obs, _ = env.reset(seed=1000 + ep)
        lead_in = ep % 4  # 0-3 ticks of lead-in under the screened actor, varying across episodes for diversity
        raw_env = env._env._env
        prev_action = np.zeros(7)
        for _ in range(lead_in):
            obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
            with torch.no_grad():
                a_unit, _, _, _ = model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=True)
            a_env = (a_unit.squeeze(0).numpy() * LIMITS_HIGH).astype(np.float32)
            env.step(a_env)
            prev_action = a_env

        c_hist_real = list(raw_env.accumulator.c_hist)
        L_real = float(raw_env.accumulator.L)
        prev_action_real = np.asarray(raw_env.previous_input, dtype=float).copy()
        present_tip = env.get_privileged_state().true_tip_rel_base_m.copy()
        present_state7 = np.concatenate([c_hist_real[max(0, len(c_hist_real) - 1 - raw_env.accumulator.delay_samples)], [L_real]])
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        task_info = env.get_task_info()
        preview = np.asarray(task_info.reference_preview_rel_base_m) if task_info.reference_preview_rel_base_m is not None else None

        zero_seq = np.zeros((H_MAX, 7), dtype=np.float32)
        teacher_seq = get_teacher_sequence(env, teacher, H_MAX)
        policy_seq = policy_proposal_sequence(model, obs_flat, H_MAX)
        rng = np.random.default_rng(2000 + ep)
        gaussian_unit = rng.normal(0, 0.5, size=(N_RANDOM_CANDIDATES, H_MAX, 7)).clip(-1, 1)
        gaussian_env_raw = gaussian_unit * LIMITS_HIGH
        gaussian_env = clip_candidates_to_acceleration_feasible(gaussian_env_raw, prev_action_real, DEFAULT_LIMITS)

        candidates = {"zero": zero_seq, "teacher": teacher_seq, "policy": policy_seq}
        for i in range(N_RANDOM_CANDIDATES):
            candidates[f"random_{i}"] = gaussian_env[i]
        labels = list(candidates.keys())

        episode_result = {"episode": ep, "lead_in": lead_in, "horizons": {}}

        for H in HORIZONS:
            if preview is not None and preview.shape[0] >= H:
                desired_seq = preview[:H]
            elif task_info.desired_tip_rel_base_m is not None:
                desired_seq = np.tile(task_info.desired_tip_rel_base_m, (H, 1))
            else:
                desired_seq = np.zeros((H, 3))

            rows = []
            for label in labels:
                seq_full = candidates[label]
                seq_H = seq_full[:H]
                state7_seq = propagate_state7_sequence(c_hist_real, L_real, prev_action_real, seq_H)

                tips_A = predict_tips_jacobian(plant, present_state7, state7_seq)
                tips_B = predict_tips_structured(structured, plant, present_tip, present_state7, state7_seq)
                oracle = oracle_rollout(env, seq_H, present_tip)
                tips_C = oracle["tips"]
                H_eff = tips_C.shape[0]  # may be < H if the oracle terminated early

                score_A = score_tip_trajectory(tips_A[:H_eff], state7_seq[:H_eff], prev_action_real, present_state7, seq_H[:H_eff], desired_seq[:H_eff], None, lead_in, GAMMA)
                score_B = score_tip_trajectory(tips_B[:H_eff], state7_seq[:H_eff], prev_action_real, present_state7, seq_H[:H_eff], desired_seq[:H_eff], None, lead_in, GAMMA)
                score_C = score_tip_trajectory(tips_C, state7_seq[:H_eff], prev_action_real, present_state7, seq_H[:H_eff], desired_seq[:H_eff], None, lead_in, GAMMA)

                feasible, margins = checker.check_single(c_hist_real, L_real, prev_action_real, seq_H, check_tcp=True)
                tip_err_A = np.linalg.norm(tips_A[:H_eff] - tips_C, axis=1) * 1000.0
                tip_err_B = np.linalg.norm(tips_B[:H_eff] - tips_C, axis=1) * 1000.0
                disp_true = tips_C[0] - present_tip
                disp_A = tips_A[0] - present_tip
                disp_B = tips_B[0] - present_tip
                cos_A = float(np.dot(disp_true, disp_A) / (np.linalg.norm(disp_true) * np.linalg.norm(disp_A) + 1e-12))
                cos_B = float(np.dot(disp_true, disp_B) / (np.linalg.norm(disp_true) * np.linalg.norm(disp_B) + 1e-12))

                rows.append({
                    "label": label, "H_eff": H_eff, "terminated_early": oracle["terminated_at"] is not None,
                    "return_A": score_A["finite_horizon_return"], "return_B": score_B["finite_horizon_return"],
                    "return_C_oracle": score_C["finite_horizon_return"],
                    "tip_err_A_by_lead_mm": tip_err_A.tolist(), "tip_err_B_by_lead_mm": tip_err_B.tolist(),
                    "directional_cosine_A_lead1": cos_A, "directional_cosine_B_lead1": cos_B,
                    "feasible": bool(feasible), "margins": {k: v for k, v in margins.items() if k != "reason"},
                    "cost_terms_oracle_first_step": score_C["terms_per_step"][0] if score_C["terms_per_step"] else None,
                })

            returns_A = np.array([r["return_A"] for r in rows])
            returns_B = np.array([r["return_B"] for r in rows])
            returns_C = np.array([r["return_C_oracle"] for r in rows])
            selected_A = labels[int(np.argmax(returns_A))]
            selected_B = labels[int(np.argmax(returns_B))]
            best_oracle_idx = int(np.argmax(returns_C))
            best_oracle_label = labels[best_oracle_idx]
            zero_idx = labels.index("zero")

            def rank_corr(x, y):
                rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
                return float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 and np.std(ry) > 0 else 0.0

            episode_result["horizons"][H] = {
                "rows": rows,
                "spearman_A_vs_oracle": rank_corr(returns_A, returns_C),
                "spearman_B_vs_oracle": rank_corr(returns_B, returns_C),
                "selected_by_A": selected_A, "selected_by_B": selected_B, "oracle_best": best_oracle_label,
                "regret_A": float(returns_C[best_oracle_idx] - returns_C[labels.index(selected_A)]),
                "regret_B": float(returns_C[best_oracle_idx] - returns_C[labels.index(selected_B)]),
                "oracle_best_improvement_over_holding": float(returns_C[best_oracle_idx] - returns_C[zero_idx]),
                "oracle_zero_is_best": bool(best_oracle_label == "zero"),
                "oracle_teacher_return": float(returns_C[labels.index("teacher")]),
                "oracle_zero_return": float(returns_C[zero_idx]),
                "selected_A_feasible": rows[labels.index(selected_A)]["feasible"],
                "selected_B_feasible": rows[labels.index(selected_B)]["feasible"],
            }
        per_episode.append(episode_result)
        msg = f"episode {ep}: " + " | ".join(
            f"H={H} oracle_best={episode_result['horizons'][H]['oracle_best']} "
            f"improve_over_hold={episode_result['horizons'][H]['oracle_best_improvement_over_holding']:.4f}"
            for H in HORIZONS
        )
        print(msg, flush=True)

    summary = {}
    for H in HORIZONS:
        zero_best_frac = np.mean([ep["horizons"][H]["oracle_zero_is_best"] for ep in per_episode])
        improve = np.array([ep["horizons"][H]["oracle_best_improvement_over_holding"] for ep in per_episode])
        regret_A = np.array([ep["horizons"][H]["regret_A"] for ep in per_episode])
        regret_B = np.array([ep["horizons"][H]["regret_B"] for ep in per_episode])
        spear_A = np.array([ep["horizons"][H]["spearman_A_vs_oracle"] for ep in per_episode])
        spear_B = np.array([ep["horizons"][H]["spearman_B_vs_oracle"] for ep in per_episode])
        rng = np.random.default_rng(0)

        def boot_ci(x):
            b = [float(np.mean(rng.choice(x, size=len(x), replace=True))) for _ in range(5000)]
            return float(np.mean(x)), float(np.percentile(b, 5)), float(np.percentile(b, 95))

        summary[H] = {
            "n_independent_episodes": len(per_episode),
            "fraction_zero_is_oracle_best": float(zero_best_frac),
            "mean_best_improvement_over_holding": boot_ci(improve),
            "mean_regret_A_jacobian": boot_ci(regret_A), "mean_regret_B_structured": boot_ci(regret_B),
            "mean_spearman_A_vs_oracle": boot_ci(spear_A), "mean_spearman_B_vs_oracle": boot_ci(spear_B),
            "selected_A_feasible_frac": float(np.mean([ep["horizons"][H]["selected_A_feasible"] for ep in per_episode])),
            "selected_B_feasible_frac": float(np.mean([ep["horizons"][H]["selected_B_feasible"] for ep in per_episode])),
        }
    print(json.dumps(summary, indent=2, default=str))
    with open(OUT_DIR / "section6_matched_ranking.json", "w") as f:
        json.dump({"summary": summary, "per_episode": per_episode}, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section6_matched_ranking.json'}")


if __name__ == "__main__":
    main()
