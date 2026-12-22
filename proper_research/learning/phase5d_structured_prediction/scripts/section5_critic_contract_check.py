"""Phase 5D Section 5 -- verify the frozen TD-MPC2 critic's evaluation
contract BEFORE any terminal-value comparison, per the directive's
explicit instruction: "Q(s, zero) ordinarily means one zero action
followed by its defined continuation policy. It is not automatically
the return from ten consecutive zero actions."

Confirmed directly from `tdmpc2_trainer.py`'s TD-target construction
(`td_target = reward + gamma*(1-done)*Q_target(z', a'~target.pi(z'))`):
Q(s,a) is trained to represent "take a once, then follow the LEARNED
POLICY forever after" (standard actor-critic/SARSA bootstrap) -- NOT
"take a, then repeat a forever." This script quantifies exactly how
large the resulting mismatch is if that contract is ignored (which is
what this project's OWN Phase 5C audit Section 5 did when it compared
`predicted_q(z, zero, task)` against a REAL 10-tick all-zero rollout --
flagged and corrected here, in both directions: against the WRONG
(zero-forever) comparison and the CORRECT (zero-once-then-actor-
continuation) comparison).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel, split_obs
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 30
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")
CONTINUATION_K = 10
GAMMA = 0.95
N_DECISION_POINTS = 10

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env():
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


def main():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()

    env = make_env()
    obs, _ = env.reset(seed=0)
    results = []

    for i in range(N_DECISION_POINTS):
        snap = env.save_state()
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
        obs_phys, task0 = split_obs(obs_t)
        with torch.no_grad():
            z0 = model.encode(obs_phys)
            q_zero = float(model.predicted_q(z0, torch.zeros(1, 7), task0, reduce="mean").item())

        # (A) WRONG comparison (what the Phase 5C audit's Section 5 did): zero repeated
        # CONTINUATION_K times.
        rewards_zero_forever = []
        for k in range(CONTINUATION_K):
            _, r, term, trunc, _ = env.step(np.zeros(7, dtype=np.float32))
            rewards_zero_forever.append(float(r))
            if term or trunc:
                break
        return_zero_forever = sum((GAMMA ** k) * r for k, r in enumerate(rewards_zero_forever))
        env.restore_state(snap)

        # (B) CORRECT, contract-matched comparison: ONE zero action, then follow the
        # trained actor's OWN (stochastic) policy for the rest of the continuation --
        # exactly what Q(s, zero) is defined to represent.
        _, r0, term0, trunc0, _ = env.step(np.zeros(7, dtype=np.float32))
        rewards_matched = [float(r0)]
        if not (term0 or trunc0):
            for k in range(CONTINUATION_K - 1):
                obs_flat_k = _flatten_observation(env.get_observation(), env.get_task_info())
                with torch.no_grad():
                    a_unit, _, _, _ = model.act(torch.as_tensor(obs_flat_k).unsqueeze(0), deterministic=False)
                limits_high = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s])
                a_env = (a_unit.squeeze(0).numpy() * limits_high).astype(np.float32)
                _, r_k, term_k, trunc_k, _ = env.step(a_env)
                rewards_matched.append(float(r_k))
                if term_k or trunc_k:
                    break
        return_matched = sum((GAMMA ** k) * r for k, r in enumerate(rewards_matched))
        env.restore_state(snap)

        results.append({
            "decision_index": i, "q_zero_predicted": q_zero,
            "wrong_comparison_zero_forever_return": return_zero_forever,
            "wrong_comparison_abs_error": abs(q_zero - return_zero_forever),
            "correct_comparison_zero_once_then_actor_return": return_matched,
            "correct_comparison_abs_error": abs(q_zero - return_matched),
        })
        print(f"[{i}] Q(s,zero)={q_zero:.4f}  zero-forever-return={return_zero_forever:.4f} (err={abs(q_zero-return_zero_forever):.4f})  "
              f"zero-once+actor-return={return_matched:.4f} (err={abs(q_zero-return_matched):.4f})", flush=True)

        # advance the real rollout by one tick (screened actor) so decision points come from a real trajectory
        obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
        with torch.no_grad():
            a_unit, _, _, _ = model.act(torch.as_tensor(obs_flat).unsqueeze(0), deterministic=True)
        limits_high = np.array([DEFAULT_LIMITS.joint_velocity_limit_rad_s] * 6 + [DEFAULT_LIMITS.insertion_rate_limit_m_s])
        action = (a_unit.squeeze(0).numpy() * limits_high).astype(np.float32)
        obs, r, term, trunc, _ = env.step(action)
        if term or trunc:
            obs, _ = env.reset(seed=i + 1)

    wrong_errs = [r["wrong_comparison_abs_error"] for r in results]
    correct_errs = [r["correct_comparison_abs_error"] for r in results]
    summary = {
        "n_decision_points": N_DECISION_POINTS,
        "mean_abs_error_WRONG_zero_forever_comparison": float(np.mean(wrong_errs)),
        "mean_abs_error_CORRECT_zero_once_then_actor_comparison": float(np.mean(correct_errs)),
        "conclusion": (
            "The correct, contract-matched comparison (zero once, then the actor's own policy) "
            "is the only one that should be used to judge this critic's accuracy at Q(s,zero). "
            "The Phase 5C audit's own SECTION5_CANDIDATE_RANKING_MATCHED.md used the WRONG "
            "(zero-forever) comparison for its terminal-value-accuracy check; a correction is "
            "appended to that file pointing here."
        ),
    }
    print(json.dumps(summary, indent=2))
    with open(OUT_DIR / "section5_critic_contract_check.json", "w") as f:
        json.dump({"summary": summary, "per_decision": results}, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section5_critic_contract_check.json'}")


if __name__ == "__main__":
    main()
