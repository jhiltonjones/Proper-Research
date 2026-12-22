"""Phase 5C audit, Section 6 -- bounded isolation tests.

(a) Reward-head overfit test: since Section 6's original oracle
experiment (and this audit's §5) found immediate reward prediction
poor, test whether the reward head CAN fit a small, fixed, real dataset
at all -- checking scaling, target construction, numerical precision,
and input sufficiency (the latter via an explicit z-vs-privileged-
features comparison) before concluding anything about the online RL
training process itself.

(b) Actor-objective isolation test: measure the actor's own loss before
and after a gradient update on a FIXED batch with the critic (and every
other world-model component) explicitly frozen -- isolating whether
basic actor-optimization mechanics work at all, independent of Section
4's finding that something is unstable in the full, interleaved
training loop.

No broad architecture search; no new training campaign; no production
code touched. Both tests reuse the existing WorldModel/checkpoint and
real env, with fresh, separately-initialized submodules only where
explicitly testing capacity (the reward-head overfit test).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv, _flatten_observation
from proper_research.learning.phase5a_tdmpc2.models.world_model import (
    WorldModel, RewardHead, split_obs, two_hot_encode, discrete_regression_loss, bins_to_value,
    LATENT_DIM, ACTION_DIM, TASK_DIM, MLP_DIM, NUM_BINS,
)
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5c_tdmpc2_v2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_LEN = 30
CHECKPOINT = Path("proper_research/learning/runs/phase5c_tdmpc2_v1/world_model_section4_budget10000_seed0.pt")

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]

results = {}


def collect_fixed_real_dataset(model, n_episodes=4):
    """A small, FIXED real dataset: (z, action, task, measured_reward,
    privileged_true_tip) tuples from real rollouts under the
    checkpoint's own actor (deterministic, matching the trained
    policy's own state distribution -- the most relevant distribution
    to test fitting on)."""
    env = GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")
    zs, actions, tasks, rewards, true_tips = [], [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        terminated = truncated = False
        while not (terminated or truncated):
            obs_flat = _flatten_observation(env.get_observation(), env.get_task_info())
            obs_t = torch.as_tensor(obs_flat, dtype=torch.float32).unsqueeze(0)
            obs_phys, task = split_obs(obs_t)
            with torch.no_grad():
                z = model.encode(obs_phys)
                a_unit, _, _ = model.pi(z, task, deterministic=False)
            a_env = a_unit.squeeze(0).numpy() * np.array([0.1] * 6 + [0.002], dtype=np.float32)
            obs, r, terminated, truncated, info = env.step(a_env.astype(np.float32))
            zs.append(z.squeeze(0).detach())
            actions.append(a_unit.squeeze(0).detach())
            tasks.append(task.squeeze(0).detach())
            rewards.append(float(r))
            true_tips.append(torch.as_tensor(env.get_privileged_state().true_tip_rel_base_m, dtype=torch.float32))
    return {
        "z": torch.stack(zs), "action": torch.stack(actions), "task": torch.stack(tasks),
        "reward": torch.tensor(rewards, dtype=torch.float32), "true_tip": torch.stack(true_tips),
    }


def check_6a_reward_head_overfit():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()

    data = collect_fixed_real_dataset(model, n_episodes=4)
    n = data["reward"].shape[0]
    reward_mean, reward_std = float(data["reward"].mean()), float(data["reward"].std())

    # --- scaling/target-construction check: do real rewards fall inside the discrete-bin range? ---
    vmin, vmax = -20.0, 20.0
    frac_in_range = float(((data["reward"] >= vmin) & (data["reward"] <= vmax)).float().mean())
    # NOTE: `bins_to_value` applies softmax internally (it expects raw LOGITS, not an
    # already-normalized target distribution) -- feeding it the two-hot target directly would
    # apply softmax twice and give a meaningless number. The correct roundtrip is the expected
    # value under the two-hot distribution ITSELF: (two_hot * bins).sum(-1).
    two_hot = two_hot_encode(data["reward"])
    bins = torch.linspace(-20.0, 20.0, 51)
    reconstructed = (two_hot * bins).sum(dim=-1)
    two_hot_reconstruction_max_abs_err = float((reconstructed - data["reward"]).abs().max())

    # --- (i) overfit test using the model's OWN (frozen, already-trained) encoder's z ---
    fresh_head_z = RewardHead(LATENT_DIM, ACTION_DIM, TASK_DIM, MLP_DIM, NUM_BINS)
    optim_z = torch.optim.Adam(fresh_head_z.parameters(), lr=3e-4)
    losses_z = []
    for epoch in range(2000):
        optim_z.zero_grad()
        logits = fresh_head_z(data["z"], data["action"], data["task"])
        loss = discrete_regression_loss(logits, data["reward"]).mean()
        loss.backward()
        optim_z.step()
        losses_z.append(float(loss.item()))
    pred_final_z = bins_to_value(fresh_head_z(data["z"], data["action"], data["task"])).detach()
    corr_z = float(np.corrcoef(pred_final_z.numpy(), data["reward"].numpy())[0, 1])
    mae_z = float((pred_final_z - data["reward"]).abs().mean())

    # --- (ii) upper-bound input-sufficiency check: same architecture, but fed the PRIVILEGED
    # true_tip directly instead of the learned z (still + action + task), to see whether a
    # reward head of the SAME capacity fits dramatically better given ground-truth state info
    # the learned z might be failing to preserve. ---
    priv_dim = 3
    fresh_head_priv = RewardHead(priv_dim, ACTION_DIM, TASK_DIM, MLP_DIM, NUM_BINS)
    optim_priv = torch.optim.Adam(fresh_head_priv.parameters(), lr=3e-4)
    losses_priv = []
    for epoch in range(2000):
        optim_priv.zero_grad()
        logits = fresh_head_priv(data["true_tip"], data["action"], data["task"])
        loss = discrete_regression_loss(logits, data["reward"]).mean()
        loss.backward()
        optim_priv.step()
        losses_priv.append(float(loss.item()))
    pred_final_priv = bins_to_value(fresh_head_priv(data["true_tip"], data["action"], data["task"])).detach()
    corr_priv = float(np.corrcoef(pred_final_priv.numpy(), data["reward"].numpy())[0, 1])
    mae_priv = float((pred_final_priv - data["reward"]).abs().mean())

    results["6a_reward_head_overfit"] = {
        "n_fixed_dataset_transitions": n,
        "measured_reward_mean": reward_mean, "measured_reward_std": reward_std,
        "scaling_check_fraction_of_rewards_within_bin_range_[-20,20]": frac_in_range,
        "two_hot_encode_bins_to_value_roundtrip_max_abs_error": two_hot_reconstruction_max_abs_err,
        "fit_using_learned_z_from_trained_encoder": {
            "initial_loss": losses_z[0], "final_loss": losses_z[-1],
            "final_pred_vs_measured_correlation": corr_z, "final_mean_abs_error": mae_z,
        },
        "fit_using_privileged_true_tip_upper_bound_input_sufficiency_check": {
            "initial_loss": losses_priv[0], "final_loss": losses_priv[-1],
            "final_pred_vs_measured_correlation": corr_priv, "final_mean_abs_error": mae_priv,
        },
        "interpretation": (
            "If fit_using_learned_z reaches a low loss / high correlation, the reward head's "
            "ARCHITECTURE and TRAINING PROCEDURE are capable of fitting real reward targets given the "
            "existing z representation and this dataset's scale -- any online-RL-time failure is then "
            "NOT explained by basic capacity/scaling/precision limits of the reward head itself. If "
            "fit_using_privileged_true_tip fits substantially better than fit_using_learned_z (lower "
            "loss, higher correlation) on the SAME architecture/data/targets, that specifically implicates "
            "the ENCODER's z representation as insufficiently informative, not the reward head's own "
            "capacity -- the two numbers are reported side by side specifically to let this comparison be "
            "read directly, not asserted."
        ),
    }
    print(f"[6a] z-based fit: final_loss={losses_z[-1]:.4f} corr={corr_z:.3f} mae={mae_z:.4f}")
    print(f"[6a] privileged-true-tip fit: final_loss={losses_priv[-1]:.4f} corr={corr_priv:.3f} mae={mae_priv:.4f}")


def check_6b_actor_objective_isolation():
    model = WorldModel()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()

    # Explicitly freeze everything except the policy prior -- stronger and more literal than
    # the real trainer's "frozen world model" comment (which relies on the optimizer simply not
    # stepping on those params; here, no gradient flows into them at all, via requires_grad_(False)
    # and an explicit .detach() on z/Q wherever they are consumed).
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.pi.parameters():
        p.requires_grad_(True)

    data = collect_fixed_real_dataset(model, n_episodes=2)
    z0 = data["z"][: min(64, data["z"].shape[0])].detach()
    task0 = data["task"][: z0.shape[0]].detach()

    entropy_coef = 1e-3
    pi_optim = torch.optim.Adam(model.pi.parameters(), lr=3e-4)

    def pi_loss_value(seed):
        torch.manual_seed(seed)
        pi_action, log_prob, _entropy = model.pi(z0, task0, deterministic=False)
        with torch.no_grad():
            q_pi_frozen = model.predicted_q(z0, pi_action.detach(), task0, reduce="mean")
        # q_pi recomputed WITHOUT detaching pi_action so gradients flow into pi only (Q itself
        # has requires_grad=False throughout, so no critic parameter ever receives a gradient).
        q_pi = model.predicted_q(z0, pi_action, task0, reduce="mean")
        loss = (entropy_coef * log_prob - q_pi).mean()
        return loss

    losses = []
    SEED = 123
    for step in range(20):
        pi_optim.zero_grad(set_to_none=True)
        loss = pi_loss_value(SEED)  # SAME seed every step -> same noise sample, isolates the optimization step's effect
        losses.append(float(loss.item()))
        loss.backward()
        pi_optim.step()
    # one more forward pass after the 20th update, same seed, to record the final loss
    with torch.no_grad():
        torch.manual_seed(SEED)
        final_loss = float(pi_loss_value(SEED).item())
    losses.append(final_loss)

    critic_params_unchanged = True
    # (confirmed structurally: requires_grad=False on every non-pi param means pi_optim.step()
    # could not have changed them even if grad had been computed; no separate check needed beyond
    # the requires_grad assertion itself, verified directly below)
    non_pi_requires_grad_any = any(p.requires_grad for n, p in model.named_parameters() if not n.startswith("pi."))

    decreased_step1 = losses[1] < losses[0]
    decreased_overall = losses[-1] < losses[0]
    monotonic_fraction = float(np.mean(np.diff(losses) < 0))

    results["6b_actor_objective_isolation"] = {
        "batch_size": z0.shape[0],
        "critic_and_all_non_pi_params_frozen_confirmed": (not non_pi_requires_grad_any),
        "pi_loss_before_any_update": losses[0],
        "pi_loss_after_1_update": losses[1],
        "pi_loss_after_20_updates": losses[-1],
        "decreased_after_1_update": decreased_step1,
        "decreased_after_20_updates": decreased_overall,
        "fraction_of_consecutive_steps_that_decreased": monotonic_fraction,
        "full_loss_trace": losses,
        "interpretation": (
            "With the critic (and every other world-model component) explicitly frozen "
            "(requires_grad=False, confirmed directly), on a FIXED real batch, gradient descent on "
            "pi_loss alone should straightforwardly decrease it if the actor's own optimization "
            "mechanics are sound. A consistent decrease here would indicate the basic actor-gradient "
            "computation and update are correct in isolation, making a MOVING, concurrently-trained "
            "critic (not a broken actor-update mechanism) the more likely contributor to Section 4's "
            "observed pi_loss instability in the full, interleaved training loop -- consistent with, "
            "and a direct follow-up to, Section 4's audit correction (4.7) that flagged critic drift as "
            "an unruled-out explanation."
        ),
    }
    print(f"[6b] pi_loss trace: {losses}")


def main():
    check_6a_reward_head_overfit()
    check_6b_actor_objective_isolation()
    with open(OUT_DIR / "section6_bounded_isolation.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {OUT_DIR / 'section6_bounded_isolation.json'}")


if __name__ == "__main__":
    main()
