"""Phase 5A Section 10 -- TD-MPC2 training objective.

Reproduces the official loss structure (Phase 5A Section 3's confirmed
read of `tdmpc2.py`): latent rollout consistency, discrete reward
regression, discrete TD value regression against an EMA target critic
with the random-2-of-N minimum (REDQ-style), and a separate max-entropy
policy-prior loss -- plus our own disclosed extension, a supervised
physical-decoder loss. Two optimizers, exactly as official: one for the
encoder+dynamics+reward+Q (+ decoder, our addition), one for the policy
prior -- so the policy's entropy-regularized objective never back-props
into the world model it is evaluated against (confirmed official
behavior: `pi_optim` and `optim` are separate `torch.optim.Adam`
instances).

Deviations from official hyperparameters, disclosed: much smaller
horizon/batch and explicit per-term weights chosen for this problem's
own reward scale (Section 8), not copied from the 80-task benchmark
config.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from proper_research.learning.phase5a_tdmpc2.models.world_model import (
    WorldModel, split_obs, discrete_regression_loss, bins_to_value,
)


@dataclass
class TrainerConfig:
    lr: float = 3e-4
    pi_lr: float = 3e-4
    gamma: float = 0.95
    rho: float = 0.5           # per-step time-decay weight within the horizon (official default)
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    value_coef: float = 0.1
    decoder_coef: float = 1.0  # our own disclosed extension's loss weight
    entropy_coef: float = 1e-3
    ema_tau: float = 0.01
    grad_clip: float = 20.0


class TDMPC2Trainer:
    def __init__(self, model: WorldModel, target: WorldModel, cfg: TrainerConfig = TrainerConfig()):
        self.model = model
        self.target = target
        self.target.load_state_dict(model.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.cfg = cfg

        wm_params = (
            list(model.encoder.parameters()) + list(model.dynamics.parameters())
            + list(model.reward_head.parameters()) + list(model.qs.parameters())
            + list(model.decoder.parameters())
        )
        self.optim = torch.optim.Adam(wm_params, lr=cfg.lr)
        self.pi_optim = torch.optim.Adam(model.pi.parameters(), lr=cfg.pi_lr)

    @torch.no_grad()
    def _ema_update(self) -> None:
        tau = self.cfg.ema_tau
        for p, tp in zip(self.model.parameters(), self.target.parameters()):
            tp.data.lerp_(p.data, tau)

    def update(self, batch: dict) -> dict:
        cfg = self.cfg
        m = self.model
        device = next(m.parameters()).device
        obs = torch.as_tensor(batch["obs"], device=device)          # (B, H+1, OBS_DIM)
        action = torch.as_tensor(batch["action"], device=device)    # (B, H, ACTION_DIM)
        action_window = torch.as_tensor(batch["action_window"], device=device)
        reward = torch.as_tensor(batch["reward"], device=device)    # (B, H)
        true_tip = torch.as_tensor(batch["true_tip"], device=device)  # (B, H+1, 3)
        done = torch.as_tensor(batch["done"], device=device)        # (B, H)
        mask = torch.as_tensor(batch["mask"], device=device)        # (B, H)
        B, H = action.shape[0], action.shape[1]

        obs_phys, task = split_obs(obs)  # (B, H+1, *)

        # encode every real step once (used for consistency targets, Q targets, decoder supervision)
        with torch.no_grad():
            z_encoded_target = self.target.encoder(obs_phys.reshape(B * (H + 1), -1)).reshape(B, H + 1, -1)
        z_encoded = m.encoder(obs_phys.reshape(B * (H + 1), -1)).reshape(B, H + 1, -1)

        decoder_loss = (mask.sum() > 0) and True
        decoder_pred = m.decoder(z_encoded.reshape(B * (H + 1), -1)).reshape(B, H + 1, 3)
        decoder_err = F.mse_loss(decoder_pred, true_tip, reduction="none").mean(-1)  # (B, H+1)
        decoder_loss_val = decoder_err.mean()

        rho_weights = torch.tensor([cfg.rho ** t for t in range(H)], device=device)

        z = z_encoded[:, 0]  # rollout starts from the real encoded first state
        consistency_terms, reward_terms, value_terms = [], [], []
        for t in range(H):
            z_next_pred = m.dynamics(z, action_window[:, t])
            target_z = z_encoded_target[:, t + 1]
            consistency_terms.append(mask[:, t] * F.mse_loss(z_next_pred, target_z, reduction="none").mean(-1))

            r_logits = m.reward_head(z, action[:, t], task[:, t])
            reward_terms.append(mask[:, t] * discrete_regression_loss(r_logits, reward[:, t]))

            with torch.no_grad():
                next_task = task[:, t + 1]
                next_action, _, _ = self.target.pi(z_encoded_target[:, t + 1], next_task, deterministic=False)
                target_q_logits = self.target.qs(z_encoded_target[:, t + 1], next_action, next_task)
                target_q_values = bins_to_value(target_q_logits)  # (num_q, B)
                idx = torch.randperm(target_q_values.shape[0])[:2]
                target_q_min = target_q_values[idx].min(dim=0).values
                td_target = reward[:, t] + cfg.gamma * (1.0 - done[:, t]) * target_q_min

            q_logits = m.qs(z, action[:, t], task[:, t])  # (num_q, B, num_bins)
            q_loss_per_head = torch.stack([discrete_regression_loss(q_logits[i], td_target) for i in range(q_logits.shape[0])], dim=0)
            value_terms.append(mask[:, t] * q_loss_per_head.mean(dim=0))

            z = z_next_pred  # roll forward on the model's OWN prediction, not the encoded truth

        consistency = (torch.stack(consistency_terms, dim=1) * rho_weights).sum(1).mean()
        reward_loss = (torch.stack(reward_terms, dim=1) * rho_weights).sum(1).mean()
        value_loss = (torch.stack(value_terms, dim=1) * rho_weights).sum(1).mean()

        total_loss = (
            cfg.consistency_coef * consistency
            + cfg.reward_coef * reward_loss
            + cfg.value_coef * value_loss
            + cfg.decoder_coef * decoder_loss_val
        )

        self.optim.zero_grad(set_to_none=True)
        total_loss.backward()
        wm_grad_norm = torch.nn.utils.clip_grad_norm_(
            list(m.encoder.parameters()) + list(m.dynamics.parameters()) + list(m.reward_head.parameters())
            + list(m.qs.parameters()) + list(m.decoder.parameters()), cfg.grad_clip)
        self.optim.step()

        # policy loss: separate optimizer, frozen world model (encoder/dynamics/Q treated as constant here)
        z0_detached = z_encoded[:, 0].detach()
        task0 = task[:, 0]
        pi_action, log_prob, _entropy = m.pi(z0_detached, task0, deterministic=False)
        with torch.no_grad():
            pass
        q_pi = m.predicted_q(z0_detached, pi_action, task0, reduce="mean")
        pi_loss = (cfg.entropy_coef * log_prob - q_pi).mean()

        self.pi_optim.zero_grad(set_to_none=True)
        pi_loss.backward()
        pi_grad_norm = torch.nn.utils.clip_grad_norm_(m.pi.parameters(), cfg.grad_clip)
        self.pi_optim.step()

        self._ema_update()

        return {
            "total_loss": total_loss.item(), "consistency": consistency.item(), "reward_loss": reward_loss.item(),
            "value_loss": value_loss.item(), "decoder_loss": decoder_loss_val.item(), "pi_loss": pi_loss.item(),
            "wm_grad_norm": float(wm_grad_norm), "pi_grad_norm": float(pi_grad_norm),
        }


__all__ = ["TDMPC2Trainer", "TrainerConfig"]
