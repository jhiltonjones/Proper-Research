"""Phase 5A Section 9 -- TD-MPC2 latent world model, scaled down for a
single physical system (magnetic guidewire) with a ~43-dim observation
and 7-dim action, instead of TD-MPC2's original multi-embodiment/pixel
setting. Architecture follows the official reference implementation's
`common/world_model.py` (confirmed by direct source read, Phase 5A
Section 3) component-for-component, with explicitly disclosed
deviations:

1. **Physical decoder** (`predicted_tip = decoder(z)`) -- does not exist
   in standard TD-MPC2 (decoder-free by design). Added here per the
   directive's explicit instruction, trained with its own supervised
   loss (Section 10), purely for inspectability during planning.
2. **Delay-aware dynamics input** -- official TD-MPC2's dynamics is
   `z' = d(z, a)`, a single current action. Ours is
   `z' = d(z, action_window)` where `action_window` is the last
   `DELAY_WINDOW` actions (current + the 2 physically-delayed previous
   ones, matching the real 2-sample joint delay -- directive's explicit
   Section 9 requirement), not just the current action.
3. **No task embedding, and a stricter physical/task separation than the
   original paper.** Official TD-MPC2's dynamics function for its
   multi-embodiment setting is `z' = d(z, a, task)` -- the task
   embedding is concatenated into the DYNAMICS input too, since in that
   setting "task" can mean a different physical embodiment with
   genuinely different dynamics. That is wrong for us: our "task" only
   ever means "which Cartesian path do you want to follow," which must
   never change the beam's actual physical response. So here, the
   **encoder, dynamics, and physical decoder only ever see
   `ObservableState`'s 23 physical dims** (`OBS_PHYS_DIM`); a separate
   20-dim `TaskInfo` vector (`TASK_DIM`, Section 6's TaskInfo fields,
   used raw -- no embedding table, since this is single-task) is
   concatenated only into the reward head, Q-ensemble, and policy prior,
   which legitimately depend on the goal. "Changing the desired target
   must not change the predicted physical response to an identical state
   and action sequence" (directive's explicit Section 9 check) therefore
   holds **by construction** (the dynamics function has no path through
   which `task` could reach it), verified in Section 10's regression
   tests, not merely by convention as the original multi-task paper's
   design would have allowed.
4. **Much smaller scale** -- latent_dim=64 (vs 512), mlp_dim=128 (vs
   512), num_q=3 (vs 5), num_bins=51 (vs 101) -- all disclosed, not
   claimed equivalent to the official sizing.

Kept faithful to the original: SimNorm latent normalization, discrete/
two-hot regression for reward and value (not plain MSE), a Q-ensemble
with random-2-of-N target minimum (REDQ-style), EMA target critic,
stochastic max-entropy tanh-squashed policy prior, LayerNorm+Mish MLPs
throughout, zero-init on the reward head's and one Q-head's final layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 43  # GuidewireTrackingEnv.FLAT_OBS_DIM (Section 6) -- the raw flat observation
OBS_PHYS_DIM = 23  # ObservableState only -- what the encoder/dynamics/decoder see
TASK_DIM = 20  # TaskInfo only -- what the reward/Q/policy see, concatenated after encoding
ACTION_DIM = 7


def split_obs(obs_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split GuidewireTrackingEnv's 43-dim flat observation into the
    physical part (fed to encoder/dynamics/decoder) and the task part
    (fed only to reward/Q/policy) -- the boundary matches
    `guidewire_env._flatten_observation`'s own concatenation order
    exactly (ObservableState's 23 dims first, then TaskInfo's 20)."""
    return obs_flat[..., :OBS_PHYS_DIM], obs_flat[..., OBS_PHYS_DIM:]
DELAY_WINDOW = 3  # current action + 2 physically-delayed previous ones (DELAY_SAMPLES_JOINTS=2)
LATENT_DIM = 64
MLP_DIM = 128
SIMNORM_GROUPS = 8  # LATENT_DIM must be divisible by this
NUM_Q = 3
NUM_BINS = 51
VMIN, VMAX = -20.0, 20.0
LOG_STD_MIN, LOG_STD_MAX = -10.0, 2.0


class SimNorm(nn.Module):
    """Splits the input into `groups` equal chunks and applies a softmax
    within each chunk (official TD-MPC2's latent normalization -- keeps
    the latent on a bounded simplex-of-simplices manifold instead of an
    unconstrained real vector, found by the original authors to stabilize
    multi-step latent rollouts)."""

    def __init__(self, dim: int, groups: int = SIMNORM_GROUPS):
        super().__init__()
        assert dim % groups == 0
        self.groups = groups
        self.group_size = dim // groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[:-1] + (self.groups, self.group_size)
        return F.softmax(x.view(shape), dim=-1).view(x.shape)


def _mlp(in_dim: int, hidden: int, out_dim: int, n_hidden: int = 2, final_act: nn.Module | None = None) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.Mish()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    if final_act is not None:
        layers.append(final_act)
    return nn.Sequential(*layers)


def two_hot_encode(x: torch.Tensor, vmin: float = VMIN, vmax: float = VMAX, num_bins: int = NUM_BINS) -> torch.Tensor:
    """Soft two-hot target distribution over `num_bins` linearly spaced
    bins in [vmin, vmax] -- official TD-MPC2's discrete regression target
    for reward/value (confirmed, Phase 5A Section 3)."""
    x = x.clamp(vmin, vmax)
    bin_width = (vmax - vmin) / (num_bins - 1)
    idx = (x - vmin) / bin_width
    lo = idx.floor().long().clamp(0, num_bins - 1)
    hi = (lo + 1).clamp(0, num_bins - 1)
    w_hi = (idx - lo.float()).clamp(0, 1)
    w_lo = 1.0 - w_hi
    out = torch.zeros(*x.shape, num_bins, device=x.device, dtype=x.dtype)
    out.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def bins_to_value(logits: torch.Tensor, vmin: float = VMIN, vmax: float = VMAX, num_bins: int = NUM_BINS) -> torch.Tensor:
    """Expected value of the discrete distribution under softmax(logits)."""
    probs = F.softmax(logits, dim=-1)
    bins = torch.linspace(vmin, vmax, num_bins, device=logits.device, dtype=logits.dtype)
    return (probs * bins).sum(dim=-1)


def discrete_regression_loss(logits: torch.Tensor, target: torch.Tensor, vmin: float = VMIN, vmax: float = VMAX, num_bins: int = NUM_BINS) -> torch.Tensor:
    target_dist = two_hot_encode(target, vmin, vmax, num_bins)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target_dist * log_probs).sum(dim=-1)


class Encoder(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, latent_dim: int = LATENT_DIM, hidden: int = MLP_DIM):
        super().__init__()
        self.net = _mlp(obs_dim, hidden, latent_dim, final_act=SimNorm(latent_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DelayAwareDynamics(nn.Module):
    """z' = d(z, action_window) -- action_window is DELAY_WINDOW actions
    flattened (current + the physically-delayed previous ones), not just
    the current action (deviation #2, module docstring)."""

    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = ACTION_DIM, delay_window: int = DELAY_WINDOW, hidden: int = MLP_DIM):
        super().__init__()
        self.net = _mlp(latent_dim + action_dim * delay_window, hidden, latent_dim, final_act=SimNorm(latent_dim))

    def forward(self, z: torch.Tensor, action_window: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, action_window], dim=-1))


class RewardHead(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = ACTION_DIM, task_dim: int = TASK_DIM, hidden: int = MLP_DIM, num_bins: int = NUM_BINS):
        super().__init__()
        self.net = _mlp(latent_dim + action_dim + task_dim, hidden, num_bins)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, a, task], dim=-1))


class QEnsemble(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = ACTION_DIM, task_dim: int = TASK_DIM, hidden: int = MLP_DIM,
                 num_bins: int = NUM_BINS, num_q: int = NUM_Q, dropout: float = 0.01):
        super().__init__()
        self.num_q = num_q
        self.qs = nn.ModuleList()
        for i in range(num_q):
            net = nn.Sequential(
                nn.Linear(latent_dim + action_dim + task_dim, hidden), nn.LayerNorm(hidden), nn.Mish(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Mish(),
                nn.Linear(hidden, num_bins),
            )
            if i == 0:  # official: zero-init one member's final layer (Section 3's confirmed init.weight_init pattern)
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
            self.qs.append(net)

    def forward(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, a, task], dim=-1)
        return torch.stack([q(x) for q in self.qs], dim=0)  # (num_q, batch, num_bins)


class PolicyPrior(nn.Module):
    """Stochastic, max-entropy, tanh-squashed policy over the latent --
    official TD-MPC2's p(z, task) (confirmed, Section 3), not a
    deterministic DDPG-style actor (that was the ORIGINAL TD-MPC's
    design)."""

    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = ACTION_DIM, task_dim: int = TASK_DIM, hidden: int = MLP_DIM):
        super().__init__()
        self.net = _mlp(latent_dim + task_dim, hidden, action_dim * 2)
        self.action_dim = action_dim

    def forward(self, z: torch.Tensor, task: torch.Tensor, *, deterministic: bool = False):
        out = self.net(torch.cat([z, task], dim=-1))
        mu, log_std = out[..., : self.action_dim], out[..., self.action_dim:]
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        if deterministic:
            pre_tanh = mu
        else:
            pre_tanh = mu + std * torch.randn_like(mu)
        action = torch.tanh(pre_tanh)
        log_prob = (-0.5 * ((pre_tanh - mu) / (std + 1e-6)) ** 2 - log_std - 0.5 * torch.log(torch.tensor(2 * torch.pi))).sum(-1)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(-1)  # tanh correction
        entropy = (log_std + 0.5 * torch.log(torch.tensor(2 * torch.pi * torch.e))).sum(-1)
        return action, log_prob, entropy


class PhysicalDecoder(nn.Module):
    """predicted_tip = decoder(z) -- Phase 5A's explicit, disclosed
    extension beyond standard (decoder-free) TD-MPC2 (deviation #1)."""

    def __init__(self, latent_dim: int = LATENT_DIM, hidden: int = MLP_DIM):
        super().__init__()
        self.net = _mlp(latent_dim, hidden, 3)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class WorldModel(nn.Module):
    def __init__(self, obs_phys_dim: int = OBS_PHYS_DIM, task_dim: int = TASK_DIM, action_dim: int = ACTION_DIM, latent_dim: int = LATENT_DIM,
                 delay_window: int = DELAY_WINDOW, hidden: int = MLP_DIM, num_q: int = NUM_Q, num_bins: int = NUM_BINS):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.delay_window = delay_window
        self.encoder = Encoder(obs_phys_dim, latent_dim, hidden)
        self.dynamics = DelayAwareDynamics(latent_dim, action_dim, delay_window, hidden)
        self.reward_head = RewardHead(latent_dim, action_dim, task_dim, hidden, num_bins)
        self.qs = QEnsemble(latent_dim, action_dim, task_dim, hidden, num_bins, num_q)
        self.pi = PolicyPrior(latent_dim, action_dim, task_dim, hidden)
        self.decoder = PhysicalDecoder(latent_dim, hidden)

    def encode(self, obs_phys: torch.Tensor) -> torch.Tensor:
        """obs_phys must already be split via `split_obs` -- ONLY the
        23-dim physical part, never the task part (see module docstring,
        deviation #3)."""
        return self.encoder(obs_phys)

    def next_latent(self, z: torch.Tensor, action_window: torch.Tensor) -> torch.Tensor:
        return self.dynamics(z, action_window)

    def predicted_reward(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        return bins_to_value(self.reward_head(z, a, task))

    def predicted_q(self, z: torch.Tensor, a: torch.Tensor, task: torch.Tensor, *, reduce: str = "min2") -> torch.Tensor:
        logits = self.qs(z, a, task)  # (num_q, batch, num_bins)
        values = bins_to_value(logits)  # (num_q, batch)
        if reduce == "min2":
            idx = torch.randperm(values.shape[0])[:2]
            return values[idx].min(dim=0).values
        if reduce == "mean":
            return values.mean(dim=0)
        if reduce == "all":
            return values
        raise ValueError(reduce)

    def predicted_tip(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def act(self, obs_flat: torch.Tensor, *, deterministic: bool = False):
        obs_phys, task = split_obs(obs_flat)
        z = self.encode(obs_phys)
        action, log_prob, entropy = self.pi(z, task, deterministic=deterministic)
        return action, z, log_prob, entropy

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = [
    "WorldModel", "Encoder", "DelayAwareDynamics", "RewardHead", "QEnsemble", "PolicyPrior", "PhysicalDecoder",
    "SimNorm", "two_hot_encode", "bins_to_value", "discrete_regression_loss",
    "OBS_DIM", "OBS_PHYS_DIM", "TASK_DIM", "ACTION_DIM", "DELAY_WINDOW", "LATENT_DIM", "MLP_DIM", "NUM_Q", "NUM_BINS", "VMIN", "VMAX",
    "split_obs",
]
