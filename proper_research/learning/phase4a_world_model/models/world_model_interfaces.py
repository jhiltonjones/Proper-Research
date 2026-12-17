"""Phase 4A Section 11: clean module interfaces for a future TD-MPC2-
style world model. ONLY the dynamics-learning / physical-prediction
components (ObservationEncoder, LatentDynamics, PhysicalDecoder,
ContextEncoder) are implemented and trained this phase (they already
exist, in substance, as transition_models.py's Models B/C/D). The
reward predictor, actor/policy prior, critic, and planner below are
INTERFACE STUBS ONLY -- defined so later phases can implement them
against a stable contract, per the directive's explicit instruction
("define clean future interfaces... without training those components
yet"). None of these stub classes are trained, called in a loop, or
used anywhere in this phase's experiments; calling .forward() on one
raises NotImplementedError on purpose.

Standard TD-MPC2 (Hansen et al. 2024) is decoder-free: it never
reconstructs an interpretable observation, only a latent state used
for reward/value prediction. This repo's extension is NOT decoder-
free -- Section 12 requires an interpretable physical prediction (tip
position, future beam shape) for honest evaluation against a real
instrument, so PhysicalDecoder exists where standard TD-MPC2 would
have nothing. This is a deliberate, disclosed architectural deviation,
not an oversight.
"""
from __future__ import annotations

import torch
import torch.nn as nn

LATENT_DIM = 64
CONTEXT_DIM = 8


class ObservationEncoder(nn.Module):
    """observation -> latent. In this phase, Models B/C/D operate
    directly on the (normalized) observable flat vector without a
    separate learned encoder -- this class documents where one would
    sit for a later phase that wants a richer latent (e.g. to also
    encode full node positions, or raw camera features)."""

    def __init__(self, obs_dim: int, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.obs_dim, self.latent_dim = obs_dim, latent_dim
        self.net = nn.Sequential(nn.Linear(obs_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class LatentDynamics(nn.Module):
    """(latent, action, context) -> next latent. This phase's Models
    B/C/D are the DECODED (interpretable) equivalent of this; a later
    TD-MPC2 integration would train this latent-space version instead
    and attach PhysicalDecoder only for evaluation/visualization, not
    for the planner's inner loop (matching standard TD-MPC2's
    decoder-free planning)."""

    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = 7, context_dim: int = CONTEXT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim + context_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, latent: torch.Tensor, action: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([latent, action, context], dim=-1))


class PhysicalDecoder(nn.Module):
    """latent -> interpretable physical outputs (tip position, and in
    a later phase, full node positions). This phase's Models B/C/D
    ARE this decoder, fused with LatentDynamics (they map straight
    from observation+action to tip displacement, never passing
    through an abstract latent) -- kept fused deliberately for this
    phase's bounded scope; a later phase can split them as sketched
    here without changing the training data format."""

    def __init__(self, latent_dim: int = LATENT_DIM, output_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(), nn.Linear(32, output_dim))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


class RewardPredictor(nn.Module):
    """STUB -- not trained this phase. (latent, action) -> scalar
    reward. A later phase would supervise this against Section 5's
    TaskInfo-derived tracking error once joint actor-critic RL starts
    (explicitly out of scope here: "do not begin unrestricted policy
    optimization... this phase")."""

    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = 7):
        super().__init__()
        self.latent_dim, self.action_dim = latent_dim, action_dim

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Section 11 stub: reward prediction is not trained or used in Phase 4A.")


class ActorPrior(nn.Module):
    """STUB -- not trained this phase. latent -> action distribution
    parameters, for a later sampling-based planner's proposal prior."""

    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = 7):
        super().__init__()
        self.latent_dim, self.action_dim = latent_dim, action_dim

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Section 11 stub: actor/policy prior is not trained or used in Phase 4A.")


class CriticNetwork(nn.Module):
    """STUB -- not trained this phase. (latent, action) -> value estimate."""

    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = 7):
        super().__init__()
        self.latent_dim, self.action_dim = latent_dim, action_dim

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Section 11 stub: critic is not trained or used in Phase 4A.")


class SamplingBasedTrajectoryOptimizer:
    """STUB -- not run this phase. Would use LatentDynamics +
    RewardPredictor + ActorPrior + CriticNetwork (MPPI/CEM-style, as
    in TD-MPC2) to pick action sequences; this phase's own
    evaluate_candidate_sequences() in envs/world_model_env.py already
    does the GROUND-TRUTH-SIMULATOR equivalent of this loop's
    SCORING step (not its sampling/optimization step), useful as a
    reference when this stub is implemented."""

    def __init__(self, dynamics: LatentDynamics, reward: RewardPredictor, actor: ActorPrior, critic: CriticNetwork):
        self.dynamics, self.reward, self.actor, self.critic = dynamics, reward, actor, critic

    def plan(self, latent: torch.Tensor, horizon: int, n_samples: int) -> torch.Tensor:
        raise NotImplementedError("Section 11 stub: planning is not implemented or run in Phase 4A.")


class SequenceReplayBuffer:
    """STUB (data-structure only, unused this phase): would store
    (obs, action, reward, next_obs) SEQUENCES (not single transitions)
    for a later phase's TD-MPC2-style training, which needs temporally
    contiguous windows rather than the i.i.d.-shuffled single-step
    samples this phase's train_models.py uses."""

    def __init__(self, capacity: int, sequence_len: int):
        self.capacity, self.sequence_len = capacity, sequence_len
        self._episodes: list = []

    def add_episode(self, episode) -> None:
        self._episodes.append(episode)

    def sample(self, batch_size: int):
        raise NotImplementedError("Section 11 stub: sequence sampling is not implemented or used in Phase 4A.")


__all__ = [
    "ObservationEncoder", "LatentDynamics", "PhysicalDecoder", "RewardPredictor", "ActorPrior", "CriticNetwork",
    "SamplingBasedTrajectoryOptimizer", "SequenceReplayBuffer", "LATENT_DIM", "CONTEXT_DIM",
]
