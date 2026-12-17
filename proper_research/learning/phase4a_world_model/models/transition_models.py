"""Phase 4A Section 10: Models B, C, D (PyTorch, CPU-sized) plus the
simple non-learned baselines Section 10 asks for alongside them.

All models share the SAME input information (Section 14: "all models
must receive equivalent information for fair comparison aside from the
explicitly-tested history mechanism") -- the 23-dim ObservableState
flat vector plus the 7-dim action -- except Model D, whose context
encoder additionally consumes the (observable) action/observation
history, never privileged ground truth.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase4a_world_model.envs.observation_types import FLAT_VECTOR_DIM

OBS_DIM = FLAT_VECTOR_DIM  # 23
ACTION_DIM = 7
INPUT_DIM = OBS_DIM + ACTION_DIM  # 30
OUTPUT_DIM = 3  # primary output: next tip 3D displacement (base frame), Section 12
CONTEXT_DIM = 8


def _mlp(in_dim: int, hidden: int, out_dim: int, n_hidden_layers: int = 2) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
    for _ in range(n_hidden_layers - 1):
        layers += [nn.Linear(hidden, hidden), nn.ReLU()]
    layers += [nn.Linear(hidden, out_dim)]
    return nn.Sequential(*layers)


class ModelB_LearnedTransition(nn.Module):
    """Section 10 Model B: plain learned transition model, no
    analytical term at all."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = _mlp(INPUT_DIM, hidden, OUTPUT_DIM)

    def forward(self, obs_action: torch.Tensor, **_) -> torch.Tensor:
        return self.net(obs_action)


class ModelC_PhysicsResidual(nn.Module):
    """Section 10 Model C: x_next = f_analytical(x, a) + residual(obs, a).
    The analytical term is supplied by the CALLER (precomputed from
    models/analytical_jacobian_baseline.py, frozen per episode, Section
    9's nominal-physics term) -- this module only owns the residual and
    adds it. Final linear layer initialized to (near) zero so the model
    reproduces the analytical baseline exactly at init (Section 10's
    explicit numerical-initialization requirement)."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.residual = _mlp(INPUT_DIM, hidden, OUTPUT_DIM)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, obs_action: torch.Tensor, *, nominal_delta: torch.Tensor, **_) -> torch.Tensor:
        return nominal_delta + self.residual(obs_action)


class ContextEncoderGRU(nn.Module):
    """Section 10 Model D's context encoder: a small GRU over
    (observation, action, prediction-error) history, OBSERVABLE-only
    inputs. Does not assume any latent dim maps to a specific physical
    parameter (Section 10's explicit caution)."""

    def __init__(self, input_dim: int, hidden: int = CONTEXT_DIM):
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden, batch_first=True)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(history)
        return h_n[-1]


class ModelD_AdaptivePhysicsResidual(nn.Module):
    """Section 10 Model D: extends C with a history-based context."""

    def __init__(self, hidden: int = 128, context_dim: int = CONTEXT_DIM, history_input_dim: int = OBS_DIM + ACTION_DIM + OUTPUT_DIM):
        super().__init__()
        self.context_encoder = ContextEncoderGRU(history_input_dim, hidden=context_dim)
        self.residual = _mlp(INPUT_DIM + context_dim, hidden, OUTPUT_DIM)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, obs_action: torch.Tensor, *, nominal_delta: torch.Tensor, history: torch.Tensor, **_) -> torch.Tensor:
        context = self.context_encoder(history)
        resid_in = torch.cat([obs_action, context], dim=-1)
        return nominal_delta + self.residual(resid_in)


# -------------------------------------------------------------- simple, non-learned baselines (Section 10)

def constant_displacement_baseline(prev_delta: np.ndarray) -> np.ndarray:
    """Predicts the NEXT delta = the PREVIOUS observed delta (naive
    persistence); the minimum bar any learned model must clear."""
    return prev_delta


class RecursiveGainBiasCorrector:
    """Analytical prediction with a simple recursively-estimated
    scalar gain + bias correction on the predicted delta (an online,
    non-neural adaptation baseline for Section 16 -- "compare against
    a simple online parameter/gain estimator")."""

    def __init__(self, lr: float = 0.05):
        self.gain = 1.0
        self.bias = np.zeros(3)
        self.lr = lr

    def predict(self, nominal_delta: np.ndarray) -> np.ndarray:
        return self.gain * nominal_delta + self.bias

    def update(self, nominal_delta: np.ndarray, true_delta: np.ndarray) -> None:
        pred = self.predict(nominal_delta)
        err = true_delta - pred
        denom = float(np.dot(nominal_delta, nominal_delta)) + 1e-9
        self.gain += self.lr * float(np.dot(err, nominal_delta)) / denom
        self.bias += self.lr * err


__all__ = [
    "OBS_DIM", "ACTION_DIM", "INPUT_DIM", "OUTPUT_DIM", "CONTEXT_DIM",
    "ModelB_LearnedTransition", "ModelC_PhysicsResidual", "ModelD_AdaptivePhysicsResidual", "ContextEncoderGRU",
    "constant_displacement_baseline", "RecursiveGainBiasCorrector",
]
