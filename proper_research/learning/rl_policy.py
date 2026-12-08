"""A tiny Gaussian-MLP policy trained with REINFORCE, numpy-only.

Deliberately separate from ``jacobian_model.py``: the task is explicit
that the supervised Jacobian regressor and the RL policy that SELECTS
actions must be kept distinct, even though both happen to be small numpy
MLPs here (no third-party ML framework is installed -- see
``jacobian_model.py``'s module docstring). This module shares no code
and no weights with the Jacobian model.

This is a plain REINFORCE (score-function) policy-gradient with a moving
-average baseline, fixed (not state-dependent) diagonal action std. It
is intentionally the simplest correct policy-gradient method, sized for
the "short, bounded training smoke test" the task asks for, not a
production RL algorithm -- see ``runs/rl_smoke_v1/README`` (written by
``scripts/rl_train_smoke.py``) for the actual bounded budget used and
the resulting learning curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _glorot(rng: np.random.Generator, n_in: int, n_out: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-limit, limit, size=(n_in, n_out))


@dataclass
class GaussianMLPPolicy:
    obs_dim: int
    action_dim: int
    hidden_dim: int = 32
    action_std: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.W1 = _glorot(rng, self.obs_dim, self.hidden_dim)
        self.b1 = np.zeros(self.hidden_dim)
        self.W2 = _glorot(rng, self.hidden_dim, self.action_dim)
        self.b2 = np.zeros(self.action_dim)
        self._adam_state = {
            name: {"m": np.zeros_like(getattr(self, name)), "v": np.zeros_like(getattr(self, name)), "t": 0}
            for name in ("W1", "b1", "W2", "b2")
        }
        self.obs_mean = np.zeros(self.obs_dim)
        self.obs_std = np.ones(self.obs_dim)

    def set_obs_normalization(self, obs_mean: np.ndarray, obs_std: np.ndarray) -> None:
        self.obs_mean = obs_mean
        self.obs_std = obs_std + 1e-8

    def _forward(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs_n = (obs - self.obs_mean) / self.obs_std
        z1 = obs_n @ self.W1 + self.b1
        a1 = np.tanh(z1)
        mean = a1 @ self.W2 + self.b2
        return {"obs_n": obs_n, "z1": z1, "a1": a1, "mean": mean}

    def act(self, obs: np.ndarray, rng: np.random.Generator, deterministic: bool = False) -> tuple[np.ndarray, dict]:
        cache = self._forward(obs[None, :])
        mean = cache["mean"][0]
        if deterministic:
            return mean, cache
        action = mean + rng.normal(scale=self.action_std, size=mean.shape)
        return action, cache

    def _adam_step(self, grads: dict[str, np.ndarray], lr: float, beta1=0.9, beta2=0.999, eps=1e-8) -> None:
        for name, grad in grads.items():
            state = self._adam_state[name]
            state["t"] += 1
            state["m"] = beta1 * state["m"] + (1 - beta1) * grad
            state["v"] = beta2 * state["v"] + (1 - beta2) * (grad**2)
            m_hat = state["m"] / (1 - beta1 ** state["t"])
            v_hat = state["v"] / (1 - beta2 ** state["t"])
            update = lr * m_hat / (np.sqrt(v_hat) + eps)
            setattr(self, name, getattr(self, name) - update)

    def reinforce_update(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
        lr: float,
    ) -> float:
        """One REINFORCE gradient step over a batch of (obs, action, advantage)."""
        cache = self._forward(observations)
        mean = cache["mean"]
        # d(-logprob * advantage)/d(mean) for a Gaussian with fixed std.
        d_mean = advantages[:, None] * (mean - actions) / (self.action_std**2) / len(observations)

        dW2 = cache["a1"].T @ d_mean
        db2 = d_mean.sum(axis=0)
        d_a1 = d_mean @ self.W2.T
        d_z1 = d_a1 * (1.0 - cache["a1"] ** 2)
        dW1 = cache["obs_n"].T @ d_z1
        db1 = d_z1.sum(axis=0)

        self._adam_step({"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}, lr)
        return float(np.mean(advantages))


__all__ = ["GaussianMLPPolicy"]
