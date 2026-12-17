"""Generic MLP position regressor for the beam-SHAPE learning study
(2026-12-13 directive) -- same style/API as ``jacobian_model.py``'s
``MLPJacobianModel``/``train()`` but with a configurable output
dimension (3 for a tip-only model, 30 for a full 10-node shape) and no
Jacobian-specific scaling baked in: targets here are plain millimetres
(see ``beam_shape_features.py``), not ``scale_jacobian``-space.

``BeamShapeModel`` optionally supports a RESIDUAL/physics-informed mode
(``residual_baseline_mm``, the F4 architecture): the network predicts a
correction on top of a precomputed deterministic baseline (the
undeformed straight-beam shape) rather than the absolute position.
``zero_init_last_layer`` makes that correction exactly 0 at
initialization, so ``predict_mm`` at epoch 0 reproduces the baseline
exactly -- the same verified-at-init discipline
``residual_geometry_jacobian_study.py`` used for the Jacobian residual
model, applied here to positions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from proper_research.learning.jacobian_model import resolve_device


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class BeamShapeModel:
    """A 2-hidden-layer tanh MLP mapping normalized features -> standardized
    position targets (millimetres, before de-standardization)."""

    input_dim: int
    output_dim: int
    hidden_dim: int = 128
    seed: int = 0
    device: str = "auto"
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        torch.manual_seed(self.seed)
        self._device = resolve_device(self.device)
        self.net = _MLP(self.input_dim, self.hidden_dim, self.output_dim).to(self._device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=self.weight_decay)
        self.x_mean = np.zeros(self.input_dim)
        self.x_std = np.ones(self.input_dim)
        self.y_mean = np.zeros(self.output_dim)
        self.y_std = np.ones(self.output_dim)

    def fit_normalization(self, X_train: np.ndarray, y_train_mm: np.ndarray, *, fit_y_mean: bool = True) -> None:
        self.x_mean = X_train.mean(axis=0)
        self.x_std = X_train.std(axis=0) + 1e-8
        y_flat = y_train_mm.reshape(len(y_train_mm), self.output_dim)
        self.y_mean = y_flat.mean(axis=0) if fit_y_mean else np.zeros(self.output_dim)
        self.y_std = y_flat.std(axis=0) + 1e-8

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self._device)

    def predict_correction_mm(self, X: np.ndarray) -> np.ndarray:
        """Raw network output in millimetres (de-standardized), BEFORE
        adding any residual baseline."""
        Xn = (X - self.x_mean) / self.x_std
        self.net.eval()
        with torch.no_grad():
            out = self.net(self._to_tensor(Xn)).cpu().numpy()
        return out * self.y_std + self.y_mean

    def train_step(self, X_batch: np.ndarray, y_batch_mm: np.ndarray, lr: float) -> float:
        y_true = y_batch_mm.reshape(y_batch_mm.shape[0], self.output_dim)
        y_true_standardized = (y_true - self.y_mean) / self.y_std
        Xn = (X_batch - self.x_mean) / self.x_std
        self.net.train()
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.optimizer.zero_grad()
        pred = self.net(self._to_tensor(Xn))
        loss = nn.functional.mse_loss(pred, self._to_tensor(y_true_standardized))
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "input_dim": self.input_dim, "output_dim": self.output_dim, "hidden_dim": self.hidden_dim,
            "seed": self.seed, "weight_decay": self.weight_decay,
            "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "x_mean": self.x_mean, "x_std": self.x_std, "y_mean": self.y_mean, "y_std": self.y_std,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, *, device: str = "auto") -> "BeamShapeModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            input_dim=payload["input_dim"], output_dim=payload["output_dim"],
            hidden_dim=payload["hidden_dim"], seed=payload["seed"],
            weight_decay=payload.get("weight_decay", 0.0), device=device,
        )
        model.net.load_state_dict(payload["state_dict"])
        model.net.to(model._device)
        model.x_mean = np.asarray(payload["x_mean"], dtype=float)
        model.x_std = np.asarray(payload["x_std"], dtype=float)
        model.y_mean = np.asarray(payload["y_mean"], dtype=float)
        model.y_std = np.asarray(payload["y_std"], dtype=float)
        return model


def zero_init_last_layer(model: BeamShapeModel) -> None:
    """Zeros the final Linear layer's weight AND bias so
    ``predict_correction_mm`` returns exactly 0 for any input, regardless
    of normalization. Combined with ``fit_y_mean=False`` (target mean
    forced to 0, only the std is data-fit) this guarantees the residual
    model's prediction at initialization is EXACTLY the baseline it is
    added to -- verified numerically by the caller, not just asserted."""
    last_linear = model.net.net[-1]
    assert isinstance(last_linear, nn.Linear)
    with torch.no_grad():
        last_linear.weight.zero_()
        last_linear.bias.zero_()


def train_beam_shape(
    model: BeamShapeModel,
    X_train: np.ndarray,
    y_train_mm: np.ndarray,
    *,
    n_epochs: int = 800,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    X_val: np.ndarray | None = None,
    y_val_mm: np.ndarray | None = None,
    early_stopping: bool = True,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    y_train = y_train_mm.reshape(n, model.output_dim)
    curve: list[dict[str, float]] = []

    X_val_n = ((X_val - model.x_mean) / model.x_std) if X_val is not None else None
    y_val_standardized = (
        (y_val_mm.reshape(-1, model.output_dim) - model.y_mean) / model.y_std
        if y_val_mm is not None else None
    )

    best_val = float("inf")
    best_state = None
    for epoch in range(n_epochs):
        perm = rng.permutation(n)
        epoch_losses = []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss = model.train_step(X_train[idx], y_train[idx], lr)
            epoch_losses.append(loss)
        record = {"epoch": epoch, "train_mse_standardized": float(np.mean(epoch_losses))}
        if X_val_n is not None:
            model.net.eval()
            with torch.no_grad():
                val_out = model.net(model._to_tensor(X_val_n)).cpu().numpy()
            val_loss = float(np.mean((val_out - y_val_standardized) ** 2))
            record["val_mse_standardized"] = val_loss
            if early_stopping and val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in model.net.state_dict().items()}
        curve.append(record)

    if early_stopping and best_state is not None:
        model.net.load_state_dict(best_state)
    return curve


__all__ = ["BeamShapeModel", "zero_init_last_layer", "train_beam_shape"]
