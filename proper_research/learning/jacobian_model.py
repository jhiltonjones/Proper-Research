"""A small PyTorch MLP Jacobian regressor.

Originally a dependency-free numpy MLP (torch/sklearn/jax were all absent
from this environment when this package was first built). The user
installed PyTorch mid-task specifically to get past a real wall the numpy
version hit: a larger-capacity/longer-training exploration (hidden_dim=256,
1500 epochs) became impractically slow under plain-numpy's per-call Adam
bookkeeping, not because the problem is compute-bound at that size. This
module keeps the EXACT SAME public API (``MLPJacobianModel``,
``train()``, ``OUTPUT_DIM``) the numpy version had, so
``train_jacobian_model.py``/``evaluate_jacobian_model.py``/
``rl_train_smoke.py`` did not need to change -- only the backend did.

Still STRICTLY the supervised Jacobian regressor
(``J_tip = model.predict(features)``), kept separate from
``rl_policy.py``'s RL policy per the task's explicit instruction.

Device: defaults to Apple Silicon MPS when available (checked at runtime,
not hardcoded) else CPU; pass ``device="cpu"`` to force CPU. For this
problem's size (input 223, hidden <=256, batch <=256) CPU and MPS are
both fast in absolute terms -- MPS's per-kernel-launch overhead at these
small batch sizes can equal or exceed CPU wall time, so this module does
not blindly prefer MPS; see ``scripts/train_jacobian_model.py``'s
``--device`` flag to compare on your own machine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from proper_research.learning.feature_schema import (
    DEFAULT_INPUT_FEATURE_NAMES,
    JACOBIAN_INPUT_COLUMN_SCALES,
    JACOBIAN_OUTPUT_ROW_SCALE_M,
)

OUTPUT_DIM = 21  # flattened (3, 7) Jacobian


def resolve_device(device: str = "auto") -> torch.device:
    """``"auto"`` resolves to CPU, not MPS, despite MPS being available and
    reported working (``torch.backends.mps.is_available()`` -> True) on
    this machine: ``nn.Linear`` on an MPS tensor built from a numpy array
    via ``torch.as_tensor`` crashes this torch build
    (2.15.0)/macOS combination outright (an uncaught
    ``NSInvalidArgumentException`` in ``at::native::mps::getMPSNDArray``,
    not a Python exception -- it takes the whole process down), both
    during training and during a bare forward pass at load/predict time.
    Confirmed reproducible, not a one-off. Pass ``device="mps"`` explicitly
    to try it anyway (e.g. once a torch update fixes this upstream) --
    this function will not pick it for you.
    """
    if device != "auto":
        return torch.device(device)
    return torch.device("cpu")


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int = OUTPUT_DIM) -> None:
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
class MLPJacobianModel:
    """A 2-hidden-layer tanh MLP mapping normalized features -> scaled J_tip."""

    input_dim: int
    hidden_dim: int = 128
    seed: int = 0
    feature_names: tuple[str, ...] = DEFAULT_INPUT_FEATURE_NAMES
    device: str = "auto"
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        torch.manual_seed(self.seed)
        self._device = resolve_device(self.device)
        self.net = _MLP(self.input_dim, self.hidden_dim).to(self._device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=self.weight_decay)

        # Input/target normalization statistics: set by
        # ``fit_normalization``, populated from the TRAIN split only.
        self.x_mean = np.zeros(self.input_dim)
        self.x_std = np.ones(self.input_dim)
        # See ``fit_normalization``'s docstring for why the 21 Jacobian
        # targets are ALSO standardized on top of the documented physical
        # scale_jacobian() normalization.
        self.y_mean = np.zeros(OUTPUT_DIM)
        self.y_std = np.ones(OUTPUT_DIM)

    def fit_normalization(self, X_scaled_train: np.ndarray, J_scaled_train: np.ndarray) -> None:
        """Center/whiten the already-characteristic-scaled inputs AND targets.

        ``X_scaled_train`` is expected to already be divided by
        ``feature_schema.expand_scale_vector``, and ``J_scaled_train`` to
        already be ``feature_schema.scale_jacobian(J_train)``. Train-split
        only, standard practice to avoid leaking eval statistics.

        The target whitening matters here specifically: the insertion
        column of ``J_tip`` is `O(1)` while the six joint columns are
        `O(1e-3)` for this geometry, even after the documented physical
        scale_jacobian() normalization -- an unweighted loss across those
        21 raw-scaled targets lets the insertion column dominate and the
        joint columns go under-fit (confirmed on the first training pass).
        """
        self.x_mean = X_scaled_train.mean(axis=0)
        self.x_std = X_scaled_train.std(axis=0) + 1e-8
        y_flat = J_scaled_train.reshape(len(J_scaled_train), OUTPUT_DIM)
        self.y_mean = y_flat.mean(axis=0)
        self.y_std = y_flat.std(axis=0) + 1e-8

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self._device)

    def predict_scaled(self, X_scaled: np.ndarray) -> np.ndarray:
        """Return the prediction in ``scale_jacobian``-space (physical
        characteristic scale applied, target standardization inverted).
        """
        Xn = (X_scaled - self.x_mean) / self.x_std
        self.net.eval()
        with torch.no_grad():
            out_standardized = self.net(self._to_tensor(Xn)).cpu().numpy()
        return out_standardized * self.y_std + self.y_mean

    def predict_jacobian(self, X_scaled: np.ndarray) -> np.ndarray:
        """Return the UN-scaled ``(N, 3, 7)`` Jacobian in physical units."""
        out = self.predict_scaled(X_scaled)
        J_scaled = out.reshape(-1, 3, 7)
        J = (J_scaled * JACOBIAN_OUTPUT_ROW_SCALE_M) / JACOBIAN_INPUT_COLUMN_SCALES[None, None, :]
        return J

    def train_step(self, X_scaled_batch: np.ndarray, J_scaled_batch: np.ndarray, lr: float) -> float:
        y_true = J_scaled_batch.reshape(J_scaled_batch.shape[0], OUTPUT_DIM)
        y_true_standardized = (y_true - self.y_mean) / self.y_std
        Xn = (X_scaled_batch - self.x_mean) / self.x_std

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
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "feature_names": list(self.feature_names),
            "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, *, device: str = "auto") -> "MLPJacobianModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            input_dim=payload["input_dim"],
            hidden_dim=payload["hidden_dim"],
            seed=payload["seed"],
            feature_names=tuple(payload["feature_names"]),
            device=device,
        )
        model.net.load_state_dict(payload["state_dict"])
        model.net.to(model._device)
        model.x_mean = np.asarray(payload["x_mean"], dtype=float)
        model.x_std = np.asarray(payload["x_std"], dtype=float)
        model.y_mean = np.asarray(payload["y_mean"], dtype=float)
        model.y_std = np.asarray(payload["y_std"], dtype=float)
        return model


def train(
    model: MLPJacobianModel,
    X_train: np.ndarray,
    J_scaled_train: np.ndarray,
    *,
    n_epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    X_val: np.ndarray | None = None,
    J_scaled_val: np.ndarray | None = None,
    early_stopping: bool = True,
) -> list[dict[str, float]]:
    """Training loop. Returns the per-epoch learning curve.

    Both losses recorded are in the SAME standardized-target space
    ``train_step`` optimizes, so they are directly comparable
    epoch-over-epoch for an overfitting check.

    ``early_stopping``: when a validation set is given, track the epoch
    with the lowest ``val_mse_standardized`` and restore THAT state into
    ``model`` at the end (the curve itself still records every epoch, so
    the overfitting shape stays visible). This was added after confirming
    on this task's data that the gap between train and held-out loss is
    NOT a training-budget/capacity problem: val loss bottoms out in the
    first ~10 epochs and rises steadily for thousands more while train
    loss keeps falling -- textbook overfitting -- so simply training
    longer or bigger (which a slow numpy implementation made hard to even
    check) was making the DEPLOYED checkpoint worse, not better.
    """
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    y_train = J_scaled_train.reshape(n, OUTPUT_DIM)
    curve: list[dict[str, float]] = []

    X_val_n = ((X_val - model.x_mean) / model.x_std) if X_val is not None else None
    y_val_standardized = (
        (J_scaled_val.reshape(-1, OUTPUT_DIM) - model.y_mean) / model.y_std
        if J_scaled_val is not None
        else None
    )

    best_val = float("inf")
    best_state = None

    for epoch in range(n_epochs):
        perm = rng.permutation(n)
        epoch_losses = []
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            loss = model.train_step(X_train[idx], y_train[idx].reshape(-1, 3, 7), lr)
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


__all__ = ["MLPJacobianModel", "train", "OUTPUT_DIM", "resolve_device"]
