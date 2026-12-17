"""Free-space equilibrium forward-model architectures (2026-12-13 Phase-2
directive): M1 tip-only, M2 full-shape, M3 deformation/residual-on-straight,
M4 strain-based physics-informed with a differentiable analytic
reconstruction (``integrate_pq_from_u``, reimplemented in torch so
autograd flows through it -- "retain differentiability through
reconstruction to support eventual online Jacobian generation").

Primary input (``x_minimal`` / "phys", 7-dim; see ``free_space_features.py``):
``[r_src_base(3), m_src_base(3), insertion_m(1)]`` -- the MINIMAL physical
representation established in step 2: the forward solve (confirmed
directly from ``problem.py``/``sensitivity_optimized.py``: only
``problem.m_src`` -- the WORLD/base-frame dipole-moment VECTOR -- and
``problem.r_src``/``L_ins`` ever enter the energy; ``problem.q_src`` itself
is referenced only to recompute ``m_src`` on a changed pose, never used
directly) depends on the magnet's orientation ONLY through the resulting
dipole-moment direction, not the full 3-DOF rotation -- confirmed
empirically too: rotating the magnet 75 degrees about its OWN dipole axis
changed the solved beam shape by 4.5e-5 mm (optimizer noise, not a real
effect). A quaternion/rotation-vector input is therefore NOT minimal; this
7-dim representation is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from proper_research.learning.beam_shape_model import _MLP
from proper_research.learning.jacobian_model import resolve_device
from proper_research.learning.beam_shape_features import N_NODES

N_SEGMENTS = N_NODES - 1


def integrate_pq_from_u_torch(u_flat: torch.Tensor, *, L_model: torch.Tensor, n_nodes: int = N_NODES) -> torch.Tensor:
    """Differentiable reimplementation of ``kinematics.integrate_pq_from_u``,
    batched, fixed beam-base at the origin with identity orientation (the
    BEAM-BASE FRAME's own definition), uniform node spacing over
    ``L_model`` (matching the solver's own ``s = linspace(0, L_model, N)``).

    u_flat: (batch, n_segments, 3) predicted segment strain (curvature/twist).
    L_model: (batch,) model length (== insertion_m, clamped positive upstream).

    Returns p: (batch, n_nodes, 3) node positions in the beam-base frame.

    Quaternion convention and recurrence are IDENTICAL to the numpy
    reference: ``p_{i+1} = p_i + ds_i * R(q_i) @ [-1,0,0]``,
    ``q_{i+1} = normalize(q_i * exp_body(u_i, ds_i))``.
    """
    batch = u_flat.shape[0]
    device = u_flat.device
    dtype = u_flat.dtype
    n_seg = n_nodes - 1

    ds = (L_model / n_seg).reshape(batch, 1)  # (batch, 1), uniform segments

    e1 = torch.tensor([-1.0, 0.0, 0.0], device=device, dtype=dtype)

    q = torch.zeros(batch, 4, device=device, dtype=dtype)
    q[:, 0] = 1.0  # identity quaternion, beam-base frame orientation origin
    p = torch.zeros(batch, n_nodes, 3, device=device, dtype=dtype)

    def quat_to_R(qq: torch.Tensor) -> torch.Tensor:
        n = torch.linalg.norm(qq, dim=-1, keepdim=True) + 1e-12
        qq = qq / n
        w, x, y, z = qq[:, 0], qq[:, 1], qq[:, 2], qq[:, 3]
        R = torch.stack(
            [
                1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
            ],
            dim=-1,
        ).reshape(-1, 3, 3)
        return R

    def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
        w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
        return torch.stack(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dim=-1,
        )

    def quat_exp_body(u: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        rotvec = u * h  # (batch, 3)
        angle = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
        angle_safe = torch.clamp(angle, min=1e-12)
        half = 0.5 * angle_safe
        axis = rotvec / angle_safe
        small = angle < 1e-7
        half_small = 0.5 * rotvec
        w_small = torch.ones_like(angle)
        qs_small = torch.cat([w_small, half_small], dim=-1)
        w_big = torch.cos(half)
        xyz_big = torch.sin(half) * axis
        qs_big = torch.cat([w_big, xyz_big], dim=-1)
        out = torch.where(small, qs_small, qs_big)
        return out / (torch.linalg.norm(out, dim=-1, keepdim=True) + 1e-12)

    for i in range(n_seg):
        R = quat_to_R(q)
        tangent = torch.einsum("bij,j->bi", R, e1)
        p_next = p[:, i, :] + ds * tangent
        p = p.clone()
        p[:, i + 1, :] = p_next

        dq = quat_exp_body(u_flat[:, i, :], ds)
        q = quat_mul(q, dq)
        q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-12)

    return p


@dataclass
class M4StrainModel:
    """Predicts segment strain u_seg (n_segments*3), reconstructs the full
    beam shape via ``integrate_pq_from_u_torch`` -- differentiable
    end-to-end. ``L_model_mm``: per-sample insertion length (mm, matching
    the position-target unit convention), passed alongside X at predict
    time (not part of the learned feature vector itself, since it is also
    a direct Tier-A input -- callers pass it from the same insertion_m
    column already in X)."""

    input_dim: int
    hidden_dim: int = 128
    seed: int = 0
    device: str = "auto"

    def __post_init__(self) -> None:
        torch.manual_seed(self.seed)
        self._device = resolve_device(self.device)
        self.net = _MLP(self.input_dim, self.hidden_dim, N_SEGMENTS * 3).to(self._device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.x_mean = np.zeros(self.input_dim)
        self.x_std = np.ones(self.input_dim)
        # Strain outputs are NOT standardized against a target mean/std the
        # way position outputs are (output is an intermediate, not the
        # final loss target) -- a fixed scale constant (rad/mm-ish for
        # curvature) keeps the raw network output near O(1) before the
        # reconstruction integrates it; tuned once against the training
        # pool's own u_seg magnitude (see ``fit_normalization``).
        self.u_scale = 1.0

    def fit_normalization(self, X_train: np.ndarray, u_train_true: np.ndarray) -> None:
        self.x_mean = X_train.mean(axis=0)
        self.x_std = X_train.std(axis=0) + 1e-8
        self.u_scale = float(np.std(u_train_true)) + 1e-8

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self._device)

    def predict_shape_mm(self, X: np.ndarray, L_model_mm: np.ndarray) -> np.ndarray:
        Xn = (X - self.x_mean) / self.x_std
        self.net.eval()
        with torch.no_grad():
            u_raw = self.net(self._to_tensor(Xn)).reshape(-1, N_SEGMENTS, 3) * self.u_scale
            L_t = self._to_tensor(L_model_mm).reshape(-1)
            p = integrate_pq_from_u_torch(u_raw, L_model=L_t)
        return p.cpu().numpy()

    def predict_strain(self, X: np.ndarray) -> np.ndarray:
        Xn = (X - self.x_mean) / self.x_std
        self.net.eval()
        with torch.no_grad():
            u_raw = self.net(self._to_tensor(Xn)).reshape(-1, N_SEGMENTS, 3) * self.u_scale
        return u_raw.cpu().numpy()

    def train_step(self, X_batch: np.ndarray, y_shape_true_mm: np.ndarray, L_model_mm: np.ndarray, lr: float) -> float:
        Xn = (X_batch - self.x_mean) / self.x_std
        self.net.train()
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.optimizer.zero_grad()
        u_raw = self.net(self._to_tensor(Xn)).reshape(-1, N_SEGMENTS, 3) * self.u_scale
        L_t = self._to_tensor(L_model_mm).reshape(-1)
        p_pred = integrate_pq_from_u_torch(u_raw, L_model=L_t)
        y_true = self._to_tensor(y_shape_true_mm.reshape(-1, N_NODES, 3))
        loss = nn.functional.mse_loss(p_pred, y_true)
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "input_dim": self.input_dim, "hidden_dim": self.hidden_dim, "seed": self.seed,
                "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
                "x_mean": self.x_mean, "x_std": self.x_std, "u_scale": self.u_scale,
            },
            path,
        )

    @classmethod
    def load(cls, path, *, device: str = "auto") -> "M4StrainModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(input_dim=payload["input_dim"], hidden_dim=payload["hidden_dim"], seed=payload["seed"], device=device)
        model.net.load_state_dict(payload["state_dict"])
        model.net.to(model._device)
        model.x_mean = np.asarray(payload["x_mean"], dtype=float)
        model.x_std = np.asarray(payload["x_std"], dtype=float)
        model.u_scale = float(payload["u_scale"])
        return model


def train_m4(
    model: M4StrainModel,
    X_train: np.ndarray,
    y_shape_train_mm: np.ndarray,
    L_model_train_mm: np.ndarray,
    *,
    n_epochs: int = 800,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    X_val: np.ndarray | None = None,
    y_shape_val_mm: np.ndarray | None = None,
    L_model_val_mm: np.ndarray | None = None,
    early_stopping: bool = True,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    curve = []
    best_val = float("inf")
    best_state = None
    for epoch in range(n_epochs):
        perm = rng.permutation(n)
        losses = []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss = model.train_step(X_train[idx], y_shape_train_mm[idx], L_model_train_mm[idx], lr)
            losses.append(loss)
        record = {"epoch": epoch, "train_mse_mm2": float(np.mean(losses))}
        if X_val is not None:
            pred_val = model.predict_shape_mm(X_val, L_model_val_mm)
            val_loss = float(np.mean((pred_val - y_shape_val_mm.reshape(pred_val.shape)) ** 2))
            record["val_mse_mm2"] = val_loss
            if early_stopping and val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in model.net.state_dict().items()}
        curve.append(record)
    if early_stopping and best_state is not None:
        model.net.load_state_dict(best_state)
    return curve


__all__ = [
    "integrate_pq_from_u_torch", "M4StrainModel", "train_m4", "N_SEGMENTS",
]
