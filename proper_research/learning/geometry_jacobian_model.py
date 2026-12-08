"""Full-vessel-geometry-conditioned Jacobian model (2026-12-07, explicit
user directive, second phase after the 2-feature `geom_nominal_clearance_m`/
`geom_local_radius_m` extension in `feature_schema.py` was found
insufficient as a general representation).

Learning target is UNCHANGED: `J_tip`, shape (3, 7), columns
`[q1..q6, insertion_length]`, same frame/unit conventions as
`feature_schema.py`'s module docstring (beam-base frame, joint columns in
rad, insertion column dimensionless m/m). What changes is the INPUT: the
vessel's full centreline/radius/arc-length representation (see
`vessel_geometry.py`), not just two scalar summaries.

Architecture, deliberately simple (a "start simple" instruction, not a
large network): a per-point shared-weight MLP ("PointNet-lite" -- the
same point order-invariant pooling pattern, not the full PointNet paper's
machinery) encodes each padded centreline point `[x, y, z, r, s]`
(beam-base frame position, local radius, arc-length, all in FIXED
physical units), masked mean+max pooled over the valid points only, then
a small embedding head -> a fixed-size vessel embedding. That embedding
is concatenated with the EXISTING solve-free Tier-A configuration
features (`CHEAP_INPUT_FEATURE_NAMES`, unchanged) and fed through a
small Jacobian-prediction head -- same 2-hidden-layer tanh MLP shape as
`jacobian_model.MLPJacobianModel`.

Caching: `encode_geometry_only` runs ONLY the point-encoder (the part
that is identical for every sample of the SAME vessel) and is meant to
be called ONCE per geometry; `predict_jacobian_from_embedding` runs
ONLY the head, given that cached embedding and a sample's own
configuration features -- this is the per-query path a deployed
controller would actually use (ssee `benchmark_geometry_latency.py` for
the separated timing this enables).

Input layout (one flat vector per sample, kept flat so the existing
`train()` loop in `jacobian_model.py` works completely UNCHANGED on
this model too -- no new training-loop code):

    [ padded_points (MAX_GEOMETRY_SEQ_LEN * POINT_FEATURE_DIM),
      valid_mask   (MAX_GEOMETRY_SEQ_LEN),
      cheap_config_features (len(CHEAP_INPUT_FEATURE_NAMES) dims) ]

Repeating the (fixed, per-geometry) padded point block on every sample's
row is a real, deliberate memory/compute inefficiency (duplicates the
same ~130-dim geometry block across every sample of one vessel) --
accepted for simplicity at this dataset's scale (hundreds to low
thousands of samples); a production deployment would use the cached-
embedding path above instead, never this duplicated-row path.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from proper_research.learning.feature_schema import (
    CHEAP_INPUT_FEATURE_NAMES,
    JACOBIAN_INPUT_COLUMN_SCALES,
    JACOBIAN_OUTPUT_ROW_SCALE_M,
)
from proper_research.learning.jacobian_model import resolve_device
from proper_research.learning.vessel_geometry import (
    MAX_GEOMETRY_SEQ_LEN,
    POINT_FEATURE_DIM,
    VesselGeometryCache,
)

OUTPUT_DIM = 21  # flattened (3, 7) Jacobian, unchanged


class _PointEncoder(nn.Module):
    def __init__(self, point_hidden: int, embed_dim: int) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(POINT_FEATURE_DIM, point_hidden), nn.Tanh(),
            nn.Linear(point_hidden, point_hidden), nn.Tanh(),
        )
        self.embed_head = nn.Sequential(
            nn.Linear(point_hidden * 2, embed_dim), nn.Tanh(),
        )

    def forward(self, points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``points``: (B, L, POINT_FEATURE_DIM). ``mask``: (B, L) bool,
        True where the point is a real (not padding) centreline sample."""
        feat = self.point_mlp(points)  # (B, L, H)
        mask_f = mask.float().unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (feat * mask_f).sum(dim=1) / denom
        feat_for_max = feat.masked_fill(~mask.unsqueeze(-1), -1.0e9)
        max_pool = feat_for_max.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.embed_head(pooled)


class _GeometryJacobianNet(nn.Module):
    def __init__(self, cheap_dim: int, *, point_hidden: int, embed_dim: int, head_hidden: int) -> None:
        super().__init__()
        self.point_encoder = _PointEncoder(point_hidden, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim + cheap_dim, head_hidden), nn.Tanh(),
            nn.Linear(head_hidden, head_hidden), nn.Tanh(),
            nn.Linear(head_hidden, OUTPUT_DIM),
        )
        self.embed_dim = embed_dim
        self.cheap_dim = cheap_dim

    def _split(self, x: torch.Tensor):
        n_geom = MAX_GEOMETRY_SEQ_LEN * POINT_FEATURE_DIM
        points = x[:, :n_geom].reshape(-1, MAX_GEOMETRY_SEQ_LEN, POINT_FEATURE_DIM)
        mask = x[:, n_geom:n_geom + MAX_GEOMETRY_SEQ_LEN] > 0.5
        cheap = x[:, n_geom + MAX_GEOMETRY_SEQ_LEN:]
        return points, mask, cheap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        points, mask, cheap = self._split(x)
        embed = self.point_encoder(points, mask)
        return self.head(torch.cat([embed, cheap], dim=-1))


@dataclass
class GeometryJacobianModel:
    """Full-geometry-conditioned Jacobian model. Same save/load/predict
    API shape as ``jacobian_model.MLPJacobianModel`` (so the EXISTING
    ``train()`` loop works unmodified), plus the two extra cached-
    embedding entry points described in the module docstring."""

    cheap_dim: int = len(CHEAP_INPUT_FEATURE_NAMES)  # overwritten from actual scale vector length at construction by callers
    point_hidden: int = 16
    embed_dim: int = 16
    head_hidden: int = 64
    seed: int = 0
    device: str = "auto"
    weight_decay: float = 0.0  # additive, default 0.0 keeps every prior caller unchanged

    def __post_init__(self) -> None:
        torch.manual_seed(self.seed)
        self._device = resolve_device(self.device)
        self.net = _GeometryJacobianNet(
            self.cheap_dim, point_hidden=self.point_hidden, embed_dim=self.embed_dim, head_hidden=self.head_hidden,
        ).to(self._device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=self.weight_decay)
        self.input_dim = MAX_GEOMETRY_SEQ_LEN * POINT_FEATURE_DIM + MAX_GEOMETRY_SEQ_LEN + self.cheap_dim
        self.x_mean = np.zeros(self.input_dim)
        self.x_std = np.ones(self.input_dim)
        self.y_mean = np.zeros(OUTPUT_DIM)
        self.y_std = np.ones(OUTPUT_DIM)
        self.feature_names = CHEAP_INPUT_FEATURE_NAMES  # cheap-config part only; geometry block is separate by construction

    def fit_normalization(self, X_scaled_train: np.ndarray, J_scaled_train: np.ndarray) -> None:
        self.x_mean = X_scaled_train.mean(axis=0)
        self.x_std = X_scaled_train.std(axis=0) + 1e-8
        # The mask block must stay EXACTLY 0.0/1.0 after "normalization",
        # because `_GeometryJacobianNet._split` thresholds it with
        # `> 0.5` to recover which centreline points are real vs padding
        # -- whitening it like any other column would turn that into an
        # arbitrary, meaningless threshold. Force identity (mean=0,
        # std=1) on exactly this slice so `(mask - 0) / 1 == mask`.
        n_geom = MAX_GEOMETRY_SEQ_LEN * POINT_FEATURE_DIM
        mask_slice = slice(n_geom, n_geom + MAX_GEOMETRY_SEQ_LEN)
        self.x_mean[mask_slice] = 0.0
        self.x_std[mask_slice] = 1.0
        y_flat = J_scaled_train.reshape(len(J_scaled_train), OUTPUT_DIM)
        self.y_mean = y_flat.mean(axis=0)
        self.y_std = y_flat.std(axis=0) + 1e-8

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self._device)

    def predict_scaled(self, X_scaled: np.ndarray) -> np.ndarray:
        Xn = (X_scaled - self.x_mean) / self.x_std
        self.net.eval()
        with torch.no_grad():
            out = self.net(self._to_tensor(Xn)).cpu().numpy()
        return out * self.y_std + self.y_mean

    def predict_jacobian(self, X_scaled: np.ndarray) -> np.ndarray:
        out = self.predict_scaled(X_scaled)
        J_scaled = out.reshape(-1, 3, 7)
        return (J_scaled * JACOBIAN_OUTPUT_ROW_SCALE_M) / JACOBIAN_INPUT_COLUMN_SCALES[None, None, :]

    # -- cached-embedding path: the per-query-realistic deployment shape --
    def encode_geometry_only(self, geometry_cache: VesselGeometryCache) -> np.ndarray:
        """Run ONLY the point-encoder, once per geometry.

        ``fit_normalization`` whitens the WHOLE flat input (geometry
        block included) before the full forward pass ever splits it, so
        the point-encoder was TRAINED on whitened geometry columns, not
        raw ones -- this must apply that same geometry-block slice of
        ``x_mean``/``x_std`` before calling ``point_encoder``, or the
        cached-embedding path silently diverges from the full forward
        (caught empirically: a ~5e-4 max Jacobian discrepancy before this
        normalization was added here).

        Returns a plain numpy embedding vector (NOT normalized by this
        model's own x_mean/x_std -- that normalization is applied to the COMBINED
        vector inside ``predict_jacobian_from_embedding``, matching how
        the model was trained)."""
        n_geom = MAX_GEOMETRY_SEQ_LEN * POINT_FEATURE_DIM
        points_flat = geometry_cache.points_padded.reshape(-1)
        points_n = (points_flat - self.x_mean[:n_geom]) / self.x_std[:n_geom]
        points_n = points_n.reshape(1, MAX_GEOMETRY_SEQ_LEN, POINT_FEATURE_DIM)
        mask = geometry_cache.mask_padded[None, :]
        self.net.eval()
        with torch.no_grad():
            embed = self.net.point_encoder(
                self._to_tensor(points_n), torch.as_tensor(mask, dtype=torch.bool, device=self._device),
            )
        return embed.cpu().numpy()[0]

    def predict_jacobian_from_embedding(self, cheap_x_scaled_row: np.ndarray, embedding: np.ndarray) -> np.ndarray:
        """``cheap_x_scaled_row``: (cheap_dim,) or (N, cheap_dim), already
        divided by the Tier-A characteristic scales (same convention as
        every other cheap model). Reconstructs the SAME flat input layout
        ``fit_normalization``/training used, so x_mean/x_std apply
        correctly, but skips the point-encoder forward pass entirely --
        this is the fast, deployable, cached-geometry path."""
        # The point-encoder has already run (its output is ``embedding``);
        # only the head's input needs reconstructing. ``fit_normalization``
        # whitens the RAW flat input (points+mask+cheap), never the
        # embedding itself (an intermediate activation, computed AFTER
        # that whitening) -- so the correct reconstruction is simply the
        # head applied to [embedding, (cheap_x_scaled_row - cheap part of
        # x_mean) / (cheap part of x_std)], with no geometry/mask columns
        # involved at all.
        cheap_x_scaled_row = np.atleast_2d(cheap_x_scaled_row)
        n = cheap_x_scaled_row.shape[0]
        n_geom = MAX_GEOMETRY_SEQ_LEN * POINT_FEATURE_DIM
        cheap_start = n_geom + MAX_GEOMETRY_SEQ_LEN
        cheap_mean = self.x_mean[cheap_start:]
        cheap_std = self.x_std[cheap_start:]
        cheap_n = (cheap_x_scaled_row - cheap_mean[None, :]) / cheap_std[None, :]
        embed_rep = np.broadcast_to(embedding[None, :], (n, embedding.shape[0]))
        self.net.eval()
        with torch.no_grad():
            out = self.net.head(
                torch.cat([self._to_tensor(embed_rep), self._to_tensor(cheap_n)], dim=-1)
            ).cpu().numpy()
        J_scaled = (out * self.y_std + self.y_mean).reshape(-1, 3, 7)
        return (J_scaled * JACOBIAN_OUTPUT_ROW_SCALE_M) / JACOBIAN_INPUT_COLUMN_SCALES[None, None, :]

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
            "cheap_dim": self.cheap_dim, "point_hidden": self.point_hidden,
            "embed_dim": self.embed_dim, "head_hidden": self.head_hidden, "seed": self.seed,
            "weight_decay": self.weight_decay,
            "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "x_mean": self.x_mean, "x_std": self.x_std, "y_mean": self.y_mean, "y_std": self.y_std,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, *, device: str = "auto") -> "GeometryJacobianModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            cheap_dim=payload["cheap_dim"], point_hidden=payload["point_hidden"],
            embed_dim=payload["embed_dim"], head_hidden=payload["head_hidden"], seed=payload["seed"],
            weight_decay=payload.get("weight_decay", 0.0), device=device,
        )
        model.net.load_state_dict(payload["state_dict"])
        model.net.to(model._device)
        model.x_mean = np.asarray(payload["x_mean"], dtype=float)
        model.x_std = np.asarray(payload["x_std"], dtype=float)
        model.y_mean = np.asarray(payload["y_mean"], dtype=float)
        model.y_std = np.asarray(payload["y_std"], dtype=float)
        return model


def assemble_geometry_input_row(geometry_cache: VesselGeometryCache, cheap_x_scaled_row: np.ndarray) -> np.ndarray:
    """Build one flat row matching ``_GeometryJacobianNet``'s expected
    layout: [padded points, mask, cheap config features]."""
    return np.concatenate([
        geometry_cache.points_padded.reshape(-1),
        geometry_cache.mask_padded.astype(float),
        np.asarray(cheap_x_scaled_row, dtype=float).reshape(-1),
    ])


__all__ = [
    "OUTPUT_DIM", "GeometryJacobianModel", "assemble_geometry_input_row",
]
