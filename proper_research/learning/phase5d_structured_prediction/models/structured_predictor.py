"""Phase 5D Section 3 -- the structured physical predictor.

Design, justified in SECTION2_SOURCE_AUDIT.md §2.6: predicts beam-tip
DISPLACEMENT (next tip minus present tip), anchored to the present
measured tip, from an explicitly FK-derived (present, next) magnet
pose/insertion pair -- never re-deriving FK, command integration, or
delay bookkeeping with a neural network, and never taking any
privileged (PrivilegedState) field as input.

No recurrent memory: the only "history" in this pipeline is the
existing, external, deterministic `DelayAccumulator` (c_hist/L), which
is explicit bookkeeping, not something the network infers. Given
(present tip, present pose, next pose), the quasi-static plant's next
tip is -- by construction of the physics (a static Cosserat equilibrium
at each config) -- a deterministic function; whether this input is
*empirically* sufficient (no further history needed) is tested, not
assumed, in section4_dataset_and_training.py's ablation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase3a_sim.delay_model import CONTROL_PERIOD_S, DELAY_SAMPLES_JOINTS
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur, quat_to_R

Array = np.ndarray

INPUT_DIM = 17  # present_tip(3) + present_pos(3) + present_dir(3) + present_L(1) + next_pos(3) + next_dir(3) + next_L(1)
OUTPUT_DIM = 3  # tip displacement (base frame), mm


def magnet_pose_base_from_state7(plant: NonlinearFreeSpacePlant, state7: Array) -> tuple[Array, Array, float]:
    """FK ONLY (no nonlinear solve) -- (magnet_pos_base_m (3,), dipole_dir_base unit (3,),
    insertion_m). Mirrors exactly the FK-only computation `plant.py`'s own `solve()`
    (lines computing `magnet_pos_base`/`magnet_moment_base`) and `learned_predictor.py`'s
    `build_phys_input` already perform -- reused here, not reinvented, as a read-only
    utility (plant.py itself is never modified)."""
    p7 = plant.p7_from_state7(state7)
    q_src = quat_from_rotvec_ur(p7[3:6])
    R_src = quat_to_R(q_src)
    m_src_world = R_src @ plant.m_body
    magnet_pos_base = plant.base_frame.point_to_base(p7[0:3])
    magnet_moment_base = plant.base_frame.vector_to_base(m_src_world)
    dipole_dir_base = magnet_moment_base / (np.linalg.norm(magnet_moment_base) + 1e-12)
    return magnet_pos_base, dipole_dir_base, float(p7[6])


def propagate_state7_sequence(c_hist_real: list[Array], L_real: float, prev_action_real: Array,
                               action_sequence_env: Array, dt: float = CONTROL_PERIOD_S,
                               delay_samples: int = DELAY_SAMPLES_JOINTS) -> list[Array]:
    """Returns the PHYSICAL state7 realized at each of the H horizon stages,
    under the real DelayAccumulator bookkeeping -- the exact recipe
    `FullHorizonConstraintChecker._propagate_one` uses (reused identically, not
    reimplemented differently), so candidate feasibility and candidate tip
    prediction are always propagated the same way."""
    c_hist = list(c_hist_real)
    L = float(L_real)
    H = action_sequence_env.shape[0]
    out = []
    for t in range(H):
        u_t = np.asarray(action_sequence_env[t], dtype=float)
        c_hist.append(c_hist[-1] + dt * u_t[:6])
        L = L + dt * float(u_t[6])
        k = len(c_hist) - 1
        idx = max(0, k - delay_samples)
        state7 = np.concatenate([c_hist[idx], [L]])
        out.append(state7)
    return out


def build_structured_input(plant: NonlinearFreeSpacePlant, present_tip_base_m: Array, present_state7: Array,
                            next_state7: Array) -> Array:
    """(17,) feature vector, mm/unit-vector scale -- see module docstring for the
    exact field order; INPUT_DIM must match."""
    pos0, dir0, L0 = magnet_pose_base_from_state7(plant, present_state7)
    pos1, dir1, L1 = magnet_pose_base_from_state7(plant, next_state7)
    return np.concatenate([
        np.asarray(present_tip_base_m, dtype=float) * 1000.0,
        pos0 * 1000.0, dir0, [L0 * 1000.0],
        pos1 * 1000.0, dir1, [L1 * 1000.0],
    ]).astype(np.float32)


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Normalizer:
    mean: Array
    std: Array

    @classmethod
    def fit(cls, X: Array) -> "Normalizer":
        return cls(mean=X.mean(axis=0), std=X.std(axis=0) + 1e-6)

    def transform(self, X: Array) -> Array:
        return (X - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls(mean=np.asarray(d["mean"], dtype=np.float32), std=np.asarray(d["std"], dtype=np.float32))


class StructuredTipPredictor:
    """Compact (2-hidden-layer, same family as the existing BeamShapeModel/M3)
    tanh MLP: (17,)-dim structured, FK-derived input -> (3,)-dim predicted tip
    DISPLACEMENT (mm, base frame), anchored to the present measured tip
    (prediction = present_tip + model_output / 1000.0)."""

    def __init__(self, hidden_dim: int = 64, seed: int = 0, input_norm: Normalizer | None = None,
                 output_norm: Normalizer | None = None) -> None:
        self.hidden_dim = hidden_dim
        self.seed = seed
        torch.manual_seed(seed)
        self.net = _MLP(INPUT_DIM, hidden_dim, OUTPUT_DIM)
        self.input_norm = input_norm
        self.output_norm = output_norm

    def predict_displacement_mm(self, X: Array) -> Array:
        """X: (N, 17) raw features (as from build_structured_input) -> (N, 3) predicted
        tip displacement in mm, base frame (de-normalized)."""
        X = np.asarray(X, dtype=np.float32).reshape(-1, INPUT_DIM)
        Xn = self.input_norm.transform(X) if self.input_norm is not None else X
        with torch.no_grad():
            out = self.net(torch.as_tensor(Xn, dtype=torch.float32)).numpy()
        if self.output_norm is not None:
            out = out * self.output_norm.std + self.output_norm.mean
        return out

    def predict_next_tip_base_m(self, X: Array, present_tip_base_m: Array) -> Array:
        disp_mm = self.predict_displacement_mm(X)
        present = np.asarray(present_tip_base_m, dtype=float).reshape(-1, 3)
        return present + disp_mm / 1000.0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.net.state_dict(), "hidden_dim": self.hidden_dim, "seed": self.seed,
            "input_norm": self.input_norm.to_dict() if self.input_norm else None,
            "output_norm": self.output_norm.to_dict() if self.output_norm else None,
        }, path)

    @classmethod
    def load(cls, path: Path) -> "StructuredTipPredictor":
        payload = torch.load(path, map_location="cpu")
        m = cls(hidden_dim=payload["hidden_dim"], seed=payload["seed"],
                 input_norm=Normalizer.from_dict(payload["input_norm"]) if payload["input_norm"] else None,
                 output_norm=Normalizer.from_dict(payload["output_norm"]) if payload["output_norm"] else None)
        m.net.load_state_dict(payload["state_dict"])
        m.net.eval()
        return m


__all__ = [
    "StructuredTipPredictor", "Normalizer", "build_structured_input", "magnet_pose_base_from_state7",
    "propagate_state7_sequence", "INPUT_DIM", "OUTPUT_DIM",
]


def rollout_structured_predictor(model: StructuredTipPredictor, plant: NonlinearFreeSpacePlant,
                                  present_tip_base_m: Array, c_hist_real: list[Array], L_real: float,
                                  prev_action_real: Array, action_sequence_env: Array) -> Array:
    """Free-running, open-loop multi-step forecast (directive §3): anchors
    the FIRST prediction to the current (real, measured) observation, then
    feeds EACH prediction's own output back in as the next stage's
    "present tip" -- never substitutes a future measured tip. Actuator
    state/delay history is propagated by the real, deterministic
    `propagate_state7_sequence` (ground truth bookkeeping, never learned),
    exactly as the real constraint checker propagates it. Returns
    (H, 3) predicted tip trajectory, base frame, meters."""
    H = action_sequence_env.shape[0]
    state7_seq = propagate_state7_sequence(c_hist_real, L_real, prev_action_real, action_sequence_env)
    present_state7 = np.concatenate([c_hist_real[-1], [L_real]])
    tip = np.asarray(present_tip_base_m, dtype=float).reshape(3)
    out = np.zeros((H, 3))
    for t in range(H):
        X = build_structured_input(plant, tip, present_state7, state7_seq[t])
        tip = model.predict_next_tip_base_m(X.reshape(1, -1), tip).reshape(3)  # feed back OWN prediction, never ground truth
        out[t] = tip
        present_state7 = state7_seq[t]
    return out
