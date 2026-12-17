"""Component C: the learned nonlinear predictive model (2026-12-13
Phase 3A directive, step 2.C / step 9). M3 (free-space deformation-
residual architecture, Phase 2) is the PRIMARY learned predictor; M4 is
retained as an optional comparison. Zero nonlinear equilibrium solves at
inference -- every input here is built from FK alone (robot-joint-space
state -> magnet pose -> the 7-dim "phys" feature), exactly the same
construction `free_space_features.build_minimal_input_mm` /
`free_space_local_displacement_study.phys_input_from_p7` use.

This predictor NEVER generates its own reference/evaluation labels (see
``plant.py``'s docstring) -- it is only ever scored AGAINST the
nonlinear plant, never used to score itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from proper_research.learning.beam_shape_features import N_NODES
from proper_research.learning.beam_shape_model import BeamShapeModel
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.simulation.magnetic_beam.kinematics import quat_from_rotvec_ur, quat_to_R

Array = np.ndarray

DEFAULT_M3_CHECKPOINT = "proper_research/learning/runs/free_space_v1/M3_phys_seed0.pt"
DEFAULT_M4_CHECKPOINT = "proper_research/learning/runs/free_space_v1/M4_phys_seed0.pt"

AXIAL_DIR_BASE = np.array([-1.0, 0.0, 0.0])  # beam-base axial growth direction, confirmed Phase 1/2


def nominal_straight_nodes_m(insertion_m: Array) -> Array:
    """(len(insertion_m), N_NODES, 3) undeformed straight-beam nodes in
    the beam-base frame -- M3's own residual baseline, not a new
    assumption (reuses the Phase 1/2 convention)."""
    insertion_m = np.asarray(insertion_m, dtype=float).reshape(-1)
    s = np.linspace(0.0, 1.0, N_NODES)
    return insertion_m[:, None, None] * s[None, :, None] * AXIAL_DIR_BASE[None, None, :]


@dataclass
class LearnedBatchPrediction:
    tip_base_m: Array  # (H, 3)
    node_positions_base_m: Array  # (H, N_NODES, 3)
    magnet_pos_base_m: Array  # (H, 3)
    magnet_moment_base: Array  # (H, 3)
    insertion_m: Array  # (H,)
    inference_time_s: float


class LearnedFreeSpacePredictor:
    """Component C wrapper around a trained M3/M4 ``BeamShapeModel``
    checkpoint. ``plant_for_fk`` supplies ONLY the FK (``p7_from_state7``)
    and the beam-base frame / ``m_body`` -- it is never re-solved here."""

    def __init__(
        self, plant_for_fk: NonlinearFreeSpacePlant, *,
        checkpoint: str = DEFAULT_M3_CHECKPOINT, arch: str = "M3",
    ) -> None:
        self.plant = plant_for_fk
        self.arch = arch
        self.model = BeamShapeModel.load(Path(checkpoint))

    def build_phys_input(self, state7_batch: Array) -> tuple[Array, Array]:
        """(state7_batch: (H,7) [q1..q6, insertion_m]) -> (X_phys (H,7),
        insertion_m (H,)) via FK alone, zero nonlinear solves."""
        state7_batch = np.asarray(state7_batch, dtype=float).reshape(-1, 7)
        H = state7_batch.shape[0]
        X = np.zeros((H, 7), dtype=float)
        for i in range(H):
            p7 = self.plant.p7_from_state7(state7_batch[i])
            q_src = quat_from_rotvec_ur(p7[3:6])
            R_src = quat_to_R(q_src)
            m_src_world = R_src @ self.plant.m_body
            pos_base_mm = self.plant.base_frame.point_to_base(p7[0:3]) * 1000.0
            m_src_base = self.plant.base_frame.vector_to_base(m_src_world)
            X[i] = np.concatenate([pos_base_mm, m_src_base, [p7[6] * 1000.0]])
        return X, state7_batch[:, 6]

    def predict_absolute(self, state7_batch: Array) -> LearnedBatchPrediction:
        """p_hat_{k+h} = f_theta(x_{k+h}) for every h in the batch,
        independently -- the ABSOLUTE prediction (directive step 9, eq.
        1). Batched: one NN forward pass over the whole horizon."""
        import time
        t0 = time.time()
        X_mm, insertion_m = self.build_phys_input(state7_batch)
        straight_mm = nominal_straight_nodes_m(insertion_m) * 1000.0
        if self.arch == "M3":
            nodes_mm = self.model.predict_correction_mm(X_mm).reshape(-1, N_NODES, 3) + straight_mm
        elif self.arch == "M2":
            nodes_mm = self.model.predict_correction_mm(X_mm).reshape(-1, N_NODES, 3)
        else:
            raise ValueError(f"unsupported arch for absolute prediction here: {self.arch}")
        dt_s = time.time() - t0
        magnet_pos_base_m = X_mm[:, 0:3] / 1000.0
        magnet_moment_base = X_mm[:, 3:6]
        return LearnedBatchPrediction(
            tip_base_m=nodes_mm[:, -1, :] / 1000.0, node_positions_base_m=nodes_mm / 1000.0,
            magnet_pos_base_m=magnet_pos_base_m, magnet_moment_base=magnet_moment_base,
            insertion_m=insertion_m, inference_time_s=dt_s,
        )

    def predict_measurement_anchored(
        self, state7_batch: Array, *, state7_current: Array, measured_tip_base_m: Array,
    ) -> LearnedBatchPrediction:
        """p_hat_{k+h} = p_meas_k + f_theta(x_{k+h}) - f_theta(x_k) --
        the MEASUREMENT-ANCHORED prediction (directive step 9, eq. 2):
        anchors the learned model's own absolute bias out, using only
        the DIFFERENCE between its predictions, not its absolute value,
        at the cost of needing the current measured tip position (from
        the nonlinear plant, never from the learned model itself)."""
        batch_plus_current = np.concatenate([state7_batch.reshape(-1, 7), state7_current.reshape(1, 7)], axis=0)
        pred = self.predict_absolute(batch_plus_current)
        pred_horizon = LearnedBatchPrediction(
            tip_base_m=pred.tip_base_m[:-1], node_positions_base_m=pred.node_positions_base_m[:-1],
            magnet_pos_base_m=pred.magnet_pos_base_m[:-1], magnet_moment_base=pred.magnet_moment_base[:-1],
            insertion_m=pred.insertion_m[:-1], inference_time_s=pred.inference_time_s,
        )
        f_theta_x_k_tip = pred.tip_base_m[-1]
        f_theta_x_k_nodes = pred.node_positions_base_m[-1]
        measured_tip_base_m = np.asarray(measured_tip_base_m, dtype=float).reshape(3)
        anchored_tip = measured_tip_base_m[None, :] + (pred_horizon.tip_base_m - f_theta_x_k_tip[None, :])
        anchored_nodes = (
            measured_tip_base_m[None, None, :]  # only the tip is truly measured; anchor nodes by the SAME tip offset
            + (pred_horizon.node_positions_base_m - f_theta_x_k_nodes[None, :, :])
        )
        return LearnedBatchPrediction(
            tip_base_m=anchored_tip, node_positions_base_m=anchored_nodes,
            magnet_pos_base_m=pred_horizon.magnet_pos_base_m, magnet_moment_base=pred_horizon.magnet_moment_base,
            insertion_m=pred_horizon.insertion_m, inference_time_s=pred.inference_time_s,
        )


__all__ = [
    "LearnedFreeSpacePredictor", "LearnedBatchPrediction", "nominal_straight_nodes_m",
    "DEFAULT_M3_CHECKPOINT", "DEFAULT_M4_CHECKPOINT",
]
