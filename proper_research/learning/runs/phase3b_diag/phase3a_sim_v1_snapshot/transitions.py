"""Transition storage for future value-function training (2026-12-13
Phase 3A directive, step 12). Stores complete
``(s_k, u_k, r_k, s_{k+1}, terminated, truncated)`` transitions plus
reference preview/remaining-path information and a trajectory id, so
identical physical configurations with different future objectives are
distinguishable (and so episodes can be split leakage-resistantly by
``trajectory_id`` later, matching this project's standing convention
from the Phase 1/2 learning work)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

Array = np.ndarray


def _tolist(x) -> list:
    return np.asarray(x, dtype=float).tolist()


@dataclass
class Transition:
    trajectory_id: str
    episode_id: int
    tick: int
    z_meas: list
    measured_tip_r_m: list
    action: list
    reward: float
    next_z_meas: list
    next_measured_tip_r_m: list
    terminated: bool
    truncated: bool
    reference_preview_positions_m: list  # remaining-path info, distinguishes identical configs w/ different futures
    control_index: int
    path_fraction_complete: float
    info: dict = field(default_factory=dict)


class TransitionWriter:
    def __init__(self, out_path: Path) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.out_path, "w")
        self.n_written = 0

    def write(self, t: Transition) -> None:
        self._fh.write(json.dumps(asdict(t)) + "\n")
        self.n_written += 1

    def close(self) -> None:
        self._fh.close()


def build_transition(
    *, trajectory_id: str, episode_id: int, tick: int, obs, action: Array, reward: float,
    next_obs, terminated: bool, truncated: bool, info: dict,
) -> Transition:
    return Transition(
        trajectory_id=trajectory_id, episode_id=episode_id, tick=tick,
        z_meas=_tolist(obs.z_meas), measured_tip_r_m=_tolist(obs.measured_tip_r_m),
        action=_tolist(action), reward=float(reward),
        next_z_meas=_tolist(next_obs.z_meas), next_measured_tip_r_m=_tolist(next_obs.measured_tip_r_m),
        terminated=bool(terminated), truncated=bool(truncated),
        reference_preview_positions_m=_tolist(next_obs.reference_preview_positions_m),
        control_index=int(next_obs.control_index), path_fraction_complete=float(next_obs.path_fraction_complete),
        info={k: (v if isinstance(v, (int, float, bool, str)) else str(v)) for k, v in info.items()},
    )


def load_transitions(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


__all__ = ["Transition", "TransitionWriter", "build_transition", "load_transitions"]
