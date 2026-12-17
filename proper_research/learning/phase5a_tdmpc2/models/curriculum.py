"""Phase 5A Section 11 -- 4-stage progressive training curriculum.

Reuses the three existing, already-validated dynamics-randomization
families from Phase 4A (`ENVIRONMENT_A_NOMINAL`/`_B_EPISODE_LEVEL`/
`_C_WITHIN_EPISODE`, `phase4a_world_model/envs/dynamics_randomization.py`)
instead of inventing new ones -- no new randomization ranges are defined
here. The only new parameter is per-stage episode length (`max_steps`,
Section 5's newly added passthrough) and the stage-advancement
criterion.

Stages, difficulty strictly increasing, each a strict superset of the
challenge before it:

- **A -- nominal, short horizon.** Zero dynamics randomization
  (`ENVIRONMENT_A_NOMINAL`), truncated episodes (`STAGE_A_MAX_STEPS`).
  Goal: learn the basic tracking/action mapping before worrying about
  long-horizon credit assignment or any dynamics shift.
- **B -- nominal, full horizon.** Same zero randomization, full episode
  length. Goal: extend what Stage A learned to the real task horizon.
- **C -- episode-level dynamics randomization.** `ENVIRONMENT_B_EPISODE_LEVEL`
  (+/-30% stiffness/magnetic coupling, insertion-estimation bias/noise,
  measurement noise -- all pre-existing, independently verified ranges,
  Phase 4A Section 8). Goal: robustness to a dynamics distribution
  fixed for the whole episode, not reactive adaptation.
- **D -- within-episode dynamics shift.** `ENVIRONMENT_C_WITHIN_EPISODE`
  (a step change in stiffness partway through the episode -- the same
  "mechanical adaptation" scenario Phase 4D studied and found no model
  genuinely adapted to). Hardest stage: requires the agent to be robust
  to -- or ideally detect and react to -- an unannounced mid-episode
  change, exactly the scenario this whole line of work has been
  building toward and the one Phase 4D left unresolved.

Advancement criterion: a rolling window of the last `window` episodes'
completion rate (truncated-without-violation / total) must be >=
`advance_threshold` before moving to the next stage -- otherwise the
stage repeats (bounded by `max_episodes_per_stage`, never advances past
it regardless of performance, keeping the overall campaign's total
episode/step budget bounded per the directive's explicit Section 12
instruction).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import (
    DynamicsRandomizationConfig, ENVIRONMENT_A_NOMINAL, ENVIRONMENT_B_EPISODE_LEVEL, ENVIRONMENT_C_WITHIN_EPISODE,
)

STAGE_A_MAX_STEPS = 40


@dataclass
class CurriculumStage:
    name: str
    dynamics_config: DynamicsRandomizationConfig
    dynamics_family: str
    max_steps: int | None  # None = full reference-length episode
    advance_threshold: float  # rolling completion rate required to move on
    window: int
    max_episodes_per_stage: int  # hard cap, never exceeded regardless of performance


STAGES: list[CurriculumStage] = [
    CurriculumStage("A_nominal_short", ENVIRONMENT_A_NOMINAL, "A_nominal", STAGE_A_MAX_STEPS, 0.70, 20, 800),
    CurriculumStage("B_nominal_full", ENVIRONMENT_A_NOMINAL, "A_nominal", None, 0.60, 20, 1500),
    CurriculumStage("C_episode_randomized", ENVIRONMENT_B_EPISODE_LEVEL, "B_episode_level", None, 0.50, 25, 2000),
    CurriculumStage("D_within_episode_shift", ENVIRONMENT_C_WITHIN_EPISODE, "C_within_episode", None, 0.40, 25, 2500),
]


@dataclass
class CurriculumState:
    stage_idx: int = 0
    episodes_in_stage: int = 0
    completion_history: deque = field(default_factory=lambda: deque(maxlen=50))

    @property
    def stage(self) -> CurriculumStage:
        return STAGES[self.stage_idx]

    def record_episode(self, *, completed_without_violation: bool) -> None:
        self.episodes_in_stage += 1
        self.completion_history = deque(
            [*self.completion_history, completed_without_violation], maxlen=self.stage.window
        )

    def rolling_completion_rate(self) -> float:
        if not self.completion_history:
            return 0.0
        return sum(self.completion_history) / len(self.completion_history)

    def should_advance(self) -> bool:
        if self.stage_idx >= len(STAGES) - 1:
            return False
        enough_data = len(self.completion_history) >= self.stage.window
        met_threshold = enough_data and self.rolling_completion_rate() >= self.stage.advance_threshold
        hit_cap = self.episodes_in_stage >= self.stage.max_episodes_per_stage
        return met_threshold or hit_cap

    def advance(self) -> None:
        if self.stage_idx < len(STAGES) - 1:
            self.stage_idx += 1
            self.episodes_in_stage = 0
            self.completion_history.clear()

    def is_finished(self) -> bool:
        return self.stage_idx == len(STAGES) - 1 and self.episodes_in_stage >= self.stage.max_episodes_per_stage


def make_env_kwargs_for_stage(stage: CurriculumStage) -> dict:
    """kwargs to pass straight into GuidewireTrackingEnv(**kwargs)."""
    return {
        "dynamics_config": stage.dynamics_config,
        "dynamics_family": stage.dynamics_family,
        "max_steps": stage.max_steps,
    }


__all__ = ["CurriculumStage", "CurriculumState", "STAGES", "make_env_kwargs_for_stage", "STAGE_A_MAX_STEPS"]
