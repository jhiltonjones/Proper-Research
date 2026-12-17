"""Phase 5B Section 8 -- physically meaningful, skill-based curriculum.

Replaces Phase 5A's duration-dominated 4-stage curriculum (advancement
driven mostly by rolling completion rate against a time limit) with 7
skill stages (A-G), each defined by a genuinely different TASK
(different reference geometry / insertion range / dynamics variability,
never just a longer time budget on the same task). Promotion requires
BOTH a constraint-compliant completion rate AND a real tracking-accuracy
threshold among completed episodes -- never survival-to-time-limit
alone. A stage that exhausts its episode budget without meeting both
criteria is marked STALLED, not silently auto-advanced.

Reference geometry sourcing (disclosed scope decision): rather than
generating 6 entirely new nonlinear-solver-produced reference PLAN FILES
from scratch (the file-backed `plan_dir`/schedule pipeline this
project's analytical-MPC baseline needs -- a substantial separate
undertaking), stages A/B use freshly-constructed, in-memory
`ConfigurationReference` objects built from REAL, already-solved
Cartesian targets pulled directly out of the existing Phase 4C dataset
(`synthetic_reference.py` -- "independently verified reachable," not
guessed), and stages C-G reuse the ONE existing, already-validated
rectangle reference plan (which already contains genuine axial
insertion, lateral steering, corners, and reversals), varied by starting
insertion depth (`start_index`) and dynamics-randomization family. No
fabricated or unverified trajectory is ever used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from proper_research.learning.phase4a_world_model.envs.dynamics_randomization import (
    ENVIRONMENT_A_NOMINAL, ENVIRONMENT_B_EPISODE_LEVEL, ENVIRONMENT_C_WITHIN_EPISODE,
)
from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase5b_constrained_tdmpc2.envs.synthetic_reference import (
    TargetExample, sample_target_pool, build_point_target_reference, build_sequential_target_reference,
)

# A throwaway plant instance purely to read its fixed, cheap
# `base_frame` rigid transform (no nonlinear solve involved) -- needed
# to express Stage A/B's real, base-frame dataset targets in the ROBOT
# frame `ConfigurationReference.desired_position_m` is expected to
# hold (see `synthetic_reference._base_to_robot_frame`'s docstring for
# the bug this fixes).
_BASE_FRAME = NonlinearFreeSpacePlant().base_frame


@dataclass
class CurriculumStage:
    name: str
    description: str
    completion_rate_threshold: float   # fraction of the rolling window that must complete WITHOUT a violation
    tracking_threshold_mm: float        # mean tracking error (mm), among COMPLETED episodes only, must be <= this
    max_episodes_budget: int            # hard cap -- exceeding it without promotion marks the stage STALLED
    rolling_window: int = 20


STAGES: list[CurriculumStage] = [
    CurriculumStage("A_point_reaching", "Fixed insertion, single frozen lateral target (+/- bending required)",
                     completion_rate_threshold=0.70, tracking_threshold_mm=10.0, max_episodes_budget=600),
    CurriculumStage("B_sequential_targets", "3 chained real targets per episode, switching every 40 ticks",
                     completion_rate_threshold=0.60, tracking_threshold_mm=14.0, max_episodes_budget=800),
    CurriculumStage("C_insertion_plus_steering", "Full rectangle reference from its own start (combined insertion+steering)",
                     completion_rate_threshold=0.55, tracking_threshold_mm=14.0, max_episodes_budget=1000),
    CurriculumStage("D_smooth_moving_reference", "Rectangle reference's early smooth segment only (no corners yet)",
                     completion_rate_threshold=0.65, tracking_threshold_mm=8.0, max_episodes_budget=800),
    CurriculumStage("E_corners_reversals_curvature", "Full rectangle reference: corners, reversals, varying curvature",
                     completion_rate_threshold=0.50, tracking_threshold_mm=15.0, max_episodes_budget=1200),
    CurriculumStage("F_extended_insertion_range", "Rectangle reference, randomized start insertion (25-90mm, sim-only)",
                     completion_rate_threshold=0.50, tracking_threshold_mm=15.0, max_episodes_budget=1200),
    CurriculumStage("G_mechanical_variability", "Rectangle reference, episode/within-episode dynamics randomization",
                     completion_rate_threshold=0.40, tracking_threshold_mm=18.0, max_episodes_budget=1500),
]


def make_env_for_episode(stage: CurriculumStage, rng: np.random.Generator,
                          target_pool: list[TargetExample] | None = None) -> GuidewireTrackingEnv:
    """Returns a FRESH env configured for one episode of `stage`. Stages
    A/B need a new in-memory reference per episode (the reference is
    baked in at construction time), so a new env is built per episode
    for every stage -- consistent, not just a necessity for A/B."""
    if stage.name == "A_point_reaching":
        assert target_pool, "Stage A requires a non-empty target_pool"
        example = target_pool[rng.integers(0, len(target_pool))]
        ref = build_point_target_reference(example, _BASE_FRAME, n_samples=80)
        return GuidewireTrackingEnv(reference_override=ref, max_steps=60)

    if stage.name == "B_sequential_targets":
        assert target_pool and len(target_pool) >= 3, "Stage B requires >=3 targets in target_pool"
        chosen = [target_pool[i] for i in rng.choice(len(target_pool), size=3, replace=False)]
        ref = build_sequential_target_reference(chosen, _BASE_FRAME, segment_len=40)
        return GuidewireTrackingEnv(reference_override=ref, max_steps=120)

    if stage.name == "C_insertion_plus_steering":
        return GuidewireTrackingEnv(start_index=0, max_steps=None)

    if stage.name == "D_smooth_moving_reference":
        return GuidewireTrackingEnv(start_index=0, max_steps=80)

    if stage.name == "E_corners_reversals_curvature":
        return GuidewireTrackingEnv(start_index=0, max_steps=None)

    if stage.name == "F_extended_insertion_range":
        start_index = int(rng.integers(0, 150))  # spans a wide range of the reference's own insertion depths
        return GuidewireTrackingEnv(start_index=start_index, max_steps=None)

    if stage.name == "G_mechanical_variability":
        dyn_cfg = ENVIRONMENT_B_EPISODE_LEVEL if rng.random() < 0.5 else ENVIRONMENT_C_WITHIN_EPISODE
        dyn_family = "B_episode_level" if dyn_cfg is ENVIRONMENT_B_EPISODE_LEVEL else "C_within_episode"
        return GuidewireTrackingEnv(start_index=0, max_steps=None, dynamics_config=dyn_cfg, dynamics_family=dyn_family)

    raise ValueError(f"Unknown stage {stage.name}")


@dataclass
class CurriculumState:
    stage_idx: int = 0
    episodes_in_stage: int = 0
    recent_completions: list = field(default_factory=list)     # bool, rolling window
    recent_tracking_mm: list = field(default_factory=list)      # mean tracking error of COMPLETED episodes only
    highest_stage_mastered: int = -1
    stalled: bool = False
    history: list = field(default_factory=list)                 # per-episode log for post-hoc reporting

    @property
    def stage(self) -> CurriculumStage:
        return STAGES[min(self.stage_idx, len(STAGES) - 1)]

    def record_episode(self, *, completed_without_violation: bool, mean_tracking_error_mm: float | None) -> dict:
        """Call once per finished episode. Returns a dict describing what
        happened (promoted / stalled / continuing), for logging."""
        if self.stalled:
            return {"action": "stalled_no_further_recording"}

        stage = self.stage
        self.episodes_in_stage += 1
        self.recent_completions.append(bool(completed_without_violation))
        if completed_without_violation and mean_tracking_error_mm is not None:
            self.recent_tracking_mm.append(float(mean_tracking_error_mm))
        if len(self.recent_completions) > stage.rolling_window:
            self.recent_completions.pop(0)
        if len(self.recent_tracking_mm) > stage.rolling_window:
            self.recent_tracking_mm.pop(0)

        result = {"action": "continuing", "stage": stage.name, "episodes_in_stage": self.episodes_in_stage}

        enough_data = len(self.recent_completions) >= stage.rolling_window
        completion_rate = float(np.mean(self.recent_completions)) if self.recent_completions else 0.0
        tracking_ok = (len(self.recent_tracking_mm) > 0 and
                       float(np.mean(self.recent_tracking_mm)) <= stage.tracking_threshold_mm)
        completion_ok = completion_rate >= stage.completion_rate_threshold

        if enough_data and completion_ok and tracking_ok:
            self.highest_stage_mastered = self.stage_idx
            result.update({"action": "promoted", "from_stage": stage.name,
                            "completion_rate": completion_rate,
                            "mean_tracking_mm": float(np.mean(self.recent_tracking_mm))})
            if self.stage_idx + 1 < len(STAGES):
                self.stage_idx += 1
                self.episodes_in_stage = 0
                self.recent_completions = []
                self.recent_tracking_mm = []
                result["to_stage"] = self.stage.name
            else:
                result["to_stage"] = None  # already at the final stage -- nothing further to promote to
        elif self.episodes_in_stage >= stage.max_episodes_budget:
            # Explicit, directive-required behavior: a failed policy is
            # NEVER auto-advanced just because the budget ran out.
            self.stalled = True
            result.update({"action": "stalled", "stage": stage.name, "completion_rate": completion_rate,
                            "mean_tracking_mm": float(np.mean(self.recent_tracking_mm)) if self.recent_tracking_mm else None})

        self.history.append(result)
        return result


__all__ = ["CurriculumStage", "STAGES", "CurriculumState", "make_env_for_episode"]
