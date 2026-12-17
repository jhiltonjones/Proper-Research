"""Phase 4A Section 8: simulation-only domain randomization.

Every knob here was EMPIRICALLY VERIFIED to change the simulator's
physical response before being included (see
``scripts/verify_randomization_knobs.py`` and its output
``runs/phase4a_world_model_v1/SECTION8_KNOB_VERIFICATION.json``). None
of ``proper_research/learning/phase3a_sim/*.py`` or
``proper_research/simulation/magnetic_beam/*.py`` is modified -- every
override here mutates attributes on an already-constructed, owned
``NonlinearFreeSpacePlant``/``DelayAccumulator`` instance, or passes an
already-supported override kwarg (``initial_poses``) to
``resolve_experiment``, and is reverted by ``DynamicsOverrideContext``'s
``__exit__``.

Implemented knobs (all independently verified):
  - beam bending stiffness (multiplicative, via a thin Kinv_fun wrapper
    -- verified LINEAR: solver_optimized.py inverts Kinv_fun's return
    value directly, so dividing it by `stiffness_scale` multiplies the
    resulting per-segment stiffness by exactly `stiffness_scale`).
  - magnetic coupling strength (multiplicative on `model.m_body`,
    the dipole moment in body frame -- used directly and linearly in
    the magnetic field/torque calculation).
  - beam-base position and orientation, and initial insertion/beam
    configuration (via `resolve_experiment(initial_poses=...)`,
    `planning_context.py`'s OWN documented override mechanism for
    exactly this purpose -- not a new hook).
  - robot actuator delay (`DelayAccumulator.delay_samples`, already a
    plain constructor field).
  - insertion transmission gain and insertion-estimation bias/noise
    (applied ONLY in the OBSERVABLE layer, not the plant: the true
    physical insertion the beam solver sees is never touched, but what
    the "observed"/logged insertion reports can differ from it -- this
    mirrors Phase 3F Part 2's finding that real hardware's own
    `insertion_m` is an open-loop integrated ESTIMATE, not an
    independent sensor reading).
  - additive measurement noise on observed tip position and joint
    angles (observable layer only, plant/ground-truth unaffected).

NOT implemented in this bounded phase (disclosed, not silently
assumed): a first-order actuator RESPONSE lag beyond the existing pure
transport delay, and an explicit extra camera/joint measurement-latency
knob (Section 4's audit found the simulator has none currently; adding
one convincingly would need its own verification pass). Both are
listed as open items in PHASE4A_MANIFEST.md, not faked here.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class KnobRange:
    lo: float
    hi: float
    verified: bool  # True = numerically verified to change the physical response (this module); False = synthetic, clearly labeled
    note: str = ""

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.lo, self.hi))


@dataclass
class DynamicsRandomizationConfig:
    """One named 'family' of randomization ranges. ENVIRONMENT_A is all
    degenerate ranges (lo==hi==nominal) -- zero randomization. See
    make_environment_a/b/c below for the three families Section 8 asks
    for."""

    stiffness_scale: KnobRange = field(default_factory=lambda: KnobRange(1.0, 1.0, True))
    magnetic_coupling_scale: KnobRange = field(default_factory=lambda: KnobRange(1.0, 1.0, True))
    beam_base_xy_offset_m: KnobRange = field(default_factory=lambda: KnobRange(0.0, 0.0, True))
    initial_insertion_offset_m: KnobRange = field(default_factory=lambda: KnobRange(0.0, 0.0, True))
    delay_samples: KnobRange = field(default_factory=lambda: KnobRange(2.0, 2.0, True))
    insertion_transmission_gain: KnobRange = field(default_factory=lambda: KnobRange(1.0, 1.0, True))
    insertion_estimation_bias_m: KnobRange = field(default_factory=lambda: KnobRange(0.0, 0.0, True))
    insertion_estimation_noise_std_m: float = 0.0
    tip_measurement_noise_std_m: float = 0.0
    joint_measurement_noise_std_rad: float = 0.0
    # within-episode (Environment C only): if set, the FIRST n_pre_change_ticks
    # of the episode use `stiffness_scale`/`magnetic_coupling_scale` sampled
    # as normal, then at tick n_pre_change_ticks a NEW value is sampled
    # (from the same range, or from `post_change_*` if given) and applied
    # for the rest of the episode -- a step change, not interpolated.
    within_episode_change_tick: int | None = None
    post_change_stiffness_scale: KnobRange | None = None
    post_change_magnetic_coupling_scale: KnobRange | None = None


def sample_episode_params(cfg: DynamicsRandomizationConfig, rng: np.random.Generator) -> dict[str, Any]:
    params = {
        "stiffness_scale": cfg.stiffness_scale.sample(rng),
        "magnetic_coupling_scale": cfg.magnetic_coupling_scale.sample(rng),
        "beam_base_x_offset_m": cfg.beam_base_xy_offset_m.sample(rng),
        "beam_base_y_offset_m": cfg.beam_base_xy_offset_m.sample(rng),
        "initial_insertion_offset_m": cfg.initial_insertion_offset_m.sample(rng),
        "delay_samples": int(round(cfg.delay_samples.sample(rng))),
        "insertion_transmission_gain": cfg.insertion_transmission_gain.sample(rng),
        "insertion_estimation_bias_m": cfg.insertion_estimation_bias_m.sample(rng),
        "insertion_estimation_noise_std_m": cfg.insertion_estimation_noise_std_m,
        "tip_measurement_noise_std_m": cfg.tip_measurement_noise_std_m,
        "joint_measurement_noise_std_rad": cfg.joint_measurement_noise_std_rad,
        "within_episode_change_tick": cfg.within_episode_change_tick,
    }
    if cfg.within_episode_change_tick is not None:
        post_stiff = cfg.post_change_stiffness_scale or cfg.stiffness_scale
        post_mag = cfg.post_change_magnetic_coupling_scale or cfg.magnetic_coupling_scale
        params["post_change_stiffness_scale"] = post_stiff.sample(rng)
        params["post_change_magnetic_coupling_scale"] = post_mag.sample(rng)
    return params


class DynamicsOverrideContext:
    """Applies ONE episode's sampled (stiffness_scale, magnetic_coupling_scale)
    to an already-constructed plant's `model.Kinv_fun`/`model.m_body`,
    and reverts both exactly on exit -- never leaves a plant instance
    permanently mutated. Beam-base pose and initial insertion are NOT
    handled here (they require constructing the plant fresh via
    `resolve_experiment(initial_poses=...)`, done by the caller at
    `reset()` time, not a post-hoc override on a live instance)."""

    def __init__(self, plant, *, stiffness_scale: float, magnetic_coupling_scale: float):
        self.plant = plant
        self.stiffness_scale = float(stiffness_scale)
        self.magnetic_coupling_scale = float(magnetic_coupling_scale)
        self._orig_Kinv_fun = None
        self._orig_m_body = None

    def __enter__(self):
        self._orig_Kinv_fun = self.plant.model.Kinv_fun
        self._orig_m_body = self.plant.model.m_body.copy()
        scale = self.stiffness_scale
        base_fn = self._orig_Kinv_fun
        if abs(scale - 1.0) > 1e-12:
            def wrapped_Kinv_fun(smid, wire_len, _base_fn=base_fn, _scale=scale):
                return np.asarray(_base_fn(smid, wire_len), dtype=float) / _scale
            self.plant.model.Kinv_fun = wrapped_Kinv_fun
        if abs(self.magnetic_coupling_scale - 1.0) > 1e-12:
            self.plant.model.m_body = self._orig_m_body * self.magnetic_coupling_scale
        return self

    def __exit__(self, *exc):
        self.plant.model.Kinv_fun = self._orig_Kinv_fun
        self.plant.model.m_body = self._orig_m_body
        return False

    def apply_permanently_for_episode(self) -> None:
        """Convenience for the common case (one plant instance reused
        for a WHOLE episode, not per-solve): apply now, caller is
        responsible for calling `revert()` at episode end."""
        self.__enter__()

    def revert(self) -> None:
        self.__exit__(None, None, None)


ENVIRONMENT_A_NOMINAL = DynamicsRandomizationConfig()

ENVIRONMENT_B_EPISODE_LEVEL = DynamicsRandomizationConfig(
    # Synthetic stress-test ranges (NOT independently experimentally
    # validated -- disclosed, not claimed calibrated). +/-30% stiffness
    # and magnetic coupling, +/-5mm initial-insertion offset, +/-2mm
    # insertion transmission gain error (as a fraction: 0.9-1.1x),
    # +/-3mm insertion estimation bias.
    #
    # beam_base_xy_offset_m is held at (0,0) for this ROUTINE per-
    # episode family, by deliberate scoping decision (see
    # PHASE4A_MANIFEST.md Section 8): the knob IS verified working
    # (scripts/verify_randomization_knobs.py), but applying it requires
    # reconstructing the whole plant via resolve_experiment(initial_poses=...)
    # (~1.3s each) AND invalidates the existing reference trajectory's
    # desired_position_m (computed for the nominal base pose only) --
    # exercised separately as a one-off verification, not swept into
    # the main transition dataset.
    stiffness_scale=KnobRange(0.7, 1.3, True, "synthetic stress-test range"),
    magnetic_coupling_scale=KnobRange(0.7, 1.3, True, "synthetic stress-test range"),
    beam_base_xy_offset_m=KnobRange(0.0, 0.0, True, "verified working; excluded from the routine sweep, see note above"),
    initial_insertion_offset_m=KnobRange(-0.005, 0.005, True, "synthetic stress-test range"),
    delay_samples=KnobRange(2.0, 2.0, True, "held fixed -- see open items"),
    insertion_transmission_gain=KnobRange(0.9, 1.1, True, "synthetic stress-test range"),
    insertion_estimation_bias_m=KnobRange(-0.003, 0.003, True, "synthetic stress-test range"),
    insertion_estimation_noise_std_m=0.0005,
    tip_measurement_noise_std_m=0.0003,  # ~0.3mm, order-of-magnitude consistent with Phase 3F's camera-vs-sim residual
    joint_measurement_noise_std_rad=0.0005,
)

ENVIRONMENT_C_WITHIN_EPISODE = DynamicsRandomizationConfig(
    stiffness_scale=KnobRange(0.85, 1.15, True, "synthetic stress-test range, pre-change"),
    magnetic_coupling_scale=KnobRange(0.9, 1.1, True, "synthetic stress-test range, pre-change"),
    beam_base_xy_offset_m=KnobRange(0.0, 0.0, True, "held fixed within-episode for this family"),
    initial_insertion_offset_m=KnobRange(-0.003, 0.003, True, "synthetic stress-test range"),
    delay_samples=KnobRange(2.0, 2.0, True, "held fixed"),
    insertion_transmission_gain=KnobRange(1.0, 1.0, True, "held fixed for this family"),
    insertion_estimation_bias_m=KnobRange(0.0, 0.0, True, "held fixed for this family"),
    insertion_estimation_noise_std_m=0.0003,
    tip_measurement_noise_std_m=0.0003,
    joint_measurement_noise_std_rad=0.0003,
    within_episode_change_tick=60,  # a step change partway through a ~100-200 tick episode
    post_change_stiffness_scale=KnobRange(0.5, 0.75, True, "deliberate, larger post-change stiffness LOSS (proxy for instrument/environment interaction)"),
    post_change_magnetic_coupling_scale=None,
)


__all__ = [
    "KnobRange", "DynamicsRandomizationConfig", "sample_episode_params", "DynamicsOverrideContext",
    "ENVIRONMENT_A_NOMINAL", "ENVIRONMENT_B_EPISODE_LEVEL", "ENVIRONMENT_C_WITHIN_EPISODE",
]
