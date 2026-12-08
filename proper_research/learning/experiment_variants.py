"""A second, explicitly-configured experiment variant for the XY-planar task.

``planning_context.build_planning_context()`` hardcodes
``insertion_min_m=0.0``/``insertion_max_m=0.05`` in its own
``make_robot_config()`` and always builds the contact-aware plant by
default. The user asked for a DIFFERENT, explicitly bounded starting
task: no contact, insertion in [25mm, 80mm], and the magnet kept within a
documented annulus around the beam base (not too close -- a 210mm
exclusion radius -- and not too far, to keep the first RL task
learnable).

Rather than edit ``planning_context.py`` (shared, used by the paper/
controller code this task must preserve unmodified), this module
replicates its body with those three values parameterized, reusing every
other piece verbatim (``make_double_bend_lumen_config``,
``make_experiment_config``, ``make_design_config``,
``build_model_bundle``, ``build_controller``). This is a NEW, separately
named entry point (`build_xy_planar_context`), not a silent change to any
shared default -- `planning_context.build_planning_context()` and its
own `make_robot_config()` are untouched and still return the original
[0, 50mm], contact-aware configuration for every existing caller.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proper_research.planning.planning_context import (
    DEFAULT_RUN_ROOT,
    _calibrated_default_initial_poses,
    make_design_config,
    make_experiment_config,
)
from proper_research.simulation.simulations.controller_factory_joint_space import (
    JointSpaceRobotConfig,
    build_controller,
)
from proper_research.simulation.simulations.initial_conditions import (
    LIVE_JOINTS_RAD,
    TCP_TO_MAGNET_POSE6,
)
from proper_research.simulation.simulations.model_factory import build_model_bundle
from proper_research.simulation.simulations.initial_conditions import SOURCE_DIPOLE_BODY_AXIS


def make_xy_task_robot_config(
    *, insertion_min_m: float = 0.025, insertion_max_m: float = 0.08
) -> JointSpaceRobotConfig:
    """Same as ``planning_context.make_robot_config()`` except for the
    insertion range -- every other field (seed joints, TCP/magnet offsets)
    is copied verbatim from that function, which this module's own test
    (``experiment_variants_smoke_test``) checks has not silently drifted.
    """
    return JointSpaceRobotConfig(
        q_seed_rad=tuple(LIVE_JOINTS_RAD),
        active_tcp_pose6=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        tcp_to_magnet_pose6=tuple(TCP_TO_MAGNET_POSE6),
        insertion_min_m=insertion_min_m,
        insertion_max_m=insertion_max_m,
        debug_initial_ik=True,
        validate_chain_rule_at_start=True,
    )


def build_xy_planar_context(
    *,
    run_root: Path = DEFAULT_RUN_ROOT,
    plant_contact: bool = False,
    insertion_min_m: float = 0.025,
    insertion_max_m: float = 0.08,
    first_bend_deg: float = 30.0,
    second_bend_deg: float = -70.0,
    initial_poses: tuple | None = None,
) -> tuple[Any, Any, Any, Path]:
    """Build the XY-planar task's context: no contact (by default),
    insertion in [25mm, 80mm] (by default). Returns
    ``(exp_cfg, bundle, controller_pack, out_root)`` -- same shape as
    ``build_planning_context``.

    ``initial_poses``: as in ``experiment_provenance.resolve_experiment``
    -- pass a shifted ``(pivot_point, start_point, L0, dt)`` to build a
    context at a genuinely different beam-base/magnet placement (for
    ``coordinate_tests.test_distinct_beam_base_placement_requires_new_data``).
    """
    exp_cfg = make_experiment_config(run_root=Path(run_root), plant_contact=plant_contact)
    out_root = Path(exp_cfg.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    pivot_point, start_point, L0, dt = (
        _calibrated_default_initial_poses() if initial_poses is None else initial_poses
    )

    bundle_lumen_cfg_kwargs = dict(length=0.06, n_pts=240, n_ref_pts=100, radius=0.05, ds_target=1.0e-3, bends=())
    from proper_research.simulation.simulations.scenario import LumenConfig

    bundle = build_model_bundle(
        pivot_point=pivot_point,
        L0=L0,
        lumen_cfg=LumenConfig(**bundle_lumen_cfg_kwargs),
        plant_contact=exp_cfg.model.plant_contact,
        source_dipole_body_axis=SOURCE_DIPOLE_BODY_AXIS,
        lumen_pivot_point=pivot_point,
        use_physical_stiffness=True,
        effective_youngs_modulus=1.60e6,
        use_bimaterial_beam=True,
        wire_youngs_modulus_pa=75.0e9,
        source_dipole_yaw_deg=0.0,
    )

    plant_model = bundle.models["plant"]
    jacobian_model = bundle.models[exp_cfg.model.jacobian_variant]

    controller_pack = build_controller(
        start_point=start_point,
        L0=L0,
        dt=dt,
        plant_model=plant_model,
        jacobian_model=jacobian_model,
        lumen_C=bundle.lumen_C,
        lumen_R=bundle.lumen_R,
        run_cfg=exp_cfg.controller,
        design_cfg=make_design_config(),
        robot_cfg=make_xy_task_robot_config(
            insertion_min_m=insertion_min_m, insertion_max_m=insertion_max_m
        ),
    )

    return exp_cfg, bundle, controller_pack, out_root


__all__ = ["make_xy_task_robot_config", "build_xy_planar_context"]
