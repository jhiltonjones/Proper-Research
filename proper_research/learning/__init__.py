"""Physics-informed Jacobian-learning model and simulation-only RL controller.

This package is additive: it reuses the authoritative offline entry point
(``proper_research.planning.planning_context.build_planning_context``), the
live nonlinear equilibrium solver (``MagneticBeamForwardModelOptimized``),
and the live sensitivity chain (``JointSpaceBeamMPCAdapter`` composed with
the UR geometric Jacobian), without modifying any of them. It does not touch
hardware entry points, and nothing here is used by the online/hardware
controllers.

Modules
-------
experiment_provenance
    Resolve and record the exact model/geometry/calibration configuration
    used for a dataset-generation or training run.
feature_schema
    Documented, versioned feature schema and extraction for the Jacobian
    learning target ``J_tip = model.predict(features)`` (shape (3, 7),
    columns ``[q1..q6, insertion_length]``).
sampling
    Feasible-configuration sampling: near validated trajectories, then
    expanded within explicit configured limits.
dataset_generation
    Resumable, checkpointed dataset generation using isolated per-worker
    model instances, with periodic finite-difference label validation.
jacobian_model
    A small numpy MLP Jacobian regressor (no new third-party ML
    dependency -- torch/sklearn/jax are not installed in this
    environment) plus training/evaluation.
baselines
    Frozen-Jacobian and reference-indexed scheduled-Jacobian baselines for
    comparison against the learned model and the nonlinear solver's own
    local sensitivity.
coordinate_tests
    Rigid-transform coordinate-independence tests, and a separate check
    that distinguishes "same scene, different coordinates" from "a
    physically different beam-base placement" (the latter is NOT covered
    by coordinate independence alone).
rl_env
    Minimal goal-conditioned simulation-only RL environment built on top
    of the same nonlinear model (not the learned Jacobian) for the
    transition dynamics.
"""
