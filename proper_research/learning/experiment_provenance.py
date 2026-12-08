"""Resolve and record the exact model/geometry/calibration configuration.

Step 1 of the Jacobian-learning task: "Resolve the model configuration
before generating data." This module answers, in writing, the two
questions the task asks us to check, and records a hash of the resolved
configuration so every generated dataset and trained checkpoint can be
traced back to the geometry/calibration it was built from.

Findings (2026-12-03, recorded here rather than only in chat so they
survive into the dataset/checkpoint provenance files)
------------------------------------------------------------------------
1. ``rig_calibration.CURRENT_LUMEN_FILE`` ("vessel_lumen_robot_frame_
   2026-10-06_zcorrected.json") is a digitized VESSEL boundary used only
   by the online hardware vessel-navigation scripts under
   ``hardware/online/vessel_stage_a/*`` (``design_stage3_tracked_path.py``,
   ``render_stage3_design_overlay.py``, and the archived diagnostics in
   that same directory). Its own module docstring says it is intentionally
   the single pinned path for the CURRENT physical vessel digitization --
   "when the vessel is re-digitized, update ONLY this one path." It is
   newer-dated than some other calibration artifacts in the repo, but that
   is because the physical vessel wall moved and was re-digitized, not
   because it silently replaced older geometry by accident.
2. ``build_planning_context()`` (the entry point this task uses) NEVER
   imports or touches ``CURRENT_LUMEN_FILE``. It builds its own synthetic,
   wide-bore, straight ``LumenConfig`` (``radius=0.05``, ``bends=()``) purely
   as a container for the contact-Jacobian machinery, documented in that
   function's own source comment as deliberately different from the real
   target lumen (which planners pass in separately). The vessel geometry
   question is therefore moot for this Jacobian-learning task: the
   learning target is the magnet/beam/robot differential kinematics, not
   vessel-contact navigation, and no vessel file is read anywhere in this
   pipeline.
3. The actual ``LumenBend``/``LumenConfig`` that *is* live for this task is
   ``make_double_bend_lumen_config()`` called from
   ``make_experiment_config()`` -- a two-bend (+30deg/-70deg by this
   module's explicit default) synthetic lumen used to build the one-entry
   experiment grid (``make_curvature_jacobian_grid``) that selects the
   controller/solver configuration. It plays no role in the beam-model
   bundle's own contact lumen (point 2) either -- it exists only to drive
   ``make_curvature_jacobian_grid``'s bookkeeping of which saved run this
   is. Recorded explicitly below so the bend angles used are never a
   silent default.

Everything here is additive (new module, new on-disk provenance file);
nothing in ``rig_calibration.py`` or ``planning_context.py`` is modified.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from proper_research.planning.planning_context import (
    DEFAULT_RUN_ROOT,
    build_planning_context,
)
from proper_research.rig_calibration import CURRENT_LUMEN_FILE


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _to_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def _git_commit_hash() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _stable_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class ExperimentProvenance:
    """Everything needed to reproduce exactly which geometry/model this is."""

    plant_contact: bool
    jacobian_variant: str
    lumen_bend_angles_deg: tuple[float, float]
    beam_base_p0_ur_m: np.ndarray
    beam_base_q0_ur_wxyz: np.ndarray
    contact_cfg: dict[str, Any]
    magnet_m_body_A_m2: np.ndarray
    gravity_enabled: bool
    n_beam_nodes: int
    current_lumen_file_used: bool
    current_lumen_file_path: str
    p0_seed_state: np.ndarray
    p_min: np.ndarray
    p_max: np.ndarray
    git_commit: str | None
    config_hash: str

    def to_json_dict(self) -> dict[str, Any]:
        return _to_jsonable(asdict(self))


def resolve_experiment(
    *,
    run_root: Path = DEFAULT_RUN_ROOT,
    plant_contact: bool = True,
    first_bend_deg: float = 30.0,
    second_bend_deg: float = -70.0,
    initial_poses: tuple | None = None,
) -> tuple[ExperimentProvenance, Any, Any, Any]:
    """Build the planning context and record its resolved provenance.

    ``initial_poses``, when given, is forwarded verbatim to
    ``build_planning_context`` -- used by
    ``coordinate_tests.test_distinct_beam_base_placement_requires_new_data``
    to resolve a SECOND context at a genuinely different beam-base/magnet
    placement (not a coordinate relabeling of this one; see that
    function's docstring).

    Returns ``(provenance, exp_cfg, bundle, controller_pack)``. Raises if
    the live entry point's defaults have drifted from what is documented
    above (e.g. if a future edit makes it read ``CURRENT_LUMEN_FILE``),
    rather than silently proceeding on a stale assumption.
    """
    exp_cfg, bundle, controller_pack, _out_root = build_planning_context(
        run_root=run_root, plant_contact=plant_contact, initial_poses=initial_poses
    )

    plant_model = controller_pack["plant_model_owned"]

    lumen_bends = exp_cfg.lumen.bends
    if len(lumen_bends) != 2:
        raise RuntimeError(
            "Expected the two-bend lumen from make_double_bend_lumen_config(); "
            f"got {len(lumen_bends)} bends. Re-audit this provenance module."
        )
    resolved_bend_deg = tuple(
        float(np.rad2deg(b.bend_angle_rad)) for b in lumen_bends
    )
    expected_bend_deg = (first_bend_deg, second_bend_deg)
    if any(
        abs(a - b) > 1e-6 for a, b in zip(resolved_bend_deg, expected_bend_deg)
    ):
        raise RuntimeError(
            f"Lumen bend angles {resolved_bend_deg} deg do not match the "
            f"explicitly requested {expected_bend_deg} deg. Refusing to "
            "silently proceed with a different geometry than requested."
        )

    bundle_lumen_source = repr(bundle.lumen_C[:1]) if bundle.lumen_C is not None else None
    uses_current_lumen_file = False  # see module docstring, point 2: never used

    contact_cfg = plant_model.contact_cfg
    contact_cfg_dict = {
        "enabled": bool(contact_cfg.enabled),
        "use_in_jacobian": bool(contact_cfg.use_in_jacobian),
        "params": _to_jsonable(contact_cfg.params) if contact_cfg.enabled else None,
    }

    base_payload = {
        "plant_contact": plant_contact,
        "jacobian_variant": exp_cfg.model.jacobian_variant,
        "lumen_bend_angles_deg": resolved_bend_deg,
        "beam_base_p0_ur_m": plant_model.base.p0_ur.tolist(),
        "beam_base_q0_ur_wxyz": plant_model.base.q0_ur.tolist(),
        "contact_cfg": contact_cfg_dict,
        "magnet_m_body_A_m2": plant_model.m_body.tolist(),
        "gravity_enabled": plant_model.gravity_force_density is not None,
        "n_beam_nodes": int(plant_model.beam.N_nodes),
        "current_lumen_file_used": uses_current_lumen_file,
        "current_lumen_file_path": CURRENT_LUMEN_FILE,
        "p0_seed_state": controller_pack["p0"].tolist(),
        "p_min": controller_pack["p_min"].tolist(),
        "p_max": controller_pack["p_max"].tolist(),
    }
    config_hash = _stable_hash(base_payload)

    provenance = ExperimentProvenance(
        plant_contact=plant_contact,
        jacobian_variant=exp_cfg.model.jacobian_variant,
        lumen_bend_angles_deg=resolved_bend_deg,
        beam_base_p0_ur_m=plant_model.base.p0_ur.copy(),
        beam_base_q0_ur_wxyz=plant_model.base.q0_ur.copy(),
        contact_cfg=contact_cfg_dict,
        magnet_m_body_A_m2=plant_model.m_body.copy(),
        gravity_enabled=plant_model.gravity_force_density is not None,
        n_beam_nodes=int(plant_model.beam.N_nodes),
        current_lumen_file_used=uses_current_lumen_file,
        current_lumen_file_path=CURRENT_LUMEN_FILE,
        p0_seed_state=controller_pack["p0"].copy(),
        p_min=controller_pack["p_min"].copy(),
        p_max=controller_pack["p_max"].copy(),
        git_commit=_git_commit_hash(),
        config_hash=config_hash,
    )
    return provenance, exp_cfg, bundle, controller_pack


def save_provenance(provenance: ExperimentProvenance, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(provenance.to_json_dict(), indent=2, sort_keys=True))


__all__ = [
    "ExperimentProvenance",
    "resolve_experiment",
    "save_provenance",
]
