"""Resumable Jacobian-label dataset generation using the live solver.

Step 4/6 infrastructure. For every sampled ``state7 = [q1..q6, L]``:

1. ``adapter.forward_output(state7, commit=True)`` -- the cheap forward
   equilibrium solve (profiled ~0.05-0.1s, see ``profile_solver``).
2. ``model.solve(state7, commit=True, reuse_cache=True)`` -- re-fetches
   the SAME solve from the model's exact-match cache (near-free; this is
   only to get the full ``SolveResult`` object, which the adapter's
   ``forward_output`` does not return) for the Tier B/C diagnostics.
3. ``adapter.continuous_output_jacobian(state7)`` -- the expensive
   implicit-Jacobian label (profiled ~0.23s), i.e. the authoritative
   ``J_tip`` (3, 7) this whole package is trying to learn a surrogate
   for.
4. On a subset of samples (``fd_check_every``), additionally
   ``adapter.validate_chain_rule(state7)`` -- finite-differences the
   FULL re-solved equilibrium (not a linearization) and reports the
   relative Frobenius error against step 3's analytic label. This is
   the task's "check representative Jacobians against finite differences
   of the fully re-solved equilibrium," reusing the adapter's own
   validated FD implementation rather than a new one.

Worker isolation: ``MagneticBeamForwardModelOptimized`` is stateful
(exact-match solve cache, warm-start history). Per-process isolation is
achieved the same way ``controller_factory_joint_space.build_controller``
already does it internally (``copy.deepcopy(plant_model)`` /
``copy.deepcopy(jacobian_model)`` -- see that module) -- each worker
process calls ``resolve_experiment()`` itself in a ``Pool`` initializer,
which builds a brand new ``build_planning_context()`` call end to end
(its own fresh model instances, never shared with the parent process or
other workers).

Resumability: results are appended to an on-disk JSONL ledger
(``dataset.jsonl``) one line per attempted sample (success or failure),
flushed after every sample. Re-running with the same ``output_dir`` skips
indices already present in the ledger. A companion ``dataset.npz`` with
stacked arrays is written only at the end (``finalize_dataset``), so a
crash mid-run loses no labeled samples -- only the final stacking step is
redone.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from proper_research.learning.experiment_provenance import (
    resolve_experiment,
    save_provenance,
)
from proper_research.learning.feature_schema import (
    DEFAULT_INPUT_FEATURE_NAMES,
    BeamBaseFrame,
    assemble_input_vector,
    extract_features,
    feature_vector_layout_from_example,
    jacobian_rows_to_base_frame,
)
from proper_research.learning.sampling import SampledConfig

# Profiled on this machine (2026-12-03, Mac, single process, contact-aware
# experiment config): forward solve ~0.065s, implicit-Jacobian solve
# ~0.23s, FD chain-rule check (+14 extra forward solves) ~+0.9s on top.
# Re-profile with ``profile_solver`` before scaling up the budget on a
# different machine -- these numbers are what the bounded budgets in
# ``generate_dataset``'s docstring are based on, not a universal constant.
PROFILED_TIMINGS = {
    "forward_solve_s": 0.065,
    "jacobian_solve_s": 0.23,
    "fd_check_extra_s": 0.9,
}

_WORKER_STATE: dict[str, Any] = {}


def _worker_init(plant_contact: bool, initial_poses: tuple | None = None) -> None:
    provenance, exp_cfg, bundle, controller_pack = resolve_experiment(
        plant_contact=plant_contact, initial_poses=initial_poses
    )
    _worker_init_from_pack(controller_pack, provenance=provenance)


def _worker_init_from_pack(controller_pack: dict, *, provenance: Any = None) -> None:
    """Populate worker state from an already-built ``controller_pack`` --
    used by any context builder (``experiment_provenance.resolve_experiment``
    or ``experiment_variants.build_xy_planar_context``), so
    ``generate_dataset`` is not tied to one specific context constructor.
    """
    model = controller_pack["plant_model_owned"]
    adapter = controller_pack["plant_joint_adapter"]
    _WORKER_STATE["model"] = model
    _WORKER_STATE["adapter"] = adapter
    _WORKER_STATE["base_frame"] = BeamBaseFrame.from_model(model)
    _WORKER_STATE["m_body"] = model.m_body.copy()
    _WORKER_STATE["provenance"] = provenance


def profile_solver(plant_contact: bool = True, n_samples: int = 6, seed: int = 0) -> dict[str, float]:
    """Time forward/Jacobian solves at small random perturbations of ``p0``.

    Returns a dict with the same keys as ``PROFILED_TIMINGS`` so a caller
    can pick a bounded sample budget from a wall-clock budget on THEIR
    machine, per the task's "profile the real solver before selecting
    dataset size."
    """
    _worker_init(plant_contact)
    adapter = _WORKER_STATE["adapter"]
    p0 = _WORKER_STATE["provenance"].p0_seed_state

    rng = np.random.default_rng(seed)
    fwd_times, jac_times, fd_times = [], [], []
    for _ in range(n_samples):
        dq = rng.uniform(-0.05, 0.05, size=6)
        dL = rng.uniform(-0.002, 0.002)
        p = p0.copy()
        p[:6] += dq
        p[6] = float(np.clip(p0[6] + dL, 0.0, 0.05))

        t0 = time.time()
        adapter.forward_output(p, commit=True)
        t1 = time.time()
        adapter.continuous_output_jacobian(p)
        t2 = time.time()
        adapter.validate_chain_rule(p)
        t3 = time.time()

        fwd_times.append(t1 - t0)
        jac_times.append(t2 - t1)
        fd_times.append(t3 - t2)

    return {
        "forward_solve_s": float(np.mean(fwd_times)),
        "jacobian_solve_s": float(np.mean(jac_times)),
        "fd_check_extra_s": float(np.mean(fd_times)),
        "n_samples": n_samples,
    }


def _solve_one(sample: SampledConfig, do_fd_check: bool) -> dict[str, Any]:
    model = _WORKER_STATE["model"]
    adapter = _WORKER_STATE["adapter"]
    base_frame = _WORKER_STATE["base_frame"]
    m_body = _WORKER_STATE["m_body"]

    p7 = sample.p7
    record: dict[str, Any] = {
        "trajectory_id": sample.trajectory_id,
        "region": sample.region,
        "step_index": sample.step_index,
        "p7": p7.tolist(),
    }
    try:
        adapter.forward_output(p7, commit=True)
        solve_result = model.solve(p7, commit=True, reuse_cache=True)
        if not bool(solve_result.info.get("success", False)):
            record["ok"] = False
            record["failure_reason"] = str(solve_result.info.get("message", "solver reported failure"))
            return record

        # J from continuous_output_jacobian has its 3 output rows in the
        # robot-base ("R") frame (adapter.forward_output/solve_result.tip
        # are too -- see feature_schema.py's module docstring). Rotate the
        # rows into the beam-base frame to match every feature below;
        # columns (actuator coordinates) are frame-invariant and untouched.
        J_r = adapter.continuous_output_jacobian(p7)
        J = jacobian_rows_to_base_frame(J_r, base_frame)
        features = extract_features(
            state7=p7,
            model=model,
            adapter=adapter,
            solve_result=solve_result,
            base_frame=base_frame,
            source_moment_body_A_m2=m_body,
        )

        if do_fd_check:
            chain_check = adapter.validate_chain_rule(p7)
            features["diag_chain_rule_relative_error"] = float(
                chain_check["relative_frobenius_error"]
            )

        record["ok"] = True
        record["J_tip"] = J.tolist()
        record["features"] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in features.items()
        }
        return record
    except Exception as exc:  # noqa: BLE001 -- recorded, not swallowed silently
        record["ok"] = False
        record["failure_reason"] = f"{type(exc).__name__}: {exc}"
        return record


def _load_done_indices(ledger_path: Path) -> set[int]:
    if not ledger_path.exists():
        return set()
    done = set()
    with ledger_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["sample_index"])
            except Exception:
                continue
    return done


def generate_dataset(
    samples: list[SampledConfig],
    output_dir: Path,
    *,
    plant_contact: bool = True,
    fd_check_every: int = 20,
    fd_check_cap: int = 80,
    log_every: int = 50,
    initial_poses: tuple | None = None,
    controller_pack: dict | None = None,
    provenance: Any = None,
) -> Path:
    """Serially generate (or resume) a labeled dataset into ``output_dir``.

    Serial, single-process: simplest correct implementation, and at the
    profiled ~0.3s/sample (forward + Jacobian) a few thousand samples
    comfortably fits the stated bounded budget (see module docstring and
    ``PROFILED_TIMINGS``) without needing multiprocessing. Returns the
    path to the JSONL ledger.

    ``initial_poses``: see ``experiment_provenance.resolve_experiment``;
    used to generate a dataset at a different beam-base/magnet placement
    for ``coordinate_tests.test_distinct_beam_base_placement_requires_new_data``.
    Ignored if ``controller_pack`` is given.

    ``controller_pack``/``provenance``: pass an already-built context
    (e.g. from ``experiment_variants.build_xy_planar_context``) instead of
    building one here via ``resolve_experiment(plant_contact=...)``. When
    given, ``plant_contact``/``initial_poses`` are ignored.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = output_dir / "dataset.jsonl"
    provenance_path = output_dir / "provenance.json"

    if controller_pack is not None:
        _worker_init_from_pack(controller_pack, provenance=provenance)
    else:
        _worker_init(plant_contact, initial_poses=initial_poses)
    if provenance_path.exists():
        pass
    elif _WORKER_STATE["provenance"] is not None:
        save_provenance(_WORKER_STATE["provenance"], provenance_path)

    done = _load_done_indices(ledger_path)
    n_fd_done = sum(
        1
        for line in (ledger_path.read_text().splitlines() if ledger_path.exists() else [])
        if '"diag_chain_rule_relative_error"' in line
    )

    t_start = time.time()
    with ledger_path.open("a") as f:
        for i, sample in enumerate(samples):
            if i in done:
                continue
            do_fd = (i % fd_check_every == 0) and (n_fd_done < fd_check_cap)
            record = _solve_one(sample, do_fd_check=do_fd)
            if do_fd:
                n_fd_done += 1
            record["sample_index"] = i
            f.write(json.dumps(record) + "\n")
            f.flush()
            if (i + 1) % log_every == 0:
                elapsed = time.time() - t_start
                print(f"[dataset_generation] {i + 1}/{len(samples)} samples, {elapsed:.1f}s elapsed")

    return ledger_path


def finalize_dataset(
    ledger_path: Path,
    *,
    feature_names: tuple[str, ...] = DEFAULT_INPUT_FEATURE_NAMES,
) -> Path:
    """Stack the JSONL ledger's successful samples into one ``dataset.npz``."""
    X_rows, J_rows, traj_ids, regions, chain_errors, step_indices, contact_modes = [], [], [], [], [], [], []
    layout = None

    with ledger_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not record.get("ok", False):
                continue
            features = record["features"]
            if layout is None:
                layout = feature_vector_layout_from_example(features, feature_names)
            X_rows.append(assemble_input_vector(features, feature_names))
            J_rows.append(np.asarray(record["J_tip"], dtype=float))
            traj_ids.append(record["trajectory_id"])
            regions.append(record["region"])
            chain_errors.append(float(features.get("diag_chain_rule_relative_error", float("nan"))))
            step_indices.append(int(record.get("step_index", -1)))
            contact_modes.append(str(features.get("diag_contact_mode", "")))

    if not X_rows:
        raise RuntimeError(f"No successful samples found in {ledger_path}.")

    X = np.stack(X_rows)
    J = np.stack(J_rows)
    out_path = ledger_path.parent / "dataset.npz"
    np.savez(
        out_path,
        X=X,
        J=J,
        trajectory_id=np.array(traj_ids),
        region=np.array(regions),
        chain_rule_relative_error=np.array(chain_errors),
        step_index=np.array(step_indices),
        contact_mode=np.array(contact_modes),
        feature_names=np.array(feature_names),
        layout_names=np.array([t[0] for t in layout]),
        layout_start=np.array([t[1] for t in layout]),
        layout_end=np.array([t[2] for t in layout]),
    )
    return out_path


def merge_datasets(paths: list[Path], out_path: Path) -> Path:
    """Concatenate several ``finalize_dataset`` outputs into one ``.npz``.

    Used to combine the separately-generated contact / no-contact
    batches (one model instance cannot mix contact states) back into a
    single train (or test) dataset. Refuses silently-mismatched schemas:
    every input must share the same ``layout_names``/``layout_start``/
    ``layout_end`` (otherwise their ``X`` columns would not mean the
    same thing).
    """
    datasets = [np.load(p, allow_pickle=True) for p in paths]
    ref = datasets[0]
    for d, p in zip(datasets[1:], paths[1:]):
        if not (
            np.array_equal(ref["layout_names"], d["layout_names"])
            and np.array_equal(ref["layout_start"], d["layout_start"])
            and np.array_equal(ref["layout_end"], d["layout_end"])
        ):
            raise ValueError(f"{p} has a different feature layout than {paths[0]}; refusing to merge.")

    per_sample_keys = ["X", "J", "trajectory_id", "region", "chain_rule_relative_error", "step_index", "contact_mode"]
    merged = {k: np.concatenate([d[k] for d in datasets], axis=0) for k in per_sample_keys}
    merged["feature_names"] = ref["feature_names"]
    merged["layout_names"] = ref["layout_names"]
    merged["layout_start"] = ref["layout_start"]
    merged["layout_end"] = ref["layout_end"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **merged)
    return out_path


__all__ = [
    "PROFILED_TIMINGS",
    "profile_solver",
    "generate_dataset",
    "finalize_dataset",
    "merge_datasets",
]
