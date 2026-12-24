"""Checkpointed, resumable Layer 1 (inverse configuration) solve for the
"extended2" digitised vessel, magnet flying ABOVE the vessel plane (Phase A).

Offline only: opens no robot, camera or advancer connection.

Usage
-----
    python -m proper_research.studies.magnet_y_constraint.build_extended2_layer1 \\
        --output-dir plans/vessel_extended2_phaseA --box vessel-footprint

Rerun the same command to resume from the last accepted node.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

import proper_research.planning.offline_inverse_configuration_head_exclusion as oic
from proper_research.hardware import ur_magnet_ik_jacobian_validation as urik
from proper_research.planning.planning_context import make_inverse_config
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.rig_calibration import TCP_TO_MAGNET_POSE6, beam_base_pose6
from proper_research.studies.magnet_y_constraint.layer1_magnet_xy_box_constraint import (
    _CompositeExclusionConstraintWithXYBox as BoxConstraint,
    magnet_xy_box_constrained_solve,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LUMEN = REPO_ROOT / "vessel_lumen_robot_frame_extended2_2026-12-16.json"

# solve_beam_at_initial_config.py's JOINTS / INSERTION_M (2026-12-16).
START_JOINTS_RAD = np.array([
    -0.8216541449176233, -1.8753735027708949, -1.555614709854126,
    -1.193738119011261, 1.5911853313446045, -2.420220915471212,
])
START_INSERTION_M = 0.050

CONSTRAINT_TOLERANCE_M = 1.0e-6
MAX_XY_JACOBIAN_ERROR = 0.05


class _TimeBudgetReached(Exception):
    pass


def magnet_pose_from_joints(q: np.ndarray) -> np.ndarray:
    dh = urik.corrected_dh_from_config(urik.CONFIG)
    fk = urik.forward_kinematics(np.asarray(q, dtype=float).reshape(6), dh)
    return urik.magnet_pose_from_tcp(fk.T_R_F, urik.pose6_to_T(TCP_TO_MAGNET_POSE6))


def constraint_margins_mm(magnet_xyz: np.ndarray, limits: dict) -> dict:
    """Signed margins, recomputed here instead of read back from the solver."""
    x, y, z = (float(v) for v in magnet_xyz)
    base = np.asarray(limits["beam_base_m"], dtype=float)
    margins = {
        "base_exclusion": float(np.linalg.norm(magnet_xyz - base)) - limits["base_exclusion_m"],
        "z_floor": z - limits["z_floor_m"],
    }
    if limits["box_m"] is not None:
        x_min, x_max, y_min, y_max = limits["box_m"]
        margins.update(x_min=x - x_min, x_max=x_max - x, y_min=y - y_min, y_max=y_max - y)
    return {key: 1.0e3 * value for key, value in margins.items()}


def trimmed_path(centreline: np.ndarray, s_start: float, s_end: float) -> np.ndarray:
    path = oic.CentrelinePath(centreline)
    inside = path.s[(path.s > s_start + 1.0e-6) & (path.s < s_end - 1.0e-6)]
    return np.array([path.position(s) for s in (s_start, *inside, s_end)])


@contextlib.contextmanager
def accept_against_true_limits(solver_margin_m: float):
    """Judge nodes on the true limits while SLSQP aims solver_margin_m inside them.

    SLSQP often stops a few micrometres past an active limit, which would
    otherwise discard a good solution.
    """
    original = BoxConstraint.physical_metrics

    def physical_metrics(self, state):
        distance, margin, segment, _ = original(self, state)
        margin += solver_margin_m
        return distance, margin, segment, margin >= -CONSTRAINT_TOLERANCE_M

    BoxConstraint.physical_metrics = physical_metrics
    try:
        yield
    finally:
        BoxConstraint.physical_metrics = original


def xy_jacobian_error(adapter, state: np.ndarray) -> float:
    """Relative error of the tip X/Y Jacobian rows against central differences.

    The planner's built-in check covers all six output rows. Here the tip
    tangent rows disagree by ~40% next to the wall, but they carry zero weight
    in this solve, so only the tracked rows are gated.
    """
    def tip_xy(x: np.ndarray) -> np.ndarray:
        adapter.start_step()
        return np.asarray(adapter.forward_output(x, commit=False), dtype=float).reshape(-1)[:2]

    steps = np.array([1.5e-2] * 6 + [5.0e-3])
    numeric = np.column_stack([
        (tip_xy(state + h * axis) - tip_xy(state - h * axis)) / (2.0 * h)
        for h, axis in zip(steps, np.eye(7))
    ])
    tip_xy(state)
    analytic = np.asarray(adapter.continuous_output_jacobian(state), dtype=float)[:2]
    return float(np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric))


def wall_gap_m(adapter, path: oic.CentrelinePath, radii: np.ndarray, q: np.ndarray,
               insertion_m: float) -> tuple[float, bool]:
    """Smallest beam-surface to lumen-wall gap along the whole beam (~0 = touching),
    and whether that beam solve converged.

    This adapter reports no contact flag, so InverseNodeResult.contact_active
    is always False here and says nothing about contact.
    """
    T = magnet_pose_from_joints(q)
    p7 = np.concatenate([T[:3, 3], urik.T_to_pose6(T)[3:], [insertion_m]])
    solved = adapter.model.solve(p7, commit=False, reuse_cache=False)
    points = np.asarray(solved.p, dtype=float).T
    projected = [path.project(point) for point in points]
    s = np.array([item[0] for item in projected])
    distance = np.array([item[2] for item in projected])
    gap = np.min(np.interp(s, path.s, radii) - distance) - adapter.model.contact_cfg.params.r_beam
    return float(gap), bool(solved.success)


def read_checkpoint(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lumen-file", type=Path, default=DEFAULT_LUMEN)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--end-node", type=int, default=43, help="vessel node at which Phase A ends")
    p.add_argument("--box", choices=("vessel-footprint", "none", "manual"), required=True)
    p.add_argument("--box-mm", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                   help="required with --box manual")
    p.add_argument("--z-floor-mm", type=float, default=None,
                   help="absolute magnet Z floor; default is the start pose's own Z")
    p.add_argument("--base-exclusion-mm", type=float, default=210.0)
    p.add_argument("--insertion-max-mm", type=float, default=210.0)
    p.add_argument("--position-tolerance-mm", type=float, default=3.5)
    p.add_argument("--path-step-mm", type=float, default=0.6)
    p.add_argument("--max-iterations", type=int, default=15)
    p.add_argument("--multistart", type=int, default=2)
    p.add_argument("--solver-margin-um", type=float, default=0.0,
                   help="aim the optimiser this far inside every limit; acceptance still uses "
                        "the true limits")
    p.add_argument("--beam-max-iterations", type=int, default=1500,
                   help="beam equilibrium iteration cap; the rig default of 100 stops short of "
                        "convergence once ~120 mm is inserted along the wall")
    p.add_argument("--beam-ftol", type=float, default=1.0e-10,
                   help="beam equilibrium relative energy tolerance")
    p.add_argument("--node-timeout-s", type=float, default=0.0)
    p.add_argument("--time-budget-s", type=float, default=0.0,
                   help="stop cleanly after this long (0 = run to the end)")
    args = p.parse_args()
    if (args.box == "manual") != (args.box_mm is not None):
        p.error("--box manual and --box-mm must be given together")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "layer1_checkpoint.jsonl"

    base_pose = beam_base_pose6()
    start_T = magnet_pose_from_joints(START_JOINTS_RAD)
    start_pose6 = np.concatenate([start_T[:3, 3], urik.T_to_pose6(start_T)[3:]])

    _, _, pack, _, centreline, radii, _ = build_vessel_planning_context(
        lumen_file=args.lumen_file, run_root=out / "context",
        insertion_max_m=args.insertion_max_mm * 1.0e-3, jacobian_mode="accurate",
        initial_poses=(base_pose, start_pose6, START_INSERTION_M, 0.01), plant_contact=True,
    )
    adapter = pack["plant_diagnostic_joint_adapter"]
    adapter.model.beam = replace(adapter.model.beam, maxiter=args.beam_max_iterations,
                                 optimizer_ftol=args.beam_ftol)
    full_path = oic.CentrelinePath(centreline)
    s_end = float(full_path.s[args.end_node])

    if args.box == "vessel-footprint":
        box = [float(centreline[:, 0].min()), float(centreline[:, 0].max()),
               float(centreline[:, 1].min()), float(centreline[:, 1].max())]
    elif args.box == "manual":
        box = [v * 1.0e-3 for v in args.box_mm]
    else:
        box = None
    limits = {
        "beam_base_m": base_pose[:3].tolist(),
        "base_exclusion_m": args.base_exclusion_mm * 1.0e-3,
        "z_floor_m": float(start_T[2, 3]) if args.z_floor_mm is None else args.z_floor_mm * 1.0e-3,
        "box_m": box,
    }
    problem = {
        "lumen_file": args.lumen_file.name, "end_node": args.end_node, "s_end_m": s_end,
        "contact_model": True, "track_xy_only": True, "limits": limits,
        "position_tolerance_m": args.position_tolerance_mm * 1.0e-3,
        "insertion_max_m": args.insertion_max_mm * 1.0e-3,
        "beam_max_iterations": args.beam_max_iterations, "beam_ftol": args.beam_ftol,
        "start_joints_rad": START_JOINTS_RAD.tolist(), "start_insertion_m": START_INSERTION_M,
    }
    problem_path = out / "problem.json"
    if problem_path.exists():
        if json.loads(problem_path.read_text()) != problem:
            raise SystemExit(f"{problem_path} describes a different problem; use a new --output-dir")
    else:
        problem_path.write_text(json.dumps(problem, indent=2))

    rows = read_checkpoint(checkpoint_path)
    resuming = bool(rows)
    if resuming:
        checkpoint_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        state0 = np.array([*rows[-1]["q_rad"], rows[-1]["insertion_m"]])
        s_start = float(rows[-1]["s_m"])
        print(f"[extended2] resuming after node {rows[-1]['node_index']} at s={1e3 * s_start:.2f}mm")
        if s_start >= s_end - 1.0e-9:
            print("[extended2] this checkpoint already reaches the end node")
            return
    else:
        state0 = np.array([*START_JOINTS_RAD, START_INSERTION_M])
        adapter.start_step()
        tip = np.asarray(adapter.forward_output(state0, commit=False), dtype=float).reshape(-1)[:3]
        s_start = float(full_path.project(tip)[0])
        error = xy_jacobian_error(adapter, state0)
        print(f"[extended2] tip X/Y Jacobian vs finite differences: {100 * error:.2f}% error")
        if error > MAX_XY_JACOBIAN_ERROR:
            raise SystemExit("[extended2] tip X/Y Jacobian check failed")

    start_margins = constraint_margins_mm(magnet_pose_from_joints(state0[:6])[:3, 3], limits)
    print(f"[extended2] s {1e3 * s_start:.2f} -> {1e3 * s_end:.2f}mm, start margins (mm): "
          f"{ {k: round(v, 3) for k, v in start_margins.items()} }", flush=True)
    if min(start_margins.values()) < -1.0e3 * CONSTRAINT_TOLERANCE_M:
        raise SystemExit("[extended2] the start pose already violates a constraint")

    planner = make_inverse_config()
    values = {f.name: getattr(planner, f.name) for f in fields(oic.InverseConfigurationPlannerConfig)
              if hasattr(planner, f.name)}
    step = args.path_step_mm * 1.0e-3
    inset = args.solver_margin_um * 1.0e-6
    values.update(
        position_tolerance_m=problem["position_tolerance_m"],
        tangent_tolerance_rad=math.radians(179.9),
        track_xy_only=True, require_contact_model=True,
        initial_path_step_m=step, maximum_path_step_m=step, minimum_path_step_m=step / 8.0,
        # make_inverse_config() disables regrowth (999), so a few rejected nodes
        # would leave the step stuck small and then end the solve.
        grow_step_after_successes=3, step_growth_factor=2.0,
        maximum_function_evaluations=args.max_iterations,
        maximum_multistart_attempts=args.multistart, node_timeout_s=args.node_timeout_s,
        start_at_initial_tip_projection=False, solve_initial_node=not resuming,
        source_magnet_lumen_exclusion_radius_m=None,
        # Relative to each solve's own start state, so a resumed solve would
        # ratchet the floor up; the absolute floor below replaces it.
        enforce_magnet_z_no_decrease=False,
        magnet_beam_base_exclusion_radius_m=limits["base_exclusion_m"] + inset,
        finite_difference_validation_at_start=False,
    )
    config = oic.InverseConfigurationPlannerConfig(**values)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    with (out / "runs.jsonl").open("a") as f:
        f.write(json.dumps({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "s_start_m": s_start,
                            "commit": commit.stdout.strip(), "pid": os.getpid(),
                            "args": {k: str(v) for k, v in vars(args).items()}}) + "\n")

    first_index = rows[-1]["node_index"] if resuming else 0
    started = last = time.perf_counter()

    def record(node: oic.InverseNodeResult) -> None:
        nonlocal last
        now = time.perf_counter()
        magnet = magnet_pose_from_joints(node.q_rad)[:3, 3]
        margins = constraint_margins_mm(magnet, limits)
        worst = min(margins, key=margins.get)
        s_global = s_start + node.s_m
        gap, converged = wall_gap_m(adapter, full_path, radii, node.q_rad, node.insertion_m)
        print(f"[extended2] node={first_index + node.node_index} s={1e3 * s_global:.2f}mm "
              f"L={1e3 * node.insertion_m:.2f}mm err_xy={1e3 * node.position_error_m:.3f}mm "
              f"magnet={np.round(1e3 * magnet, 1).tolist()} worst={worst}:{margins[worst]:.4f}mm "
              f"rank={node.jacobian_effective_rank} wall_gap={1e3 * gap:.3f}mm "
              f"beam_converged={converged} "
              f"ok={node.feasible} evals={node.function_evaluations} tries={node.attempt_count} "
              f"{now - last:.1f}s", flush=True)
        if node.feasible and not (resuming and node.node_index == 0):
            row = {
                "node_index": first_index + node.node_index, "s_m": s_global,
                "q_rad": node.q_rad.tolist(), "insertion_m": node.insertion_m,
                "position_error_m": node.position_error_m, "tangent_error_rad": node.tangent_error_rad,
                "tip_position_m": node.tip_position_m.tolist(), "magnet_xyz_m": magnet.tolist(),
                "margins_mm": margins, "wall_gap_m": gap,
                "beam_converged": converged,
                "jacobian_effective_rank": node.jacobian_effective_rank,
                "solver_success": node.solver_success, "termination_reason": node.termination_reason,
                "function_evaluations": node.function_evaluations, "wall_s": now - last,
            }
            with checkpoint_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
        last = now
        if args.time_budget_s > 0.0 and now - started > args.time_budget_s:
            raise _TimeBudgetReached

    # The solver only returns once the whole path is done, so accepted nodes are
    # saved from here; _print_node is called exactly once per attempted node.
    original_print = oic._print_node
    oic._print_node = record
    constrained = magnet_xy_box_constrained_solve(
        adapter=adapter, state_min=pack["p_min"], state_max=pack["p_max"], config=config,
        absolute_z_floor_m=limits["z_floor_m"] + inset,
        **({} if box is None else dict(x_min_m=box[0] + inset, x_max_m=box[1] - inset,
                                       y_min_m=box[2] + inset, y_max_m=box[3] - inset)),
    )
    try:
        with (constrained, accept_against_true_limits(inset),
              contextlib.suppress(_TimeBudgetReached)):
            result = oic.solve_offline_inverse_configuration(
                adapter=adapter, initial_state=state0, state_min=pack["p_min"],
                state_max=pack["p_max"], lumen_C=trimmed_path(centreline, s_start, s_end),
                config=config, output_dir=out / f"segment_from_node{first_index:04d}",
                alternative_initial_states=[state0], beam_base_m=base_pose[:3],
            )
            print(f"[extended2] solver finished: {result.summary['termination_reason']}")
    finally:
        oic._print_node = original_print

    rows = read_checkpoint(checkpoint_path)
    if not rows:
        print("[extended2] no node was accepted")
        return
    violations = [r["node_index"] for r in rows
                  if min(r["margins_mm"].values()) < -1.0e3 * CONSTRAINT_TOLERANCE_M]
    unconverged = [r["node_index"] for r in rows if not r.get("beam_converged", True)]
    print(f"[extended2] nodes whose beam solve did not converge: {unconverged or 'none'}")
    print(f"[extended2] {len(rows)} accepted nodes, reached s={1e3 * rows[-1]['s_m']:.2f} of "
          f"{1e3 * s_end:.2f}mm, max XY error {1e3 * max(r['position_error_m'] for r in rows):.3f}mm, "
          f"constraint violations: {violations or 'none'}")


if __name__ == "__main__":
    main()
