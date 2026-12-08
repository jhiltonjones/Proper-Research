"""Bounded directional-derivative / FD investigation on REPRESENTATIVE
DIFFICULT contact samples (2026-12-07 directive, Phase 4).

Distinct from the dataset-generation pipeline's own
``adapter.validate_chain_rule`` FD check (``diag_chain_rule_relative_
error``, already applied sparsely during generation via
``fd_check_every``/``fd_check_cap``, and already flagged in the
manifest as REPRODUCIBILITY -- the analytical chain agreeing with an
infinitesimal-step (1e-6) central difference of the SAME nonlinear
solve path -- not independent validation at a REALISTIC finite step).
This script instead:

1. Selects HARD samples deliberately (lowest ``contact_gap_min_m``
   i.e. tightest contact) from existing labeled datasets, not a
   generic stride -- "representative difficult", per the directive.
2. Perturbs each by REALISTIC finite MPC-sized steps (the same
   ``MAX_JOINT_STEP_RAD=0.010`` rad / ``INSERTION_STEP_M=0.0002`` m
   constants ``displacement_metrics.py`` uses for its own per-tick
   actuator limits -- these are ~1e4x larger than the 1e-6 FD step,
   genuinely probing the NONLINEAR regime a real control step would
   see, not an infinitesimal neighborhood).
3. Computes ``J @ delta_x`` (stored analytical label) vs. the ACTUAL
   re-solved tip displacement from a FRESH nonlinear solve at the
   perturbed configuration -- saving the full perturbed equilibrium
   (solver success/iterations/message), not just a scalar error.
4. Explicitly marks any sample whose perturbed solve does not report
   success as UNRESOLVED -- its error is NOT included in any aggregate
   accuracy statistic, and it is listed separately.

This remains a BOUNDED investigation (a handful of hard samples x a
handful of directions, not a full re-validation of every sample) --
its purpose is to report whether the stored analytical Jacobian's
directional accuracy holds up under a realistic finite step on
genuinely difficult contact configurations, and how sensitive that
conclusion is to the specific hard samples probed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.planning.vessel_context import build_vessel_planning_context

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_JOINT_STEP_RAD = 0.010
INSERTION_STEP_M = 0.0002
N_HARD_PER_SOURCE = 4
N_DIRECTIONS_PER_SAMPLE = 3
SINGULAR_NORM_FLOOR = 1e-9  # same convention already used elsewhere in this package


def _reconstruct_p7(X: np.ndarray, layout_names, layout_start, layout_end) -> np.ndarray:
    names = list(layout_names)
    iq, iL = names.index("q_joint_rad"), names.index("insertion_m")
    q = X[:, int(layout_start[iq]):int(layout_end[iq])]
    L = X[:, int(layout_start[iL]):int(layout_end[iL])]
    return np.concatenate([q, L], axis=1)


def _lumen_file_for_tag(tag: str, real_lumen_file: str) -> str:
    if tag.startswith("synthbend") or tag.startswith("mg_"):
        return f"vessel_lumen_robot_frame_{tag}.json"
    return real_lumen_file


def _select_hard_samples(npz_path: Path, real_lumen_file: str, n: int) -> list[dict]:
    d = np.load(npz_path, allow_pickle=True)
    layout_names, layout_start, layout_end = d["layout_names"], d["layout_start"], d["layout_end"]
    i_gap = list(layout_names).index("contact_gap_min_m")
    s, e = int(layout_start[i_gap]), int(layout_end[i_gap])
    gap_min = d["X"][:, s:e].reshape(-1)
    order = np.argsort(gap_min)[:n]
    p7_all = _reconstruct_p7(d["X"], layout_names, layout_start, layout_end)
    out = []
    for idx in order:
        tag = str(d["trajectory_id"][idx]).split("__")[0]
        out.append({
            "source_npz": str(npz_path), "sample_index": int(idx), "trajectory_id": str(d["trajectory_id"][idx]),
            "gap_min_m": float(gap_min[idx]), "p7": p7_all[idx].tolist(),
            "lumen_file": _lumen_file_for_tag(tag, real_lumen_file),
        })
    return out


def _directions_for(rng: np.random.Generator) -> list[dict]:
    joint_dir = np.zeros(7); joint_dir[0] = MAX_JOINT_STEP_RAD
    insertion_dir = np.zeros(7); insertion_dir[6] = INSERTION_STEP_M
    combined = rng.uniform(-1.0, 1.0, size=7)
    combined[:6] *= MAX_JOINT_STEP_RAD
    combined[6] *= INSERTION_STEP_M
    return [
        {"name": "pure_joint1_step", "delta": joint_dir},
        {"name": "pure_insertion_step", "delta": insertion_dir},
        {"name": "combined_realistic_step", "delta": combined},
    ]


def investigate_sample(entry: dict, *, insertion_max_m: float, rng: np.random.Generator) -> dict:
    exp_cfg, bundle, controller_pack, out_root, lumen_C, lumen_R, prov = build_vessel_planning_context(
        lumen_file=entry["lumen_file"], insertion_max_m=insertion_max_m, plant_contact=True,
    )
    adapter = controller_pack["plant_joint_adapter"]
    model = controller_pack["plant_model_owned"]
    p7 = np.asarray(entry["p7"], dtype=float)

    baseline_tip = adapter.forward_output(p7, commit=True)
    baseline_solve = model.solve(p7, commit=True, reuse_cache=True)
    J_analytical = adapter.continuous_output_jacobian(p7)

    directions = _directions_for(rng)
    probes = []
    for d in directions:
        delta = d["delta"]
        pred_disp = J_analytical @ delta
        try:
            perturbed_tip = adapter.forward_output(p7 + delta, commit=True)
            perturbed_solve = model.solve(p7 + delta, commit=True, reuse_cache=True)
            success = bool(perturbed_solve.info.get("success", False))
            nit = int(perturbed_solve.info.get("nit", -1))
            message = str(perturbed_solve.info.get("message", ""))
        except Exception as exc:  # noqa: BLE001 -- recorded, not swallowed
            perturbed_tip = None
            success = False
            nit = -1
            message = f"{type(exc).__name__}: {exc}"

        unresolved = not success
        actual_disp = (perturbed_tip - baseline_tip) if perturbed_tip is not None else None
        rel_err = None
        if actual_disp is not None:
            denom = max(float(np.linalg.norm(actual_disp)), SINGULAR_NORM_FLOOR)
            rel_err = float(np.linalg.norm(pred_disp - actual_disp) / denom)

        probes.append({
            "direction_name": d["name"], "delta": delta.tolist(),
            "predicted_disp_m": pred_disp.tolist(),
            "actual_disp_m": actual_disp.tolist() if actual_disp is not None else None,
            "relative_error": rel_err,
            "perturbed_solve_success": success, "perturbed_solve_nit": nit,
            "perturbed_solve_message": message, "unresolved": unresolved,
        })

    return {
        **{k: entry[k] for k in ("source_npz", "sample_index", "trajectory_id", "gap_min_m", "lumen_file")},
        "baseline_solve_success": bool(baseline_solve.info.get("success", False)),
        "baseline_solve_nit": int(baseline_solve.info.get("nit", -1)),
        "probes": probes,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "proper_research/learning/runs/geom_full_v1/directional_derivative_investigation.json")
    parser.add_argument("--insertion-max-m", type=float, default=0.13)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    real_lumen_file = "vessel_lumen_robot_frame_NEW_2026-11-24.json"
    sources = [
        REPO_ROOT / "proper_research/learning/runs/contact_envelope_v1/test.npz",
        REPO_ROOT / "proper_research/learning/runs/contact_envelope_synthbend_v1/test.npz",
    ]

    rng = np.random.default_rng(args.seed)
    hard_entries = []
    for src in sources:
        hard_entries.extend(_select_hard_samples(src, real_lumen_file, N_HARD_PER_SOURCE))

    results = []
    for entry in hard_entries:
        print(f"[directional_derivative_investigation] probing {entry['trajectory_id']} "
              f"(gap_min={entry['gap_min_m'] * 1000:.3f}mm)")
        results.append(investigate_sample(entry, insertion_max_m=args.insertion_max_m, rng=rng))

    all_rel_errors_resolved = [
        p["relative_error"] for r in results for p in r["probes"] if not p["unresolved"] and p["relative_error"] is not None
    ]
    n_unresolved = sum(1 for r in results for p in r["probes"] if p["unresolved"])
    n_total_probes = sum(len(r["probes"]) for r in results)

    summary = {
        "n_hard_samples": len(results), "n_total_probes": n_total_probes, "n_unresolved_probes": n_unresolved,
        "resolved_relative_error_median": float(np.median(all_rel_errors_resolved)) if all_rel_errors_resolved else None,
        "resolved_relative_error_mean": float(np.mean(all_rel_errors_resolved)) if all_rel_errors_resolved else None,
        "resolved_relative_error_max": float(np.max(all_rel_errors_resolved)) if all_rel_errors_resolved else None,
        "note": "UNRESOLVED probes (perturbed solve did not report success) are EXCLUDED "
                "from these aggregate statistics and listed separately in 'results' -- "
                "never silently folded into a 'passing' average.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"[directional_derivative_investigation] DONE -> {args.output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
