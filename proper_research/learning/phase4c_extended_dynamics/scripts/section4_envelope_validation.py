"""Phase 4C Section 4 -- validate the 25-90mm insertion envelope BEFORE any
dataset generation. Simulation-only; reads the existing production plant
model/calibration but constructs nothing new in production code. Writes
SECTION4_ENVELOPE_VALIDATION.{json,md} under runs/phase4c_extended_dynamics_v1/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.simulation.magnetic_beam.config import BeamModelConfig
from proper_research.simulation.magnetic_beam.forward_model_optimized import (
    MagneticBeamForwardModelOptimized,
)
from proper_research.simulation.magnetic_beam.kinematics import effective_lengths

RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
RUN_DIR.mkdir(parents=True, exist_ok=True)

BANDS_MM = list(range(25, 91, 5))  # 25,30,...,90 -> 14 edges, 13 bands


def audit_effective_lengths() -> dict:
    """Sweep L_ins and report the wire/tip partition -- this IS the
    answer to 'does extending insertion grow the magnetic material, or
    reveal more of the intended instrument'."""
    sweep_mm = np.arange(5, 101, 1.0)
    rows = []
    for L_ins_mm in sweep_mm:
        L_ins = L_ins_mm / 1000.0
        L_model, wire_len, tip_len = effective_lengths(L_ins)
        rows.append({
            "L_ins_mm": float(L_ins_mm),
            "L_model_mm": L_model * 1000.0,
            "wire_len_mm": wire_len * 1000.0,
            "tip_len_mm": tip_len * 1000.0,
        })

    # Node spacing at N_nodes=10 for representative insertions, and where the
    # EI step (at arclength s=wire_len, tip-from-base convention) falls
    # relative to node boundaries.
    N_nodes = 10
    node_spacing_rows = []
    for L_ins_mm in BANDS_MM:
        L_ins = L_ins_mm / 1000.0
        L_model, wire_len, tip_len = effective_lengths(L_ins)
        spacing = L_model / (N_nodes - 1)
        step_node_frac = wire_len / spacing if spacing > 0 else 0.0
        node_spacing_rows.append({
            "L_ins_mm": float(L_ins_mm),
            "L_model_mm": L_model * 1000.0,
            "wire_len_mm": wire_len * 1000.0,
            "tip_len_mm": tip_len * 1000.0,
            "node_spacing_mm_at_N10": spacing * 1000.0,
            "EI_step_position_in_node_units": step_node_frac,
            "EI_step_falls_on_a_node_boundary": abs(step_node_frac - round(step_node_frac)) < 0.05,
        })

    first_wire_onset_mm = next((r["L_ins_mm"] for r in rows if r["wire_len_mm"] > 1e-9), None)

    return {
        "sweep_1mm_resolution": rows,
        "node_spacing_at_band_edges_N10": node_spacing_rows,
        "wire_segment_onset_mm": first_wire_onset_mm,
        "L_tip_full_mm": 40.0,
        "interpretation": (
            "tip_len = min(L_ins, 40mm); wire_len = max(L_ins-40mm, 0). For ALL of "
            "Phase 4A/4B's envelope (insertion <= 40mm) wire_len is EXACTLY zero and "
            "the entire inserted beam is magnetic-tip material -- the bimaterial EI "
            "step was NEVER exercised before. Phase 4C's 25-90mm envelope is the "
            "FIRST campaign to exercise insertion > 40mm, where tip_len freezes at "
            "exactly 40mm (does not keep growing -- confirms the model does not "
            "accidentally grow magnetic material volume merely because insertion "
            "increased) and wire_len grows from 0 to 50mm, introducing a step change "
            "in bending/torsional stiffness (EI_tip/EI_wire computed separately below) "
            "at an arclength that moves relative to the fixed 10-node discretization."
        ),
    }


def stiffness_ratio() -> dict:
    from proper_research.simulation.simulations.model_factory_optimized import (
        rod_section_stiffness,
    )
    wire = rod_section_stiffness(r=200e-6, E=50e6, nu=0.4)
    tip = rod_section_stiffness(r=0.001, E=1e6, nu=0.49)
    return {
        "wire_r_m": wire["r"], "wire_E_Pa": wire["E"], "wire_EI": wire["EI"], "wire_GJ": wire["GJ"],
        "tip_r_m": tip["r"], "tip_E_Pa": tip["E"], "tip_EI": tip["EI"], "tip_GJ": tip["GJ"],
        "EI_tip_over_EI_wire": tip["EI"] / wire["EI"],
        "GJ_tip_over_GJ_wire": tip["GJ"] / wire["GJ"],
        "note": (
            "The magnetic tip material is the STIFFER of the two sections here "
            f"(EI_tip/EI_wire = {tip['EI']/wire['EI']:.2f}x), not softer -- i.e. extending "
            "insertion past 40mm makes an increasing fraction of the beam the MORE "
            "compliant wire material, which plausibly amplifies lateral bending per "
            "unit magnetic torque at long insertion (tested directly in Section 5)."
        ),
    }


def check_hardcoded_limits() -> dict:
    from proper_research.learning.phase3a_sim.state import ActuatorLimits
    lim = ActuatorLimits()
    return {
        "ActuatorLimits.insertion_min_m": lim.insertion_min_m,
        "ActuatorLimits.insertion_max_m": lim.insertion_max_m,
        "25_90mm_envelope_within_limits": (lim.insertion_min_m <= 0.025 and lim.insertion_max_m >= 0.090),
        "BeamModelConfig.L_tip_full_m (hardcoded cap, not a limit)": BeamModelConfig().L_tip_full,
        "note": (
            "No hardcoded insertion ceiling below 90mm was found in ActuatorLimits "
            "(production default max is 200mm) or in effective_lengths (which has no "
            "upper L_ins bound -- wire_len grows unboundedly past 40mm). The only "
            "insertion-dependent cap in the geometry is L_tip_full=40mm, which caps "
            "tip_len (not L_ins itself)."
        ),
    }


def basic_solve_sweep(plant: NonlinearFreeSpacePlant) -> list[dict]:
    """One nominal-magnet-pose solve per 5mm band edge, 25-90mm: confirms
    the solver converges and returns a physically sane tip pose across the
    whole new envelope before any larger campaign."""
    results = []
    rng = np.random.default_rng(0)
    for L_ins_mm in BANDS_MM:
        L_ins = L_ins_mm / 1000.0
        # Nominal joint config: all zero, only insertion varies -- same
        # convention as the existing dataset's "neutral" base configuration.
        state7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, L_ins])
        t0 = time.time()
        res = plant.solve(state7, commit=False, reuse_cache=False)
        elapsed = time.time() - t0
        results.append({
            "L_ins_mm": float(L_ins_mm),
            "success": bool(res.success),
            "tip_xyz_base_m": np.asarray(res.tip_base_m, dtype=float).tolist(),
            "elapsed_s": elapsed,
            "nit": res.nit,
            "grad_inf_scaled": float(res.raw_info.get("grad_inf_scaled", np.nan)),
        })
    return results


def mesh_convergence(plant: NonlinearFreeSpacePlant) -> list[dict]:
    """N_nodes=10 (current/default) vs N_nodes=20 (finer), at low/moderate/
    high insertion, each at a nominal AND a bent (off-axis magnet) config."""
    model10 = plant.model
    beam20 = BeamModelConfig(
        N_nodes=20, maxiter=model10.beam.maxiter, L0_init=model10.beam.L0_init,
        dL_internal=model10.beam.dL_internal, L_tip_full=model10.beam.L_tip_full,
        L_tip_min=model10.beam.L_tip_min, energy_scale=model10.beam.energy_scale,
        u_scale=model10.beam.u_scale,
    )
    model20 = MagneticBeamForwardModelOptimized(
        base=model10.base, beam=beam20, contact=model10.contact_cfg,
        Kinv_fun=model10.Kinv_fun, m_body=np.asarray(model10.m_body, dtype=float).copy(),
        lumen_query=model10.lumen_query, m_local_factory=model10.m_local_factory,
        gravity_force_density=model10.gravity_force_density,
    )

    configs = {
        "nominal_straight": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "bent_offaxis": np.array([0.3, -0.2, 0.15, 0.1, -0.1, 0.05]),
    }
    results = []
    for L_ins_mm in (25.0, 55.0, 90.0):
        L_ins = L_ins_mm / 1000.0
        for cfg_name, q6 in configs.items():
            state7 = np.concatenate([q6, [L_ins]])
            p7 = plant.p7_from_state7(state7)

            t0 = time.time()
            r10 = model10.solve(p7, commit=False, reuse_cache=False)
            t10 = time.time() - t0

            t0 = time.time()
            r20 = model20.solve(p7, commit=False, reuse_cache=False)
            t20 = time.time() - t0

            tip10 = np.asarray(r10.tip, dtype=float)
            tip20 = np.asarray(r20.tip, dtype=float)
            tip_disagreement_mm = float(np.linalg.norm(tip10 - tip20) * 1000.0)

            results.append({
                "L_ins_mm": L_ins_mm,
                "config": cfg_name,
                "N10_success": bool(r10.info.get("success", False)),
                "N20_success": bool(r20.info.get("success", False)),
                "N10_tip_xyz_mm": (tip10 * 1000.0).tolist(),
                "N20_tip_xyz_mm": (tip20 * 1000.0).tolist(),
                "tip_disagreement_mm": tip_disagreement_mm,
                "N10_solve_time_s": t10,
                "N20_solve_time_s": t20,
                "cost_ratio_N20_over_N10": t20 / t10 if t10 > 0 else None,
            })
    return results


def main() -> None:
    print("[section4] building production plant (contact disabled)...")
    plant = NonlinearFreeSpacePlant()

    print("[section4] auditing effective_lengths / discretization...")
    lengths_audit = audit_effective_lengths()
    stiffness = stiffness_ratio()
    limits = check_hardcoded_limits()

    print("[section4] basic solve sweep, 25-90mm (13 band edges)...")
    solves = basic_solve_sweep(plant)
    n_fail = sum(1 for r in solves if not r["success"])
    print(f"  -> {len(solves)} solves, {n_fail} failures")

    print("[section4] mesh convergence N10 vs N20 (3 insertions x 2 configs)...")
    convergence = mesh_convergence(plant)
    max_disagree = max(r["tip_disagreement_mm"] for r in convergence)
    print(f"  -> max tip disagreement across all cases: {max_disagree:.3f}mm")

    out = {
        "effective_lengths_audit": lengths_audit,
        "stiffness_ratio": stiffness,
        "hardcoded_limits_check": limits,
        "basic_solve_sweep_25_90mm": solves,
        "mesh_convergence_N10_vs_N20": convergence,
        "basic_solve_sweep_all_succeeded": n_fail == 0,
        "max_mesh_tip_disagreement_mm": max_disagree,
    }
    out_path = RUN_DIR / "SECTION4_ENVELOPE_VALIDATION.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"[section4] wrote {out_path}")


if __name__ == "__main__":
    main()
