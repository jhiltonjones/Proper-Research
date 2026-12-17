"""Phase 5A Section 4 -- corrected candidate-ranking diagnostic.

Phase 4D Section 10 scored each candidate by lateral displacement
MAGNITUDE from the starting point, which (since the candidate set
includes zero/hold) likely makes standing still trivially optimal --
investigated in 4.1 below. This script repeats the experiment with a
genuine future reference-tracking objective, the actual two-step
robotic-arm joint delay (existing `DelayAccumulator`, undelayed
insertion), and independent geometric feasibility checks (existing
`constraints.py` margins) -- none of which Phase 4D Section 10 used.

Run: python -m proper_research.learning.phase5a_tdmpc2.scripts.section4_corrected_candidate_ranking
"""
from __future__ import annotations

import contextlib
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau

from proper_research.learning.phase3a_sim.candidates import build_candidate_set
from proper_research.learning.phase3a_sim.constraints import joint_insertion_box_margin, tcp_workspace_margin_m
from proper_research.learning.phase3a_sim.delay_model import DelayAccumulator, CONTROL_PERIOD_S
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.models.transition_models import (
    ModelB_LearnedTransition, ModelC_PhysicsResidual,
)
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import (
    linearize_corrected, state7_from_observable,
)
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4d_persistent_dynamics.models.persistent_dynamics import PersistentDynamicsModel, _ground_step

PHASE4C_RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
PHASE4D_RUN_DIR = Path("proper_research/learning/runs/phase4d_persistent_dynamics_v1")
MAIN_DATA_DIR = PHASE4C_RUN_DIR / "datasets/full"
OUT_DIR = Path("proper_research/learning/runs/phase5a_tdmpc2_v1")
SWL_CKPT_DIR = PHASE4C_RUN_DIR / "checkpoints_S_W_L"
_buf = io.StringIO()
T0 = 20
HORIZON = 15
N_EPISODES = 36
LOW_MOTION_THRESH_MM = 3.0  # episodes whose true h=15 reference displacement < this are "low-motion"


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def reconstruct_accumulator(ep, t0: int) -> DelayAccumulator:
    """Replay the episode's OWN logged actions tick 0..t0-1 through a
    fresh accumulator, so the 2-sample delay queue is correctly seeded
    with whatever was already 'in the pipe' at t0 -- resetting a bare
    accumulator AT t0 would silently discard that committed history."""
    acc = DelayAccumulator()
    acc.reset(q0=ep[0].observable.q_meas_rad, L0=ep[0].observable.insertion_obs_m)
    for k in range(t0):
        acc.advance(ep[k].action[:6], ep[k].action[6])
    return acc


def rollout_candidate(plant, acc0: DelayAccumulator, action_seq: np.ndarray, last_action: np.ndarray, limits=DEFAULT_LIMITS) -> dict:
    """Roll ONE candidate forward through a COPY of the accumulator
    (genuine 2-step joint delay, undelayed insertion), re-solving the
    nonlinear plant at the resulting physical state7 every step."""
    import copy
    acc = copy.deepcopy(acc0)
    tips, magnet_pos, dipole_dir, state7s, feas_margins = [], [], [], [], []
    state7_0 = np.concatenate([acc.q_phys(), [acc.L]])
    sol0 = plant.solve(state7_0, commit=False, reuse_cache=True)
    tips.append(sol0.tip_base_m.copy())
    magnet_pos.append(sol0.magnet_pos_base_m.copy())
    dipole_dir.append(sol0.magnet_moment_base / (np.linalg.norm(sol0.magnet_moment_base) + 1e-12))
    state7s.append(state7_0.copy())
    feas_margins.append(min(joint_insertion_box_margin(state7_0, limits), tcp_workspace_margin_m(sol0.magnet_pos_r_m, limits)))
    for a in action_seq:
        acc.advance(a[:6], a[6])
        state7 = np.concatenate([acc.q_phys(), [acc.L]])
        sol = plant.solve(state7, commit=False, reuse_cache=True)
        tips.append(sol.tip_base_m.copy())
        magnet_pos.append(sol.magnet_pos_base_m.copy())
        dipole_dir.append(sol.magnet_moment_base / (np.linalg.norm(sol.magnet_moment_base) + 1e-12))
        state7s.append(state7.copy())
        feas_margins.append(min(joint_insertion_box_margin(state7, limits), tcp_workspace_margin_m(sol.magnet_pos_r_m, limits)))
    return {"tip": np.array(tips), "magnet_pos": np.array(magnet_pos), "dipole_dir": np.array(dipole_dir),
            "state7": np.array(state7s), "feasible": bool(min(feas_margins) >= 0.0),
            "min_margin_m": float(min(feas_margins)), "action_seq": action_seq, "last_action": last_action}


def tracking_cost(kin: dict, reference_tips: np.ndarray) -> float:
    """Genuine future reference-tracking cost: sum of squared 3D tracking
    error against a fixed (candidate-independent) desired tip path --
    the episode's own true future continuation, used as a stand-in
    'desired beam-tip trajectory'."""
    return float(np.sum((kin["tip"] - reference_tips) ** 2))


def lateral_displacement_cost_OLD(kin: dict) -> float:
    """Phase 4D Section 10's ORIGINAL objective, reproduced for the 4.1
    win-frequency comparison only -- not used for ranking below."""
    disp = kin["tip"][-1] - kin["tip"][0]
    return float(np.linalg.norm(disp[1:]))


def _build_obs(kin: dict, k: int, tip: np.ndarray, action_at_k: np.ndarray) -> np.ndarray:
    prev_action = kin["action_seq"][k - 1] if k > 0 else kin["last_action"]
    obs23 = np.concatenate([kin["state7"][k][:6], [kin["state7"][k][6]], kin["magnet_pos"][k], kin["dipole_dir"][k], tip, prev_action])
    return np.concatenate([obs23, action_at_k]).astype(np.float32)


def model_a_predict(lin, kin: dict) -> np.ndarray:
    return np.array([lin.predict(s7) for s7 in kin["state7"]])


def model_bc_predict(model, kin: dict, x_mean, x_std, tip0: np.ndarray, lin=None) -> np.ndarray:
    tip = tip0.copy()
    tips = [tip.copy()]
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    with torch.no_grad():
        for k, a in enumerate(kin["action_seq"]):
            x_in = (torch.from_numpy(_build_obs(kin, k, tip, a)) - x_mean_t) / x_std_t
            if lin is not None:
                nd = torch.from_numpy((lin.predict(kin["state7"][k + 1]) - lin.predict(kin["state7"][k])).astype(np.float32)).unsqueeze(0)
                delta = model(x_in.unsqueeze(0), nominal_delta=nd).squeeze(0).numpy()
            else:
                delta = model(x_in.unsqueeze(0)).squeeze(0).numpy()
            tip = tip + delta
            tips.append(tip.copy())
    return np.array(tips)


def persistent_predict(model, kin: dict, lin, x_mean, x_std, h0: torch.Tensor, tip0: np.ndarray) -> np.ndarray:
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    tip = tip0.copy()
    tips = [tip.copy()]
    with torch.no_grad():
        for k, a in enumerate(kin["action_seq"]):
            x_in = (torch.from_numpy(_build_obs(kin, k, tip, a)) - x_mean_t) / x_std_t
            nd = torch.from_numpy((lin.predict(kin["state7"][k + 1]) - lin.predict(kin["state7"][k])).astype(np.float32)).unsqueeze(0)
            pred_delta = model(x_in.unsqueeze(0), nominal_delta=nd, context=h0)
            tip = tip + pred_delta.squeeze(0).numpy()
            tips.append(tip.copy())
    return np.array(tips)


def ground_persistent(model, arrs, x_mean, x_std, up_to_tick: int) -> torch.Tensor:
    h = torch.zeros(1, model.context_dim)
    with torch.no_grad():
        for tick in range(1, up_to_tick + 1):
            h = _ground_step(model, arrs, x_mean, x_std, h, tick)
    return h


def rank_metrics(true_costs: dict, model_costs: dict) -> dict:
    names = list(true_costs.keys())
    true_order = sorted(names, key=lambda n: true_costs[n])
    model_order = sorted(names, key=lambda n: model_costs[n])
    top1_agree = int(true_order[0] == model_order[0])
    top3_overlap = len(set(true_order[:3]) & set(model_order[:3])) / 3.0
    tau, _ = kendalltau([true_costs[n] for n in names], [model_costs[n] for n in names])
    regret = float(true_costs[model_order[0]] - true_costs[true_order[0]])
    return {"top1_agree": top1_agree, "top3_overlap": top3_overlap,
            "kendall_tau": float(tau) if tau is not None and not np.isnan(tau) else None,
            "nonlinear_tracking_cost_regret": regret, "true_winner": true_order[0], "model_winner": model_order[0]}


def main() -> None:
    t_start = time.time()
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    split_assign = json.loads((PHASE4C_RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    test_ids = set(eid for eid, s in split_of.items() if s == "test")

    episodes = {}
    for shard_file in sorted(MAIN_DATA_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep and ep[0].episode_id in test_ids and len(ep) >= T0 + HORIZON + 2:
                episodes[ep[0].episode_id] = ep
        if len(episodes) >= N_EPISODES * 4:
            break
    chosen_ids = list(episodes.keys())[:N_EPISODES]
    print(f"[section4] {len(chosen_ids)} episodes selected. wall={time.time()-t_start:.0f}s", flush=True)

    stats = np.load(PHASE4D_RUN_DIR / "section6_norm_stats.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]

    model_b = ModelB_LearnedTransition(); model_b.load_state_dict(torch.load(SWL_CKPT_DIR / "L_model_B_seed0.pt")); model_b.eval()
    model_c = ModelC_PhysicsResidual(); model_c.load_state_dict(torch.load(SWL_CKPT_DIR / "L_model_C_seed0.pt")); model_c.eval()
    model_bp = PersistentDynamicsModel(use_nominal=False); model_bp.load_state_dict(torch.load(PHASE4D_RUN_DIR / "checkpoints" / "BP_seed0.pt")); model_bp.eval()
    model_dp = PersistentDynamicsModel(use_nominal=True); model_dp.load_state_dict(torch.load(PHASE4D_RUN_DIR / "checkpoints" / "DP_seed0.pt")); model_dp.eval()

    win_counts_old, win_counts_new = {}, {}
    all_results = {m: [] for m in ("model_A", "model_B", "model_C", "BP", "DP")}
    low_motion_results = {m: [] for m in all_results}
    high_motion_results = {m: [] for m in all_results}
    infeasible_fraction_by_candidate = {}

    for i, eid in enumerate(chosen_ids):
        ep = episodes[eid]
        lin = _quiet(linearize_corrected, plant, ep[0].observable)
        arrs = _quiet(build_episode_arrays, ep, lin)

        last_action = arrs["action"][T0 - 1]
        true_action_seq = arrs["action"][T0:T0 + HORIZON]
        candidates = build_candidate_set(mpc_sequence=true_action_seq, last_action=last_action, horizon=HORIZON, seed=eid)
        reference_tips = arrs["true_tip"][T0:T0 + HORIZON + 1].copy()  # the episode's OWN true future path = the "desired" path

        acc0 = reconstruct_accumulator(ep, T0)
        tip0 = arrs["true_tip"][T0].copy()
        h_bp = ground_persistent(model_bp, arrs, x_mean, x_std, T0)
        h_dp = ground_persistent(model_dp, arrs, x_mean, x_std, T0)

        true_costs, old_costs, a_costs, b_costs, c_costs, bp_costs, dp_costs = {}, {}, {}, {}, {}, {}, {}
        kin_by_cand = {}
        for name, seq in candidates.items():
            kin = rollout_candidate(plant, acc0, seq, last_action)
            kin_by_cand[name] = kin
            true_costs[name] = tracking_cost(kin, reference_tips)
            old_costs[name] = lateral_displacement_cost_OLD(kin)
            infeasible_fraction_by_candidate.setdefault(name, []).append(0 if kin["feasible"] else 1)

            a_costs[name] = tracking_cost({"tip": model_a_predict(lin, kin)}, reference_tips)
            b_costs[name] = tracking_cost({"tip": model_bc_predict(model_b, kin, x_mean, x_std, tip0)}, reference_tips)
            c_costs[name] = tracking_cost({"tip": model_bc_predict(model_c, kin, x_mean, x_std, tip0, lin=lin)}, reference_tips)
            bp_costs[name] = tracking_cost({"tip": persistent_predict(model_bp, kin, lin, x_mean, x_std, h_bp, tip0)}, reference_tips)
            dp_costs[name] = tracking_cost({"tip": persistent_predict(model_dp, kin, lin, x_mean, x_std, h_dp, tip0)}, reference_tips)

        win_counts_old[min(old_costs, key=old_costs.get)] = win_counts_old.get(min(old_costs, key=old_costs.get), 0) + 1
        win_counts_new[min(true_costs, key=true_costs.get)] = win_counts_new.get(min(true_costs, key=true_costs.get), 0) + 1

        bucket = low_motion_results if np.sqrt(np.sum((reference_tips[-1] - reference_tips[0]) ** 2)) * 1000 < LOW_MOTION_THRESH_MM else high_motion_results
        for model_name, costs in [("model_A", a_costs), ("model_B", b_costs), ("model_C", c_costs), ("BP", bp_costs), ("DP", dp_costs)]:
            rm = rank_metrics(true_costs, costs)
            all_results[model_name].append(rm)
            bucket[model_name].append(rm)

        if (i + 1) % 6 == 0:
            print(f"[section4] {i+1}/{len(chosen_ids)} episodes done. wall={time.time()-t_start:.0f}s", flush=True)

    def _summarize(rows_by_model):
        out = {}
        for model_name, rows in rows_by_model.items():
            if not rows:
                continue
            out[model_name] = {
                "n_episodes": len(rows),
                "top1_agree_frac": float(np.mean([r["top1_agree"] for r in rows])),
                "top3_overlap_mean": float(np.mean([r["top3_overlap"] for r in rows])),
                "kendall_tau_mean": float(np.nanmean([r["kendall_tau"] for r in rows if r["kendall_tau"] is not None])),
                "tracking_cost_regret_mean": float(np.mean([r["nonlinear_tracking_cost_regret"] for r in rows])),
                "tracking_cost_regret_p95": float(np.percentile([r["nonlinear_tracking_cost_regret"] for r in rows], 95)),
            }
        return out

    out = {
        "win_frequency_OLD_lateral_displacement_objective": win_counts_old,
        "win_frequency_NEW_tracking_objective": win_counts_new,
        "n_episodes_total": len(chosen_ids),
        "infeasible_fraction_by_candidate": {k: float(np.mean(v)) for k, v in infeasible_fraction_by_candidate.items()},
        "all_episodes": _summarize(all_results),
        "low_motion_episodes": _summarize(low_motion_results),
        "high_motion_episodes": _summarize(high_motion_results),
        "n_low_motion": len(low_motion_results["model_A"]), "n_high_motion": len(high_motion_results["model_A"]),
    }
    (OUT_DIR / "SECTION4_CORRECTED_CANDIDATE_RANKING.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"[section4] DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
