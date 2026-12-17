"""Phase 4D Section 10 -- TD-MPC2 candidate-ranking readiness. This is a
PREDICTIVE-MODEL readiness check only: no RL/TD-MPC2 policy is trained
here, per the directive's explicit closing instruction. For a sample of
test episodes we build an 8-candidate action-sequence set with the
EXISTING, non-learned candidate generator (phase3a_sim/candidates.py --
mpc/hold/zero/3 perturbations/2 alternative-orientation), then compare
every model's OWN forward prediction of each candidate's outcome against
the genuine nonlinear plant solved forward under that candidate (never
against the dataset's logged trajectory, which only ever followed ONE of
the 8 candidates).

Simplification (disclosed, not hidden): the true rollout integrates
state7 directly (q, insertion) via state7 += action*CONTROL_PERIOD_S and
calls plant.solve() at every step -- this is the genuine nonlinear solver
exactly as used throughout Phase 3/4, but bypasses the production
accumulator/delay wrapper that models actuator latency (a separate
hardware-timing layer, not the nonlinear mechanics the candidate-ranking
question is actually about).

Run: python -m proper_research.learning.phase4d_persistent_dynamics.scripts.section10_tdmpc2_readiness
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
from proper_research.learning.phase3a_sim.delay_model import CONTROL_PERIOD_S
from proper_research.learning.phase4a_world_model.models.transition_models import ModelB_LearnedTransition
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import (
    linearize_corrected, state7_from_observable,
)
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4d_persistent_dynamics.models.persistent_dynamics import (
    PersistentDynamicsModel, _ground_step,
)

PHASE4C_RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
MAIN_DATA_DIR = PHASE4C_RUN_DIR / "datasets/full"
OUT_DIR = Path("proper_research/learning/runs/phase4d_persistent_dynamics_v1")
CKPT_DIR = OUT_DIR / "checkpoints"
MODEL_B_CKPT = PHASE4C_RUN_DIR / "checkpoints_S_W_L" / "L_model_B_seed0.pt"
_buf = io.StringIO()
T0 = 20
HORIZON = 10
N_EPISODES = 36  # 12 per insertion band


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def rollout_true_nonlinear(plant, state7_0: np.ndarray, action_seq: np.ndarray, prev_action_0: np.ndarray) -> dict:
    """Genuine nonlinear rollout: integrate state7 by the candidate's own
    velocity command and re-solve the plant at every step. Returns the
    true tip trajectory AND the per-step kinematic features (magnet pose,
    dipole direction) every model's observation vector needs -- these are
    deterministic functions of state7, correctly recomputed for the
    CANDIDATE's own trajectory (not read from the original logged episode,
    which followed a different action sequence after t0)."""
    state7 = state7_0.copy()
    sol0 = plant.solve(state7, commit=False, reuse_cache=True)
    tips, magnet_pos, dipole_dir, prev_actions, qs, insertions = (
        [sol0.tip_base_m.copy()], [sol0.magnet_pos_base_m.copy()],
        [sol0.magnet_moment_base / (np.linalg.norm(sol0.magnet_moment_base) + 1e-12)],
        [prev_action_0.copy()], [state7[:6].copy()], [state7[6]])
    for a in action_seq:
        state7 = state7 + a * CONTROL_PERIOD_S
        sol = plant.solve(state7, commit=False, reuse_cache=True)
        tips.append(sol.tip_base_m.copy())
        magnet_pos.append(sol.magnet_pos_base_m.copy())
        dipole_dir.append(sol.magnet_moment_base / (np.linalg.norm(sol.magnet_moment_base) + 1e-12))
        prev_actions.append(a.copy())
        qs.append(state7[:6].copy())
        insertions.append(state7[6])
    return {"tip": np.array(tips), "magnet_pos": np.array(magnet_pos), "dipole_dir": np.array(dipole_dir),
            "insertion": np.array(insertions), "q": np.array(qs),
            "prev_action": np.array(prev_actions), "action_seq": action_seq}


def model_a_predict(lin, state7_0: np.ndarray, action_seq: np.ndarray) -> np.ndarray:
    state7 = state7_0.copy()
    tips = [lin.predict(state7).copy()]
    for a in action_seq:
        state7 = state7 + a * CONTROL_PERIOD_S
        tips.append(lin.predict(state7).copy())
    return np.array(tips)


def _build_obs(kin: dict, k: int, tip: np.ndarray, action_at_k: np.ndarray) -> np.ndarray:
    """One step's full (30,) model input: correct kinematic features for
    this CANDIDATE's own trajectory at step k (q/insertion/magnet_pos/
    dipole_dir/prev_action), the model's own running tip prediction, and
    the current step's action -- exactly ObservableState.as_flat_vector()'s
    field order (23) followed by the current action (7)."""
    obs23 = np.concatenate([kin["q"][k], [kin["insertion"][k]], kin["magnet_pos"][k], kin["dipole_dir"][k], tip, kin["prev_action"][k]])
    return np.concatenate([obs23, action_at_k]).astype(np.float32)


def model_b_predict(model, kin: dict, x_mean, x_std, tip0: np.ndarray) -> np.ndarray:
    """Model B: plain feedforward learned-transition model (no persistent
    context, no nominal-physics anchor), fed the candidate's own correct
    kinematic trajectory and its own running tip prediction."""
    tip = tip0.copy()
    tips = [tip.copy()]
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    with torch.no_grad():
        for k, a in enumerate(kin["action_seq"]):
            x_in = (torch.from_numpy(_build_obs(kin, k, tip, a)) - x_mean_t) / x_std_t
            delta = model(x_in.unsqueeze(0)).squeeze(0).numpy()
            tip = tip + delta
            tips.append(tip.copy())
    return np.array(tips)


def persistent_predict(model, kin: dict, lin, x_mean, x_std, h0: torch.Tensor, state7_0: np.ndarray, tip0: np.ndarray) -> np.ndarray:
    """BP/DP: context frozen at its t0-grounded value (Protocol-A style),
    the candidate's own correct kinematic trajectory and nominal_delta
    (recomputed from the SAME frozen Jacobian linearization under the
    candidate's own action, not the logged one) substituted at every
    step; tip is the model's own running prediction."""
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    tip = tip0.copy()
    state7_cur = state7_0.copy()
    tips = [tip.copy()]
    with torch.no_grad():
        for k, a in enumerate(kin["action_seq"]):
            x_in = (torch.from_numpy(_build_obs(kin, k, tip, a)) - x_mean_t) / x_std_t
            x_in = x_in.unsqueeze(0)
            state7_next = state7_cur + a * CONTROL_PERIOD_S
            nd = torch.from_numpy((lin.predict(state7_next) - lin.predict(state7_cur)).astype(np.float32)).unsqueeze(0)
            pred_delta = model(x_in, nominal_delta=nd, context=h0)
            tip = tip + pred_delta.squeeze(0).numpy()
            state7_cur = state7_next
            tips.append(tip.copy())
    return np.array(tips)


def ground_persistent(model, arrs, x_mean, x_std, up_to_tick: int) -> torch.Tensor:
    h = torch.zeros(1, model.context_dim)
    with torch.no_grad():
        for tick in range(1, up_to_tick + 1):
            h = _ground_step(model, arrs, x_mean, x_std, h, tick)
    return h


def lateral_cost(tip_traj: np.ndarray) -> float:
    """Proxy task cost: magnitude of lateral (Y,Z) tip displacement
    accumulated to the end of the horizon, relative to t0 -- a standard
    stand-in for "unwanted bending" a real MPC cost would penalize."""
    disp = tip_traj[-1] - tip_traj[0]
    return float(np.linalg.norm(disp[1:]))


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
            "nonlinear_cost_regret_mm": regret * 1000.0}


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
    print(f"[section10] {len(chosen_ids)} episodes selected. wall={time.time()-t_start:.0f}s", flush=True)

    stats = np.load(OUT_DIR / "section6_norm_stats.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]

    model_b = ModelB_LearnedTransition()
    model_b.load_state_dict(torch.load(MODEL_B_CKPT))
    model_b.eval()
    model_bp = PersistentDynamicsModel(use_nominal=False)
    model_bp.load_state_dict(torch.load(CKPT_DIR / "BP_seed0.pt"))
    model_bp.eval()
    model_dp = PersistentDynamicsModel(use_nominal=True)
    model_dp.load_state_dict(torch.load(CKPT_DIR / "DP_seed0.pt"))
    model_dp.eval()

    all_results = {"model_A": [], "model_B": [], "BP": [], "DP": []}
    for i, eid in enumerate(chosen_ids):
        ep = episodes[eid]
        lin = _quiet(linearize_corrected, plant, ep[0].observable)
        arrs = _quiet(build_episode_arrays, ep, lin)
        arrs["_state7_t0"] = state7_from_observable(ep[T0].observable)

        last_action = arrs["action"][T0 - 1]
        true_action_seq = arrs["action"][T0:T0 + HORIZON]
        candidates = build_candidate_set(mpc_sequence=true_action_seq, last_action=last_action, horizon=HORIZON, seed=eid)

        state7_0 = arrs["_state7_t0"]
        tip0 = arrs["true_tip"][T0].copy()
        true_costs, a_costs, b_costs, bp_costs, dp_costs = {}, {}, {}, {}, {}
        h_bp = ground_persistent(model_bp, arrs, x_mean, x_std, T0)
        h_dp = ground_persistent(model_dp, arrs, x_mean, x_std, T0)
        for name, seq in candidates.items():
            kin = rollout_true_nonlinear(plant, state7_0, seq, last_action)
            true_costs[name] = lateral_cost(kin["tip"])
            a_costs[name] = lateral_cost(model_a_predict(lin, state7_0, seq))
            b_costs[name] = lateral_cost(model_b_predict(model_b, kin, x_mean, x_std, tip0))
            bp_costs[name] = lateral_cost(persistent_predict(model_bp, kin, lin, x_mean, x_std, h_bp, state7_0, tip0))
            dp_costs[name] = lateral_cost(persistent_predict(model_dp, kin, lin, x_mean, x_std, h_dp, state7_0, tip0))

        all_results["model_A"].append(rank_metrics(true_costs, a_costs))
        all_results["model_B"].append(rank_metrics(true_costs, b_costs))
        all_results["BP"].append(rank_metrics(true_costs, bp_costs))
        all_results["DP"].append(rank_metrics(true_costs, dp_costs))
        if (i + 1) % 6 == 0:
            print(f"[section10] {i+1}/{len(chosen_ids)} episodes done. wall={time.time()-t_start:.0f}s", flush=True)

    summary = {}
    for model_name, rows in all_results.items():
        summary[model_name] = {
            "n_episodes": len(rows),
            "top1_agree_frac": float(np.mean([r["top1_agree"] for r in rows])),
            "top3_overlap_mean": float(np.mean([r["top3_overlap"] for r in rows])),
            "kendall_tau_mean": float(np.nanmean([r["kendall_tau"] for r in rows if r["kendall_tau"] is not None])),
            "nonlinear_cost_regret_mm_mean": float(np.mean([r["nonlinear_cost_regret_mm"] for r in rows])),
            "nonlinear_cost_regret_mm_p95": float(np.percentile([r["nonlinear_cost_regret_mm"] for r in rows], 95)),
        }
    out = {"summary": summary, "per_episode": all_results}
    (OUT_DIR / "SECTION10_TDMPC2_READINESS.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"[section10] DONE wall={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
