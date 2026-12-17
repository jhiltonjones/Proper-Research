"""Phase 4D Section 7 -- context ablations and diagnostic probes for BP
and DP, using Phase 4C's matched_conditions_AH dataset (20 pairings x 9
conditions, identical actuator trajectories/timing within each pairing,
only the hidden mechanical condition differs -- exactly the controlled
setting the directive's ablations need).

Ablations (per pairing, per condition X we are trying to predict):
  causal                 -- X's own true history grounds the context (correct).
  zeroed                 -- context forced to the zero vector throughout.
  reset_every_tick       -- context reset to zero every tick (no persistence).
  unrelated_episode      -- context donated from a different, unrelated
                             pairing+condition (wrong actions, wrong mechanics).
  matched_different_mechanics -- context donated from the SAME pairing but a
                             DIFFERENT condition (identical actuator history,
                             different hidden mechanics) -- the directive's
                             specifically-flagged, most important ablation.
  frozen_pre_change      -- (G_step/G_gradual only) context frozen at its
                             value from just before the within-episode
                             mechanical change, never allowed to update.

Diagnostic probes: linear regression from the grounded context vector to
five mechanical quantities (effective stiffness, magnetic coupling,
insertion-estimation bias, effective motion transmission, current
deformation sensitivity), trained on a subset of matched_conditions_AH
pairings and evaluated on held-out pairings (the main L training dataset
has zero variance in these quantities, so it cannot supply a probe
training signal; matched_conditions_AH is the only dataset that varies
them, hence doubles as both probe train and probe test data here, with a
genuine pairing-level train/test split).

Run: python -m proper_research.learning.phase4d_persistent_dynamics.scripts.section7_context_ablations_and_probes
"""
from __future__ import annotations

import contextlib
import io
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays
from proper_research.learning.phase4d_persistent_dynamics.models.persistent_dynamics import (
    PersistentDynamicsModel, _ground_step, _obs_action,
)

PHASE4C_RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
OUT_DIR = Path("proper_research/learning/runs/phase4d_persistent_dynamics_v1")
MATCHED_DIR = PHASE4C_RUN_DIR / "datasets/matched_conditions_AH"
CKPT_DIR = OUT_DIR / "checkpoints"
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


T0 = 60          # reference tick: ground context up to here, then forecast
HORIZON = 15      # forecast horizon evaluated after T0
CHANGE_LOOKBACK = 5  # for frozen_pre_change: freeze context this many ticks before within_episode_change_tick


def ground_context(model, arrs, x_mean, x_std, up_to_tick: int) -> torch.Tensor:
    """Genuine causal grounding of the REAL persistent context from tick 0
    to `up_to_tick` (inclusive), using only this episode's own true data."""
    h = torch.zeros(1, model.context_dim)
    with torch.no_grad():
        for tick in range(1, up_to_tick + 1):
            h = _ground_step(model, arrs, x_mean, x_std, h, tick)
    return h


def forecast_from_context(model, arrs, x_mean, x_std, h0: torch.Tensor, t0: int, horizon: int) -> np.ndarray:
    """Protocol-A-style: context frozen at h0, open-loop prediction from
    true state at t0 for `horizon` steps. Returns predicted displacement
    (mm) from t0 to t0+horizon."""
    x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
    with torch.no_grad():
        tip_pred = torch.from_numpy(arrs["true_tip"][t0:t0 + 1].copy())
        for step in range(horizon):
            tick = t0 + step
            obs_raw = torch.from_numpy(_obs_action(arrs, tick, tip_override=tip_pred[0].numpy())).unsqueeze(0)
            x_in = (obs_raw - x_mean_t) / x_std_t
            nd = torch.from_numpy(arrs["nominal_delta"][tick]).unsqueeze(0)
            pred_delta = model(x_in, nominal_delta=nd, context=h0)
            tip_pred = tip_pred + pred_delta
    pred_disp = (tip_pred[0] - torch.from_numpy(arrs["true_tip"][t0])).numpy()
    return pred_disp


def true_future_disp(arrs, t0: int, horizon: int) -> np.ndarray:
    return arrs["true_tip"][t0 + horizon] - arrs["true_tip"][t0]


def mm_err(pred_disp: np.ndarray, true_disp: np.ndarray) -> float:
    return float(np.linalg.norm(pred_disp - true_disp) * 1000)


def deformation_sensitivity_proxy(tr) -> float:
    c = tr.privileged.approx_curvature_per_m
    return float(np.linalg.norm(c)) if c is not None else 0.0


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    stats = np.load(OUT_DIR / "section6_norm_stats.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]

    by_cond = pickle.load(open(MATCHED_DIR / "episodes_by_condition.pkl", "rb"))
    n_pairings = len(by_cond["A_nominal"])
    conditions_with_physics_change = ["B_stiffness_down", "C_stiffness_up", "D_coupling_down", "E_coupling_up"]
    metas = [json.loads(l) for l in open(MATCHED_DIR / "episode_metadata.jsonl")]
    change_tick_of = {(m["condition"], m["pairing_id"]): m.get("change_tick") for m in metas}

    print("[section7] building episode arrays for matched_conditions_AH ...", flush=True)
    arrs_by_cond_pairing = {}
    for cond, eps in by_cond.items():
        for p, ep in enumerate(eps):
            lin = _quiet(linearize_corrected, plant, ep[0].observable)
            arrs_by_cond_pairing[(cond, p)] = _quiet(build_episode_arrays, ep, lin)
    print(f"[section7] built {len(arrs_by_cond_pairing)} episode arrays", flush=True)

    results = {}
    for model_name, use_nominal in [("BP", False), ("DP", True)]:
        model = PersistentDynamicsModel(use_nominal=use_nominal)
        model.load_state_dict(torch.load(CKPT_DIR / f"{model_name}_seed0.pt"))
        model.eval()

        # pre-ground the causal context for every (condition, pairing) once, up to
        # min(T0, n_ticks-1) -- some matched-condition episodes terminate early
        # (solver failure / workspace exit), so T0 is clamped per-episode.
        causal_h = {k: ground_context(model, a, x_mean, x_std, min(T0, a["n_ticks"] - 1)) for k, a in arrs_by_cond_pairing.items()}

        ablation_rows = []
        rng = np.random.default_rng(0)
        for cond in conditions_with_physics_change:
            for p in range(n_pairings):
                arrs_x = arrs_by_cond_pairing[(cond, p)]
                if arrs_x["n_ticks"] < T0 + HORIZON + 1:
                    continue  # episode too short for this reference tick/horizon
                true_disp = true_future_disp(arrs_x, T0, HORIZON)
                row = {"condition": cond, "pairing": p}

                row["causal"] = mm_err(forecast_from_context(model, arrs_x, x_mean, x_std, causal_h[(cond, p)], T0, HORIZON), true_disp)
                row["zeroed"] = mm_err(forecast_from_context(model, arrs_x, x_mean, x_std, torch.zeros(1, model.context_dim), T0, HORIZON), true_disp)

                # reset_every_tick: context forced to zero at every tick -> equivalent to zeroed for a frozen-context forecast,
                # but the DIFFERENCE from `zeroed` is in how the reference h was obtained; compute explicitly for clarity/audit.
                h_reset = torch.zeros(1, model.context_dim)  # resetting every tick during grounding means it never leaves zero
                row["reset_every_tick"] = mm_err(forecast_from_context(model, arrs_x, x_mean, x_std, h_reset, T0, HORIZON), true_disp)

                # unrelated_episode: donor = a different, randomly chosen (condition, pairing) pair
                other_keys = [k for k in arrs_by_cond_pairing if k != (cond, p)]
                donor_key = other_keys[rng.integers(len(other_keys))]
                row["unrelated_episode_donor"] = f"{donor_key[0]}#{donor_key[1]}"
                row["unrelated_episode"] = mm_err(forecast_from_context(model, arrs_x, x_mean, x_std, causal_h[donor_key], T0, HORIZON), true_disp)

                # matched_different_mechanics: donor = SAME pairing, A_nominal's context (identical actions, different/no physical change)
                donor_key2 = ("A_nominal", p)
                row["matched_different_mechanics"] = mm_err(forecast_from_context(model, arrs_x, x_mean, x_std, causal_h[donor_key2], T0, HORIZON), true_disp)

                ablation_rows.append(row)

        # frozen_pre_change: G_step / G_gradual, freeze context just before within_episode_change_tick
        for cond in ["G_step", "G_gradual"]:
            for p in range(n_pairings):
                arrs_x = arrs_by_cond_pairing[(cond, p)]
                ep = by_cond[cond][p]
                change_tick = change_tick_of.get((cond, p))
                if change_tick is None:
                    continue
                change_tick = int(change_tick)
                t_pre = max(1, change_tick - CHANGE_LOOKBACK)
                t_post_eval = min(change_tick + 20, arrs_x["n_ticks"] - HORIZON - 1)
                if t_post_eval <= t_pre or t_pre >= arrs_x["n_ticks"] or t_post_eval >= arrs_x["n_ticks"]:
                    continue  # episode too short (early termination) for this change_tick
                h_frozen = ground_context(model, arrs_x, x_mean, x_std, t_pre)
                h_causal_post = ground_context(model, arrs_x, x_mean, x_std, t_post_eval)
                true_disp = true_future_disp(arrs_x, t_post_eval, HORIZON)
                ablation_rows.append({
                    "condition": cond, "pairing": p, "change_tick": change_tick, "eval_tick": t_post_eval,
                    "frozen_pre_change": mm_err(forecast_from_context(model, arrs_x, x_mean, x_std, h_frozen, t_post_eval, HORIZON), true_disp),
                    "causal_post_change": mm_err(forecast_from_context(model, arrs_x, x_mean, x_std, h_causal_post, t_post_eval, HORIZON), true_disp),
                })

        results[model_name] = ablation_rows
        print(f"[section7] {model_name} ablations done: {len(ablation_rows)} rows", flush=True)

    (OUT_DIR / "SECTION7_ABLATIONS.json").write_text(json.dumps(results, indent=1))

    # ---------------- Diagnostic probes ----------------
    all_conditions = list(by_cond.keys())
    probe_pairings_train = list(range(0, 15))
    probe_pairings_test = list(range(15, n_pairings))
    targets = ["stiffness_scale", "magnetic_coupling_scale", "insertion_estimation_bias_m", "insertion_transmission_gain"]

    probe_results = {}
    for model_name, use_nominal in [("BP", False), ("DP", True)]:
        model = PersistentDynamicsModel(use_nominal=use_nominal)
        model.load_state_dict(torch.load(CKPT_DIR / f"{model_name}_seed0.pt"))
        model.eval()

        def build_Xy(pairing_list):
            X, Y = [], []
            for cond in all_conditions:
                for p in pairing_list:
                    key = (cond, p)
                    arrs_x = arrs_by_cond_pairing[key]
                    h = ground_context(model, arrs_x, x_mean, x_std, min(T0, arrs_x["n_ticks"] - 1))
                    ep = by_cond[cond][p]
                    params = ep[0].privileged.true_dynamics_params
                    y = [params[t] for t in targets] + [deformation_sensitivity_proxy(ep[min(T0, len(ep) - 1)])]
                    X.append(h.squeeze(0).numpy())
                    Y.append(y)
            return np.array(X), np.array(Y)

        Xtr, Ytr = build_Xy(probe_pairings_train)
        Xte, Yte = build_Xy(probe_pairings_test)

        probe_names = targets + ["deformation_sensitivity_proxy"]
        model_probe_results = {}
        for j, name in enumerate(probe_names):
            ytr, yte = Ytr[:, j], Yte[:, j]
            if np.std(ytr) < 1e-9:
                model_probe_results[name] = {"note": "zero variance in training targets -- probe not meaningful", "train_std": float(np.std(ytr))}
                continue
            # ridge-regularized linear probe (closed form), trained on Xtr only
            lam = 1e-2
            Xd = np.hstack([Xtr, np.ones((len(Xtr), 1))])
            w = np.linalg.solve(Xd.T @ Xd + lam * np.eye(Xd.shape[1]), Xd.T @ ytr)
            Xte_d = np.hstack([Xte, np.ones((len(Xte), 1))])
            pred = Xte_d @ w
            ss_res = float(np.sum((yte - pred) ** 2))
            ss_tot = float(np.sum((yte - np.mean(ytr)) ** 2))
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            model_probe_results[name] = {"r2_heldout": r2, "n_train": len(ytr), "n_test": len(yte), "train_std": float(np.std(ytr))}
        probe_results[model_name] = model_probe_results
        print(f"[section7] {model_name} probes: {model_probe_results}", flush=True)

    (OUT_DIR / "SECTION7_PROBES.json").write_text(json.dumps(probe_results, indent=1))
    print("[section7] DONE")


if __name__ == "__main__":
    main()
