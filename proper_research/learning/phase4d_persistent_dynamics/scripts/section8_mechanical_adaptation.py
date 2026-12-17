"""Phase 4D Section 8 -- mechanical adaptation experiment.

Central question: can a learned model (BP/DP, persistent context) adapt to
an unknown mechanical change more effectively than simple online parameter
estimation (a recursive gain/bias estimator) or no adaptation at all
(Model A, analytical, fixed)?

Construction of a "mechanical change" for conditions B/C/D/E (which are
constant-condition for their whole episode in matched_conditions_AH):
ground every model/estimator on A_nominal's own true history from tick 0 to
a fixed switch tick (T_SWITCH=30), then splice in the target condition's
own true history (same pairing -> identical actions/timing, only the
hidden mechanics differ) from T_SWITCH onward, continuing to ground
causally on the NEW condition's real data. This simulates "the same
actuator trajectory suddenly experiencing different mechanics" exactly.
G_step/G_gradual already contain a genuine within-episode change (at each
pairing's own `change_tick`, metadata) and need no splicing. H_no_change
and A_nominal (continued, no splice) serve as the false-adaptation control:
the exact same monitoring protocol, with no real mechanical change at all.
F_insertion_estimation_uncertainty is a measurement-layer-only perturbation
(true physics identical to A, Phase 4C Section 8 verified) -- spliced in
the same way as B/C/D/E, it is a clean test of whether anything here falsely
"adapts" to pure sensor noise/bias (since grounding always uses the TRUE
tip, not the noisy observed one, no honest model should show a reaction).

Forecast horizon for the adaptation metrics is 5 steps (not Section 6/7's
15), chosen so the N=30-post-switch-observations checkpoint still fits
within matched_conditions_AH's episode lengths for G_step/G_gradual, whose
change_tick (~61) leaves much less runway than the constructed T_SWITCH=30.

Compared: Model A (analytical, no adaptation -- fixed baseline), a
recursive EWMA gain/bias estimator (new, simple non-learned adaptive
baseline), BP, DP.

Run: python -m proper_research.learning.phase4d_persistent_dynamics.scripts.section8_mechanical_adaptation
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


T_SWITCH = 30     # constructed-switch tick for B/C/D/E/A/H/F
HORIZON = 5        # shorter than Section 6/7's 15 -- see module docstring
OBS_CHECKPOINTS = [0, 1, 5, 10, 20, 30]
EWMA_ALPHA = 0.3


def splice_arrs(arrs_pre: dict, arrs_post: dict, switch_tick: int) -> dict:
    """A new arrs dict: ticks < switch_tick come from arrs_pre (A_nominal),
    ticks >= switch_tick come from arrs_post (the target condition) -- same
    pairing, so actions/timing already match; only true_tip/obs/nominal_delta
    values differ once mechanics actually differ."""
    n = min(arrs_pre["n_ticks"], arrs_post["n_ticks"])
    out = {}
    for key in ("obs_flat", "action", "nominal_delta", "true_tip"):
        pre = arrs_pre[key][:switch_tick]
        post = arrs_post[key][switch_tick:n + (1 if key in ("obs_flat", "true_tip") else 0)]
        out[key] = np.concatenate([pre, post], axis=0)
    out["n_ticks"] = n
    return out


def forecast_const_correction(arrs: dict, x_mean, x_std, correction_mm3: np.ndarray, t0: int, horizon: int) -> np.ndarray:
    """Model-A-like forecast (cumulative nominal_delta) plus a FROZEN
    additive correction (zeros for pure Model A; the EWMA estimator's
    current bias_hat for the recursive baseline)."""
    tip = arrs["true_tip"][t0].copy()
    for step in range(horizon):
        tip = tip + arrs["nominal_delta"][t0 + step] + correction_mm3
    return (tip - arrs["true_tip"][t0])


def ewma_bias_at_tick(arrs: dict, up_to_tick: int, alpha: float = EWMA_ALPHA) -> np.ndarray:
    """Recursive EWMA estimate of the one-step true-minus-nominal residual,
    using only true data strictly before `up_to_tick` -- the same causal
    grounding convention _ground_step uses for BP/DP."""
    bias = np.zeros(3, dtype=np.float32)
    for tick in range(1, up_to_tick + 1):
        true_delta = arrs["true_tip"][tick] - arrs["true_tip"][tick - 1]
        resid = true_delta - arrs["nominal_delta"][tick - 1]
        bias = (1 - alpha) * bias + alpha * resid
    return bias


def ground_persistent(model, arrs, x_mean, x_std, up_to_tick: int) -> torch.Tensor:
    h = torch.zeros(1, model.context_dim)
    with torch.no_grad():
        for tick in range(1, up_to_tick + 1):
            h = _ground_step(model, arrs, x_mean, x_std, h, tick)
    return h


def forecast_persistent(model, arrs, x_mean, x_std, h0: torch.Tensor, t0: int, horizon: int) -> np.ndarray:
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
    return (tip_pred[0] - torch.from_numpy(arrs["true_tip"][t0])).numpy()


def mm_err(pred_disp, true_disp) -> float:
    return float(np.linalg.norm(np.asarray(pred_disp) - np.asarray(true_disp)) * 1000)


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    stats = np.load(OUT_DIR / "section6_norm_stats.npz")
    x_mean, x_std = stats["x_mean"], stats["x_std"]

    by_cond = pickle.load(open(MATCHED_DIR / "episodes_by_condition.pkl", "rb"))
    n_pairings = len(by_cond["A_nominal"])
    metas = [json.loads(l) for l in open(MATCHED_DIR / "episode_metadata.jsonl")]
    change_tick_of = {(m["condition"], m["pairing_id"]): m.get("change_tick") for m in metas}

    print("[section8] building episode arrays ...", flush=True)
    arrs_by_cond_pairing = {}
    for cond, eps in by_cond.items():
        for p, ep in enumerate(eps):
            lin = _quiet(linearize_corrected, plant, ep[0].observable)
            arrs_by_cond_pairing[(cond, p)] = _quiet(build_episode_arrays, ep, lin)
    print(f"[section8] built {len(arrs_by_cond_pairing)} episode arrays", flush=True)

    models = {}
    for name, use_nom in [("BP", False), ("DP", True)]:
        m = PersistentDynamicsModel(use_nominal=use_nom)
        m.load_state_dict(torch.load(CKPT_DIR / f"{name}_seed0.pt"))
        m.eval()
        models[name] = m

    scenarios_spliced = ["B_stiffness_down", "C_stiffness_up", "D_coupling_down", "E_coupling_up",
                          "F_insertion_estimation_uncertainty"]
    scenarios_control_spliced = ["A_nominal", "H_no_change_control"]  # false-adaptation controls, same splice machinery (A onto itself / H)
    scenarios_natural = ["G_step", "G_gradual"]

    results = {}

    def eval_episode_sequence(arrs: dict, switch_tick: int, estimators: dict) -> dict:
        """estimators: name -> callable(up_to_tick) -> (forecast_fn) for that tick's state."""
        row = {}
        for name, get_forecast in estimators.items():
            per_N = {}
            for N in OBS_CHECKPOINTS:
                t_eval = switch_tick + N
                if t_eval + HORIZON >= arrs["n_ticks"]:
                    continue
                forecast_fn = get_forecast(t_eval)
                pred_disp = forecast_fn(t_eval)
                true_disp = arrs["true_tip"][t_eval + HORIZON] - arrs["true_tip"][t_eval]
                per_N[N] = mm_err(pred_disp, true_disp)
            row[name] = per_N
        return row

    for scen in scenarios_spliced + scenarios_control_spliced:
        rows = []
        for p in range(n_pairings):
            a_arrs = arrs_by_cond_pairing[("A_nominal", p)]
            target_key = ("A_nominal", p) if scen == "A_nominal" else (scen, p)
            target_arrs = arrs_by_cond_pairing[target_key]
            if scen == "A_nominal":
                spliced = a_arrs  # pure continuation, no real change
            else:
                if min(a_arrs["n_ticks"], target_arrs["n_ticks"]) < T_SWITCH + max(OBS_CHECKPOINTS) + HORIZON + 1:
                    continue
                spliced = splice_arrs(a_arrs, target_arrs, T_SWITCH)
            if spliced["n_ticks"] < T_SWITCH + max(OBS_CHECKPOINTS) + HORIZON + 1:
                continue

            estimators = {
                "model_A_no_adapt": lambda t_eval, sp=spliced: (lambda te: forecast_const_correction(sp, x_mean, x_std, np.zeros(3, dtype=np.float32), te, HORIZON)),
                "recursive_gain_bias": lambda t_eval, sp=spliced: (lambda te: forecast_const_correction(sp, x_mean, x_std, ewma_bias_at_tick(sp, te), te, HORIZON)),
                "BP": lambda t_eval, sp=spliced: (lambda te: forecast_persistent(models["BP"], sp, x_mean, x_std, ground_persistent(models["BP"], sp, x_mean, x_std, te), te, HORIZON)),
                "DP": lambda t_eval, sp=spliced: (lambda te: forecast_persistent(models["DP"], sp, x_mean, x_std, ground_persistent(models["DP"], sp, x_mean, x_std, te), te, HORIZON)),
            }
            row = eval_episode_sequence(spliced, T_SWITCH, estimators)
            row["pairing"] = p
            rows.append(row)
        results[scen] = rows
        print(f"[section8] {scen}: {len(rows)} pairings evaluated", flush=True)

    for scen in scenarios_natural:
        rows = []
        for p in range(n_pairings):
            arrs = arrs_by_cond_pairing[(scen, p)]
            change_tick = change_tick_of.get((scen, p))
            if change_tick is None:
                continue
            change_tick = int(change_tick)
            if arrs["n_ticks"] < change_tick + max(OBS_CHECKPOINTS) + HORIZON + 1:
                continue
            estimators = {
                "model_A_no_adapt": lambda t_eval, sp=arrs: (lambda te: forecast_const_correction(sp, x_mean, x_std, np.zeros(3, dtype=np.float32), te, HORIZON)),
                "recursive_gain_bias": lambda t_eval, sp=arrs: (lambda te: forecast_const_correction(sp, x_mean, x_std, ewma_bias_at_tick(sp, te), te, HORIZON)),
                "BP": lambda t_eval, sp=arrs: (lambda te: forecast_persistent(models["BP"], sp, x_mean, x_std, ground_persistent(models["BP"], sp, x_mean, x_std, te), te, HORIZON)),
                "DP": lambda t_eval, sp=arrs: (lambda te: forecast_persistent(models["DP"], sp, x_mean, x_std, ground_persistent(models["DP"], sp, x_mean, x_std, te), te, HORIZON)),
            }
            row = eval_episode_sequence(arrs, change_tick, estimators)
            row["pairing"] = p
            row["change_tick"] = change_tick
            rows.append(row)
        results[scen] = rows
        print(f"[section8] {scen}: {len(rows)} pairings evaluated", flush=True)

    (OUT_DIR / "SECTION8_MECHANICAL_ADAPTATION.json").write_text(json.dumps(results, indent=1))
    print("[section8] DONE")


if __name__ == "__main__":
    main()
