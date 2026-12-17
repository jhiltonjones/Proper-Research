"""Phase 4C Section 12c -- context ablations (causal/zeroed/reset/frozen/
shuffled) on the best sliding-window D-variant (D30, Section 12a), using
Phase 4B's own audited online_adaptation_rollout (protocol_ab.py) unchanged
-- only HISTORY_LEN is runtime-patched to 30 to match D30's training.
Main episode: Section 8's G_step[pairing 0] (step stiffness change at
tick 61). Donor (shuffled condition): G_gradual[pairing 0] (same pairing,
gradual instead of step change) -- an unrelated-dynamics-regime episode,
per Phase 4B's section7_context_ablation.py convention.

Also runs a smaller, separately-implemented 3-way ablation (causal /
zeroed / frozen-at-change) for DP (Section 12b) directly against its own
persistent-state mechanism -- "reset" and "shuffled" are not meaningfully
distinct operations for a step-wise persistent hidden state the way they
are for a re-encoded sliding window (reset-every-tick degenerates to
zeroed; there is no fixed-length window to swap a donor's entries into),
so they are not reported for DP. This scoping difference is disclosed,
not hidden.

Run: python -m proper_research.learning.phase4c_extended_dynamics.scripts.section12c_ablations
"""
from __future__ import annotations

import contextlib
import io
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase4a_world_model.models.transition_models import ModelD_AdaptivePhysicsResidual
from proper_research.learning.phase4b_adaptive_prediction.models.causal_baselines import linearize_corrected
from proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout import build_episode_arrays, TIP_SLICE
from proper_research.learning.phase4b_adaptive_prediction.scripts.section4_multistep_training import compute_norm_stats
import proper_research.learning.phase4b_adaptive_prediction.models.differentiable_rollout as dr
import proper_research.learning.phase4b_adaptive_prediction.models.protocol_ab as pab
from proper_research.learning.phase4c_extended_dynamics.models.persistent_context import ModelDP_PersistentContext

RUN_DIR = Path("proper_research/learning/runs/phase4c_extended_dynamics_v1")
CKPT_DIR = RUN_DIR / "checkpoints_section12"
MAIN_DATA_DIR = RUN_DIR / "datasets/full"
MATCHED_DIR = RUN_DIR / "datasets/matched_conditions_AH"
_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def horizon_mm(preds):
    return {str(h): (float(np.mean([np.linalg.norm(p["pred_tip"] - p["true_tip"]) * 1000 for p in lst])) if lst else None)
            for h, lst in preds.items()}


def main() -> None:
    with contextlib.redirect_stdout(_buf):
        from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
        plant = NonlinearFreeSpacePlant()

    with open(MATCHED_DIR / "episodes_by_condition.pkl", "rb") as f:
        by_cond = pickle.load(f)
    metas = [json.loads(l) for l in open(MATCHED_DIR / "episode_metadata.jsonl")]
    gstep_meta = [m for m in metas if m["condition"] == "G_step" and m["pairing_id"] == 0][0]
    change_tick = gstep_meta["change_tick"]
    print(f"[section12c] G_step pairing 0: change_tick={change_tick}, insertion={gstep_meta['insertion_mm']:.1f}mm")

    main_ep = by_cond["G_step"][0]
    donor_ep = by_cond["G_gradual"][0]
    main_lin = _quiet(linearize_corrected, plant, main_ep[0].observable)
    donor_lin = _quiet(linearize_corrected, plant, donor_ep[0].observable)
    main_arrs = _quiet(build_episode_arrays, main_ep, main_lin)
    donor_arrs = _quiet(build_episode_arrays, donor_ep, donor_lin)

    # ---- recompute L's train-split norm stats exactly as section12a did (deterministic) ----
    split_assign = json.loads((RUN_DIR / "SECTION9_SPLIT_ASSIGNMENT.json").read_text())
    split_of = {int(k): v for k, v in split_assign["split_of_episode_id"].items()}
    train_ids = [eid for eid, s in split_of.items() if s == "train"]
    episodes = {}
    for shard_file in sorted(MAIN_DATA_DIR.glob("shard_*.pkl")):
        with open(shard_file, "rb") as f:
            shard = pickle.load(f)
        for ep in shard:
            if ep and ep[0].episode_id in train_ids:
                episodes[ep[0].episode_id] = ep
    arrs_by_id = {}
    for eid, ep in episodes.items():
        lin = _quiet(linearize_corrected, plant, ep[0].observable)
        arrs_by_id[eid] = _quiet(build_episode_arrays, ep, lin)
    x_mean, x_std, hist_mean, hist_std = compute_norm_stats(arrs_by_id, train_ids)

    # ---- D30 ablations via Phase 4B's audited online_adaptation_rollout ----
    dr.HISTORY_LEN = 30
    pab.HISTORY_LEN = 30
    model_d30 = ModelD_AdaptivePhysicsResidual()
    model_d30.load_state_dict(torch.load(CKPT_DIR / "D30_seed1.pt"))  # seed1 had the lowest val MSE (2.055e-05)
    model_d30.eval()

    n = donor_arrs["n_ticks"]
    donor_hist = []
    for t in range(n):
        obs_raw = np.concatenate([donor_arrs["obs_flat"][t], donor_arrs["action"][t]]).astype(np.float32)
        real_residual = (donor_arrs["true_tip"][t + 1] - donor_arrs["true_tip"][t]) - donor_arrs["nominal_delta"][t]
        donor_hist.append(np.concatenate([obs_raw, real_residual]).astype(np.float32))

    d30_results = {}
    for name, mode, kwargs in [
        ("causal", "causal", {}),
        ("zeroed", "zeroed", {}),
        ("reset", "reset", {}),
        ("frozen_at_change", "frozen", {"freeze_context_at_tick": change_tick}),
        ("shuffled_from_gradual_donor", "shuffled", {"shuffled_hist_source": donor_hist}),
    ]:
        res = _quiet(pab.online_adaptation_rollout, model_d30, main_arrs, x_mean, x_std, hist_mean, hist_std,
                      horizons=(1, 5, 15), context_mode=mode, **kwargs)
        one_step = res["one_step_err_mm"]
        pre = one_step[:change_tick]
        post_imm = one_step[change_tick:change_tick + 3]
        post_late = one_step[-10:]
        d30_results[name] = {
            "pre_change_mean_one_step_mm": float(np.mean(pre)) if pre else None,
            "post_change_immediate_mean_one_step_mm": float(np.mean(post_imm)) if post_imm else None,
            "steady_state_last10_mm": float(np.mean(post_late)) if post_late else None,
            "horizon_mm_post_change_only": horizon_mm({h: [p for p in lst if p["tick"] >= change_tick] for h, lst in res["horizon_preds"].items()}),
        }
        print(f"[section12c] D30 {name}: {d30_results[name]}")

    # ---- DP: a smaller, separately-implemented 3-way ablation on its own persistent mechanism ----
    model_dp = ModelDP_PersistentContext()
    model_dp.load_state_dict(torch.load(CKPT_DIR / "DP_seed1.pt"))  # seed1 had the lowest val MSE (1.132e-04)
    model_dp.eval()

    def dp_rollout(freeze_at: int | None, zero_context: bool):
        x_mean_t, x_std_t = torch.from_numpy(x_mean), torch.from_numpy(x_std)
        h = torch.zeros(1, model_dp.context_dim)
        h_frozen = None
        tip_pred = torch.from_numpy(main_arrs["true_tip"][0:1].copy())
        one_step, preds5, preds15 = [], [], []
        with torch.no_grad():
            for t in range(main_arrs["n_ticks"]):
                obs_raw = torch.from_numpy(np.concatenate([main_arrs["obs_flat"][t], main_arrs["action"][t]]).astype(np.float32)).unsqueeze(0)
                obs_raw = obs_raw.clone()
                obs_raw[:, TIP_SLICE] = tip_pred
                x_in = (obs_raw - x_mean_t) / x_std_t
                nd_step = torch.from_numpy(main_arrs["nominal_delta"][t]).unsqueeze(0)
                use_h = torch.zeros_like(h) if zero_context else (h_frozen if (freeze_at is not None and t >= freeze_at and h_frozen is not None) else h)
                pred_delta = model_dp(x_in, nominal_delta=nd_step, context=use_h)
                resid = pred_delta - nd_step
                entry = torch.cat([obs_raw, resid], dim=-1)
                h_next = model_dp.step_context(entry, h)
                if freeze_at is not None and t == freeze_at - 1:
                    h_frozen = h_next.clone()
                h = h_next
                tip_pred_next = tip_pred + pred_delta
                if t + 1 < main_arrs["n_ticks"]:
                    one_step.append(float(np.linalg.norm((tip_pred_next[0] - torch.from_numpy(main_arrs["true_tip"][t + 1])).numpy()) * 1000))
                tip_pred = tip_pred_next
        return one_step

    dp_results = {}
    for name, freeze_at, zero_ctx in [("causal", None, False), ("zeroed", None, True), ("frozen_at_change", change_tick, False)]:
        one_step = dp_rollout(freeze_at, zero_ctx)
        pre = one_step[:change_tick]
        post_imm = one_step[change_tick:change_tick + 3]
        post_late = one_step[-10:]
        dp_results[name] = {
            "pre_change_mean_one_step_mm": float(np.mean(pre)) if pre else None,
            "post_change_immediate_mean_one_step_mm": float(np.mean(post_imm)) if post_imm else None,
            "steady_state_last10_mm": float(np.mean(post_late)) if post_late else None,
        }
        print(f"[section12c] DP {name}: {dp_results[name]}")

    (RUN_DIR / "SECTION12C_ABLATIONS.json").write_text(json.dumps({
        "G_step_change_tick": change_tick,
        "D30_ablations": d30_results,
        "DP_ablations": dp_results,
    }, indent=1))
    print("[section12c] DONE")


if __name__ == "__main__":
    main()
