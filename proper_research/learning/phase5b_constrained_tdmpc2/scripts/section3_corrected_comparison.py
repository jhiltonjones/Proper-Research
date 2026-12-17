"""Phase 5B Section 3 -- correct the Phase 5A performance comparison.

Phase 5A's own comparison script
(`phase5a_tdmpc2/scripts/section14_15_baseline_comparison.py`) computed
`mean_tracking_error_mm` by averaging every surviving tick's tracking
error, mixing completed and prematurely-terminated episodes together,
with no matched-prefix control. Since Section 2 established that EVERY
TD-MPC2 evaluation episode terminates at tick ~45 (out of a ~212-tick
full reference) due to a missing TCP-workspace check, TD-MPC2's old
"advantage" number was computed almost entirely over the EASIEST, early
portion of the task, while baselines that survive longer accumulate
error over the harder, later portions too. That comparison is
therefore unverified, exactly as the directive states.

This script recomputes it correctly: same controllers, same seeds
across controllers (so every seed is a literal apples-to-apples
initial condition), and reports the 4 required additional measures
(A-E) plus the 4 required separate breakdowns (episode survival /
actual tracking success / task completion / constraint violations)
with no post-termination state ever fabricated.

Run: python -m proper_research.learning.phase5b_constrained_tdmpc2.scripts.section3_corrected_comparison
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5a_tdmpc2.models.world_model import WorldModel
from proper_research.learning.phase5a_tdmpc2.models.baselines import (
    ZeroBaseline, RandomBaseline, AnalyticalLinearizedMPCBaseline, ModelBPredictiveBaseline,
    PolicyPriorBaseline, FullTDMPC2Baseline,
)
from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import actual_progress_fraction

MODEL_B_CKPT = "proper_research/learning/runs/phase4c_extended_dynamics_v1/checkpoints_S_W_L/L_model_B_seed0.pt"
PILOT_CKPT = "proper_research/learning/runs/phase5a_tdmpc2_v1/world_model_pilot.pt"
OUT_DIR = Path("proper_research/learning/runs/phase5b_constrained_tdmpc2_v1")
N_EVAL_EPISODES = 10
SEED0 = 3000
MAX_STEPS = None  # full reference-length episode

# A fixed, disclosed-arbitrary failure cost used only for the single
# failure-inclusive comparability score (requirement D). Chosen well
# above any tracking error actually observed on completed episodes
# (tens of mm at most, confirmed by Section 5's reward-audit numbers
# and the baseline numbers below) so it unambiguously penalizes
# failure without being tuned to flatter any one controller.
FAILURE_COST_MM = 200.0

# requirement: "a stationary controller reaching the simulation time
# limit must not automatically count as successful navigation" -- so
# reaching truncation is NOT sufficient. Originally this was gated on
# `actual_progress_fraction` (insertion depth relative to the full
# +/-actuator range), but DIRECT MEASUREMENT (see SECTION3_CORRECTED_
# COMPARISON.md 3.2) showed the default rectangle reference only moves
# insertion from 25.0mm to 27.7mm over its whole 212-tick length --
# i.e. it is almost entirely a LATERAL steering maneuver at near-
# constant insertion, so no controller can ever reach a large insertion-
# based progress fraction on this reference, regardless of how well it
# actually tracks. The real "stationary vs. genuinely tracking" signal
# for THIS reference is tracking error at the END of the episode
# (confirmed by direct measurement: zero/random/model_b-predictive all
# end near 10-13mm and are visibly non-decreasing, while the analytical
# baseline, which does steer, ends near 3.2mm and is decreasing) -- so
# genuine task completion requires truncation AND a low mean tracking
# error over the final portion of the episode, not an insertion-based
# progress fraction.
MIN_PROGRESS_FRACTION_FOR_TASK_COMPLETION = 0.90  # kept only for final_progress_fraction reporting (E), not gating completion
FINAL_SEGMENT_FRACTION = 0.20   # last 20% of ticks
COMPLETION_TRACKING_THRESHOLD_MM = 8.0


def run_controller(name: str, ctrl, n_episodes: int, max_steps, seed0: int) -> dict:
    per_episode = []
    for i in range(n_episodes):
        env = GuidewireTrackingEnv(max_steps=max_steps)
        obs, info = env.reset(seed=seed0 + i)
        ctrl.reset()
        tracking_errs_mm = []
        terminated = truncated = False
        termination_reason = "none"
        final_insertion_m = info.get("true_insertion_m", None)
        n_steps = 0
        while not (terminated or truncated):
            a = ctrl.act(env)
            obs, r, terminated, truncated, info = env.step(a)
            n_steps += 1
            err_mm = info.get("tracking_error_mm", None)
            if err_mm is not None:
                tracking_errs_mm.append(float(err_mm))
            final_insertion_m = info.get("true_insertion_m", final_insertion_m)
            if info.get("termination_reason") not in (None, "none"):
                termination_reason = info["termination_reason"]

        final_progress_frac = (actual_progress_fraction(final_insertion_m, DEFAULT_LIMITS)
                                if final_insertion_m is not None else 0.0)
        n_final_segment = max(1, int(len(tracking_errs_mm) * FINAL_SEGMENT_FRACTION))
        final_segment_mean_err_mm = (float(np.mean(tracking_errs_mm[-n_final_segment:]))
                                      if tracking_errs_mm else float("inf"))
        reached_full_task = bool(truncated and not terminated and
                                  final_segment_mean_err_mm <= COMPLETION_TRACKING_THRESHOLD_MM)

        per_episode.append({
            "seed": seed0 + i,
            "n_steps": n_steps,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": termination_reason,
            "final_insertion_m": final_insertion_m,
            "final_progress_fraction": final_progress_frac,
            "final_segment_mean_tracking_error_mm": final_segment_mean_err_mm,
            "reached_full_task": reached_full_task,
            "tracking_errs_mm": tracking_errs_mm,  # kept in full -- per-tick, never summarized away before use below
        })
    return {"name": name, "episodes": per_episode}


def summarize(all_results: dict) -> dict:
    """Builds the 4 required separate breakdowns plus requirements A-E,
    using the SAME per-seed episodes across all controllers (matched
    initial conditions) collected above."""
    names = list(all_results.keys())
    n_episodes = len(next(iter(all_results.values()))["episodes"])
    summary = {}

    # requirement A: matched temporal prefix per seed = the shortest
    # survival among controllers for that SAME seed.
    matched_prefix_per_seed = []
    for i in range(n_episodes):
        k = min(len(all_results[name]["episodes"][i]["tracking_errs_mm"]) for name in names)
        matched_prefix_per_seed.append(k)

    for name in names:
        eps = all_results[name]["episodes"]

        # ---- episode survival (separate breakdown 1) ----
        survival = {"mean_n_steps": float(np.mean([e["n_steps"] for e in eps])),
                    "min_n_steps": int(min(e["n_steps"] for e in eps)),
                    "max_n_steps": int(max(e["n_steps"] for e in eps)),
                    "per_episode_n_steps": [e["n_steps"] for e in eps]}

        # ---- constraint violations (separate breakdown 4) ----
        reasons = [e["termination_reason"] for e in eps]
        violation_counts = {r: reasons.count(r) for r in set(reasons)}

        # ---- task completion (separate breakdown 3) ----
        completion_rate = float(np.mean([e["reached_full_task"] for e in eps]))  # requirement B

        # ---- actual tracking success (separate breakdown 2), requirement C:
        # mean/RMS tracking error CONDITIONAL on having reached_full_task,
        # i.e. only over genuinely completed episodes -- never fabricated
        # for the ones that did not complete.
        completed_errs = [err for e in eps if e["reached_full_task"] for err in e["tracking_errs_mm"]]
        if completed_errs:
            mean_track_conditional = float(np.mean(completed_errs))
            rms_track_conditional = float(np.sqrt(np.mean(np.square(completed_errs))))
        else:
            mean_track_conditional = None
            rms_track_conditional = None

        # Phase 5A's OLD metric, recomputed here for direct before/after
        # contrast: averages every surviving tick regardless of
        # completion -- explicitly labeled as the biased baseline metric.
        all_errs_mixed = [err for e in eps for err in e["tracking_errs_mm"]]
        mean_track_naive_mixed = float(np.mean(all_errs_mixed)) if all_errs_mixed else None

        # requirement A: matched-prefix tracking error -- average only
        # the first k ticks of EVERY controller for that seed, so no
        # controller is compared over a portion of the task another
        # controller never had to survive.
        matched_errs = []
        for i, e in enumerate(eps):
            k = matched_prefix_per_seed[i]
            matched_errs.extend(e["tracking_errs_mm"][:k])
        mean_track_matched_prefix = float(np.mean(matched_errs)) if matched_errs else None

        # requirement E: time and actual path progress before termination
        # (reported for ALL episodes, including failed ones -- never dropped).
        progress_before_term = [{"seed": e["seed"], "n_steps": e["n_steps"],
                                  "final_progress_fraction": e["final_progress_fraction"],
                                  "reached_full_task": e["reached_full_task"]} for e in eps]

        # requirement D: failure-inclusive task performance using the
        # fixed failure cost above -- one comparable number per controller.
        failure_inclusive_scores = []
        for i, e in enumerate(eps):
            if e["reached_full_task"]:
                k = matched_prefix_per_seed[i]
                failure_inclusive_scores.append(float(np.mean(e["tracking_errs_mm"][:k])) if k > 0 else 0.0)
            else:
                failure_inclusive_scores.append(FAILURE_COST_MM)
        failure_inclusive_score = float(np.mean(failure_inclusive_scores))

        summary[name] = {
            "episode_survival": survival,
            "constraint_violations": violation_counts,
            "task_completion_rate": completion_rate,
            "tracking_conditional_on_completion": {
                "mean_mm": mean_track_conditional, "rms_mm": rms_track_conditional,
                "n_completed_episodes": sum(e["reached_full_task"] for e in eps),
            },
            "mean_tracking_error_mm_NAIVE_MIXED_phase5a_style": mean_track_naive_mixed,
            "mean_tracking_error_mm_matched_prefix": mean_track_matched_prefix,
            "failure_inclusive_score_mm": failure_inclusive_score,
            "path_progress_before_termination": progress_before_term,
        }
    summary["_matched_prefix_per_seed"] = matched_prefix_per_seed
    return summary


def main():
    torch.manual_seed(0)
    model = WorldModel()
    if Path(PILOT_CKPT).exists():
        model.load_state_dict(torch.load(PILOT_CKPT, map_location="cpu"))
        print(f"Loaded pilot checkpoint from {PILOT_CKPT}")
    else:
        print("WARNING: pilot checkpoint not found, using a randomly-initialized world model")
    model.eval()

    controllers = {
        "zero": ZeroBaseline(),
        "random": RandomBaseline(),
        "analytical_linearized_mpc": AnalyticalLinearizedMPCBaseline(horizon=5),
        "model_b_predictive": ModelBPredictiveBaseline(MODEL_B_CKPT, horizon=5),
        "policy_prior_alone": PolicyPriorBaseline(model),
        "full_tdmpc2": FullTDMPC2Baseline(model),
    }

    all_results = {}
    t0 = time.time()
    for name, ctrl in controllers.items():
        print(f"Running {name} ({N_EVAL_EPISODES} episodes, same seeds as every other controller)...", flush=True)
        all_results[name] = run_controller(name, ctrl, N_EVAL_EPISODES, MAX_STEPS, SEED0)
        print(f"  done in {time.time()-t0:.1f}s cumulative", flush=True)

    summary = summarize(all_results)

    with open(OUT_DIR / "section3_corrected_comparison.json", "w") as f:
        json.dump({"raw": all_results, "summary": summary}, f, indent=2)
    print(f"Saved {OUT_DIR / 'section3_corrected_comparison.json'}")

    print("\n=== CORRECTED COMPARISON ===")
    header = f"{'controller':28s} {'completion':>10s} {'naive_mixed':>12s} {'matched_pfx':>12s} {'cond_mean':>10s} {'fail_incl':>10s}"
    print(header)
    for name in controllers:
        s = summary[name]
        cond_mean = s["tracking_conditional_on_completion"]["mean_mm"]
        print(f"{name:28s} {s['task_completion_rate']:>10.2f} "
              f"{(s['mean_tracking_error_mm_NAIVE_MIXED_phase5a_style'] or float('nan')):>12.2f} "
              f"{(s['mean_tracking_error_mm_matched_prefix'] or float('nan')):>12.2f} "
              f"{(cond_mean if cond_mean is not None else float('nan')):>10.2f} "
              f"{s['failure_inclusive_score_mm']:>10.2f}")


if __name__ == "__main__":
    main()
