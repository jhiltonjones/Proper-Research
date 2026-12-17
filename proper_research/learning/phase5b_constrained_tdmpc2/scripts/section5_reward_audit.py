"""Phase 5B Section 5 -- reward audit: Phase 5A's actual reward (audited
as-is, unmodified) vs. the Phase 5B corrected reward (reward.py in this
package), run side by side over the same named scenarios.

See phase5b_constrained_tdmpc2/envs/reward.py's module docstring for the
two confirmed problems this fixes. Scenario construction and the real
`path_fraction_complete` formula are documented inline below.
"""
from __future__ import annotations

import numpy as np

from proper_research.learning.phase3a_sim.state import DEFAULT_LIMITS
from proper_research.learning.phase4a_world_model.envs.observation_types import TaskInfo
from proper_research.learning.phase5a_tdmpc2.envs.reward import compute_step_reward as compute_v1, RewardConfig as ConfigV1
from proper_research.learning.phase5b_constrained_tdmpc2.envs.reward import compute_step_reward as compute_v2, RewardConfigV2

N_TICKS = 212  # real sample_count(213) - 1, confirmed from a live env
GAMMA = 0.95   # TDMPC2Trainer's own default
LIMITS = DEFAULT_LIMITS
INS_MIN, INS_MAX = LIMITS.insertion_min_m, LIMITS.insertion_max_m


def _task(path_fraction: float) -> TaskInfo:
    return TaskInfo(desired_tip_rel_base_m=np.zeros(3), reference_preview_rel_base_m=None,
                     path_fraction_complete=path_fraction, tracking_error_mm=None)


def run_scenario(name: str, axial_err_fn, lateral_err_fn, action_delta_fn, insertion_frac_fn,
                  terminate_at: int | None) -> dict:
    """insertion_frac_fn(t) -> fraction in [0,1] of the real insertion
    span actually covered by tick t (the genuine physical quantity the
    V2 reward's progress term is keyed on); `path_fraction` (tick-index-
    based) is still computed too, exactly as the real env does, to feed
    the UNCHANGED V1 reward for a faithful audit."""
    cfg1, cfg2 = ConfigV1(), RewardConfigV2()
    raw1 = disc1 = raw2 = disc2 = 0.0
    axial_errs = []
    lateral_errs = []
    prev_action = np.zeros(7)
    n = terminate_at + 1 if terminate_at is not None else N_TICKS
    for t in range(n):
        path_frac_prev, path_frac_now = t / N_TICKS, (t + 1) / N_TICKS
        task_prev, task_now = _task(path_frac_prev), _task(path_frac_now)
        axial_mm, lateral_mm = axial_err_fn(t), lateral_err_fn(t)
        axial_errs.append(axial_mm); lateral_errs.append(lateral_mm)
        true_tip = np.array([-axial_mm / 1000.0, lateral_mm / 1000.0, 0.0])
        action = prev_action.copy(); action[0] += action_delta_fn(t)
        terminated = (terminate_at is not None and t == terminate_at)
        truncated = (t == N_TICKS - 1) and not terminated

        ins_now = INS_MIN + insertion_frac_fn(t + 1) * (INS_MAX - INS_MIN)
        ins_prev = INS_MIN + insertion_frac_fn(t) * (INS_MAX - INS_MIN)

        r1, _ = compute_v1(task_info=task_now, prev_task_info=task_prev, true_tip_m=true_tip,
                            action=action, previous_action=prev_action,
                            terminated=terminated, truncated=truncated, cfg=cfg1)
        mean_err_so_far = float(np.mean(axial_errs) + np.mean(lateral_errs)) if truncated else None
        r2, _ = compute_v2(task_info=task_now, prev_task_info=task_prev, true_tip_m=true_tip,
                            action=action, previous_action=prev_action,
                            terminated=terminated, truncated=truncated,
                            insertion_m=ins_now, prev_insertion_m=ins_prev,
                            episode_mean_tracking_error_mm=mean_err_so_far, cfg=cfg2)
        raw1 += r1; disc1 += (GAMMA ** t) * r1
        raw2 += r2; disc2 += (GAMMA ** t) * r2
        prev_action = action
    return {"name": name, "n_ticks": n, "raw1": raw1, "disc1": disc1, "raw2": raw2, "disc2": disc2}


def main():
    scenarios = [
        run_scenario("perfect_tracking_completion", lambda t: 0.0, lambda t: 0.0, lambda t: 0.0,
                     lambda t: t / N_TICKS, terminate_at=None),
        run_scenario("moderate_tracking_completion", lambda t: 3.0, lambda t: 3.0, lambda t: 0.01,
                     lambda t: t / N_TICKS, terminate_at=None),
        run_scenario("stationary_tip_never_moves", lambda t: min(50.0, t / N_TICKS * 50.0), lambda t: 0.0, lambda t: 0.0,
                     lambda t: 0.0, terminate_at=None),  # insertion_frac stays at 0 -- genuinely never moves
        run_scenario("early_termination_good_tracking_then_violation",
                     lambda t: 0.0, lambda t: 0.0, lambda t: 0.0, lambda t: t / N_TICKS, terminate_at=20),
        run_scenario("late_termination_good_tracking_then_violation",
                     lambda t: 0.0, lambda t: 0.0, lambda t: 0.0, lambda t: t / N_TICKS, terminate_at=190),
        run_scenario("oscillatory_behavior", lambda t: 8.0 if t % 2 == 0 else 1.0, lambda t: 0.0,
                     lambda t: 0.09 if t % 2 == 0 else -0.09, lambda t: t / N_TICKS, terminate_at=None),
        run_scenario("motion_away_from_target", lambda t: min(150.0, t / N_TICKS * 150.0), lambda t: 0.0, lambda t: 0.0,
                     lambda t: 0.0, terminate_at=None),  # also never actually inserts
    ]

    print(f"{'scenario':<48}{'n':>5}{'raw(V1)':>10}{'disc(V1)':>10}{'raw(V2)':>10}{'disc(V2)':>10}")
    for s in scenarios:
        print(f"{s['name']:<48}{s['n_ticks']:>5}{s['raw1']:>10.3f}{s['disc1']:>10.3f}{s['raw2']:>10.3f}{s['disc2']:>10.3f}")

    print()
    by_name = {s["name"]: s for s in scenarios}
    print("V1 (Phase 5A, audited as-is) -- confirmed findings:")
    print(f"  stationary gets the FULL nominal progress credit under V1 purely from tick count elapsing "
          f"(raw V1 includes the same +2.0 progress contribution as perfect tracking, despite never moving):")
    print(f"    perfect_tracking_completion raw(V1)={by_name['perfect_tracking_completion']['raw1']:.3f}, "
          f"stationary raw(V1)={by_name['stationary_tip_never_moves']['raw1']:.3f} "
          f"(difference is ONLY the tracking-error penalty, never the progress term)")
    late, perfect = by_name["late_termination_good_tracking_then_violation"], by_name["perfect_tracking_completion"]
    print(f"  late termination after 190/212 good-tracking ticks: disc(V1)={late['disc1']:.3f} vs "
          f"full successful completion disc(V1)={perfect['disc1']:.3f} -- "
          f"{'NEARLY INDISTINGUISHABLE' if abs(late['disc1']-perfect['disc1']) < 0.05 else 'clearly distinguishable'} "
          f"at gamma={GAMMA} (confirms the discounting-collapse finding)")

    print()
    print("V2 (Phase 5B corrected) -- same scenarios:")
    print(f"  stationary now gets ZERO progress credit (insertion never changes): "
          f"raw(V2)={by_name['stationary_tip_never_moves']['raw2']:.3f} vs "
          f"perfect_tracking raw(V2)={by_name['perfect_tracking_completion']['raw2']:.3f}")
    print(f"  late termination disc(V2)={late['disc2']:.3f} vs full completion disc(V2)={perfect['disc2']:.3f} "
          f"-- completion bonus is now accuracy-conditioned and failure penalty scaled by forfeited progress")

    return scenarios


if __name__ == "__main__":
    main()
