#!/usr/bin/env python3
"""Move the robot's 6 joints AND the advancer's insertion to a plan's own
state[0], so a real run starts as close as possible to the plan's first
sample (minimizing the tick-0 tracking-error transient that comes from
starting from wherever a previous run left the hardware).

Reuses the existing, already-safety-checked building blocks rather than
re-implementing motion:
  - joints: common.load_plan_initial_state() + common.reset_to_plan_initial()
    (moveJ, with a post-move tolerance check that raises if it doesn't land)
  - insertion: advancer_excitation.reset_insertion.reset_insertion()
    (vision-closed-loop advancer correction, iterated to tolerance)

Usage
-----
    python -m proper_research.hardware.online.rectangle_stage_a.reset_to_plan_start \\
        --plan-dir plans/flower_stalk10mm_3leaves10mm_smooth3mm_L046mm_trunc_start50mm_2026-12-04/time_parameterized_configuration_path \\
        --live

Without --live, prints the plan's target joints/insertion and exits --
no hardware is touched.
"""
from __future__ import annotations

import argparse

from proper_research.hardware.online.rectangle_stage_a import common
from proper_research.hardware.online.advancer_excitation.reset_insertion import reset_insertion


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-dir", required=True)
    p.add_argument("--live", action="store_true",
                    help="actually move the robot/advancer. Without this, only prints "
                         "the plan's target joints/insertion and exits.")
    p.add_argument("--advancer-port", default="/dev/ttyACM0")
    p.add_argument("--joint-tol-rad", type=float, default=0.005)
    p.add_argument("--joint-speed", type=float, default=0.2)
    p.add_argument("--joint-acceleration", type=float, default=0.2)
    p.add_argument("--insertion-tolerance-mm", type=float, default=0.3)
    p.add_argument("--insertion-rate-mm-s", type=float, default=1.5)
    p.add_argument("--insertion-max-iters", type=int, default=5)
    p.add_argument("--skip-joints", action="store_true", help="only reset insertion")
    p.add_argument("--skip-insertion", action="store_true", help="only reset joints")
    args = p.parse_args()

    q0, l0_m = common.load_plan_initial_state(args.plan_dir)
    l0_mm = l0_m * 1000.0
    print(f"[reset_to_plan_start] plan={args.plan_dir}")
    print(f"[reset_to_plan_start] target joints (rad): {q0.tolist()}")
    print(f"[reset_to_plan_start] target insertion: {l0_mm:.3f}mm")

    if not args.live:
        print("[reset_to_plan_start] --live not passed; dry run only, nothing moved.")
        return

    if not args.skip_joints:
        print("[reset_to_plan_start] moving joints to plan's state[0]...")
        common.reset_to_plan_initial(
            q0, tol=args.joint_tol_rad, speed=args.joint_speed,
            acceleration=args.joint_acceleration,
        )
    else:
        print("[reset_to_plan_start] --skip-joints: leaving joints untouched")

    if not args.skip_insertion:
        print("[reset_to_plan_start] resetting insertion to plan's state[0]...")
        final_mm = reset_insertion(
            l0_mm, live=True, advancer_port=args.advancer_port,
            rate_mm_s=args.insertion_rate_mm_s,
            tolerance_mm=args.insertion_tolerance_mm,
            max_iters=args.insertion_max_iters,
        )
        print(f"[reset_to_plan_start] insertion settled at {final_mm:.3f}mm "
              f"(target {l0_mm:.3f}mm)")
    else:
        print("[reset_to_plan_start] --skip-insertion: leaving insertion untouched")

    print("[reset_to_plan_start] done -- robot should now be at (or very near) "
          "the plan's own state[0]. Start the real run next.")


if __name__ == "__main__":
    main()
