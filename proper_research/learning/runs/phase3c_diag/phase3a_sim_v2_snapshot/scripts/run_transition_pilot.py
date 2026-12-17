"""Bounded transition-recording pilot (2026-12-13 Phase 3A directive,
step 12: "Run a bounded collection pilot to verify the transition-
recording pipeline"). Runs the analytical-MPC baseline policy for a
handful of short episodes and writes complete
(s_k,u_k,r_k,s_{k+1},terminated,truncated) transitions, with reference
preview and a trajectory id, to verify write/read-back round-trips
before any larger collection run (none is attempted this phase).

Run: python -m proper_research.learning.phase3a_sim.scripts.run_transition_pilot
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv
from proper_research.learning.phase3a_sim.reward import ConfigurableReward
from proper_research.learning.phase3a_sim.transitions import TransitionWriter, build_transition, load_transitions

OUT_PATH = Path("proper_research/learning/runs/phase3a_v1/transition_pilot.jsonl")
N_EPISODES = 2
STEPS_PER_EPISODE = 40
TRAJECTORY_ID = "rectangle_10x15mm_skipglobal_basecorrected_2026-11-03"


def main() -> None:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env = FreeSpaceMPCEnv()
    reward_fn = ConfigurableReward(env.reference.path_coordinate_m)
    env.reward_fn = reward_fn
    writer = TransitionWriter(OUT_PATH)

    for ep in range(N_EPISODES):
        with contextlib.redirect_stdout(buf):
            obs = env.reset(seed=ep)
        reward_fn.reset()
        for k in range(STEPS_PER_EPISODE):
            with contextlib.redirect_stdout(buf):
                pred = env.analytical_default_action()
                step = env.step(pred.command)
            t = build_transition(
                trajectory_id=TRAJECTORY_ID, episode_id=ep, tick=k, obs=obs, action=pred.command,
                reward=step.reward, next_obs=step.observation, terminated=step.terminated,
                truncated=step.truncated, info=step.info,
            )
            writer.write(t)
            obs = step.observation
            if step.terminated or step.truncated:
                break
        print(f"[transition_pilot] episode {ep}: wrote {k + 1} transitions")
    writer.close()
    print(f"[transition_pilot] total written: {writer.n_written} -> {OUT_PATH}")

    read_back = load_transitions(OUT_PATH)
    assert len(read_back) == writer.n_written, "read-back count mismatch"
    assert all("z_meas" in r and "reward" in r and "reference_preview_positions_m" in r for r in read_back)
    assert len({r["trajectory_id"] for r in read_back}) == 1
    assert len({r["episode_id"] for r in read_back}) == N_EPISODES
    print(f"[transition_pilot] read-back verification PASS ({len(read_back)} transitions)")


if __name__ == "__main__":
    main()
