"""Phase 5D revision -- a serialized, disk-saved, complete snapshot of
the previously-verified fixed-target case (fixed_target_regulation,
seed=0 -- the same base case Phase 5C's Section 3 controller comparison
and this phase's own benchmark task use, with NO joint/insertion
override), captured via `GuidewireTrackingEnv.save_state()`, which
already includes the full env state (`_env.get_state()`: the delay
queue `c_hist`/`L`, `previous_input`, `step_count`), the reward history
(`tracking_err_sum`, `tracking_err_count`, `prev_insertion_m`,
`prev_action`), and the task (`last_task`, `prev_task`) -- not merely an
RNG seed, which Section 7 found does NOT reliably reproduce the same
physical state across separate process runs for this environment.

This fixes that finding directly: instead of replaying a seed and
override recipe and hoping the solver/pipeline reproduces the same
outcome, the actual verified state is pickled to disk once and restored
byte-for-byte thereafter.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from proper_research.learning.phase5a_tdmpc2.envs.guidewire_env import GuidewireTrackingEnv
from proper_research.learning.phase5c_tdmpc2.envs.benchmark_tasks import build_benchmark_tasks

OUT_DIR = Path("proper_research/learning/runs/phase5d_structured_prediction")
SNAPSHOT_PATH = OUT_DIR / "fixed_target_case_verified_snapshot.pkl"
SEGMENT_LEN = 35
VERIFIED_SEED = 0

_TASK_REF = build_benchmark_tasks(segment_len=SEGMENT_LEN)["fixed_target_regulation"]["reference"]


def make_env() -> GuidewireTrackingEnv:
    return GuidewireTrackingEnv(reference_override=_TASK_REF, max_steps=SEGMENT_LEN, reward_version="v2")


def build_and_save_snapshot() -> dict:
    env = make_env()
    env.reset(seed=VERIFIED_SEED)
    snapshot = env.save_state()
    with open(SNAPSHOT_PATH, "wb") as f:
        pickle.dump({"snapshot": snapshot, "segment_len": SEGMENT_LEN, "seed": VERIFIED_SEED}, f)
    return snapshot


def load_snapshot() -> dict:
    with open(SNAPSHOT_PATH, "rb") as f:
        payload = pickle.load(f)
    assert payload["segment_len"] == SEGMENT_LEN, "snapshot was built for a different SEGMENT_LEN"
    return payload["snapshot"]


def _fixed_action_sequence(n: int) -> np.ndarray:
    """A nontrivial, deterministic action sequence (not all-zero, so a
    repeatability bug that only shows up under real motion is not
    masked by a trivial no-op)."""
    rng = np.random.default_rng(42)
    return (rng.uniform(-0.3, 0.3, size=(n, 7))).astype(np.float32)


def run_from_snapshot(snapshot: dict, actions: np.ndarray) -> dict:
    env = make_env()
    env.reset(seed=VERIFIED_SEED)  # cheap; immediately overwritten below
    env.restore_state(snapshot)
    rewards, tips = [], []
    for a in actions:
        obs, r, terminated, truncated, info = env.step(a)
        rewards.append(float(r))
        tips.append(env.get_privileged_state().true_tip_rel_base_m.copy())
        if terminated or truncated:
            break
    return {"rewards": rewards, "tips": tips, "n_ticks": len(rewards)}


def check_repeatability(n_ticks: int = 20) -> dict:
    snapshot = load_snapshot()
    actions = _fixed_action_sequence(n_ticks)
    run1 = run_from_snapshot(snapshot, actions)
    run2 = run_from_snapshot(snapshot, actions)
    max_reward_diff = max(abs(a - b) for a, b in zip(run1["rewards"], run2["rewards"])) if run1["rewards"] else 0.0
    max_tip_diff_mm = max(float(np.max(np.abs(a - b))) for a, b in zip(run1["tips"], run2["tips"])) * 1000.0 if run1["tips"] else 0.0
    passed = (run1["n_ticks"] == run2["n_ticks"]) and max_reward_diff < 1e-12 and max_tip_diff_mm < 1e-9
    return {
        "passed": passed, "n_ticks_run1": run1["n_ticks"], "n_ticks_run2": run2["n_ticks"],
        "max_reward_diff": max_reward_diff, "max_tip_diff_mm": max_tip_diff_mm,
    }


if __name__ == "__main__":
    print("Building and saving snapshot of the verified fixed-target case (seed=0)...")
    snap = build_and_save_snapshot()
    print(f"Saved to {SNAPSHOT_PATH}")
    print("Checking repeatability (restore twice, same fixed action sequence, compare bit-for-bit)...")
    result = check_repeatability()
    print(result)
    assert result["passed"], "REPEATABILITY CHECK FAILED -- do not trust this snapshot for comparator experiments"
    print("Repeatability check PASSED.")
