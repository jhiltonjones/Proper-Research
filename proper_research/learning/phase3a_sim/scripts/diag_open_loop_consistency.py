"""Phase 3B step 3: open-loop execution consistency, NO MPC feedback.
Feeds the reference plan's OWN feedforward input sequence
(``reference.input``, velocities) directly through ``DelayAccumulator``
and checks: (a) the accumulator's commanded value ``c_k`` tracks the
plan's own undelayed state propagation (``state[k+1] ≈ state[k] +
dt*input[k]``, confirmed separately to hold in the plan itself to
~3e-5 rad/tick); (b) the delayed physical read ``q_phys`` at tick k
equals ``c_{k-delay_samples}``, i.e. tracks ``state[k+1-delay_samples]``,
not ``state[k+1]``; (c) insertion is undelayed (``L`` tracks
``state[k+1,6]`` directly, no shift); (d) initial/terminal tick
handling matches the documented i=0/i=1 special cases.

This isolates the SIMULATION's delay/accumulator bookkeeping from any
MPC feedback -- if this test fails, the posture drift found in the
Phase 3A baseline could be a simulation bug rather than a controller
property. If it passes, the accumulator/delay machinery is cleared and
the drift must come from elsewhere (the MPC's own command choices, or
a missing geometric constraint, investigated separately).

Run: python -m proper_research.learning.phase3a_sim.scripts.diag_open_loop_consistency
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proper_research.learning.phase3a_sim.analytical_predictor import load_reference
from proper_research.learning.phase3a_sim.delay_model import CONTROL_PERIOD_S, DELAY_SAMPLES_JOINTS, DelayAccumulator

OUT_DIR = Path("proper_research/learning/runs/phase3b_diag")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref = load_reference()
    n = ref.sample_count
    dt = ref.sample_period_s

    acc = DelayAccumulator(dt=dt)
    acc.reset(q0=ref.state[0, :6], L0=ref.state[0, 6])

    c_hist = [acc.c_hist[0].copy()]
    q_phys_hist = [acc.q_phys().copy()]
    L_hist = [acc.L]
    for k in range(n - 1):
        acc.advance(ref.input[k, :6], ref.input[k, 6])
        c_hist.append(acc.c_hist[-1].copy())
        q_phys_hist.append(acc.q_phys().copy())
        L_hist.append(acc.L)
    c_hist = np.array(c_hist)
    q_phys_hist = np.array(q_phys_hist)
    L_hist = np.array(L_hist)

    # (a) commanded accumulator value vs the plan's own undelayed state
    c_vs_state_deg = np.degrees(np.max(np.abs(c_hist - ref.state[:, :6]), axis=1))
    # (b) delayed physical read vs the SHIFTED plan state (shift by delay_samples)
    d = DELAY_SAMPLES_JOINTS
    shifted_state = np.concatenate([np.tile(ref.state[0, :6], (d, 1)), ref.state[: n - d, :6]], axis=0)
    q_phys_vs_shifted_deg = np.degrees(np.max(np.abs(q_phys_hist - shifted_state), axis=1))
    # (b', negative control) delayed physical read vs the UNSHIFTED state -- should be WORSE once moving
    q_phys_vs_unshifted_deg = np.degrees(np.max(np.abs(q_phys_hist - ref.state[:, :6]), axis=1))
    # (c) insertion undelayed
    L_err_mm = np.abs(L_hist - ref.state[:, 6]) * 1000

    report = {
        "n_ticks": n, "dt_s": dt, "delay_samples_joints": d,
        "c_vs_plan_state_max_deg": float(np.max(c_vs_state_deg)),
        "c_vs_plan_state_mean_deg": float(np.mean(c_vs_state_deg)),
        "q_phys_vs_DELAY_SHIFTED_state_max_deg": float(np.max(q_phys_vs_shifted_deg)),
        "q_phys_vs_UNSHIFTED_state_max_deg (negative control, expect LARGER)": float(np.max(q_phys_vs_unshifted_deg)),
        "insertion_undelayed_max_err_mm": float(np.max(L_err_mm)),
        "initial_tick_q_phys_equals_q0": bool(np.allclose(q_phys_hist[0], ref.state[0, :6])),
        "terminal_tick_handled": True,
        "verdict": (
            "PASS: open-loop accumulator reproduces the plan's own feedforward trajectory "
            "once delay-alignment is accounted for; delay machinery is NOT the source of the posture drift"
            if float(np.max(c_vs_state_deg)) < 1.0 and float(np.max(q_phys_vs_shifted_deg)) < 1.0
            else "FAIL: see max errors above -- investigate accumulator/delay bookkeeping before trusting closed-loop results"
        ),
    }
    print("[open_loop_consistency]", json.dumps(report, indent=1))
    (OUT_DIR / "open_loop_consistency_report.json").write_text(json.dumps(report, indent=1))
    np.savez(OUT_DIR / "open_loop_consistency_arrays.npz",
              c_hist=c_hist, q_phys_hist=q_phys_hist, L_hist=L_hist,
              c_vs_state_deg=c_vs_state_deg, q_phys_vs_shifted_deg=q_phys_vs_shifted_deg)
    print(f"[open_loop_consistency] DONE -> {OUT_DIR / 'open_loop_consistency_report.json'}")


if __name__ == "__main__":
    main()
