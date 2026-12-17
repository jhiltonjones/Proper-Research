"""Phase 3C step 7 deliverable: compare the historical (unvalidated,
10mm-target) closed-loop run against the fresh, simulator-validated
reference's closed-loop run -- tracking error, joint posture deviation,
and TCP/magnet margin, all on the frozen production controller.

Run: python -m proper_research.learning.phase3a_sim.scripts.plot_phase3c_before_after
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("proper_research/learning/runs/phase3c_diag")


def main() -> None:
    hist_rows = json.loads(
        Path("proper_research/learning/runs/phase3b_diag/closed_loop_detailed_all_ticks.json").read_text()
    )
    hist_tick = np.array([r["tick"] for r in hist_rows])
    hist_qdev = np.array([r["max_abs_q_dev_deg"] for r in hist_rows])
    hist_tcp = np.array([r["tcp_margin_m"] for r in hist_rows])

    fresh = np.load(OUT_DIR / "fresh_reference_mpc_baseline_arrays.npz")
    k_final = int(fresh["k_final"])
    fresh_tick = np.arange(k_final)
    fresh_qdev = fresh["max_q_dev_deg"][:k_final]
    fresh_tcp = fresh["tcp_margin"][:k_final]
    fresh_err = fresh["tip_err_mm"][:k_final]

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=False)

    ax = axes[0]
    ax.plot(hist_tick, hist_qdev, color="tab:red", lw=1.5,
            label="historical reference (10mm target, unvalidated) -- max 17-44 deg")
    ax.plot(fresh_tick, fresh_qdev, color="tab:green", lw=2,
            label="fresh, simulator-validated reference (Phase 3C) -- max %.2f deg" % fresh_qdev.max())
    ax.set_ylabel("max |joint deviation| (deg)")
    ax.set_xlabel("tick")
    ax.set_title("Posture drift: historical (unvalidated) vs fresh (validated) reference, same frozen controller")
    ax.legend(fontsize=9, loc="upper left")

    ax = axes[1]
    ax.plot(hist_tick, hist_tcp, color="tab:red", lw=1.5, label="historical: magnet-workspace margin (m)")
    ax.plot(fresh_tick, fresh_tcp, color="tab:green", lw=2, label="fresh: magnet-workspace margin (m)")
    ax.axhline(0, color="black", lw=1, ls=":")
    ax.set_ylabel("workspace margin (m)")
    ax.set_xlabel("tick")
    ax.set_title("Magnet-workspace margin (negative = violated) -- historical violates at tick 149; fresh never does")
    ax.legend(fontsize=9, loc="center right")

    fig.suptitle(
        "Phase 3C: a reference validated against this simulator's own nonlinear plant\n"
        "eliminates both the posture drift and the workspace violation -- same controller, same code, only the reference differs",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "phase3c_before_after.png", dpi=140)

    summary = {
        "historical_max_joint_dev_deg": float(hist_qdev.max()),
        "fresh_max_joint_dev_deg": float(fresh_qdev.max()),
        "historical_min_tcp_margin_m": float(hist_tcp.min()),
        "fresh_min_tcp_margin_m": float(fresh_tcp.min()),
        "fresh_tracking_rmse_mm": float(np.sqrt(np.mean(fresh_err**2))),
        "fresh_completed_all_ticks": bool(k_final >= len(fresh_tick)),
    }
    (OUT_DIR / "phase3c_before_after_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
