"""Phase 3B step 8: re-run of the UNMODIFIED production-MPC baseline
(same controller, same config, same reference, same plant -- nothing
about the production controller or physical setup changed) against the
CORRECTED simulation environment (Phase 3B step 7's termination fix).
Writes to runs/phase3b_diag/ so the original Phase 3A artifacts remain
untouched (step 1).

Run: python -m proper_research.learning.phase3a_sim.scripts.run_mpc_baseline_v2_phase3b
"""
from __future__ import annotations

from pathlib import Path

from proper_research.learning.phase3a_sim.scripts import run_mpc_baseline

run_mpc_baseline.OUT_DIR = Path("proper_research/learning/runs/phase3b_diag")

if __name__ == "__main__":
    run_mpc_baseline.main()
