"""Refit measure_l0.py's _AFFINE_CORRECTION_A/B after a camera move.

Follows the exact methodology already documented in measure_l0.py's own
history comments: 3-4 independently ruler/caliper-measured insertion
lengths (NOT chained from an earlier point -- reset/reposition the beam
fresh for each one), each confirmed stable across 3 independent short
camera sessions a few seconds apart (checking session-to-session std for
noise before accepting a point), OLS fit on 3 of the points, 1 held out
to check the fit predicts it within ~1-2mm.

Usage
-----
1. Edit TRUE_MM below to your own ruler-measured ground-truth lengths
   (set the beam to each one physically, measure it with a ruler/calipers,
   write the number down -- do this for all points BEFORE running this
   script, so you're not trying to hold the beam still while also typing).
2. Run:
       python3 refit_insertion_affine_correction.py
   For each TRUE_MM value in order, it collects 3 independent camera
   sessions (n=10 raw readings each, ~2s apart) and reports their mean +
   std. Confirm the beam is physically at that TRUE_MM value and press
   Enter when prompted for each session.
3. At the end it fits a, b on the first len(TRUE_MM)-1 points and reports
   the held-out residual on the last one. If the held-out residual is
   within ~1-2mm, update measure_l0.py's _AFFINE_CORRECTION_A/B with the
   printed values (and copy to the canonical checkout if run from a
   worktree). If not, something else (base_px click, scale calibration)
   likely still needs attention before this refit is trustworthy.
"""
import time

import numpy as np

from proper_research.hardware.online.advancer_excitation.measure_l0 import (
    build_measurement_camera,
    PIVOT_XYZ,
)
from proper_research.hardware.online.messages import now_monotonic

# <-- EDIT THIS: your own ruler/caliper-measured ground-truth lengths (mm),
# in the order you will physically set them. Use 3-4 points spanning your
# real working insertion range.
TRUE_MM = [25.0, 35.0, 45.0, 30.0]  # last one is held out for validation


def raw_mm_readings(camera, mapper, n=10, timeout_s=20.0):
    vals = []
    deadline = now_monotonic() + timeout_s
    last_seq = -1
    while len(vals) < n and now_monotonic() < deadline:
        est, seq = camera.state_slot.peek()
        if est is not None and seq != last_seq:
            last_seq = seq
            tip = np.asarray(est.tip_position_m, dtype=float)
            vals.append(float(np.linalg.norm(tip - PIVOT_XYZ)) * 1e3)
        time.sleep(0.01)
    if not vals:
        raise RuntimeError("no tip detections -- check beam/camera visibility")
    return np.array(vals)


def main():
    camera, mapper = build_measurement_camera()
    camera.start()
    raw_means = []
    try:
        for true_mm in TRUE_MM:
            input(f"\nSet the beam to TRUE insertion = {true_mm}mm (ruler-measured), "
                  f"then press Enter...")
            session_means = []
            for session in range(3):
                vals = raw_mm_readings(camera, mapper, n=10)
                session_means.append(vals.mean())
                print(f"  session {session+1}: mean={vals.mean():.3f}mm std={vals.std():.3f}mm "
                      f"(n={vals.size})")
                if session < 2:
                    time.sleep(2.0)
            session_means = np.array(session_means)
            print(f"  -> across 3 sessions: mean={session_means.mean():.3f}mm "
                  f"std={session_means.std():.3f}mm")
            raw_means.append(float(session_means.mean()))
    finally:
        camera.stop()

    raw_means = np.array(raw_means)
    true_vals = np.array(TRUE_MM)

    fit_raw, fit_true = raw_means[:-1], true_vals[:-1]
    held_raw, held_true = raw_means[-1], true_vals[-1]

    A = np.vstack([fit_raw, np.ones_like(fit_raw)]).T
    (a, b), *_ = np.linalg.lstsq(A, fit_true, rcond=None)

    print("\n=== FIT RESULT ===")
    print(f"a = {a:.6f}, b = {b:.6f}")
    print("In-sample residuals (true - predicted):")
    for raw, true in zip(fit_raw, fit_true):
        pred = a * raw + b
        print(f"  (raw={raw:.3f}, true={true:.1f}) -> predicted={pred:.2f}mm, residual={true-pred:+.2f}mm")

    held_pred = a * held_raw + b
    held_residual = held_true - held_pred
    print(f"\nHeld-out check: (raw={held_raw:.3f}, true={held_true:.1f}) -> "
          f"predicted={held_pred:.2f}mm, residual={held_residual:+.2f}mm")
    verdict = "WITHIN 1-2mm tolerance -- trust this fit" if abs(held_residual) <= 2.0 else \
              "OUTSIDE 1-2mm tolerance -- do not trust this fit yet, investigate further"
    print(f"Verdict: {verdict}")
    print(f"\nIf acceptable, update measure_l0.py:")
    print(f"  _AFFINE_CORRECTION_A = {a:.6f}")
    print(f"  _AFFINE_CORRECTION_B = {b:.6f}")


if __name__ == "__main__":
    main()
