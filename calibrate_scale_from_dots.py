"""Click a row of evenly-spaced calibration dots (marked at a known spacing,
e.g. every 10mm) in a single camera frame, and fit a pixel-to-mm scale.

Unlike the current calibration_points.json (a single two-point pair measured
near the beam base), this uses many points spanning the full working range,
and -- critically -- reports the mm-per-pixel scale for EACH consecutive
segment as well as the global best fit. If the per-segment scale drifts
(grows/shrinks) as you move along the row, that is direct evidence of
uncorrected lens distortion / a bad linear extrapolation far from the base,
which is one of the three suspected contributors to the predicted-vs-measured
tip error investigated this session.

Usage
-----
    python3 calibrate_scale_from_dots.py --spacing-mm 10.0

Click the dots IN ORDER (nearest-to-base first) with the LEFT mouse button.
Right-click removes the last point. Press ENTER (or close the window) when
done. Needs at least 2 points; more points (and a longer total span) give a
much better read on whether the scale is really constant.
"""
import sys
sys.path.insert(0, "/home/jack/Proper-Research")
import argparse
import json
import time

import numpy as np
import cv2
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--spacing-mm", type=float, required=True,
               help="known, constant spacing between consecutive dots (mm).")
p.add_argument("--cam-index", type=int, default=0)
p.add_argument("--out-json", type=str,
               default="/home/jack/Proper-Research/calibration_points_dots.json")
args = p.parse_args()

cap = cv2.VideoCapture(args.cam_index)
if not cap.isOpened():
    print(f"[FAIL] could not open camera index {args.cam_index}")
    sys.exit(1)

# warm up / flush a few frames so we don't grab a stale/black buffered frame
frame = None
for _ in range(10):
    ok, frame = cap.read()
    time.sleep(0.05)
if not ok or frame is None:
    print("[FAIL] could not grab a frame")
    cap.release()
    sys.exit(1)
cap.release()

frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

fig, ax = plt.subplots(figsize=(12, 9))
ax.imshow(frame_rgb)
ax.set_title(f"Click the dots in order (nearest-base first), spacing={args.spacing_mm}mm.\n"
             "Left-click = add point, right-click = undo last, Enter/close window = finish.")
plt.tight_layout()

print("Click the calibration dots now, in order...")
pts_px = plt.ginput(n=-1, timeout=0, show_clicks=True)
plt.close(fig)

if len(pts_px) < 2:
    print(f"[FAIL] need at least 2 points, got {len(pts_px)}")
    sys.exit(1)

pts_px = np.asarray(pts_px, dtype=float)
n = len(pts_px)
print(f"\n[clicked] {n} points:")
for i, (x, y) in enumerate(pts_px):
    print(f"  dot {i}: ({x:.2f}, {y:.2f})")

# cumulative pixel distance from the first clicked point (assumed to be the
# nearest-base reference / origin of this row)
seg_dist_px = np.linalg.norm(np.diff(pts_px, axis=0), axis=1)
cum_dist_px = np.concatenate([[0.0], np.cumsum(seg_dist_px)])
expected_mm = np.arange(n) * args.spacing_mm

print(f"\n{'dot':>4} {'cum_px':>10} {'expected_mm':>12} {'local_px/seg':>13} {'local_mm_per_px':>16}")
for i in range(n):
    local = f"{seg_dist_px[i-1]:.2f}" if i > 0 else "--"
    local_scale = f"{args.spacing_mm/seg_dist_px[i-1]:.6f}" if i > 0 else "--"
    print(f"{i:>4} {cum_dist_px[i]:>10.2f} {expected_mm[i]:>12.1f} {local:>13} {local_scale:>16}")

# global best-fit scale: least-squares fit of cum_dist_px vs expected_mm
# (forces the fit through the origin, matching the "first dot = 0mm" convention)
A = cum_dist_px.reshape(-1, 1)
global_mm_per_px, residuals, _, _ = np.linalg.lstsq(A, expected_mm, rcond=None)
global_mm_per_px = float(global_mm_per_px[0])

fitted_mm = cum_dist_px * global_mm_per_px
fit_error_mm = fitted_mm - expected_mm

print(f"\n[global fit] mm_per_pixel = {global_mm_per_px:.6f}  "
      f"(1/scale = {1.0/global_mm_per_px:.4f} px/mm)")
print(f"[global fit] per-dot residual (fitted-expected) mm: {np.round(fit_error_mm, 3).tolist()}")
print(f"[global fit] max |residual| = {np.max(np.abs(fit_error_mm)):.3f}mm, "
      f"RMS residual = {np.sqrt(np.mean(fit_error_mm**2)):.3f}mm")

local_scales = args.spacing_mm / seg_dist_px
print(f"\n[local segment scales, mm/px] min={local_scales.min():.6f}  max={local_scales.max():.6f}  "
      f"spread={100*(local_scales.max()-local_scales.min())/local_scales.mean():.2f}% of mean")
if local_scales.max() / local_scales.min() > 1.05:
    print("[DIAGNOSTIC] local scale varies by >5% across the row -- this is "
          "consistent with uncorrected lens distortion / a bad linear "
          "extrapolation far from the base, not just random click noise.")
else:
    print("[DIAGNOSTIC] local scale is consistent (<5% spread) across the row -- "
          "a single linear scale looks adequate over this range.")

out = {
    "points_px": pts_px.tolist(),
    "spacing_mm": args.spacing_mm,
    "cum_dist_px": cum_dist_px.tolist(),
    "expected_mm": expected_mm.tolist(),
    "local_mm_per_px": local_scales.tolist(),
    "global_mm_per_px": global_mm_per_px,
    "fit_residual_mm": fit_error_mm.tolist(),
}
with open(args.out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\n[saved] {args.out_json}")
