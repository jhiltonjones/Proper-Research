"""One-off wrapper: RESET the beam's base-frame calibration (base_px,
+X reference direction) after the physical beam base has moved in the
camera frame.

This OVERWRITES manual_vessel_boundaries.json -- the single shared
calibration file that BOTH the live tip-tracking system
(state_stream.py's NewFrameTipMapper) AND every vessel digitization
(detect_blue.draw_vessel_lumen_for_planner, which only READS it) depend
on. Unlike the vessel-lumen wrapper (digitize_new_vessel.py), this one is
*meant* to overwrite the default file -- there is only one beam, so there
is only one current beam-frame calibration.

The save gate requires ALL of: a base click, an axis/ref click, AND at
least 2 left + 2 right boundary points (or >=2 centreline points in mode
'm'/'1') -- base+axis alone will be rejected with a [WARN], same as any
other incomplete geometry. Trace the vessel's walls/centreline before
pressing s.

Usage: edit IMAGE_FILENAME below if needed, then run from
/home/jack/Proper-Research:
    python3 /path/to/this/reset_beam_base_calibration.py

Controls once the window opens:
    b  -> base mode, then click the CURRENT beam base in the photo
    a  -> axis/ref mode, then click a point BEHIND the base, AWAY from
          the vessel/insertion direction (the on-screen hint says this
          explicitly -- do not click toward the vessel)
    l/r/m -> trace the vessel's left/right walls or centreline (REQUIRED
          before s will succeed -- at least 2 points each for l/r, or
          >=2 for m)
    z/c -> undo / clear the current mode's points
    s  -> save: preview appears, press y to accept, n to keep editing
    q  -> quit without saving (nothing is written)

IMPORTANT follow-up: after resetting this, any vessel lumen file digitized
under the OLD (stale) calibration is now also stale relative to the
corrected frame -- re-run digitize_new_vessel.py (pointed at a fresh
photo) afterward to get a consistent vessel lumen.
"""
import os
import sys
sys.path.insert(0, "/home/jack/Proper-Research")
from proper_research.vision.detect_blue import draw_manual_vessel_boundaries_with_origin_and_axis

IMAGE_FILENAME = "focused_image.jpg"  # <-- change to a fresh photo if you re-capture one
SAVE_PATH = "/home/jack/Proper-Research/manual_vessel_boundaries.json"

mtime_before = os.path.getmtime(SAVE_PATH) if os.path.exists(SAVE_PATH) else None

result = draw_manual_vessel_boundaries_with_origin_and_axis(
    image_filename=IMAGE_FILENAME,
    blue_roi_path="blue_roi_box.json",  # optional; fine if this file doesn't exist
)

mtime_after = os.path.getmtime(SAVE_PATH) if os.path.exists(SAVE_PATH) else None

if result is None or mtime_after is None or mtime_after == mtime_before:
    print("[NOT SAVED] The file was not updated -- you likely quit (q) before a "
          "successful save, or the save was rejected (check for a [WARN] above). "
          "Re-run and make sure to: click base (b), click axis ref (a), trace "
          "the vessel (l/r or m) with enough points, THEN press s and y.")
else:
    print(f"[done] beam base-frame calibration reset and saved to {SAVE_PATH}")
