"""Read-only check: print the RAW detected marker pixel positions and which
one got labeled base vs tip, compared against the saved base_px reference
click -- directly tests the "base/tip marker swap" hypothesis on a 2-marker
rig. No robot motion.
"""
import sys
sys.path.insert(0, "/home/jack/Proper-Research")
import json
import time

import cv2
import numpy as np

from proper_research.hardware.online.stage_a_common import raised_state_stream_config_factory
from proper_research.hardware.online.state_stream import StateStreamConfig, NewFrameTipMapper

PatchedStateStreamConfig = raised_state_stream_config_factory(StateStreamConfig)
scfg = PatchedStateStreamConfig()
mapper = NewFrameTipMapper(scfg)

manual = json.load(open("/home/jack/Proper-Research/manual_vessel_boundaries.json"))
saved_base_px = manual["base_px"]
print(f"[ref] saved base_px (clicked reference) = {saved_base_px}")
print(f"[cfg] pivot_hint_px = {tuple(scfg.pivot_hint_px)}")

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
cap.set(cv2.CAP_PROP_GAIN, 0.0)
cap.set(cv2.CAP_PROP_EXPOSURE, scfg.exposure if hasattr(scfg, "exposure") else 23.0)
for _ in range(10):
    cap.read()  # warmup

ok, frame = cap.read()
if not ok or frame is None:
    print("[FAIL] could not grab a frame")
    sys.exit(1)

try:
    tip_px, tan_px, base_px = mapper._tip_and_tangent_start_px(frame)
    print(f"\n[detected] base_px (labeled 'base')  = {base_px.tolist()}")
    print(f"[detected] tip_px  (labeled 'tip')   = {tip_px.tolist()}")
    print(f"[detected] tangent_start_px          = {tan_px.tolist()} (== tip_px if 2-marker rig)")
    dist_base_to_saved = float(np.linalg.norm(np.asarray(base_px) - np.asarray(saved_base_px)))
    dist_tip_to_saved = float(np.linalg.norm(np.asarray(tip_px) - np.asarray(saved_base_px)))
    print(f"\n[check] |detected base_px - saved base_px| = {dist_base_to_saved:.1f}px")
    print(f"[check] |detected tip_px  - saved base_px| = {dist_tip_to_saved:.1f}px")
    if dist_tip_to_saved < dist_base_to_saved:
        print("\n*** SWAP DETECTED: the marker labeled 'tip' is actually sitting where the "
              "saved base reference point is -- base/tip are swapped. ***")
    else:
        print("\n[ok] the marker labeled 'base' is the one closer to the saved base reference "
              "point -- no swap at the labeling stage.")
except Exception as exc:
    print(f"[FAIL] detection raised: {exc!r}")
finally:
    cap.release()
