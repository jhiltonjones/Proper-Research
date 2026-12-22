"""Vessel-rig-correct replacement for `python -m proper_research.vision.
insertion_check`.

That script was CONVERTED to a RECTANGLE-rig tool on 2026-11-17 (see its own
docstring) -- it now measures insertion against the plain, unraised pivot
(proper_research.hardware.online.advancer_excitation.measure_l0.
build_measurement_camera), which is wrong for the vessel rig by the ~30mm Z
offset between the two rigs' physical beam-base pivots. For vessel-rig work,
the file's own docstring names the correct replacement:
checkpoint_beam_shape_campaign.measure_current_insertion_mm with
_build_raised_camera_mapper -- this script just wires that up directly.

Usage: python3 vessel_insertion_check.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/jack/Proper-Research")
from proper_research.hardware.online.vessel_stage_a.checkpoint_beam_shape_campaign import (
    _build_raised_camera_mapper,
    measure_current_insertion_mm,
)

out_dir = Path("/home/jack/.claude/jobs/043c0b8b/tmp/vessel_insertion_check")
out_dir.mkdir(parents=True, exist_ok=True)

camera, mapper, scfg = _build_raised_camera_mapper(out_dir)
camera.start()
time.sleep(1.0)
try:
    insertion_mm = measure_current_insertion_mm(camera, scfg, n=10, timeout_s=20.0)
    print("live insertion (mm), vessel-rig raised pivot:", insertion_mm)
finally:
    camera.stop()
