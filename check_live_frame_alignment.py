"""Read-only frame-flip check using the SAME 2-marker tip-tracking pipeline
the vessel MPC controller already uses successfully (NewFrameTipMapper,
marker_min_count=2, the permanent post-2026-09-29 rig config) -- no robot
motion.

Grabs live camera estimates via CameraSource (frame_processor=mapper, the
exact pattern close_loop_path_follow.py uses), reads the robot's CURRENT
real joints, computes where the offline beam model (both contact and
no-contact) predicts the tip SHOULD be at that exact joint state (assuming
the plan's L0=25mm), and prints the camera-measured tip next to both model
predictions. If this is a frame flip, the measured-vs-model residual will
point in a specific, interpretable direction (e.g. mirrored in X) rather
than being generic noise.

Usage
-----
    PYTHONPATH=/home/jack/Proper-Research python3 \\
        /path/to/this/check_live_frame_alignment.py
"""
import sys
sys.path.insert(0, "/home/jack/Proper-Research")
import time

import numpy as np

from proper_research.hardware.online.stage_a_common import raised_state_stream_config_factory
from proper_research.hardware.online.state_stream import StateStreamConfig, NewFrameTipMapper
from proper_research.hardware.online.camera_source import CameraSource, CameraConfig
from proper_research.hardware.online.vessel_stage_a.common import ROBOT_IP
from proper_research.hardware.ur_rtde_robot import URRTDERobot
from proper_research.hardware.online.vessel_stage_a.run_mpc_delay_aware_vessel import (
    _recalibrated_make_initial_poses,
)
from proper_research.planning.vessel_context import build_vessel_planning_context

LUMEN_FILE = "/home/jack/Proper-Research/vessel_lumen_robot_frame_NEW3_2026-11-25.json"

PatchedStateStreamConfig = raised_state_stream_config_factory(StateStreamConfig)
scfg = PatchedStateStreamConfig()
print(f"[cfg] marker_min_count={scfg.marker_min_count} marker_max_count={scfg.marker_max_count} "
      f"T_robot_beam_pose6={scfg.T_robot_beam_pose6} "
      f"saved_axis_signs_for_positive_beam_xy={scfg.saved_axis_signs_for_positive_beam_xy}")

mapper = NewFrameTipMapper(scfg)

camera = CameraConfig(
    roi_polygon_path=scfg.roi_polygon_path,
    manual_boundary_path=scfg.manual_boundary_path,
    pivot_hint=tuple(scfg.pivot_hint_px),
)
cam = CameraSource(
    camera,
    pivot_point_pose6=np.asarray(scfg.T_robot_beam_pose6, dtype=float),
    frame_processor=mapper,
)
cam.start()

robot = URRTDERobot(ROBOT_IP, frequency=125.0)
robot.connect()
try:
    q_real = np.asarray(robot.get_joints(), dtype=float)
finally:
    robot.close()
print(f"[robot] current real joints (rad): {q_real.tolist()}")

estimate = None
for _ in range(100):
    est, age = cam.latest(max_age_s=5.0)
    if est is not None:
        estimate = est
        break
    time.sleep(0.1)

if estimate is None:
    print(f"[FAIL] no valid detection -- mapper.last_error={mapper.last_error!r} "
          f"mapper.detections={mapper.detections} mapper.detection_failures={mapper.detection_failures} "
          f"camera.last_error={cam.last_error!r} camera.reconstruct_failures={cam.reconstruct_failures}")
    cam.stop()
    sys.exit(1)

measured_tip_R = np.asarray(estimate.tip_position_m, dtype=float)
print(f"\n[measured] camera tip_R_m = {np.round(measured_tip_R, 5).tolist()}")

poses = _recalibrated_make_initial_poses()
for contact in (False, True):
    label = "contact" if contact else "no_contact"
    _, bundle, controller_pack, _, centreline, lumen_R, _ = build_vessel_planning_context(
        lumen_file=LUMEN_FILE, insertion_max_m=0.200,
        jacobian_mode="accurate", initial_poses=poses, plant_contact=contact,
    )
    p0_before = np.asarray(controller_pack["p0"], dtype=float).copy()
    L_assumed = p0_before[6]  # whatever insertion the offline p0 assumed (0.025m)
    p0 = np.concatenate([q_real, [L_assumed]])
    adapter = controller_pack["plant_diagnostic_joint_adapter"]
    model_tip = adapter.forward_output(p0)[:3]
    beam_base = np.array([0.670575, -0.719727, -0.039627])
    delta_model_vs_measured = model_tip - measured_tip_R
    print(f"\n[{label}] model-predicted tip at REAL current joints + assumed L={L_assumed*1000:.1f}mm:")
    print(f"           model_tip_R_m   = {np.round(model_tip, 5).tolist()}")
    print(f"           measured_tip_R_m= {np.round(measured_tip_R, 5).tolist()}")
    print(f"           delta (model-measured) = {np.round(delta_model_vs_measured*1000, 2).tolist()} mm")
    print(f"           |delta| = {1000*np.linalg.norm(delta_model_vs_measured):.2f} mm")
    print(f"           measured tip x - beam_base x = {1000*(measured_tip_R[0]-beam_base[0]):+.2f} mm "
          f"(negative = past the base, toward the vessel/insertion direction; "
          f"positive = behind the base -- physically impossible for L>0)")

cam.stop()
