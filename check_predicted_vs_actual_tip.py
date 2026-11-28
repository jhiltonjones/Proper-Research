"""Read-only check: reads the robot's CURRENT real joint angles, predicts
the beam tip position via the offline forward model -- using the REAL
VESSEL + CONTACT-MODEL computation (build_vessel_planning_context,
plant_contact=True, the real digitized wall wired in), not the generic
free-space planner -- grabs ONE live camera measurement of the actual tip
via the same NewFrameTipMapper pipeline the MPC controller uses, and
reports the error -- broken down by axis so a lateral(Y)-specific scale
issue would show up distinctly from a uniform/axial one. No robot motion.

Usage
-----
    python3 check_predicted_vs_actual_tip.py --insertion-mm 42.0

Insertion-length calibration offset
------------------------------------
Confirmed this session via a direct dL-sweep against shallow-insertion
open-loop ticks: the model needs roughly +5mm added to whatever insertion
length it is told, to correctly predict the measured tip (X-error went
+5.01mm -> +0.02mm at dL=+5mm, with zero effect on Y). Pass
--insertion-offset-mm to apply a correction ON TOP OF --insertion-mm (which
stays the raw/as-supplied value you measured) so you can check whether this
offset is still accurate, or needs updating, against a fresh live reading.
Default is 0.0 (no correction) so a bare run still shows the raw/uncorrected
gap for comparison; pass --insertion-offset-mm 5.0 to test the confirmed fix.
"""
import sys
sys.path.insert(0, "/home/jack/Proper-Research")
import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--insertion-mm", type=float, required=True,
               help="current insertion length (mm) -- supply your last measure_l0.py reading, "
                    "since the camera can't be held open by two processes at once.")
p.add_argument("--insertion-offset-mm", type=float, default=0.0,
               help="correction ADDED to --insertion-mm before feeding the model (does not "
                    "change the printed 'supplied' value). Confirmed offset this session: +5.0mm.")
p.add_argument("--lumen-file", type=str,
               default="/home/jack/Proper-Research/vessel_lumen_robot_frame_NEW4_2026-11-26_ysignfixed.json",
               help="the real, digitized vessel lumen file (full wall) to wire into the "
                    "contact-model prediction and to plot.")
args = p.parse_args()

from proper_research.hardware.online.stage_a_common import raised_state_stream_config_factory
from proper_research.hardware.online.state_stream import StateStreamConfig, NewFrameTipMapper
from proper_research.hardware.online.camera_source import CameraSource, CameraConfig
from proper_research.hardware.online.vessel_stage_a.common import ROBOT_IP
from proper_research.hardware.ur_rtde_robot import URRTDERobot
from proper_research.planning.vessel_context import build_vessel_planning_context
from proper_research.simulation.simulations.initial_conditions import make_initial_poses

PatchedStateStreamConfig = raised_state_stream_config_factory(StateStreamConfig)
scfg = PatchedStateStreamConfig()
print(f"[cfg] marker_min_count={scfg.marker_min_count} pivot_hint_px={tuple(scfg.pivot_hint_px)} "
      f"saved_axis_signs_for_positive_beam_xy={scfg.saved_axis_signs_for_positive_beam_xy}")

mapper = NewFrameTipMapper(scfg)
camera_cfg = CameraConfig(
    roi_polygon_path=scfg.roi_polygon_path,
    manual_boundary_path=scfg.manual_boundary_path,
    pivot_hint=tuple(scfg.pivot_hint_px),
)
cam = CameraSource(
    camera_cfg,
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
          f"mapper.detections={mapper.detections} mapper.detection_failures={mapper.detection_failures}")
    cam.stop()
    sys.exit(1)

measured_tip_R = np.asarray(estimate.tip_position_m, dtype=float)
print(f"\n[measured] camera tip_R_m = {np.round(measured_tip_R, 5).tolist()}  "
      f"(insertion supplied: {args.insertion_mm:.2f}mm)")

pivot_point, start_point, _L0_default, dt = make_initial_poses()
_, bundle, controller_pack, _, lumen_C, lumen_R, _ = build_vessel_planning_context(
    lumen_file=args.lumen_file, insertion_max_m=0.2, jacobian_mode="fast", plant_contact=True,
)
print(f"[model] vessel+contact: lumen={args.lumen_file} ({len(lumen_C)} samples, "
      f"radius {1000*lumen_R.min():.2f}-{1000*lumen_R.max():.2f}mm)")
adapter = controller_pack["plant_diagnostic_joint_adapter"]
insertion_model_m = (args.insertion_mm + args.insertion_offset_mm) * 1.0e-3
if args.insertion_offset_mm != 0.0:
    print(f"[correction] feeding model insertion={args.insertion_mm:.2f}+{args.insertion_offset_mm:+.2f}"
          f"={1000*insertion_model_m:.2f}mm (supplied value unchanged in all other printouts)")
p0 = np.concatenate([q_real, [insertion_model_m]])
model_tip = adapter.forward_output(p0, commit=True)[:3]
T_magnet = adapter.magnet_transform(p0)
magnet_pos = T_magnet[:3, 3]
beam_base = np.asarray(pivot_point[:3], dtype=float)

# full predicted beam centreline (robot frame), shape (3, N) -- only
# populated when forward_output is called with commit=True.
beam_centerline_R = adapter.model.last_p_centerline
if beam_centerline_R is None:
    print("[WARN] model did not report a centreline (last_p_centerline is None) "
          "-- beam-shape plot will show only the tip point.")
else:
    beam_centerline_R = np.asarray(beam_centerline_R, dtype=float)
    print(f"[model] predicted beam centreline: {beam_centerline_R.shape[1]} points, "
          f"base={np.round(beam_centerline_R[:, 0]*1000, 2).tolist()}mm "
          f"tip={np.round(beam_centerline_R[:, -1]*1000, 2).tolist()}mm")

delta = model_tip - measured_tip_R
print(f"\n[predicted] model tip_R_m = {np.round(model_tip, 5).tolist()}")
print(f"[measured ] camera tip_R_m = {np.round(measured_tip_R, 5).tolist()}")
print(f"[magnet]    source magnet_R_m = {np.round(magnet_pos, 5).tolist()}")
print(f"[delta (predicted-measured)] = {np.round(delta * 1000, 3).tolist()} mm")
print(f"  X: {delta[0]*1000:+.3f}mm   Y: {delta[1]*1000:+.3f}mm   Z: {delta[2]*1000:+.3f}mm")
print(f"  |delta| = {1000*np.linalg.norm(delta):.3f}mm")
print(f"  |delta_XY| = {1000*np.linalg.norm(delta[:2]):.3f}mm  (lateral-plane magnitude)")

# diagnostic: if the X-discrepancy were purely due to the supplied insertion
# length being wrong/stale, it should match (beam_base_x - measured_tip_x).
implied_insertion_from_measured_mm = (beam_base[0] - measured_tip_R[0]) * 1000
print(f"\n[diagnostic] insertion implied by measured tip's X position: "
      f"{implied_insertion_from_measured_mm:.2f}mm  (vs supplied {args.insertion_mm:.2f}mm, "
      f"gap={implied_insertion_from_measured_mm - args.insertion_mm:+.2f}mm)")

cam.stop()


def smoothed_tangents(C, window=5):
    nn = len(C)
    Cs = C.copy()
    if nn > window:
        k = window // 2
        kernel = np.ones(window) / window
        for d in range(C.shape[1]):
            padded = np.concatenate([np.full(k, C[0, d]), C[:, d], np.full(k, C[-1, d])])
            Cs[:, d] = np.convolve(padded, kernel, mode="valid")[:nn]
    t = np.gradient(Cs, axis=0)
    norms = np.linalg.norm(t, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return t / norms


fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, cols, xlabel, ylabel, title in [
    (axes[0], [0, 1], "X (mm)", "Y (mm)", "Top-down (X-Y)"),
    (axes[1], [0, 2], "X (mm)", "Z (mm)", "Side (X-Z)"),
]:
    # vessel wall, reconstructed from the real digitized lumen centreline+radius
    t = smoothed_tangents(lumen_C)[:, cols]
    normals = np.column_stack([-t[:, 1], t[:, 0]])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    normals = normals / norms
    c2 = lumen_C[:, cols] * 1000
    left = c2 + normals * (lumen_R[:, None] * 1000)
    right = c2 - normals * (lumen_R[:, None] * 1000)
    ax.plot(left[:, 0], left[:, 1], '-', color='darkblue', lw=1.3, label='vessel wall', zorder=2)
    ax.plot(right[:, 0], right[:, 1], '-', color='darkblue', lw=1.3, zorder=2)
    ax.fill(np.concatenate([left[:, 0], right[::-1, 0]]),
            np.concatenate([left[:, 1], right[::-1, 1]]),
            color='lightsteelblue', alpha=0.3, zorder=0)

    bb = beam_base[cols] * 1000
    pred = model_tip[cols] * 1000
    meas = measured_tip_R[cols] * 1000
    mag = magnet_pos[cols] * 1000

    # full predicted beam shape (not just the tip) -- shows directly whether
    # the model's own solved curve is pressed against the wall.
    if beam_centerline_R is not None:
        bc = beam_centerline_R[cols, :] * 1000
        ax.plot(bc[0], bc[1], '-', color='blue', lw=2.5, alpha=0.85,
                 label='predicted beam shape', zorder=8)
        ax.scatter(bc[0], bc[1], s=14, color='blue', zorder=9)

    ax.scatter(*bb, marker='^', s=220, color='orange', label='beam base', zorder=10, edgecolor='black')
    ax.scatter(*mag, marker='D', s=160, color='purple', label='source magnet', zorder=10, edgecolor='black')
    ax.scatter(*pred, marker='*', s=260, color='blue', label='predicted tip (model, vessel+contact)', zorder=10, edgecolor='black')
    ax.scatter(*meas, marker='X', s=220, color='red', label='measured tip (camera)', zorder=10, edgecolor='black')

    ax.annotate('', xy=meas, xytext=pred, arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    mid = (pred + meas) / 2
    dist_mm = np.linalg.norm(meas - pred)
    ax.annotate(f"{dist_mm:.1f}mm", xy=mid, fontsize=9, ha='center', xytext=(mid[0], mid[1] + 1.5))
    ax.plot([bb[0], pred[0]], [bb[1], pred[1]], '--', color='gray', lw=0.8, alpha=0.6)

    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(f'{title}: predicted vs measured tip + magnet')
    ax.legend(fontsize=7.5, loc='best')
    ax.axis('equal'); ax.grid(alpha=0.3)
    ax.invert_xaxis()

plt.suptitle(f"delta=[{delta[0]*1000:+.2f},{delta[1]*1000:+.2f},{delta[2]*1000:+.2f}]mm  "
             f"|delta|={1000*np.linalg.norm(delta):.2f}mm  insertion_supplied={args.insertion_mm:.1f}mm  "
             f"insertion_implied_by_measured_X={implied_insertion_from_measured_mm:.1f}mm")
plt.tight_layout()
plot_path = "/home/jack/Proper-Research/predicted_vs_actual_tip.png"
plt.savefig(plot_path, dpi=130)
print(f"\n[plot] saved to {plot_path}")
