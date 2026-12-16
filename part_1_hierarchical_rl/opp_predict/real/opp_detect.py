#!/usr/bin/env python3
"""Opponent detection on the real car -> /opp_detection (geometry_msgs/PointStamped, map frame).

    python3 -m opp_predict.real.opp_detect --engine rtdetrv2_fp16.engine
    python3 -m opp_predict.real.opp_detect --engine rtdetrv2_fp16.engine --show   # with a display
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

IMG_W, IMG_H = 960, 540
FX, FY = 690.0, 690.0
CX, CY = 480.0, 270.0
C_L = np.array([0.083, 0.019, -0.056])
R_BASE = np.array([[0.0, -1.0, 0.0],
                   [0.0, 0.0, -1.0],
                   [1.0, 0.0, 0.0]])
PITCH_DEG = 1.0
_p = np.deg2rad(PITCH_DEG)
R_PITCH = np.array([[1.0, 0.0, 0.0],
                    [0.0, np.cos(_p), np.sin(_p)],
                    [0.0, -np.sin(_p), np.cos(_p)]])
R_CL = R_PITCH @ R_BASE
T_CL = -R_CL @ C_L
GST_PIPELINE = ("v4l2src device=/dev/video4 ! "
                f"video/x-raw, format=YUY2, width={IMG_W}, height={IMG_H}, framerate=60/1 ! "
                "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1")


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def project_scan(scan):
    """Scan -> (u, v, Z_C) of the beams that land in the image (lab section IV)."""
    r = np.asarray(scan.ranges, dtype=np.float64)
    theta = scan.angle_min + np.arange(len(r)) * scan.angle_increment
    valid = np.isfinite(r) & (r > scan.range_min) & (r < scan.range_max)
    r, theta = r[valid], theta[valid]
    P_L = np.stack([r * np.cos(theta), r * np.sin(theta), np.zeros_like(r)])
    P_C = R_CL @ P_L + T_CL[:, None]
    P_C = P_C[:, P_C[2] > 0]
    u = FX * P_C[0] / P_C[2] + CX
    v = FY * P_C[1] / P_C[2] + CY
    on = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    return u[on], v[on], P_C[2, on]


def depth_in_box(u, z, x1, x2, trim=0.15):
    """Depth of the car: the NEAREST cluster of LiDAR returns inside the (trimmed) box columns
    (background behind the car is farther)."""
    w = x2 - x1
    a, b = x1 + trim * w, x2 - trim * w
    inside = (u >= a) & (u <= b)
    if not np.any(inside):
        return None
    zz = np.sort(z[inside])
    near = zz[zz < zz[0] + 0.3]
    return float(np.median(near))


class Recorder:
    """Camera recording for scripts/record_run.sh: raw.mp4, det.mp4 (with boxes) and frames.csv
    (one row per frame, ROS time) in the run folder."""

    HEADER = "frame,t,score,x1,y1,x2,y2,depth,range,map_x,map_y,status\n"

    def __init__(self):
        self.q = queue.Queue(maxsize=60)
        self.dir = None
        self.dropped = 0
        threading.Thread(target=self._run, daemon=True).start()

    def start(self, folder):
        self.q.put(("start", folder))

    def stop(self):
        self.q.put(("stop", None))

    @property
    def on(self):
        return self.dir is not None

    def add(self, raw, ann, row):
        try:
            self.q.put_nowait(("frame", (raw, ann, row)))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        raw_w = ann_w = csv = None
        n = 0
        while True:
            kind, x = self.q.get()
            if kind in ("start", "stop") and raw_w is not None:
                raw_w.release(); ann_w.release(); csv.close()
                raw_w = ann_w = csv = None
                self.dir = None
            if kind == "start":
                os.makedirs(x, exist_ok=True)
                self.dir, n, self.dropped = x, 0, 0
                csv = open(os.path.join(x, "frames.csv"), "w")
                csv.write(self.HEADER)
            elif kind == "frame" and self.dir is not None:
                raw, ann, row = x
                if raw_w is None:
                    h, w = raw.shape[:2]
                    four = cv2.VideoWriter_fourcc(*"mp4v")
                    raw_w = cv2.VideoWriter(os.path.join(self.dir, "raw.mp4"), four, 25.0, (w, h))
                    ann_w = cv2.VideoWriter(os.path.join(self.dir, "det.mp4"), four, 25.0, (w, h))
                raw_w.write(raw)
                ann_w.write(ann)
                csv.write(f"{n}," + row + "\n")
                n += 1


class Inputs(Node):
    """Latest scan + a short history of localization poses (spun in a background thread)."""

    def __init__(self, a):
        super().__init__("opp_detect")
        self.lock = threading.Lock()
        self.scan = None
        self.poses = deque(maxlen=200)
        self.create_subscription(LaserScan, a.scan_topic, self._scan, qos_profile_sensor_data)
        if a.pose_type == "pose_stamped":
            self.create_subscription(PoseStamped, a.pose_topic, lambda m: self._pose(m.pose), 10)
        else:
            self.create_subscription(Odometry, a.pose_topic, lambda m: self._pose(m.pose.pose), 10)
        self.pub = self.create_publisher(PointStamped, a.det_topic, 10)
        self.rec = Recorder()
        # scripts/record_run.sh publishes the run folder here to start, "" to stop
        self.create_subscription(String, "/opp_predict/record", self._record, 10)

    def _record(self, msg):
        if msg.data:
            self.rec.start(msg.data)
            self.get_logger().info(f"recording camera -> {msg.data}")
        else:
            self.rec.stop()
            self.get_logger().info(f"recording stopped ({self.rec.dropped} frames dropped)")

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _scan(self, msg):
        with self.lock:
            self.scan = msg

    def _pose(self, p):
        with self.lock:
            self.poses.append((self.now(), p.position.x, p.position.y, yaw_from_quat(p.orientation)))

    def pose_at(self, t, max_age=0.3):
        with self.lock:
            if not self.poses:
                return None
            best = min(self.poses, key=lambda q: abs(q[0] - t))
        return best if abs(best[0] - t) < max_age else None

    def latest_scan(self):
        with self.lock:
            return self.scan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="TensorRT engine (vision lab convert_trt.py)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--pose-topic", default="/pf/pose/odom")
    ap.add_argument("--pose-type", default="odom", choices=["odom", "pose_stamped"])
    ap.add_argument("--pose-offset", type=float, default=0.0,
                    help="x (m) of the localization pose in base_link: 0 = base_link, ~0.27 = laser")
    ap.add_argument("--laser-x", type=float, default=0.27, help="LiDAR position in base_link, x (m)")
    ap.add_argument("--laser-y", type=float, default=0.0, help="LiDAR position in base_link, y (m)")
    ap.add_argument("--center-offset", type=float, default=0.2,
                    help="m from the visible surface to the opponent's CoG, along the viewing ray")
    ap.add_argument("--pose-max-age", type=float, default=0.3,
                    help="s: use a localization pose only if it is this close in time to the frame "
                         "(raise it, e.g. 5, for tests with the car standing still if the filter "
                         "publishes only when the car moves)")
    ap.add_argument("--min-range", type=float, default=0.3)
    ap.add_argument("--max-range", type=float, default=12.0)
    ap.add_argument("--det-topic", default="/opp_detection")
    ap.add_argument("--show", action="store_true", help="show the annotated image (needs a display)")
    ap.add_argument("--record", default="", help="save annotated video to this .mp4 (no display needed)")
    ap.add_argument("--record-fps", type=float, default=30.0, help="set to the camera fps from the log")
    a = ap.parse_args()

    rclpy.init()
    node = Inputs(a)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    from .detection import Detector
    detector = Detector(a.engine)
    cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("camera open failed")
    cam_b = np.array([a.laser_x + C_L[0], a.laser_y + C_L[1]])     # lens in base_link (xy)
    
    # recording video
    writer = None
    if a.record:
        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), a.record_fps, (IMG_W, IMG_H))
    draw = a.show or writer is not None
    
    n_frames = n_pub = 0
    t_log = time.time()
    reasons = {}
    try:
        while rclpy.ok():
            ok, frame = cap.read()
            t_frame = node.now()                  # stamp when the frame arrives
            if not ok:
                continue
            n_frames += 1
            rec = node.rec.on
            raw = frame.copy() if rec else None
            dets = detector.detect(frame, a.threshold)
            why = None
            score = x1 = y1 = x2 = y2 = depth = rng_ = mx = my = float("nan")
            if not dets:
                why = "no box"
            else:
                x1, y1, x2, y2, score = dets[0]
                scan = node.latest_scan()
                pose = node.pose_at(t_frame, max_age=a.pose_max_age)
                depth = None
                if scan is not None:
                    u, v, z = project_scan(scan)
                    depth = depth_in_box(u, z, x1, x2)
                if scan is None:
                    why = "no scan"
                elif depth is None:
                    why = "no LiDAR in box"
                elif pose is None:
                    why = "no pose"
                else:
                    uc, vc = (x1 + x2) / 2, (y1 + y2) / 2
                    P_C = np.array([(uc - CX) * depth / FX, (vc - CY) * depth / FY, depth])
                    P_L = R_CL.T @ (P_C - T_CL)                       # camera -> LiDAR
                    p_b = np.array([P_L[0] + a.laser_x, P_L[1] + a.laser_y])   # -> base_link
                    ray = p_b - cam_b
                    rng_ = float(np.linalg.norm(ray))
                    if not (a.min_range < rng_ < a.max_range):
                        why = f"range {rng_:.1f} m"
                    else:
                        p_b = p_b + a.center_offset * ray / rng_      # surface -> CoG
                        _, px, py, yaw = pose
                        bx = px - a.pose_offset * math.cos(yaw)       # localization -> base_link
                        by = py - a.pose_offset * math.sin(yaw)
                        c, s = math.cos(yaw), math.sin(yaw)
                        msg = PointStamped()
                        msg.header.frame_id = "map"
                        sec = int(t_frame)
                        msg.header.stamp.sec, msg.header.stamp.nanosec = sec, int((t_frame - sec) * 1e9)
                        msg.point.x = bx + c * p_b[0] - s * p_b[1]
                        msg.point.y = by + s * p_b[0] + c * p_b[1]
                        node.pub.publish(msg)
                        n_pub += 1
                        mx, my = msg.point.x, msg.point.y
                if draw or rec:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                    txt = f"{score:.2f} " + (why or f"{rng_:.2f} m")
                    cv2.putText(frame, txt, (int(x1), max(int(y1) - 8, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if rec:
                cv2.putText(frame, f"t {t_frame:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                depth = float("nan") if depth is None else depth
                node.rec.add(raw, frame, f"{t_frame:.4f},{score:.3f},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},"
                                         f"{depth:.3f},{rng_:.3f},{mx:.3f},{my:.3f},{why or 'ok'}")
            if why:
                key = "range" if why.startswith("range") else why
                reasons[key] = reasons.get(key, 0) + 1
            if writer is not None:
                writer.write(frame)
            if a.show:
                cv2.imshow("opp_detect", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            if time.time() - t_log > 5.0:
                dt = time.time() - t_log
                node.get_logger().info(f"camera {n_frames / dt:.0f} FPS, published {n_pub / dt:.1f} Hz, "
                                       f"skipped: {reasons or '-'}")
                n_frames = n_pub = 0
                reasons = {}
                t_log = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()  # flush the mp4 so it plays
        cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
