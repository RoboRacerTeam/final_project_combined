#!/usr/bin/env python3
"""
ppo_deploy_node.py
==================

Runs the trained PPO policy on the physical F1TENTH car —
it reads sensors, builds the same 110-dim observation, and publishes drive commands.

WHAT THIS NODE DOES (each cycle at 100 Hz):
    1. Read /scan          → 1081 lidar beams from the real Hokuyo
    2. Read /odom          → actual car speed (m/s) from VESC
    3. Read /servo_echo    → actual steering angle (rad) from VESC
    4. Build observation   → resample to 108 beams + normalize → 110-dim vector
                             (identical to F1TenthRLWrapper._process_obs in training)
    5. Run ONNX inference  → 110-dim obs → [steer_cmd, speed_cmd] in [-1, 1]
    6. Scale action        → same math as F1TenthRLWrapper._scale_action
    7. Publish /drive      → AckermannDriveStamped to ackermann_mux

PREREQUISITES:
    1. Export model on PC
    2. Copy to car:
       scp deploy/ppo_policy.onnx deploy/ppo_deploy_config.json nvidia@<car-ip>:~/f1tenth_ws/src/rl_ppo/scripts/
    3. Build on car:
       colcon build --packages-select rl_ppo

TOPICS:
    Subscribes: /scan, /odom, /sensors/servo_position_command, /joy
    Publishes:  /drive

─────────────────────────────────────────────────────────────────────────────
STUDENT TODOs
─────────────────────────────────────────────────────────────────────────────
This file has 3 TODOs for you to complete:

  TODO 1 — Create subscribers for /scan, /odom, /joy
           These connect the node to the real car's sensor topics.

  TODO 2 — Create a publisher for /drive
           This sends the policy's commands to the car.

  TODO 3 — Complete the _build_obs() observation normalization
           The obs must match exactly what the policy saw during training.

The inference logic (_control_cb, _scale_action) is provided —
once your topics are wired up and obs is correct, the car will drive.
─────────────────────────────────────────────────────────────────────────────
"""

import json
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from sensor_msgs.msg import Joy

from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


class PPODeployNode(Node):

    def __init__(self):
        super().__init__('ppo_deploy_node')

        # visualization stuff
        self.declare_parameter('viz_frame', 'ego_racecar/base_link')
        self.viz_frame    = self.get_parameter('viz_frame').value
        self.viz_pub      = self.create_publisher(MarkerArray, '/rl/viz/markers', 10)
        self.obs_scan_pub = self.create_publisher(LaserScan, '/rl/viz/obs_scan', 10)
        self.viz_count    = 0


        # ── Parameters ────────────────────────────────────────────────────
        self.declare_parameter('onnx_path',      '')
        self.declare_parameter('config_path',    '')
        self.declare_parameter('scan_topic',     '/scan')
        self.declare_parameter('odom_topic',     '/odom')
        self.declare_parameter('drive_topic',    '/drive')
        self.declare_parameter('max_speed_cap',  8.0)
        self.declare_parameter('joy_arm_button', 7)   # RB on 8BitDo
        # Steer scaling and expo parameters
        self.declare_parameter('steer_expo', 50.0)
        # Speed scaling and expo parameters
        self.declare_parameter('speed_mult', 1.0)
        self.declare_parameter('speed_expo', 0.0)
        self.declare_parameter('speed_in_c', 2.5)
        self.declare_parameter('speed_out_c', 2.5)

        # sim params
        self.declare_parameter('sim_mode', False)
        self.sim_mode = self.get_parameter('sim_mode').value

        onnx_path   = self.get_parameter('onnx_path').value
        config_path = self.get_parameter('config_path').value
        self.max_speed_cap  = self.get_parameter('max_speed_cap').value
        self.joy_arm_button = self.get_parameter('joy_arm_button').value

        # ── Load config written by export_ppo_onnx.py ────────────────────
        # Contains all scaling constants from the training wrapper —
        # max_speed, min_speed, max_steer, lidar_clip, num_beams, fov
        with open(config_path) as f:
            cfg = json.load(f)

        self.num_beams     = int(cfg['num_beams'])
        self.lidar_clip    = float(cfg['lidar_clip'])
        self.max_speed     = float(cfg['max_speed'])
        self.min_speed     = float(cfg['min_speed'])
        self.max_steer     = float(cfg['max_steer'])
        self.lidar_fov_rad = float(cfg.get('lidar_fov_rad', 4.7))
        control_rate_hz    = float(cfg.get('control_rate_hz', 100.0))
        self.steer_expo   = self.get_parameter('steer_expo').value
        self.speed_expo   = self.get_parameter('speed_expo').value
        self.speed_in_c   = self.get_parameter('speed_in_c').value
        self.speed_out_c   = self.get_parameter('speed_out_c').value
        self.speed_mult      = self.get_parameter('speed_mult').value

        # ── Load ONNX model ───────────────────────────────────────────────
        import onnxruntime as ort
        self.session = ort.InferenceSession(
            onnx_path, providers=['CPUExecutionProvider'])
        self.onnx_input_name = self.session.get_inputs()[0].name
        self.get_logger().info(
            f'PPO policy loaded | beams={self.num_beams} | '
            f'speed=[{self.min_speed},{self.max_speed}] | '
            f'steer=±{self.max_steer:.4f} | cap={self.max_speed_cap} m/s')

        # ── Beam index lookup (computed once on first scan) ───────────────
        # Maps the 108 sim beam angles to the nearest real lidar beam indices.
        # Only done once — the lidar geometry does not change during a run.
        self.beam_idx = None   # set on first scan callback

        # ── State ─────────────────────────────────────────────────────────
        self.latest_scan = None
        self.speed_meas  = 0.0
        self.steer_echo  = 0.0   # from /sensors/servo_position_command
        self.last_steer  = 0.0
        self.joy_armed   = False

        # ── QoS for sensor topics ─────────────────────────────────────────
        # Sensor topics use BEST_EFFORT — they drop packets rather than queue
        # This keeps latency low (we want the freshest scan, not an old one)
        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST, depth=1)

        # opponent visualization
        self.opp_speed = 0.0
        self.create_subscription(Odometry, '/opp_racecar/odom', self._opp_odom_cb, sensor_qos)

        # ═════════════════════════════════════════════════════════════════
        # TODO 1 — Create Subscribers
        # ═════════════════════════════════════════════════════════════════

        # Wire the node up to the car's sensor topics.
        # Each subscriber calls a callback method when a new message arrives.
        #
        # Use self.create_subscription(MsgType, topic, callback, qos)
        #
        # You need to subscribe to 4 topics:
        #
        # (a) Lidar scan — the car's main sensor
        #     Topic:    self.get_parameter('scan_topic').value  → '/scan'
        #     Msg type: LaserScan
        #     Callback: self._scan_cb
        #     QoS:      sensor_qos  (low latency, best effort)
        #
        # (b) Odometry — gives us the car's actual speed
        #     Topic:    self.get_parameter('odom_topic').value  → '/odom'
        #     Msg type: Odometry
        #     Callback: self._odom_cb
        #     QoS:      sensor_qos
        #
        # (c) Servo position — gives us the car's actual steering angle
        #     Topic:    '/sensors/servo_position_command'
        #     Msg type: LaserScan  (the VESC node reuses this msg type)
        #     Callback: self._servo_cb
        #     QoS:      10  (reliable, small queue)
        #
        # (d) Joystick — RB button arms/disarms autonomous driving
        #     Topic:    '/joy'
        #     Msg type: Joy
        #     Callback: self._joy_cb
        #     QoS:      10
        #
        # ═════════════════════════════════════════════════════════════════

        self.laserscan_sub = self.create_subscription(LaserScan, self.get_parameter('scan_topic').value, self._scan_cb, sensor_qos)
        self.odom_sub = self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self._odom_cb, sensor_qos)
        self.pos_sub = self.create_subscription(LaserScan, '/sensors/servo_position_command', self._servo_cb, 10)
        self.joystick_sub = self.create_subscription(Joy, '/joy', self._joy_cb, 10)


        # ═════════════════════════════════════════════════════════════════
        # TODO 2 — Create Drive Publisher
        # ═════════════════════════════════════════════════════════════════

        # Create a publisher that sends drive commands to the car.
        # The ackermann_mux will relay this to the VESC.
        #
        # Use self.create_publisher(MsgType, topic, qos_depth)
        #
        #     Msg type: AckermannDriveStamped
        #     Topic:    self.get_parameter('drive_topic').value  → '/drive'
        #     QoS depth: 10
        #
        # Store it as self.drive_pub so _publish_drive() can use it.
        # ─────────────────────────────────────────────────────────────────
        # TODO 2: create self.drive_pub

        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)


        # ═════════════════════════════════════════════════════════════════

        # ── Control timer — runs _control_cb at 100 Hz ───────────────────
        self.create_timer(1.0 / control_rate_hz, self._control_cb)
        self.get_logger().info(f'Running at {control_rate_hz:.0f} Hz')

    # ─────────────────────────────────────────────────────────────────────

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg
        if self.beam_idx is None:
            self.beam_idx = self._compute_beam_idx(msg)

    def _odom_cb(self, msg: Odometry):
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        self.speed_meas = float(math.sqrt(vx*vx + vy*vy))

    def _opp_odom_cb(self, msg: Odometry):
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        self.opp_speed = float(math.sqrt(vx*vx + vy*vy))

    def _servo_cb(self, msg: LaserScan):
        # /sensors/servo_position_command carries servo position [0,1].
        # We invert it back to steering radians using ackermann_to_vesc params.
        # SERVO_GAIN and SERVO_OFFSET must match your ackermann_to_vesc config.
        SERVO_GAIN   = -0.94
        SERVO_OFFSET =  0.468
        if msg.ranges:
            servo_pos = float(msg.ranges[0])
            self.steer_echo = (servo_pos - SERVO_OFFSET) / SERVO_GAIN

    def _joy_cb(self, msg: Joy):
        # RB button — same as every other autonomous mode
        if self.joy_arm_button < len(msg.buttons):
            self.joy_armed = bool(msg.buttons[self.joy_arm_button])

    # ─────────────────────────────────────────────────────────────────────

    def _compute_beam_idx(self, scan: LaserScan) -> np.ndarray:
        """Map sim beam angles to real lidar indices (computed once)."""
        n_beams     = len(scan.ranges)
        real_angles = np.arange(n_beams) * scan.angle_increment + scan.angle_min
        half        = self.lidar_fov_rad / 2.0
        sim_angles  = np.linspace(-half, half, self.num_beams)
        idx         = np.searchsorted(real_angles, sim_angles)
        return np.clip(idx, 0, n_beams - 1).astype(np.int32)

    def _build_obs(self, scan: LaserScan) -> np.ndarray:
        """
        Build the 110-dim observation exactly as in training.
        This must match F1TenthRLWrapper._process_obs() identically —
        if it differs, the policy will see different inputs than it trained on.
        """
        # Sanitize — real lidar returns inf/nan for out-of-range readings
        # The sim never does this, so we must handle it here
        ranges = np.array(scan.ranges, dtype=np.float32)
        ranges = np.where(
            np.isfinite(ranges) & (ranges > float(scan.range_min)),
            ranges, self.lidar_clip)

        # Resample from real lidar angles → sim beam angles
        beams = ranges[self.beam_idx]

        # ═════════════════════════════════════════════════════════════════
        # TODO 3 — Normalize the Observation
        # ═════════════════════════════════════════════════════════════════
        # The policy was trained on observations normalized to [0, 1].
        # If you pass raw values here, the policy sees completely different
        # numbers than it trained on and will behave randomly.
        #
        # You need to normalize 3 things — same formulas as training:
        #
        # (a) Lidar beams — clip to max range then divide
        #
        # (b) Speed — divide by max speed, clip to [0, 1]
        #     self.speed_meas is in m/s, self.max_speed is the training limit
        #
        # (c) Steering angle — map [−max_steer, +max_steer] → [0, 1]
        #     self.steer_echo is in radians, self.max_steer is the limit
        #
        # Finally concatenate: [beams_normalized, speed_n, steer_n]
        # Return shape must be (110,) as float32
        # ─────────────────────────────────────────────────────────────────
        # TODO 3a: clip and normalize lidar beams to [0, 1]
        # TODO 3b: normalize speed to [0, 1]
        # TODO 3c: normalize steering angle to [0, 1]

        beams = np.clip(beams, 0.0, self.lidar_clip) / self.lidar_clip

        speed_n = np.clip(self.speed_meas / self.max_speed, 0.0, 1.0)

        steer_n = (self.steer_echo + self.max_steer) / (2 * self.max_steer)

        return np.concatenate([beams, [speed_n, steer_n]]).astype(np.float32)
        # ═════════════════════════════════════════════════════════════════

    def _map_expo(
        self,
        value: float | np.ndarray,
        expo_pct: float = 0.0,
        in_min: float = -100.0,
        in_max: float = 100.0,
        out_min: float = -100.0,
        out_max: float = 100.0,
        in_center: float | None = None,
        out_center: float | None = None,
        clamp: bool = True,
    ) -> float | np.ndarray:
        """
        Map an input value through an RC-style exponential curve across custom input/output ranges.

        Parameters
        ----------
        value : float or np.ndarray
            Input value.
        expo_pct : float
            Expo amount in [-100, 100]. Positive softens around center; negative sharpens.
        in_min, in_max : float
            Input range bounds.
        out_min, out_max : float
            Output range bounds.
        in_center, out_center : float, optional
            Custom center offsets. Defaults to the midpoint of each range.
        clamp : bool
            If True, clamp input to [in_min, in_max] before mapping.
        """
        if not (-100.0 <= expo_pct <= 100.0):
            raise ValueError("expo_pct must be between -100 and 100.")
        if in_max <= in_min:
            raise ValueError("in_max must be greater than in_min.")

        arr = np.asarray(value, dtype=float)
        scalar_input = arr.ndim == 0
        x = np.atleast_1d(arr)

        if clamp:
            x = np.clip(x, in_min, in_max)

        c_in = 0.5 * (in_min + in_max) if in_center is None else in_center
        c_out = 0.5 * (out_min + out_max) if out_center is None else out_center

        # Normalize input into [-1, 1] relative to center and the larger half-span
        pos_span = max(in_max - c_in, 1e-9)
        neg_span = max(c_in - in_min, 1e-9)
        norm_x = np.where(x >= c_in, (x - c_in) / pos_span, (x - c_in) / neg_span)

        # k in [0, 1]: 0 = linear, 1 = maximum curve
        k = abs(expo_pct) / 100.0

        if expo_pct >= 0:
            # Soft center: y = k * x^3 + (1 - k) * x
            norm_y = k * (norm_x**3) + (1.0 - k) * norm_x
        else:
            # Sharp center: y = 1 - k * (1 - |x|)^3 - (1 - k) * (1 - |x|), sign-preserved
            abs_x = np.abs(norm_x)
            mag_y = 1.0 - (k * ((1.0 - abs_x) ** 3) + (1.0 - k) * (1.0 - abs_x))
            norm_y = np.sign(norm_x) * mag_y

        # Map normalized [-1, 1] output back to custom output range around out_center
        out_pos_span = out_max - c_out
        out_neg_span = c_out - out_min
        out = np.where(
            norm_y >= 0,
            c_out + norm_y * out_pos_span,
            c_out - np.abs(norm_y) * out_neg_span,
        )

        return float(out[0]) if scalar_input else out


    def _scale_action(self, action: np.ndarray):
        """Scale policy output [-1,1]^2 to physical steer (rad) + speed (m/s)."""
        steer = float(np.clip(action[0], -1.0, 1.0)) * self.max_steer
        speed = (float(np.clip(action[1], -1.0, 1.0)) + 1.0) * 0.5 * \
                (self.max_speed - self.min_speed) + self.min_speed
        # Map expo
        steer = self._map_expo(steer,expo_pct=self.steer_expo,in_min=-self.max_steer,in_max=self.max_steer,out_min=-self.max_steer,out_max=self.max_steer)
        # speed = self._map_expo(speed,in_center=self.speed_in_c, out_center=self.speed_out_c,expo_pct=self.speed_expo,in_min=self.min_speed,in_max=self.max_speed,out_min=self.min_speed,out_max=self.max_speed)
        speed = self._map_expo(speed,expo_pct=self.speed_expo,in_min=self.min_speed,in_max=self.max_speed,out_min=self.min_speed,out_max=self.max_speed)
        # if speed > self.max_speed * 0.95:
        #     speed = speed * self.speed_mult * 1.2
        # else:
        speed = self.speed_mult * speed
        # if speed > 2.0:
        #    speed = 3.5
        return steer, speed

    def _publish_drive(self, steer: float, speed: float):
        msg = AckermannDriveStamped()
        msg.header.stamp         = self.get_clock().now().to_msg()
        msg.drive.steering_angle = steer
        msg.drive.speed          = speed
        self.drive_pub.publish(msg)

    def _publish_viz(self, obs: np.ndarray, steer: float, speed: float):
        stamp = self.get_clock().now().to_msg()
        ma = MarkerArray()

        # arrow = commanded steering, longer = faster
        arrow = Marker()
        arrow.header.frame_id = self.viz_frame
        arrow.header.stamp = stamp
        arrow.ns, arrow.id, arrow.type = 'rl', 0, Marker.ARROW
        L = 0.3 + 0.15 * speed
        arrow.points = [Point(x=0.0, y=0.0, z=0.1),
                        Point(x=L * math.cos(steer), y=L * math.sin(steer), z=0.1)]
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.05, 0.12, 0.12
        arrow.color.g, arrow.color.a = 1.0, 1.0
        ma.markers.append(arrow)

        # predicted arc (where the car goes in 1 s if it holds this action)
        arc = Marker()
        arc.header.frame_id = self.viz_frame
        arc.header.stamp = stamp
        arc.ns, arc.id, arc.type = 'rl', 1, Marker.LINE_STRIP
        wb, dt = 0.33, 0.05 # units are meters and seconds
        x = y = yaw = 0.0
        for _ in range(20):          # 20 * 0.05 = 1 s
            arc.points.append(Point(x=x, y=y, z=0.05))
            x   += speed * math.cos(yaw) * dt
            y   += speed * math.sin(yaw) * dt
            yaw += speed / wb * math.tan(steer) * dt
        arc.scale.x = 0.04
        arc.color.b, arc.color.g, arc.color.a = 1.0, 1.0, 1.0
        ma.markers.append(arc)

        # (adding some text above car
        txt = Marker()
        txt.header.frame_id = self.viz_frame
        txt.header.stamp = stamp
        txt.ns, txt.id, txt.type = 'rl', 2, Marker.TEXT_VIEW_FACING
        txt.pose.position.z = 0.6
        txt.scale.z = 0.25
        txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
        txt.text = f'v={speed:.2f} m/s  steer={steer:+.2f}'
        ma.markers.append(txt)

        # text for speed above opponents car
        otxt = Marker()
        otxt.header.frame_id = 'opp_racecar/base_link'
        otxt.header.stamp = stamp
        otxt.ns, otxt.id, otxt.type = 'rl', 3, Marker.TEXT_VIEW_FACING
        otxt.pose.position.z = 0.6
        otxt.scale.z = 0.25
        otxt.color.r, otxt.color.a = 1.0, 1.0   # red = opponent
        otxt.text = f'opp v={self.opp_speed:.2f} m/s'
        ma.markers.append(otxt)

        self.viz_pub.publish(ma)

        # lidar scans
        s = LaserScan()
        s.header.frame_id = self.viz_frame
        s.header.stamp = stamp
        half = self.lidar_fov_rad / 2.0
        s.angle_min, s.angle_max = -half, half
        s.angle_increment = self.lidar_fov_rad / (self.num_beams - 1)
        s.range_min, s.range_max = 0.0, self.lidar_clip
        s.ranges = (obs[:self.num_beams] * self.lidar_clip).astype(float).tolist()
        self.obs_scan_pub.publish(s)

    # ─────────────────────────────────────────────────────────────────────

    def _control_cb(self):
        # Called at 100 Hz — this is the main inference loop.
        # Mirrors the training loop: obs → policy → action → drive command.

        # No scan yet — wait for first message
        if self.latest_scan is None or self.beam_idx is None:
            return

        # RB not held — publish stop so mux sees an active command
        if not self.joy_armed and not self.sim_mode:
            self._publish_drive(0.0, 0.0)
            return

        # Build obs and run inference
        if self.sim_mode:
            self.steer_echo = self.last_steer

        obs    = self._build_obs(self.latest_scan)
        action = self.session.run(
            None, {self.onnx_input_name: obs.reshape(1, -1)})[0][0]

        steer, speed = self._scale_action(action)
        speed = min(speed, self.max_speed_cap)
        self.last_steer = steer

        self._publish_drive(steer, speed)

        # make visualization @ 20Hz
        self.viz_count += 1
        if self.viz_count % 5 == 0:
            self._publish_viz(obs, steer, speed)


def main(args=None):
    rclpy.init(args=args)
    node = PPODeployNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node._publish_drive(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
