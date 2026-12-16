# robustness_eval_racer copy of ppo_racer/ppo_racer_node.py (node name robustness_policy, debug topic /robustness_policy/debug); logic unchanged.
#!/usr/bin/env python3
"""PPO racer node for f1tenth_gym_ros (ROS 2 Foxy/Humble).

/scan (LaserScan, 1080 beams) + /ego_racecar/odom (+ /opp_racecar/odom) -> 15 Hz timer -> policy (+ optional AEB) -> /drive
"""
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Float32MultiArray

from robustness_eval_racer import core


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def odom_to_state(msg, steer):
    """gym std_state layout [x, y, steer, v, yaw, yaw_rate, slip]. v = body-frame longitudinal speed (gym linear_vels_x)."""
    p = msg.pose.pose; t = msg.twist.twist
    return np.array([p.position.x, p.position.y, steer, t.linear.x, yaw_from_quat(p.orientation), t.angular.z, 0.0])


SIM_DEFAULTS = dict(trigger='timer', max_speed=6.0, scan_topic='/scan', odom_topic='/ego_racecar/odom', use_opp_odom=True, drive_topic='/drive',
                    scan_angle_mode='linspace', centerline_csv='')
# real car: /scan (LiDAR driver), /odom (VESC odometry: twist.linear.x = wheel speed), /drive (ackermann mux input).
CAR_DEFAULTS = dict(trigger='scan', max_speed=2.5, scan_topic='/scan', odom_topic='/odom', use_opp_odom=False, drive_topic='/drive',
                    scan_angle_mode='increment', centerline_csv='none')


class PPORacer(Node):
    def _decl(self, name, default):
        """declare with dynamic typing where supported (Humble+), so e.g. max_speed:=3 (int) does not crash; Foxy is untyped anyway."""
        try:
            from rcl_interfaces.msg import ParameterDescriptor
            d = ParameterDescriptor()
            if hasattr(d, 'dynamic_typing'):
                d.dynamic_typing = True
                return self.declare_parameter(name, default, d)
        except Exception:
            pass
        return self.declare_parameter(name, default)

    def __init__(self):
        super().__init__('robustness_policy')
        # sim=True : f1tenth_gym_ros (Docker).  sim=False : real car (Jetson, native ROS 2), same pattern as the sim flag in roboracer_ws
        #   (pure_pursuit/scripts/pure_pursuit_node.py, Race2/scripts/rl_drive_node.py). Defaults below depend on it; any -p override wins.
        self._decl('sim', True)
        sim = bool(self.get_parameter('sim').value)
        D = SIM_DEFAULTS if sim else CAR_DEFAULTS
        self._decl('pt_path', '')
        self._decl('use_filter', True)
        self._decl('max_speed', D['max_speed'])            # executed-speed cap (m/s); the policy itself never asks for > 6.0
        self._decl('scan_topic', D['scan_topic'])
        self._decl('odom_topic', D['odom_topic'])
        self._decl('opp_odom_topic', '/opp_racecar/odom')
        self._decl('use_opp_odom', D['use_opp_odom'])     # AEB opponent TTC + box mask need the opponent pose / speed (sim only)
        self._decl('drive_topic', D['drive_topic'])
        self._decl('rate_hz', 15.0)                        # timer rate (training rate 15 Hz); in trigger=scan mode = watchdog rate
        self._decl('trigger', D['trigger'])                # 'timer': fixed 15 Hz timer (sim) | 'scan': one decision per LiDAR scan (real car, 15 Hz LiDAR)
        self._decl('dt_min', 1.0 / 30.0)                   # scan mode: measured scan period is clamped to [dt_min, dt_max] for steering integration
        self._decl('dt_max', 2.0 / 15.0)
        self._decl('scan_angle_mode', D['scan_angle_mode'])   # gym_ros: 'linspace'; real LiDAR driver: 'increment'
        self._decl('centerline_csv', D['centerline_csv'])  # '' = packaged Spielberg centerline (AEB Frenet candidate); 'none' = off
        self._decl('stale_timeout_s', 0.5)
        self._decl('log_every_s', 1.0)
        self.sim = sim

        pt = self.get_parameter('pt_path').value
        if not pt or not os.path.isfile(pt):
            raise FileNotFoundError(f"pt_path not found: '{pt}' (set -p pt_path:=/abs/path/to/model.npz or .pt)")
        try:
            policy, meta = core.load_policy(pt)
        except Exception as e:
            self.get_logger().error(f"failed to load {pt}: {e}")
            self.get_logger().error(core.NPZ_HINT)
            raise
        cl_param = str(self.get_parameter('centerline_csv').value)
        centerline = None
        if cl_param.lower() != 'none':
            if not cl_param:
                try:
                    from ament_index_python.packages import get_package_share_directory
                    cl_param = os.path.join(get_package_share_directory('robustness_eval_racer'), 'maps', 'Spielberg_centerline_cw.csv')
                except Exception:
                    cl_param = ''
            if cl_param and os.path.isfile(cl_param):
                centerline = core.Centerline(cl_param)
        self.core = core.RacerCore(policy, use_filter=self.get_parameter('use_filter').value,
                                   max_speed_cap=self.get_parameter('max_speed').value, centerline=centerline)
        self.get_logger().info(f"mode={'SIM (f1tenth_gym_ros)' if self.sim else 'REAL CAR'} | scan={self.get_parameter('scan_topic').value} "
                               f"odom={self.get_parameter('odom_topic').value} drive={self.get_parameter('drive_topic').value} "
                               f"opp_odom={'on' if self.get_parameter('use_opp_odom').value else 'off'} scan_angle_mode={self.get_parameter('scan_angle_mode').value}")
        self.get_logger().info(f"loaded {pt} ({meta.get('format')}, cfg={meta.get('config', {}).get('run_tag', '?')}, "
                               f"ft_variant={meta.get('config', {}).get('ft_variant', '?')}) | use_filter={self.core.use_filter} "
                               f"| max_speed={self.core.max_speed_cap} | centerline={'on' if centerline else 'off'}")

        self.scan = None; self.scan_t = 0.0; self.odom = None; self.odom_t = 0.0; self.opp = None; self.opp_t = 0.0
        self.create_subscription(LaserScan, self.get_parameter('scan_topic').value, self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self.odom_cb, 10)
        if self.get_parameter('use_opp_odom').value:
            self.create_subscription(Odometry, self.get_parameter('opp_odom_topic').value, self.opp_cb, 10)
        self.pub = self.create_publisher(AckermannDriveStamped, self.get_parameter('drive_topic').value, 10)
        self.dbg = self.create_publisher(Float32MultiArray, '/robustness_policy/debug', 10)
        self.add_on_set_parameters_callback(self.on_params)
        rate = float(self.get_parameter('rate_hz').value)
        if abs(rate - core.LIDAR_FREQUENCY_HZ) > 1e-6:
            self.get_logger().warn(f"rate_hz={rate}: the policy was trained at 15 Hz (steering is integrated with dt=1/15 s)")
        self.trigger = str(self.get_parameter('trigger').value).lower()
        if self.trigger not in ('timer', 'scan'):
            raise ValueError("trigger must be 'timer' or 'scan'")
        self.last_scan_stamp = None; self.pending_dt = None
        self.timer = self.create_timer(1.0 / rate, self.tick if self.trigger == 'timer' else self.watchdog)
        self.get_logger().info(f"trigger={self.trigger} ({'15 Hz timer' if self.trigger == 'timer' else 'one decision per /scan, timer = stale-data watchdog'})")
        self.last_xy = None; self.n = 0; self.n_int = 0; self.last_log = time.time(); self.last_tick = None; self.dt_max = 0.0

    # runtime toggle:  ros2 param set /ppo_racer use_filter false   |   ros2 param set /ppo_racer max_speed 4.0
    def on_params(self, params):
        from rcl_interfaces.msg import SetParametersResult
        for p in params:
            if p.name == 'use_filter':
                self.core.use_filter = bool(p.value); self.core.aeb_latched = self.core.aeb_latched_wall = False
                self.get_logger().info(f"use_filter -> {self.core.use_filter}")
            elif p.name == 'max_speed':
                self.core.max_speed_cap = float(p.value); self.get_logger().info(f"max_speed -> {self.core.max_speed_cap}")
        return SetParametersResult(successful=True)

    def scan_cb(self, msg):
        r = np.asarray(msg.ranges, dtype=np.float64)
        # real LiDAR drivers report "no return" as 0 / below range_min / NaN: treat as no return (= max range), like the gym does
        r = np.where(np.isfinite(r) & (r >= max(float(msg.range_min), 0.01)), r, np.where(np.isposinf(r), r, core.LIDAR_CLIP))
        r = core.resample_scan(r, msg.angle_min, msg.angle_max, msg.angle_increment, self.get_parameter('scan_angle_mode').value)
        self.scan = core.clean_scan(r); self.scan_t = time.time()
        if self.trigger == 'scan':
            st = msg.header.stamp if hasattr(msg, 'header') else None
            t = st.sec + st.nanosec * 1e-9 if st is not None and (st.sec or st.nanosec) else self.scan_t
            dt = None if self.last_scan_stamp is None else t - self.last_scan_stamp
            self.last_scan_stamp = t
            lo, hi = float(self.get_parameter('dt_min').value), float(self.get_parameter('dt_max').value)
            self.pending_dt = core.POLICY_DT if dt is None or dt <= 0.0 else min(max(dt, lo), hi)
            self.tick()

    def watchdog(self):
        """scan-trigger mode: if scan/odom go stale, keep commanding a stop (no decisions without a fresh scan)."""
        to = float(self.get_parameter('stale_timeout_s').value); now = time.time()
        if self.scan is None or self.odom is None or now - self.scan_t > to or now - self.odom_t > to:
            self.publish(self.core.steer_cmd, 0.0)

    def odom_cb(self, msg):
        self.odom = msg; self.odom_t = time.time()

    def opp_cb(self, msg):
        self.opp = msg; self.opp_t = time.time()

    def publish(self, steer, speed):
        m = AckermannDriveStamped(); m.header.stamp = self.get_clock().now().to_msg(); m.header.frame_id = 'ego_racecar/base_link' if self.sim else 'base_link'
        m.drive.steering_angle = float(steer); m.drive.speed = float(speed); self.pub.publish(m)

    def tick(self):
        now = time.time()
        if self.last_tick is not None: self.dt_max = max(self.dt_max, now - self.last_tick)
        self.last_tick = now
        to = float(self.get_parameter('stale_timeout_s').value)
        if self.scan is None or self.odom is None or now - self.scan_t > to or now - self.odom_t > to:
            self.publish(self.core.steer_cmd, 0.0)   # no fresh data: stop (also unblocks the 2-agent bridge, which waits for /drive)
            return
        ego = odom_to_state(self.odom, self.core.steer_cmd)
        if self.last_xy is not None and math.hypot(ego[0] - self.last_xy[0], ego[1] - self.last_xy[1]) > 2.0:
            self.get_logger().info('pose jump (reset / 2D Pose Estimate) -> filter state and steering reset')
            self.core.reset(); ego[2] = 0.0
        self.last_xy = (ego[0], ego[1])
        opp = None
        if self.opp is not None and now - self.opp_t <= to:
            opp = odom_to_state(self.opp, 0.0)
        out = self.core.step(self.scan, ego, opp, dt=self.pending_dt if self.trigger == 'scan' else None)
        self.publish(out['steering_angle'], out['speed'])
        self.n += 1; self.n_int += int(out['intervened'])
        a = out['aeb'] or {}
        d = Float32MultiArray(); d.data = [float(out['rl_speed']), float(out['speed']), float(out['steering_angle']), float(out['rl_steer_vel']),
                                           float(min(a.get('ttc_opp', np.inf), 1e3)), float(min(a.get('ttc_wall', np.inf), 1e3)),
                                           float(out['intervened'])]
        self.dbg.publish(d)
        if now - self.last_log >= float(self.get_parameter('log_every_s').value):
            self.get_logger().info(f"v={ego[3]:.2f} rl_v={out['rl_speed']:.2f} cmd_v={out['speed']:.2f} steer={out['steering_angle']:+.3f} "
                                   f"filter={'ON' if self.core.use_filter else 'OFF'} src={a.get('source', '') or '-'} "
                                   f"int_rate={self.n_int / max(self.n, 1):.3f} opp={'yes' if opp is not None else 'no'} max_dt={self.dt_max * 1000:.0f}ms")
            self.last_log = now; self.dt_max = 0.0

    def stop(self):
        for _ in range(3): self.publish(0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)
    node = PPORacer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try: node.stop()
        except Exception: pass
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
