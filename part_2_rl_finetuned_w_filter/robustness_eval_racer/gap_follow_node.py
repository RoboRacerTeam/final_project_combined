"""Follow-the-gap opponent (any map, LiDAR only).
f1tenth_gym_ros (num_agent: 2): the bridge publishes the opponent scan on /opp_scan and reads /opp_drive.
ros2 run robustness_eval_racer gap_follow_node --ros-args -p max_speed:=4.0
A drive command is published on EVERY scan callback: the gym bridge only steps the sim once both cars have published."""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped

from robustness_eval_racer.gap_follow import GapFollower, GapFollowConfig

PARAMS = [  # name, default (float/str/int as in GapFollowConfig; angles in degrees here)
    ('scan_topic', '/opp_scan'), ('drive_topic', '/opp_drive'), ('frame_id', 'opp_racecar/base_link'),
    ('max_speed', 4.0), ('min_speed', 1.5), ('clip_range', 10.0), ('smooth_window', 5), ('fov_deg', 180.0),
    ('bubble_radius', 0.35), ('car_half_width', 0.16), ('disparity_th', 0.4), ('disparity_margin', 0.15),
    ('gap_threshold', 1.2), ('deep_frac', 0.85), ('path_margin', 0.25), ('steer_gain', 1.0), ('max_steer', 0.4189), ('steer_alpha', 0.6),
    ('max_decel', 4.0), ('stop_margin', 0.5), ('front_halfwidth', 0.25), ('log_every_s', 2.0),
]
CFG_KEYS = {'max_speed', 'min_speed', 'clip_range', 'smooth_window', 'bubble_radius', 'car_half_width', 'disparity_th',
            'disparity_margin', 'gap_threshold', 'deep_frac', 'path_margin', 'steer_gain', 'max_steer', 'steer_alpha', 'max_decel',
            'stop_margin', 'front_halfwidth'}


class GapFollowNode(Node):
    def _decl(self, name, default):
        # dynamic typing where supported (Humble+) so max_speed:=4 (int) works; Foxy is untyped anyway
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
        super().__init__('opp_gap_follow')
        for n, d in PARAMS:
            self._decl(n, d)
        g = lambda n: self.get_parameter(n).value
        kw = {}
        for n, d in PARAMS:
            if n in CFG_KEYS:
                kw[n] = int(g(n)) if isinstance(d, int) and not isinstance(d, bool) else float(g(n))
        kw['fov'] = math.radians(float(g('fov_deg')))
        self.gf = GapFollower(GapFollowConfig(**kw))
        self.frame_id = str(g('frame_id'))
        self.pub = self.create_publisher(AckermannDriveStamped, str(g('drive_topic')), 10)
        self.sub = self.create_subscription(LaserScan, str(g('scan_topic')), self.scan_cb, 10)
        self.log_every = float(g('log_every_s')); self.last_log = 0.0
        self.get_logger().info(f"gap follow: scan={g('scan_topic')} drive={g('drive_topic')} max_speed={kw['max_speed']} "
                               f"min_speed={kw['min_speed']} fov={g('fov_deg')}deg bubble={kw['bubble_radius']}m")

    def scan_cb(self, msg):
        steer, speed, dbg = self.gf.step(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min)
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg(); m.header.frame_id = self.frame_id
        m.drive.steering_angle = float(steer); m.drive.speed = float(speed)
        self.pub.publish(m)
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.log_every > 0 and now - self.last_log > self.log_every:
            self.get_logger().info(f"steer {steer:+.3f} rad  speed {speed:.2f} m/s  front {dbg.get('front', 0):.1f} m")
            self.last_log = now


def main(args=None):
    rclpy.init(args=args)
    node = GapFollowNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub.publish(AckermannDriveStamped())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
