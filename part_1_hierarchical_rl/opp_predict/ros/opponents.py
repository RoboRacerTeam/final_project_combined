"""ROS 2 node: drives the opponent cars of f1tenth_gym_ros with the team's controllers.

    python3 -m opp_predict.ros.opponents --ros-args -p labels:="pure_pursuit,rrt,pure_pursuit" -p opp_speed:=2.5
"""
from __future__ import annotations

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty

from ..prediction.behaviors import default_models
from ..prediction.opponent_driver import BehaviorOpponentDriver, context_from_env
from .recovery import StuckRecovery
from .world import RosWorld, odom_to_cog, opp_suffix, resample_scan


class OpponentsNode(Node):
    def __init__(self):
        super().__init__("opp_predict_opponents")
        self.declare_parameter("labels", "pure_pursuit,rrt,pure_pursuit")   # MPC off for now
        self.declare_parameter("opp_speed", 2.5)
        self.declare_parameter("seed", 0)
        self.declare_parameter("rate", 20.0)
        self.declare_parameter("rrt_period", 0.1)
        self.declare_parameter("unstick", 1)
        self.declare_parameter("steer_alpha", 1.0)
        self.declare_parameter("rrt_lookahead", 0.85)
        self.declare_parameter("rrt_max_lookahead", 2.0)
        labels = [l.strip() for l in self.get_parameter("labels").value.split(",") if l.strip()]
        n = len(labels)
        opp_speed = float(self.get_parameter("opp_speed").value)
        self.world = RosWorld(n_opponents=n)
        self.driver = BehaviorOpponentDriver(default_models(opp_speed=opp_speed), fixed_labels=labels,
                                             seed=int(self.get_parameter("seed").value),
                                             period={2: float(self.get_parameter("rrt_period").value)},
                                             rrt_kwargs=dict(
                                                 lookahead_per_speed=float(self.get_parameter("rrt_lookahead").value),
                                                 max_lookahead=float(self.get_parameter("rrt_max_lookahead").value)),
                                             fallback_creep=0.5 if int(self.get_parameter("unstick").value) else 0.0)
        self.unstick = bool(int(self.get_parameter("unstick").value))
        self.steer_alpha = float(self.get_parameter("steer_alpha").value)
        self.recovery = {i: StuckRecovery() for i in range(1, n + 1)}
        self.steer_out = {i: 0.0 for i in range(1, n + 1)}
        self._warned = False
        self.driver.reset(self.world, np.random.default_rng(int(self.get_parameter("seed").value)))
        names = [m.name for m in self.driver.models]
        for i in range(1, n + 1):
            self.get_logger().info(f"opp {i} ({'opp_racecar' + opp_suffix(i)}): {names[self.driver.labels[i]]}, "
                                   f"theta {np.round(self.driver.theta[i], 2).tolist()}")

        self.create_subscription(Odometry, "/ego_racecar/odom", lambda m: self._odom(0, m), 10)
        self.pubs = {}
        for i in range(1, n + 1):
            sfx = opp_suffix(i)
            self.create_subscription(Odometry, f"/opp_racecar{sfx}/odom", lambda m, i=i: self._odom(i, m), 10)
            self.create_subscription(LaserScan, f"/opp_scan{sfx}", lambda m, i=i: self._scan(i, m), 10)
            self.pubs[i] = self.create_publisher(AckermannDriveStamped, f"/opp_drive{sfx}", 10)
        self.t0 = self.get_clock().now()
        self.create_subscription(Empty, "/opp_predict/reset", self._reset, 10)
        self.create_timer(1.0 / float(self.get_parameter("rate").value), self._tick)

    def _reset(self, _msg):
        """New race (reset_race): drop held commands and restart the clock."""
        self.driver.hold = {}
        for r in self.recovery.values():
            r.reset()
        self.world.steer_cmd = [0.0] * len(self.world.steer_cmd)
        self.t0 = self.get_clock().now()
        self.get_logger().info("reset")
        self._warned = False

    def _odom(self, i, msg):
        self.world.set_car(i, *odom_to_cog(msg))

    def _scan(self, i, msg):
        self.world.set_scan(i, resample_scan(msg))

    def _tick(self):
        w = self.world
        if not w.ready():
            if not self._warned:
                self.get_logger().info("waiting for odometry of every car ...")
                self._warned = True
            return
        w.t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        ctx = context_from_env(w)
        for i, pub in self.pubs.items():
            self.driver.act(w, i, ctx)
            steer, speed = self.driver.last_cmd[i]
            speed = max(speed, 0.0)
            a = self.steer_alpha
            steer = self.steer_out[i] = a * steer + (1 - a) * self.steer_out[i]
            if self.unstick:
                n0 = self.recovery[i].count
                steer, speed = self.recovery[i](w.t, steer, speed, w.cars[i]["v"])
                if self.recovery[i].count > n0:
                    self.get_logger().warn(f"opp {i} stuck at ({w.cars[i]['x']:.1f}, {w.cars[i]['y']:.1f}): backing up")
            w.steer_cmd[i] = steer
            msg = AckermannDriveStamped()
            msg.drive.steering_angle = float(steer)
            msg.drive.speed = float(speed)          # negative only while backing up
            pub.publish(msg)


def main():
    rclpy.init()
    node = OpponentsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
