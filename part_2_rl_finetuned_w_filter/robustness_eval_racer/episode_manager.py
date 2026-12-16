"""Live (ROS, real-time) episode manager for one arm in one condition.

For each start pose (evenly spaced along the map's centre line, driving direction):
  /robustness_eval/reset (PoseArray [ego, opp]) -> eval_bridge resets both cars and clears the collision latch
  watch /ego_racecar/odom (progress along the centre line, speed), /ego_racecar/collision (latched by eval_bridge),
        /robustness_policy/debug (filter intervention flag), /opp_racecar/collision
  end on collision / stall (v < 0.3 m/s for 5 s) / wrong way (progress 5 m below its best) / episode_s
Appends one row per episode to <out_dir>/<condition>/live_episodes.csv (same columns as the headless runner where possible),
then shuts down (the launch file ends with it).
"""
import csv
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32MultiArray

from robustness_eval_racer import core, tracks

STALL_SPEED, STALL_TIME, WRONG_WAY_M = 0.3, 5.0, 5.0


def yaw_to_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class EpisodeManager(Node):
    def __init__(self):
        super().__init__('robustness_episode_manager')
        for n, d in [('condition', 'monza_cw'), ('direction', 'cw'), ('arm', 'arm'), ('map', 'spielberg'), ('mu', tracks.MU_DEFAULT),
                     ('n_starts', 10), ('episode_s', 60.0), ('opponent', False), ('opp_gap', 8.0),
                     ('settle_s', 0.3), ('out_dir', os.path.join(os.path.expanduser('~'), 'robustness_eval_results', 'live'))]:
            self.declare_parameter(n, d)
        g = lambda n: self.get_parameter(n).value
        self.cond = str(g('condition')); self.arm = str(g('arm')); self.map = str(g('map')); self.mu = float(g('mu'))
        self.n_starts = int(g('n_starts')); self.ep_s = float(g('episode_s')); self.opp = bool(g('opponent'))
        self.opp_gap = float(g('opp_gap')); self.settle = float(g('settle_s'))
        self.direction = str(g('direction'))
        _, _, cl_path, _ = tracks.map_files(self.map, self.direction)
        self.cl = core.Centerline(cl_path)
        self.out = os.path.join(os.path.expanduser(str(g('out_dir'))), self.cond + ('_opp' if self.opp else ''))
        os.makedirs(self.out, exist_ok=True)
        self.csv_path = os.path.join(self.out, 'live_episodes.csv')
        self.reset_pub = self.create_publisher(PoseArray, '/robustness_eval/reset', 10)
        self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_cb, 10)
        self.create_subscription(Bool, '/ego_racecar/collision', self.coll_cb, 10)
        self.create_subscription(Bool, '/opp_racecar/collision', self.opp_coll_cb, 10)
        self.create_subscription(Float32MultiArray, '/robustness_policy/debug', self.dbg_cb, 10)
        self.odom = None; self.k = 0; self.state = 'wait'; self.t_state = time.time()
        self.timer = self.create_timer(0.02, self.tick)
        self.get_logger().info(f'episode manager: {self.arm} | {self.cond}{"_opp" if self.opp else ""} | {self.n_starts} starts x '
                               f'{self.ep_s:.0f} s (real time) -> {self.csv_path}')

    # --- callbacks
    def odom_cb(self, m):
        self.odom = m
        if self.state != 'run':
            return
        x, y, v = m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x
        s, ey = self.cl.frenet(x, y)
        self.prog += self.cl.signed_gap(self.s_prev, s); self.s_prev = s
        self.best = max(self.best, self.prog); self.ey_max = max(self.ey_max, abs(ey))
        self.v_sum += v; self.v_n += 1; self.v_max = max(self.v_max, v)

    def coll_cb(self, m):
        if self.state == 'run' and m.data and time.time() - self.t_state > 0.3:
            self.coll = True

    def opp_coll_cb(self, m):
        if self.state == 'run' and m.data and time.time() - self.t_state > 0.3:
            self.opp_crash = 1

    def dbg_cb(self, m):
        if self.state == 'run' and len(m.data) >= 7:
            self.n_dec += 1; self.n_int += int(m.data[6] > 0.5)

    # --- episode logic
    def start_episode(self):
        s0 = self.cl.length * self.k / float(self.n_starts)
        self.s0 = s0
        e = self.cl.pose_at(s0); msg = PoseArray(); msg.header.frame_id = 'map'
        poses = [e] + ([self.cl.pose_at(s0 + self.opp_gap)] if self.opp else [])
        for (x, y, th) in poses:
            p = Pose(); p.position.x = float(x); p.position.y = float(y)
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = yaw_to_quat(float(th))
            msg.poses.append(p)
        for _ in range(3):
            self.reset_pub.publish(msg)
        self.s_prev = self.cl.frenet(e[0], e[1])[0]; self.prog = 0.0; self.best = 0.0; self.ey_max = 0.0
        self.v_sum = 0.0; self.v_n = 0; self.v_max = 0.0; self.coll = False; self.opp_crash = 0; self.n_dec = 0; self.n_int = 0
        self.slow_t = 0.0; self.state = 'settle'; self.t_state = time.time()

    def tick(self):
        now = time.time()
        if self.state == 'wait':
            if self.odom is not None and now - self.t_state > 2.0:
                self.start_episode()
            return
        if self.state == 'settle':
            if now - self.t_state >= self.settle:
                self.state = 'run'; self.t_state = now; self.t_last = now
                if self.odom is not None:   # count progress from where the car is now
                    self.s_prev = self.cl.frenet(self.odom.pose.pose.position.x, self.odom.pose.pose.position.y)[0]
            return
        if self.state != 'run':
            return
        t = now - self.t_state; dt = now - self.t_last; self.t_last = now
        v = self.odom.twist.twist.linear.x if self.odom is not None else 0.0
        self.slow_t = self.slow_t + dt if (t > 2.0 and v < STALL_SPEED) else 0.0
        end = None
        if self.coll:
            end = 'collision'
        elif self.slow_t >= STALL_TIME:
            end = 'stalled'
        elif self.prog < self.best - WRONG_WAY_M:
            end = 'wrong_way'
        elif t >= self.ep_s:
            end = 'time'
        if end is None:
            return
        laps = self.prog / self.cl.length
        row = dict(arm=self.arm, condition=self.cond + ('_opp' if self.opp else ''), map=self.map, direction=self.direction, mu=self.mu, opponent=int(self.opp),
                   start_idx=self.k, s0=round(self.s0, 2), collision=int(end == 'collision'), stopped_end=int(end == 'stalled'),
                   wrong_way=int(end == 'wrong_way'), time_s=round(t, 2), laps=round(laps, 3), lap_done=int(laps >= 1.0),
                   progress_m=round(self.prog, 2), mean_speed=round(self.v_sum / max(self.v_n, 1), 3),
                   stall=int(self.v_sum / max(self.v_n, 1) < 1.0),
                   cf_progress_per_s=round((0.0 if end == 'collision' else max(self.prog, 0.0)) / self.ep_s, 3),
                   avg_progress_speed=round(self.prog / max(t, 1e-6), 3), max_speed=round(self.v_max, 2),
                   intervention_rate=round(self.n_int / max(self.n_dec, 1), 4), max_abs_ey=round(self.ey_max, 3),
                   opp_crash=self.opp_crash, end=end, mode='live_ros')
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row)); 
            if new:
                w.writeheader()
            w.writerow(row)
        self.get_logger().info(f'[{self.k + 1}/{self.n_starts}] {self.arm} {end} coll={row["collision"]} meanV={row["mean_speed"]:.2f} laps={laps:.2f} '
                               f'interv={row["intervention_rate"]:.3f}')
        self.k += 1
        if self.k >= self.n_starts:
            self.state = 'done'
            self.get_logger().info(f'done -> {self.csv_path}')
            raise SystemExit
        self.start_episode()


def main(args=None):
    rclpy.init(args=args)
    node = EpisodeManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
