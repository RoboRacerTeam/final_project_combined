"""Put every car back on its start pose (from the config made by make_sim_config) and clear the
internal state of the opp_predict nodes, so a new race starts.

    python3 -m opp_predict.ros.reset_race --config sim_opp_predict.yaml
"""
from __future__ import annotations

import argparse
import math
import os
import time

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Empty

from .world import opp_suffix


_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def quat_z(theta):
    return math.sin(theta / 2.0), math.cos(theta / 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_REPO, "sim_opp_predict.yaml"))
    a = ap.parse_args()
    p = yaml.safe_load(open(a.config))["bridge"]["ros__parameters"]
    n_opp = int(p["num_agents"]) - 1

    rclpy.init()
    node = rclpy.create_node("opp_predict_reset")
    reset_pub = node.create_publisher(Empty, "/opp_predict/reset", 10)
    ego_pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
    opp_pubs = {k: node.create_publisher(PoseStamped, "/goal_pose" + opp_suffix(k), 10)
                for k in range(1, n_opp + 1)}
    time.sleep(1.0)                                   # let the subscribers connect

    # clear the nodes first so they don't act on the old state while cars jump
    reset_pub.publish(Empty())
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = "map"
    msg.pose.pose.position.x, msg.pose.pose.position.y = float(p["sx"]), float(p["sy"])
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = quat_z(float(p["stheta"]))
    ego_pub.publish(msg)
    time.sleep(0.2)
    for k, pub in opp_pubs.items():
        m = PoseStamped()
        m.header.frame_id = "map"
        m.pose.position.x, m.pose.position.y = float(p[f"sx{k}"]), float(p[f"sy{k}"])
        m.pose.orientation.z, m.pose.orientation.w = quat_z(float(p[f"stheta{k}"]))
        pub.publish(m)
        time.sleep(0.2)
    reset_pub.publish(Empty())
    time.sleep(0.5)
    print(f"reset ego + {n_opp} opponents to their start poses")
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
