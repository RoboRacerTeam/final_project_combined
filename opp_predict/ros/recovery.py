"""Getting a car unstuck (ROS sim opponents and the real car; never used in training)."""
from __future__ import annotations


class StuckRecovery:
    def __init__(self, v_stuck=0.15, min_cmd=0.3, t_stuck=1.0, t_back=0.8, v_back=-1.0):
        self.v_stuck, self.min_cmd, self.t_stuck = v_stuck, min_cmd, t_stuck
        self.t_back, self.v_back = t_back, v_back
        self.t_slow = None
        self.back_until = -1.0
        self.back_steer = 0.0
        self.count = 0

    def reset(self):
        self.t_slow, self.back_until = None, -1.0

    def __call__(self, t, steer, speed, v):
        if t < self.back_until:
            return self.back_steer, self.v_back
        if speed >= self.min_cmd and abs(v) < self.v_stuck:
            if self.t_slow is None:
                self.t_slow = t
            elif t - self.t_slow > self.t_stuck:
                self.back_until = t + self.t_back
                self.back_steer = -steer
                self.t_slow = None
                self.count += 1
                return self.back_steer, self.v_back
        else:
            self.t_slow = None
        return steer, speed
