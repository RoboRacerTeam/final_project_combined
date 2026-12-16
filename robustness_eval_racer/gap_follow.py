"""Follow-the-gap controller (numpy only, no ROS) for the opponent car. Works on any map: it needs only the LiDAR scan.

Pipeline per scan:
  1. clean: NaN / inf / <= range_min -> clip_range, clip to clip_range, moving average (smooth_window)
  2. keep the front field of view (|angle| <= fov/2) for the gap search
  3. safety bubble: zero every beam within bubble_radius of the closest point
  4. disparity extension: at every jump > disparity_th, push the nearer range sideways by car_half_width + margin
  5. max gap = longest run of beams with range > gap_threshold
  6. best heading inside the max gap: for each candidate heading (1 deg steps) measure how far a corridor of the car's
     width (+ path_margin each side) stays clear of ALL scan points; take the middle of the widest set of (near-)longest
     corridors. Plain 'furthest point' / gap-centre choices clip the inside wall of corners at 3-4 m/s.
  7. steering = that heading * steer_gain, clipped to +-max_steer, low-passed
  8. speed = max_speed scaled down with |steer|, capped by the stopping distance to what is straight ahead / along the path
"""
import math
import numpy as np


class GapFollowConfig(object):
    def __init__(self, **kw):
        self.max_speed = 4.0          # m/s on straights
        self.min_speed = 1.5          # m/s in the tightest turn
        self.clip_range = 10.0        # m, longer returns are treated as this
        self.smooth_window = 5        # beams, moving average
        self.fov = math.radians(180)  # rad, front field of view used for the gap
        self.bubble_radius = 0.35     # m, around the closest point
        self.car_half_width = 0.16    # m (f1tenth car is 0.31 m wide)
        self.disparity_th = 0.4       # m, jump between neighbouring beams treated as an edge
        self.disparity_margin = 0.15  # m, extra clearance added at an edge
        self.gap_threshold = 1.2      # m, beams nearer than this are not free space
        self.deep_frac = 0.85         # candidate headings whose clear length is >= this fraction of the best
        self.path_margin = 0.25       # m, clearance beside the car required along a candidate heading
        self.steer_gain = 1.0
        self.max_steer = 0.4189       # rad, f1tenth steering limit
        self.steer_alpha = 0.6        # low-pass on steering (1 = no filtering)
        self.max_decel = 4.0          # m/s^2 for the clearance speed cap
        self.stop_margin = 0.5        # m kept in front when computing the clearance cap
        self.front_halfwidth = 0.25   # m, half-width of the straight-ahead corridor for the speed cap
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError('unknown gap follow parameter: %s' % k)
            setattr(self, k, v)


class GapFollower(object):
    def __init__(self, cfg=None):
        self.cfg = cfg or GapFollowConfig()
        self.steer = 0.0

    def reset(self):
        self.steer = 0.0

    def step(self, ranges, angle_min, angle_increment, range_min=0.0, angles=None):
        """returns (steering_angle rad, speed m/s, debug dict)."""
        c = self.cfg
        r = np.asarray(ranges, dtype=np.float64).copy()
        bad = ~np.isfinite(r) | (r <= max(range_min, 1e-3))
        r[bad] = c.clip_range
        r = np.minimum(r, c.clip_range)
        if angles is None:
            angles = angle_min + angle_increment * np.arange(len(r))
        angles = np.asarray(angles, dtype=np.float64)
        inc = abs(float(angle_increment)) if angle_increment else abs(float(angles[1] - angles[0]))
        if c.smooth_window > 1:
            w = int(c.smooth_window)
            pad = np.pad(r, (w // 2, w - 1 - w // 2), mode='edge')
            r = np.convolve(pad, np.ones(w) / w, mode='valid')
        r_all, a_all = r.copy(), angles
        keep = np.abs(angles) <= c.fov / 2.0
        r = r[keep]; a = angles[keep]
        if len(r) < 3:
            return 0.0, 0.0, {'reason': 'empty scan', 'front': 0.0, 'target': 0.0, 'gap': None, 'path_clear': 0.0}
        raw = r.copy()
        px = r_all * np.cos(a_all); py = r_all * np.sin(a_all)

        # straight-ahead clearance for the speed cap
        ahead = (np.abs(py) <= c.front_halfwidth) & (px > 0.05)
        front = float(px[ahead].min()) if ahead.any() else c.clip_range

        # disparity extension
        p = raw.copy()
        for i in np.nonzero(np.abs(np.diff(raw)) > c.disparity_th)[0]:
            near_i, sign = (i, 1) if raw[i] < raw[i + 1] else (i + 1, -1)
            dist = raw[near_i]
            n = int(math.ceil(math.atan2(c.car_half_width + c.disparity_margin, max(dist, 0.05)) / inc))
            j0, j1 = (near_i + 1, min(len(p), near_i + 1 + n)) if sign > 0 else (max(0, near_i - n), near_i)
            p[j0:j1] = np.minimum(p[j0:j1], dist)

        # bubble around the closest point (at most +-90 deg even when very close)
        k = int(np.argmin(p)); dk = max(float(p[k]), 0.05)
        n = int(math.ceil(math.atan2(c.bubble_radius, dk) / inc))
        p[max(0, k - n):k + n + 1] = 0.0

        # max gap
        free = p > c.gap_threshold
        best = None; i = 0; L = len(p)
        while i < L:
            if free[i]:
                j = i
                while j < L and free[j]:
                    j += 1
                if best is None or (j - i) > (best[1] - best[0]):
                    best = (i, j)
                i = j
            else:
                i += 1
        if best is None:   # boxed in: consider every heading in the front fov
            lo, hi = float(a[0]), float(a[-1]); gap = None
        else:
            lo, hi = float(a[best[0]]), float(a[best[1] - 1]); gap = best

        # best heading inside the gap = longest car-width corridor
        cand = np.linspace(lo, hi, max(2, int((hi - lo) / math.radians(1.0)) + 1))
        cs, sn = np.cos(cand)[:, None], np.sin(cand)[:, None]
        lon_c = cs * px[None, :] + sn * py[None, :]; lat_c = -sn * px[None, :] + cs * py[None, :]
        hit = (np.abs(lat_c) <= c.car_half_width + c.path_margin) & (lon_c > 0.0)
        clear = np.where(hit, lon_c, c.clip_range).min(axis=1)
        idx = np.nonzero(clear >= c.deep_frac * clear.max())[0]
        runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
        run = max(runs, key=lambda q: (len(q), float(clear[q].max())))
        j = int(run[len(run) // 2]); tgt = float(cand[j]); path_clear = float(clear[j])

        cmd = float(np.clip(c.steer_gain * tgt, -c.max_steer, c.max_steer))
        self.steer = c.steer_alpha * cmd + (1.0 - c.steer_alpha) * self.steer
        steer = float(np.clip(self.steer, -c.max_steer, c.max_steer))

        frac = min(abs(steer) / c.max_steer, 1.0)
        v = c.max_speed - (c.max_speed - c.min_speed) * frac
        d_stop = max(min(front, path_clear) - c.stop_margin, 0.0)
        v_clear = math.sqrt(2.0 * c.max_decel * d_stop)
        v = float(np.clip(min(v, v_clear), 0.5, c.max_speed))   # never fully stop: keep creeping so it can steer out
        return steer, v, {'front': front, 'target': tgt, 'gap': gap, 'path_clear': path_clear}
