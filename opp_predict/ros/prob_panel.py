"""Live controller probabilities as images for Foxglove (Image panel)."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from sensor_msgs.msg import Image

NAMES = ("Pure Pursuit", "MPC", "RRT")          # = default_models() order
SHORT = {"pure_pursuit": "PP", "mpc": "MPC", "rrt": "RRT"}
COLORS = ((38, 115, 242), (26, 158, 77), (245, 148, 13))
TITLE_COLOR = dict(zip(("pure_pursuit", "mpc", "rrt"), COLORS))
W, H = 470, 196                                  # one panel, pixels
_FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/TTF")


def _font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in _FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                            # Pillow < 10.1
        return ImageFont.load_default()


F_TITLE, F_LAB, F_PCT = _font(24, True), _font(26, True), _font(24)


def render(title, probs, seen=True, title_color=(30, 30, 35)):
    """(H, W, 3) uint8: title + one bar per controller."""
    im = PILImage.new("RGB", (W, H), (248, 248, 250))
    dr = ImageDraw.Draw(im)
    dr.text((16, 10), title, font=F_TITLE, fill=title_color)
    if not seen:
        dr.text((W - 16, 14), "not seen", font=_font(18), fill=(150, 150, 160), anchor="ra")
    bar_x, bar_w, bar_h = 222, 160, 30
    for j, (name, col) in enumerate(zip(NAMES, COLORS)):
        y = 52 + j * 46
        c = col if seen else tuple(int(0.45 * v + 0.55 * 200) for v in col)
        dr.text((16, y + bar_h / 2), name, font=F_LAB, fill=c, anchor="lm")
        dr.rectangle([bar_x, y, bar_x + bar_w, y + bar_h], fill=(222, 222, 228))
        p = float(np.clip(probs[j], 0, 1)) if j < len(probs) else 0.0
        if p > 0:
            dr.rectangle([bar_x, y, bar_x + int(round(bar_w * p)), y + bar_h], fill=c)
        dr.text((bar_x + bar_w + 10, y + bar_h / 2), f"{100 * p:.0f}%", font=F_PCT, fill=(50, 50, 60),
                anchor="lm")
    return np.asarray(im)


LANE_RGB = ((153, 64, 230), (89, 26, 140))
PINK, FOV = (255, 26, 204), (230, 191, 26)
ACTION_TEXT = {"right": "Overtake right", "follow": "Follow", "left": "Overtake left"}


def render_legend(action=None):
    """(H, W, 3) uint8: the current maneuver, then what the /rl/markers shapes mean."""
    h = 228
    im = PILImage.new("RGB", (W, h), (248, 248, 250))
    dr = ImageDraw.Draw(im)
    dr.text((16, 10), "RL action", font=F_TITLE, fill=(90, 90, 100))
    if action:
        lane, mode = (action.split("/") + ["normal"])[:2]
        txt = ACTION_TEXT.get(lane, lane) + ("  (late brake)" if mode == "late" else "")
    else:
        txt = "-"
    dr.text((16, 42), txt, font=_font(30, True), fill=(20, 20, 25))
    dr.line([(16, 92), (W - 16, 92)], fill=(215, 215, 222), width=2)
    f = _font(21)
    y = 108
    # opponent estimate
    dr.ellipse([22, y + 2, 44, y + 24], fill=PINK)
    dr.text((62, y + 13), "Estimated opponent", font=f, fill=(40, 40, 48), anchor="lm")
    y += 42
    # predicted paths, one short line per controller colour
    for j, col in enumerate(COLORS):
        dr.line([(18 + j * 0, y + 4 + j * 9), (48, y + 4 + j * 9)], fill=col, width=4)
    dr.text((62, y + 13), "Predicted opponent path", font=f, fill=(40, 40, 48), anchor="lm")
    y += 42
    # our lane
    dr.line([(18, y + 13), (48, y + 13)], fill=LANE_RGB[0], width=6)
    dr.text((62, y + 13), "Our chosen lane", font=f, fill=(40, 40, 48), anchor="lm")
    return np.asarray(im)


def to_msg(arr, stamp):
    m = Image()
    m.header.stamp = stamp
    m.height, m.width = arr.shape[:2]
    m.encoding, m.is_bigendian, m.step = "rgb8", 0, arr.shape[1] * 3
    m.data = np.ascontiguousarray(arr).tobytes()
    return m


class ProbPanels:
    def __init__(self, node, n_opponents, labels=None, period=0.2):
        self.node, self.n = node, n_opponents
        self.labels = list(labels or [])
        self.probs = {i: None for i in range(1, n_opponents + 1)}
        self.seen = {i: False for i in range(1, n_opponents + 1)}
        self.pubs = {i: node.create_publisher(Image, f"/opp_predict/probs/opp{i}", 1)
                     for i in range(1, n_opponents + 1)}
        self.pub_all = node.create_publisher(Image, "/opp_predict/probs", 1)
        self.pub_legend = node.create_publisher(Image, "/opp_predict/legend", 1)
        self.action = None
        node.create_timer(period, self.publish)

    def set_action(self, name):
        self.action = name

    def update(self, i, probs, seen):
        self.probs[i] = np.asarray(probs, float)
        self.seen[i] = bool(seen)

    def mark_unseen(self):
        """Call before a round of update(): cars not updated this round count as not seen."""
        for i in self.seen:
            self.seen[i] = False

    def publish(self):
        stamp = self.node.get_clock().now().to_msg()
        panels = []
        names = [SHORT.get(l, l) for l in self.labels[: self.n]]
        cols = [TITLE_COLOR.get(l, (30, 30, 35)) for l in self.labels[: self.n]]
        for i in range(1, self.n + 1):
            true = names[i - 1] if i - 1 < len(names) else None
            if true is None:
                title = "Opponent" if self.n == 1 else f"Opponent {i}"
            else:
                title = f"{true} opponent" + (f" {names[: i].count(true)}" if names.count(true) > 1 else "")
            p = self.probs[i]
            col = cols[i - 1] if i - 1 < len(cols) else (30, 30, 35)
            arr = render(title, np.zeros(3) if p is None else p, self.seen[i] and p is not None, col)
            self.pubs[i].publish(to_msg(arr, stamp))
            panels.append(arr)
        if panels:
            self.pub_all.publish(to_msg(np.concatenate(panels, 0), stamp))
        self.pub_legend.publish(to_msg(render_legend(self.action), stamp))
