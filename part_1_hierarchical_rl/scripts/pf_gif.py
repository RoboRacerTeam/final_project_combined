"""Particle filter demo GIF on Bodek: one opponent, ~100 particles (PP / MPC / RRT), each a
semi-transparent car whose opacity follows its weight.
"""
import os
import sys

REPO, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO)
os.environ.setdefault("OPP_TRACK", "bodek")

import math  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import cairocffi as cairo  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from opp_predict.prediction import vehicle_model  # noqa: E402
from opp_predict.prediction.behaviors import Context, default_models  # noqa: E402
from opp_predict.prediction.particle_filter import ParticleFilter, PFConfig  # noqa: E402
from opp_predict.track_config import map_dir  # noqa: E402
from opp_predict.track_utils import RefLine  # noqa: E402

rng = np.random.default_rng(3)
DT, OBS_EVERY, T_RUN = 0.05, 2, 5.6
S0, V0, OPP_SPEED = 45.5, 2.4, 2.5
SIGMA_DISPLAY = 0.45
FADE, HOLD = 20, 34

mdir = map_dir("bodek")
ref = RefLine.from_csv(os.path.join(mdir, "bodek_centerline.csv"))
ctx = Context(ref=ref)
models = default_models(opp_speed=OPP_SPEED)
NAMES = {"pure_pursuit": "Pure Pursuit", "mpc": "MPC", "rrt": "RRT"}
COLORS = {"pure_pursuit": (0.15, 0.45, 0.95), "mpc": (0.10, 0.62, 0.30), "rrt": (0.96, 0.58, 0.05)}

cfg = PFConfig()
cfg.n_per_model = {"pure_pursuit": 45, "mpc": 20, "rrt": 35}
cfg.sigma_pos, cfg.sigma_yaw, cfg.sigma_v = 0.30, 0.15, 0.45         # initial spread
cfg.q_pos, cfg.q_yaw, cfg.q_v, cfg.q_steer = 0.02, 0.03, 0.08, 0.05  # smooth motion on screen
pf = ParticleFilter(models, cfg, rng=np.random.default_rng(7))

x0, y0, yaw0 = ref.point(S0)
truth = np.array([[x0, y0, yaw0, V0, 0.0]])
pf.init(truth[0, :4])

# the opponent: pure pursuit with fixed parameters inside the prior
k_true = 0
th_true = np.array([[1.75, 0.78, 1.0, OPP_SPEED * 1.02]])
# make sure the particle set holds one hypothesis close to the truth (it is a sample of the prior)
logw = pf.logw.copy()

hist_truth, hist_p, hist_w = [], [], []
n_frames = int(round(T_RUN / DT))
for f in range(n_frames + 1):
    hist_truth.append(truth[0, :3].copy())
    hist_p.append(pf.states[:, :3].copy())
    w = np.exp(logw - logw.max())
    hist_w.append(w / w.sum())
    if f == n_frames:
        break
    u = models[k_true].control(truth, th_true, ctx)
    truth = vehicle_model.step(truth, u, DT)
    pf.predict(DT, ctx)
    if (f + 1) % OBS_EVERY == 0:
        z = truth[0, :2] + rng.normal(0, 0.04, 2)          # detection: position only
        d2 = ((pf.states[:, :2] - z) ** 2).sum(1)
        logw += -0.5 * d2 / SIGMA_DISPLAY ** 2
    print(f"\rsim {f + 1}/{n_frames}", end="", flush=True)
print()

names = [models[k].name for k in pf.model_idx]
best = int(np.argmax(hist_w[-1]))
print("best:", names[best], np.round(pf.theta[best], 2), "truth:", th_true[0])

meta = yaml.safe_load(open(os.path.join(mdir, "bodek.yaml")))
res, (ox, oy) = meta["resolution"], meta["origin"][:2]
grid = np.array(Image.open(os.path.join(mdir, meta["image"])).convert("L"))
H_img = grid.shape[0]

tp = np.array(hist_truth)[:, :2]
lo, hi = tp.min(0) - 1.4, tp.max(0) + 1.4
W_PX, TOP, BOT = 1200, 200, 64
ppm = 900 / (hi[0] - lo[0])
extra = (W_PX / ppm - (hi[0] - lo[0])) / 2
lo, hi = np.array([lo[0] - extra, lo[1]]), np.array([hi[0] + extra, hi[1]])
H_PX = int((hi[1] - lo[1]) * ppm) + TOP + BOT
H_PX += H_PX % 2


def to_px(x, y):
    return (x - lo[0]) * ppm, TOP + (hi[1] - y) * ppm


# background: crop the occupancy grid, colour it, scale it smoothly, draw it once
c0 = int((lo[0] - ox) / res) - 2
c1 = int((hi[0] - ox) / res) + 2
r0 = int(H_img - (hi[1] - oy) / res) - 2
r1 = int(H_img - (lo[1] - oy) / res) + 2
sub = np.full((r1 - r0, c1 - c0), 205, np.uint8)
rs, cs = max(r0, 0), max(c0, 0)
re_, ce = min(r1, grid.shape[0]), min(c1, grid.shape[1])
sub[rs - r0:re_ - r0, cs - c0:ce - c0] = grid[rs:re_, cs:ce]
rgb = np.empty(sub.shape + (3,), np.uint8)
rgb[:] = (236, 236, 239)                      # unknown
rgb[sub > 250] = (255, 255, 255)              # free
rgb[sub < 100] = (52, 56, 66)                 # wall
img = Image.fromarray(rgb).resize((int(round((c1 - c0) * res * ppm)), int(round((r1 - r0) * res * ppm))),
                                  Image.BILINEAR)
tmp_bg = tempfile.mktemp(suffix=".png")
img.save(tmp_bg)
map_surf = cairo.ImageSurface.create_from_png(tmp_bg)
bg = cairo.ImageSurface(cairo.FORMAT_ARGB32, W_PX, H_PX)
c = cairo.Context(bg)
c.set_source_rgb(1, 1, 1)
c.paint()
mx_, my_ = to_px(ox + c0 * res, oy + (H_img - r0) * res)
c.set_source_surface(map_surf, mx_, my_)
c.paint()
# race line
c.set_source_rgba(0.55, 0.55, 0.6, 0.8)
c.set_line_width(1.5)
c.set_dash([6, 5])
for i in range(ref.n):
    px, py = to_px(ref.x[i], ref.y[i])
    (c.move_to if i == 0 else c.line_to)(px, py)
c.close_path()
c.stroke()
c.set_dash([])

# car sprite: top-down render of the URDF car (scripts/assets, same as eval_prediction.py), the
# accent plate tinted per controller. Image spans x -0.08..0.48, y -0.18..0.18 m in base_link
# (rear axle origin); our poses are the CoG, LR ahead of the rear axle.
ASSETS = os.path.join(REPO, "scripts", "assets")
SPRITE_X0, SPRITE_X1, SPRITE_Y0, SPRITE_Y1 = -0.08, 0.48, -0.18, 0.18
LR = 0.17145
CAR_SCALE = 1.3
_body = np.asarray(Image.open(os.path.join(ASSETS, "car_body.png")).convert("RGBA")).astype(np.float32) / 255
_mask = np.asarray(Image.open(os.path.join(ASSETS, "car_accent_mask.png")).convert("L")) > 127
_sprites = {}


def sprite(rgb):
    if rgb not in _sprites:
        img = _body.copy()
        shade = img[..., :3].mean(-1, keepdims=True) / 0.5
        col = np.array(rgb, np.float32)
        rest = 0.5 * img[..., :3] + 0.5 * col * (0.55 + img[..., :3])    # whole car takes the colour
        img[..., :3] = np.where(_mask[..., None], np.clip(col * (0.6 + 0.6 * shade), 0, 1), np.clip(rest, 0, 1))
        f = tempfile.mktemp(suffix=".png")
        Image.fromarray((img * 255).astype(np.uint8), "RGBA").save(f)
        _sprites[rgb] = cairo.ImageSurface.create_from_png(f)
    return _sprites[rgb]


def car(ctx_, x, y, yaw, rgb, alpha, ring=None):
    """Car sprite at CoG pose (x, y, yaw); ring = colour of a circle drawn around it."""
    px, py = to_px(x, y)
    if ring is not None:
        ctx_.set_source_rgba(*ring, 0.9 * alpha)
        ctx_.set_line_width(3.0)
        ctx_.arc(px, py, 0.45 * ppm * CAR_SCALE, 0, 2 * math.pi)
        ctx_.stroke()
    img = sprite(rgb)
    m = ppm * CAR_SCALE
    k = m * (SPRITE_X1 - SPRITE_X0) / img.get_width()      # image px -> screen px
    ctx_.save()
    ctx_.translate(px, py)
    ctx_.rotate(-yaw)
    ctx_.translate((SPRITE_X0 - LR) * m, -SPRITE_Y1 * m)
    ctx_.scale(k, k)
    pat = cairo.SurfacePattern(img)
    pat.set_filter(cairo.FILTER_GOOD)
    ctx_.set_source(pat)
    ctx_.paint_with_alpha(alpha)
    ctx_.restore()


def text(ctx_, x, y, s, size=17, rgb=(0.1, 0.1, 0.12), bold=False):
    ctx_.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                          cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx_.set_font_size(size)
    ctx_.set_source_rgb(*rgb)
    ctx_.move_to(x, y)
    ctx_.show_text(s)
    return ctx_.text_extents(s)[4]          # x advance


def model_probs(w):
    out = {}
    for k, m in enumerate(models):
        out[m.name] = float(w[pf.model_idx == k].sum())
    return out


def draw(fi, t_idx, fade):
    """fade: 0 while running, 0..1 during the fade-out of the other particles."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W_PX, H_PX)
    c = cairo.Context(surf)
    c.set_source_surface(bg)
    c.paint()
    w = hist_w[t_idx]
    rel = w / w.max()
    order = np.argsort(rel)
    for i in order:
        x, y, yaw = hist_p[t_idx][i]
        a = 0.05 + 0.65 * rel[i] ** 0.6
        if i == best:
            a = a + (0.95 - a) * fade
            car(c, x, y, yaw, COLORS[names[i]], a, COLORS[names[i]] if fade > 0 else None)
        else:
            a *= (1 - fade)
            if a > 0.01:
                car(c, x, y, yaw, COLORS[names[i]], a)
    # opponent: trail + car
    tr = np.array(hist_truth[: t_idx + 1])
    c.set_source_rgba(0.85, 0.1, 0.1, 0.55)
    c.set_line_width(2.5)
    for j, (x, y, _) in enumerate(tr):
        px, py = to_px(x, y)
        (c.move_to if j == 0 else c.line_to)(px, py)
    c.stroke()
    x, y, yaw = hist_truth[t_idx]
    car(c, x, y, yaw, (0.86, 0.12, 0.12), 1.0, (0.86, 0.12, 0.12))

    # title band: title on the left, controller probabilities on the right
    c.set_source_rgb(0.97, 0.97, 0.98)
    c.rectangle(0, 0, W_PX, TOP - 6)
    c.fill()
    grey = (0.35, 0.35, 0.4)
    text(c, 24, 112, f"t = {t_idx * DT:4.2f} s", 36, grey)
    probs = model_probs(w)
    lab_x, bar_x, bar_w = W_PX - 470, W_PX - 245, 150
    for j, m in enumerate(("pure_pursuit", "mpc", "rrt")):
        yy = 34 + j * 52
        text(c, lab_x, yy + 26, NAMES[m], 28, COLORS[m], bold=True)
        c.set_source_rgb(0.86, 0.86, 0.89)
        c.rectangle(bar_x, yy, bar_w, 32)
        c.fill()
        c.set_source_rgb(*COLORS[m])
        c.rectangle(bar_x, yy, bar_w * probs[m], 32)
        c.fill()
        text(c, bar_x + bar_w + 10, yy + 26, f"{probs[m] * 100:.0f}%", 26, (0.2, 0.2, 0.25))
    # bottom band: legend
    c.set_source_rgb(0.97, 0.97, 0.98)
    c.rectangle(0, H_PX - BOT, W_PX, BOT)
    c.fill()
    yb = H_PX - BOT / 2
    car(c, lo[0] + 0.6, hi[1] - (yb - TOP) / ppm, 0.0, (0.86, 0.12, 0.12), 1.0)
    text(c, 18 + 1.15 * ppm, yb + 9, "opponent", 26)
    return surf


tmp = tempfile.mkdtemp()
frames = [(t, 0.0) for t in range(n_frames + 1)]
frames += [(n_frames, (j + 1) / FADE) for j in range(FADE)]
frames += [(n_frames, 1.0)] * HOLD
for fi, (t_idx, fade) in enumerate(frames):
    draw(fi, t_idx, fade).write_to_png(os.path.join(tmp, f"f{fi:04d}.png"))
print("frames:", len(frames), W_PX, "x", H_PX)
pal = os.path.join(tmp, "pal.png")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", os.path.join(tmp, "f%04d.png"),
                "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", os.path.join(tmp, "f%04d.png"),
                "-i", pal, "-lavfi", "paletteuse=dither=sierra2_4a", "-loop", "0", OUT], check=True)
for k in (0, n_frames // 2, n_frames, len(frames) - 1):
    os.replace(os.path.join(tmp, f"f{k:04d}.png"), OUT.replace(".gif", f"_frame{k}.png"))
print("saved", OUT, os.path.getsize(OUT) // 1024, "KB")
