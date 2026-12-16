import sys, numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
M = sys.argv[1]
S = 1.0
def parts():
    # (file, translation in base_link frame)
    yield "roboracer_chassis.glb", (0, 0, 0), None
    yield "roboracer_accent.stl", (0, 0, 0), "accent"
    yield "roboracer_lidar.glb", (0.266962, 0.000249, 0.121636), None
    yield "roboracer_wheel_rear_left.glb", (-0.000833, 0.130772, 0.051076), None
    yield "roboracer_wheel_rear_right.glb", (0.000833, -0.132075, 0.050856), None
    yield "roboracer_wheel_front_left.glb", (0.321733, 0.132904, 0.051058), None
    yield "roboracer_wheel_front_right.glb", (0.320602, -0.131600, 0.050883), None
def tris(fname, off):
    sc = trimesh.load(f"{M}/{fname}", force="scene")
    out = []
    for name, g in sc.geometry.items():
        T = sc.graph.get(sc.graph.transforms.node_data and [n for n in sc.graph.nodes_geometry if sc.graph[n][1] == name][0])[0]
        g = g.copy(); g.apply_transform(T); g.apply_translation(off)
        try:
            fc = g.visual.to_color().face_colors
        except Exception:
            fc = np.tile([60, 60, 60, 255], (len(g.faces), 1))
        out.append((g.vertices[g.faces], fc / 255.0, g.face_normals))
    return out
for mode in ("body", "accent"):
    fig = plt.figure(figsize=(5.6, 3.6), dpi=100); ax = fig.add_axes([0, 0, 1, 1])
    allp, allc, allz = [], [], []
    for f, off, tag in parts():
        is_acc = tag == "accent"
        for v, fc, n in tris(f, off):
            shade = 0.55 + 0.45 * np.clip(n[:, 2], 0, 1)        # light from above
            if mode == "accent":
                c = np.zeros((len(v), 4)); c[:, :3] = 1.0 if is_acc else 0.0
                c[:, 3] = 1.0 if is_acc else 0.0
                if not is_acc: c[:, 3] = 1.0; c[:, :3] = 0  # occluders black
            else:
                c = fc.copy(); c[:, :3] *= shade[:, None]
                if is_acc: c[:, :3] = 0.5
            allp.append(v[:, :, :2]); allc.append(c); allz.append(v[:, :, 2].mean(1))
    P = np.concatenate(allp); C = np.concatenate(allc); Z = np.concatenate(allz)
    o = np.argsort(Z)
    ax.add_collection(PolyCollection(P[o], facecolors=C[o], edgecolors=C[o], linewidths=0.2))
    ax.set_xlim(-0.08, 0.48); ax.set_ylim(-0.18, 0.18); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(f"{mode}.png", transparent=True); plt.close(fig)
print("ok")
