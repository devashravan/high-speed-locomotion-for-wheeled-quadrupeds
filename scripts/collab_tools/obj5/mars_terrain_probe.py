"""Mars (4 Dec, m35 plan): what is on each TRAINING terrain tile? Builds the m34 task's scene as training does (export the
vars of train/stages/m34.env first), prints the terrain generator (columns = sub-terrains in order, rows = difficulty),
then ray-casts a 0.1 m grid over the central 5 x 5 m of every tile (robot parked far above) and reports per column and
row: plane-fit tilt (deg), detrended height p2-p98 range (cm), max height above the tile's 10th-percentile ground (cm),
and the share of grid points more than 2 cm above that ground (bump / block cover).
Run from ~/claude_stab/m16p: python <this> <task>"""
import os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.getcwd())
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene

TASK = sys.argv[1]
cfg = load_env_cfg(TASK)
gen = cfg.scene.terrain.terrain_generator
names = list(gen.sub_terrains)
print("task", TASK)
print("generator: rows", gen.num_rows, "cols", gen.num_cols, "size", gen.size, "curriculum", gen.curriculum,
      "difficulty", gen.difficulty_range)
for i, (k, v) in enumerate(gen.sub_terrains.items()):
    r = repr(v)
    print(f"  col {i} {k}: {r[:600]}")
scene = Scene(cfg.scene, "cpu")
m = scene.compile()
d = mujoco.MjData(m)
free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
for j in free:
    a = m.jnt_qposadr[j]
    d.qpos[a:a + 7] = [0.0, 0.0, 200.0, 1.0, 0.0, 0.0, 0.0]
mujoco.mj_forward(m, d)
terr = scene.terrain if hasattr(scene, "terrain") else scene["terrain"]
org = terr.terrain_origins
org = org.cpu().numpy() if hasattr(org, "cpu") else np.asarray(org)
print("terrain_origins", org.shape)
g = np.arange(-2.5, 2.5001, 0.1)
vec = np.array([0.0, 0.0, -1.0])
gid = np.zeros(1, dtype=np.int32)
rows = []
for c in range(org.shape[1]):
    for r in range(org.shape[0]):
        ox, oy, oz = org[r, c]
        H = np.full((g.size, g.size), np.nan)
        for i, dx in enumerate(g):
            for k, dy in enumerate(g):
                pnt = np.array([ox + dx, oy + dy, oz + 20.0])
                dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, -1, gid)
                if dist >= 0:
                    H[i, k] = pnt[2] - dist
        ok = np.isfinite(H)
        X, Y = np.meshgrid(g, g, indexing="ij")
        A = np.c_[X[ok], Y[ok], np.ones(ok.sum())]
        coef, *_ = np.linalg.lstsq(A, H[ok], rcond=None)
        tilt = np.degrees(np.arctan(np.hypot(coef[0], coef[1])))
        res = H[ok] - A @ coef
        base = np.percentile(H[ok], 10)
        above = H[ok] - base
        rows.append((c, r, tilt, 100 * (np.percentile(res, 98) - np.percentile(res, 2)), 100 * above.max(),
                     100 * float((above > 0.02).mean()), ok.mean()))
print("col name            row  tilt_deg  detr_p2p98_cm  max_above_p10_cm  cover>2cm_%  hit_%")
for c, r, t, rg, mx, cov, hit in rows:
    print(f"  {c:2d} {names[c] if c < len(names) else '?':16s} {r:3d}  {t:7.2f}  {rg:12.1f}  {mx:15.1f}  {cov:10.1f}  {100 * hit:5.1f}")
