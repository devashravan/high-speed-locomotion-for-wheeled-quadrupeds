"""Mars (4 Dec, m35): whole-tile probe of the rough training columns (obstacles, random_rough, a15_uneven). Prints the
generator source of those sub-terrain classes, then per row ray-casts a 0.2 m grid over +-10 m of the tile centre and reports:
median ground, height above median p98 / max (cm), depth below median p2 / min (cm), share of cells > 1 cm above and
> 1 cm below the median, and the most common non-zero height levels (obstacle heights, 5 mm bins).
Run from ~/claude_stab/m16p with the m34 stage env exported: python <this> <task>"""
import inspect, os, sys
from collections import Counter
import numpy as np
import mujoco

sys.path.insert(0, os.getcwd())
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene

cfg = load_env_cfg(sys.argv[1])
gen = cfg.scene.terrain.terrain_generator
names = list(gen.sub_terrains)
for nm in ("obstacles", "a15_uneven"):
    cl = type(gen.sub_terrains[nm])
    try:
        src = inspect.getsource(cl)
    except Exception as e:  # noqa: BLE001
        src = f"(no source: {e})"
    print(f"===== source of {nm}: {cl.__module__}.{cl.__name__}\n{src[:6000]}\n")
scene = Scene(cfg.scene, "cpu")
m = scene.compile()
d = mujoco.MjData(m)
for j in [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]:
    a = m.jnt_qposadr[j]
    d.qpos[a:a + 7] = [0.0, 0.0, 200.0, 1.0, 0.0, 0.0, 0.0]
mujoco.mj_forward(m, d)
org = scene.terrain.terrain_origins
org = org.cpu().numpy() if hasattr(org, "cpu") else np.asarray(org)
g = np.arange(-10.0, 10.0001, 0.2)
vec = np.array([0.0, 0.0, -1.0])
gid = np.zeros(1, dtype=np.int32)
print("col name           row  ground_m  up_p98_cm up_max_cm  dn_p2_cm dn_min_cm  up>1cm_%  dn>1cm_%  common levels (cm: share %)")
for nm in ("obstacles", "random_rough", "a15_uneven"):
    c = names.index(nm)
    for r in range(org.shape[0]):
        ox, oy, oz = org[r, c]
        H = []
        for dx in g:
            for dy in g:
                p = np.array([ox + dx, oy + dy, oz + 20.0])
                dist = mujoco.mj_ray(m, d, p, vec, None, 1, -1, gid)
                if dist >= 0:
                    H.append(p[2] - dist)
        H = np.asarray(H)
        med = np.median(H)
        u = (H - med) * 100.0
        lv = Counter(np.round(u[np.abs(u) > 1.0] * 2) / 2).most_common(4)
        print(f"  {c} {nm:14s} {r:3d}  {med:7.3f}  {np.percentile(u, 98):8.1f} {u.max():8.1f}  {np.percentile(u, 2):8.1f} {u.min():8.1f}"
              f"  {100 * (u > 1).mean():7.1f}  {100 * (u < -1).mean():7.1f}  "
              + " ".join(f"{k:+.1f}:{100 * v / len(u):.0f}" for k, v in lv))
