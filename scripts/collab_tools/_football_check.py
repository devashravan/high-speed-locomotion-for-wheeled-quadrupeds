import sys
sys.path.insert(0, r"D:\inter iit\rith-eval-local\scripts")
import numpy as np, mujoco
import _track_builder as tb
for ev in (0.010, 0.020, 0.035):
    tr = tb.build_track(tb.TrackCfg(terrains=("football",), length=105.0, runup=3.0, width=4.0, height=ev, seed=0))
    m = mujoco.MjModel.from_xml_path(str(tb.write_track(tr))); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    print(f"evenness {ev*1000:.0f} mm:", {k.replace("football_", ""): round(v, 1) for k, v in tr.heights.items() if k != "football"})
    gid = np.zeros(1, dtype=np.int32)
    ray = lambda x, y: round(1000 * (1.0 - mujoco.mj_ray(m, d, np.array([x, y, 1.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)), 1)
    print("   height mm along y = 0.6 at x = -1, 1, 2.9, 3.5, 4.5, 6, 20, 60, 100, 104:", [ray(x, 0.6) for x in (-1, 1, 2.9, 3.5, 4.5, 6, 20, 60, 100, 104)])
    print("   across at x = 50 (y = -1.9, -1, 0, 1, 1.9):", [ray(50.0, y) for y in (-1.9, -1.0, 0.0, 1.0, 1.9)])
    xs = np.arange(5, 103, 0.05); prof = np.array([ray(x, 0.6) for x in xs]) / 1000
    print(f"   line y = 0.6, 5-103 m: mean {1000*prof.mean():.1f} mm, std {1000*prof.std():.1f} mm, min {1000*prof.min():.1f}, max {1000*prof.max():.1f}")
