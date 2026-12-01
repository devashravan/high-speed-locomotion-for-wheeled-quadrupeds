import sys, time
sys.path.insert(0, r"D:\inter iit\rith-eval-local\scripts")
import numpy as np, mujoco
import _track_builder as tb
for ev in (0.010, 0.020, 0.035):
    t0 = time.time()
    tr = tb.build_track(tb.TrackCfg(terrains=("football",), length=105.0, runup=3.0, width=4.0, height=ev, seed=0))
    m = mujoco.MjModel.from_xml_path(str(tb.write_track(tr))); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    print(f"grade {ev*1000:.0f} mm:", {k.replace("football_", ""): (round(v, 1) if isinstance(v, float) else v) for k, v in tr.heights.items() if k != "football"}, f"geoms {m.ngeom}, {time.time()-t0:.1f} s")
    gid = np.zeros(1, dtype=np.int32)
    ray = lambda x, y: 1000 * (1.0 - mujoco.mj_ray(m, d, np.array([x, y, 1.0]), np.array([0, 0, -1.0]), None, 1, -1, gid))
    xs = np.arange(6, 103, 0.05); prof = np.array([ray(x, 0.6) for x in xs])
    g = tb.straightedge_gap(prof / 1000, 0.05)
    print(f"   by ray along y = 0.6: height mean {prof.mean():.1f} mm, std {prof.std():.1f}, max {prof.max():.1f}; straightedge gap p95 {1000*np.percentile(g,95):.1f} mm; run-up height at x = 1, 2.9: {ray(1,0.6):.2f}, {ray(2.9,0.6):.2f}")
