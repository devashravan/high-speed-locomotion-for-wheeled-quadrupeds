"""Mars (4 Dec, Codex 247): does the TRAINING scene generate and detect the rear calf-hip fold contact?
Builds the m29 task's scene exactly as training does (env vars from train/stages/m29.env must be exported first),
compiles it on the CPU, then for a penetrating evaluator pose (m29 @6399 W34 s1, t 9.172) and a clear pose (t 9.05)
puts the robot in the air, runs mj_forward and reports:
  - every robot-robot contact pair (geom names) and its distance;
  - each scene sensor whose name mentions contact / self / limb / own: its sensordata (native mjSENS_CONTACT);
  - contype / conaffinity of the two geoms, exclude pairs touching them, the filterparent flag.
Run from ~/claude_stab/m16p: python <this> """
import os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.getcwd())
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2"
POSES = {
    "contact_t9.172": [0.1290, 1.1677, -1.9930, 0.0, 0.2082, 0.8662, -1.7672, 0.0, -0.2465, 1.6411, -2.8537, 0.0,
                       0.0877, 1.4359, -1.2350, 0.0],
    "deep_calf-2.90": [0.1290, 1.1677, -1.9930, 0.0, 0.2082, 0.8662, -1.7672, 0.0, -0.2465, 1.6411, -2.90, 0.0,
                       0.0877, 1.4359, -1.2350, 0.0],
    "deep_calf-2.88": [0.1290, 1.1677, -1.9930, 0.0, 0.2082, 0.8662, -1.7672, 0.0, -0.2465, 1.6411, -2.88, 0.0,
                       0.0877, 1.4359, -1.2350, 0.0],
    "clear_t9.05": [-0.0816, 0.8619, -1.7598, 0.0, -0.0188, 1.0293, -2.0411, 0.0, -0.0939, 1.4125, -1.2207, 0.0,
                    -0.0237, 1.2926, -1.7387, 0.0],
}
JN = [f"{l}_{j}" for l in ("FL", "FR", "RL", "RR") for j in ("hip_joint", "thigh_joint", "calf_joint", "wheel_joint")]

cfg = load_env_cfg(TASK)
scene = Scene(cfg.scene, "cpu")
m = scene.compile()
d = mujoco.MjData(m)
gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
print("ngeom", m.ngeom, "nsensor", m.nsensor, "nexclude", m.nexclude,
      "filterparent disabled" if m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT else "filterparent on")
for nm in ("RL_calf_collision3", "RL_hip_collision"):
    ids = [g for g in range(m.ngeom) if gname(g).endswith(nm)]
    for g in ids:
        print(f"  {gname(g)}: contype {m.geom_contype[g]} conaffinity {m.geom_conaffinity[g]} body "
              f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])}")
jid = {}
for n in JN:
    cand = [j for j in range(m.njnt) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").endswith(n)]
    assert len(cand) == 1, (n, cand)
    jid[n] = cand[0]
free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
sens = [s for s in range(m.nsensor) if any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, s) or "").lower()
                                           for k in ("contact", "self", "limb", "own"))]
robot_body0 = m.jnt_bodyid[free[0]]
for pname, q in POSES.items():
    mujoco.mj_resetData(m, d)
    a = m.jnt_qposadr[free[0]]
    d.qpos[a:a + 7] = [0.0, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0]
    for n, v in zip(JN, q):
        d.qpos[m.jnt_qposadr[jid[n]]] = v
    mujoco.mj_forward(m, d)
    print(f"== {pname}: ncon {d.ncon}")
    for c in d.contact[:d.ncon]:
        print(f"   {gname(c.geom1)} | {gname(c.geom2)}  dist {c.dist * 1000:+.1f} mm")
    for s in sens:
        adr, dim = m.sensor_adr[s], m.sensor_dim[s]
        v = d.sensordata[adr:adr + dim]
        if not np.any(np.abs(v) > 0):
            continue
        print(f"   sensor {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, s)}: {np.round(v[:4], 3)}{' ...' if dim > 4 else ''}")
    if os.environ.get("WARP") == "1":
        # the same state through mujoco_warp (training's GPU collision pipeline), options as training applies them
        import warp as wp
        import mujoco_warp as mjwarp
        m2 = m.__copy__() if hasattr(m, "__copy__") else m
        try:
            cfg.sim.mujoco.apply(m2)
        except Exception as e:  # noqa: BLE001
            print("   (sim cfg apply failed:", e, ")")
        with wp.ScopedDevice("cuda:0"):
            mw = mjwarp.put_model(m2)
            try:
                cfg.sim.apply_wp_opt(mw.opt)
            except Exception as e:  # noqa: BLE001
                print("   (wp opt apply failed:", e, ")")
            dw = mjwarp.put_data(m2, d, nworld=1, nconmax=cfg.sim.nconmax, njmax=cfg.sim.njmax)
            mjwarp.forward(mw, dw)
            wp.synchronize()
            n = int(dw.nacon.numpy()[0]) if hasattr(dw, "nacon") else int(np.asarray(dw.ncon.numpy()).sum())
            print(f"   WARP: contacts {n}")
            geoms = dw.contact.geom.numpy()[:n]
            dist = dw.contact.dist.numpy()[:n]
            for (g1, g2), dd in zip(geoms, dist):
                print(f"   WARP {gname(int(g1))} | {gname(int(g2))}  dist {dd * 1000:+.1f} mm")
            sd = dw.sensordata.numpy()[0]
            for s in sens:
                adr, dim = m.sensor_adr[s], m.sensor_dim[s]
                v = sd[adr:adr + dim]
                if np.any(np.abs(v) > 0):
                    print(f"   WARP sensor {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, s)}: {np.round(v[:4], 3)}")
