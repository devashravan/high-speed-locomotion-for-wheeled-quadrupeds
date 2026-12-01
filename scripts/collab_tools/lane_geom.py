"""Local (30 Nov, no training): geometry check of the "different lanes" idea on the real collision model.
For the left side: put the front-left leg in a swept-back / straightened pose and the rear-left leg in a reached-forward
pose, scan the fore-aft axle distance by straightening the front knee, and report for each (front hip, rear hip) offset
the smallest distance between any FL-leg collision geom and any RL-leg collision geom, and which pair it is.
Usage: python lane_geom.py <dhav1w.xml>"""
import sys

import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)


def body_tree(root):
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root)]
    ch = True
    while ch:
        ch = False
        for b in range(m.nbody):
            if m.body_parentid[b] in ids and b not in ids:
                ids.append(b); ch = True
    return ids


def coll_geoms(prefix):
    root = None
    for b in range(m.nbody):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if n.startswith(prefix) and (root is None):
            root = n
    ids = body_tree(root)
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in ids and (m.geom_contype[g] or m.geom_conaffinity[g])]


FL, RL = coll_geoms("FL_"), coll_geoms("RL_")
gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"   # noqa: E731
print("FL collision geoms:", [gname(g) for g in FL])
print("RL collision geoms:", [gname(g) for g in RL])
jid = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]    # noqa: E731
J = {n: jid(n) for n in ("FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint")}
for n in J:
    r = m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    print(f"  {n}: range {r[0]:+.3f} .. {r[1]:+.3f}")
wid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, s + "_wheel") for s in ("FL", "RL")}


def pose(fh, ft, fc, rh, rt, rc):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.6
    d.qpos[3:7] = [1, 0, 0, 0]
    for n, v in zip(J, (fh, ft, fc, rh, rt, rc)):
        d.qpos[J[n]] = v
    mujoco.mj_forward(m, d)
    pf, pr = d.xpos[wid["FL"]], d.xpos[wid["RL"]]
    best, pair = 1e9, None
    fromto = np.zeros(6)
    for a in FL:
        for b in RL:
            dist = mujoco.mj_geomDistance(m, d, a, b, 1.0, fromto)
            if dist < best:
                best, pair = dist, (gname(a), gname(b))
    return best, pair, pf - pr


# Rear leg reached forward (thigh small, knee fairly straight), front leg swept back; scan the front knee from folded
# to straight. Angles from the sprint traces: front thigh up to ~1.3 at the end of stance, rear thigh down to ~0.3.
print("\nhip offsets (rad, + = outward): smallest FL-RL collision distance while the front knee straightens")
print("  fh     rh    | lateral wheel offset mm | min over scan of the clearance mm (pair) | axle xz distance mm there")
for fh, rh in ((0, 0), (-0.05, 0.05), (-0.075, 0.075), (-0.10, 0.10), (0, 0.15), (-0.15, 0), (-0.15, 0.15), (0.10, -0.10)):
    worst, wp, wx, lat = 1e9, None, None, None
    for ft in np.linspace(0.9, 1.6, 15):
        for fc in np.linspace(-1.6, -0.5, 23):
            for rt in (0.2, 0.4, 0.6):
                for rc in (-0.9, -1.2, -1.5):
                    c, p, dv = pose(fh, ft, fc, rh, rt, rc)
                    if c < worst:
                        worst, wp, wx, lat = c, p, float(np.hypot(dv[0], dv[2])), float(dv[1])
    print(f"  {fh:+.3f} {rh:+.3f} | {abs(lat)*1000:6.1f} | {worst*1000:+7.1f} ({wp[0]} / {wp[1]}) | {wx*1000:6.1f}")

print("\nclearance as the axles approach in the same plane heights (front knee scan at ft 1.3, rear rt 0.3 rc -1.0):")
for fh, rh in ((0, 0), (-0.075, 0.075), (-0.10, 0.10), (0, 0.15)):
    row = []
    for fc in np.linspace(-1.6, -0.5, 12):
        c, p, dv = pose(fh, 1.3, fc, rh, 0.3, -1.0)
        row.append(f"{np.hypot(dv[0], dv[2])*1000:4.0f}:{c*1000:+5.0f}{'w' if 'wheel' in p[0] and 'wheel' in p[1] else 'c'}")
    print(f"  fh {fh:+.3f} rh {rh:+.3f} | axle distance : clearance (w = wheel-wheel pair, c = another pair) | " + " ".join(row))
