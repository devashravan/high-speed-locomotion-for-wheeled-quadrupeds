"""ChatGPT round 14 diagnostic: what the front legs do when a front wheel meets a pothole under the forward-high load.
Usage: pothole_diag.py <case dir> [window_s=1.4]
Forward kinematics of the robot MJCF from the logged base pose (px, py, pz, roll, pitch + = nose down, yaw) and joints, every
logged step. Per front wheel: over a pothole?, gap = wheel bottom (centre z - 86 mm) minus the surface under it (deck top,
pothole floor, ramp or ground; bumps ignored, so a negative gap = on a bump or pressing in), calf command
(default + 0.25 * action) vs actual angle, calf torque. Plus pitch and pitch rate. Last `window_s` seconds before the tip."""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

XML_DIR = os.path.expanduser("~/claude_stab/rith/xterra_loco/mjlab/assets/dhav1w/xmls")
DEFAULT = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
SCALE = np.array([0.125, 0.25, 0.25, 0.0] * 4)
R_WHEEL = 0.086
d = sys.argv[1]
win = float(sys.argv[2]) if len(sys.argv) > 2 else 1.4
scene = re.search(r"track (scene_track_\w+\.xml)", open(d + ".log").read()).group(1)
root = ET.parse(os.path.join(XML_DIR, scene)).getroot()
decks, ramps = [], []
for g in root.iter("geom"):
    n = g.get("name", "")
    if re.match(r"uneven\d+_deck_\d+", n):
        px, py, pz = (float(v) for v in g.get("pos").split())
        sx, sy, sz = (float(v) for v in g.get("size").split())
        decks.append((px - sx, px + sx, py - sy, py + sy, 2 * sz))
    if "ramp_in" in n:
        ramps.append(n)
top = max(t for *_, t in decks)
x_deck0 = min(a for a, *_ in decks)


def surface(x, y):
    for xa, xb, ya, yb, t in decks:
        if xa <= x <= xb and ya <= y <= yb:
            return t, t < top - 1e-6
    if x_deck0 - 1.0 <= x < x_deck0:                       # entry ramp (1 m)
        return top * (x - (x_deck0 - 1.0)), False
    if x >= x_deck0:
        return 0.0, True                                   # a gap in the deck with no floor box: the ground
    return 0.0, False


m = mujoco.MjModel.from_xml_path(os.path.join(XML_DIR, "dhav1w.xml"))
dd = mujoco.MjData(m)
names = ["FL", "FR", "RL", "RR"]
parts = ["hip", "thigh", "calf", "wheel"]
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in names for p in parts]
wid = {l: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in ("FL", "FR")}
z = np.load(os.path.join(d, "timeseries.npz"))
met = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
t, pitch = z["t"], np.degrees(z["pitch"])
ok = np.flatnonzero(np.abs(pitch) <= 20)
end = min(int(ok[-1]) + 1, len(t) - 1) if ok.size else len(t) - 1
rate = np.gradient(pitch, t)
print(f"== {os.path.basename(d)} fell={met['fell']} tip at t {t[end]:.2f}  base x {z['px'][end]:.2f}  deck top {top * 100:.0f} cm")
print("  t-tip  pitch  rate | FL: hole gap_mm calf cmd/act  tau | FR: hole gap_mm calf cmd/act  tau | vx")
for k in np.flatnonzero((t >= t[end] - win) & (t <= t[end] + 0.05))[::3]:
    cr, sr = np.cos(z["roll"][k]), np.sin(z["roll"][k])
    cp, sp = np.cos(z["pitch"][k]), np.sin(z["pitch"][k])
    cy, sy = np.cos(z["yaw"][k]), np.sin(z["yaw"][k])
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ \
        np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    dd.qpos[:3] = (z["px"][k], z["py"][k], z["pz"][k])
    dd.qpos[3:7] = q
    dd.qpos[adr] = z["jpos"][k]
    mujoco.mj_kinematics(m, dd)
    row = f"  {t[k] - t[end]:+.2f} {pitch[k]:+6.1f} {rate[k]:+5.0f} |"
    for leg, ci in (("FL", 2), ("FR", 6)):
        wx, wy, wz = dd.xpos[wid[leg]]
        s, hole = surface(wx, wy)
        cmd = DEFAULT[ci] + SCALE[ci] * z["actions"][k, ci]
        row += (f" {'HOLE' if hole else '    '} {1000 * (wz - R_WHEEL - s):+6.0f} {cmd:+.2f}/{z['jpos'][k, ci]:+.2f} "
                f"{z['tau'][k, ci]:+5.1f} |")
    print(row + f" {z['vx'][k]:.2f}")
