"""Laptop (1 Dec, team lead after watching the (5, 0, 1) videos: "i want my model to lift its feet slightly more, not as
much as [the teammate] model ... a middle ground"). How high and how long does each wheel leave the ground?
From the saved time series of evaluator runs (flat ground): forward kinematics of the four wheel centres with the trunk
pose, clearance = wheel centre height - wheel radius (0.086 m). Steady window: from GL_T0 s after the command.
Per run: trunk speed / yaw rate reached, lateral acceleration v x wz, per wheel the swing height (95th percentile and
largest clearance), the share of time off the ground (clearance > 10 mm), the number of lifts per second; stride
frequency (thigh angle spectrum), trunk height, mean roll (+ = leaning to the right) and pitch, the widest left-right
wheel spacing front / rear, left and right mean wheel speed.
Usage: python gait_lift.py <label>=<run folder> [...]      env GL_T0=3.0 """
import glob
import os
import sys

import mujoco
import numpy as np

EV = r"D:\inter iit\rith-eval-local"
T0 = float(os.environ.get("GL_T0", "3.0"))
R_WHEEL = 0.086
m = mujoco.MjModel.from_xml_path(os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
FREE = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
QF = int(m.jnt_qposadr[FREE[0]]) if FREE else 0


def quat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2), np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def analyse(path):
    f = glob.glob(os.path.join(path, "**", "timeseries.npz"), recursive=True)
    if not f:
        return None
    z = np.load(f[0])
    t = z["t"]
    k0 = int(np.argmax((np.abs(z["cmd_vx"]) + np.abs(z["cmd_vy"]) + np.abs(z["cmd_wz"])) > 1e-3))
    s = np.nonzero((t - t[k0]) >= T0)[0]
    dt = float(np.median(np.diff(t)))
    clr = np.zeros((len(s), 4))
    lat = np.zeros((len(s), 4))
    for n, k in enumerate(s):
        d.qpos[:] = m.qpos0
        d.qpos[QF:QF + 3] = (0.0, 0.0, z["pz"][k])
        d.qpos[QF + 3:QF + 7] = quat(z["roll"][k], z["pitch"][k], 0.0)
        d.qpos[ADR] = z["jpos"][k]
        mujoco.mj_kinematics(m, d)
        p = np.array([d.xpos[b] for b in WB])
        clr[n] = p[:, 2] - R_WHEEL
        lat[n] = p[:, 1]
    clr = clr - np.percentile(clr, 2, axis=0).clip(max=0.0)        # a wheel resting on the ground reads 0 (tyre sink / height bias)
    air = clr > 0.010
    lifts = (np.diff(air.astype(int), axis=0) == 1).sum(axis=0) / (len(s) * dt)
    th = z["jpos"][s][:, 1] - z["jpos"][s][:, 1].mean()
    sp = np.abs(np.fft.rfft(th * np.hanning(len(th))))
    fr = np.fft.rfftfreq(len(th), dt)
    kf = int(np.argmax(sp[2:]) + 2)
    wq = z["jvel"][s][:, 3::4]
    vx, wz = float(z["vx"][s].mean()), float(z["wz"][s].mean())
    return dict(cmd=(float(z["cmd_vx"][k0 + 5]), float(z["cmd_vy"][k0 + 5]), float(z["cmd_wz"][k0 + 5])), vx=vx, vy=float(z["vy"][s].mean()), wz=wz, alat=vx * wz,
                p95=1000 * np.percentile(clr, 95, axis=0), mx=1000 * clr.max(axis=0), airf=100 * air.mean(axis=0), lifts=lifts, allair=100 * float(air.all(axis=1).mean()),
                f=float(fr[kf]), h=float(z["pz"][s].mean()), roll=float(np.degrees(z["roll"][s]).mean()), pitch=float(np.degrees(z["pitch"][s]).mean()),
                trf=1000 * float((lat[:, 0] - lat[:, 1]).max()), trr=1000 * float((lat[:, 2] - lat[:, 3]).max()),
                wl=float(wq[:, [0, 2]].mean()), wr=float(wq[:, [1, 3]].mean()))


print(f"foot lift from the saved runs, steady window from {T0:g} s after the command; clearance in mm above the ground, per wheel FL FR RL RR")
print("run                 | cmd vx vy wz   | reached vx   wz   v*wz | swing height p95 (largest)         | time off ground %   all four | lifts/s | stride Hz | height  roll  pitch | track F / R | wheel speed L / R")
for a in sys.argv[1:]:
    lab, path = a.split("=", 1)
    r = analyse(path)
    if r is None:
        print(f"{lab:19s} | no result")
        continue
    c = r["cmd"]
    print(f"{lab:19s} | {c[0]:3.1f} {c[1]:3.1f} {c[2]:+4.1f} | {r['vx']:5.2f} {r['wz']:+5.2f} {r['alat']:5.2f} | " + " ".join(f"{a:3.0f}" for a in r["p95"]) + " (" + " ".join(f"{a:3.0f}" for a in r["mx"]) + ") | "
          + " ".join(f"{a:3.0f}" for a in r["airf"]) + f"   {r['allair']:4.0f}    | {r['lifts'].mean():5.1f}   | {r['f']:5.1f}     | {r['h']:.3f} {r['roll']:+5.1f} {r['pitch']:+5.1f} | {r['trf']:3.0f} / {r['trr']:3.0f}   | {r['wl']:5.1f} / {r['wr']:5.1f}")
print("GAIT_LIFT_DONE")
