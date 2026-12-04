"""Objective 5 (4 Dec): how hard the leg motors already work in the sprint (m22, wheel max 40, existing trace) and the
leg geometry. Usage: python leg_use.py [timeseries.npz]"""
import sys
import numpy as np
import mujoco

f = sys.argv[1] if len(sys.argv) > 1 else r"D:\inter iit\collab\obj4\det_runs\const3_s200\timeseries.npz"
z = np.load(f)
k = z["vx"] > 6.3
jv, tau = z["jvel"][k], z["tau"][k]
print(f"sprint ticks {int(k.sum())}, mean vx {z['vx'][k].mean():.2f}")
for nm, cols, nl, st in (("front thigh", [1, 5], 19.03, 40), ("rear thigh", [9, 13], 19.03, 40),
                         ("front knee", [2, 6], 9.52, 80), ("rear knee", [10, 14], 9.52, 80), ("hip side", [0, 4, 8, 12], 19.03, 40)):
    w = np.abs(jv[:, cols]); t = np.abs(tau[:, cols]); pw = jv[:, cols] * tau[:, cols]
    lim = st * np.clip(1.0 - w / nl, 0.0, None)                       # linear motoring limit at this speed
    drive = pw > 0
    use = (t[drive] / np.maximum(lim[drive], 1e-6))
    print(f"{nm:12s} speed p50 {np.percentile(w, 50):5.1f} p90 {np.percentile(w, 90):5.1f} max {w.max():5.1f} (no-load {nl}) | "
          f"torque p50 {np.percentile(t, 50):4.0f} p90 {np.percentile(t, 90):4.0f} (stall {st}) | "
          f"power per joint: mean positive {np.clip(pw, 0, None).mean():4.0f} W, peak {pw.max():4.0f} W, max possible {st * nl / 4:.0f} W | "
          f"share of driving time above 90 % of the linear limit {100 * (use > 0.9).mean():.0f} %")
wc = [3, 7, 11, 15]
legs = [i for i in range(16) if i % 4 != 3]
allp = jv * tau
print(f"positive mechanical power: legs {np.clip(allp[:, legs], 0, None).sum(1).mean():.0f} W, wheels {np.clip(allp[:, wc], 0, None).sum(1).mean():.0f} W; "
      f"negative (braking) legs {np.clip(allp[:, legs], None, 0).sum(1).mean():.0f} W")
mg = 22.914 * 9.81
print(f"ground force / weight: mean {z['grf_total'][k].mean() / mg:.2f}, max {z['grf_total'][k].max() / mg:.2f}; one foot max {z['grf_foot_max'][k].max() / mg:.2f}")
m = mujoco.MjModel.from_xml_path(r"D:\inter iit\rith-eval-local\xterra_loco\mjlab\assets\dhav1w\xmls\dhav1w.xml")
for b in ("FL_hip", "FL_thigh", "FL_calf", "FL_wheel", "RL_thigh", "RL_calf", "RL_wheel"):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
    print(f"{b:9s} position in parent {np.round(m.body_pos[i], 3)}  mass {m.body_mass[i]:.2f} kg")
print(f"total mass {m.body_mass.sum():.2f} kg")
