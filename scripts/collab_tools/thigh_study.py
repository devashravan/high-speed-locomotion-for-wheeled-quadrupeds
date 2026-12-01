"""Laptop (1 Dec, the team lead: "deeply analyse these plots ... especially the thigh graphs ... one is underutilising and the
other is over using these thigh motors, we need a middle ground"): how m14 and Robust3 use the thigh and knee motors in the
sprint. Raw 50 Hz logs of the local evaluator (XT_EVAL_WHEEL_LOG=1: per-wheel ground force and position), measured leg
curve, flipped braking limit, steady part (last 5 s).
Per model / command, front and rear legs separately:
  gait        stride rate, share of time a wheel is loaded (duty), share with all four wheels in the air
  speed       body speed = wheel rim speed at the ground + how fast the leg sweeps the axle backwards under the trunk
              (both taken while that wheel is loaded)
  thigh/knee  swing of the joint (deg), |speed| mean / p95 / max, torque rms, share of time at >= 95 % of the limit split
              into driving (torque along the motion) and braking, and into stance / swing; mean positive mechanical
              power per motor against the motor's best power point; where on the speed axis the motor works
  thrust      forward force of the loaded wheel (N), peak vertical load / weight
Usage: python thigh_study.py <label>=<run folder> [...]"""
import glob
import os
import sys

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
R = 0.086
PLATEAU, POLY, NOLOAD = 38.71, (53.34, -0.9759, -0.04997), 24.33


def limit(w, gear=1.0):
    wm = np.abs(w) * gear
    t = np.minimum(PLATEAU, POLY[0] + POLY[1] * wm + POLY[2] * wm * wm)
    return gear * np.where(wm >= NOLOAD, 0.0, np.maximum(t, 0.0))


wgrid = np.linspace(0, NOLOAD, 500)
PBEST = float((limit(wgrid) * wgrid).max())
WBEST = float(wgrid[(limit(wgrid) * wgrid).argmax()])
print(f"thigh motor (measured curve): {PLATEAU} N m up to 9.9 rad/s, zero at {NOLOAD} rad/s; best power {PBEST:.0f} W at {WBEST:.1f} rad/s"
      f" (knee: twice the torque, half the speed, same power)")


def study(lab, folder):
    z = np.load(glob.glob(os.path.join(folder, "**", "timeseries.npz"), recursive=True)[0])
    t = z["t"]
    s = t >= t[-1] - 5.0
    dt = float(np.median(np.diff(t)))
    vx = z["vx"][s]
    F, P, Rb, pb = -z["wheel_force_w"][s], z["wheel_pos_w"][s], z["base_rot"][s], z["base_pos"][s]   # log = force ON the ground
    jv, tau, jp = z["jvel"][s], z["tau"][s], z["jpos"][s]
    yaw = z["yaw"][s]
    hx = np.stack((np.cos(yaw), np.sin(yaw)), axis=1)
    mass = float(np.median(z["grf_total"][s])) / 9.81 if False else 33.0
    load = F[:, :, 2] > 20.0                                    # wheel loaded
    air4 = float((~load).all(axis=1).mean())
    # stride rate from the rear-left wheel's touch-downs
    td = np.where(~load[:-1, 2] & load[1:, 2])[0]
    hz = (len(td) - 1) / ((td[-1] - td[0]) * dt) if len(td) > 2 else float("nan")
    print(f"\n=== {lab}: body speed {vx.mean():.2f} m/s (peak {z['vx'].max():.2f}), stride {hz:.2f} per s, stride length {vx.mean() / hz:.2f} m,"
          f" all four wheels in the air {100 * air4:.0f} % of the time, vertical load peak {F[:, :, 2].sum(axis=1).max() / (mass * 9.81):.1f} x weight")
    # axle position in the trunk frame and its fore-aft speed
    rel = np.einsum("tij,tkj->tki", np.transpose(Rb, (0, 2, 1)), P - pb[:, None, :])          # [T, 4, 3] in the base frame
    vrel = np.gradient(rel[:, :, 0], dt, axis=0)
    rows = []
    for grp, legs in (("front", (0, 1)), ("rear", (2, 3))):
        duty = float(load[:, legs].mean())
        rim, sweep, thrust = [], [], []
        for k in legs:
            m = load[:, k]
            wj = 4 * k + 3
            rim.append(np.abs(jv[m, wj]).mean() * R)
            sweep.append(-vrel[m, k].mean())
            thrust.append((F[m, k, :2] * hx[m]).sum(axis=1).mean())
        print(f"  {grp} legs: wheel loaded {100 * duty:.0f} % of the time | while loaded: rim speed {np.mean(rim):.2f} m/s + leg sweeps the axle back at"
              f" {np.mean(sweep):.2f} m/s = {np.mean(rim) + np.mean(sweep):.2f} | forward push {np.mean(thrust):+.0f} N per loaded wheel")
        for jn, off, gear in (("thigh", 1, 1.0), ("knee", 2, 2.0)):
            st = {k: [] for k in ("swing", "wmean", "wp95", "wmax", "trms", "on", "on_drive", "on_brake", "on_st", "on_sw", "ppos", "pneg",
                                  "ppos_st", "ppos_sw", "util", "w_at_work", "share_fast", "tau_st", "w_st")}
            for k in legs:
                j = 4 * k + off
                w, tq, q, m = jv[:, j], tau[:, j], jp[:, j], load[:, k]
                lim = np.maximum(limit(w, gear), 1e-6)
                on = np.abs(tq) >= 0.95 * lim
                drive = tq * w > 0
                p = tq * w
                st["swing"].append(np.degrees(np.percentile(q, 98) - np.percentile(q, 2)))
                st["wmean"].append(np.abs(w).mean()); st["wp95"].append(np.percentile(np.abs(w), 95)); st["wmax"].append(np.abs(w).max())
                st["trms"].append(np.sqrt((tq ** 2).mean()))
                st["on"].append(on.mean()); st["on_drive"].append((on & drive).mean()); st["on_brake"].append((on & ~drive).mean())
                st["on_st"].append((on & m).mean()); st["on_sw"].append((on & ~m).mean())
                st["ppos"].append(np.maximum(p, 0).mean()); st["pneg"].append(np.minimum(p, 0).mean())
                st["ppos_st"].append((np.maximum(p, 0) * m).mean()); st["ppos_sw"].append((np.maximum(p, 0) * ~m).mean())
                st["util"].append((np.abs(tq) / lim).clip(0, 1.5).mean())
                pw = np.maximum(p, 0)
                st["w_at_work"].append((np.abs(w) * pw).sum() / max(pw.sum(), 1e-9))          # speed where the positive work is done
                st["share_fast"].append((np.abs(w) * gear > 9.9).mean())                       # time past the corner of the curve
                st["tau_st"].append(np.abs(tq[m]).mean() if m.any() else np.nan); st["w_st"].append(np.abs(w[m]).mean() if m.any() else np.nan)
            a = {k: float(np.mean(v)) for k, v in st.items()}
            print(f"    {jn:5s}: swing {a['swing']:4.0f} deg | speed mean {a['wmean']:4.1f} p95 {a['wp95']:4.1f} max {a['wmax']:4.1f} rad/s, past the curve's corner"
                  f" {100 * a['share_fast']:3.0f} % of the time | torque rms {a['trms']:4.1f} N m, mean use {100 * a['util']:3.0f} % of the limit")
            print(f"           at >= 95 % of the limit {100 * a['on']:3.0f} % (driving {100 * a['on_drive']:3.0f}, braking {100 * a['on_brake']:3.0f}; wheel loaded"
                  f" {100 * a['on_st']:3.0f}, in the air {100 * a['on_sw']:3.0f}) | power out {a['ppos']:4.0f} W = {100 * a['ppos'] / PBEST:3.0f} % of best"
                  f" (loaded {a['ppos_st']:3.0f} W, in the air {a['ppos_sw']:3.0f} W), absorbed {a['pneg']:4.0f} W; work done at {a['w_at_work']:4.1f} rad/s")
            rows.append((grp, jn, a))
    w = np.abs(jv[:, [3, 7, 11, 15]])
    print(f"  wheels: speed mean {w.mean():.1f} max {w.max():.1f} rad/s; total mechanical power out (all 16 motors) {np.maximum(tau * jv, 0).sum(axis=1).mean():.0f} W,"
          f" cost of transport {np.maximum(tau * jv, 0).sum(axis=1).mean() / (mass * 9.81 * vx.mean()):.2f}")
    return rows


for arg in sys.argv[1:]:
    lab, folder = arg.split("=", 1)
    study(lab, folder)
