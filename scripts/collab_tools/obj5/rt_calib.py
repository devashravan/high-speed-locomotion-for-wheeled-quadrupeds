"""Objective 5 step 1: calibrate the rear late-swing trigger from g1 baseline runs (policy input dumped + sub.npz).
For every rear touchdown (from rt_events), look at the 50 Hz policy ticks before it and print, per tick offset, the
median of what the wrapper could see: hip-axle angle from the observed joint angles (planar FK in the trunk frame,
+ = axle ahead of the hip), its rate, and the knee load cue e_c = q_rel_knee - 0.25 a_knee (PD tracking error).
Usage: python rt_calib.py <run dir> [...]"""
import glob, os, sys
import numpy as np
import rt_events as E

L1, L2 = 0.250, 0.2209
DEF = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
H = 6


def obs_series(X):
    jp = X[:, 54:150].reshape(-1, H, 16)[:, -1] + DEF            # absolute joint angles, newest frame
    jv = X[:, 150:246].reshape(-1, H, 16)[:, -1] / 0.05
    la = X[:, 246:342].reshape(-1, H, 16)[:, -1]
    return jp, jv, la


def phi_of(th, kn):
    x = -L1 * np.sin(th) - L2 * np.sin(th + kn)
    z = -L1 * np.cos(th) - L2 * np.cos(th + kn)
    return np.arctan2(x, -z), np.hypot(x, z)


for run in sys.argv[1:]:
    ts = np.load(glob.glob(os.path.join(run, "**", "timeseries.npz"), recursive=True)[0])
    X = ts["net_in"]
    t = ts["t"]
    jp, jv, la = obs_series(X)
    ev = [r for r in E.events(run) if r["wheel"] in ("RL", "RR") and r["vx"] > 5.5]
    rows = {k: [] for k in range(-8, 3)}
    for r in ev:
        leg = 2 if r["wheel"] == "RL" else 3
        it, ik = 4 * leg + 1, 4 * leg + 2
        k0 = int(np.searchsorted(t, r["t"]))
        for d in rows:
            k = k0 + d
            if 0 <= k < len(t):
                ph, ln = phi_of(jp[k, it], jp[k, ik])
                ph2, _ = phi_of(jp[k, it] + 0.01 * jv[k, it], jp[k, ik] + 0.01 * jv[k, ik])
                ec = (jp[k, ik] - DEF[ik]) - 0.25 * la[k, ik]
                rows[d].append((ph, (ph2 - ph) / 0.01, ec, jv[k, it], la[k, it] * 0.25 + DEF[it] - jp[k, it]))
    print(os.path.basename(run), "rear touchdowns", len(ev), "(tick offset relative to the first tick at/after onset)")
    print("  tick   phi(rad)  phidot(rad/s)  e_knee(rad)  thigh_vel  thigh_target-pos")
    for d, v in rows.items():
        if v:
            a = np.array(v)
            print(f"  {d:+3d}   {np.median(a[:, 0]):+.3f}    {np.median(a[:, 1]):+6.2f}       {np.median(a[:, 2]):+.3f}     {np.median(a[:, 3]):+6.2f}    {np.median(a[:, 4]):+.3f}")
