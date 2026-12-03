import glob, os, sys, numpy as np
PLATEAU, POLY, NOLOAD = 38.71, (53.34, -0.9759, -0.04997), 24.33
def limit(w):
    wm = np.abs(w); t = np.minimum(PLATEAU, POLY[0] + POLY[1] * wm + POLY[2] * wm * wm)
    return np.where(wm >= NOLOAD, 0.0, np.maximum(t, 0.0))
for arg in sys.argv[1:]:
    lab, folder = arg.split("=", 1)
    z = np.load(glob.glob(os.path.join(folder, "**", "timeseries.npz"), recursive=True)[0])
    t = z["t"]; s = t >= t[-1] - 5.0; dt = float(np.median(np.diff(t)))
    jv, tau, jp, F = z["jvel"][s], z["tau"][s], z["jpos"][s], -z["wheel_force_w"][s]
    load = F[:, :, 2] > 20.0
    q = jp[:, 9] - jp[:, 9].mean(); sp = np.abs(np.fft.rfft(q * np.hanning(len(q)))); fr = np.fft.rfftfreq(len(q), dt)
    hz = fr[1:][sp[1:].argmax()]
    print(f"== {lab}: stride rate from the rear-left thigh angle {hz:.2f} per s -> stride length {z['vx'][s].mean() / hz:.2f} m, stance time front {load[:, :2].mean() / hz * 1000:.0f} ms rear {load[:, 2:].mean() / hz * 1000:.0f} ms")
    for grp, legs in (("front", (0, 1)), ("rear", (2, 3))):
        for jn, off in (("thigh", 1), ("knee", 2)):
            A = {k: [] for k in ("w_st", "t_st", "use_st", "p_st", "w_sw", "t_sw", "use_sw", "dir")}
            for k in legs:
                j = 4 * k + off; w, tq, m = jv[:, j], tau[:, j], load[:, k]
                lim = np.maximum(limit(w * (2.0 if off == 2 else 1.0)) * (2.0 if off == 2 else 1.0), 1e-6)
                A["w_st"].append(np.abs(w[m]).mean()); A["t_st"].append(np.abs(tq[m]).mean()); A["use_st"].append((np.abs(tq[m]) / lim[m]).clip(0, 1.5).mean())
                A["p_st"].append((tq[m] * w[m]).mean()); A["dir"].append(np.sign(w[m]).mean())
                A["w_sw"].append(np.abs(w[~m]).mean()); A["t_sw"].append(np.abs(tq[~m]).mean()); A["use_sw"].append((np.abs(tq[~m]) / lim[~m]).clip(0, 1.5).mean())
            a = {k: float(np.mean(v)) for k, v in A.items()}
            print(f"   {grp:5s} {jn:5s} | wheel loaded: speed {a['w_st']:4.1f} rad/s, torque {a['t_st']:4.1f} N m = {100 * a['use_st']:3.0f} % of the limit there, power {a['p_st']:+5.0f} W | in the air: speed {a['w_sw']:4.1f} rad/s, torque {a['t_sw']:4.1f} N m = {100 * a['use_sw']:3.0f} % of the limit")
