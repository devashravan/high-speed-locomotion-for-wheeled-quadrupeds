"""Gear-3 step 0 (4 Dec): where and when the same-side wheel gap is smallest.
The evaluator's gate (eval_obj4.py l.428-431) = min over the WHOLE episode of the 3D distance between the FL and RL wheel
body centres (and FR-RR), sampled at 50 Hz. Here at physics rate from sub.npz (axle_p = wheel centre, world frame):
global minimum + time + phase (launch < T0 s / sprint), components (fore-aft along the trunk x axis, lateral, vertical),
each axle's fore-aft offset from its own hip at that instant, contact state of the two wheels; per-stride minima in the
sprint (median / p5) and the share of strides whose minimum happens with the front wheel in stance.
Usage: python gap_audit.py <run dir> [...] [--t0 6]"""
import os, sys
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith("--")]
T0 = float(sys.argv[sys.argv.index("--t0") + 1]) if "--t0" in sys.argv else 6.0
for d in args:
    z = np.load(os.path.join(d, "sub.npz"), allow_pickle=True)
    t = z["t"]; ap = z["axle_p"]; hp = z["hip_p"]; R = z["base_R"]; F = z["F"]; bv = z["base_v"]
    dt = float(np.median(np.diff(t)))
    k = max(1, int(round(0.025 / dt)))
    Fs = np.stack([np.convolve(F[:, i, 2], np.ones(k) / k, mode="same") for i in range(4)], axis=1)
    con = Fs > 20.0
    ex = R[:, :, 0]; ey = R[:, :, 1]; ez = R[:, :, 2]           # trunk axes in world
    print(f"== {os.path.relpath(d)}  ({t[0]:.1f}-{t[-1]:.1f} s)")
    i50 = np.arange(0, len(t), max(1, int(round(0.02 / dt))))  # 50 Hz like the gate
    for side, (f, r) in (("left FL-RL", (0, 2)), ("right FR-RR", (1, 3))):
        dv = ap[:, f] - ap[:, r]
        g = np.linalg.norm(dv, axis=1)
        j = int(np.argmin(g)); j50 = i50[np.argmin(g[i50])]
        comp = lambda jj: (np.dot(dv[jj], ex[jj]), np.dot(dv[jj], ey[jj]), np.dot(dv[jj], ez[jj]))
        def off(jj, leg):   # axle fore-aft offset from its hip along trunk x
            return float(np.dot(ap[jj, leg] - hp[jj, leg], ex[jj]))
        cx, cy, cz = comp(j)
        print(f"   {side}: min {1000 * g[j]:.0f} mm at t {t[j]:.2f} s ({'launch' if t[j] < t[0] + T0 else 'sprint'}, vx {bv[j, 0]:.2f})"
              f" [50 Hz gate sample {1000 * g[j50]:.0f} mm at {t[j50]:.2f}] | fore-aft {1000 * cx:.0f} lat {1000 * cy:+.0f} vert {1000 * cz:+.0f} mm"
              f" | front axle {1000 * off(j, f):+.0f} mm from its hip ({'stance' if con[j, f] else 'swing'}),"
              f" rear axle {1000 * off(j, r):+.0f} mm ({'stance' if con[j, r] else 'swing'})")
        m = t >= t[0] + T0
        if m.sum() > 1000:
            gm = g[m]; cm = con[m]
            # per-stride minima: split at front-wheel touchdowns
            tdm = np.where(np.diff(cm[:, f].astype(int)) == 1)[0]
            mins, fst, lat = [], [], []
            for a, b in zip(tdm[:-1], tdm[1:]):
                jj = a + int(np.argmin(gm[a:b]))
                mins.append(gm[jj]); fst.append(cm[jj, f])
                lat.append(np.dot(dv[m][jj], ey[m][jj]))
            mins = np.array(mins)
            if len(mins):
                print(f"      sprint: {len(mins)} strides, per-stride min median {1000 * np.median(mins):.0f} p5 {1000 * np.percentile(mins, 5):.0f}"
                      f" min {1000 * mins.min():.0f} mm; front wheel in stance at the stride minimum {100 * np.mean(fst):.0f} %;"
                      f" lateral offset at the minimum median {1000 * np.median(lat):+.0f} mm")
