import glob, os, sys
import numpy as np
B = [(3, 4), (4, 5), (5, 6), (6, 99)]
TH, KN, W = [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
for lab in ["l0", "l10", "l20"]:
    acc = {b: [] for b in B}
    for d in sorted(glob.glob(f"D:/inter iit/rith-eval-local/out/lp_m14_s*_{lab}_mud_cmax")):
        f = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0]
        z = np.load(f)
        t, vx, a, jp = z["t"], z["vx"], z["actions"], z["jpos"]
        dt = float(np.median(np.diff(t)))
        n = int(round(0.1 / dt)); vs = np.convolve(vx, np.ones(n) / n, mode="same")
        for b in B:
            s = (vs >= b[0]) & (vs < b[1])
            if s.sum() < 20: continue
            # stride Hz from rear-left thigh action zero crossings of its detrended signal
            x = a[s][:, 9] - a[s][:, 9].mean()
            hz = (np.diff(np.sign(x)) != 0).sum() / 2 / (s.sum() * dt)
            acc[b].append((a[s][:, TH].std(0).mean(), a[s][:, KN].std(0).mean(), a[s][:, TH].mean(0)[[0, 2]].mean(), a[s][:, TH].mean(0)[[2, 3]].mean(),
                           jp[s][:, TH].std(0).mean(), hz, float(z["derated"][s].mean()), float(z["power_pos"][s].mean())))
    print("==", lab, " band | act std thigh knee | mean act Fthigh Rthigh | jpos std thigh | stride Hz | derated | power+ W")
    for b in B:
        if acc[b]:
            x = np.mean(acc[b], 0)
            print(f"  {b} | {x[0]:.3f} {x[1]:.3f} | {x[2]:+.3f} {x[3]:+.3f} | {x[4]:.3f} | {x[5]:.2f} | {x[6]:.3f} | {x[7]:.0f}")
