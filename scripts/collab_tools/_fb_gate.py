import glob, sys, numpy as np
for nm in sys.argv[1:]:
    f = glob.glob(rf"D:\inter iit\rith-eval-local\out\{nm}\**\timeseries.npz", recursive=True)
    if not f: print(nm, "no ts"); continue
    z = np.load(f[0]); k0 = int(np.argmax(z["cmd_vx"] > 0.1)); t = z["t"][k0:] - z["t"][k0]
    jv, act, tau, vx = z["jvel"][k0:], z["actions"][k0:], z["tau"][k0:], z["vx"][k0:]
    W, TH = [3, 7, 11, 15], [1, 5, 9, 13]
    for a, b in ((0.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 5), (5, 10), (10, 16)):
        m = (t >= a) & (t < b)
        if not m.any(): continue
        wm = np.abs(jv[m][:, W]).mean(axis=1)
        print(f"{nm:30s} t {a:4.1f}-{b:4.1f}: vx {vx[m].mean():5.2f} | wheel speed mean {wm.mean():5.1f} p10 {np.percentile(wm,10):5.1f} p90 {np.percentile(wm,90):5.1f} | wheel target {np.abs(act[m][:, W]*5).mean():5.1f} | wheel torque {np.abs(tau[m][:, W]).mean():4.1f} Nm, sat {100*z['wheel_sat'][k0:][m].mean():3.0f} % | thigh action std {act[m][:, TH].std(axis=0).mean():.3f} | thigh joint swing std {np.degrees(z['jpos'][k0:][m][:, TH].std(axis=0).mean()):4.1f} deg")
