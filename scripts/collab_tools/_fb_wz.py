import glob, sys, numpy as np
for nm in sys.argv[1:]:
    f = glob.glob(rf"D:\inter iit\rith-eval-local\out\{nm}\**\timeseries.npz", recursive=True)
    if not f: print(nm, "no ts"); continue
    z = np.load(f[0]); k0 = int(np.argmax(z["cmd_vx"] > 0.1)); t = z["t"][k0:] - z["t"][k0]
    wz, vx, py, yaw = z["cmd_wz"][k0:], z["vx"][k0:], z["py"][k0:], z["yaw"][k0:]
    for a, b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16)):
        m = (t >= a) & (t < b)
        if m.any(): print(f"{nm:32s} t {a:2d}-{b:2d} s: vx {vx[m].mean():5.2f} | yaw command mean {wz[m].mean():+.3f} |wz| mean {np.abs(wz[m]).mean():.3f} p90 {np.percentile(np.abs(wz[m]),90):.3f} share |wz|>0.1 {100*(np.abs(wz[m])>0.1).mean():3.0f} % | side offset {py[m].mean():+.2f} m  heading {np.degrees(yaw[m]-yaw[0]).mean():+.1f} deg")
