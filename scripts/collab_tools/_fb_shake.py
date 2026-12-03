import glob, sys, numpy as np
for nm in sys.argv[1:]:
    f = glob.glob(rf"D:\inter iit\rith-eval-local\out\{nm}\**\timeseries.npz", recursive=True)
    if not f: print(nm, "no ts"); continue
    z = np.load(f[0]); k0 = int(np.argmax(z["cmd_vx"] > 0.1)); t = z["t"][k0:] - z["t"][k0]; dt = float(np.median(np.diff(t)))
    q = np.abs(np.gradient(z["roll"][k0:], dt)) + np.abs(np.gradient(z["pitch"][k0:], dt)); vx = z["vx"][k0:]
    # the policy's shake measure: largest value over the last 6 frames
    q6 = np.array([q[max(0, i - 5):i + 1].max() for i in range(len(q))])
    wm = np.abs(z["jvel"][k0:][:, [3, 7, 11, 15]]).mean(axis=1)
    for a, b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16)):
        m = (t >= a) & (t < b)
        if m.any(): print(f"{nm:34s} t {a:2d}-{b:2d} s: vx {vx[m].mean():5.2f}  wheel {wm[m].mean():5.1f} rad/s  shake Q(6 frames) mean {q6[m].mean():.2f} p10 {np.percentile(q6[m],10):.2f} p90 {np.percentile(q6[m],90):.2f} rad/s")
