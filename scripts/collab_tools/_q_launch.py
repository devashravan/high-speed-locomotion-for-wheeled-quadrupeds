import glob, os
import numpy as np
for lab in ["l0", "l10"]:
    print("==", lab, "band | Q median p90 (no sensor noise) | share Q>1.1 | Q>1.5 | acc when Q<med  acc when Q>med")
    rows = {}
    for d in sorted(glob.glob(f"D:/inter iit/rith-eval-local/out/lp_m14_s*_{lab}_mud_cmax")):
        z = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
        t, vx = z["t"], z["vx"]; dt = float(np.median(np.diff(t)))
        rr = np.gradient(np.unwrap(z["roll"]), t); pr = np.gradient(np.unwrap(z["pitch"]), t)
        q1 = np.abs(rr) + np.abs(pr)
        Q = np.array([q1[max(0, i - 5):i + 1].max() for i in range(len(q1))])
        n = int(round(0.1 / dt)); vs = np.convolve(vx, np.ones(n) / n, mode="same"); acc = np.gradient(vs, t)
        k0 = int(np.argmax(z["cmd_vx"] > 0.1))
        for b in [(0, 2), (2, 3), (3, 3.5), (3.5, 4), (4, 4.5), (4.5, 5), (5, 6), (6, 99)]:
            k1 = int(np.argmax(vs[k0:] >= b[0])) + k0; k2 = int(np.argmax(vs[k0:] >= b[1])) + k0 if (vs[k0:] >= b[1]).any() else len(vs)
            s = slice(k1, k2)
            rows.setdefault(b, []).append((Q[s], acc[s]))
    for b, L in rows.items():
        Q = np.concatenate([x[0] for x in L]); A = np.concatenate([x[1] for x in L]); m = np.median(Q)
        print(f"  {b} | {m:.2f} {np.percentile(Q, 90):.2f} | {(Q > 1.1).mean():.2f} | {(Q > 1.5).mean():.2f} | {A[Q < m].mean():+.2f}  {A[Q >= m].mean():+.2f}")
