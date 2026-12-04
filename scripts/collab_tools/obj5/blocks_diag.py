"""Objective 5: why g1 fails the 10 cm blocks course at W 33 (traces from g1_blocks_diag.sh). Per run: end time, distance,
stalls (vx < 0.3 m/s for > 0.5 s: where, how long), mean speed, the gsat gate during stalls, wheel request vs limit,
thigh swing, pitch. Usage: python blocks_diag.py"""
import glob, os
import numpy as np
import torch
import gsat

H = os.path.dirname(os.path.abspath(__file__))
g1 = gsat.GSat(torch.nn.Identity(), 37.0, 0.6, 2.0, 5.0, 0.20, 0.95)
for d in sorted(glob.glob(os.path.join(H, "diag_blocks", "*_s*"))):
    with np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0]) as zz:
        z = {k: zz[k] for k in zz.files}
    t, vx, px = z["t"], z["vx"], z["px"] - z["px"][0]
    if "net_in" in z:
        X = torch.tensor(z["net_in"])
    else:   # the training machine's evaluator copy does not dump the input: rebuild the gate's inputs from the trace
        T_ = len(z["t"])
        DEF = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
        jp = z["jpos"] - DEF
        jv = z["jvel"] * 0.05
        la = np.concatenate([np.zeros((1, 16)), z["actions"][:-1]], 0)
        cmd = np.stack([z["cmd_vx"], z["cmd_vy"], z["cmd_wz"]], 1)
        idx = [np.clip(np.arange(T_) - 5 + k, 0, None) for k in range(6)]
        X = np.zeros((T_, 360), dtype=np.float32)
        for k in range(6):
            X[:, 3 * k:3 * k + 3] = cmd[idx[k]]
            X[:, 54 + 16 * k:54 + 16 * k + 16] = jp[idx[k]]
            X[:, 150 + 16 * k:150 + 16 * k + 16] = jv[idx[k]]
            X[:, 246 + 16 * k:246 + 16 * k + 16] = la[idx[k]]
        X = torch.tensor(X)
    with torch.no_grad():
        s = g1.gate(X).numpy()
    n = min(len(t), len(s))
    t, vx, px, s = t[:n], vx[:n], px[:n], s[:n]
    slow = vx < 0.3
    stalls = []
    i = 0
    while i < n:
        if slow[i] and t[i] > 3.0:
            j = i
            while j < n and slow[j]:
                j += 1
            if t[j - 1] - t[i] > 0.5:
                stalls.append((px[i], t[j - 1] - t[i], float(s[i:j].mean())))
            i = j
        else:
            i += 1
    run = (t > 3.0)
    w = np.abs(z["jvel"][:n, [3, 7, 11, 15]]).mean(1)
    pitch = np.degrees(z["pitch"][:n])
    tot_stall = sum(st[1] for st in stalls)
    print(f"{os.path.basename(d):7s} end {t[-1]:5.1f} s at {px[-1]:5.1f} m | mean speed {vx[run].mean():.2f}, gate on {100 * (s[run] > 0.5).mean():3.0f} % of time | "
          f"stalls {len(stalls)} totalling {tot_stall:4.1f} s, gate during stalls {np.mean([st[2] for st in stalls]) if stalls else float('nan'):.2f} | "
          f"wheel mean {w[run].mean():.1f} rad/s | pitch p5/p95 {np.percentile(pitch[run], 5):+.0f}/{np.percentile(pitch[run], 95):+.0f} deg")
    if stalls and "g1" in d:
        print("         longest stalls (at m, for s, gate):", [(round(a, 1), round(b, 1), round(c, 2)) for a, b, c in sorted(stalls, key=lambda x: -x[1])[:4]])
