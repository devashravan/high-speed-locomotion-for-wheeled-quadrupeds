"""Rear-knee fold vs the rear calf-hip self-contact. For each run dir (timeseries.npz at policy rate, optional sub.npz at
physics rate): rear calf joint angle (cols 10 RL, 14 RR) min / 1st percentile during the dash, time share beyond
thresholds, rear thigh angle, wheel speed of the rear wheels, and the self-contact times with the speed and joint angles
at those moments. Usage: python knee_fold.py <run dir> [...]"""
import os, sys
import numpy as np

LEGS = {"RL": (8, 9, 10, 11), "RR": (12, 13, 14, 15)}
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, cmd = z["t"], z["cmd_vx"]
    k0 = int(np.argmax(cmd > 0.1))
    q, v = z["jpos"][k0:], z["vx"][k0:]
    jv = z["jvel"][k0:]
    act = z["actions"][k0:]
    print(f"== {d}  steps {len(q)}  vmax {v.max():.2f}")
    for n, (h, th, c, w) in LEGS.items():
        qc, qt = q[:, c], q[:, th]
        print(f"   {n}: calf min {qc.min():+.3f} p1 {np.percentile(qc, 1):+.3f} p50 {np.median(qc):+.3f} max {qc.max():+.3f} |"
              f" thigh min {qt.min():+.3f} max {qt.max():+.3f} | hip min {q[:, h].min():+.3f} max {q[:, h].max():+.3f} |"
              f" wheel max {jv[:, w].max():.1f} | act calf min {act[:, c].min():+.2f}")
    sp = os.path.join(d, "sub.npz")
    if os.path.exists(sp):
        s = np.load(sp)
        sc = s["sc"] > 0
        ts = s["t"]
        if sc.any():
            idx = np.where(sc)[0]
            # contact episodes: group consecutive indices
            br = np.where(np.diff(idx) > 1)[0]
            starts = np.r_[idx[0], idx[br + 1]]; ends = np.r_[idx[br], idx[-1]]
            print(f"   self-contact physics steps {sc.sum()}  episodes {len(starts)}")
            for a, b in list(zip(starts, ends))[:12]:
                qa = s["q"][a]
                print(f"     t {ts[a]:7.3f}-{ts[b]:7.3f}  vx {s['base_v'][a, 0]:5.2f}  RL thigh/calf {qa[9]:+.2f}/{qa[10]:+.2f}"
                      f"  RR thigh/calf {qa[13]:+.2f}/{qa[14]:+.2f}  pair {s['sp'][a]}")
