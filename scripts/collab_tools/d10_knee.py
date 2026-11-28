"""Where and when does the knee (calf joint) pass its straight stop (-0.860 rad)? Saved evaluator runs under
speed/d1/<label>/<case>__s0 (policy rate, 50 Hz). Per case and leg (FL FR RL RR), over the last 6 s:
  min margin to the straight stop (deg, negative = past it), share of samples past it, share of those samples with the
  wheel in the air (wheel centre > 15 mm above rolling height, full FK), mean calf speed (rad/s, + = straightening) in
  the 2 samples before a crossing, longest continuous time past the stop (ms).
Usage (Mars ~/claude_stab): d10_knee.py <root> <label> [...]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import yaw_gate as yg  # noqa: E402
sys.argv = _argv

STOP = -0.860
CASES = ("T__c4", "T__c5", "F__lat0", "Y__vx2_wz+0.5", "Y__vx4_wz+0.5", "Y__vx4_wz-0.5", "Z__vx4_wz+1", "Y__vx6_wz+0.5",
         "Z__vx6_wz+1", "Z__vx7_wz+1")
root, labels = sys.argv[1], sys.argv[2:]
print("case            label              | leg: min margin deg / % past / % of those in the air / speed before rad/s / longest ms")
for case in CASES:
    for lab in labels:
        p = os.path.join(root, lab, f"{case}__s0", "timeseries.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        t = z["t"]
        idx = np.nonzero(t >= t[-1] - 6.0)[0]
        q = z["jpos"][idx][:, [2, 6, 10, 14]]
        qd = z["jvel"][idx][:, [2, 6, 10, 14]]
        pos, _ = yg.wheel_tracks(z, idx)
        air = (pos[..., 2] - yg.R_WHEEL) > yg.LIFT
        dt = float(np.median(np.diff(t[idx])))
        cells = []
        for j, leg in enumerate(("FL", "FR", "RL", "RR")):
            m = np.degrees(STOP - q[:, j])
            past = m < 0
            run = best = 0
            for v in past:
                run = run + 1 if v else 0
                best = max(best, run)
            cross = np.nonzero(past[1:] & ~past[:-1])[0] + 1
            sp = np.mean([qd[max(c - 2, 0):c, j].mean() for c in cross]) if len(cross) else float("nan")
            inair = 100 * air[past, j].mean() if past.any() else float("nan")
            cells.append(f"{leg} {m.min():+5.1f} / {100 * past.mean():4.1f} / {inair:5.1f} / {sp:+5.1f} / {1000 * best * dt:4.0f}")
        print(f"{case:15s} {lab:18s} | " + " | ".join(cells))
    print()
print("KNEE_DONE")
