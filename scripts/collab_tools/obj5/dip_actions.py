"""Codex 252 item 3: before the m32 @6100 W33 s1 gap dip (t 17.31 s), compare the student's logged actions with the
teacher rt03's actions on the SAME observations (the student's own net_in). Prints, at policy rate over t 16.9-17.4 s:
FL thigh / calf targets (student, teacher, rad offset from default = 0.25 a), observed FL calf q / dq, cmd."""
import os
import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(H, "rt_runs", "m32_6100", "subon_w33_l0_s1")
z = np.load(os.path.join(d, "timeseries.npz"))
t, X, act, q, dq = z["t"], z["net_in"], z["actions"], z["jpos"], z["jvel"]
teach = torch.jit.load(os.path.join(H, "pk", "rt03", "final.pt"), map_location="cpu")
with torch.no_grad():
    ta = teach(torch.tensor(X, dtype=torch.float32)).numpy()
m = (t > 16.9) & (t < 17.45)
print(f"{'t':>6s} | {'FL thigh s':>10s} {'t':>6s} | {'FL calf s':>9s} {'t':>6s} | q calf  dq calf | FR calf s / t")
for i in np.where(m)[0]:
    print(f"{t[i]:6.2f} | {0.25 * act[i, 1]:+10.3f} {0.25 * ta[i, 1]:+6.3f} | {0.25 * act[i, 2]:+9.3f} {0.25 * ta[i, 2]:+6.3f} |"
          f" {q[i, 2]:+6.2f} {dq[i, 2]:+6.1f} | {0.25 * act[i, 6]:+.3f} / {0.25 * ta[i, 6]:+.3f}")
dd = np.abs(act - ta)[(t > t[0] + 6)]
print("whole cruise mean |student - teacher| (action units): FL thigh %.3f calf %.3f | RL thigh %.3f calf %.3f | wheels %.3f"
      % (dd[:, 1].mean(), dd[:, 2].mean(), dd[:, 9].mean(), dd[:, 10].mean(), dd[:, [3, 7, 11, 15]].mean()))
