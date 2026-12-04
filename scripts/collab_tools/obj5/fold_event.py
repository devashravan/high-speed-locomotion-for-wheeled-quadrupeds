"""Print the physics-rate window around a rear-knee fold event from sub.npz (rt_run.sh subon).
Usage: python fold_event.py <run dir> <t_event> <leg RL|RR> [before_s 0.20] [after_s 0.05] [every 10 physics steps]
Columns: time, base vx, thigh q / dq / tau / tau limit, calf q / dq / tau / tau_des / limit used, wheel speed, wheel
contact count, the self-contact flag."""
import os, sys
import numpy as np
d, te, leg = sys.argv[1], float(sys.argv[2]), sys.argv[3]
b = float(sys.argv[4]) if len(sys.argv) > 4 else 0.20
a = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
ev = int(sys.argv[6]) if len(sys.argv) > 6 else 10
s = np.load(os.path.join(d, "sub.npz"))
t = s["t"]
th, ca, wh = {"RL": (9, 10, 11), "RR": (13, 14, 15)}[leg]
wi = {"RL": 1, "RR": 3}[leg]       # wheel slot order FL, RL, FR, RR in F / nc (phase4_arm20a _wheel_ids)
ix = np.where((t >= te - b) & (t <= te + a))[0][::ev]
print(f"{'t':>7s} {'vx':>5s} | {'th q':>6s} {'th dq':>6s} {'th tau':>7s} {'lim':>6s} | {'ca q':>6s} {'ca dq':>6s} {'ca tau':>7s}"
      f" {'des':>7s} {'lo':>6s} {'hi':>6s} | {'whl w':>6s} {'nc':>3s} {'sc':>3s}")
for i in ix:
    q, dq, tau = s["q"][i], s["dq"][i], s["tau"][i]
    lim_th = s["tau_hi"][i, th] if tau[th] >= 0 else s["tau_lo"][i, th]
    print(f"{t[i]:7.3f} {s['base_v'][i, 0]:5.2f} | {q[th]:+6.2f} {dq[th]:+6.1f} {tau[th]:+7.1f} {lim_th:+6.1f} |"
          f" {q[ca]:+6.2f} {dq[ca]:+6.1f} {tau[ca]:+7.1f} {s['tau_des'][i, ca]:+7.1f} {s['tau_lo'][i, ca]:+6.1f}"
          f" {s['tau_hi'][i, ca]:+6.1f} | {dq[wh]:+6.1f} {int(s['nc'][i, wi]):3d} {int(s['sc'][i]):3d}")
