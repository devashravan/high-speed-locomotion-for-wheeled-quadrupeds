"""The push-recovery rule of the team sweep applied to its own runs, to separate "policy defect" from "rule artefact".

    python push_rule.py <sweep dir> [group]            e.g. speed/deva_sweep/stab2_250 D

The rule (deva-split-arch scripts/eval_scenario_dhav1w.py:87-89, 806-836): e(t) = hypot(vx - cmd_vx, vy - cmd_vy)
at every control tick; tol = max(0.2, 1.5 x mean e over the 1 s before the push); recovered = the first time
within 4 s after the push from which e stays <= tol for 0.5 s without a break.

Per push this prints: tol; the mean e before the push; "undisturbed passes": the share of 0.5 s windows in the 4 s
BEFORE the push that would themselves count as recovered (0 % = the robot's ordinary gait never meets the rule, so
no push can be "recovered" from); the mean forward speed 1 s before and 3-4 s after the push; and when the rule
is met if the window were not cut at 4 s ("late").
"""
import glob
import json
import os
import sys

import numpy as np

root, group = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "D")
WINDOW, SETTLED, TOL = 4.0, 0.5, 0.2
for d in sorted(glob.glob(os.path.join(root, group, "*"))):
    try:
        J = json.load(open(os.path.join(d, "metrics.json")))
        z = np.load(os.path.join(d, "timeseries.npz"))
    except Exception as e:
        print(f"{os.path.basename(d):20s} ERR {type(e).__name__}")
        continue
    t, vx = z["t"], z["vx"]
    e = np.hypot(vx - z["cmd_vx"], z["vy"] - z["cmd_vy"])
    dt = float(np.median(np.diff(t)))
    n = max(1, int(round(SETTLED / dt)))
    push = np.asarray(z["pushing"]).astype(bool)
    starts = np.nonzero(push & ~np.r_[False, push[:-1]])[0]
    ends = np.nonzero(push & ~np.r_[push[1:], False])[0]
    for k, (i0, i1) in enumerate(zip(starts, ends)):
        rec = (J.get("pushes") or [{}] * (k + 1))[k].get("recover_s")
        tp, te = t[i0], t[i1] + dt
        pre = (t >= tp - 1.0) & (t < tp)
        tol = max(TOL, 1.5 * float(e[pre].mean()))
        slide = np.lib.stride_tricks.sliding_window_view(e, n).max(axis=1)      # slide[i] = max e over [i, i + n)
        before = np.nonzero((t[: len(slide)] >= tp - 4.0) & (t[: len(slide)] + SETTLED <= tp))[0]
        share = float((slide[before] <= tol).mean()) if len(before) else float("nan")
        after = np.nonzero(t[: len(slide)] >= te)[0]
        ok = after[slide[after] <= tol]
        late = f"{t[ok[0]] - te:.2f} s" if len(ok) else "never"
        v_pre = float(vx[pre].mean())
        w34 = (t >= te + 3.0) & (t <= te + 4.0)
        v_post = float(vx[w34].mean()) if w34.any() else float("nan")
        print(f"{os.path.basename(d):18s} push {k + 1} at {tp:5.2f} s  rule says {'-' if rec is None else round(rec, 2)!s:>5s}  tol {tol:.2f}  "
              f"mean e before {e[pre].mean():.2f} (max {e[pre].max():.2f})  undisturbed passes {100 * share:3.0f} %  "
              f"vx before {v_pre:.2f}, 3-4 s after {v_post:.2f}  rule met without the 4 s cut: {late}  (run ends {t[-1] - te:.1f} s after)")
