"""Why are reverse and creep commands under-tracked in the evaluator? For saved speed-sweep runs
(speed/d1/<label>/V__c<cmd>_lat0__s0): body speed, wheel rim speed (wheel joint speed x 0.086 m), the wheel speed the
policy ASKS for (wheel action x 5 rad/s x 0.086 m), leg joint motion, over the last 4 s.
  rim ~ asked ~ command but body slower  -> the wheels slip / the ground resists (simulator contact)
  asked < command                        -> the policy itself asks for less (behaviour to train)
Usage (Mars ~/claude_stab): d6_lowspeed.py <root> <label> [...]"""
import os
import sys

import numpy as np

R = 0.086
root, labels = sys.argv[1], sys.argv[2:]
print("label                 cmd | body vx | rim speed FL FR RL RR      | asked rim FL FR RL RR      | asked / cmd | leg joint speed rms rad/s | pitch deg")
for lab in labels:
    for c in ("-1", "-0.5", "0.25", "0.5", "1", "2", "4"):
        p = os.path.join(root, lab, f"V__c{c}_lat0__s0", "timeseries.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        t = z["t"]
        w = t >= t[-1] - 4.0
        jv = z["jvel"][w]
        act = z["actions"][w] if "actions" in z.files else None
        rim = R * jv[:, [3, 7, 11, 15]].mean(0)
        ask = R * 5.0 * act[:, [3, 7, 11, 15]].mean(0) if act is not None else np.full(4, np.nan)
        legs = [i for i in range(16) if i % 4 != 3]
        print(f"{lab:20s} {float(c):+5.2f} | {z['vx'][w].mean():+6.2f}  | {' '.join(f'{v:+5.2f}' for v in rim)}    | "
              f"{' '.join(f'{v:+5.2f}' for v in ask)}    | {ask.mean() / float(c):6.2f}      | {np.sqrt((jv[:, legs] ** 2).mean()):6.2f}"
              f"                    | {np.degrees(z['pitch'][w]).mean():+5.1f}")
print("LOWSPEED_DONE")
