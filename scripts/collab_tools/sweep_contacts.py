"""Self-collisions and falls of a deva sweep, run by run (reads each run's metrics.json and timeseries.npz).

    python sweep_contacts.py <sweep dir> [group ...]       e.g. speed/deva_sweep/stab2_250_measured E G H
    python sweep_contacts.py --dump <run dir>              raw "contacts" block of one run

Per run: verdict fields, finish time, then for the self-contact samples in the time series: how many control
samples, the first time and the track position there, and the forward speed and command at that moment."""
import glob
import json
import os
import sys

import numpy as np

if sys.argv[1] == "--dump":
    J = json.load(open(os.path.join(sys.argv[2], "metrics.json")))
    print(json.dumps(J.get("contacts"), indent=1)[:4000])
    print({k: v for k, v in J["metrics"].items() if any(s in k for s in ("self", "contact", "fell", "fall"))})
    sys.exit(0)

root, groups = sys.argv[1], sys.argv[2:] or ["A", "B", "C", "D", "E", "F", "G", "H"]
for g in groups:
    for d in sorted(glob.glob(os.path.join(root, g, "*"))):
        if not os.path.isdir(d):
            continue
        try:
            J = json.load(open(os.path.join(d, "metrics.json")))
            m = J["metrics"]
            z = np.load(os.path.join(d, "timeseries.npz"))
        except Exception as e:
            print(f"{g}/{os.path.basename(d):20s} ERR {type(e).__name__}")
            continue
        t, vx, cv, prog = z["t"], z["vx"], z["cmd_vx"], z["progress"]
        sc = np.asarray(z["self_contacts"]).reshape(len(t), -1).sum(axis=1) if "self_contacts" in z else np.zeros(len(t))
        bc = np.asarray(z["body_contacts"]).reshape(len(t), -1).sum(axis=1) if "body_contacts" in z else np.zeros(len(t))
        line = (f"{g}/{os.path.basename(d):20s} fell {str(m.get('fell')):5s} self {str(m.get('self_collision')):5s} "
                f"t {m.get('run_time_s') or float('nan'):6.2f} held {m.get('vx_held') or float('nan'):5.2f}")
        idx = np.nonzero(sc > 0)[0]
        if len(idx):
            i = int(idx[0])
            line += (f" | self-contact samples {len(idx)} (of {len(t)}), first at t {t[i]:.2f} s, x {prog[i]:.1f} m, "
                     f"vx {vx[i]:.2f}, cmd {cv[i]:.2f}; last at t {t[int(idx[-1])]:.2f}")
        jb = np.nonzero(bc > 0)[0]
        if len(jb):
            line += f" | body-contact samples {len(jb)}, first at t {t[int(jb[0])]:.2f} s, x {prog[int(jb[0])]:.1f} m"
        print(line)
