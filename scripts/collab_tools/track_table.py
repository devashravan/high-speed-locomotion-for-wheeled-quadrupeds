"""Command tracking of one policy from evaluator runs with time series (tools/track_eval.sh makes them).

    python track_table.py <label> <dir prefix>          dirs: <prefix>_<load>_<case>, load in u (unloaded), p (10 kg)

Cases: constant forward commands 3.5 .. 6.0 from standing ("35" .. "60"), and two switches to 4.5 m/s, from 3.0
("s3") and from 6.0 ("s6") (Codex round 48: approach dependence). Scored: the mean forward speed over seconds 4-8
after the scored command began (Codex round 47's window). Per load: every held speed, then the worst
|held - command| over the 4.0-5.5 commands and the two switches.

Fail closed (Codex round 49): a case counts only if the run did not fall, had no self-collision, and its trace is
finite and covers the whole window at the scored command; one invalid case makes that load's verdict FAIL."""
import json
import sys

import numpy as np

label, prefix = sys.argv[1], sys.argv[2]
CASES = (("35", 3.5), ("40", 4.0), ("45", 4.5), ("50", 5.0), ("55", 5.5), ("60", 6.0), ("s3", 4.5), ("s6", 4.5))
out = []
for load, name in (("u", "unloaded"), ("p", "10 kg")):
    cells, worst, valid = [], 0.0, True
    for case, cmd in CASES:
        d = f"{prefix}_{load}_{case}"
        tag = f"{cmd:.1f}" if not case.startswith("s") else ("3>4.5" if case == "s3" else "6>4.5")
        try:
            m = json.load(open(d + "/metrics.json"))["metrics"]
            z = np.load(d + "/timeseries.npz")
            t, vx, cv = z["t"], z["vx"], z["cmd_vx"]
            at = np.nonzero(np.abs(cv - cmd) < 0.05)[0]
            if case.startswith("s"):                        # the switch: first sample at 4.5 after the first leg
                first = int(np.argmax(np.abs(cv - (3.0 if case == "s3" else 6.0)) < 0.05))
                at = at[at > first]
            start = t[at[0]]
            w = (t >= start + 4.0) & (t <= start + 8.0)
            ok = (not m.get("fell") and not m.get("self_collision") and t[-1] >= start + 7.98
                  and bool(np.all(np.isfinite(vx[w]))) and bool(np.all(np.abs(cv[w] - cmd) < 0.05)) and w.sum() > 10)
            held = float(vx[w].mean()) if ok else float("nan")
        except Exception:
            ok, held = False, float("nan")
        if not ok:
            valid = False
            cells.append(f"{tag}>INVALID")
            continue
        cells.append(f"{tag}>{held:.2f}")
        if 4.0 <= cmd <= 5.5:
            worst = max(worst, abs(held - cmd))
    out.append(f"{name}: " + " ".join(cells) + (f" | worst 4.0-5.5: {worst:.2f}" if valid else " | FAIL (invalid case)"))
print(f"{label:22s} " + "  ||  ".join(out))
