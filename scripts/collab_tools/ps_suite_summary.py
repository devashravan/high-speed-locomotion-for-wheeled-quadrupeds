"""Summarise a ps_suite.sh output dir: one line per case + the gate.
FAIL = fell or self-collision (POC: any one in any case fails). Leg/body-ground contact is
reported (WARN) but not a fail by itself; the evaluator's fall includes trunk-ground contact."""
import json
import os
import sys

out = sys.argv[1]
rows, fails, warns, missing = [], 0, 0, 0
for n in sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))):
    f = os.path.join(out, n, "metrics.json")
    if not os.path.isfile(f):
        rows.append(f"{n:22s} NO RESULT"); missing += 1; continue
    J = json.load(open(f)); m = J["metrics"]
    fell, selfc, body = bool(m.get("fell")), bool(m.get("self_collision")), bool(m.get("body_contact"))
    lat_peak = abs(m.get("lateral_peak_m") or 0.0)
    lane = lat_peak > (6.0 if J.get("pushes") else 2.0) or not m.get("completed", True) and not fell
    tag = "FAIL" if (fell or selfc) else ("LANE" if lane else ("WARN" if body else "ok"))
    fails += tag == "FAIL"; warns += tag == "WARN"; lanes = globals().setdefault("lanes", [0]); lanes[0] += tag == "LANE"
    pushes = J.get("pushes", [])
    extra = ""
    if pushes:
        extra = " push " + ",".join("x" if not p.get("survived") else f"{(p.get('recover_s') or -1):.2f}" for p in pushes)
    rows.append(f"{n:22s} {tag:4s} fell={int(fell)}{'(' + str(m.get('fall_cause')) + ')' if fell else ''} "
                f"self={m.get('self_collision_s', 0):.3f} body={m.get('body_contact_s', 0):.3f} "
                f"t={m.get('run_time_s', float('nan')):6.2f} d={m.get('distance_m', float('nan')):5.1f} "
                f"held={m.get('vx_held') or float('nan'):4.2f} lat={m.get('lateral_final_m') or 0:+6.1f} "
                f"tilt={m.get('tilt_peak_deg') or 0:4.1f}{extra}")
print("\n".join(rows))
nlane = globals().get("lanes", [0])[0]
print(f"\nGATE: {len(rows) - missing} cases, FAIL {fails}, LANE {nlane}, WARN (ground contact only) {warns}, "
      f"missing {missing}, CLEAN {len(rows) - missing - fails - nlane - warns}")
