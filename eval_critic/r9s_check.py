"""Early-stop check for an r9s arm screen (plan 30): exit 1 if any dash / dash65 run fell, self-collided or touched the
body, min clearance at 15 / 20 ms below 0.050 m, or the lowest launch height at mu 0.2 below 0.385 m.
    python eval_critic/r9s_check.py <label>"""
import json
import os
import sys

import numpy as np

import run_gate

lab = sys.argv[1]
CLR = float(os.environ.get("XT_CHECK_CLR", "0.050"))        # plan 34 (Codex) r11: 0.052
CLR30 = float(os.environ.get("XT_CHECK_CLR30", "0"))       # plan 35 r13 (Codex): 30 ms floor, cmd 7 0.040; 0 = off
CLR30_65 = float(os.environ.get("XT_CHECK_CLR30_65", "0")) # cmd 6.5 at 30 ms: 0.030 (r9tb itself 0.0347)
root = run_gate.OUT / lab / "flip"
bad, note = [], []
HARD30 = os.environ.get("XT_CHECK_30_HARD", "0") == "1"     # owner: 30 ms only reported unless set
for d in sorted(root.glob("dash*")):
    p = d / "metrics.json"
    if not p.exists():
        continue
    m = json.loads(p.read_text())["metrics"]
    tgt = bad if ("lat30" not in d.name or HARD30) else note    # owner (1 Dec night): 30 ms is report-only
    if m.get("fell") or m.get("self_collision") or m.get("body_contact"):
        tgt.append(f"{d.name} contact/fall")
    lat0 = os.environ.get("XT_CHECK_LAT0", "0") == "1" and "lat0_" in d.name    # plan 36 (Codex): 0 ms floor too
    if ("lat15" in d.name or "lat20" in d.name or lat0) and (m.get("min_clearance_m") or 1.0) < CLR:
        bad.append(f"{d.name} clearance {m['min_clearance_m']:.3f}")
    c30 = CLR30_65 if d.name.startswith("dash65") else CLR30
    if "lat30" in d.name and c30 > 0 and (m.get("min_clearance_m") or 1.0) < c30:
        tgt.append(f"{d.name} clearance {m['min_clearance_m']:.3f}")
hh, hp = [], []
for nm in ("launch_mu0.2_lat0", "launch_mu0.2_lat20", "launch4_mu0.2", "relaunch_mu0.2"):
    t = root / nm / "timeseries.npz"
    if t.exists():
        z = np.load(t)
        w = z["t"] > 0.2
        hh.append(float(z["height"][w].min()))
        hp.append(float(np.degrees(np.abs(z["jpos"][w][:, [0, 4, 8, 12]]).max())))
if hh and min(hh) < 0.385:
    bad.append(f"launch mu0.2 height {min(hh):.3f}")
HIP = float(os.environ.get("XT_CHECK_HIP_DEG", "0"))     # plan 34 (Codex): widest launch hip <= 15 deg; 0 = off
if HIP > 0 and hp and max(hp) > HIP:
    bad.append(f"launch mu0.2 hip {max(hp):.0f} deg")
if os.environ.get("XT_CHECK_OBST", "0") == "1":     # plan 36 (Codex): obstacle falls r9tb @89 does not have
    ref = os.environ.get("XT_CHECK_REF", "r9tb_89")
    obst = [n for g, n, _ in run_gate.cases(6) if g == "obst"]
    new = []
    for nm in obst:
        p, q = root / nm / "metrics.json", run_gate.OUT / ref / "flip" / nm / "metrics.json"
        if p.exists() and json.loads(p.read_text())["metrics"].get("fell") and not (
                q.exists() and json.loads(q.read_text())["metrics"].get("fell")):
            new.append(nm)
    if len(new) >= int(os.environ.get("XT_CHECK_OBST_N", "2")):   # plan 36 r14 (Codex): 1
        bad.append(f"new obstacle falls vs {ref}: {', '.join(new)}")
    elif new:
        note.append(f"new obstacle fall vs {ref}: {new[0]}")
print(lab, "OK" if not bad else "STOP: " + "; ".join(bad), ("| report: " + "; ".join(note)) if note else "")
sys.exit(1 if bad else 0)
