"""replay.py: R_ORACLE="dxf_mm,dxr_mm,delay_s,dur_s" applies the oracle stance shift timed from each jump (4 Dec)."""
import os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay.py")
s = open(p, encoding="utf-8").read()
reps = [
    ('''           "XT_LAT_SCRIPT": "3,3,0,0" if t0 is None else f"3,20,{t0},0.2"}
''',
     '''           "XT_LAT_SCRIPT": "3,3,0,0" if t0 is None else f"3,20,{t0},0.2"}
    orc = os.environ.get("R_ORACLE", "")            # "dxf_mm,dxr_mm,delay_s,dur_s": oracle stance shift timed from the jump
    if orc and t0 is not None:
        f_, r_, dl, du = (float(v) for v in orc.split(","))
        env["XT_ORACLE"] = f"{f_},{r_},{t0 + dl},{du}"
'''),
    ('''    jobs = [(l, p, None, s) for l, p in pk for s in SEEDS] + [(l, p, t0, s) for l, p in pk for t0 in T0S for s in SEEDS]
''',
     '''    jobs = [(l, p, None, s) for l, p in pk for s in SEEDS] + [(l, p, t0, s) for l, p in pk for t0 in T0S for s in SEEDS]
    if os.environ.get("R_ORACLE"):                   # oracle variants: the sham is the parent's (same seeds, no oracle)
        jobs = [(l, p, t0, s) for l, p in pk for t0 in T0S for s in SEEDS]
'''),
    ('''        sham = {r["seed"]: r for r in R if r["t0"] is None}
''',
     '''        sham = {r["seed"]: r for r in R if r["t0"] is None}
        if not sham:                                  # oracle variant: borrow the sham of the label before "_or"
            base = json.load(open(os.path.join(HERE, f"replay_{l.split('_or')[0]}.json")))
            sham = {r["seed"]: r for r in base if r["t0"] is None and "err" not in r}
'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:50]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
