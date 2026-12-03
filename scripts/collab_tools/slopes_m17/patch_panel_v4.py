"""Patch (3 Dec, plan 223): panel.spec_of knows wsym / yf / b25; slope cells accept a start-heading suffix
_yp5 / _ym5 (+-5 deg spawn yaw, incline still along world +x). uphill.py parses the new keys and the start cells."""
p = r"D:\inter iit\collab\slopes_m17\opt\panel.py"
s = open(p, encoding="utf-8").read()
reps = [
    ('''    if th.get("wcap", 0.0):
        sp += f",wcap={th['wcap']:g}"''',
     '''    if th.get("wcap", 0.0):
        sp += f",wcap={th['wcap']:g}"
    if th.get("wsym", 0):
        sp += ",wsym=1"
    if th.get("yf1", 0.0):
        sp += f",yf={th['yf0']:g}:{th['yf1']:g}"
    if th.get("b25", 0.0):
        sp += f",b25={th['b25']:g}"'''),
    ('''        hold = name.endswith("_hh")
        name0 = name[:-3] if name.endswith(("_hh", "_nh")) else name''',
     '''        yaw0 = None
        if name.endswith(("_yp5", "_ym5")):
            yaw0 = 0.0873 if name.endswith("_yp5") else -0.0873
            name = name[:-4]
        hold = name.endswith("_hh")
        name0 = name[:-3] if name.endswith(("_hh", "_nh")) else name'''),
    ('''        if hold:
            cmd += ["--heading-hold", "heading"]''',
     '''        if hold:
            cmd += ["--heading-hold", "heading"]
        if yaw0 is not None:
            cmd += ["--spawn-yaw", str(yaw0)]'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
# the job name (with the suffix) must stay the cache key and the reported name
s = s.replace('''    out = os.path.join(HERE, "runs", tag, f"{name}_s{seed}")''',
              '''    out = os.path.join(HERE, "runs", tag, f"{name}_s{seed}")
    name_full = name''')
s = s.replace('''    d = dict(name=name, seed=seed, kind=kind,''', '''    d = dict(name=name_full, seed=seed, kind=kind,''')
open(p, "w", encoding="utf-8", newline="\n").write(s)

q = r"D:\inter iit\collab\slopes_m17\opt\uphill.py"
s = open(q, encoding="utf-8").read()
reps = [
    ('''CELLS = [f"t{a}_c{c}" for a, c in ((15, 3), (15, 5), (15, 7), (25, 3), (25, 5), (25, 7), (11, 7))]''',
     '''CELLS = [f"t{a}_c{c}" for a, c in os.environ.get("UP_CELLS", "15:3,15:5,15:7,25:3,25:5,25:7,11:7").replace(":", " ").split(",")
         for a, c in [tuple(os.environ.get("UP_CELLS", "15:3").split(",")[0].split(":"))]] if False else \\
        [f"t{x.split(':')[0]}_c{x.split(':')[1]}" for x in os.environ.get("UP_CELLS", "15:3,15:5,15:7,25:3,25:5,25:7,11:7").split(",")]
EXTRA = [c for c in os.environ.get("UP_EXTRA", "").split(",") if c]     # e.g. t25_c7_nh_yp5'''),
    ('''        th = dict(b=float(kv["b"]), s0=s0, ws=s1 - s0, c0=c0, wc=c1 - c0, wm=float(kv.get("wm", 0)), wcap=float(kv.get("wcap", 0)))''',
     '''        th = dict(b=float(kv["b"]), s0=s0, ws=s1 - s0, c0=c0, wc=c1 - c0, wm=float(kv.get("wm", 0)), wcap=float(kv.get("wcap", 0)),
                  wsym=int(kv.get("wsym", 0)), b25=float(kv.get("b25", 0)))
        if "yf" in kv:
            th["yf0"], th["yf1"] = (float(x) for x in kv["yf"].split(":"))'''),
    ('''jobs = [(tag, pkg, "slope", f"{c}_{h}", s, th) for lab, tag, pkg, th in labs for c in CELLS for h in ("hh", "nh") for s in SEEDS]''',
     '''jobs = [(tag, pkg, "slope", f"{c}_{h}", s, th) for lab, tag, pkg, th in labs for c in CELLS for h in ("hh", "nh") for s in SEEDS]
jobs += [(tag, pkg, "slope", c, s, th) for lab, tag, pkg, th in labs for c in EXTRA for s in SEEDS]'''),
    ('''for lab, *_ in labs:
    rr = res[lab]''',
     '''for c in EXTRA:
    cells = []
    for lab, *_ in labs:
        rr = [r for r in res[lab] if r.get("name") == c]
        if not rr or any("err" in r for r in rr):
            cells.append("ERR".rjust(34)); continue
        cells.append(f"{np.mean([r['up_sust'] for r in rr]):5.2f} up, drift {max(abs(r['yaw_drift_deg']) for r in rr):4.0f}d, clr {min(r['clr_mm'] for r in rr):3.0f}".rjust(34))
    print(f"{c:12s}" + "".join(cells))
for lab, *_ in labs:
    rr = res[lab]'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(q, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
