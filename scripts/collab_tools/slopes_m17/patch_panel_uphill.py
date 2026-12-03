"""3 Dec: slope cells measure the REAL uphill speed (world +x, the incline direction) and heading drift; a cell name
ending in _hh runs with the evaluator's heading hold (keeps the robot pointed uphill), _nh without (as before)."""
p = r"D:\inter iit\collab\slopes_m17\opt\panel.py"
s = open(p, encoding="utf-8").read()
reps = [
    ('''    if kind == "slope":
        if "_v" in name:''',
     '''    if kind == "slope":
        hold = name.endswith("_hh")
        name0 = name[:-3] if name.endswith(("_hh", "_nh")) else name
        if "_v" in name0:'''),
    ('''            tilt, vec = name[1:].split("_v")''', '''            tilt, vec = name0[1:].split("_v")'''),
    ('''            tilt, vx = name[1:].split("_c")''', '''            tilt, vx = name0[1:].split("_c")'''),
    ('''        cmd = base + ["--seed", str(seed), "--noise-seed", str(seed), "--cmd-vel", vx, vy, wz, "--duration", "10"]''',
     '''        cmd = base + ["--seed", str(seed), "--noise-seed", str(seed), "--cmd-vel", vx, vy, wz, "--duration", "10"]
        if hold:
            cmd += ["--heading-hold", "heading"]'''),
    ('''                 vy_peak=float(z["vy"][np.argmax(np.abs(z["vy"]))]), wz_sust=float(z["wz"][w].mean()) if w.any() else 0.0)''',
     '''                 vy_peak=float(z["vy"][np.argmax(np.abs(z["vy"]))]), wz_sust=float(z["wz"][w].mean()) if w.any() else 0.0)
        up = np.gradient(z["px"], t)                     # world +x = straight up the incline
        d.update(up_sust=float(up[w].mean()) if w.any() else 0.0, up_peak=float(up.max()),
                 up_dist=float(z["px"][-1] - z["px"][0]), yaw_drift_deg=float(np.degrees(z["yaw"][-1] - z["yaw"][0])),
                 lateral_m=float(z["py"][-1] - z["py"][0]))'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
