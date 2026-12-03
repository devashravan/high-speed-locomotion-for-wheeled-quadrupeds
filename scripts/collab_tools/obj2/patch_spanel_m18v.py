"""spanel.py for parent m18v (3 Dec): parent-aware cache tags, slope cells (uphill speed), per-cell env."""
import os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spanel.py")
s = open(p, encoding="utf-8").read()
reps = [
    ('''         "turn": ["--cmd-vel", "3", "0", "0.5", "--duration", "10"]}
''',
     '''         "turn": ["--cmd-vel", "3", "0", "0.5", "--duration", "10"],
         "slope15": ["--cmd-vel", "7", "0", "0", "--duration", "10", "--heading-hold", "heading"],
         "slope25": ["--cmd-vel", "5", "0", "0", "--duration", "10", "--heading-hold", "heading"]}
CELL_ENV = {"slope15": {"XT_SLOPE_TILT": "15"}, "slope25": {"XT_SLOPE_TILT": "25"}}
PTAG = os.path.basename(os.path.normpath(PARENT))
'''),
    ('''        return "m17a", PARENT''', '''        return PTAG, PARENT'''),
    ('''    tag = "s_" + hashlib.md5(spec.encode()).hexdigest()[:10]''',
     '''    tag = "s_" + hashlib.md5((PTAG + " " + spec).encode()).hexdigest()[:10]'''),
    ('''    r = subprocess.run(cmd, cwd=EV, env=ENV, capture_output=True''',
     '''    r = subprocess.run(cmd, cwd=EV, env={**ENV, **CELL_ENV.get(cell, {})}, capture_output=True'''),
    ('''    elif cell == "brake":
        w = (t > 7.5) & (t < 11.0)''',
     '''    elif cell == "brake":
        w = (t > 7.5) & (t < 11.0)
    elif cell.startswith("slope"):
        w = (t >= 5.0) & (t <= 9.0)'''),
    ('''    if cell == "turn":''',
     '''    if cell.startswith("slope"):
        d["up"] = float(np.gradient(z["px"], t)[w].mean())      # world +x = straight up the incline, 5-9 s
        d["done"] = bool(t[-1] >= 9.5)
    if cell == "turn":'''),
    ('''    d["ok"] = (not d["fell"]) and (not d["selfc"]) and d.get("reached", True)''',
     '''    d["ok"] = (not d["fell"]) and (not d["selfc"]) and d.get("reached", True) and d.get("done", True)'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
