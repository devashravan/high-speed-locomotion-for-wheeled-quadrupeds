"""spanel3.py (autopilot 3 Dec): standing / low-speed cells for the standing-posture rule, per-cell env (slope)."""
import os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spanel3.py")
s = open(p, encoding="utf-8").read()
a = '''KNOBS = ("kappa", "h_ref", "cap", "dx_f", "dx_r", "v_off")'''
b = '''STAND = ["--cmd-vel", "0", "0", "0", "--duration", "8"]
CELLS.update({
    "v05": ["--cmd-vel", "0.5", "0", "0", "--duration", "10", "--heading-hold", "heading"],
    "stand_pf": STAND + ["--payload-kg", "10", "--payload-pos", "0.2", "0", "0.1"],
    "stand_pr": STAND + ["--payload-kg", "10", "--payload-pos", "-0.2", "0", "0.1"],
    "stand_up15": STAND, "stand_dn15": STAND + ["--spawn-yaw", "3.1416"],
    "stand_pushf": STAND + ["--push-force", "150", "--push-dur", "0.1", "--push-side", "front", "--push-times", "4"],
    "stand_pushl": STAND + ["--push-force", "150", "--push-dur", "0.1", "--push-side", "left", "--push-times", "4"],
    "brake": ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14"],
    "gostop": ["--cmd-schedule", "0:0,0,0", "2:2,0,0", "6:0,0,0", "--duration", "10", "--heading-hold", "heading"],
})
CELL_ENV = {"stand_up15": {"XT_SLOPE_TILT": "15"}, "stand_dn15": {"XT_SLOPE_TILT": "15"}}
KNOBS = ("kappa", "h_ref", "cap", "dx_f", "dx_r", "v_off")'''
assert s.count(a) == 1
s = s.replace(a, b)
a2 = "    r = subprocess.run(cmd, cwd=EV, env=ENV, capture_output=True"
assert s.count(a2) == 1
s = s.replace(a2, "    r = subprocess.run(cmd, cwd=EV, env={**ENV, **CELL_ENV.get(cell, {})}, capture_output=True")
a3 = '''    w = t >= (0.0 if cell == "stand" else 4.0)'''
assert s.count(a3) == 1
s = s.replace(a3, '''    w = t >= (1.0 if cell.startswith("stand") else 4.0)
    if cell == "brake":
        w = t >= 9.0
    if cell == "gostop":
        w = t >= 0.0''')
a4 = '''    d["ok"] = (not d["fell"])'''
assert s.count(a4) == 1
s = s.replace(a4, '''    d["drift_m"] = float(np.hypot(z["px"][-1] - z["px"][0], z["py"][-1] - z["py"][0])) if cell.startswith("stand") else 0.0
    d["pitch_max"] = float(np.degrees(np.abs(z["pitch"]).max())); d["roll_max"] = float(np.degrees(np.abs(z["roll"]).max()))
    d["hmin"] = float(z["height"].min())
    d["ok"] = (not d["fell"])''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
