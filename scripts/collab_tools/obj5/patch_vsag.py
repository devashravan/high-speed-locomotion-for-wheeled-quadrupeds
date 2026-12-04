"""Real-robot plan step 2 (4 Dec): battery-voltage sag in an evaluator COPY's _actuator.py. Env XT_VSAG = s (e.g. 0.85):
every motor's no-load speed x s, stall / plateau torque unchanged (lower bus voltage, same torque constant): the measured
leg curve is evaluated at dq / s, the linear DC line (wheels) uses v_nl x s and v_corner x s. Unset = unchanged.
Usage: python patch_vsag.py <scripts dir of the copy>"""
import os, sys
p = os.path.join(sys.argv[1], "_actuator.py")
s = open(p, encoding="utf-8").read()
assert "XT_VSAG" not in s
a1 = "            v_c = np.clip(dq[a], -self.v_corner[a], self.v_corner[a])\n            top = self.sat[a] * (1.0 - v_c / self.v_nl[a])\n            bot = self.sat[a] * (-1.0 - v_c / self.v_nl[a])\n"
b1 = ("            _vs = float(_os.environ.get(\"XT_VSAG\", \"\") or 1.0)   # 4 Dec: battery sag, no-load speed x s\n"
      "            v_c = np.clip(dq[a], -self.v_corner[a] * _vs, self.v_corner[a] * _vs)\n"
      "            top = self.sat[a] * (1.0 - v_c / (self.v_nl[a] * _vs))\n"
      "            bot = self.sat[a] * (-1.0 - v_c / (self.v_nl[a] * _vs))\n")
a2 = "            drive = measured_leg_drive_limit(dq[m], self.gear[m]) * scale\n"
b2 = ("            _vs2 = float(_os.environ.get(\"XT_VSAG\", \"\") or 1.0)\n"
      "            drive = measured_leg_drive_limit(dq[m] / _vs2, self.gear[m]) * scale\n")
assert s.count(a1) == 1 and s.count(a2) == 1, (s.count(a1), s.count(a2))
assert "import os as _os" in s
s = s.replace(a1, b1).replace(a2, b2)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
