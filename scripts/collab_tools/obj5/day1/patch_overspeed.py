"""Day 1-2 (5 Dec, sim2real plan 263): braking above no-load speed for the measured leg law in _actuator.py.
Default off. XT_OVERSPEED="alpha[;name,name,...]": for a measured leg joint spinning faster than its no-load speed w0
(24.33 / gear rad/s joint side), the drive must oppose the motion with at least
    B = alpha * min(B_cap, s * (|w| - w0)),   s = gear^2 * 38.71 / (24.33 - 9.94)  (hip/thigh 2.69, knee 10.76 N m per rad/s)
and may oppose up to B_cap = 38.71 * gear (the plateau): bounds become [-B_cap, -B] for w > w0 and [B, B_cap] for w < -w0.
Below no-load nothing changes (mirror or plateau braking as selected by XT_LEG_BRAKE). alpha 0.5 / 1 = the Codex 263
half / full voltage-informed floor. Names (optional) restrict it to joints whose name contains one of them, e.g.
"1;RL_calf,RR_calf" = rear knees only.
Usage: python patch_overspeed.py <scripts dir>"""
import os
import sys

p = os.path.join(sys.argv[1], "_actuator.py")
s = open(p, encoding="utf-8").read()
assert "XT_OVERSPEED" not in s, "already patched"
a = ("            hi[m] = np.where(pos, drive, brake)\n"
     "            lo[m] = np.where(pos, -brake, -drive)\n")
b = a + ("            _os_spec = _os.environ.get(\"XT_OVERSPEED\", \"\")\n"
         "            if _os_spec:\n"
         "                _al = float(_os_spec.split(\";\")[0])\n"
         "                _nm = [v for v in (_os_spec.split(\";\")[1].split(\",\") if \";\" in _os_spec else []) if v]\n"
         "                idx = np.flatnonzero(m)\n"
         "                for k, i in enumerate(idx):\n"
         "                    if _nm and not any(n in self.names[i] for n in _nm):\n"
         "                        continue\n"
         "                    g = self.gear[i]; w = float(dq[i]); w0 = MEASURED_LEG_NO_LOAD * _vs2 / g   # sag-matched (Codex 264)\n"
         "                    if abs(w) <= w0:\n"
         "                        continue\n"
         "                    cap = MEASURED_LEG_PLATEAU * g * float(scale[k])\n"
         "                    sl = g * g * MEASURED_LEG_PLATEAU * float(scale[k]) / ((MEASURED_LEG_NO_LOAD - 9.94) * _vs2)\n"
         "                    B = _al * min(cap, sl * (abs(w) - w0))\n"
         "                    if w > 0:\n"
         "                        lo[i], hi[i] = -cap, -B\n"
         "                    else:\n"
         "                        lo[i], hi[i] = B, cap\n")
assert s.count(a) == 1
s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
